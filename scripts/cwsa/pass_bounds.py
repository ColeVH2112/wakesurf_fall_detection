"""Find each CWSA pass's continuous shot: the first non-black frame and the hard cut (or fade into black) that ends it.

usage: python scripts/cwsa/pass_bounds.py [--passes data/cwsa/passes.csv] [--videos data/raw/cwsa] [--info runs/cwsa_sheets]
                                          [--only ID,ID] [--force] [--no-csv]
An existing <info>/<id>/info.json is reused (copied into passes.csv) unless --force; passes.csv is written once at the end.

Port of the logic behind the held-out 20 (probes/cwsa_heldout/scripts/make_sheets.py overview mode): frames are
reduced to 64x36, a 16x8 hue-saturation histogram is compared frame to frame (Bhattacharyya distance), and a jump above
max(0.35, 6 x median) is a hard cut. On the 20 held-out passes the first such cut after the opening was the cut to the
CWSA outro cards in every case.

  f_start  first frame that is not black (98th-percentile gray level above 20; a percentile, because some passes are
           a small picture on a black canvas, which a mean would call black)
  f_end    first frame of whatever follows the shot (exclusive end): the first hard cut, or the first black frame of a
           fade-out, at least --min-shot seconds after f_start (in-person exceptions: see multi_shot below)
Times are seconds from frame 0 of the file (t = frame / fps), so they match the contact sheets and the detection cache.

Flags in bounds_flag (empty = looks like the usual online pass):
  no_cut_whole_video  nothing ends the shot before the file ends; f_end = n_frames (whole video, check by eye)
  no_outro            a break was found but what follows it has no CWSA outro cards (white card / blue panel)
  short_shot          shot shorter than 20 s
  long_tail           more than 15 s of the file is after f_end (sponsor reel or a second shot; check by eye)
  inperson            stratum inperson: the structure differs between events, always check by eye
  multi_shot          (in-person only) the video is an edit of several shots/camera angles, or the first shot is short
                      or far from the outro: f_end is the cut into the CWSA outro (or the file end), and info.json
                      'shots' lists the shots inside the bounds; label each shot's camera view
  end_check           (other strata) the first break and the outro-based end disagree by more than 1 s
f_end is never later than the outro-based end (a shot that dissolves into the outro has no hard cut).
Frames are decoded by ffmpeg (scaled to 64x36 in the decoder) in file order, the same order cv2 reads them.
Also writes <info>/<id>/info.json with the profile summary (cuts, black runs) for make_sheets.py.
"""
import argparse, json, os, subprocess, sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from select_passes import read_passes, write_passes  # noqa: E402

W, H = 64, 36
BLACK = 20.0   # a frame is black when its 98th-percentile gray level is at or below this


def profile(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-fps_mode", "passthrough",
           "-vf", f"scale={W}:{H}:flags=area", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    lum, hists, white, blue = [], [], [], []
    for f in fr:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        lum.append(float(np.percentile(g, 98)))   # percentile, not mean: some passes sit in a small window on black
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]); cv2.normalize(h, h); hists.append(h)
        white.append(float(g.mean()) > 185)
        # the "follow us" panel: saturated mid blue over the right third (>= 60% of it; riding frames reach about 0.33)
        ph = cv2.cvtColor(np.ascontiguousarray(f[:, 42:]), cv2.COLOR_BGR2HSV)
        pm = (ph[..., 0] >= 100) & (ph[..., 0] <= 125) & (ph[..., 1] >= 120) & (ph[..., 2] >= 60) & (ph[..., 2] <= 200)
        blue.append(float(pm.mean()))
    diffs = [0.0] + [float(cv2.compareHist(hists[i - 1], hists[i], cv2.HISTCMP_BHATTACHARYYA)) for i in range(1, len(hists))]
    return fps, width, height, np.array(lum), np.array(diffs), np.array(white), np.array(blue)   # blue = panel fraction


def bounds(fps, lum, diffs, white, blue, min_shot):
    n = len(lum)
    nb = np.nonzero(lum > BLACK)[0]
    f_start = int(nb[0]) if len(nb) else 0
    med = float(np.median(diffs[1:])) if n > 1 else 0.0
    thr = max(0.35, 6 * med)
    cuts = [i for i in range(1, n) if diffs[i] > thr]
    lo = f_start + int(round(min_shot * fps))
    after_cut = [i for i in cuts if i >= lo]
    after_black = [i for i in range(lo, n) if lum[i] <= BLACK]
    cand = [x for x in (after_cut[:1] + after_black[:1])]
    f_end = min(cand) if cand else n
    how = "none" if not cand else ("cut" if after_cut and f_end == after_cut[0] else "black")
    return f_start, f_end, how, thr, cuts


def outro_cut(fps, lum, diffs, white, pf, cuts, lo):
    """Exclusive end of the content before the CWSA outro cards, or None when the file has no outro.
    Outro start = first frame (>= lo) that begins 0.5 s of the blue 'follow us' panel (panel fraction pf >= 0.6); if
    the panel never shows, 1 s of white card instead. Some uploads dissolve into the panel instead of cutting, so the
    start is moved back over frames where pf is still rising. The end is the earliest hard cut or black-run start in
    the 1.5 s before that, else the dissolve start."""
    n = len(lum)

    def first_run(mask, secs):
        k = max(1, int(round(secs * fps)))
        run = np.convolve(mask.astype(int), np.ones(k, int), "valid")
        return next((i for i in range(lo, len(run)) if run[i] == k), None)

    st = first_run(pf >= 0.6, 0.5)
    if st is not None:
        floor = max(lo, st - int(round(1.5 * fps)))      # a dissolve lasts well under 1.5 s
        while st > floor and pf[st - 1] >= 0.02 and pf[st - 1] < pf[st] - 0.01:
            st -= 1
    else:
        st = first_run(white, 1.0)
    if st is None:
        return None
    w0 = st - int(round(1.5 * fps))
    marks = [c for c in cuts if w0 <= c <= st] + [i for i in range(max(w0, 1), st + 1) if lum[i] <= BLACK < lum[i - 1]]
    return min(marks) if marks else st


def shots_between(fs, fe, cuts, lum, fps):
    edges = sorted({fs, fe} | {c for c in cuts if fs < c < fe} |
                   {i for i in range(max(fs, 1), fe) if lum[i] <= BLACK < lum[i - 1] or lum[i - 1] <= BLACK < lum[i]})
    return [[round(a / fps, 3), round(b / fps, 3)] for a, b in zip(edges[:-1], edges[1:]) if b - a >= 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", default="data/cwsa/passes.csv")
    ap.add_argument("--videos", default="data/raw/cwsa")
    ap.add_argument("--info", default="runs/cwsa_sheets")
    ap.add_argument("--min-shot", type=float, default=5.0)
    ap.add_argument("--only", default=None)
    ap.add_argument("--force", action="store_true", help="recompute even when <info>/<id>/info.json exists")
    ap.add_argument("--no-csv", action="store_true", help="only write info.json (use while download.py is still writing passes.csv)")
    a = ap.parse_args()
    rows = read_passes(a.passes)
    only = set(a.only.split(",")) if a.only else None
    for r in rows:
        if only and r["id"] not in only:
            continue
        v = Path(a.videos) / f"{r['id']}.mp4"
        if r.get("status") == "failed" or not v.exists():
            continue
        od = Path(a.info) / r["id"]; info_p = od / "info.json"
        if info_p.exists() and not a.force:
            I = json.load(open(info_p))
            r.update({"fps": f"{I['fps']:.5f}", "n_frames": I["n_frames"], "width": I["width"], "height": I["height"],
                      "f_start": I["f_start"], "f_end": I["f_end"], "t_start": f"{I['t_start']:.3f}",
                      "t_end": f"{I['t_end']:.3f}", "bounds_flag": I["bounds_flag"]})
            continue
        fps, w, h, lum, diffs, white, blue = profile(v)
        n = len(lum)
        f_start, f_end, how, thr, cuts = bounds(fps, lum, diffs, white, blue, a.min_shot)
        flags = []
        oc = outro_cut(fps, lum, diffs, white, blue, cuts, f_start + int(round(a.min_shot * fps)))
        if r["stratum"] == "inperson":
            # In-person uploads are often edited: several camera angles, a boat-camera shot among shore or drone shots,
            # sometimes a sponsor reel before the outro. Keep the first shot only when it is long and only a short
            # tail separates it from the outro; otherwise use the whole video up to the outro (or the file end).
            first_s = (f_end - f_start) / fps
            gap_s = ((oc if oc is not None else n) - f_end) / fps
            if not (how != "none" and first_s >= 30 and gap_s <= 25):
                f_end = oc if oc is not None else n
                how = "outro" if oc is not None else "none"
                flags.append("multi_shot")
            elif oc is not None and oc < f_end:
                f_end, how = oc, "outro"     # the shot dissolves into the outro
        elif oc is not None:
            if abs(oc - f_end) > fps:
                flags.append("end_check")   # first break and outro-based end disagree by more than 1 s
            if oc < f_end:
                f_end, how = oc, "outro"
        if how == "none":
            flags.append("no_cut_whole_video")
        else:
            tail = slice(f_end, n)
            if not (white[tail].any() or (blue[tail] >= 0.6).any()):
                flags.append("no_outro")
        if (f_end - f_start) / fps < 20:
            flags.append("short_shot")
        if (n - f_end) / fps > 15:
            flags.append("long_tail")
        if r["stratum"] == "inperson":
            flags.append("inperson")
        r.update({"fps": f"{fps:.5f}", "n_frames": n, "width": w, "height": h, "f_start": f_start, "f_end": f_end,
                  "t_start": f"{f_start / fps:.3f}", "t_end": f"{f_end / fps:.3f}", "bounds_flag": " ".join(flags)})
        black_runs, i = [], 0
        while i < n:
            if lum[i] <= BLACK:
                j = i
                while j < n and lum[j] <= BLACK: j += 1
                black_runs.append([round(i / fps, 2), round(j / fps, 2)]); i = j
            else:
                i += 1
        od.mkdir(parents=True, exist_ok=True)
        json.dump({"id": r["id"], "path": str(v.resolve()), "fps": fps, "n_frames": n, "duration_s": round(n / fps, 3),
                   "width": w, "height": h, "f_start": f_start, "f_end": f_end, "t_start": round(f_start / fps, 3),
                   "t_end": round(f_end / fps, 3), "end_by": how, "cut_threshold": round(thr, 3),
                   "cuts": [[round(c / fps, 3), round(float(diffs[c]), 3)] for c in cuts], "black_runs": black_runs,
                   "outro_white_from": next((round(i / fps, 2) for i in range(f_end, n) if white[i]), None),
                   "outro_cut_t": None if oc is None else round(oc / fps, 3),
                   "shots": shots_between(f_start, f_end, cuts, lum, fps),
                   "bounds_flag": " ".join(flags)}, open(info_p, "w"), indent=1)
        print(f"{r['id']:12s} {r['stratum']:17s} dur {n / fps:6.2f} start {f_start / fps:5.2f} end {f_end / fps:6.2f} by {how:5s} "
              f"shot {(f_end - f_start) / fps:5.1f}s  {' '.join(flags)}", flush=True)
    if not a.no_csv:
        write_passes(a.passes, rows)


if __name__ == "__main__":
    main()
