"""Contact sheets for labelling CWSA passes, from the bounds pass_bounds.py wrote to runs/cwsa_sheets/<id>/info.json.

usage: python scripts/cwsa/make_sheets.py [--passes data/cwsa/passes.csv] [--sheets runs/cwsa_sheets] [--only ID,ID] [--force]

Per pass, into runs/cwsa_sheets/<id>/:
  overview.jpg      one tile every 2 s over the whole shot (t_start .. last frame before the cut), 6 columns
  start.jpg         the first 4 s of the shot at 0.25 s steps
  end_1.jpg end_2.jpg  the last 6 s before the cut at 0.1 s steps (30 tiles each); the final tile is the last frame
                    before the cut (frame f_end - 1)
When info.json lists more than one shot inside the bounds (multi-shot in-person edits), the first tile of each new shot
gets a red frame and "NEW SHOT". Every tile carries the ABSOLUTE video time in seconds (frame / fps, from frame 0 of the file) in large type, with the
frame number in small type under it. Sheets are 6 x 280 px = 1680 px wide. Frames are decoded once, in file order.
For a closer look at one frame at full resolution: scripts/cwsa/grab.py <id> <t_seconds> <out.jpg> [--crop x1 y1 x2 y2]
"""
import argparse, json, sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from select_passes import read_passes  # noqa: E402

COLS, TW = 6, 280
TH = TW * 9 // 16
HEAD = 44


def tile(frame, t, f):
    h, w = frame.shape[:2]
    s = min(TW / w, TH / h)
    r = cv2.resize(frame, (max(int(w * s), 1), max(int(h * s), 1)), interpolation=cv2.INTER_AREA)
    c = np.zeros((TH, TW, 3), np.uint8)
    y0, x0 = (TH - r.shape[0]) // 2, (TW - r.shape[1]) // 2
    c[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    label = f"{t:.2f}s"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
    cv2.rectangle(c, (0, 0), (tw + 10, 50), (0, 0, 0), -1)
    cv2.putText(c, label, (5, th + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(c, f"f{f}", (5, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.rectangle(c, (0, 0), (TW - 1, TH - 1), (60, 60, 60), 1)
    return c


def sheet(tiles, title, out):
    rows = -(-len(tiles) // COLS)
    sh = np.full((HEAD + rows * TH, COLS * TW, 3), 25, np.uint8)
    cv2.putText(sh, title, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    for j, tl in enumerate(tiles):
        r, c = divmod(j, COLS)
        sh[HEAD + r * TH:HEAD + (r + 1) * TH, c * TW:(c + 1) * TW] = tl
    cv2.imwrite(str(out), sh, [cv2.IMWRITE_JPEG_QUALITY, 88])


def public_flags(I):
    """bounds flags without 'inperson', so a sheet does not reveal the selection stratum to annotators"""
    return " ".join(f for f in I.get("bounds_flag", "").split() if f != "inperson")


def plan(I):
    fps, fs, fe = I["fps"], I["f_start"], I["f_end"]
    last = fe - 1
    ov = sorted({min(fs + int(round(k * 2.0 * fps)), last) for k in range(int((last - fs) / fps / 2.0) + 1)} | {last})
    st = sorted({min(fs + int(round(k * 0.25 * fps)), last) for k in range(17)})
    en = [max(last - int(round((59 - k) * 0.1 * fps)), fs) for k in range(60)]
    return {"overview": ov, "start": st, "end_1": en[:30], "end_2": en[30:]}


def make(I, od):
    p = plan(I)
    need = set(f for v in p.values() for f in v)
    cap = cv2.VideoCapture(I["path"])
    got, i, top = {}, 0, max(need)
    while i <= top:
        if not cap.grab():
            break
        if i in need:
            ok, f = cap.retrieve()
            if ok:
                got[i] = tile(f, i / I["fps"], i)
        i += 1
    cap.release()
    fps = I["fps"]
    head = f"{I['id']}  shot {I['t_start']:.2f}-{I['t_end']:.2f}s (cut at {I['t_end']:.2f})"
    names = {"overview": f"OVERVIEW every 2 s", "start": "START first 4 s, 0.25 s steps",
             "end_1": "END part 1 of 2, 0.1 s steps", "end_2": "END part 2 of 2, 0.1 s steps (last tile = last frame before cut)"}
    # shot boundaries inside the pass (hard cuts, starts of shots after black) -> red frame + "NEW SHOT" on the first
    # tile at or after each boundary, so multi-shot in-person edits show where the camera angle changes
    bnd = sorted({int(round(a * fps)) for a, _ in I.get("shots", [])[1:]})
    out = []
    for k, frames in p.items():
        tl = []
        prev = -1
        for f in frames:
            if f not in got:
                continue
            t = got[f]
            if any(prev < b <= f for b in bnd):
                t = t.copy()
                cv2.rectangle(t, (0, 0), (TW - 1, TH - 1), (0, 0, 255), 5)
                cv2.putText(t, "NEW SHOT", (TW - 120, TH - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
            tl.append(t); prev = f
        if not tl:
            continue
        t0, t1 = frames[0] / fps, frames[-1] / fps
        fn = od / f"{k}.jpg"
        sheet(tl, f"{names[k]}  |  {t0:.2f}-{t1:.2f}s  |  {head}  {public_flags(I)}", fn)
        out.append(str(fn.resolve()))
    missing = len(need - set(got))
    return out, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", default="data/cwsa/passes.csv")
    ap.add_argument("--sheets", default="runs/cwsa_sheets")
    ap.add_argument("--only", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    only = set(a.only.split(",")) if a.only else None
    ids = [r["id"] for r in read_passes(a.passes) if r.get("status") != "failed"]
    if only:
        ids = [i for i in ids if i in only] + sorted(only - set(ids))
    for vid in ids:
        od = Path(a.sheets) / vid
        ip = od / "info.json"
        if not ip.exists():
            continue
        if (od / "end_2.jpg").exists() and not a.force:
            continue
        I = json.load(open(ip))
        out, missing = make(I, od)
        print(vid, len(out), "sheets", f"MISSING {missing} frames" if missing else "", flush=True)


if __name__ == "__main__":
    main()
