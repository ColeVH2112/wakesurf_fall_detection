"""Download the selected CWSA passes (video only, <=1080p, <=30 fps, mp4) into data/raw/cwsa/<id>.mp4.

usage: python scripts/cwsa/download.py [--passes data/cwsa/passes.csv] [--out data/raw/cwsa] [--sleep 4] [--only ID,ID]
                                       [--no-replace] [--max-tries 2]

Polite: one video at a time, --sleep seconds between requests, existing files are skipped, partial downloads resume
(yt-dlp --continue). Requests carry only the public video id.
On failure (after --max-tries attempts) the row is marked status=failed and the next unused candidate of the SAME
stratum (see select_passes.candidate_lists) is appended with replaces=<failed id> and downloaded in turn.
Status per row: downloaded | failed. Log lines go to stdout.

yt-dlp runs as the project venv's module with --js-runtimes node (node on PATH). The venv's yt-dlp 2026.07.04 gets
HTTP 403 part-way through some larger downloads (seen on in-person passes). When that happens the same request is retried
(resuming the .part file) with each interpreter given by --fallback-python (repeatable; default: the env var
YTDLP_FALLBACK_PYTHON if set), which should have a newer yt-dlp, e.g. 2026.10.26. Retry: --max-tries per interpreter.
"""
import argparse, os, shutil, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from select_passes import candidate_lists, read_passes, write_passes, DEFAULT_SEED  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / ".venv/bin/python")
FMT = "bv*[height<=1080][fps<=30][ext=mp4]/bv*[height<=1080][fps<=30]"


def fetch(vid, out_dir, tries, pythons):
    dst = out_dir / f"{vid}.mp4"
    if dst.exists() and dst.stat().st_size > 0:
        return True, "have"
    err = ""
    for k, py in enumerate(pythons):
        ok, err = fetch_with(py, vid, out_dir, dst, tries)
        if ok:
            return True, "ok" if k == 0 else f"ok (fallback {py})"
    return False, err


def fetch_with(py, vid, out_dir, dst, tries):
    cmd = [py, "-I", "-m", "yt_dlp", "--no-playlist", "-q", "--no-warnings", "--continue", "--no-overwrites",
           "-f", FMT, "--remux-video", "mp4", "-o", str(out_dir / "%(id)s.%(ext)s"), "--", vid]
    if shutil.which("node"):
        cmd[4:4] = ["--js-runtimes", "node"]
    err = ""
    for k in range(tries):
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=str(out_dir))
        if p.returncode == 0 and dst.exists():
            return True, "ok"
        err = (p.stderr or p.stdout).strip().splitlines()[-1:] or ["no output"]
        err = err[0][:200]
        time.sleep(10 * (k + 1))
    return False, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", default="data/cwsa/passes.csv")
    ap.add_argument("--out", default="data/raw/cwsa")
    ap.add_argument("--channel", default="data/cwsa/channel_videos.csv")
    ap.add_argument("--eval", default="data/labels/eval/cwsa.segments.json")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--sleep", type=float, default=4.0)
    ap.add_argument("--max-tries", type=int, default=2)
    ap.add_argument("--only", default=None)
    ap.add_argument("--no-replace", action="store_true")
    ap.add_argument("--fallback-python", action="append", default=None)
    a = ap.parse_args()
    out_dir = Path(a.out).resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_passes(a.passes)
    cands = candidate_lists(a.channel, a.eval, a.seed)
    fb = a.fallback_python or ([os.environ["YTDLP_FALLBACK_PYTHON"]] if os.environ.get("YTDLP_FALLBACK_PYTHON") else [])
    pythons = [PY] + [p for p in fb if os.path.exists(p)]
    print("yt-dlp interpreters:", pythons, flush=True)
    only = set(a.only.split(",")) if a.only else None
    i = 0
    while i < len(rows):
        r = rows[i]; i += 1
        if only and r["id"] not in only:
            continue
        if r.get("status") == "failed":
            continue
        ok, msg = fetch(r["id"], out_dir, a.max_tries, pythons)
        print(("ok  " if ok else "FAIL"), r["stratum"], r["id"], msg, flush=True)
        r["status"] = "downloaded" if ok else "failed"
        if not ok and not a.no_replace:
            used = {x["id"] for x in rows}
            nxt = next((c for c in cands[r["stratum"]] if c["id"] not in used), None)
            if nxt is None:
                print("  no replacement left in", r["stratum"], flush=True)
            else:
                rows.append({"id": nxt["id"], "stratum": r["stratum"], "rank": cands[r["stratum"]].index(nxt),
                             "duration_s": nxt["duration_s"], "year": nxt["year"], "skim": nxt["skim"],
                             "title": nxt["title"], "status": "selected", "replaces": r["id"]})
                print("  replacement", nxt["id"], "for", r["id"], flush=True)
        write_passes(a.passes, rows)
        if msg != "have":
            time.sleep(a.sleep)
    n = {}
    for r in rows:
        n.setdefault(r["stratum"], {}).setdefault(r.get("status", ""), 0)
        n[r["stratum"]][r.get("status", "")] += 1
    print(n)


if __name__ == "__main__":
    main()
