"""Download the training-pool passes (data/cwsa/train_pool.csv) into data/raw/cwsa_pool/<id>.mp4.

usage: .venv/bin/python scripts/train/download_pool.py [--target 80] [--sleep 5] [--max-tries 2] [--only ID,ID]
                                                       [--fallback-python PY]

Same yt-dlp settings as scripts/cwsa/download.py (its fetch() is imported: video only, <=1080p, <=30 fps, mp4,
--continue, node as JS runtime, optional fallback interpreters via --fallback-python or YTDLP_FALLBACK_PYTHON).
Unlike download.py, a fallback interpreter is tried FIRST (the venv's yt-dlp 2026.07.04 got HTTP 403 part-way
through the first pool videos; 2026.10.26 did not). To get a newer yt-dlp without touching the project venv:
    python3 -m venv /tmp/ytdlp-venv && /tmp/ytdlp-venv/bin/pip install "yt-dlp==2026.10.26"
    YTDLP_FALLBACK_PYTHON=/tmp/ytdlp-venv/bin/python .venv/bin/python scripts/train/download_pool.py --target 80
(any yt-dlp release new enough to download the videos works; 2026.10.26 is the one used here). One video at a time with --sleep seconds between requests; requests carry only the public video id.
Rows with status selected are downloaded in file order. A failed row becomes status=failed and, while fewer than
--target rows are usable (downloaded, or bounded by pool_bounds.py), the next reserve row of the same group is
promoted (online when the group has no reserve left), skipping riders already used twice.
Stops early after --stop-after consecutive failures (a sign of rate limiting): rerun later to resume.
"""
import argparse, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pool_common import ROOT, CWSA_SCRIPTS, POOL_CSV, POOL_VIDEOS, name_key, same_rider, read_pool, write_pool  # noqa

sys.path.insert(0, str(CWSA_SCRIPTS))
from download import fetch, PY  # noqa: E402

USABLE = {"downloaded", "bounded"}


def promote(rows, group, max_per_rider=2):
    used = [name_key(r["rider"]) for r in rows if r["status"] not in ("reserve", "failed", "unusable")]
    for g in (group, "online"):
        for r in rows:
            if r["group"] == g and r["status"] == "reserve" and \
                    sum(same_rider(name_key(r["rider"]), u) for u in used) < max_per_rider:
                r["status"] = "selected"
                return r
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(POOL_CSV))
    ap.add_argument("--out", default=str(POOL_VIDEOS))
    ap.add_argument("--target", type=int, default=80)
    ap.add_argument("--sleep", type=float, default=5.0)
    ap.add_argument("--max-tries", type=int, default=2)
    ap.add_argument("--stop-after", type=int, default=4)
    ap.add_argument("--only", default=None)
    ap.add_argument("--fallback-python", action="append", default=None)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = read_pool(a.pool)
    fb = a.fallback_python or ([os.environ["YTDLP_FALLBACK_PYTHON"]] if os.environ.get("YTDLP_FALLBACK_PYTHON") else [])
    # the fallback (newer yt-dlp) goes first: the venv's 2026.07.04 got HTTP 403 part-way on the first pool videos
    pythons = [p for p in fb if os.path.exists(p)] + [PY]
    only = set(a.only.split(",")) if a.only else None
    fails = 0
    while True:
        usable = sum(r["status"] in USABLE for r in rows)
        todo = [r for r in rows if r["status"] == "selected" and (not only or r["id"] in only)]
        if not todo:
            if only or usable >= a.target:
                break
            if promote(rows, "online") is None:
                print("no reserve left", flush=True)
                break
            continue
        r = todo[0]
        ok, msg = fetch(r["id"], out, a.max_tries, pythons)
        print(("ok  " if ok else "FAIL"), r["group"], r["id"], msg, flush=True)
        r["status"] = "downloaded" if ok else "failed"
        fails = 0 if ok else fails + 1
        if not ok and not only:
            nxt = promote(rows, r["group"])
            print("  replacement", nxt and nxt["id"], "for", r["id"], flush=True)
        write_pool(rows, a.pool)
        if fails >= a.stop_after:
            print(f"{fails} failures in a row: stopping (rate limit?). Rerun later to resume.", flush=True)
            break
        if msg != "have":
            time.sleep(a.sleep)
    write_pool(rows, a.pool)
    print("usable", sum(r["status"] in USABLE for r in rows), "of target", a.target, flush=True)


if __name__ == "__main__":
    main()
