"""Download source videos listed in data/sources.csv into data/raw/.

    python scripts/download_videos.py [data/sources.csv]

Rows with download=no are skipped. Videos land as data/raw/<video_id>.mp4;
existing files are not re-downloaded.
"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

RAW_DIR = Path("data/raw")


def main(sources_csv: str = "data/sources.csv") -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with open(sources_csv, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("url", "").strip()]

    todo = [r for r in rows if r.get("download", "yes").strip().lower() != "no"]
    print(f"{len(todo)} videos to fetch ({len(rows) - len(todo)} skipped)")

    failures = []
    for row in todo:
        url = row["url"].strip()
        vid = row.get("video_id", "").strip() or "%(id)s"
        out_tmpl = str(RAW_DIR / f"{vid}.%(ext)s")
        # Only complete files count — .part/.ytdl are interrupted downloads
        # that yt-dlp should resume, not finished videos.
        done = [
            p for p in RAW_DIR.glob(f"{vid}.*")
            if p.suffix.lower() not in {".part", ".ytdl", ".tmp"}
        ]
        if vid != "%(id)s" and done:
            print(f"  already have {vid}, skipping")
            continue
        cmd = [
            sys.executable, "-m", "yt_dlp",
            "-f", "bv*[height<=1080][ext=mp4]+ba/b[height<=1080]",
            "--merge-output-format", "mp4",
            "-o", out_tmpl,
            url,
        ]
        print(f"  downloading {url}")
        result = subprocess.run(cmd)
        if result.returncode != 0:
            failures.append(url)

    if failures:
        print(f"\n{len(failures)} failed:")
        for url in failures:
            print(f"  {url}")
        sys.exit(1)
    print("done")


if __name__ == "__main__":
    main(*sys.argv[1:])
