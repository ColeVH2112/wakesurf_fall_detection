# Data directory

Media files are gitignored; only `sources.csv`, `cwsa/`, `labels/`, and this README are tracked.

```
data/
├── sources.csv    # tracked: YouTube source list (url, video_id, channel, split, download, notes)
├── cwsa/          # tracked: lists of CWSA videos, passes and streams (scripts/cwsa/)
├── raw/           # ignored: downloaded videos            (scripts/download_videos.py)
├── clips/         # ignored: scene-split clips            (scripts/split_scenes.py)
├── frames/        # ignored: sampled frames               (scripts/sample_frames.py)
└── labels/        # tracked: box labels + event timelines (scripts/prelabel.py + manual review)
    ├── eval/      # ground truth of the evaluation sets (see eval/README.md)
    ├── prelabels/ # model-assisted YOLO-format pre-labels awaiting correction
    └── timelines.csv  # event timelines (see docs/label_spec.md)
```

Rules that keep the dataset honest (brief §6.2):
- **Assign `split` per channel, not per video** — same channel = same boats,
  water, camera habits; splitting a channel across train/test leaks.
- Keep every fall clip even if blurry/backlit — hard positives are the point.
- Note anything unusual (night, rain, crowded water) in `notes`; those become
  eval slices later.
