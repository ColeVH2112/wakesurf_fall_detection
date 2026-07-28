# wakesurf_fall_detection

Real-time rider fall detection for wake surfing, from a boat's own cameras.
A small object detector finds the rider, a tracker follows them through spray,
and a temporal state machine that models the lifecycle of a run
(deep-water start → riding → fall → swimmer → pickup) decides when to alert
the driver. Track *loss* is treated as fall evidence, not failure — a fallen
rider disappears into splash and reappears as a shrinking swimmer while the
boat pulls away.

Full design rationale, prior-art research, and roadmap:
**[fall_detection_brief.md](fall_detection_brief.md)** (also as
[PDF](fall_detection_brief.pdf)).

```
capture ──▶ detector ──▶ tracker ──▶ features ──▶ event state machine ──▶ alert + clip
            YOLO-class    ByteTrack   per-track     IDLE→STARTING→RIDING
            nano/small    (2-pass     confs/box     →FALL_SUSPECTED→RIDER_DOWN
            fine-tuned    IoU assoc)  dynamics      →RECOVERY
```

## Setup

Prerequisites: Python ≥3.11 and ffmpeg (`brew install ffmpeg`) — ffmpeg is
needed by the scene-splitting and download steps.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                      # core logic tests — run without any video/GPU deps
```

## Run the pipeline on a video

```bash
python -m wakesurf_fall_detection.pipeline path/to/clip.mp4 --save annotated.mp4
python -m wakesurf_fall_detection.pipeline path/to/clip.mp4 --show   # live window
```

Phase 1 uses stock YOLOv8n `person` detections with a geometry heuristic to
split rider vs swimmer; Phase 2 swaps in fine-tuned weights
(`rider_up` / `person_in_water` / `board_loose`) via `configs/default.yaml`
with no code changes.

Every `rider_down` alert fires the configured alert sink (macOS chime,
Linux `aplay`/`paplay`, terminal bell, or an arbitrary command for a GPIO
buzzer / NMEA send — `alerts.sink` in the config) and auto-saves a clip with
12 s pre-roll + 6 s post-roll to `alerts/` — review footage that doubles as
future training data. Clip buffering and splash analysis only run while a
run is active, so idle fleet-hours cost nothing beyond detection.

**Rider identity:** once riding is confirmed, the pipeline locks onto that
person's track. If the rider vanishes, the system reports absence (fall
evidence) rather than promoting a passenger to "primary"; a re-detected
track near the rider's last position inherits the lock.

**Fixed-camera installs:** set `detector.roi` (normalized tow-zone box) to
crop inference to where the rider actually is — measured 1.7× faster on this
Mac, larger gains on compute-bound edge boards — and to confine rider
election to the tow zone. Live sources (`rtsp://...`, webcam index) use
wall-clock time automatically so dropped frames can't desync the thresholds.

## Evaluate against labeled timelines

```bash
python -m wakesurf_fall_detection.evaluate data/clips \
    --timelines data/labels/timelines.csv
```

Runs the pipeline over every video that has a timeline and prints per-video
and overall event metrics (recall / false alarms per hour / latency).

## Data pipeline (Phase 0)

```bash
# 1. Fill data/sources.csv with YouTube videos (split assigned per channel!)
python scripts/download_videos.py          # → data/raw/
python scripts/split_scenes.py             # → data/clips/   (per-scene clips)
python scripts/sample_frames.py            # → data/frames/  (uniform + high-motion)
python scripts/prelabel.py                 # → data/labels/prelabels/ (YOLO format)
# 2. Correct pre-labels in CVAT / Label Studio / Roboflow (docs/label_spec.md)
# 3. Annotate event timelines (fall timestamps) → data/labels/timelines.csv
```

## Evaluation

Event-level metrics are the product metrics (brief §8): event recall,
false alarms per riding-hour, median alert latency.
Targets: **≥95% recall · ≤1 false alarm per outing · ≤2 s latency.**

```python
from wakesurf_fall_detection import evaluate_events, load_timelines
timelines = load_timelines("data/labels/timelines.csv")
tl = timelines["my_video"]
metrics = evaluate_events(alert_times, tl.falls, tl.riding_seconds)
print(metrics.summary())
```

## Repo layout

```
src/wakesurf_fall_detection/
├── detector.py        # Ultralytics wrapper (stock person → fine-tuned classes)
├── tracker.py         # ByteTrack wrapper + dependency-free SimpleIoUTracker
├── features.py        # per-frame FrameFeatures (confs, box dynamics, splash)
├── state_machine.py   # the temporal event state machine (the heart)
├── metrics.py         # event-level evaluation + timeline loading
├── pipeline.py        # video → events CLI (alerts, auto-clips)
├── evaluate.py        # batch evaluation CLI against labeled timelines
├── clips.py           # rolling pre/post-roll alert clip buffer
└── viz.py             # overlay rendering
scripts/               # data pipeline: download / scene-split / sample / prelabel
configs/default.yaml   # detector, tracker, and state-machine parameters
docs/label_spec.md     # box classes + event timeline annotation rules
tests/                 # state machine, metrics, tracker (pure-Python, fast)
```

## Roadmap (brief §12)

- [x] Phase 0 scaffold: data tooling, state machine, eval harness
- [ ] Phase 0: curate first 50 source videos, label spec dry-run
- [ ] Phase 1: stock-detector baseline, measure event metrics on held-out clips
- [ ] Phase 2: fine-tune detector on custom classes (Modal), active-learning round
- [ ] Phase 3: real-time Mac demo (CoreML), alert UX, auto-clips
- [ ] Phase 4: real boat footage, transom-cam experiments, temporal classifier
- [ ] Phase 5: Jetson port (TensorRT INT8), measured benchmarks, OEM pitch pack

## Safety framing

Advisory aid only — a "digital spotter" that backs up the legally required
human observer. Not a certified safety device; alerts are indications for the
driver to confirm (the posture ISO 21195 mandates even for ship-scale MOB
systems).
