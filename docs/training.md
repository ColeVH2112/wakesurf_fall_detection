# Training the rider check

The rider check is the part of the system that was trained for this project: three small networks that
look at one person and say how likely it is that this person is up and riding. This page covers how to
train them, how to tune them to one camera, and what data there is. How well they do is in
[evaluation.md](evaluation.md).

The trained networks are in the repo (`models/rider_check.pt`). The videos are not, so training again
needs the footage.

## Do you have to label footage from your own boat?

Not if the whole rider is in the picture. Three tower cameras, each scored by networks trained without
the sessions from that lake, alert 72 of 73 falls. Training further on one labeled half of each session
and scoring the other half gave 73, with 4 false alarms during rides in place of 3.

It helps if your camera shows riders in a way the networks have not seen. With the bottom of those
pictures cut away, so that three rider boxes in four had lost their feet, one labeled half session (13 to
20 minutes) took it from 61 to 69 falls of 73 and from 35 to 22 false alarms during rides. Most of the
false alarms that remain come from moments when the rider has left the picture, so aim the camera first.
(This test used stored crops, so it starts one fall and two false alarms away from the numbers under
"Placing the camera" in the [README](../README.md#placing-the-camera).)

You only note when each ride begins and ends. The steps are in
[Tune it to one camera](#tune-it-to-one-camera).

Every alarm saves a clip in `alerts/`, so you can see whether your camera keeps making the same
mistake.

## Train it

The networks learn from the ride times in the labels: when somebody is up, from when to when. No box is
drawn by hand. `extract_crops.py` cuts every person the detector found out of the videos you name, and
`label_crops.py` works out from the ride times which of them is the rider.

```bash
PY=.venv/bin/python
$PY scripts/rider/extract_crops.py VIDEO ...
$PY scripts/rider/label_crops.py
$PY scripts/rider/train.py --name s --streams-only --steps 800
$PY scripts/rider/train.py --name a --steps 1500 --seed 1
$PY scripts/rider/train.py --name b --steps 1500 --seed 2 --bars 0.5 --cut 0.2 --erase 0.2
$PY scripts/rider/export.py runs/rider/models/{s,a,b}.pt --out models/rider_check.pt
```

`make_folds.py` and `train.py --fold` leave out one lake at a time, which is how the held-out numbers
were made. The commands are in [evaluation.md](evaluation.md#held-out-results).

## Tune it to one camera

This starts from the three shipped networks as separate files (`runs/rider/models/ship-*.pt`) and takes
half of every training step from the crops of the original videos (`runs/rider/crops/`). Both are on the
Mac this was built on and not in git.

Take a video of 20 minutes or more with a dozen rides and note when each ride begins and ends, in
seconds. Add it to the `windows` in `data/labels/eval/streams.labels.json`. `fps`, `frames` and
`duration_s` have to match the file, and `end_type` is `wipeout`, `deliberate_drop` or `left_frame` (the
rider rode out of the picture):

```json
{"id": "mycam", "video_id": "mycam", "title": "my camera", "camera": "", "role": "own",
 "path": "data/raw/own/mycam.mp4", "start_s_in_stream": 0, "fps": 15, "frames": 18000, "duration_s": 1200,
 "rides": [{"ride": 1, "start_t": 72.4, "start_kind": "deep_water_start_seen",
            "end_t": 82.3, "end_type": "wipeout", "fall_confidence": "high"}]}
```

Then find the people in the video and let `label_crops.py` work out which one is the rider. The first
command says that the new video has no detections yet, and the second one makes them:

```bash
PY=.venv/bin/python; C=runs/cache/yolo11s-960
$PY scripts/cwsa/build_stream_segments.py --cache $C
$PY -m wakesurf_fall_detection.evalkit cache --tag yolo11s-960 --weights yolo11s.pt --imgsz 960 --dataset streamsown
$PY scripts/rider/extract_crops.py mycam
$PY scripts/rider/score.py models/rider_check.pt mycam --name before
$PY scripts/rider/label_crops.py mycam --scores $C/rider/before --sheets runs/rider/sheets_own
```

Look at `runs/rider/sheets_own/mycam_rider.jpg`. Every picture in it must show the rider. Then train the
shipped networks 300 steps further and put them into one file:

```bash
PY=.venv/bin/python; M=runs/rider/models; OWN=(--own mycam --steps 300 --lr 1.5e-4)
$PY scripts/rider/train.py --name own-s --init $M/ship-s.pt "${OWN[@]}" --streams-only
$PY scripts/rider/train.py --name own-a --init $M/ship-a.pt "${OWN[@]}"
$PY scripts/rider/train.py --name own-b --init $M/ship-b.pt "${OWN[@]}" --bars 0.5 --cut 0.2 --erase 0.2
$PY scripts/rider/export.py $M/own-s.pt $M/own-a.pt $M/own-b.pt --out models/own.pt
```

To use the file, set `rider_check.weights` to `models/own.pt` in the config. On this Mac the commands
together should take about a quarter of an hour for a video of 20 minutes.

## Data and labels

The labels in git are:

| set | what it is |
|---|---|
| `clips` | 106 shots from YouTube fall compilations, 43 falls, mostly handheld |
| `cwsa`, `cwsa2dev`, `cwsa2test` | 136 single passes from the Competitive Wake Surf Association's online contests, filmed from the towing boat, about 108 riding minutes. Most are handheld |
| `streamsdev` to `streamsdev7` | Twelve 40-minute windows of CWSA live streams from a camera on the boat, at eight venues. Seven are whole sessions: starts, falls, swimmers, pickups, an idle boat. The others are produced broadcasts, split into their boat-camera stretches. 209 falls |

The streams are the closest footage to a real install and carry most of the fall evidence.
`cwsa2test` and `streamstest6` (no file yet) are sealed test sets. They load only when named
and are meant to be scored once with settings frozen beforehand. A stream set that has been
scored once is renamed and joins the tuning sets (`streamsdev2` to `streamsdev5` and
`streamsdev7` started that way).

To add labels by hand, edit `data/labels/eval/cwsa2.labels.json` (passes) or
`data/labels/eval/streams.labels.json` (sessions) and rebuild the segment files with
`scripts/cwsa/build_segments.py` or `scripts/cwsa/build_stream_segments.py`. The schema is in
[data/labels/eval/README.md](../data/labels/eval/README.md).

Tools:

- `scripts/cwsa/`: choose, download and bound CWSA passes, make contact sheets for labeling,
  build segment files, cut the fade to black that ends each pass, split passes by rider.
- `scripts/rider/`: train and score the rider check.
- `scripts/train/`: label-free fine-tuning of the detector (a large teacher model
  pseudo-labels the rider, then a small model is trained). Kept for reference.
- `scripts/eval/`: detector statistics from a cache (`detector_stats.py`) and the learned
  trigger experiment (`learned_trigger.py`).
- `scripts/*.py`: the original YouTube download, scene split, frame sampling and pre-label
  steps.
