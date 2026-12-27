# Evaluation

`wakesurf_fall_detection.evalkit` replays labeled footage through the same
`DetectionSession` a live run uses, from cached detections and cached rider scores, and scores
the events against the labels in `data/labels/eval/` (schema and limits in that folder's
README). Run everything from the repo root with the project venv:

```sh
PY=.venv/bin/python
```

## Datasets

| name | use | what it is |
|---|---|---|
| `clips` | tuning | 106 shots from YouTube fail compilations, 43 falls, handheld, 2 riding minutes |
| `cwsa` | tuning | 20 competition passes filmed from the towing boat, 18 riding minutes |
| `cwsa2dev` | tuning | 58 more passes by other riders, 44 riding minutes, 28 falls |
| `streamsdev` | tuning | 2 whole 40-minute sessions from a boat-mounted camera, 35 rides, 35 falls |
| `streamsdev2` | tuning | 1 whole 40-minute session from another venue and camera, 16 falls (one of them found on 2026-12-27). It was the sealed test until it was scored once (see the end of this page) |
| `cwsa2test` | **sealed, used once** | 58 passes by riders who are in no other set |
| `streamsdev3` | tuning | 2 whole 40-minute sessions from two more venues, 27 falls. It was the second sealed test until it was scored once (see the end of this page) |
| `streamsdev4` | tuning | the third sealed test until it was scored once: 1 whole 40-minute session from a later part of the `streamsdev3` river stream (14 falls) and 20 boat-camera stretches of a produced broadcast from the `streamsdev3` lake event (9 falls) |
| `streamsdev5` | tuning | the fourth sealed test until it was scored once: 44 boat-camera stretches of two produced broadcasts from two more venues (a river in Seoul and a river near Tokyo), filmed by an operated camera that is zoomed on the rider, 35 falls |
| `streamsdev6` | tuning | 4 boat-camera stretches (38 of 40 minutes) from a camera fixed high on the tower, at Lake Pleasant in Arizona, 25 falls |
| `streamsdev7` | tuning | the fifth sealed test until it was scored once: tower cameras at two more lakes, one for 40 minutes without a cut and one in 13 stretches, 48 falls |
| `streamstest6` | **sealed test** | the name reserved for the next unseen sessions. No file yet |

The sealed sets are for one final check with settings frozen beforehand. They load only when
they are named, a run on them prints a warning, and a sweep never ranks on them. If you change
a setting because of a sealed result, that result is no longer a fair estimate.

The streams are the only footage that shows a whole session: deep-water starts, riders
waiting in the water, pickups, an idle boat, and long footage after every fall. The passes
are cut right after the fall, so they measure early warnings and false alarms while riding,
and say little about confirmed alerts.

## 1. Cache detections and rider scores

```sh
$PY -m wakesurf_fall_detection.evalkit cache --tag yolo11s-960 --weights yolo11s.pt --imgsz 960
$PY -m wakesurf_fall_detection.evalkit cache --tag yolov8n-960 --weights yolov8n.pt --imgsz 960
```

The tag names a detector cache. A replay takes its boxes from the cache named by `--tag`, not
from `detector.weights` in the config, so give `run` the tag of the detector you mean.

`cache` runs the model (device `mps` by default, `--device` to change it) over every video in
every tuning set and writes `runs/cache/<tag>/<video_id>.json`, keeping boxes down to
`--conf-floor 0.05`. Existing files are skipped. `--dataset cwsa` or `--only <id> ...` limit it,
and a sealed set is cached only when it is named. A fine-tuned model gets its own tag, for
example `--tag ft1-960 --weights models/ft1/best.pt`.
The tracker only follows the classes `person`, `rider_up` and `person_in_water`, so if the model
uses other names, replay it with `run --class-map '{"rider": "person"}'` (and optionally
`--keep person,surfboard` to drop the rest). A run warns when a video's cache has no class the
tracker follows.

The current design also needs the rider check's score of every person box:

```sh
$PY scripts/rider/score.py models/rider_check.pt --name shipped --dataset streamsdev7
```

This reads the cached boxes, crops them from the video and writes
`runs/cache/yolo11s-960/rider/shipped/<video_id>.npy`. The tag `yolo11s-960+shipped` then means
these boxes with these scores. A 40-minute session takes about a minute and 1 GB of memory on this
Mac.

The shipped networks were trained on the clips, the passes and `streamsdev` to `streamsdev6`, so
their score on those sets is far too good. The tag `yolo11s-960+final` holds the scores of networks
that never saw the lake ("Held-out results" below). Use `+shipped` for `streamsdev7` and new footage.

## 2. Run and score

The current design (`configs/default.yaml`) with networks that never saw the lake:

```sh
$PY -m wakesurf_fall_detection.evalkit run --name now-streams --tag yolo11s-960+final --dataset streamsdev streamsdev2 --mode cold
```

Any config change, without editing the file:

```sh
$PY -m wakesurf_fall_detection.evalkit run --name slow --tag yolo11s-960+final --dataset streamsdev \
    --mode cold --set evidence.alert_s=1.0
```

An earlier stage, for comparison (it needs no rider scores):

```sh
$PY -m wakesurf_fall_detection.evalkit run --name stage4 --tag yolo11s-960 --dataset streamsdev \
    --mode cold --config configs/stages/dwell_v4.yaml
```

- `--mode warm` starts mid-ride on shots labeled `starts_riding` (a deployed system would have
  watched the start). Use warm for the clips (compilation shots begin mid-ride) and cold for
  the passes and the streams.
- Video is decoded only when the decision machine reads the splash score: the rule machine
  (`decision.logic=rule`) does, so its runs open the videos and take one to two minutes per
  dataset. The other designs do not, so their runs read nothing but the cache and take a few
  seconds. `--decode never` forces a frameless run (splash is then 0).
- Every `--set` key is checked against the known config keys and value types before anything
  runs, so a misspelled key or a value like `dwell.vanish_s=abc` fails instead of silently
  running the default.
- Output in `runs/eval/<name>/`: `run.json` (resolved config, overrides, class map, detector
  tag, mode, sealed sets touched, git revision with a `dirty` flag and a SHA-256 of the package
  source, which tells runs apart even while code is uncommitted), `results.json` (events per
  segment), `traces/<seg_id>.json` (one record per frame: features, primary box, track ids,
  state) and `scored.json`.
- `evalkit score <name>` rescores a run after a label change, with `--verbose` for per-shot rows.

## 3. Reading the score

| number | meaning |
|---|---|
| `ALERT_recall_any_type` | the main recall number: `rider_down` within [t - 0.3, t + 3 s] of a fall of any type (wipeout or drop), on falls with at least 1.6 s of riding before them and 2 s of footage after |
| `false_alarms_while_riding` | alerts that match no fall and start inside labeled riding. These teach a driver to ignore the alarm. Per riding hour with an exact Poisson interval |
| `alerts_outside_riding` | alerts that match no fall and start with nobody riding (a fallen rider still in the water, a rider waiting for a start, people on the swim platform, an idle boat). Per session hour |
| `alerts_after_rider_left` | the part of `alerts_outside_riding` that comes within 10 s after a rider rode out of the picture. The rider is still up, so to the driver these are false alarms during a ride |
| `ANY_WARNING_recall` | falls with any warning (suspicion or alert) within [t - 0.3, t + 3 s], every fall type and every footage length. It includes falls that leave too little footage for any system to react, so read it together with the next two |
| `TRIGGER_recall` | `fall_suspected` within [t - 0.3, t + 1 s] on wipeouts with at least 1 s of footage after and a rider who could have been riding |
| `ALERT_recall` | as the first row, wipeouts only |
| `ALERT_recall_enough_footage` | `rider_down` before the footage ends, on every wipeout where the label alone says an alert was possible: a rider who could have been riding and at least `min_alert_delay_s` of footage after (`evidence.alert_s`, or `vanish_s + confirm_s` for the dwell machine, both 0.7 s by default). A fall the system never suspected counts as a miss |
| `spurious_suspicions` | suspicions inside labeled riding with no wipeout nearby |
| `false_alarms` | the older count: every `rider_down` that matches no wipeout, so it includes alerts on drops and alerts with nobody riding. Kept for comparison with earlier runs |

Everything also comes per dataset (`by_dataset`) and per source video (`by_source`), and
`rows[]` lists every fall (`events`), every false alarm while riding and every alert outside
riding with its time. Recalls carry Wilson intervals. Treat a difference of one or two falls
as noise.

Two things the labels handle so the numbers stay honest:

- **Fades.** Competition passes end with a fade to black about 0.4 s long. The detector loses
  the rider in the fade, which looks like a fall to a rule that watches for a missing box.
  `scripts/cwsa/cut_fades.py` ends every pass segment before its fade, so those frames are
  never replayed or scored.
- **Wipeout or drop.** Whether a ride ended in a fall or a deliberate sit-down is a judgment
  call on many ride ends, and the rider is in the water either way. The any-type numbers
  count both.

## 4. Sweep and compare

```sh
$PY -m wakesurf_fall_detection.evalkit sweep --spec src/wakesurf_fall_detection/evalkit/specs/dwell_grid.yaml
$PY -m wakesurf_fall_detection.evalkit compare run-a run-b
```

A sweep spec lists a base config, the datasets and modes to score, and a grid of `--set` style
overrides (see the example spec and `evalkit/sweep.py`). It writes one CSV row per setting to
`runs/sweeps/<spec>.csv` and prints the best settings: most warned falls, then most alerted
falls, then fewest false alarms while riding. Tracks are computed once per detector
threshold, so 81 settings on all five tuning runs take about a minute.

An evaluation on a sealed set is skipped unless you pass `--include-holdout`. Even then its
columns are prefixed `holdout.` and it never enters the totals or the ranking. `compare` pairs
two runs fall by fall, lists the falls one catches and the other misses, and gives an exact
McNemar p-value.

## 5. Watch a run on video

```sh
$PY -m wakesurf_fall_detection.review build runs/eval/now-streams --out runs/review/now --open
$PY -m wakesurf_fall_detection.review clips runs/eval/now-streams --out runs/review/now-clips --open
```

`build` writes a static site that opens from disk. The overview lists every missed fall, false
alarm while riding and alert with nobody riding. Each one opens a player that draws the
detector boxes, the rider and the decision state over the video, with a timeline of labels
and alerts. Name two runs to see them side by side. Keys: space plays, the arrow keys step one frame,
`f` jumps to the next failure, `-` and `+` zoom the timeline. `clips` renders the same moments
as short MP4 files with the alarm on the sound track, on one page.

## The current design: a trained rider check and a clock for everybody (December 2026)

`configs/default.yaml` is `decision.logic: evidence`. Every person box gets the probability
that this person is up and riding (`rider.py`). `watch.py` keeps the people in the picture apart
from frame to frame, and everybody who has ridden for a moment gets a clock of doubt
(`evidence.py`) that alerts when that person is gone or no longer riding. Nobody is picked as
"the rider". It replaces the tracker, the rider lock and the missing-box rule, which are kept in
`configs/stages/dwell_v4.yaml` (stage 4 below).

### How the networks were trained

The labels say when each ride starts and ends. `scripts/rider/label_crops.py` turns that into
labeled boxes. The smoothest path of rider-sized boxes through a ride is the rider and
everybody else is not, and from 0.7 s after a fall to 1.5 s before the next start nobody is. No
output of a fall detector is used. 180 videos (ten 40-minute windows, 78 passes, 92 clips) gave
207,353 rider boxes and 581,676 others. Another 391,689 boxes were left out as uncertain.

`scripts/rider/train.py` trains a ResNet18 (ImageNet weights, 112 px view, 1.6 box sizes of
context) in 2 to 4 minutes on this Mac. The pipeline averages three of them, which differ in what
they were trained on:

| network | footage | extra augmentation |
|---|---|---|
| s | the stream windows only, 800 steps | none |
| a | streams, single passes and YouTube clips, 1500 steps | none |
| b | the same as a | people cut off at a frame edge, gray bars around them, flat patches over them |

One network alone gives two to three times as many false alarms while riding (ten sessions, held
out by lake as below, cold start). The pair a and b is within noise of all three:

| networks | falls alerted (of 159) | false alarms while riding | after the rider left | nobody riding |
|---|---|---|---|---|
| s | 158 | 20 | 1 | 30 |
| a | 156 | 14 | 1 | 9 |
| b | 156 | 22 | 1 | 14 |
| s + a | 158 | 12 | 1 | 2 |
| s + b | 157 | 13 | 1 | 4 |
| a + b | 157 | 7 | 1 | 5 |
| **all three** | 157 | 7 | 1 | 4 |

### Held-out results

Six groups of networks, each trained without one lake (`scripts/rider/make_folds.py`), scored
on that lake from the raw video. Cold start, ten 40-minute windows, stage 4 → the current
design:

| session | riding minutes | falls alerted within 3 s | false alarms while riding | alerts after the rider left the picture | alerts with nobody riding | median delay |
|---|---|---|---|---|---|---|
| Doussard, France | 8.6 | 16 → 16 of 16 | 0 → 0 | 0 → 0 | 19 → 0 | 1.12 → 1.02 s |
| Doussard, second session | 11.9 | 19 → 19 of 19 | 0 → 2 | 0 → 0 | 8 → 0 | 0.93 → 0.83 s |
| Lake Pleasant, Arizona | 10.9 | 16 → 16 of 16 | 8 → 1 | 1 → 1 | 14 → 0 | 0.93 → 0.93 s |
| Lake Pleasant, second session (tower camera) | 14.0 | 21 → 24 of 25 | 6 → 0 | 0 → 0 | 20 → 1 | 1.20 → 1.20 s |
| Sava River, Serbia | 7.2 | 12 → 13 of 13 | 5 → 0 | 0 → 0 | 11 → 0 | 1.03 → 0.87 s |
| Sava River, second session | 9.8 | 14 → 14 of 14 | 0 → 0 | 0 → 0 | 9 → 1 | 1.37 → 1.07 s |
| Big Sandy Lake, Minnesota (wide angle, commentator inset) | 7.7 | 11 → 14 of 14 | 10 → 0 | 0 → 0 | 45 → 0 | 0.90 → 0.83 s |
| Big Sandy Lake, broadcast | 4.1 | 7 → 7 of 8 | 4 → 0 | 0 → 0 | 15 → 1 | 0.73 → 0.67 s |
| Han River, Seoul, broadcast (zoomed) | 13.4 | 18 → 18 of 18 | 0 → 2 | 0 → 0 | 2 → 0 | 1.30 → 1.07 s |
| Edo River, Tokyo, broadcast (zoomed) | 14.4 | 16 → 16 of 16 | 5 → 2 | 0 → 0 | 11 → 1 | 1.07 → 1.00 s |
| **all** | 102.0 | **150 → 157 of 159** | **38 → 7** | 1 → 1 | **154 → 4** | 1.09 → 1.00 s |

Two more labeled falls are not in these counts. One has 1.4 s of footage after it. The other comes
0.4 s after a stretch of broadcast begins. Stage 4 alerts it and the current design does not, because
0.4 s of riding is too short to arm the alarm.

No session from the same lake was in a network's training set. The single passes and clips that a
and b also learn from are held out by rider or by source video. Where they were filmed is not
recorded, so one from the same lake may be among them. The clock settings, the rules and the
training recipe were chosen while looking at these ten sessions, and a rider can appear at more than
one lake. The shipped weights are trained on all ten, so their own scores on them mean nothing. The
test on footage that played no part in any choice is sealed test 5 (below).

How these networks were made (15 to 20 minutes per lake on this Mac):

```sh
$PY scripts/rider/make_folds.py
for f in arizona doussard edo han sandy sava; do
  $PY scripts/rider/train.py --name final-$f-s --fold $f --steps 800 --streams-only
  $PY scripts/rider/train.py --name final-$f-a --fold $f --steps 1500 --seed 1
  $PY scripts/rider/train.py --name final-$f-b --fold $f --steps 1500 --seed 2 --bars 0.5 --cut 0.2 --erase 0.2
  $PY scripts/rider/export.py runs/rider/models/final-$f-{s,a,b}.pt --out runs/rider/models/final-$f.pt
  $PY scripts/rider/score.py runs/rider/models/final-$f.pt --name final -- \
      $($PY -c "import json; print(*json.load(open('runs/rider/folds.json'))['$f'])")
done
```

The 106 YouTube clips and 78 competition passes say less, because most of them end right after
the fall: only 10 of their 75 falls have both the 1.6 s of riding before them and the 2 s of footage
after them that the alert score asks for. Cold start, held-out networks, 64.6 riding minutes: 10 of
10 alerted, 60 of 75 warned, 5 false alarms while riding and 1 with nobody riding. Stage 4 has 9 of
10, 57 of 75, 6 and 1. Three of the 6 alarms are cuts and cross-fades between two shots of an edited
video, one is somebody stepping in front of the lens, and two are a dark rider low in a dark wave.
Started mid-ride on the clips alone (warm), both alert 6 of 8, and the current design warns on fewer
falls (37 of 43 against 40). The three it loses were looked at in frames: one is a head camera with
no rider in view, in one the ride lasts 0.3 s before the fall, and in one the warning comes a few
hundredths of a second too early to count.

### The same sessions with lost frames

To see how much hangs on single frames, all twelve sessions (the ten above and the two of
sealed test 5) were replayed 29 times, about 190 hours of video, each time with other boxes dropped
at random, with other frames used, or both:

| frames per second, extra boxes dropped | replays | falls alerted | false alarms while riding | after the rider left | nobody riding |
|---|---|---|---|---|---|
| 15, 3% | 6 | 1231 of 1242 (99.1%) | 62 | 18 | 18 |
| 15, 10% | 4 | 820 of 828 (99.0%) | 48 | 12 | 9 |
| 5, none | 3 | 616 of 621 (99.2%) | 53 | 9 | 13 |
| 5, 5% | 6 | 1232 of 1242 (99.2%) | 121 | 18 | 24 |
| 3, none | 5 | 1026 of 1035 (99.1%) | 111 | 15 | 16 |
| 3, 5% | 5 | 1022 of 1035 (98.7%) | 149 | 15 | 20 |
| all | 29 | 5947 of 6003 (99.1%) | 544 | 87 | 100 |

This is the same footage over and over, so it says nothing new about other lakes.

### What each rule adds

One rule changed at a time, on the ten sessions and the two of sealed test 5 together (207 falls
that count). "Random scenes" are made-up rides with up to three other people of all sizes who may
look like riders, stand close to the rider or appear at any moment (1,500 each for people at the
stern, beside the rider, far away and twice the rider's size). They are harder than the footage and
only good for comparing rules.

| change | falls alerted (of 207) | false alarms during rides | alarms with nobody riding | random scenes: falls missed (of 6,000) |
|---|---|---|---|---|
| **all rules** | 205 | 13 | 4 | 65 (1.1%) |
| no longer wait when the rider was last seen at the left, right or top edge | 204 | 22 | 4 | 61 (1.0%) |
| people cut off by the bottom edge are watched like anybody | 205 | 17 | 13 | 62 (1.0%) |
| people cut off by the bottom edge never start a ride | 205 | 13 | 4 | 65 (1.1%) |
| a second person is watched as easily as the first | 205 | 15 | 4 | 65 (1.1%) |
| nobody is looked for away from their last place | 203 | 107 | 6 | 184 (3.1%) |
| people of any size can be the rider who moved | 205 | 13 | 4 | 108 (1.8%) |
| two boxes are always two people | 204 | 535 | 38 | 36 (0.6%) |
| a piece of the rider that is taken for somebody new is never joined with them again | 205 | 33 | 4 | 52 (0.9%) |
| everybody is forgotten 1 s after their last box | 205 | 13 | 4 | 65 (1.1%) |
| the watched rider always gets a box first | 205 | 12 | 4 | 404 (6.7%) |

Three rules make no difference on the footage: the size limit, watching somebody cut off by the
bottom edge at all, and remembering people for 6 s. They stay for cases this footage does not
have. The size limit helps when somebody much bigger or smaller stands near the rider (the random
scenes). A camera that points too high turns the rider into somebody cut off by the bottom edge
(below). A crew member who was there before is remembered, so they are not taken for the rider when
they stand up. Four rules cost something in the random scenes and stay because of the false alarms
they save on the footage: treating overlapping boxes as one person, joining a piece of the rider with
them again, the longer wait at the edge of the picture, and the stricter rule for people cut off by
the bottom edge.

Small changes to the settings make little difference:

| setting | falls alerted (of 207) | false alarms during rides | nobody riding | median delay |
|---|---|---|---|---|
| as shipped | 205 | 13 | 4 | 1.00 s |
| `alert_s` 0.5 | 206 | 18 | 4 | 0.80 s |
| `alert_s` 0.6 | 205 | 16 | 4 | 0.87 s |
| `alert_s` 0.8 | 205 | 13 | 4 | 1.07 s |
| `alert_s` 1.0 | 204 | 11 | 4 | 1.27 s |
| `accept` 0.4 | 204 | 11 | 5 | 1.00 s |
| `accept` 0.6, `arm_p` 0.7 | 206 | 15 | 0 | 0.97 s |
| `heal_rate` 1.5 | 205 | 13 | 4 | 1.00 s |
| `heal_rate` 3.5 | 205 | 13 | 4 | 1.00 s |
| `arm_s` 0.5 | 205 | 13 | 7 | 1.00 s |
| `arm_s` 1.2 | 205 | 13 | 1 | 1.00 s |
| `second_p` 0.9 | 205 | 13 | 4 | 1.00 s |
| `steady_s` 2 | 205 | 13 | 4 | 1.00 s |
| `steady_s` 4 | 205 | 13 | 4 | 1.00 s |
| `follow_dist` 1.0 | 205 | 14 | 4 | 1.00 s |
| `follow_dist` 2.0 | 205 | 13 | 4 | 1.00 s |

`accept` 0.6 with `arm_p` 0.7, and `arm_s` 1.2, look slightly better here. On 21 of the replays above
(4,347 falls) the first alerts 7 more falls, raises 43 more false alarms while riding and 67 fewer
with nobody riding. The second alerts 5 fewer falls and raises 76 fewer alarms in all. Most of the
first one's gain is a single fall at the limit of 3 s (Lake Pleasant, 837.3 s), alerted in time in 10
more replays, while another fall is lost in 4 more. The second one's losses are spread over at least
three falls. That is not enough to move away from the settings that were tested.

### Other people in the picture

In the twelve sessions two people score like riders at the same time in 0.6% of the frames of rides
(the longest case, on the Sava River, lasts 12.5 s with short breaks). Within 1 s of a fall it
happens in five single frames, and there the second box holds the rider's own legs, board or spray.
So the footage cannot show how well people are kept apart. Constructed tests can:

- **Somebody who always scores 0.97, added to every ride that ends in a fall** in the twelve
  sessions, up before the rider. Five kinds: at the stern whole or cut off, beside the rider at 1.5
  and 3 body lengths, and twice the rider's size. With each of them 206 of the 209 labeled falls are
  alerted, as many as with nobody added, and the alarms before the fall go from 10 to 12. At 3 frames
  per second it is 203 falls, against 205.
- **Real people at the stern** of the ten earlier sessions, with the wavering boxes the detector gave
  them and a score of 0.97 forced on them. Up to 14 of them are laid over each fall one after the
  other, once from 3 s before the fall and once from the fall on. Of the falls that are alerted
  without them, 99.7% still are on fixed cameras (99.6% at 3 frames per second). On the two zoomed
  broadcasts it is 96% (93% to 94%).
- **The random scenes,** 3,000 for each of four kinds of other people, at 15 frames per second. In 605
  of the 3,000, the same ones for each kind, there is nobody but the rider, and none of those falls is
  missed. The others:

| other people | missed when nobody's box and the rider's overlap by more than about half | missed when they do |
|---|---|---|
| at the stern | 1 of 1,980 | 5 of 415 (1.2%) |
| far away | 0 of 1,902 | 2 of 493 (0.4%) |
| beside the rider, about their size | 27 of 1,763 (1.5%) | 23 of 632 (3.6%) |
| twice the rider's size | 25 of 1,373 (1.8%) | 43 of 1,022 (4.2%) |

At 3 frames per second the falls missed in this table go from 126 to 227. Beside the rider with
overlapping boxes it is then 41 of 497 (8.3%).

The version before this one picked one person as the rider. With somebody who always scores 0.97 at
the stern it alerted 10 of the 73 falls of the three tower cameras. The current one alerts 72.

What can still hide a fall, or delay the alert:

- Somebody who appears, or starts to look like a rider, in the last seconds before the fall, within
  about one and a half body lengths of the rider's place and up to twice as big as the rider. People
  on another boat who pass close behind the rider are the likeliest case: 62 of 300 falls missed in a
  scene built for it (118 at 5 frames per second). In those 62 they had been in view for seconds, and
  started to look like riders up to 2.7 s before the fall.
- Somebody who walks across the rider's place during the fall and looks like a rider: 13 of 300 (33
  at 5 frames per second). At 5 frames per second also somebody seated who stands up right then
  (13 of 300, none at 15).
- Somebody who looks like a rider and whose box overlaps the rider's by more than about half at some
  point of the ride (the last column of the table). Two people whose boxes lie on each other from the
  first moment on count as one person.
- A rider who falls within the first second or so of standing up. If they are cut off by the bottom
  edge, or somebody else is being watched and the rider check is not sure about them, it is the
  first 4 s.
- A rider last seen at the left, right or top edge: the alert comes after 2 s.

What can raise a false alarm: a rider hidden behind somebody for 0.7 s or more, a rider who swings
past somebody seated (6 of 300 constructed rides, 40 at 5 frames per second), and anybody else who
looks like a rider and then stops.

### Frame rate

The session windows are 720p at 15 frames a second. Looking at only some of the frames shows
what a slower computer costs. "Left" are alerts after the rider rode out of the picture:

| frames per second | ten sessions: falls alerted (of 159) | false alarms while riding + left | nobody riding | sealed test 5 sessions: falls alerted (of 48) | false alarms while riding + left | nobody riding |
|---|---|---|---|---|---|---|
| 15 | 157 | 7 + 1 | 4 | 48 | 3 + 2 | 0 |
| 7.5 | 156 | 14 + 1 | 5 | 48 | 3 + 2 | 1 |
| 5 | 158 | 13 + 1 | 2 | 48 | 4 + 2 | 0 |
| 3 | 157 | 16 + 1 | 3 | 48 | 3 + 2 | 0 |
| 1.9 | 156 | 28 + 1 | 3 | 47 | 6 + 2 | 1 |
| 1 | 153 | 88 + 1 | 17 | 47 | 25 + 2 | 6 |

Recall holds down to 3 frames per second. False alarms while riding go up on fixed cameras (6 → 11
at 3 frames per second) and on the two zoomed broadcasts (4 → 8). Below 5 frames per second a live
run prints a warning.

### A camera that points too high

Somebody cut off by the bottom edge is mostly the next rider or the crew, so they are watched only
after about 4 s of steady riding. If the camera points too high, that is the rider. To see what that
costs, the bottom of three tower-camera sessions was cropped away before the detector and the
rider check saw it. Falls alerted, and in brackets false alarms while riding + after the rider left:

| session | as filmed | 75% of the rider's boxes cut off | 95% cut off |
|---|---|---|---|
| Lake Pleasant, second session | 24 of 25 (0) | 21 (11) | 9 (20) |
| Lake Conroe | 25 of 25 (0 + 1) | 24 (5 + 1) | 13 (12) |
| Alexandria | 23 of 23 (3 + 1) | 17 (17 + 1) | 10 (19 + 1) |
| all | 72 of 73 (3 + 2) | 62 (33 + 2) | 32 (51 + 1) |

If steady riding did not start the alarm for somebody cut off, it would be 59 and 29 falls. The networks are bad at
people whose legs are out of the picture. In all six cropped sessions the program prints its hint to
aim the camera lower within 4 minutes of footage (11 to 63 s of riding). As filmed, none of the three
sessions prints it.

### What it still gets wrong

Every error on the twelve sessions was looked at in frames.

- **Two falls** of the 207 that count. `bropeAgDHS8_12300` at 837.3 s: the rider bends down onto
  hands and knees and scores like a rider until they are in the water. The alert comes after 3.14 s,
  just outside the window. `vIOAf5-dbwQ_9000_b25` at 94.6 s: the ride lasts 2.9 s, the score wavers
  and the alarm is not armed yet.
- **7 false alarms while riding in the ten sessions.** Two on the Han River (the camera zooms in until
  the rider is cut off at the knees), one with the rider lying on the board, one in a very deep crouch
  with the hands on the board, one with the rider out of the picture on the rope for 2.4 s, one with a
  name banner over the legs, and one when the camera swings to the sky and into the boat.
- **3 false alarms while riding in the two test sessions,** all at Alexandria. In two the rider is
  out of the picture on the rope for more than 2 s, and in one a logo of the broadcast covers them.
- **3 alerts after the rider rode out of the picture** and did not come back. In the two test sessions
  the rider is in the water when next seen. How the third ride ended (Lake Pleasant, 890.8 s) cannot
  be seen.
- **4 alerts with nobody riding.** One is the late alert above. One is the next rider on the platform
  with the board in front, one is people standing on a distant dock, and one is the commentator in a
  corner picture.

### One labeled video from the same camera

Three tower-camera sessions were cut in two at a quiet moment. The three networks, trained without the
sessions from that lake, were trained for 300 more steps on one half (13 to 20 minutes, 12 to 14 rides,
about 3 minutes of training) and scored on the other half, both ways round. Both halves are from the
same day, boat and camera. This was done with the picture as filmed and with the cut pictures of "A
camera that points too high". The labels are what the steps in [training.md](training.md) give: the times of the rides,
and `label_crops.py --scores` to work out which person is the rider. Falls alerted, and in brackets false
alarms while riding + after the rider left, before → after the training:

| session | as filmed | 75% of the rider's boxes cut off | 95% cut off |
|---|---|---|---|
| Lake Pleasant, second session | 24 (0) → 25 of 25 (1) | 21 (12) → 23 of 25 (2) | 9 (21) → 23 of 25 (16) |
| Lake Conroe | 25 (0 + 1) → 25 of 25 (0 + 1) | 24 (6 + 1) → 24 of 25 (3 + 1) | 13 (11) → 22 of 25 (12 + 1) |
| Alexandria | 23 (3 + 1) → 23 of 23 (3 + 1) | 16 (17 + 1) → 22 of 23 (17 + 1) | 10 (19 + 1) → 14 of 23 (23 + 1) |
| all | 72 (3 + 2) → 73 of 73 (4 + 2) | 61 (35 + 2) → 69 of 73 (22 + 2) | 32 (51 + 1) → 59 of 73 (51 + 2) |

Alarms with nobody riding: 1 → 0 as filmed, none in the cut pictures.

- **With the whole rider in the picture there is nothing to gain.**
- **With a picture the networks do not know it helps a lot.** Before the training they score 14% to 24%
  of the rider's boxes below 0.5 when 75% are cut off, and 47% to 57% when 95% are. After it, it is 2%
  and 4% to 5%.
- **The labels have to be right.** From the ride times alone, `label_crops.py` cannot tell how big a
  rider is who is cut off in the whole ride, and its path can follow somebody small in the distance. At
  Lake Pleasant 39% of the rider labels at 75% are on a jet ski behind the boat. Networks trained on such
  labels alert 65 falls, with 42 false alarms during rides (35 before the training) and 6 with nobody
  riding (none before). With `--scores`, what the networks said about each box before the training steers
  the path, and a ride in which they know nobody goes by the rider's size in the other rides. No rider
  label is on somebody else then, in any of the three sessions, but 7% of the rider's boxes at 75% and
  16% at 95% get no label. Labels taken over from the whole picture, which is what checking every box by
  hand would give, lead to 69 falls with 16 false alarms during rides at 75%, and to 60 with 55 at 95%.
- **What is left is up to the camera.** 18 of the 22 false alarms during rides that remain at 75%, and 47
  of 51 at 95%, come right after the detector had no box of the rider for 0.35 s or more. In those frames
  the rider is nearly out of the picture: at the median over the alarms 9% and 4% of their height is
  left, and never more than 22%. No network can make up for that. A shorter wait for people cut off by
  the bottom edge (`steady_s` 0.5) gives 68 and 64 falls with 26 and 65 false alarms during rides.
- Every network was trained once, so a difference of one or two falls is noise. An alert up to 0.3 s
  before the labeled moment counts, as everywhere on this page. Counted from the labeled moment on, it is
  60 → 69 falls at 75% and 29 → 58 at 95%.

At 75% the numbers before the training are one fall and two false alarms off the table above, because
here the networks saw stored JPEG crops and not the video.

### One labeled session from the same lake

Four lakes have two labeled sessions each. The three networks trained without the sessions from a lake
were trained for 300 more steps on one of them and scored on the other one, both ways round. Alarms
after a rider left the picture are counted as false alarms during rides here:

| session | falls alerted, without → with | false alarms during rides | alarms with nobody riding |
|---|---|---|---|
| Lake Pleasant, second session (tower camera) | 24 → 23 of 25 | 0 → 0 | 1 → 2 |
| Lake Pleasant, Arizona | 16 → 16 of 16 | 2 → 2 | 0 → 0 |
| Sava River, second session | 14 → 14 of 14 | 0 → 0 | 1 → 0 |
| Sava River, Serbia | 13 → 13 of 13 | 0 → 0 | 0 → 0 |
| Doussard, second session | 19 → 18 of 19 | 2 → 4 | 0 → 0 |
| Doussard, France | 16 → 16 of 16 | 0 → 0 | 0 → 0 |
| Big Sandy Lake, broadcast | 7 → 8 of 8 | 0 → 0 | 1 → 1 |
| Big Sandy Lake, Minnesota (wide angle, commentator inset) | 14 → 14 of 14 | 0 → 0 | 0 → 0 |
| **all** | **123 → 122 of 125** | **4 → 6** | **3 → 3** |

On the Sava River and at Big Sandy Lake both sessions come from the same camera. There it is 48 → 49 of
49 falls, with no false alarm during rides before or after. At Lake Pleasant and at Doussard they come
from two different cameras. There it is 75 → 73 of 76 falls and 4 → 6 false alarms. A session from
another camera at the same lake did not help.

### How it was checked

- **Sealed test 5** (below) is the only independent result for this design. It was run on an earlier
  version: the same networks and the same alarm timing, with one person picked as the rider. The code
  of that version, its weights, settings and labels are kept in `runs/sealed/streamstest5/`.
  Run again on 2026-12-27, they give the same 368 events (`runs/checks/rerun_sealed5.sh`).
- **The labels of the 48 test falls** were checked blind by two readers who saw frames around each
  moment, mixed with 10 moments of normal riding. They said "the ride ends" for 48 of 48 and "it goes
  on" for 10 of 10. The readers were models, not people.
- **Two independent reviews of the part that keeps people apart** (by models), each with 13 findings.
  The first was right on all 13, and they are fixed. In the second, 8 findings were fixed, 4 are among
  the limits listed above, and one was left alone because its fix raised more false alarms. Every fix
  has a test.
- **Every rule of `watch.py`, the clocks and the session was broken on purpose,** 103 changes one at a
  time. The test suite (989 tests) notices all of them. The rider check, the camera code and the
  alert output have tests, and were not part of this.
- **The real program over the whole Lake Conroe session,** 40 minutes of video from start to end. It
  raises 26 alarms at the same times as the replay, one for each of the 25 falls and one for a rider
  who had left the picture, and saves a clip of each. Of its 172 events one is a frame later than in
  the replay. It took 31 minutes while other jobs were running, and at most 2.5 GB of memory with what
  the GPU uses.
- **The real program on a network stream in real time,** 4 minutes of the same session, with the final
  code. The 4 falls are alerted at the times of the replay, within 0.1 s, and 3,540 of 3,556 frames were
  watched. The first try showed a defect that is fixed: the camera was not read while the networks
  loaded, a server that waits for its reader fell behind, and the first alarm came 1.8 s late.
- **Two reviewers checked this page and the clips page against the raw results** (2026-12-27, models as
  well). They found one wrong label, a fall at Lake Pleasant that was labeled as a rider leaving the
  picture, and 25 sentences that were wrong, too strong or unclear. All of them are corrected, and
  every table was made again with the corrected label. The networks were trained before that. For
  them 0.7 s of one ride was labeled wrong. A third reviewer went over the rewritten sentences and the
  change to the start of a live run, and found ten more sentences and one misleading line in the
  program's output. These are corrected too.
- **A fourth reviewer checked the test with one labeled video.** The numbers held, and two explanations
  did not: the wrong labels are on a jet ski (the text said the crew), and before the remaining false
  alarms the rider has left the picture (the text blamed the detector). The commands for tuning
  failed when pasted into a Mac's standard shell, because of the comments in them. All of this is
  corrected. The steps for tuning to one camera were then pasted into a fresh shell and ran from start
  to end on a video of four minutes, with the training cut to 3 steps.

## Reference numbers of the earlier designs

From here to the end of the page every number for `streamsdev2` is as it was scored at the time, with
15 falls. A 16th was found on 2026-12-27 (1108.8 s, labeled until then as a rider who left the
picture). With YOLO11s (stages 3 and 4) it is alerted, which makes 16 of 16. With YOLOv8n it is not,
which makes 9 of 16 for the original rule machine and 14 of 16 for the other rows.

ByteTrack, confidence 0.25, 960 px input. Columns: alerts on falls of any type with 2 s of
footage, triggers on wipeouts with 1 s of footage, any warning, false alarms while riding,
alerts with nobody riding, spurious suspicions.

| design | dataset | alert, any type | trigger | any warning | false alarms riding | alerts nobody riding | spurious |
|---|---|---|---|---|---|---|---|
| original rule machine, YOLOv8n (`configs/stages/dwell_v1.yaml` with `--set decision.logic=rule --set rider_lock.policy=state`) | clips warm | 5/8 | 22/33 | 35/43 | 2 | 0 | 53 |
| | clips cold | 3/4 | 10/16 | 17/43 | 0 | 0 | 12 |
| | cwsa | 0/0 | 1/1 | 1/4 | 34 | 0 | 381 |
| | cwsa2dev | 2/6 | 2/10 | 16/28 | 115 | 1 | 915 |
| | streamsdev | 23/35 | 13/23 | 31/35 | 27 | 52 | 264 |
| | streamsdev2 | 9/15 | 5/11 | 11/15 | 19 | 9 | 120 |
| | streamsdev3 | 9/27 | 6/18 | 16/27 | 25 | 63 | 118 |
| | streamsdev4 | 14/22 | 7/10 | 21/23 | 5 | 46 | 117 |
| stage 1: dwell rule and age lock, YOLOv8n (`configs/stages/dwell_v1.yaml`) | clips warm | 6/8 | 29/33 | 38/43 | 0 | 0 | 0 |
| | clips cold | 4/4 | 14/16 | 32/43 | 0 | 0 | 0 |
| | cwsa | 0/0 | 1/1 | 1/4 | 5 | 0 | 7 |
| | cwsa2dev | 5/6 | 9/10 | 19/28 | 3 | 0 | 2 |
| | streamsdev | 29/35 | 18/23 | 29/35 | 3 | 86 | 3 |
| | streamsdev2 | 14/15 | 11/11 | 14/15 | 22 | 17 | 35 |
| | streamsdev3 | 15/27 | 8/18 | 15/27 | 13 | 58 | 19 |
| | streamsdev4 | 17/22 | 8/10 | 18/23 | 4 | 38 | 4 |
| stage 2: plus the session fixes, YOLOv8n (`configs/stages/dwell_v2.yaml`) | clips warm | 6/8 | 29/33 | 38/43 | 0 | 0 | 0 |
| | clips cold | 4/4 | 15/16 | 36/43 | 0 | 0 | 0 |
| | cwsa | 0/0 | 1/1 | 1/4 | 5 | 0 | 7 |
| | cwsa2dev | 5/6 | 9/10 | 19/28 | 3 | 0 | 2 |
| | streamsdev | 35/35 | 22/23 | 35/35 | 3 | 34 | 4 |
| | streamsdev2 | 14/15 | 11/11 | 14/15 | 23 | 21 | 36 |
| | streamsdev3 | 20/27 | 12/18 | 20/27 | 35 | 48 | 44 |
| | streamsdev4 | 19/22 | 8/10 | 20/23 | 5 | 31 | 6 |
| plus the blink rules, YOLOv8n (`configs/stages/dwell_v3.yaml` with `--tag yolov8n-960`) | clips warm | 6/8 | 29/33 | 38/43 | 0 | 0 | 0 |
| | clips cold | 4/4 | 15/16 | 36/43 | 0 | 0 | 0 |
| | cwsa | 0/0 | 1/1 | 1/4 | 5 | 0 | 7 |
| | cwsa2dev | 5/6 | 9/10 | 19/28 | 3 | 0 | 3 |
| | streamsdev | 35/35 | 22/23 | 35/35 | 3 | 32 | 4 |
| | streamsdev2 | 14/15 | 11/11 | 14/15 | 13 | 19 | 38 |
| | streamsdev3 | 20/27 | 12/18 | 20/27 | 28 | 45 | 48 |
| | streamsdev4 | 19/22 | 8/10 | 20/23 | 6 | 31 | 7 |
| stage 3: blink rules and YOLO11s (`configs/stages/dwell_v3.yaml` with `--tag yolo11s-960`) | clips warm | 6/8 | 29/33 | 40/43 | 0 | 1 | 1 |
| | clips cold | 4/4 | 15/16 | 36/43 | 0 | 1 | 1 |
| | cwsa | 0/0 | 1/1 | 1/4 | 3 | 0 | 7 |
| | cwsa2dev | 5/6 | 9/10 | 20/28 | 3 | 0 | 3 |
| | streamsdev | 35/35 | 21/23 | 35/35 | 0 | 27 | 3 |
| | streamsdev2 | 15/15 | 11/11 | 15/15 | 8 | 16 | 21 |
| | streamsdev3 | 18/27 | 10/18 | 18/27 | 15 | 61 | 22 |
| | streamsdev4 | 20/22 | 9/10 | 21/23 | 4 | 23 | 5 |
| | streamsdev5 | 34/34 | 27/31 | 35/35 | 5 | 13 | 6 |
| stage 4: plus the lock rules, YOLO11s (`configs/stages/dwell_v4.yaml` with `--tag yolo11s-960`) | clips warm | 6/8 | 29/33 | 40/43 | 0 | 1 | 1 |
| | clips cold | 4/4 | 15/16 | 36/43 | 0 | 1 | 1 |
| | cwsa | 0/0 | 1/1 | 1/4 | 3 | 0 | 7 |
| | cwsa2dev | 5/6 | 9/10 | 20/28 | 3 | 0 | 3 |
| | streamsdev | 35/35 | 21/23 | 35/35 | 0 | 27 | 3 |
| | streamsdev2 | 15/15 | 11/11 | 15/15 | 8 | 16 | 21 |
| | streamsdev3 | 23/27 | 13/18 | 23/27 | 15 | 56 | 23 |
| | streamsdev4 | 21/22 | 9/10 | 22/23 | 4 | 24 | 5 |
| | streamsdev5 | 34/34 | 27/31 | 35/35 | 5 | 13 | 6 |
| | streamsdev6 | 21/25 | 16/18 | 21/25 | 6 | 20 | 6 |

Most of these are tuning numbers: the settings were chosen while looking at them. The
exceptions are sealed results, where the configuration was frozen before the set was opened:
the `streamsdev3` rows up to stage 3 (sealed test 2), the `streamsdev4` rows for the
original machine, stage 2, stage 3 and stage 4 (sealed test 3) and both `streamsdev5` rows
(sealed test 4). `streamsdev6` was labeled on 2026-12-26, after stage 4 was finished, so its
row is a fair estimate too. Median alert delay with stage 4 is 1.07 s, 0.93 s, 0.97 s, 1.14 s,
1.27 s and 1.20 s on the six stream sets. Over the ten windows, with the corrected label, it alerts
150 of 159 falls with 38 false alarms while riding in 102 riding minutes, 154 alerts with nobody
riding in 5.5 hours and one after a rider had left the picture.

What each step fixed:

- **Dwell rule and age lock.** The original machine alerted on box-shape cues and produced
  hundreds of spurious suspicions on real passes. Watching only for a missing rider box
  removed almost all of them.
- **Session fixes.** On whole sessions, an alert on a person close to the camera set a height
  bar that later riders could not pass, so the system stopped arming. Re-arming on riding
  evidence took `streamsdev` from 29 to 35 of 35 falls and cut alerts with nobody riding from
  86 to 34.
- **Blink rules.** On `streamsdev2` every false alarm while riding came from the rider's box
  dropping out or changing tracker id for about 0.7 s while the rider was still up.
  `dwell.return_gap_s` and the `rider_lock.proxy_*` keys cut those from 23 to 13 with no fall
  alert lost or later on any tuning run.
- **YOLO11s.** It loses the rider box less often (next table), which removes more of the same
  false alarms and catches the one fall YOLOv8n missed on `streamsdev2`. Its alerts come up to
  0.67 s later on 18 `streamsdev` falls and earlier on 4, and the median moves from 1.03 to
  1.07 s.
- **Lock rules.** Sealed test 2 showed the lock sitting on a person who is not the rider and
  the system staying tied to a dead track after an alert. `rider_lock.challenge` moves the
  lock from a holder that has stayed put for 6 s to a track that travels like a rider, unless
  the holder itself has moved like a rider since it took the lock. `rider_lock.relock` takes
  back a rider who is boxed again under a new id within 2 s of an alert and arms at once. On
  `streamsdev3` this alerts 23 of 27 falls against 18, and no other tuning number changes.
  Known gap, pinned by a test: a rider who has not moved in the picture since being locked
  can lose the lock to a moving person.

### Detectors

Share of riding frames with a rider box and dropouts per riding minute
(`scripts/eval/detector_stats.py`), then the result with the stage 2 rule so only the detector
differs:

| detector at 960 px | `streamsdev` boxed, dropouts/min | `streamsdev2` boxed, dropouts/min | falls alerted (of 35, of 15) | false alarms riding |
|---|---|---|---|---|
| YOLOv8n (stock) | 99.36%, 0.39 | 97.36%, 1.10 | 35, 14 | 3, 23 |
| **YOLO11s (stock, default)** | 99.74%, 0.15 | 98.76%, 0.64 | 35, 15 | 1, 13 |
| YOLO26s (stock) | 99.51%, 0.15 | 96.95%, 1.10 | 35, 14 | 2, 21 |
| ft2 (YOLOv8n fine-tuned on 77 passes with pseudo-labels) | 99.07%, 0.92 | 97.07%, 2.11 | 34, 15 | 3, 13 |
| RF-DETR nano (stock) | 99.91%, 0.05 | 99.59%, 0.46 | 33, 15 | 0, 9 |

RF-DETR nano keeps the rider boxed best of all and has the fewest false alarms while riding,
but it alerts 33 of 35 on `streamsdev` (it also boxes the fallen rider more often, so two
alerts come later than 3 s) with a median delay of 1.2 s against 1.07 s, so it is not the
default. YOLO11n, YOLO26n and YOLOv8n at 1280 px were compared on the clips and `cwsa` only,
where none beat YOLOv8n at 960 px. The first fine-tune (ft1) alerted 33 of 35 on `streamsdev`
with 10 false alarms while riding. On this Mac, with the GPU shared with other jobs, YOLO11s
took 21 ms per frame while caching, a YOLOv8n-sized model about 15 ms and RF-DETR nano 53 ms.

YOLO11m (stock) was compared on 2026-11-24 with the stage 4 design. On the seven windows of
`streamsdev` to `streamsdev4` it alerts 95 of 99 falls against 94, with the same 27 false
alarms while riding (14 against 8 on `streamsdev2`, fewer elsewhere) and 138 alerts with
nobody riding against 123. It gains two wipeouts on the lake window with the commentator
inset and loses one drop on `streamsdev2`, where a false alarm 2.6 s earlier left it in
recovery. On the clips and passes it alerts the same 9 of 10 falls and warns 58 of 75
against 57. It took 33 ms per frame while caching against 21 ms for YOLO11s. In sealed test 4
it scored the same as YOLO11s. One more fall for 1.6 times the compute is not a reason to
switch, so YOLO11s stays the default.

A larger input did not help: YOLO11s at 1280 px loses the rider box more often than at 960 px
on `streamsdev2` (1.84 dropouts per riding minute against 0.64) and gives 15 and 17 false
alarms while riding on `streamsdev2` and `streamsdev3` against 8 and 15, with 14 of 15 falls
on `streamsdev2`.

Timing on the stage 4 design: `dwell.confirm_s` 0.3 and 0.4 alert 0.1 to 0.2 s sooner and
add false alarms while riding (19 and 12 on `streamsdev2`, against 8). One `streamsdev` fall
is then alerted 0.47 s before its labeled time, outside the scoring window, so it counts as a
miss plus a false alarm. `dwell.vanish_s` 0.3 loses two early warnings on `cwsa2dev`. So the
timing stays at vanish 0.2, confirm 0.5, return 0.3.

## Tried and dropped

- **Picking one person as the rider.** That was the first version of this design. With somebody at
  the stern who scores like a rider the whole time (a constructed test), it alerted 10 of 73 falls.
  A clock for everybody alerts 72.
- **Fine-tuning the detector** on 77 extra competition passes with pseudo-labels, three
  variants. Each one boxed the airborne board or the fallen rider more often than the stock
  model, and the best one lost a fall on the stream sessions.
- **A learned fall trigger** on the rider's box track. At an equal false-trigger rate it
  gained 1 of 54 falls.
- **Other stock detectors.** YOLO11n, YOLO26n and YOLOv8n at 1280 px were no better than
  YOLOv8n at 960 px on the clips and the first 20 passes. YOLO26s was no better on the stream
  sessions. RF-DETR nano had the fewest false alarms there and alerted two falls too late.
  YOLO11s was better on both counts and is the default. YOLO11m alerted one more fall on the
  seven earlier windows with the same false alarms while riding, at 1.6 times the compute, and
  scored the same as YOLO11s on sealed test 4.
- **Weak boxes standing in for a lost rider** (`rider_lock.rescue_conf` 0.1). On the seven
  earlier windows it cuts false alarms while riding from 27 to 21 and gains a fall. On one
  pass a weak box kept the lock on a rider who had sunk, and that drop got no alert. It
  changed no alert on a fall in sealed test 4.
- **Faster alarm timing** (`dwell.confirm_s` 0.3) alerts about 0.2 s sooner and more than
  doubles the false alarms while riding on the hardest session (19 against 8).
- **Lock hand-off and a box-height drop cue.** Small gains on one video each, with a way to
  hide a fall or about 30 extra early warnings.

## Sealed test 1, 2026-11-17

Five configurations were frozen and scored once on the two sealed sets (stock YOLOv8n at 960,
cold start). The primary one was the dwell rule with the session fixes (now
`configs/stages/dwell_v2.yaml`). Nothing was changed
between freezing and scoring.

**Unseen venue, one whole 40-minute session** (`burVD1p97p4_3600`, 15 scorable falls, 10.9
riding minutes):

| configuration | falls alerted within 3 s | median alert delay | false alarms while riding | per riding hour (95%) | alerts with nobody riding |
|---|---|---|---|---|---|
| original rule machine | 9/15 | 1.43 s | 19 | 105 (63 to 164) | 9 |
| dwell rule before the session fixes | 14/15 | 0.93 s | 22 | 121 (76 to 184) | 17 |
| **dwell rule with the session fixes (primary)** | **14/15** (70% to 99%) | 0.93 s | **23** | 127 (80 to 190) | 21 |
| primary with `dwell.confirm_s=0.3` | 14/15 | 0.73 s | 37 | 204 (144 to 281) | 23 |
| primary with the lock hand-off | 14/15 | 0.93 s | 21 | 116 (72 to 177) | 21 |

**58 unseen competition passes** (`cwsa2test`, 45.9 riding minutes, 27 falls of which 6
wipeouts leave 1 s of footage and 1 fall leaves 2 s):

| configuration | triggers within 1 s | alerts before the footage ends | false alarms while riding | per riding hour (95%) | spurious suspicions |
|---|---|---|---|---|---|
| original rule machine | 2/6 | 1/2 | 104 | 136 (111 to 165) | 826 |
| dwell rule before the session fixes | 6/6 | 3/10 | 10 | 13 (6 to 24) | 15 |
| **dwell rule with the session fixes (primary)** | **6/6** | 3/10 | **11** | 14 (7 to 26) | 16 |
| primary with `dwell.confirm_s=0.3` | 6/6 | 7/12 | 16 | 21 (12 to 34) | 16 |
| primary with the lock hand-off | 6/6 | 3/10 | 10 | 13 (6 to 24) | 15 |

What this says:

- **Recall held.** 14 of 15 falls on a venue and camera the system had never seen (14 of 16 with the
  fall that was found later), against 35 of 35 on the tuning streams. The miss is a rider who crouches and sits down. With 15
  falls the interval is wide (70% to 99%).
- **False alarms while riding did not hold.** 23 in 10.9 riding minutes on the unseen venue,
  against 3 in 20.6 minutes on the tuning streams, and 11 against 3 on the passes. All 23 are
  the same thing: the rider's box drops out or changes tracker id for about 0.7 s while the
  rider is still up. On that footage the detector boxes the rider on 97.4% of riding frames,
  against 99.4% on the tuning streams.
- **The session fixes did not matter on this venue** (the two dwell rows are the same within
  one or two events). They fixed arming failures that the two tuning sessions had and this
  one did not.
- **A faster alarm costs false alarms** (third row from the bottom of each table).

After this test the unseen session became a tuning set (`streamsdev2`), because its failures
are now being worked on. `cwsa2test` has been looked at once: a second score on it is no
longer a clean estimate. The next clean check was `streamstest2` (below).

## Sealed test 2, 2026-11-17

Two more whole sessions from two more venues were downloaded, labeled from frames only and
kept unseen: `R47XgXu6dK8_2280` (a river, a camera near the swim platform that pans, and a
live uplink that freezes for 83 s in total) and `ELolgpfpTAw_180` (a lake, a fixed wide-angle
camera low at the transom, and a broadcast picture-in-picture of the commentators in the top
right corner for about half the time). Together 27 falls, 14.9 riding minutes, 80 minutes.

Six configurations were frozen before any system output on these sessions existed and were
scored once. The primary was the default of that day (now `configs/stages/dwell_v3.yaml` on
YOLO11s).

| configuration | falls alerted within 3 s | median alert delay | false alarms while riding | per riding hour (95%) | alerts with nobody riding |
|---|---|---|---|---|---|
| original rule machine, YOLOv8n | 9/27 | 1.10 s | 25 | 101 (65 to 149) | 63 |
| stage 1, YOLOv8n | 15/27 | 0.90 s | 13 | 52 (28 to 90) | 58 |
| stage 2, YOLOv8n | 20/27 | 0.90 s | 35 | 141 (98 to 196) | 48 |
| stage 2 plus blink rules, YOLOv8n | 20/27 | 0.93 s | 28 | 113 (75 to 163) | 45 |
| stage 2, YOLO11s | 18/27 | 0.95 s | 19 | 77 (46 to 120) | 62 |
| **the default then: stage 2 plus blink rules, YOLO11s (primary)** | **18/27** (48% to 81%) | 0.95 s | **15** | 60 (34 to 100) | 61 |

By session, for the primary: 12 of 13 falls with 5 false alarms while riding on the river
session, and 6 of 14 with 10 on the lake session.

What this says:

- **Recall did not hold on the lake session.** 5 of its 8 misses have one cause: the system
  locked onto a commentator in the picture-in-picture, who is on screen far longer than any
  rider, and never watched the rider. The age lock gives the lock to whoever has been visible
  longest. A boat camera has no picture-in-picture, but a passenger who sits in view the whole
  time would take the lock the same way.
- **The other 3 misses are alerts that came too early.** The system lost track of a rider who
  was still up, and the alert fired 0.7, 1.5 and 2.3 s before the labeled fall. Twice the
  tracker had restarted the rider under a new id that the lock did not follow (after a trick
  and after a stream freeze), and the rider was boxed at 0.8 confidence the whole time. Once
  the detector boxed a rider in brown foam at only 0.06 to 0.08. After the alert the machine
  sat in recovery, still tied to the dead track, while the rider went down. The scorer counts
  each of these as a miss plus a false alarm while riding.
- **The river session held up:** 12 of 13, against 4 of 13 for the original machine and 6 of
  13 for stage 1. The one miss there is the same kind: an alert 0.7 s before the labeled fall
  time, which is outside the scoring window, and no second alert.
- **The blink rules and YOLO11s did what they were built for:** false alarms while riding
  fell from 35 to 15. They did not add recall here. YOLO11s lost two lake falls that YOLOv8n
  alerted (208.4 and 553.3 s), both in the two groups above.

Post-hoc, not a sealed number: with rider election limited to the picture below the overlay
(`--set detector.roi=[0.0,0.22,1.0,1.0]`), the lake session gives 11 of 14 falls, 9 false
alarms while riding and 19 alerts with nobody riding (50 without).

After this test the two sessions became a tuning set (`streamsdev3`). The next sealed set was
`streamstest3` (below).

## Sealed test 3, 2026-11-17

Two more windows were downloaded, labeled from frames only and kept unseen. No stream from a
new venue qualified, so both come from events that already have a tuning window, with other
riders: `R47XgXu6dK8_15480` (the river stream 3.7 hours later, one camera, 14 falls) and
`vIOAf5-dbwQ_9000` (another part of the lake event). The second turned out to be a produced
broadcast: the boat camera is on screen for 1,120 of 2,400 s, with 73 cuts to drone and
studio shots. A cut makes the rider vanish, so before any system output existed the window
was split into its 20 boat-camera stretches of 5 s or more, each replayed from a cold start
(`split_at_non_boat` in the labels, `scripts/cwsa/build_stream_segments.py`). Those stretches
hold 9 falls, 8 of them scorable, and 9 more falls happen only on the drone and are not
labeled. Together: 22 scorable falls, 13.9 riding minutes, 58.5 minutes.

Five configurations were frozen before the labels existed and scored once. The primary was
the lock rules on YOLO11s (now `configs/stages/dwell_v4.yaml`). The rule set beforehand: it replaces
the default if it alerts at least as many falls.

| configuration | falls alerted within 3 s | median alert delay | false alarms while riding | per riding hour (95%) | alerts with nobody riding |
|---|---|---|---|---|---|
| original rule machine, YOLOv8n | 14/22 | 2.16 s | 5 | 22 (7 to 50) | 46 |
| stage 2, YOLOv8n | 19/22 | 1.20 s | 5 | 22 (7 to 50) | 31 |
| stage 3 (the default of sealed test 2), YOLO11s | 20/22 | 1.18 s | 4 | 17 (5 to 44) | 23 |
| lock rules, YOLOv8n | 20/22 | 1.17 s | 6 | 26 (10 to 57) | 31 |
| **lock rules, YOLO11s (primary)** | **21/22** (78% to 99%) | 1.14 s | **4** | 17 (5 to 44) | 24 |

By session, for the primary: 14 of 14 on the river session with no false alarm in 9.8 riding
minutes, and 7 of 8 on the broadcast stretches with 4 false alarms in 4.1 riding minutes.

What this says:

- **The lock rules cost nothing here and gained one fall** (a drop hidden in a stream freeze
  on the broadcast). They became the default.
- **The one miss is an alert 0.33 s before the labeled fall time**, 0.03 s outside the
  scoring window, on a rider who had been in view for 5 s after a cut back to the boat camera.
  It counts as a miss plus a false alarm while riding.
- **Drops alert later than wipeouts.** A rider who sinks upright stays boxed for a while: on
  the river session the alerts on drops came 1.2 to 2.6 s after the first frame of the sink,
  against 0.9 to 1.1 s for wipeouts.
- **This is a weaker test than sealed test 2.** Both venues and cameras were in the tuning
  data. The broadcast stretches start cold, so the commentator inset is never on screen long
  before a rider appears, which is the condition that caused the misses in sealed test 2. The
  inset fix is therefore confirmed on tuning data (`streamsdev3`) and not contradicted here,
  no more than that.

After this test the two windows became a tuning set (`streamsdev4`). The next sealed set was
`streamstest4` (below).

## Sealed test 4, 2026-11-24

Two windows from venues with no labeled footage were downloaded, labeled from frames only and
kept unseen: `HQ93Jh6VLls_32640` (the Han River in Seoul) and `x_sIJN6phFA_21720` (the Edo
River near Tokyo). No stream with one continuous fixed boat camera qualified (the two that
were found have no 720p rendition), so both are produced broadcasts. Like the broadcast in
sealed test 3 they were split into their boat-camera stretches of 5 s or more, each replayed
from a cold start: 44 stretches, 34.6 minutes, 27.8 riding minutes, 35 falls. 34 are
scorable. One has 1.4 s of footage after it.

Four configurations were scored once. The primary was the default of that day, stage 4. The frozen
config files, the list of configurations and the labels as scored are in
`runs/sealed/streamstest4/`.

| configuration | falls alerted within 3 s | median alert delay | false alarms while riding | per riding hour (95%) | alerts with nobody riding |
|---|---|---|---|---|---|
| stage 3 (no lock rules), YOLO11s | 34/34 | 1.27 s | 5 | 10.8 (3.5 to 25.2) | 13 |
| **stage 4, YOLO11s (primary)** | **34/34** (90% to 100%) | 1.27 s | **5** | 10.8 (3.5 to 25.2) | 13 |
| stage 4 with `rider_lock.rescue_conf=0.1`, YOLO11s | 34/34 | 1.27 s | 5 | 10.8 (3.5 to 25.2) | 12 |
| stage 4, YOLO11m | 34/34 | 1.20 s | 5 | 10.8 (3.5 to 25.2) | 12 |

By session, for the primary: 18 of 18 with no false alarm in 13.4 riding minutes in Seoul,
and 16 of 16 with 5 false alarms in 14.4 riding minutes in Tokyo. The slowest alert came
2.0 s after the labeled fall time. With a 2 s window the count is still 34. With 1.5 s it is
27.

What this says:

- **Recall held on two new venues, on an easier picture than a fixed camera gives.** An
  operator keeps the camera on the rider and zoomed in. The locked rider's box has a median
  height of 0.50 of the frame, against 0.30 on the seven earlier windows (0.21 to 0.33 per
  window). The interval on 34 of 34 is 90% to 100%.
- **The broadcast removes most of what makes a session hard.** 29 of the 41 rides begin with
  the rider already up right after a cut, and only 11 deep-water starts are on the boat
  camera. The program cuts away 1.4 to 6.6 s after a fall (18.4 s once), so recovery,
  swimmers and pickups are mostly not on the footage. Nobody is riding in 12% and 26% of the
  two windows' boat-camera time, against 70% to 82% on the earlier windows.
- **Every alert on a fall was caused by the fall.** An independent review viewed frames with
  the boxes drawn for all 35 falls. In each one the rider goes into the water and the box is
  lost or shrinks. No alert comes from a cut, a pan or a graphic, and every alert fires at
  least 0.2 s before its stretch ends. 3 of the 34 alerts came from the collapse cue and 31
  from the missing box.
- **All 5 false alarms while riding come from the camera operator.** Three are swings to the
  sky or into the boat while the crew pull in the rope, with the rider out of the picture
  for 0.8 to 0.9 s. The labelers noted all three before scoring (the labels list a rider as
  not visible only from 1 s). Two are fast pans: the detector boxes the rider at about 0.9
  confidence on every frame, the box moves 60 to 140 px per frame, and the tracker drops it.
  A fixed camera has neither. The false alarms a fixed camera does have (a rider the detector
  loses in foam) did not occur here, so this test says little about them.
- **Alerts with nobody riding were frequent for the little idle time on the footage:** 13 in
  6.9 minutes without a rider, about 114 per idle hour, against about 37 per idle hour on
  the earlier windows.
- **The lock went to a bystander before a ride at least once.** On `x_sIJN6phFA_21720_b17`
  it sat on small boxes at the top of the frame (people on a floating dock) from 0.5 s to
  28.9 s and raised three alerts there. The rider's labeled start is 29.0 s. The system
  locked onto her at 34.2 s and was armed at 34.9 s, so 5.9 s of riding were not watched. No
  fall happened in them. The alert at 28.87 s is 0.13 s before the labeled start, so it
  counts as an alert with nobody riding and not as a sixth false alarm while riding. The
  review reports a second case on `_b02` (a jet-ski driver, 14.5 to 21.0 s, before the ride).
- **The lock rules, the rescue option and the larger detector changed no alert on a fall.**
  The relock rule fired twice, both times after a false alarm. The challenge rule never
  fired. Stage 3 and stage 4 raise the same 53 alerts.
- **Not shown by this test:** a wide fixed camera at a new venue, a small rider, passengers
  in view all day, long idle stretches. That is still the honest next test.

How the seal was kept, and its limits:

- The config copies were frozen at 16:28, before the windows were chosen (downloaded 17:45
  and 18:10). The scoring script, written at 19:56, names the four configurations.
- The YOLO11m row was added at 20:26 under a rule written at 19:52, before any YOLO11m
  result existed: alert more falls than YOLO11s on the seven earlier windows and lose no
  alert on the clips and passes. It did (see "Detectors").
- The four runs were made at 21:09 and carry the same source hash as a tuning run from
  16:24. No run, review site or sweep on these two videos existed before 21:09.
- The labelers used the cached YOLO11s person boxes once, to look for unlabeled rides. No
  fall-detection output existed on the footage before scoring.
- `arms.json` was edited after scoring to record the result, so its own timestamp does not
  prove the order. Files under `runs/` are not in git.

After this test the two windows became a tuning set (`streamsdev5`). The next sealed set was
`streamstest5` (below).

## Sealed test 5, 2026-12-26

Two windows from tower cameras at lakes that are in no other set: `nmcvf42p38E_600` (Lake Conroe,
Texas, one camera without a cut for 40 minutes) and `qmpqhj8qtKA_3000` (Alexandria, Minnesota, the
tower camera is on screen for 27 of 40 minutes, replayed in 13 stretches from a cold start). 48
falls, 25.7 riding minutes, 67 minutes in all. Every fall has enough footage after it to be scored.

The four configurations, their hashes and the rule for choosing the default were written to
`runs/sealed/streamstest5/arms.json` before anything was scored. Each was scored once. The results
were added to the same file afterwards, so its time stamp alone does not prove the order.

| configuration | falls alerted within 3 s | median and longest delay | false alarms while riding | alerts after the rider left the picture | alerts with nobody riding |
|---|---|---|---|---|---|
| **the new design, as tested (primary)** | **48/48** (93% to 100%) | 1.15 s, 2.47 s | **6** | 2 | **0** |
| the same recipe trained with other random seeds | 48/48 | 1.14 s, 2.47 s | 6 | 2 | 0 |
| without the longer wait at the edge of the picture | 48/48 | 1.13 s, 1.87 s | 10 | 2 | 0 |
| stage 4, the default until then | 46/48 (86% to 99%) | 1.27 s, 2.87 s | 24 | 2 | 13 |

By camera, for the primary: Lake Conroe 25 of 25 with no false alarm in 12.6 riding minutes, and
Alexandria 23 of 23 with 6 in 13.2.

What this says:

- **Recall held at two new lakes, and so did the gain on false alarms.** 34 of 34 wipeouts and 14 of
  14 drops. The rule written beforehand (the new design stays the default if it alerts at least as
  many falls as stage 4) is met.
- **Stage 4 was not blind on its two misses.** One alert came 3.06 s after the fall, just outside the
  window. The other came 0.303 s before the fall, 3 ms too early to count, and the system was not
  armed when the rider fell.
- **All 6 false alarms come from a camera that points too low.** At Alexandria the riders' heads are
  often above the picture. In 3 of the 6 the rider is plainly there with a score of 0.98 and one rule
  refuses the box (below), in 2 the rider is out of the picture for about 3 s and comes back, and in
  one the broadcaster's logo and the top edge hide the rider together.
- **Both riders who left the picture and did not come back up were alerted.** In one ride at each lake
  the rider goes out of the picture standing up, and the head is seen in the water 1.2 s
  (Alexandria) and 2.5 s (Lake Conroe) later. Both rides were listed in `arms.json` beforehand, with
  the note that an alert is right there. The alerts came 1.8 and 1.9 s after the rider left. At Lake
  Conroe that is 0.5 s before the head comes into view, so the footage does not show whether the
  rider was down by then. The table counts both in its fifth column and not as falls.

**What was changed after the test.** The test showed a mistake in the tested version. A rule kept
people at the stern from being taken for the rider: nobody whose feet are suddenly much lower can be
the rider. It was applied in the whole picture. When a rider is half out over the top edge their box
is tiny, so the next full box looked like somebody whose feet are far lower, and was refused. That
caused 3 of the 6 false alarms. Later the whole part that picks one person as the rider was replaced
by a clock for everybody, because a passenger who looks like a rider could hide a fall ("Other people
in the picture" above). The networks are the ones that were tested. The version in use alerts 48 of
48 on these two windows too, with 3 false alarms while riding, 2 alerts after the rider left the
picture and none with nobody riding. It was changed with this footage in view, so that is not an
independent result.

Limits: two cameras, competition riders, 720p at 15 frames per second. The labels were made and
checked by models on still frames, and no person has checked them. The labelers used the detector's
person boxes once, to look for rides nobody had labeled. No output of the rider check or of the fall
logic existed on these windows before the scoring. An overview of 48 still frames per window was seen
when they were chosen, and it showed that riders at Alexandria drift out over the top edge. Files
under `runs/` are not in git.

After this test the two windows became a tuning set (`streamsdev7`). The next sealed set is
`streamstest6` (no file yet).
