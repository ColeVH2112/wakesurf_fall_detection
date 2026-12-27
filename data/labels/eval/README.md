# Evaluation labels

Ground truth for `python -m wakesurf_fall_detection.evalkit` (see `docs/evaluation.md`).
Each `<dataset>.segments.json` file is one dataset.

| file | use | what it holds |
|---|---|---|
| `clips.segments.json` | tuning | 106 shots cut from 92 YouTube scene clips (4 source videos), 46 falls |
| `cwsa.segments.json` | tuning | 20 CWSA Online competition passes, 18.2 minutes of riding, 4 rider-down events after the fade cut |
| `cwsa2dev.segments.json` | tuning | 58 more CWSA passes, 44.5 riding minutes, 28 rider-down events after the fade cut (one of them, in pass `UfTnZuVkDhs`, was found and added on 2026-12-26) |
| `streamsdev.segments.json` | tuning | 2 continuous 40-minute windows of CWSA live streams from a boat camera, 35 rides, 20.6 riding minutes, 23 wipeouts and 12 drops |
| `streamsdev2.segments.json` | tuning | 1 continuous 40-minute window from another venue and camera, 17 rides, 10.9 riding minutes, 11 wipeouts and 5 drops (the drop at 1108.8 s was found and added on 2026-12-27). Sealed until it was scored once on 2026-11-17 (`docs/evaluation.md`) |
| `cwsa2test.segments.json` | **sealed, used once** | 58 CWSA passes by riders who are in no other set, 45.9 riding minutes, 27 rider-down events after the fade cut |
| `streamsdev3.segments.json` | tuning | 2 continuous 40-minute windows from two more venues (a river with a panning camera and a stalling uplink; a lake with a fixed wide-angle camera and a commentator picture-in-picture), 27 rides, 14.9 riding minutes, 18 wipeouts and 9 drops. Sealed until it was scored once on 2026-11-17 (`docs/evaluation.md`, sealed test 2) |
| `streamsdev4.segments.json` | tuning | 1 continuous 40-minute window from a later part of the river stream (14 rides, 9.8 riding minutes, 6 wipeouts and 8 drops) and 20 boat-camera stretches of a produced broadcast from the lake event (16 rides, 4.1 riding minutes, 4 wipeouts and 5 drops, 7 rides the program cuts away from). Sealed until it was scored once on 2026-11-17 (`docs/evaluation.md`, sealed test 3) |
| `streamsdev5.segments.json` | tuning | 44 boat-camera stretches of two produced broadcasts from two more venues, filmed by an operated camera that is zoomed on the rider: the Han River in Seoul (20 stretches, 20 rides, 13.4 riding minutes, 15 wipeouts and 3 drops, 2 rides the program cuts away from) and the Edo River near Tokyo (24 stretches, 21 rides, 14.4 riding minutes, 16 wipeouts and 1 drop, 4 rides whose end is not on the boat camera). Sealed until it was scored once on 2026-11-24 (`docs/evaluation.md`, sealed test 4). The labels as scored are kept in `runs/sealed/streamstest4/` |
| `streamsdev6.segments.json` | tuning | 4 boat-camera stretches (38 of 40 minutes) from Lake Pleasant in Arizona, a camera fixed high on the tower of the tow boat, 25 rides, 14.0 riding minutes, 18 wipeouts and 7 drops |
| `streamsdev7.segments.json` | tuning | tower cameras at two more lakes: Lake Conroe in Texas (one camera for all 40 minutes, 27 rides, 12.6 riding minutes, 18 wipeouts and 7 drops) and Alexandria in Minnesota (13 stretches, 27.3 minutes, 24 rides, 13.2 riding minutes, 16 wipeouts and 7 drops). On 3 rides the rider leaves the picture or the file ends first. Sealed until it was scored once on 2026-12-26 (`docs/evaluation.md`, sealed test 5). The labels as scored are kept in `runs/sealed/streamstest5/` |
| `streamstest6.segments.json` | **sealed test** | the name reserved for the next unseen windows. No file yet |
| `clips.labels.json`, `cwsa.labels.json`, `cwsa2.labels.json`, `streams.labels.json` | | the raw labels the segment files are built from, with annotator notes and a `changes` list for every edit |

**Sealed test sets.** `cwsa2test` and `streamstest6` are scored once, with settings frozen
beforehand. They are named in `evalkit.datasets.HOLDOUT_DATASETS`: the evalkit loads them only
when they are named, prints a warning when it does, and a sweep never ranks on them. Choose
settings on the tuning sets. Anything chosen after looking at a sealed result is tuned on the
test set, and that result stops being a fair estimate.

The videos themselves are not in git: `data/clips/<source>/<clip_id>.mp4`,
`data/raw/cwsa/<id>.mp4` and `data/raw/cwsa_streams/<id>_<start>.mp4`. Replays read cached
detections from `runs/cache/<tag>/<clip_id>.json`
and only open a video to probe its frame size (remembered in `runs/cache/_videos.json`) or,
for the rule machine, to compute the splash score.

## Segment schema

A segment is one continuous shot: frames `[f0, f1)` of one video. **Every time is in seconds
from frame `f0`**, not from the start of the file.

| field | meaning |
|---|---|
| `seg_id` | unique id (clips with hard cuts are split into `_s1`, `_s2`, ...) |
| `clip_id` | video id: names the video file and the detection cache file |
| `dataset` | the dataset name (defaults to the file name) |
| `source` | the unit for held-out testing: the YouTube source video, or `cwsa-<id>` |
| `path` | repo-relative video path |
| `f0`, `f1` | frame range of the shot inside the video (`f1` exclusive) |
| `fps` | frame rate as labeled (the replay uses the video's own, unrounded fps) |
| `duration_s` | `(f1 - f0) / fps` |
| `kind` | `wakesurf`, `no_rider`, `other_towsport` or `unclear` (only `wakesurf` is scored) |
| `slow_motion` | slow-motion shots are not scored (their timing is not real time) |
| `camera`, `rider_size`, `other_people`, `holding_rope` | context for slicing results |
| `riding` | `[[t0, t1], ...]` intervals with a rider up and riding |
| `falls` | `[{t, type, confidence, post_s, pre_ride_s, starts_riding, rider_visible_after, note}]` |
| `starts`, `swimming` | deep-water start times and swimming intervals |
| `starts_riding` | a rider is already up at `t = 0` (decides warm starts) |
| `not_visible` | intervals inside a ride where the rider is out of view |
| `left_frame` | (streams) rides whose end is out of view: the rider left the frame still riding, so there is no fall event |
| `non_boat` | (streams) footage that is not the boat camera, such as single black frames |
| segments named `<id>_b<NN>` | (streams) one boat-camera stretch of a produced broadcast. A window flagged `split_at_non_boat` in `streams.labels.json` is cut at its `non_boat` intervals, and each stretch of 5 s or more is its own segment, replayed from a cold start. A ride the program cuts away from has no fall event |
| `stratum`, `backlit` | (cwsa2) how the pass was drawn, and whether the rider is backlit or dark |
| `agreement` | how the label was settled |

Fall fields: `t` is when the rider goes down. `type` is `wipeout` (a pitch, a topple, or the
board lost from under the feet) or `drop` (an upright sink or sit-down that may be deliberate).
Either way the rider ends up in the water, so the scorer's any-type view counts both.
`post_s` is the footage left after `t`, and `pre_ride_s` is the labeled riding just before it.
The scorer uses `post_s` and `pre_ride_s` to decide which falls each metric can judge. On the
streams `post_s` runs to the end of the window (there are no cuts), and
`rider_visible_after_s` says how long the fallen rider stays in view.

## How the labels were made

All labels were made by model annotators working from contact sheets (tiles every 0.1 s
around events, coarser overview sheets for the rest), not by a person watching the video.

- **Clips (92 scene clips, 4 sources).** Two annotators labeled every clip blind and
  independently. They agreed on 90 of 92 clips, and their fall times differ by a median of
  0.05 s (max 0.5 s). An adjudicator settled the other two (both about `kind`), and the decision
  is recorded in `agreement`. Clips with hard cuts were then split into shots.
- **CWSA (20 passes).** Drawn with a fixed seed from 723 eligible single-rider passes of the
  2020 CWSA Online World Ranking Series (40 to 120 s, stratified by event and discipline:
  10 surf, 10 skim). One annotator labeled them, and a critic checked the labels against the
  sheets. That annotator was not blind to the detector design.
- **CWSA second set (120 passes, 116 usable).** Drawn with a fixed seed in four strata: 50
  short online passes (short passes end in a fall more often), 15 short continental passes,
  20 in-person passes and 35 at random from the online series. Only the random 35 are an
  unbiased draw. Six annotators labeled them from sheets without seeing any system output.
  A reviewer then checked every one of the 51 end-of-pass events and 12 mid-pass falls frame
  by frame, cross-checked the labels against cached person boxes, and relabeled 15 random
  passes (same end type on 15 of 15, fall times within 0.13 s). `scripts/cwsa/split_cwsa2.py`
  split the passes by rider: riders who also appear in the first 20 passes went to
  `cwsa2dev`, the rest were dealt by a hash of the name to balance events and riding time.
- **Streams (3 windows of 40 minutes).** Cut from three CWSA live streams that are one
  continuous camera on the tow boat looking aft, re-encoded to a constant 15 fps. Two windows
  from the same lake are `streamsdev`. The third, from another venue and stream family, was
  chosen before anyone looked at its content, served as the sealed test once, and is now
  `streamsdev2`. Six annotators labeled
  20-minute chunks without seeing any system output. A reviewer checked all 52 ride ends at
  0.1 s steps and all deep-water starts, and re-timed 8 random ride ends blind (median
  difference 0.08 s, largest 0.37 s). A critic re-timed 8 more falls and scanned 20 minutes
  for missed rides. The six windows of `streamsdev3` to `streamsdev5` were labeled the same way.
- **Tower cameras (3 windows, 2026-12-26).** `streamsdev6` and `streamsdev7` were chosen for a
  camera high on the tow boat's tower. Six annotators labeled 20-minute chunks from frames. A
  reviewer then viewed all 76 ride ends on every frame and re-timed 8 of them (same end type on
  8 of 8, median difference 0.07 s, largest 0.57 s, corrected). A critic checked 12 more falls
  frame by frame and scanned all 120 minutes for missed rides. It found none and moved one fall
  by 0.73 s. Cached person boxes were used once, to look for rides nobody had labeled. No output
  of the fall detector was shown to a labeler.

## Known limits

- **Clips are not the deployment view.** Handheld, zoomed phone footage from fail
  compilations. Riders are large (42 large, 16 medium, 1 small). 40 of 64 wakesurf clips
  show the rider holding a rope. One source (`aiRd7hJLA-Q`) turned out to be water skiing.
- **Compilations cut away early.** Median footage after a fall is about 1.3 s: only 8 falls
  have 2 s or more, so the alert layer has n = 8. Many shots also start mid-ride.
- **Little riding time in the clips.** About 2 minutes in total, so one false alarm there is
  about 30 per riding hour. Use the CWSA passes for false-alarm rates.
- **The first CWSA passes almost never show a fall.** All 5 events are at the end of a pass,
  with 0.38 to 1.79 s of footage after, and 2 of them are ambiguous sinks labeled `drop` with
  low confidence.
- **CWSA passes end in a fade to black** about 0.4 s long, and the detector loses the rider
  in it. `scripts/cwsa/cut_fades.py` ends every pass segment before its fade (`fade_cut` in
  the segment records the original end, and falls labeled inside the fade move to
  `falls_in_fade`). Without the cut, 7 falls on the first sets counted as warned only because
  of the fade.
- **CWSA passes are cut right after the fall.** In the second set the median footage after a
  wipeout is 0.84 s. 21 of 47 wipeouts have 1 s or more and 6 have 2 s or more. These passes
  test early warnings and false alarms during riding. They cannot test confirmed alerts.
- **Ten wipeouts in the second set come from five edited compilations** (`hX2l1b8aKio` has 4).
  They share a rider and camera, so treat them as clustered.
- **The streams are the only whole sessions.** Riding is 26% of the time in the first three
  windows. The rest is deep-water starts, riders waiting, pickups and an idle boat. Wipeout
  against drop is a judgment call on about 11 of the 50 ride ends there. All of them are 720p at
  15 frames per second. The clips and passes are mostly 1080p at 30.
- **No person has checked a label.** Every check above was made by a model on still frames.
- **CWSA passes are competition footage**, mostly handheld from the towing boat: 13 of the
  first 20 are handheld, and of the 116 new ones 84 are handheld, 29 steady and 3 mixed. All
  riders are large or medium in frame.
- **Sample size.** Every recall comes with a Wilson interval and the false-alarm rate with an
  exact Poisson interval and a bootstrap over whole videos for this reason. With zero false
  alarms in the 2 minutes of clip riding the exact upper bound is still about 113 per hour.
  A difference of one or two falls is noise.
- **The first 20 CWSA passes are no longer a test set.** Their failures have been studied and
  fixed, so numbers on them are tuning numbers.
