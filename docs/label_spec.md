# Label specification

Two label layers (brief §6.2): cheap box labels for the detector, cheaper
event timelines for the state machine and evaluation.

## 1. Box labels (detector training)

YOLO format, one `.txt` per frame: `class_id cx cy w h` (normalized).

| id | class | definition |
|---|---|---|
| 0 | `rider_up` | Person on the board, riding or clearly in riding posture (includes mid-trick, mid-air). Board contact or imminent contact. |
| 1 | `person_in_water` | Person swimming/floating/treading — head and shoulders (or less) above water, no riding posture. Includes deep-water-start position. |
| 2 | `board_loose` | A board with no rider on it (floating, tumbling, launched). Strong fall evidence. |

Box rules:
- Box the visible extent of the person (don't guess submerged limbs).
- Mid-fall frames (body airborne/impacting, board separating): label the person `rider_up` until they hit the water, `person_in_water` once immersed. Don't agonize — the state machine works on transitions, not perfect frame labels.
- Spray-occluded rider partially visible: box what's visible if identifiable as a person; skip if pure spray.
- Spotters/passengers visible in-frame: label them `person_in_water`? **No** — label boat occupants `rider_up`? **No.** Leave boat occupants unlabeled; they live inside the boat hull region and the detector should learn to ignore them. Swimmers unrelated to the run: label `person_in_water` (they are real detections the tracker must handle).

## 2. Event timelines (state machine + evaluation)

One CSV for the whole dataset (or per session): `video_id,t_seconds,label`

| label | meaning |
|---|---|
| `start` | Deep-water start begins (rider in water, rope taut / boat pulling) |
| `riding` | Rider up and riding (opens a riding segment) |
| `fall` | Moment of loss of control / body hits water. **The anchor for latency metrics.** Closes any open riding segment. |
| `swimming` | Rider settled in water post-fall (also closes a riding segment when there was no `fall`, e.g. intentional run-end) |
| `pickup` | Boat back at rider / rider on ladder |
| `end` | Clip ends or run ends without a fall (closes any open riding segment) |

Rules:
- `fall` timestamps at the first frame of irrecoverable loss of balance.
- Intentional run-ends (rider sinks deliberately): mark `swimming` without a
  preceding `fall`. Alerts there are acceptable behavior, tracked separately
  (brief §8) — the timeline distinction is what makes that measurable.
- Timestamp precision: ±0.25 s is fine; the matcher allows 1 s pre-slack.
