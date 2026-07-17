# Phase 1 baseline — real-footage findings

First end-to-end test of the zero-training baseline (stock YOLOv8n `person`
detector + ByteTrack + geometry shim + event state machine) on real YouTube
wake-surf footage. Dated 2026-07-17.

## What was tested

| Layer | How |
|---|---|
| Data pipeline | `download_videos.py` → `split_scenes.py` on 4 real YouTube videos (2 fail compilations, 1 instructional, 1 single-fall clip) |
| Detector | YOLOv8n via CoreML/MPS on this Mac — **33 ms/frame (~30 fps) at imgsz=960** |
| Full pipeline | `pipeline.py` over real clips, annotated output inspected frame-by-frame |
| Evaluation harness | `evaluate.py` against hand-labeled `timelines.csv` |
| Logic | 43 unit + integration tests (synthetic video I/O, scripted detector) |

## Headline result (event-level, real footage)

| Clip | Envelope | Recall | False alarms | Latency |
|---|---|---|---|---|
| `m1tMNU1tzPA-Scene-004` | in-envelope: clear, close, daylight, ~fixed view | **1/1 (100%)** | 0 | 0.34 s |
| `aiRd7hJLA-Q` | out-of-envelope: handheld pan, sunset backlight, tiny distant rider | 0/1 (0%) | 2 | — |

The in-envelope clip is the design target and the system nails it: rider
tracked while riding, then a correct `rider_down` the instant they wipe out and
vanish into the splash (corroborated by **track loss** — the exact
"submerges / leaves frame" signature the architecture is built around), 0.34 s
after fall onset.

## What broke, and what it means

1. **Geometry shim fails on tiny/distant/backlit riders.** On the stress clip
   the rider was often <20 px tall and backlit by sunset; the aspect-ratio
   rider-vs-swimmer split (the Phase-1 stand-in for trained classes) flickered,
   reading a standing-but-tiny rider as a squat "swimmer." This produced the 2
   false alarms. **This is the empirical case for Phase 2 fine-tuning** — a
   learned `rider_up`/`person_in_water` classifier keys on appearance (board,
   posture, immersion, spray) instead of box shape and is unaffected by scale.

2. **Handheld camera panning away from the rider is out of scope.** The stress
   clip's real fall happened while the operator had panned to a passenger; the
   pipeline (correctly, given a fixed-camera assumption) never saw it. Real
   deployment uses a fixed tower cam, so this failure mode disappears — but it
   confirms the design depends on the camera staying on the tow zone.

## Bugs found and fixed during this pass

- **Passenger pollution (architectural):** class confidence was a global max
  over *all* detections, so a seated passenger's squat box inflated
  `person_in_water_conf` even while the rider was clearly up. Fixed by
  attributing rider state to the **primary track only** (`features.py`); cut
  the mid-riding suspicion oscillation roughly in half. Regression test:
  `test_passenger_swimmer_box_does_not_pollute_rider_state`.
- **Alert on zero evidence (logic):** the state machine alerted at
  confirmation-window expiry even with no swimmer, no track loss, and no loose
  board — a pure detector flicker. Now requires positive corroboration or it
  rolls back (`suspicion_cleared` / `no_corroboration`). This killed the worst
  false positive on the stress clip. Regression test:
  `test_flicker_without_corroboration_rolls_back_no_alert`.
- **supervision `ByteTrack` deprecation:** silenced the specific warning and
  pinned `supervision<0.30` (removal version) in `pyproject.toml`.
- **`--quiet` CLI flag** added to `pipeline.py` for parity with the API.

## Next steps this points to

- Phase 2 fine-tuning is now empirically motivated, not assumed — the shim's
  failure on small subjects is the concrete driver.
- Label more clips (the `timelines.csv` harness is proven and cheap) to get a
  statistically meaningful in-envelope baseline before training.
- Prioritize in-envelope footage (fixed tower view, daylight) for the eval set;
  keep stress clips as an explicit hard slice, not the headline benchmark.
