# Wake-Surf Fall Detection — Complete System Report

**What it is · how every piece works · why we chose it · the alternatives · and where it's still wrong**

*Prepared July 2026 · covers the Phase-1 implementation on `main` (commit `0575159`) and the design behind it.*

Priorities, in the order you care about them: **accuracy first, then portability, then efficiency.** This report is organized so you can see exactly how each design decision trades those three against each other — and Section 8 is an unsparing list of what's still broken.

---

## 1. Executive overview

The system watches the live video feed from a surf boat's aft-facing camera and raises a driver alert the moment the rider falls. It is deliberately **not** one big neural network. It is a short pipeline of small, independently-testable stages:

```
camera → detector → tracker → per-frame features → event state machine → alert + auto-clip
         (finds     (follows   (summarizes the      (decides "the run
          people)    the rider) rider's state)       just ended in a fall")
```

The core idea that shapes everything: **a wake-surf fall is not a single visual event, it is a temporal pattern** — a rider who was up and stable suddenly collapses, disappears into spray, and reappears (if at all) as a stationary swimmer shrinking toward the horizon while the boat drives away. So instead of asking a model "is this frame a fall?", the system tracks one rider through the whole lifecycle of a run and fires when that lifecycle ends in a fall rather than a clean finish.

Everything downstream of the detector is plain, interpretable Python you can read, unit-test, and explain to a manufacturer line by line. The detector is the only learned component, which is what keeps the whole thing cheap to build, cheap to run, and honest about its own failure modes.

**Where it stands today (Phase 1, zero custom training):** the pipeline is built, tested (44 automated tests), and runs end-to-end on real footage. But — stated bluntly, because an independent red-team pass forced the correction — **it has essentially not been measured.** The only labeled evaluation is two clips with one fall each. One "100% recall / 0 false alarms" clip is from a video I had marked as *training* data (so it's scored on data used to shape the logic), and the other is a hostile clip where it scored 0% recall and a false-alarm rate that annualizes to ~310/hour. True combined recall across the two is 1 of 2. That is an anecdote, not a benchmark, and Section 6 and Section 8 now say so without spin. The architecture is sound and the in-envelope clip shows the core mechanism working; what's missing is honest measurement and several fixes the red-team surfaced — all catalogued in Section 8.

---

## 2. The problem, and why it is genuinely hard

A useful mental model of the operating environment, because every design choice is a response to one of these:

| Condition | Why it breaks naive approaches |
|---|---|
| **Rider is small and far** | At rope length in a tower view the rider can be 20–150 px tall. Pose estimation needs pixels per limb; fine appearance cues vanish. |
| **Spray occlusion** | The wake throws a curtain of near-white spray that regularly hides part or all of the rider — mid-run, with no fall. |
| **The camera moves** | The boat pitches with ballast and speed; the horizon swings through every turn. Anything defined in fixed image coordinates drifts. |
| **The rider legitimately vanishes** | On a fall they submerge and/or leave frame; on the pickup loop the boat turns and they exit view for tens of seconds. "Gone" is normal, not an error. |
| **In-water is the normal state** | Every run *starts* with the rider floating (deep-water start) and many *end* with an intentional sink. "Person in water" alone can never be the alarm. |
| **Backlight and glare** | Low sun turns the rider into a silhouette and makes auto-exposure hunt; water is a mirror. |
| **Multiple people** | Passengers in the boat, swimmers near docks, other boats' riders all generate detections. |

The one thing working *for* us: unlike drowning detection (where real incidents are rare on video), wake-surf falls are abundant on YouTube. Data scarcity is not our bottleneck; data *quality and domain-match* is.

---

## 3. The three decisions that define the design

Before the component walkthrough, the three forks in the road — because "why this and not that" is most of what you asked for.

### 3.1 Track a box, don't estimate a pose

**Chosen:** represent the rider as a tracked bounding box and reason about its *behavior over time*.
**Rejected:** BlazePose / MoveNet-style skeletal pose estimation as the core.

*Why.* Pose models are built for near-field, well-lit, unoccluded single subjects (fitness, PT). Here the subject is tiny, spray-occluded, and — critically — pose models don't report "the person is gone." They hallucinate low-confidence limbs on truncated bodies, which is worst exactly at the moment of a fall. The closest published field (pool drowning-detection CV) went detector-plus-classifier, not pose, despite every incentive to use pose. Boxes are cheap, small-subject-tolerant, multi-person-capable, and degrade gracefully to "no detection," which we can *use* as signal.

- **Pros:** robust at small scale; cheap; gives a clean absence signal; matches literature precedent.
- **Cons:** throws away fine body-attitude information (upright vs horizontal vs inverted) that pose would give — useful for telling a trick from a fall. Recoverable later by running pose *on the rider's crop* as a refinement, not the core.

### 3.2 A hand-written state machine, not an end-to-end model

**Chosen:** a small deterministic state machine over per-frame features decides when a fall happened.
**Rejected (for now):** feed short clips to a 3D-CNN / video transformer that outputs "fall."

*Why.* An end-to-end video classifier needs far more curated data than we have, fails opaquely (you can't explain a miss to an OEM's engineers), and is heavier at the edge. The state machine needs zero training, every decision is explainable ("alerted because class flipped to swimmer and the track was lost 1.4 s with no upright reacquisition"), and it gives an honest baseline a learned model must beat. It is also the right shape for the safety framing: a driver can be told *why* it beeped.

- **Pros:** zero data to start; fully interpretable; trivially debuggable; cheap.
- **Cons:** ~11 hand-tuned thresholds that don't self-adapt to each boat/camera/lighting; a learned temporal model would likely be more accurate once data exists. This is a real limitation (Section 8) and the state machine is explicitly designed to be *replaceable* by a learned classifier later without touching the rest.

### 3.3 Single tower camera first, fuse the transom cam later

**Chosen:** build for one elevated (tower) camera, add the low transom camera as event-level confirmation in v2.
**Rejected:** pixel-level multi-camera fusion from day one.

*Why.* The two views share no calibrated overlap and fail differently (the transom lens is the first thing spray blinds; the tower sees over the spray curtain but makes the rider small). Late fusion — "did either view independently conclude a fall?" — is a few lines of logic; pixel-level fusion is a research project requiring calibration that varies per boat model. Start with the sensor that carries the most signal (tower), add the second as corroboration when it pays for itself.

- **Pros:** ships sooner; no calibration burden; robust to one camera being blinded.
- **Cons:** single-view means single-point blind spots (Section 8). Multi-camera-from-day-one is genuinely arguable and the red-team weighs in below.

---

## 4. The pipeline, component by component

Each stage: **what it is · how it works · why chosen · pros · cons · alternatives.**

### 4.1 Capture — `pipeline.py`

- **What:** OpenCV `VideoCapture` reads frames from a file (dev) or an RTSP/UVC stream (deployment). A `--stride N` option processes every Nth frame.
- **How:** each frame is timestamped `frame_idx / fps`; the effective frame rate is `fps / stride`, which every downstream time constant respects.
- **Why:** OpenCV is the universal, dependency-light way to pull video off almost any source; file and stream are the same code path, so a clip you test on and a live camera behave identically.
- **Pros:** trivially portable input; stride is a free throughput lever.
- **Cons:** full-frame decode + no region-of-interest cropping yet (efficiency cost, Section 8). Alternatives — GStreamer for lower-latency hardware-decoded RTSP on edge boards — are a deployment-time swap, not a rewrite.

### 4.2 Detector — `detector.py`

- **What:** a single-stage YOLO detector (stock YOLOv8n `person` in Phase 1; fine-tuned `rider_up`/`person_in_water`/`board_loose` in Phase 2).
- **How:** one forward pass predicts class + box at every feature-grid location; non-max suppression collapses duplicates. The wrapper auto-detects stock vs fine-tuned weights and filters classes accordingly — so upgrading the model is a config change, not a code change.
- **Why:** nano YOLO is 3–10 M parameters, fine-tunes on a few thousand images, quantizes to INT8 for NPUs, and runs real-time on cheap hardware. Measured here: **~30 fps at 960 px input on this Mac's GPU (MPS)** — comfortably real-time with headroom.
- **Pros:** the workhorse of edge detection; huge tooling ecosystem; the one place learning buys the most.
- **Cons:** the *only* learned component, so overall accuracy is capped by it; in Phase 1 it only says "person," which forces the geometry shim (§4.4) — the biggest current accuracy weakness.
- **Alternatives:** RT-DETR (transformer, marginally better small-object recall, heavier); YOLO11/YOLOv10 (newer, similar class); two-stage detectors (more accurate, too slow for the edge). Nano YOLO is the right accuracy/speed/portability point.

### 4.3 Tracker — `tracker.py`

- **What:** tracking-by-detection that assigns a persistent ID to each person across frames. Two implementations: `ByteTrackWrapper` (supervision's ByteTrack) for deployment; `SimpleIoUTracker` (dependency-free greedy IoU) for tests and fallback.
- **How:** each track carries a Kalman motion model predicting its next box; detections are matched by IoU. ByteTrack's signature trick is a **two-pass association that also matches *low-confidence* detections** — so when spray drops the detector's confidence, the weak box still attaches to the existing track instead of being discarded. A track unmatched for too long is marked lost — which *formalizes absence* as a timestamped signal.
- **Why:** the low-confidence second pass is precisely the spray-occlusion behavior we need; it's near-free compute (runs on CPU); and it turns "did the rider disappear?" from a bug into a measurement.
- **Pros:** holds ID through brief occlusion; cheap; the lost-track signal is load-bearing for the whole fall logic.
- **Cons:** the "primary rider = longest-lived person track" heuristic is fragile in multi-person scenes and after ID switches (Section 8). ByteTrack is also deprecated in supervision ≥0.30 (pinned `<0.30`).
- **Alternatives:** OC-SORT (better under non-linear motion — a good swap if the rider's erratic motion defeats the Kalman assumption); BoT-SORT/DeepSORT (add appearance embeddings for re-identification — more robust to ID switches but heavier and another model to run). Appearance-based re-ID is the natural upgrade if multi-person turns out to matter.

### 4.4 Per-frame features — `features.py`

- **What:** collapses each frame's raw detections + track state into one compact `FrameFeatures` record: smoothed class confidences (`rider_up`, `person_in_water`, `board_loose`), track presence and time-since-lost, box height fraction and its velocity, and a splash score.
- **How, and the two mechanisms that matter most:**
  - **Geometry shim (`split_person_conf`).** In Phase 1 the detector only says "person," so we infer state from box shape: an aspect ratio ≥ 1.4 *and* height ≥ 4% of the frame reads as `rider_up`; otherwise `person_in_water`. This is an explicit, throwaway stand-in for the trained classes.
  - **Primary-track attribution.** Class confidence is read from the **rider's own track only**, not from a max over every detection in frame. This fix (from real-footage testing) stops a seated passenger's squat box from inflating the "swimmer" signal while the rider is upright.
  - EMA smoothing (α = 0.45) damps single-frame detector flicker; box-height velocity is a finite difference over a 0.3 s window; the splash score is the fraction of near-white pixels around the rider's last box.
- **Why:** a thin, pure-Python feature layer means the decision logic is testable without a GPU and swappable independent of the detector.
- **Pros:** interpretable; cheap; the primary-track attribution measurably cut false suspicions.
- **Cons:** the geometry shim is **the single biggest accuracy weakness** — box aspect ratio is a terrible proxy for "upright vs in water" once the rider is small, and it is the direct cause of the stress-clip false alarms (Section 8). The whole shim exists only until Phase 2.
- **Alternatives:** the real fix is the trained classifier (Phase 2), which reads appearance (board underfoot, immersion, posture, spray) instead of box shape and is scale-robust.

### 4.5 The event state machine — `state_machine.py` (the heart)

- **What:** a per-rider lifecycle model: `IDLE → STARTING → RIDING → FALL_SUSPECTED → RIDER_DOWN → RECOVERY`. It is the reason "person in water" is only an alarm *after* riding.
- **How:**
  - **STARTING** absorbs the deep-water start (rider floating, no alarm). **RIDING** begins when the rider is up and stable.
  - From RIDING, a **suspicion** opens on any of three signals: the class flips to swimmer; the track is lost ≥0.5 s while the rider isn't confidently visible; or the box height collapses faster than 200% of its own height per second (a relative rate, so it fires even on a small distant box).
  - In **FALL_SUSPECTED**, a sustained upright reacquisition (≥0.3 s) cancels it — that's how a trick, a wave bounce, or a momentary spray occlusion rolls back without alerting.
  - At the end of a **1.5 s confirmation window**, the system alerts **only with positive corroboration** (a swimmer, a still-lost track, or a loose board). A suspicion that opened on a flicker and has nothing corroborating rolls back instead of alerting. This is the fix that killed the worst real-footage false positive.
  - **RIDER_DOWN** raises the alert; **RECOVERY** holds state through the pickup loop and suppresses re-alerts until the next run.
- **Why:** it encodes the domain physics (§2) directly, needs no data, and every transition is explainable. Track loss is treated as *evidence*, answering the "what if the rider leaves frame?" problem head-on rather than fighting it.
- **Pros:** interpretable; zero training; the corroboration rule is a principled precision guard; each transition is independently unit-tested.
- **Cons:** ~11 hand-tuned thresholds, global across all conditions, tuned partly on a single clip — a real overfitting and generalization risk (Section 8). It is designed to be swapped for a learned temporal model once data exists.
- **Alternatives:** a small TCN/GRU over the same per-frame features, or a micro video classifier on the ±1.5 s window around a suspicion — more accurate once trained, kept as a *refiner inside* the confirmation window so interpretability and latency survive.

### 4.6 Alert + auto-clip — `pipeline.py`, `clips.py`

- **What:** on `RIDER_DOWN`, a chime plays and a rolling buffer saves an mp4 spanning ~12 s before to ~6 s after the alert.
- **How:** every processed frame is JPEG-encoded into a ring buffer trimmed to the pre-roll length; the trigger snapshots the buffer and keeps recording through the post-roll; overlapping alerts extend one clip.
- **Why:** the saved clip is both the review artifact (a human confirms the alert — the ISO-21195 posture) and the **data flywheel** (every real-world alert, true or false, becomes a labeled training example). It's also a second product: automatic wipeout highlight reels.
- **Pros:** turns operation into training data; gives the driver something to look at; cheap to add.
- **Cons:** JPEG-encoding *every* frame even when nothing is happening is wasted work (Section 8); the chime is macOS-only right now.
- **Alternatives:** encode into the ring only the raw frames and JPEG lazily on trigger; or keep a short raw ring and re-decode from the source on save. Minor.

### 4.7 Evaluation harness — `metrics.py`, `evaluate.py`

- **What:** event-level scoring against hand-labeled timelines — the metrics that actually matter: fall recall, false alarms per riding-hour, median alert latency.
- **How:** each labeled fall is matched to the earliest alert within a window (−1 s to +3 s); unmatched alerts are false alarms; latency is alert-minus-fall. Timelines are simple CSVs (`video_id, t_seconds, label`).
- **Why:** detector mAP is a development signal, not the product metric. What a manufacturer cares about is "does it catch falls without crying wolf, fast enough to matter." This harness measures exactly that and nothing else.
- **Pros:** measures the real objective; cheap to label; borrows ISO-21195 targets (≥95% recall, ≤1 FA/day).
- **Cons:** only meaningful with enough labeled data — currently two clips, which is anecdote, not evidence (Section 8).

---

## 5. Deployment, portability, efficiency

**The stance: edge, not cloud.** Lakes have unreliable LTE, per-boat live-video streaming is expensive at fleet scale, and a fall alert is only useful within ~2 s — a budget you can't spend on encode→uplink→inference→downlink. So inference runs on the boat; the cloud is only for opt-in clip upload, fleet analytics, and over-the-air model updates.

**Hardware tiers:**

| Tier | Hardware | ~Cost | Role |
|---|---|---|---|
| Prototype | this Mac (MPS) | $0 | ~30 fps YOLOv8n; the whole stack develops here |
| Edge validation | Jetson Orin Nano | ~$249 | smoothest quantized (TensorRT INT8) path; the "credible demo" board |
| Cost-optimized BOM | Pi 5 + Hailo-8L | ~$150–180 | likely fleet BOM winner; more toolchain friction |
| Ruled out | bare Pi 5 (CPU) | ~$80 | measured too slow (~8.5 fps) for real-time |
| OEM endgame | NPU in the head unit | ~$0 marginal | "your existing hardware can run this" |

**Efficiency levers already present:** nano model, configurable input size, frame stride, CPU-only tracker/state-machine/metrics (the GPU only runs the detector). **Levers not yet pulled (Section 8/9):** ROI-cropping to the tow zone, adaptive frame-rate (run slow while nothing's happening, speed up on suspicion), a leaner deployment runtime than PyTorch, and lazy clip encoding.

---

## 6. What we measured (accuracy today) — and why you should not trust it yet

| Clip | Operating envelope | Recall | False alarms | Latency |
|---|---|---|---|---|
| `m1tMNU1tzPA-Scene-004` | clear, close, daylight, ~fixed view | 1/1 | 0 | 0.34 s |
| `aiRd7hJLA-Q` | handheld pan, sunset backlight, ~20 px rider | 0/1 | 2 (~310/h) | — |
| **Combined** | | **1/2 (50%)** | 2 | — |

An independent red-team pass took this table apart, and it was right to. The honest reading:

- **n = 2.** Two clips, one fall each. There is no statistical content in a "rate" computed over 2.1 seconds of riding. The brief's own evaluation protocol calls for ≥25 falls and ≥20 hours; this delivers about 0.007 hours.
- **The "100%" clip is training data.** `m1tMNU1tzPA` is tagged `split=train` in `sources.csv`. Reporting a success on it is scoring the model on the data used to shape it — and the corroboration rule and the primary-track change were both derived to fix failures on the *other* clip. The logic is fitted to the same two clips it's scored on. There is no held-out test set.
- **The false-alarm rate is bad, not zero.** The stress clip's 2 false alarms over 23 s of riding annualize to ~310/hour against a target of ≤~0.5/hour.
- **Neither clip is from the deployment sensor.** Both are YouTube (one handheld); the product runs on a fixed transom/tower camera with a different lens, mount, exposure behavior, and compression. The eval is partly measuring the wrong sensor.

What the in-envelope clip *does* legitimately show: when the detector sees the rider and they wipe out and vanish, the tracker-plus-state-machine fires correctly and fast (0.34 s). That's an existence proof that the core mechanism works on the *disappearance* class of fall — nothing more. Treat every number here as anecdote until there's a frozen, held-out, in-domain test set (Section 9, item 1).

---

## 7. Test coverage

44 automated tests, all passing, run in ~0.35 s with no GPU:

- **State machine (12):** deep-water start never alerts; class-flip fall; leaves-frame fall; trick rollback; late reacquisition; tracker-blip immunity; corroboration-required rollback; second falls after recovery.
- **Features (10):** the passenger-pollution fix; geometry shim boundaries; fine-tuned-class path; track timing.
- **Integration (8):** real synthetic-video I/O through the whole pipeline with a scripted detector — fall/no-fall event sequences, annotated output, clip pre/post-roll, stride validation.
- **Metrics (8) + tracker (5):** matching windows, false-alarm accounting, edge cases; track identity and lifecycle.

Real-footage validation (§6) is the complement to these — the synthetic tests prove the logic, the real clips prove (and stress) the perception.

---

## 8. Limitations and faults — the honest list

This section was rewritten after an independent adversarial red-team (four critics attacking accuracy, efficiency/portability, architecture, and data-validity, plus a consolidation pass) went through the actual source. Every fault below was verified against the code. They are grouped by severity; the four criticals are genuine defects that the two single-subject eval clips could never have revealed.

> **Status update (July 28):** a follow-up implementation pass fixed a substantial subset of these, verified by 75 tests, a second adversarial review round (which caught and forced fixes for five further defects in the new code itself: an escalation livelock via phantom tracks, a reacquire-region hijack by large boxes, frame-count vs wall-clock drift in track-loss timing, a silently-skipped identity lock, and a board-proxy that self-confirmed track losses and counted boat furniture as evidence), and real-footage re-runs: **C1** (rider identity now locked at RIDING with proximity re-acquisition — a passenger can no longer steal primary), **C2** (vanish-path corroboration must now be independent of the loss itself — splash-peak, preceding collapse, swimmer, or the re-enabled loose-board proxy — with a `vanish_alert_s` escalation so a never-reappearing rider still alerts, plus an alert cooldown), **C4** (portable `AlertSink`: macOS/Linux audio, terminal bell, or arbitrary command), **H5 partially** (configurable tow-zone ROI: measured 1.7× faster on the dev Mac, more on compute-bound boards), **M1/M2** (clip buffering and splash analysis now gated to active-run states — idle fleet-hours do no JPEG/HSV work), **M3** (least-squares smoothed relative height velocity), **L1** (model warm-up before the loop + frame-budget check that warns when the device can't keep up), and three latent bugs (unbounded `_hits` growth, frame-index time on live sources — now wall-clock, bogus-fps fallback). **Still open:** C3 (the eval set — needs labeling work), H1/H2/H3 (shim, per-install calibration, recession features — the Phase-2 accuracy program), H4 (lean INT8 runtime), H6 (deployment-domain footage), M4–M6, and the remaining latent items. The text below is preserved as-written for the record.

### Critical — these change what the system actually does

**C1. The "primary rider" is elected by cumulative hit-count, so in any multi-person scene a passenger silently steals the rider's identity the instant they fall.** `primary_person_track()` returns the person track with the most accumulated frames (`max(..., key=hits)`), and the hit counter only ever grows. When the rider's track breaks at the moment of a fall, a spotter, swimmer, or passenger who has been on screen the whole run now has more hits and becomes "primary." Because the feature layer reads the rider's state *exclusively* from the primary box, that passenger — read as `rider_up` from a tall seated box — sets `rider = True`, which **suppresses both the class-flip and track-loss fall triggers**, and keeps the "primary present" flag on, so the lost-track signal never fires either. Net effect: **a real fall in a multi-person scene can produce no alert at all.** Worse, "lost" as coded means "no person anywhere on screen for 0.5 s," not "the rider's track was lost" — in any multi-person frame it's structurally unreachable. Ironically, the earlier "passenger pollution" fix (read from primary only) *introduced* this by making one wrong primary able to hide the fall. Invisible on the two single-subject eval clips. *Fix: lock the rider's track ID once RIDING is confirmed, re-elect only after it's genuinely lost, and re-elect by position/envelope proximity — not global hits; derive "lost" from the locked rider's own track continuity.*

**C2. The corroboration gate is narrow and partly circular, so a whole class of falls gets no alert and benign occlusions can self-confirm.** The alert condition is `swimmer OR lost OR board_loose`. But `board_loose` is **dead code in Phase 1** — the stock detector keeps only the `person` class, so a loose board is never detected and that "nearly conclusive" third signal is always false. Height-collapse is a *trigger* but not an accepted *corroborator*, and the splash score is computed every frame but only stored in metadata — it gates nothing. So corroboration really reduces to `swimmer OR lost`. Two consequences: (1) a fall where the rider face-plants but stays framed as a tall spray-blob reads as `rider_up` — no swimmer, not lost — and **rolls back with no alert** (most dangerous for a conscious-but-in-trouble rider close astern); (2) a suspicion *opened* by track-loss is *confirmed* by the same track-loss, so a benign 2-second occlusion or camera pan can both raise and confirm an alarm. In practice Phase 1 reliably alerts on essentially one signature: the rider vanishing. *Fix: fuse cues by an evidence score; require an independent corroborator for the vanish path (fold in splash-above-threshold and "collapse preceded the vanish"); re-enable the COCO surfboard class as a board proxy.*

**C3. The accuracy story is an n=2 anecdote reported as a rate — and the headline clip is training data (§6).** Repeated here because it's the single most important fault for a portfolio piece: an OEM engineer who divides the numbers gets the opposite of the pitch. *Fix: label the ~90 scene clips already downloaded, freeze a held-out test set never touched during tuning, select thresholds on a separate dev split, report per-slice recall with confidence intervals, and call everything anecdotal until then.*

**C4. The only driver alert is a macOS `afplay` chime that silently does nothing on the Linux/ARM target hardware.** `_play_alert_sound()` is gated on `sys.platform == "darwin"`. On the ~$250 boat-local board this whole function is a no-op: the system detects the fall, saves a clip, prints a line — and never tells the driver. The alert *is* the product in Phase 1, and it doesn't exist off a Mac. *Fix: an `AlertSink` abstraction chosen by config — a helm buzzer over GPIO/relay, an NMEA-2000/CAN message to the existing MFD, or cross-platform audio (ALSA/`aplay`) — with the macOS chime kept only as a dev sink.*

### High — real accuracy, efficiency, or portability loss

- **H1. Aspect-ratio rider/swimmer split misreads normal riding.** The hard `aspect ≥ 1.4` cut sends *all* confidence to "swimmer" for a bent-knee carve, a spray-widened box, or a tower-cam-foreshortened standing rider. A sustained crouch then both opens a suspicion and corroborates it. This is the documented cause of the stress-clip false alarms and it's camera-geometry dependent, so it worsens on any mount unlike the tuning footage. *Fix: Phase-2 learned classes; interim, a hysteresis band + N-frame persistence and forbidding a class-flip-only suspicion from being confirmed by the same class signal.*
- **H2. No per-install calibration; every threshold is a global constant implicitly fit to two daylight clips.** The brief itself names an auto-calibrating riding envelope as necessary for fleet scale; there is none in the code. A steeply-down tower cam pushes a standing rider toward both the aspect and height cliffs. *Fix: learn each rider's median box aspect/height/region over the first minutes of riding and express thresholds relative to that, with a reset on mount/rider change.*
- **H3. The most fall-specific cue is absent from the features.** The design's own diagnostic signature is the post-fall *recession*: the rider becomes stationary in the world, shrinks, and drifts toward the horizon as the boat pulls away. The feature vector captures only box height and its velocity (the fall *onset*) — no box-center position, no image velocity, no distance-from-boat proxy. So confirmation can't tell a fallen, receding rider from an upright one merely occluded in place, and is forced onto the ambiguous track-loss boolean. *Fix: add boat-relative trajectory features (center velocity, monotonic shrink-toward-horizon, stationary-vs-boat-speed) as an independent corroborator.*
- **H4. Inference is hard-bound to Ultralytics/PyTorch with no edge backend, no quantization, and no frame-budget check.** `device=null` silently runs FP32 on CPU on a CPU-only board (~150–400 ms/frame → 2.5–6 fps), where a ~0.3–0.5 s fall falls *between* two inferences and recall silently collapses — while the Mac demo shows real-time. *Fix: a `Detector` interface with an exported INT8 ONNX/NCNN/TensorRT/Hailo model, plus a startup warmup+latency check that refuses to run (or drops `imgsz`) if it can't meet the frame budget.*
- **H5. `imgsz=960` runs over the whole 1080p frame every frame on a fixed camera.** The tow zone is a stable sub-rectangle, but most of every frame (sky, bow, horizon) is inferenced for nothing, and the large input size is exactly what makes CPU inference untenable. *Fix: crop to a calibrated tow-zone ROI and run at ~640 on the crop — same effective rider resolution, ~4–5× fewer pixels. This is the single biggest efficiency lever for a fixed camera.*
- **H6. Zero deployment-domain footage.** All four sources are YouTube; neither eval clip is from a fixed transom/tower cam. Mount geometry, marine wide-angle lens, re-encode artifacts, exposure behavior, and vibration all differ, and YouTube-tuned CV typically drops sharply across that gap — in an unmeasured direction. *Fix: capture even 30–60 min from a phone/GoPro clamped at true camera height and use it as a held-out domain-shift slice before any accuracy claim.*

### Medium — real, bounded

- **M1. Unconditional per-frame JPEG encoding.** Every processed frame is JPEG-encoded into the clip ring even during the overwhelming majority of fleet-hours spent IDLE with nobody surfing — a continuous libjpeg tax competing with the detector for starved cores, then discarded. *Fix: only buffer when state ≠ IDLE; downscale review frames; use hardware JPEG.*
- **M2. Dead splash compute.** `compute_splash_score` runs a per-frame HSV conversion whose result changes no decision (it only lands in metadata) — wasted compute on the one positive cue that could break C2's circularity. *Fix: wire splash into corroboration, or compute it lazily only inside the confirmation window.*
- **M3. Noisy height-collapse math.** A 2-sample endpoint difference over *unsmoothed* height, divided by the current (post-shrink) height, amplifies box jitter on small riders into false collapses while under-measuring genuine fast ones — and the collapse band sits right next to the rider/swimmer height cliff. *Fix: smooth before differentiating, least-squares slope over the window, normalize by a trailing median height.*
- **M4. Fixed 1.5 s window and boolean corroboration give no tunable operating point.** The vanish path always pays the full 1.5 s; the "0.34 s latency" is an early-suspicion + matcher-slack artifact on n=1, not a clean confirmed-decision latency. With a hard boolean and ~11 coupled thresholds there's no ROC to slide toward a target false-alarm rate. *Fix: an evidence accumulator (weighted cues or a tiny learned head) that alerts when cumulative evidence crosses a calibrated threshold — fast on clear falls, patient on ambiguous ones.*
- **M5. No fall-vs-trick model.** The only defense against calling a surface-360 or method air a fall is the 0.3 s upright-reacquire window; any intentional immersion longer than that corroborates into an alert. *Fix: a tiny clip classifier (X3D-XS/MoViNet) on the rider crop, run only when a suspicion opens.*
- **M6. `supervision<0.30` pin drags a heavy tree for ~40 lines of glue.** It pulls scipy/matplotlib/pandas onto a flash-scarce board and pins a deprecated, about-to-be-removed API. *Fix: vendor a standalone ByteTrack or add a Kalman model to the existing `SimpleIoUTracker`, and drop supervision from deployment deps.*

### Low — real but minor

- **L1. Lazy model load inside the hot loop** → a multi-second blind window at boot; if the boat powers on with a rider already up, early falls can be missed. *Fix: build and warm the model before the capture loop; expose a "ready" gate.*
- **L2. Synchronous single-thread loop, `stride=1`** wastes a multicore board and runs the detector at full capture fps for signals that need a few Hz. *Fix: pipeline decode and inference; use stride as a fallback lever (ROI crop is better).*
- **L3. EMA smoothing lags a real class flip** across several frames (stacking latency) without curing the sustained misread it was added for. *Fix: asymmetric smoothing (fast attack, slow release) + persistence gate once learned classes remove the flicker source.*
- **L4. ISO-21195 framing overreaches.** Quoting a 95%-recall / ≤1-FA-day life-safety target next to a measured 1-of-2 on the wrong sensor is a credibility risk; the RGB-only-is-sufficient claim is asserted, not validated, against the plan's own evidence that every commercial MOB product fuses thermal/radar. *Fix: report measured recall with n and a confidence interval; frame Phase 1 as a feasibility probe; if genuine ≥95% is the goal, budget a cheap second modality.*

### Latent bugs the critics flagged in passing (not yet manifest, but real)

- **The hit-counter (`_hits`) grows unbounded** — one entry per track ID ever seen — a slow memory creep over 24/7 operation and the mechanism behind C1's identity theft.
- **Time is frame-index arithmetic (`t = frame_idx / fps`), not wall-clock.** On a board that drops frames, every seconds-based threshold and the latency measurement silently desync from real time. Live deployment needs monotonic timestamps.
- **`cap.get(FPS)` silently falls back to 30.0.** Many RTSP streams report 0 or wrong fps; when they do, every temporal threshold is silently wrong with no warning.
- **Falls during STARTING can never alert.** A suspicion only opens from RIDING, and STARTING→RIDING needs 0.8 s of upright dwell. A hard deep-water-start face-plant, or a rider up for < 0.8 s then down, produces no alert.
- **Splash is computed at a stale last-known box after track loss** — so if splash is ever promoted to a corroborator, it reads spray at a frozen wrong location.
- **No alert de-bounce/cooldown across a run** — a persistent corroborator (a long benign occlusion, a sustained misread) can re-fire the alert every recovery cycle, spamming the driver.
- **The eval matcher is greedy, not globally optimal** — in dense fail-compilation footage an early alert can consume a later fall's match window, distorting recall/latency once n grows past 2.
- **The splash near-white mask saturates on sun glare/backlit water** — exactly the stress-clip condition — so naively OR-ing splash into corroboration would *add* false alarms on the footage it's meant to help.

### What the red-team raised but I'm *not* treating as faults (with why)

- **"Go dual-camera now."** Phase-1 single-tower-cam is a defensible scope choice; a second detector doubles inference on a $250 board, directly hurting the portability/efficiency priorities. Only the *cheap* part — tagging feature streams by camera ID so fusion isn't a later rewrite — is worth doing now.
- **"The torch stack won't fit on a cheap board at all."** Overstated — it fits on a Pi 5 8GB / Orin Nano. The real, kept fault is *speed* (H4), not fitting.
- **"The next supervision release will break the pipeline."** The `<0.30` pin prevents exactly that; the real, kept fault is the heavy dependency and eventual manual migration (M6), not a spontaneous break.
- **"The in-envelope success is self-corroborating (circular)."** Its own 0.34 s latency disproves it for that clip — the suspicion opened ~1.16 s *before* the labeled fall via a different signal (class-flip/collapse) and was confirmed by track-loss later, i.e. two different signals. The *general* circularity (C2) is real and kept; this specific clip isn't an instance of it.

---

## 9. How to do better — ranked

Ordered by return on effort, folding in the red-team. The first tier are cheap, mostly-mechanical fixes that remove *known-broken* behavior; the second tier is the accuracy program; the third is portability hardening.

**Tier 1 — fix the known defects (days, not weeks)**

1. **Freeze a real eval set before touching anything else (C3, H6).** Label the ~90 scene clips already downloaded, split *by channel* into dev/test, never inspect the test set during tuning, and add a held-out slice of true fixed-camera footage. Every accuracy decision after this is only as trustworthy as this step. Report per-slice recall with confidence intervals; call current numbers anecdotal.
2. **Lock the rider's track identity (C1).** Pin the primary track once RIDING is confirmed; re-elect only after genuine loss, by envelope/position proximity, not global hits. Derive "lost" from the rider's own track. This closes a silent false-negative in every multi-person scene.
3. **Make the alert actually fire on the target (C4).** An `AlertSink` interface — helm buzzer / NMEA-2000 message / ALSA audio — chosen by config. Without this the product is silent on the hardware it ships on.
4. **Fix the corroboration logic (C2).** Fuse cues by score; require an independent corroborator for the vanish path; re-enable a board proxy; wire in the already-computed splash (with a glare-robust threshold — see the latent-bug list). Add an alert cooldown.

**Tier 2 — the accuracy program (the real product)**

5. **Phase 2: fine-tune the detector with real classes.** Single biggest accuracy win; deletes the aspect-ratio shim (H1) entirely; scale- and geometry-robust `rider_up`/`person_in_water`/`board_loose`.
6. **Add recession/trajectory features (H3).** The highest-signal fall cue — stationary-and-shrinking-toward-horizon — is currently absent; add it as an independent corroborator.
7. **Auto-calibrate per install (H2).** Learn each boat's riding envelope in the first minutes and express thresholds relative to it, replacing the brittle global constants.
8. **Replace the boolean gate with an evidence accumulator (M4), and add a fall-vs-trick clip classifier (M5)** once labeled data exists — kept as refiners so interpretability and the latency budget survive.

**Tier 3 — portability & efficiency hardening**

9. **ROI-crop to the tow zone at ~640 (H5)** — the single biggest efficiency lever on a fixed camera.
10. **Export to a lean INT8 runtime with a startup frame-budget check (H4).** The portability unlock for cheap edge boards; also stops recall from silently collapsing on slow hardware.
11. **Shed weight:** vendor ByteTrack / add a Kalman model to `SimpleIoUTracker` and drop supervision (M6); gate/downscale clip encoding (M1); warm the model before the loop (L1); switch to wall-clock time and validate camera fps (latent bugs).
12. **Add the transom camera as event-level confirmation** for a second opinion when the tower view is blinded — after the single-camera path is solid.

---

## 10. Bottom line

The **architecture** is sound: the detector → tracker → feature → state-machine decomposition is the right shape for this problem, it's interpretable, it's cheap in principle, and on the one in-domain-ish clip the core disappearance-detection mechanism works and is fast. That is the real asset here, and it's worth being proud of.

But the honest status, after the red-team, is **"promising architecture, essentially unmeasured, with four known-critical defects"** — not "working proof-of-concept." Specifically: the primary-rider election silently breaks in any multi-person scene (C1); the alert doesn't fire on the target hardware (C4); the corroboration logic only reliably catches the vanish class of fall (C2); and the accuracy numbers are an n=2 anecdote scored partly on training data (C3). None of these were visible in the demo, which is exactly why the red-team mattered.

None of it is a dead end. Every fault in Section 8 has a concrete, ranked fix in Section 9, and the design was deliberately built so those fixes slot in without a rewrite. The sequencing is clear: **Tier-1 first** (freeze a real eval set, lock the rider identity, make the alert fire, fix corroboration) — days of work that convert known-broken behavior into known-working behavior — **then the Phase-2 detector and the accuracy program.** Do Tier 1 and you have something you can honestly measure; do Tier 2 and you have something you can defensibly put in front of a manufacturer. Skipping straight to the manufacturer with the current numbers is the one path to avoid, because an OEM engineer will divide 1 by 2 in about ten seconds.
