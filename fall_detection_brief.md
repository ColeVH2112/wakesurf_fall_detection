# Wake-Surf Fall Detection from Boat Cameras
## Research & System Design Brief

**Prepared:** July 16, 2026
**Scope:** A live computer-vision system that watches a surf boat's integrated cameras (low transom/surf-platform camera + elevated tower camera) and alerts the driver when the rider falls. Constraints: real-time, cheap at fleet scale, buildable by one person on a Mac with ~$400 of Modal cloud compute, trained largely from YouTube footage, and convincing as a proof-of-concept for a boat manufacturer.

**Research method:** This brief is backed by a multi-agent deep-research pass: 6 parallel search angles → 27 sources fetched → 96 falsifiable claims extracted → the top 30 put through 3-vote adversarial verification (a claim needed to survive attempted refutation by independent verifiers). 10 claims survived; 20 were refuted and are **not** relied upon here (§13 lists both). Everything not tied to a cited source is engineering judgment, and is labeled as such.

---

## 1. Executive summary

**Nobody has built this.** The research pass found no product and no published paper that targets fall detection for wake surfing or wakeboarding behind tow boats. The nearest neighbors are open-ocean man-overboard (MOB) systems and pool drowning-detection CV — both informative, neither directly transferable. That makes this a genuinely open niche, which is great news for a portfolio project and for your conversations with a boat company.

**Your instinct about BlazePose was right.** Pose estimation is the wrong core for this problem: the rider is small, frequently occluded by spray, and — as you suspected — pose models behave badly (they hallucinate, they don't report "absent") exactly when the person submerges or leaves frame, which is the moment you care about. The closest academic field (drowning-detection CV) converged on **detector + lightweight classifier** pipelines, not pose estimation.

**Your zone/threshold idea is half right.** Treating the rider as a tracked box (like surveillance people-counting) is the correct foundation. Fixed spatial boundaries are the wrong trigger: the camera moves with the boat, the wake moves with ballast and speed, riders legitimately carve across the frame, and the actual fall signal is a *temporal pattern* — not a line crossing.

**Recommended design:** a small fine-tuned **object detector** (YOLO-class, classes like `rider_up` / `person_in_water` / `board_loose`) feeding a **multi-object tracker** (ByteTrack-style), feeding a **temporal event state machine** that models the whole lifecycle of a run (deep-water start → riding → fall → swimmer → pickup). Track *loss* is treated as evidence, not failure. Runs in real time on cheap hardware; every component is understandable, debuggable, and trainable within your budget.

**Deployment answer:** edge, not cloud. Lakes have unreliable LTE, live video streaming per boat is expensive at fleet scale, and a fall alert is only useful within ~1–2 seconds. Prototype on your Mac (more than fast enough), then validate on a ~$250 Jetson-class board. Published edge-benchmark numbers you'll find on blogs did not survive verification — buy one board and measure.

**The plan:** four phases — (0) data tooling and YouTube corpus, (1) a zero-training baseline with an off-the-shelf person detector + tracker + hand-written state machine, (2) fine-tuned detector on your own labeled classes via Modal, (3) a polished real-time demo with auto-saved fall clips. The auto-clip feature doubles as a product wedge: the same pipeline that detects falls also captures every wipeout as a shareable highlight — arguably the easier feature to sell to an OEM, with safety as the headline.

---

## 2. The problem, precisely

### 2.1 What the cameras see

A modern surf boat typically carries at least two aft-facing cameras:

| Camera | Position | What it sees | Problems |
|---|---|---|---|
| **Tower cam** | ~2.5–3 m up on the wake tower, looking aft and slightly down | The rider, the whole wake, the horizon; rider framed against water | Vibration/shake, glare, rider gets small if the rope is long |
| **Transom / surf-platform cam** | ~0.5 m above the waterline at the stern | Close-up of the wake face and the rider's lower body | Constant spray on the lens, water droplets, the wake's curl frequently occludes the rider entirely |

Wake surfing puts the rider ~3–8 m behind the boat at ~10–12 mph, riding the wake with no rope (after dropping it at the start). Wakeboarding puts the rider ~15–25 m back at ~18–24 mph on a rope. The tower camera is the primary sensor for both; the transom camera is a supplementary close-range view (and the first thing to be spray-blinded). *(Distances/speeds are common practice figures, stated here as approximations.)*

### 2.2 What a fall actually looks like (the temporal signature)

This is the single most important observation in the brief, because the whole architecture falls out of it. A wake-surf fall is not one visual event — it's a *sequence*:

```
RIDING                 FALL ONSET              SUBMERGED/OCCLUDED        SWIMMER
rider upright,    →    bounding box height  →  detector loses the    →   head & shoulders
stable position        collapses rapidly,      person for 0.5–2 s        reappear, nearly
relative to wake,      body displaces          behind splash/spray       stationary in the
tall aspect ratio      sideways/down,                                    world; in the image
                       splash bloom                                      they SHRINK and drift
                                                                         toward the horizon as
                                                                         the boat pulls away
```

The boat keeps moving at ~5 m/s while the fallen rider becomes essentially stationary — so within 2–3 seconds of a fall, the rider is receding, small, and low in the water. Then the driver turns, and the rider legitimately leaves the frame entirely during the pickup loop.

Two design conclusions follow immediately:

1. **"Person left the frame / detection lost" is not a failure mode to be worked around — it is part of the signal.** Any architecture that panics when detection drops (pose estimation, naive per-frame classification) is fighting the physics of the event.
2. **"Person in the water" alone is not an alarm.** Every run *starts* with a deep-water start (rider floating, board up) and many runs *end* with an intentional sink. Only a state machine that knows the rider was RIDING can interpret "now they're swimming" as a fall.

### 2.3 Requirements

| Requirement | Target | Why |
|---|---|---|
| Detection latency | Alert within ~2 s of the fall | Driver response and pickup loop; anything under a few seconds is fine, 30+ s is useless |
| Event recall | ≥95% of falls detected | Borrowed from the ISO 21195 MOB benchmark (§3.3) |
| False alarms | ≤ ~1 per outing | An occasional spurious chime is tolerable for an advisory system; constant crying-wolf kills trust |
| Compute | Real-time (≥15 FPS effective) on ≤$250 boat-local hardware | Fleet-scale unit economics; lakes lack reliable connectivity for cloud (§9) |
| Alert action | Chime + screen banner only | Advisory "digital spotter." No engine control in v1 — keeps the system out of safety-critical territory (§11) |
| Multi-person tolerance | Spotter's body parts in frame, swimmers near docks, other boats' riders must not confuse it | Real lake conditions |

---

## 3. Prior art: what exists, and what pointedly doesn't

### 3.1 Recreational MOB products are wearables, not cameras — *verified, high confidence*

The commercial man-overboard products actually sold for recreational boats — **Fell Marine MOB+** and its OEM twin **Mercury 1st Mate** — contain no camera and no computer vision at all. They are RF proximity systems: a wearable fob talks to a boat-mounted hub, and when the wearer (and fob) hit the water, signal loss triggers an engine cutoff and alarm. *(Verified 3-0 against primary sources: [mercurymarine.com/1st-mate](https://www.mercurymarine.com/us/en/smartcraft/vessel-intelligence/1st-mate), [fellmarine.com](https://www.fellmarine.com/).)*

**What this means for you:** the incumbent solution requires the rider to wear something, requires per-person setup, and cuts the engine (overkill and annoying for a surf session where falling is routine). A camera system that requires *nothing worn* and merely informs the driver is a genuinely different product, not a worse version of an existing one. It also means there is no camera-based incumbent to displace.

### 3.2 Camera-based MOB systems exist — but never as a single RGB camera — *verified, high confidence*

Where commercial systems do use vision — **Sea.AI** (thermal + low-light RGB cameras + custom neural nets) and **MARSS MOBtronic** (micro-radar as the primary tripwire + thermal cameras + video analytics) — they always fuse multiple sensor modalities. No pure-RGB commercial MOB product was found. *(Verified 3-0: [sea.ai](https://www.sea.ai/mob-detection-with-sea-ai/), [marss.com](https://marss.com/products/mobtronic/).)*

**Read this carefully, because it cuts both ways.** The industry's avoidance of RGB-only vision is a warning: open-water person detection with one visible-light camera is considered too unreliable for life-safety certification. *But their operating envelope is nothing like yours.* Those systems must detect an unexpected, unpredicted fall from a 30 m deck rail, at night, in rain, anywhere along a 300 m ship, within seconds, autonomously. Your system watches **one known person, at a known distance, in a known region of the frame, in daylight, during a supervised activity, as an advisory aid**. The wake-surf problem is a dramatically easier instance of the general problem — that's precisely why a $250 RGB-only system is plausible here when it isn't at sea. Your brief to a manufacturer should make this contrast explicitly.

### 3.3 The ISO 21195 standard hands you your product framing — *verified, medium confidence*

ISO 21195:2020 (MOB detection systems, written for passenger ships) requires that automated detections be treated as **indications reviewed by a human operator** — not autonomous alarms — and the performance bar cited across the industry is **≥95% detection probability with ≤1 false alarm per day**. *(Human-in-the-loop clause verified against the ISO preview text, 2-1: [iso.org/standard/76051.html](https://www.iso.org/standard/76051.html); the 95%/1-per-day figures corroborated across competing vendors but not confirmed against the paywalled full text, 2-1: [marss.com](https://marss.com/about/news/safety-at-sea-overcoming-the-challenges-of-man-overboard-technology/).)*

**What this means for you:** your "driver alert only" decision isn't a compromise — it's exactly the posture the relevant international standard mandates even for ship-scale systems. Borrow the framing ("indication + human confirmation") and borrow the metrics (≥95% detection, ~1 false alarm/day) as your published evaluation targets. That vocabulary will land well with a manufacturer.

### 3.4 Pool drowning-detection CV: the closest solved analog — *verified, high confidence*

The most-studied "person in trouble in water, seen by camera" problem is pool drowning detection (products: Poseidon, AngelEye, SwimEye; plus a steady academic literature). Two architecture patterns dominate the published research, and **neither is pose estimation**:

1. **Frame-level CNN classification** — classify whole frames/crops with a pretrained backbone (SqueezeNet, GoogleNet, AlexNet, ShuffleNet, ResNet50 compared in one study). *(Verified 3-0: [MDPI Information 14(1):52](https://www.mdpi.com/2078-2489/14/1/52).)*
2. **Two-stage detector + lightweight classifier** — a YOLOv5n detector finds the human body, then a small specialized network (a "drowning detection network" built on a deep Gaussian model) classifies the state. *(Verified 3-0: [IET Image Processing](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/ipr2.12765).)*

The same literature names its own core obstacles: **scarcity of real incident footage, subtlety of the visual cues, and the need for real-time inference** *(verified 2-1, same IET paper)* — a near-perfect preview of your challenges, with one big difference in your favor: wake-surf falls are *abundant* on video (every beginner session and every "fails" compilation is full of them), whereas real drownings are mercifully rare on camera. Your data problem is strictly easier than theirs.

**What this means for you:** the literature-validated pattern for water-person-state problems is exactly the two-stage shape recommended in §5: detector first, lightweight temporal/state reasoning second. You'd be following the strongest precedent available, adapted to a moving camera.

### 3.5 Wake-boat OEMs: cameras yes, intelligence barely

Surf boats increasingly ship with multi-camera systems (e.g., Garmin Surround View, a six-camera system marketed as able to distinguish swimmers and paddleboarders from boats — the closest OEM precedent for on-boat person-aware CV, per secondary reporting at [boatingmag.com](https://www.boatingmag.com/gear/garmin-surround-view/)). No manufacturer feature resembling rider fall detection surfaced anywhere in the research pass. The cameras and screens are already on the boats; the intelligence isn't. That's your opening, and it's also the integration risk flagged in §9.3 — the feeds live inside proprietary head units.

### 3.6 What did NOT survive verification (do not build on these)

Twenty claims were refuted 0-3 or 1-2 by adversarial verification. The ones you'd most plausibly have found and trusted on your own:

- A flood-rescue paper's hybrid **YOLO + optical flow + Kalman + BlazePose** pipeline claiming F1=0.945 at ~21 FPS on a Raspberry Pi 5 — refuted on multiple counts; do not cite those numbers.
- Blog benchmark figures: **Pi 5 + Hailo-8 ≈ 77 FPS @ 5W**, **Jetson Orin Nano ≈ 157 FPS @ 7 ms** — refuted (0-3). Real numbers depend heavily on model, quantization, and pipeline; measure your own (§9.2).
- **Jetson Orin NX ≈ 2× a Pi 5 + Coral TPU** on YOLOv5 — refuted (0-3).
- Fleet-economics figures (an ~$8k L4 server handling ~24 streams; ~$2.50/camera/month edge analytics) — refuted (0-3).
- Claims that Poseidon/SwimEye use specific alarm logic (e.g., "10 s motionless on the bottom") — refuted/unsupported; vendor pages don't disclose their logic.

One verified negative *did* survive and matters: a **bare Raspberry Pi 5 (CPU-only) cannot run real-time detection** — benchmarked at ~118 ms/inference for YOLOv8n (~8.5 FPS) and ~211 ms for YOLOv8s *(verified 2-1 against the arXiv PDF: [arxiv.org/pdf/2502.15737](https://arxiv.org/pdf/2502.15737))*. So the cheapest viable edge tier is SBC **plus accelerator**, or a Jetson-class board.

---

## 4. Your two ideas, critiqued honestly

### 4.1 Idea 1: BlazePose / limb tracking — reject as the core, keep as a garnish

**What BlazePose is:** a two-stage, single-person pose pipeline (MediaPipe). Stage one detects a person region; stage two regresses 33 body landmarks inside that crop. It's engineered for near-field, well-lit, mostly-unoccluded subjects — fitness apps, physiotherapy — at phone frame rates.

**Why it fails here, mechanism by mechanism:**

1. **Subject scale.** At 15–25 m from a tower cam at 1080p, the rider might span only ~80–200 px. Landmark regression needs enough pixels per limb; below roughly 100–150 px of person height, keypoints get noisy to useless. *(Engineering judgment; scale figures are geometry estimates.)*
2. **Occlusion topology.** Spray routinely hides the lower body. Pose models don't fail gracefully on truncated bodies — they emit low-confidence hallucinated legs. Your downstream logic then has to decide which limbs to disbelieve, which is a worse version of the problem you started with.
3. **The failure IS the event.** When the rider submerges or exits frame, a pose model gives you garbage or nothing, with no principled "person is gone" signal. You'd end up bolting a detector+tracker underneath anyway to know whether anyone is there — at which point the pose layer is decoration.
4. **Single-person assumption.** A spotter's shoulder in the tower cam's edge, a swimmer near a dock, a second boat's rider — crop-based single-person pipelines mis-lock in exactly these situations.
5. **No precedent.** The drowning-CV literature — the closest field, with every incentive to use pose — went detector+classifier instead (§3.4, verified).

**What survives:** once the detect+track core exists (§5), a pose model run *on the tracked rider's crop from the tower cam* can add a "body attitude" feature (upright vs. horizontal vs. inverted) to sharpen fall-vs-trick disambiguation. That's a Phase-4 experiment, not the foundation. Verdict: **your worry was correct, and it's disqualifying for the core.**

### 4.2 Idea 2: detection box + zone/threshold — right primitive, wrong trigger

**What you got right (most of it):**
- Person-as-bounding-box from a detector is the correct, robust primitive — exactly the "surveillance people-counting" toolchain you referenced.
- Box-level analytics are cheap, small-subject-tolerant, multi-person-capable, and trainable with modest data. The whole recommended architecture (§5) is built on this instinct.

**Why fixed zones/thresholds alone fall apart:**

1. **The camera platform moves.** The boat pitches with ballast/speed (surf systems deliberately list the hull), the horizon swings through every turn, and trim changes the camera's pitch several degrees between runs. A zone painted in image coordinates is painted on sand.
2. **The wake moves.** Wake shape and the rider's sweet spot shift with ballast configuration, speed, and surf-system settings — the "wave threshold" isn't a fixed image region either.
3. **Riders cross your line on purpose.** Carving across the face, transferring across the wake, lofting airs — normal riding violates spatial boundaries constantly. Zone-exit as an alarm = false-positive machine.
4. **The event you care about isn't a crossing.** A fallen rider mostly *disappears* (splash/submersion) then *reappears shrinking toward the horizon*. Neither is a zone transit; a zone system is blind to the actual signature (§2.2).
5. **Every install is different.** Camera height, lens FOV, and mounting angle differ per boat model; hand-tuned pixel zones don't fleet-scale.

**What survives (a lot):** normalized rider position (relative to a detected horizon and learned wake region), box scale, and box aspect ratio are all *features* the state machine consumes. A learned "usual riding envelope" — auto-calibrated during the first minutes of riding on each install — is a useful prior and a sanity check. Verdict: **keep the box, keep the spatial features, throw away the static boundary as the decision-maker, replace it with temporal state logic.**

---

## 5. Recommended architecture

### 5.1 The pipeline

```
                    ┌───────────────────────────────────────────────────────────┐
 Tower cam ──RTSP──▶│ 1. CAPTURE      720–1080p @ 15–30 fps, per camera         │
 Transom cam ─(v2)─▶│                                                           │
                    ├───────────────────────────────────────────────────────────┤
                    │ 2. DETECTOR     fine-tuned YOLO-class nano/small model    │
                    │    classes: rider_up · person_in_water · board_loose      │
                    ├───────────────────────────────────────────────────────────┤
                    │ 3. TRACKER      ByteTrack-style: Kalman prediction +      │
                    │    two-pass IoU association (keeps ID through spray dips) │
                    ├───────────────────────────────────────────────────────────┤
                    │ 4. EVENT STATE MACHINE  (per tracked rider)               │
                    │    IDLE ─▶ STARTING ─▶ RIDING ─▶ FALL_SUSPECTED           │
                    │                  ▲                    │ confirm ≤2 s      │
                    │                  │                    ▼                   │
                    │              (new run)          RIDER_DOWN ──▶ RECOVERY   │
                    │    features: class votes · box-height velocity · track    │
                    │    continuity · splash burst · position vs horizon/wake   │
                    ├───────────────────────────────────────────────────────────┤
                    │ 5. (later) TEMPORAL CLASSIFIER on 1–2 s track-crop clips  │
                    │    fall vs trick vs intentional-end disambiguation        │
                    ├───────────────────────────────────────────────────────────┤
                    │ 6. ALERT + CLIP  chime & banner on helm/phone;            │
                    │    auto-save last 20 s (flywheel data + highlights)       │
                    └───────────────────────────────────────────────────────────┘
```

Single tower camera first. The transom camera joins in v2 as **event-level (late) fusion** — e.g., it's well-placed to confirm `person_in_water` close astern during the pickup approach — rather than pixel-level fusion, because the two views share no calibrated overlap, fail differently (spray-blindness vs. distance), and late fusion is a few lines of logic instead of a research project.

### 5.2 Component breakdown — what each piece is, how it works, why it's chosen

**① Capture.** OpenCV/GStreamer pulling RTSP (IP cameras) or UVC (USB). 720p at 15 fps is genuinely enough for boxes at these distances; 1080p buys margin for the small-rider case at rope length. Keep the native aspect; feed the detector at 960–1280 px input width — small-object recall improves markedly with input resolution, and nano models stay real-time at these sizes on accelerated hardware. For the prototype, "capture" is just reading video files you downloaded.

**② Detector.** A one-stage convolutional detector (YOLOv8n/s, YOLO11n/s, or RT-DETR-small — pick whichever you enjoy; the differences are marginal at this scale). *How it works:* one forward pass over the image produces, at every location of a feature grid, class probabilities plus box offsets; non-maximum suppression collapses duplicates. Nano variants are 3–10 M parameters — small enough to fine-tune on a few thousand images and to run quantized (INT8) on NPUs. *Why fine-tuned custom classes instead of stock "person":* a stock COCO person detector will find the rider (§12 Phase 1 exploits exactly this), but it can't tell you *state*. `rider_up` vs `person_in_water` is learnable from appearance (posture, board underfoot, immersion depth, bow wave around a swimmer) and collapses most of the event logic's ambiguity for free. `board_loose` (a riderless board tumbling or floating) is a cheap, highly diagnostic extra class — a loose board near a lost track is nearly conclusive evidence of a fall.

**③ Tracker.** ByteTrack-style tracking-by-detection. *How it works:* each track carries a Kalman-filter motion model that predicts where its box should be next frame; detections are matched to predictions by IoU. ByteTrack's key trick is a **two-pass association that also uses low-confidence detections**: when spray half-hides the rider and detector confidence dips below the usual threshold, those weak boxes still get matched to the existing track instead of being discarded. That is precisely the spray-occlusion behavior you need, which is why this specific tracker family. It's negligible compute (runs on CPU alongside any detector). OC-SORT is the drop-in alternative if the rider's erratic motion defeats the Kalman assumptions. *Crucially, the tracker also formalizes absence:* a track that goes unmatched for N frames is marked lost — turning "did the person disappear?" from a bug into a measured, timestamped feature.

**④ Event state machine.** Plain, hand-written, interpretable code — deliberately not a neural network in v1. Per-frame, the rider's track emits a feature vector: smoothed class votes, box height and its velocity, track-continuity flags, position relative to horizon/wake envelope, a splash score (a burst of bright foreground pixels near the track — simple image processing, not a model). The state machine consumes these:

- **IDLE → STARTING:** `person_in_water` appears astern (deep-water start). *No alarm — this is the normal pre-run state; this is the subtlety that kills naive "person in water = emergency" designs.*
- **STARTING → RIDING:** class flips to `rider_up`, box height jumps, position stabilizes in the riding envelope.
- **RIDING → FALL_SUSPECTED:** any of — class flips to `person_in_water`; box height collapses > X%/300 ms; track lost amid a splash burst.
- **FALL_SUSPECTED → RIDER_DOWN (alert!):** within a ~2 s confirmation window, no `rider_up` reacquisition AND (swimmer detected OR track still lost OR `board_loose`). Chime fires. Latency budget: detect fall onset within ~0.5 s + ~1.5 s confirmation ≈ the ~2 s target.
- **FALL_SUSPECTED → RIDING (rollback):** rider reappears upright (it was a trick, a wave bounce, a momentary spray occlusion). No alert.
- **RIDER_DOWN → RECOVERY:** boat slows/turns (optional GPS/IMU input), rider legitimately exits frame; suppress re-alerts until the next STARTING.

*Why rules before learning:* zero training data needed, every decision is explainable ("alerted because class flipped and track was lost 1.4 s with splash score 0.8"), failure analysis is trivial, and it gives you an honest baseline that a learned model must beat. This is also exactly what you can demo to a boat company and *explain* line by line.

**⑤ Temporal classifier (Phase 4+, optional).** Once the state machine's confusion cases are measured, learn the ambiguous ones: a small sequence model (GRU/TCN over ~30–60 frames of track features — tiny, trainable on a laptop) or a micro video classifier (X3D-XS / MoViNet-class) on 1–2 s crops around FALL_SUSPECTED moments, classifying *fall vs trick vs intentional end*. Keep it as a refiner inside the state machine's confirmation window, not a replacement — you keep interpretability and the latency budget.

**⑥ Alert + auto-clip.** Chime + banner (Mac demo: a window + sound; boat: helm display or a phone app over the boat's Wi-Fi). On every RIDER_DOWN, save the last ~20 s of video. This is the **data flywheel** (every real-world alert, true or false, becomes a labeled training example) and the **second product** (automatic wipeout/highlight reels are something every surf crew actually wants — pitch safety and fun as one feature).

### 5.3 Why this design over the alternatives

| Alternative | Why it loses to detect+track+state |
|---|---|
| Pose-first (BlazePose et al.) | Fails at small scale and under spray; no absence signal; single-person fragility; no literature precedent (§4.1) |
| Static zones/thresholds | Camera and wake move; riding legitimately crosses boundaries; blind to the disappear/reappear signature (§4.2) |
| End-to-end video-action classifier (feed clips to a 3D CNN / transformer, output "fall") | Needs far more curated data; opaque failures; heavy at the edge; you can't explain a miss to an OEM. Fine later as a *component* (⑤), bad as the system |
| Frame-level CNN classification (the pool-literature pattern A) | Pools have fixed cameras and one context; your frames are ambiguous without temporal state (start vs fall look identical in a single frame) |
| Cloud inference on the live feed | Lake connectivity is the killer, plus per-boat streaming economics and a 1–2 s latency budget (§9.1) |

And positively: every stage is independently testable (detector mAP; tracker ID-switch rate; state machine event metrics on labeled timelines), each is swappable without touching the others, the whole thing runs real-time on nano-model hardware, and the data appetite matches what YouTube can actually feed you.

---

## 6. Data strategy

Data is the real project; the model is a commodity. Design the pipeline so every hour spent produces reusable labeled assets.

### 6.1 Sourcing (YouTube-first, by necessity and by adequacy)

- **Queries that produce the right footage:** "wake surf fails", "wakesurf falls compilation", "wake surfing behind boat", "wakesurf tutorial deep water start", brand demo footage (Malibu/Nautique/MasterCraft/Axis/Supra/Centurion channels), and tower-mounted POV session videos. Fail-compilations are disproportionately valuable: dense in positives, already curated.
- **The happy accident of camera geometry:** most YouTube wake-surf footage is shot from the boat, handheld or tower-mounted, looking aft — i.e., approximately your tower cam. True transom-height footage is rare, which is one more reason the transom cam is v2.
- **Tooling:** `yt-dlp` for acquisition → `ffmpeg`/PySceneDetect for scene splitting → perceptual-hash dedup → frame sampling (uniform ~1 fps for background/negative frames + dense 10–15 fps around action). Keep full clips too — the event labels (§6.2) need continuous timelines, and the temporal classifier needs clips.
- **Also check:** Roboflow Universe has surf/fall-adjacent public datasets; treat them as possible bootstrap only — the two our research pass touched returned nothing usable through verification, so audit quality before importing anything.
- **Volume targets (judgment):** MVP detector: **3–5 k labeled frames across ≥50 distinct videos/channels** (diversity beats volume). Event evaluation: **≥100 fall events and ≥20 h of riding footage** for a meaningful false-alarm rate. This is a few focused weekends, not a moonshot.

### 6.2 Labeling — two cheap layers, not one expensive one

1. **Box labels** (for the detector): `rider_up`, `person_in_water`, `board_loose` in CVAT, Label Studio, or Roboflow's free tier. **Model-assisted from day one:** run a stock YOLO person model to pre-draw boxes so humans only correct and re-class — this typically cuts per-frame labeling to a few seconds.
2. **Event labels** (for the state machine + evaluation): per-video timelines marking segment boundaries — `start / riding / fall(t) / swimming / pickup`. Seconds of work per event, and it's what event-level metrics (§8) are computed against. Most projects skip this layer and then can't measure the thing they actually care about; don't.

**Active learning loop:** after each training round, run the model over the *unlabeled* pool and harvest (a) low-confidence detections, (b) frames where the state machine fired falsely, (c) frames where tracks broke. Label those first. This is the highest-leverage labeling policy known for detector fine-tuning, and it's trivial to implement (sort by confidence, take the tails).

**Leakage control (non-negotiable):** split train/val/test **by video — ideally by channel**, never by frame. Adjacent frames are near-duplicates; a frame-level split will produce beautiful, fraudulent metrics that collapse on the lake, and an OEM's engineers will spot it.

### 6.3 Augmentation for the water domain

Standard geometric/color augmentation, plus domain-targeted: strong exposure/glare jitter and horizontal sun-flare overlays (backlit golden-hour runs), motion blur, random spray-like occlusion (irregular white blotches over the lower box — crude but effective at teaching spray tolerance), scale jitter down to small sizes (rope-length riders), and copy-paste of swimmer crops onto open-water backgrounds to grow the `person_in_water` class.

### 6.4 Real-boat footage: protocol for when you get access

Cheap and simple so anyone can run it: two GoPros (tower mount + suction/transom mount), record whole sessions at 1080p60, and have the spotter tap a phone timestamp app at each fall (or just voice-mark; sync by clap at session start). One afternoon of real sessions with 3–4 riders of mixed skill yields dozens of real falls in true camera geometry — this becomes your **test set** (evaluate on real geometry, train on YouTube+real mix). Ask the surf company for archived footage from their own camera systems; even a handful of sessions of true head-unit footage is gold for calibrating the domain gap.

### 6.5 Licensing honesty (matters for the company conversation)

Training on scraped YouTube for a personal research prototype is normal practice; shipping a commercial product on it is legally murky (YouTube ToS, videographers' copyright, likeness concerns). The plan: **YouTube-trained weights bootstrap the prototype; the pilot fleet's opt-in auto-clips (§5.2 ⑥) become the owned, licensed production dataset.** Saying exactly this in the OEM conversation signals you've thought past the demo. Privacy basics for pilots: riders informed and consenting, clips stored locally on the boat by default, uploads opt-in.

---

## 7. Training plan on Modal (~$400 is plenty)

Fine-tuning nano/small detectors is cheap; your budget supports a full experimental program, not one run.

| Item | GPU | Time | Est. cost |
|---|---|---|---|
| YOLO nano fine-tune (3–5 k images, 100 epochs) | T4 / A10G | ~1–2 h | ~$1–4 |
| ~20 experiments (classes, input res 640→1280, augmentation ablations, active-learning rounds) | A10G | — | ~$40–80 |
| Small/medium model comparison runs | A10G / A100 | ~2–4 h each | ~$5–15 each |
| Temporal-classifier experiments (Phase 4+) | A10G | — | ~$50–100 |
| **Total program** | | | **≈ $150–250, inside budget with headroom** |

*(Rates are approximate — check current Modal pricing; T4s run well under $1/h, A10Gs around $1/h as of early 2026.)*

Practical notes: Ultralytics' trainer inside a Modal function with your dataset in a Modal volume is the least-friction path (their ecosystem also exports every format you'll need). Train at 960–1280 input width for the small-subject case; compare against 640 to quantify it. Export **ONNX** as the interchange format → **CoreML** for the Mac live demo → **TensorRT INT8** for a Jetson later. Log everything (W&B free tier or Modal's own) — the ablation table becomes portfolio material.

Your Mac is fine for everything but training: nano-model inference via CoreML/MPS comfortably exceeds real-time for the live demo, and the tracker/state machine are trivial CPU work.

---

## 8. Evaluation protocol (event-level or it didn't happen)

Detector mAP is a development signal, not the product metric. The product metrics, computed on the event-labeled timelines (§6.2) of held-out *full videos*:

1. **Event recall** — % of labeled falls that produce a RIDER_DOWN alert within 3 s. **Target ≥95%** (ISO-inspired, §3.3).
2. **False alarms per riding-hour** — spurious alerts during riding/starts/tricks. **Target ≤ ~1 per outing** (translate: ≲0.5/h).
3. **Median alert latency** — fall onset → alert. **Target ≤2 s.**
4. **Confusion-case table** — report separately: tricks (must not alert), intentional run-ends (alerting is acceptable — the run *is* over and the driver *is* turning around; count it, don't call it failure), deep-water starts (must never alert), multi-person scenes.
5. **Robustness slices** — backlit/golden hour, chop, rope-length (small) riders, spray-heavy transom clips. Report recall per slice; the slice table is what tells you what data to go get next (feeds §6.2's active learning).

Evaluate on ≥30 full held-out runs including ≥25 falls before believing anything. When real boat footage arrives, it becomes the canonical test set and the YouTube test set becomes a regression suite.

---

## 9. Deployment: edge vs cloud, hardware, and boat integration

### 9.1 Edge, not cloud — the reasoning

- **Connectivity:** live-video cloud inference needs a continuous 2–6 Mbps upstream per boat over LTE, on lakes, all day. Coverage on inland water is spotty and data plans at fleet scale are a real per-boat operating cost. The alert loop cannot depend on it. *(Judgment — the specific fleet-cost figures our research surfaced were refuted, which reinforces not building the business case on them.)*
- **Latency:** a 1–2 s alert budget spent on encode→uplink→inference→downlink is fragile even with good coverage.
- **Economics:** one-time ~$100–250 hardware per boat vs. a per-boat monthly stream+compute bill forever. OEMs strongly prefer BOM cost over recurring COGS.
- **Cloud's real role:** opt-in clip upload, fleet analytics, model improvement (the flywheel), OTA model updates. Batch, not live.

### 9.2 Hardware tiers

| Tier | Hardware | Cost | Status |
|---|---|---|---|
| Prototype | Your Mac (CoreML/MPS) | $0 | Real-time for nano models; the whole software stack develops here |
| Edge validation | **Jetson Orin Nano dev kit** | ~$249 | Recommended first board: TensorRT is the smoothest quantized-deployment path, and it's the standard "credible edge demo" platform |
| Cost-optimized BOM | Pi 5 + Hailo-8L kit | ~$150–180 total | Likely the fleet-scale BOM winner, but Hailo's compile toolchain adds friction; do it after the Jetson proves the pipeline |
| Ruled out | Bare Pi 5 (CPU only) | ~$80 | **Verified insufficient** — ~8.5 FPS YOLOv8n ([arXiv](https://arxiv.org/pdf/2502.15737)) |
| OEM endgame | NPU inside the head unit / camera SoC | ~$0 marginal | Modern MFD silicon increasingly ships NPUs; the pitch to the manufacturer is "your existing hardware can run this" — subject to their platform |

**Important honesty:** the specific FPS/power comparison numbers circulating in blogs for these boards **failed adversarial verification** (§3.6). Expectation from first principles — INT8 nano models comfortably real-time on either accelerated tier — is safe; exact margins are not. Buy the Jetson when Phase 3 lands and publish your own measured table; measured numbers beat quoted ones in an OEM meeting anyway.

Marine packaging (later, with the company's engineers): 12 V supply with clean power conditioning, conformal-coated board in an IP-rated enclosure, passive cooling sized for a black hull in summer sun, vibration-isolated mount.

### 9.3 Boat integration — the real moat, and your ace

The genuinely hard part of the OEM path is not the model — it's **feed access and alert surface**. Boat cameras terminate in proprietary head units (Garmin, Simrad-based LINC, manufacturers' own command centers); whether an RTSP stream is accessible varies by platform and is largely undocumented publicly. Two paths:

- **Aftermarket path (no OEM needed):** your own tower-mounted camera (any marine RTSP cam, or a GoPro to start) + your edge box + alerts to a phone app. Fully within your control; this is the demo configuration.
- **OEM path (the job-audition path):** the manufacturer exposes the camera feed and a helm-alert API to your module — or runs your model on their silicon. **This is exactly what your talks with the surf company can unlock, and it's the single highest-value question to ask them: "can I get access to the live camera feed and head-unit alert surface on one of your boats?"** NMEA 2000 is the standard bus for cross-vendor alerting, but head-unit-native integration is more likely how they'd actually ship it.

---

## 10. Failure modes & limitations — including the ones you missed

Ones you'd identified: pose fragility on falls/out-of-frame (correct, §4.1); needing live + cheap + fleet-deployable (correct, drives §9).

Ones to add to your list:

1. **Deep-water starts and intentional run-ends.** The rider being in the water is the *normal* state before and after every run. Any design without run-lifecycle state will false-alarm constantly. (This is the biggest conceptual gap in the zone idea.)
2. **The pickup loop.** After a fall the boat turns; the rider legitimately leaves every camera's view for tens of seconds. The system must hold state and suppress re-alerts, not panic.
3. **Rope dynamics.** Wakesurf starts include a thrown rope/handle flying near the rider; wakeboard falls include rope release. Flying handles create weird transient detections — a known false-positive source to watch in eval.
4. **Trick ambiguity.** Surface 360s, airs, and intentional board-drops momentarily look like fall onsets. The confirmation window + reacquisition rollback (§5.2 ④) is the countermeasure; the temporal classifier (⑤) is the refinement.
5. **Camera feed access** (§9.3). Possibly the hardest engineering problem in the whole productization path, and it's political/commercial, not algorithmic.
6. **Lens water on the transom cam.** Droplets and film blind it regularly; hydrophobic coatings mitigate but don't solve. Design decision already made: tower-primary, transom as auxiliary confirmation only.
7. **Exposure hunting and backlight.** Auto-exposure swings when the sun enters frame; golden-hour backlight turns the rider into a silhouette. Needs targeted eval slices (§8) and glare-heavy training data (§6.3); lock exposure if the camera allows it.
8. **Multiple people.** Spotter limbs at frame edge, swimmers near docks, riders behind other boats crossing the background. Tracking with identity (③) plus "the rider is the tracked person in the riding envelope" logic handles most of it; multi-person scenes belong in the eval suite.
9. **Small-subject regime.** At wakeboard rope lengths the rider is genuinely small; input resolution (§7) and small-object augmentation (§6.3) are the levers. Report the rope-length eval slice honestly.
10. **Per-boat variation.** Every camera height/angle/FOV differs. The auto-calibrating riding envelope (learned in the first minutes of riding) replaces per-install hand tuning — necessary for fleet scale.
11. **Vibration and rolling shutter.** Tower shake at speed blurs frames; prefer global-shutter or high-shutter-speed camera settings where controllable; the tracker's motion model absorbs moderate jitter.
12. **Legal posture.** In most U.S. states, towing legally requires a human observer and/or mirrors — your system is *supplemental by law*, which is actually the right liability posture: market it as a "digital spotter" that backs up the humans, never as their replacement (§11).
13. **Don't claim the standard.** ISO 21195 is written for passenger ships; you can *borrow* its metrics and human-in-the-loop philosophy (§3.3) but must not imply certification.
14. **Night/low light.** RGB-only dies at night (that's why ships use thermal, §3.2). Wake surfing is a daytime sport; scope v1 to daylight explicitly and say so.

---

## 11. Safety, legal, and product framing

- **Advisory system, human in the loop.** The system produces *indications* a driver confirms — the same posture ISO 21195 mandates for ship systems (§3.3, verified). No engine control in v1: false positives cost a chime, not a shutdown. (Contrast: 1st Mate/MOB+ cut engines — appropriate for an unwitnessed offshore fall, hostile to a surf session where falls are routine.)
- **"Digital spotter" is the product name-shape.** It reinforces the legal reality (observer still required), sets user expectations correctly, and frames false alarms as forgivable.
- **Two features, one pipeline.** Rider-down alerting (safety) + automatic wipeout/highlight clips (fun, shareable, demo-able) come from the same detector and state machine. Lead OEM conversations with both: safety justifies it, highlights make people *want* it, and the clips build your dataset.
- **Disclaimers discipline.** Never "prevents accidents," never "certified," never "replaces observation." An OEM's legal team will require this anyway; volunteering it builds credibility.

---

## 12. Roadmap

**Phase 0 — Tooling & corpus (week 1).** Repo scaffold; `yt-dlp` + scene-split + frame-sampling pipeline; label spec written down (classes + event taxonomy); first 50 videos curated; CVAT/Label Studio/Roboflow set up with model-assisted pre-labeling.

**Phase 1 — Zero-training baseline (weeks 2–3).** Stock YOLO person model + ByteTrack + the hand-written state machine over recorded clips. Measure event metrics (§8) properly. *Expectation (judgment): the disappear/reappear signature is strong enough that even this catches a large share of falls — an honest baseline that makes your later gains legible.* Deliverable: metrics table + annotated demo clips.

**Phase 2 — Fine-tuned detector (weeks 3–6).** Label 3–5 k frames (3 classes); fine-tune on Modal; one or two active-learning rounds; re-run the eval suite; ablation table (input resolution, augmentation, classes). Deliverable: your model beating Phase 1 on every slice, with the receipts.

**Phase 3 — Real-time demo (weeks 6–8).** Live pipeline on the Mac: CoreML detector, live overlay (boxes, track ID, state-machine state), chime + banner on RIDER_DOWN, auto-saved 20 s clips. Feed it recorded sessions in real time — and a webcam for liveness. **Record a tight 2-minute demo video: this is the artifact that gets the job.**

**Phase 4 — Real footage & refinement (as access allows).** GoPro protocol (§6.4) on any boat you can get on; company archive footage if they'll share; real-geometry test set; transom-view experiments; temporal fall-vs-trick classifier if the confusion table demands it; pose-on-crop experiment if curiosity demands it.

**Phase 5 — Edge port & the pitch (when Phases 3–4 are solid).** Jetson Orin Nano: TensorRT INT8 export, measured FPS/power/thermal table. Pitch pack for the surf company: demo video, event-metrics report with eval slices, measured edge benchmarks, integration architecture (§9.3), pilot proposal (5–10 boats, opt-in clip flywheel, §6.5), and the two-feature framing (§11). The ask: camera-feed access + one development boat.

**Success criteria to pitch with (from §8):** ≥95% event recall · ≤1 false alarm per outing · ≤2 s latency · measured real-time on a ≤$250 board.

---

## 13. Sources & research transparency

### Verified findings relied on (survived 3-vote adversarial verification)

| Finding | Vote | Source |
|---|---|---|
| Mercury 1st Mate is a wearable-fob RF system, not CV | 3-0 | [mercurymarine.com](https://www.mercurymarine.com/us/en/smartcraft/vessel-intelligence/1st-mate) |
| Fell Marine MOB+ likewise (wearable RF kill-switch) | 3-0 | [fellmarine.com](https://www.fellmarine.com/) |
| Sea.AI MOB uses thermal + low-light RGB + custom NNs (multi-sensor) | 3-0 | [sea.ai](https://www.sea.ai/mob-detection-with-sea-ai/) |
| MARSS MOBtronic uses micro-radar + thermal + analytics (multi-sensor) | 3-0 | [marss.com](https://marss.com/products/mobtronic/) |
| ISO 21195 requires human review of automated MOB indications | 2-1 | [iso.org/standard/76051.html](https://www.iso.org/standard/76051.html) |
| ~95% detection / ≤1 false alarm per day cited as the ISO 21195 bar | 2-1 | [marss.com blog](https://marss.com/about/news/safety-at-sea-overcoming-the-challenges-of-man-overboard-technology/), corroborated across competing vendors |
| Drowning-CV pattern A: frame-level CNN classification (5 backbones compared) | 3-0 | [MDPI Information 14(1):52](https://www.mdpi.com/2078-2489/14/1/52) |
| Drowning-CV pattern B: YOLOv5n detector + lightweight classifier (no pose) | 3-0 | [IET Image Processing 10.1049/ipr2.12765](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/ipr2.12765) |
| Field's stated obstacles: data scarcity, subtle cues, real-time need | 2-1 | same IET paper |
| Bare Raspberry Pi 5 (CPU) ≈ 8.5 FPS YOLOv8n — not real-time | 2-1 | [arXiv 2502.15737](https://arxiv.org/pdf/2502.15737) |

### Notable claims refuted in verification (deliberately NOT relied on)

Flood-rescue hybrid pipeline (YOLO+flow+Kalman+BlazePose, F1=0.945 @ ~21 FPS on Pi 5) · Pi5+Hailo-8 ~77 FPS @ 5 W · Orin Nano ~157 FPS @ 7 ms · Orin NX ≈ 2× Pi5+Coral · ~$8k L4 server per ~24 streams · ~$2.50/camera/month edge-analytics cost · specific Poseidon/SwimEye alarm-logic descriptions · "ISO 21195 mandates non-wearable detection" (it doesn't). Where these topics matter to the design, the brief substitutes first-principles reasoning plus a plan to measure (§9.2).

### Secondary/contextual sources

Garmin Surround View swimmer-differentiation marketing via [boatingmag.com](https://www.boatingmag.com/gear/garmin-surround-view/) (secondary reporting; Garmin's own page returned no extractable claims in our fetch).

---

*Everything in this brief not attributed to a source above is engineering judgment — labeled inline where it carries numbers (distances, pixel scales, volume targets, cost estimates). The refuted-claims list exists so that if you encounter those numbers in your own reading, you know they've already failed adversarial checking.*
