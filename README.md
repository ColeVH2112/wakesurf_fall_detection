# Wakesurf fall detection

A camera on the boat watches the wake surfer. When the rider falls, an alarm sounds about one second
later and the last seconds are saved as a clip.

<p align="center">
  <img src="docs/media/falls.webp" width="800" alt="Three wake surfers fall one after the other. A green box follows each rider. After the fall a doubt bar fills up, and FALL ALERT appears about a second later.">
</p>

Three falls from the test below, drawn from a replay of the current system. The bar at the bottom shows
the ride in green, the labeled fall in dark red and the alarm in bright red. To hear the alarm too,
download the [same 30 seconds as a video](docs/media/falls.mp4).

At two lakes it had never seen, the system caught 48 of 48 falls and raised 6 false alarms in 26 minutes
of riding. That is recorded contest footage. It has not been on a boat yet. This is a hobby project, and
the focus right now is the vision model.

[Results](#results) · [How it works](#how-it-works) · [Quick start](#quick-start) ·
[Known limits](#known-limits) · [Integration](#integration) · [Train and evaluate](#train-and-evaluate)

## Results

Measured on live streams of the Competitive Wake Surf Association, filmed from the boat at 720p and 15
frames per second.

| footage | riding minutes | system | falls alerted within 3 s | false alarms during rides | alarms with nobody riding | median delay |
|---|---|---|---|---|---|---|
| **The test:** two tower cameras at lakes the system had never seen, scored once | 26 | old system | 46 of 48 | 24 | 13 | 1.3 s |
| | 26 | **new system, as tested** | **48 of 48** | **6** | **0** | **1.2 s** |
| | 26 | new system today, changed after the test | 48 of 48 | 3 | 0 | 1.1 s |
| **Ten earlier sessions,** each scored by networks trained without the sessions from that lake | 102 | old system | 150 of 159 | 39 | 154 | 1.1 s |
| | 102 | **new system** | **157 of 159** | **8** | **4** | **1.0 s** |

The new system is the one in this repo. The old one followed a single person with a tracker and raised
the alarm when the detector lost them.

How the numbers are counted:

- An alarm is in time from 0.3 s before the fall to 3 s after it. A later alarm counts as a missed fall
  and also as an alarm with nobody riding.
- The test sessions played no part in training or tuning until they were scored. The part that tells
  people apart was rewritten afterwards, with that footage in view, so the "today" row is not an
  independent result.
- An alarm for a rider who has just surfed out of the picture counts as a false alarm during a ride (1 of
  the 8). In the test, two such alarms of each system are left out, because those riders were in the
  water when they were next seen. Which rides they are was written down before the test.

What is still open:

- The system has run on files and on network streams in real time, never on a boat.
- AI models made and checked the labels, from still frames. No person has checked them.
- All of the footage is from contests. How the system does with beginners is not measured.
- 48 of 48 is a small sample. The true rate could be as low as 93%.

## How it works

```
video ──▶ detector ──▶ rider check ──▶ doubt clock ──▶ alarm + saved clip
          YOLO11s      3 x ResNet18    one per rider
          stock        trained here    warning at 0.2 s, alarm at 0.7 s
```

1. **Find people.** A stock YOLO11s detector draws a box around everybody in the frame.
2. **Check who is riding.** Three small networks trained for this project look at each person, with some
   water around them, and answer one question: is this person up and riding? Their three scores are
   averaged. Swimmers, the crew, jet-ski drivers and people on a dock nearly all score near 0.
3. **Run a clock for each rider.** Whoever has ridden for 0.8 s is watched. When they stop looking like
   a rider, or disappear, their clock of doubt runs up. Clear riding takes it back down, so a bad frame or
   two sets nothing off. Everybody who rides gets a clock, so the system never has to pick one person as
   the rider.
4. **Sound the alarm.** The alarm comes at 0.7 s of doubt. If the rider was last seen at the left, right
   or top edge of the picture it waits for 2 s, because riders swing out on the rope and come back.

The networks learned from 180 videos: 207,353 crops of riders and 581,676 of everybody and everything else
the detector had boxed. The labels are the times at which each ride starts and ends. No box was drawn by
hand.

A frame takes about 23 ms on an Apple M3 Max: 14 ms for the detector and 9 ms for the three networks.
Every setting is in [configs/default.yaml](configs/default.yaml), and what each rule is worth is measured
in [docs/evaluation.md](docs/evaluation.md#what-each-rule-adds).

## Quick start

You need Python 3.11 or newer and ffmpeg (`brew install ffmpeg`).

```bash
git clone https://github.com/ColeVH2112/wakesurf_fall_detection.git
cd wakesurf_fall_detection
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m wakesurf_fall_detection.pipeline path/to/video.mp4 --show
```

The trained networks come with the repo (`models/rider_check.pt`, 67 MB). YOLO11s is downloaded on the
first run.

| option | what it does |
|---|---|
| `--show` | opens a live window with the boxes, the doubt and the alarms |
| `--save annotated.mp4` | writes the same picture to a video file |
| `--events-out events.json` | writes every event with its time |
| `--config my.yaml` | uses other settings |

In place of the file you can name a camera: an address (`rtsp://`, `http://`, `udp://`), a webcam number
or `/dev/video0`. A live run always works on the newest frame, so a slow computer skips frames and does
not fall behind. It goes on until `q` or Ctrl-C. When no frame has been watched for 2 s it sounds a
different alarm ("camera lost") and keeps trying. A Mac is kept awake during a live run, but closing the
lid still stops it.

Every alarm plays a sound and saves a clip to `alerts/`, from 12 s before it to 6 s after it. The Mac's
chime is short and quiet. On a boat, set `alerts.command` to something loud.

`pytest` runs the tests. They need no video and no GPU.

### Placing the camera

- Keep the whole rider in the picture, feet and board included, with room above the head, wherever they
  ride. When the bottom of the picture of three tower cameras was cut away until three rider boxes in
  four had lost their feet, falls alerted went from 72 to 62 of 73 and false alarms during rides from 3 to
  33. The program prints a hint after 10 s of riding with somebody cut off.
- Use a wide lens. A rider who swings out of the picture is not being watched.
- Aim for 15 frames per second. At 3 to 7.5 the system alerts as many falls of the recorded sessions and
  raises about twice as many false alarms during rides. In constructed scenes it then misses about twice
  as many falls that happen close to somebody else.
- On the first ride, check that the program prints `riding_started` a second or two after the rider
  stands up. From then on the alarm is armed. If it never comes, the camera sits too far away, too high or
  too low.

## Known limits

What can hide a fall or delay the alarm:

- **The alarm is not armed yet.** That takes 0.8 s of clear riding, and about 4 s for a rider who is cut
  off by the bottom edge. One of the two missed falls is a ride of 2.9 s with a wavering score.
- **The rider goes down slowly** and still looks like one. In the other missed fall the rider is on hands
  and knees first, and the alarm comes after 3.1 s.
- **The rider was last seen at the edge of the picture.** The alarm then comes after 2 s in place of
  0.7 s.
- **Somebody else who looks like a rider is right beside the rider.** They can hide the fall if they
  appear or start to look like a rider in the last seconds before it, if they walk across the rider's
  place during it, or if the two boxes overlap by more than about half. This was only seen in constructed
  tests ([docs/evaluation.md](docs/evaluation.md#other-people-in-the-picture)).

What raises false alarms:

- **A camera that points too low or too high.** All 6 false alarms of the test come from one camera that
  points too low. Each time the rider had just been partly or fully out of the picture. The other test
  camera has none in 40 minutes.
- **Anybody else who looks like a rider and stops,** for example the next rider standing on the platform
  with a board.

## Integration

This section is a design sketch. Nothing on the boat's side is built, and the vision model comes first.

What the program offers today:

- **Video in:** any camera on the network or on USB, for example the one on the tower.
- **Alarm out:** `alerts.command` in the config runs a command of your choice at every alarm, such as a
  script that switches a buzzer. It gets `ALERT_KIND=rider_down`, or `camera_lost`.
- **Events:** `--events-out` writes them to a file when the run ends, and the clips are in `alerts/`.

### Idea: tie the watch to the boat's speed

Speed control systems such as PerfectPass hold the boat at a set surf speed. That speed could tell the
program when to start watching and when the driver has noticed the fall:

```
boat reaches surf speed ──▶ start watching the rider
rider falls             ──▶ alarm
boat slows down         ──▶ the driver has noticed, alarm off
```

A beginner who stands up for a second or two and falls again would no longer set off the alarm every
time, and the alarm would stop by itself once the driver reacts.

A replay suggests that this works. It covers eight 40-minute sessions with 138 falls. The footage carries
no speed, so the speed was estimated from how fast the water moves through the picture.

| | today | with boat speed |
|---|---|---|
| falls noticed within 3 s | 137 of 138 | 136 of 138 |
| false alarms during rides | 3 | 2 |
| alarms after a rider left the picture | 2 | 2 |
| alarms with nobody riding | 2 | 1 |
| alarm when somebody is up for 1 s and falls | 87% | 4% |
| up for 2 s | 98% | 12% |
| up for 3 s | 99% | 24% |
| up for 8 s | 100% | 99% |

The last four rows are made from 124 real starts, with the rider taken away after that time. With boat
speed, 7 of the falls that were noticed make no sound because the boat had slowed down before the alarm.
Six of them are planned stops. The seventh is a real fall during a dropout of the speed estimate.

What the replay says about building it:

- Speed may decide when the watch starts and when an alarm ends. It should never switch the watch off.
  When low speed did that, 19 of the 138 falls went unnoticed, 12 of them because the estimate read too
  low at full speed.
- Without a speed signal the system has to work as it does today.
- The camera still has to find the rider. In 33 of 236 stretches of 5 s or more at surf speed, nobody was
  up.
- The two PerfectPass manuals checked for this (2010/11 and 2021) mention no data output. A small USB GPS
  receiver is probably the simplest source.

The next step would be one session filmed with a GPS log beside it.

## Train and evaluate

- [docs/training.md](docs/training.md): how the rider check is trained from ride times, how to tune it to
  one camera, and what data there is. With the whole rider in the picture you do not need footage from
  your own boat.
- [docs/evaluation.md](docs/evaluation.md): how to replay labeled footage, every measurement, the five
  sealed tests, and what was tried and dropped.

The labels are in git and the videos are not. With the videos in place, this scores the test sessions and
makes a page of clips:

```bash
PY=.venv/bin/python
$PY -m wakesurf_fall_detection.evalkit cache --tag yolo11s-960 --weights yolo11s.pt --imgsz 960 --dataset streamsdev7
$PY scripts/rider/score.py models/rider_check.pt --name shipped --dataset streamsdev7
$PY -m wakesurf_fall_detection.evalkit run --name now --tag yolo11s-960+shipped --dataset streamsdev7 --mode cold
$PY -m wakesurf_fall_detection.review clips runs/eval/now --out runs/review/now-clips --open
```

`streamsdev7` and new footage are the only places to score the shipped networks. They were trained on the
other sets.

## Repo layout

```
src/wakesurf_fall_detection/
├── detector.py        # Ultralytics wrapper
├── rider.py           # the rider check: crop, networks, P(up and riding) per person box
├── watch.py           # who is who: keeps the people in the picture apart
├── evidence.py        # a doubt clock per person (the decision in use)
├── session.py         # DetectionSession: one step per frame, for live runs and replays
├── capture.py         # live cameras: newest frame, reconnect, frozen pictures
├── pipeline.py        # video or camera -> events, alerts, clips (CLI)
├── alerts.py, clips.py, viz.py
├── tracker.py, features.py, dwell_machine.py   # the old system
├── state_machine.py   # the original rule machine (decision.logic: rule)
├── evalkit/           # cache, replay, score, sweep, compare
└── review/            # the results viewer and the clips page
models/rider_check.pt  # the trained networks
configs/default.yaml   # the current design
configs/stages/        # the four earlier designs, for reference numbers and tests
data/labels/eval/      # ground truth
docs/                  # training, evaluation, media
scripts/               # data, labeling, training and analysis tools
tests/
```

The old system runs without the rider check:
`--config` [configs/stages/dwell_v4.yaml](configs/stages/dwell_v4.yaml).

`fall_detection_brief.md`, `docs/system_report.md` and `docs/phase1_findings.md` describe the first
design from July 2026. They are out of date on the decision logic and the results.

## Safety

This is an advisory aid, a digital spotter that backs up the human observer the law requires. It is not a
certified safety device. An alarm is a sign for the driver to look.
