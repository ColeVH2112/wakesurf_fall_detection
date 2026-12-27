"""Short MP4 clips of the system at work, with an index page.

Each clip is a few seconds around one event of an evaluation run (a fall that was
caught, a false alarm, a missed fall), with the overlay a live run would show burned
in and a beep at the moment the alarm sounds. The overlay is drawn from the run's
saved per-frame trace, so a clip shows what the system decided on those frames.
With two runs the same seconds are shown side by side.
"""

from __future__ import annotations

import html
import re
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

from ..evalkit.cache import load_cached_frames
from .cards import FALL_BGR, RIDE_BGR, STATE_BGR, _text, _text_w
from .media import FFMPEG, _tool
from .outcomes import TraceView, event_class, failure_items, score_segment
from .runs import find_detector_tag, load_detections, load_run, load_segments, resolve_frame_range

STATE_TEXT = {
    "idle": "NO RIDER",
    "starting": "RIDER SEEN",
    "riding": "WATCHING RIDER",
    "fall_suspected": "RIDER LOST...",
    "rider_down": "FALL ALERT",
    "recovery": "ALERT SENT",
}
KINDS = ("caught", "missed", "late", "false_alarm", "nobody_riding")
TITLES = {
    "caught": "Falls caught",
    "missed": "Falls missed",
    "late": "Falls alerted late",
    "false_alarm": "False alarms while the rider was up",
    "nobody_riding": "Alerts with nobody riding",
}
# seconds before and after the event
SPAN = {"caught": (6.0, 4.0), "missed": (5.0, 6.0), "late": (5.0, 6.0), "false_alarm": (5.0, 3.0),
        "nobody_riding": (5.0, 3.0)}
FLASH_S = 1.6
OTHER = (190, 190, 190)


def run_items(run, labels: dict, root: Path, kinds: tuple = KINDS) -> list[dict]:
    """Every scored event of a run: seg_id, code, time (s from the segment's first frame), text."""
    out = []
    for sid in run.order:
        seg = labels.get(sid)
        if seg is None or not (root / seg["path"]).exists():
            continue
        seg = resolve_frame_range(seg, root / seg["path"])
        res = run.results[sid]
        rec = score_segment(seg, res["events"], res["warm"])
        if not rec["in_domain"]:
            continue
        for it in failure_items(rec, TraceView(run.trace(sid)), res["events"], include_falls=True,
                                riding=seg.get("riding") or []):
            if it["code"] in kinds:
                out.append({"seg_id": sid, "code": it["code"], "t": it["t"], "text": it["text"],
                            "alert": (it.get("fall") or {}).get("alert")})
    return out


def _alert_s(run) -> float:
    """The doubt, in seconds, at which this run alerts (decision.logic evidence)."""
    from ..evidence import EvidenceConfig

    cfg = (run.meta.get("config") or {}).get("evidence") or {}
    return float(cfg.get("alert_s", EvidenceConfig().alert_s))


def _tag(img, s: str, at: tuple[int, int], size: int, color) -> None:
    """Text on a dark plate, readable on white water."""
    import cv2

    x, y = max(4, min(at[0], img.shape[1] - _text_w(s, size, True) - 6)), at[1]
    cv2.rectangle(img, (x - 4, y - size), (x + _text_w(s, size, True) + 4, y + 5), (20, 20, 20), -1)
    _text(img, s, (x, y), size, color, bold=True)


def draw_panel(img, seg, run, trace, dets, t, title, a, b):
    """One frame of one run: people, the rider, the state and a timeline of the clip."""
    import cv2

    h, w = img.shape[:2]
    fps = float(seg["fps"])
    r = trace.at(t + 0.5 / fps) or {}
    state = str(r.get("state") or "idle")
    alerts = [e["t"] for e in run.results[seg["seg_id"]]["events"] if event_class(e["kind"]) == "alert"]
    alert = next((x for x in alerts if 0 <= t - x < FLASH_S), None)
    color = STATE_BGR.get(state, OTHER)
    rider = r.get("primary")
    n = seg["f0"] + int(round(t * fps))
    for d in (dets["frames"][n] if dets and n < len(dets["frames"]) else []):
        if d[5] != "person" or d[4] < run.det_conf:
            continue
        if rider and max(abs(d[k] - rider[k]) for k in range(4)) < 1.0:
            continue
        cv2.rectangle(img, (int(d[0]), int(d[1])), (int(d[2]), int(d[3])), OTHER, 1, cv2.LINE_AA)
        if len(d) > 6 and d[3] - d[1] > 24:  # the rider check's probability that this person is riding
            _tag(img, f"{d[6]:.0%}", (int(d[0]), int(d[1]) - 6), 13, OTHER)
    if rider:
        p, q = (int(rider[0]), int(rider[1])), (int(rider[2]), int(rider[3]))
        cv2.rectangle(img, p, q, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.rectangle(img, p, q, color, 3, cv2.LINE_AA)
        sure = f" {r['riding']:.0%}" if r.get("riding") is not None else ""
        _tag(img, "RIDER" + sure, (p[0], p[1] - 10 if p[1] > 60 else min(q[1] + 22, h - 40)), 16, (255, 255, 255))
    if alert is not None:
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), STATE_BGR["rider_down"], 14)
        s = "FALL ALERT"
        _text(img, s, ((w - _text_w(s, 48, True)) // 2, h // 2), 48, (0, 0, 0), bold=True)
        _text(img, s, ((w - _text_w(s, 48, True)) // 2 - 2, h // 2 - 2), 48, (60, 60, 255), bold=True)
    cv2.rectangle(img, (0, 0), (w, 34), (20, 20, 20), -1)
    cv2.rectangle(img, (0, 0), (12, 34), color, -1)
    _text(img, STATE_TEXT.get(state, state.upper()), (22, 24), 20, (255, 255, 255), bold=True)
    _text(img, title, (w - _text_w(title, 16) - 12, 23), 16, (210, 210, 210))
    if r.get("doubt") is not None and state in ("riding", "fall_suspected", "rider_down"):
        full = 1.0 if state == "rider_down" else min(1.0, r["doubt"] / (r.get("alert_at") or _alert_s(run)))
        x0 = 40 + _text_w(STATE_TEXT["riding"], 20, True)
        _text(img, "doubt", (x0, 23), 14, (170, 170, 170))
        x1 = x0 + _text_w("doubt", 14) + 8
        cv2.rectangle(img, (x1, 11), (x1 + 120, 24), (80, 80, 80), -1)
        cv2.rectangle(img, (x1, 11), (x1 + int(120 * full), 24), color, -1)
    # timeline: labeled ride (green), labeled fall (dark red), alert (bright red), now (white)
    y0, y1 = h - 26, h - 8
    cv2.rectangle(img, (0, y0 - 8), (w, h), (20, 20, 20), -1)
    x = lambda s: int(10 + (min(max(s, a), b) - a) / max(b - a, 0.01) * (w - 20))  # noqa: E731
    cv2.rectangle(img, (10, y0), (w - 10, y1), (70, 70, 70), -1)
    for p, q in seg.get("riding") or []:
        if q > a and p < b:
            cv2.rectangle(img, (x(p), y0), (x(q), y1), RIDE_BGR, -1)
    for f in seg.get("falls") or []:
        if a <= f["t"] <= b:
            cv2.rectangle(img, (x(f["t"]) - 3, y0 - 6), (x(f["t"]) + 3, y1), FALL_BGR, -1)
            _text(img, "fall", (min(x(f["t"]) + 6, w - 60), y1 - 3), 13, (255, 255, 255))
    for s in alerts:
        if a <= s <= b:
            cv2.rectangle(img, (x(s) - 3, y0 - 6), (x(s) + 3, y1), (60, 60, 255), -1)
            _text(img, "ALERT", (min(x(s) + 6, w - 70), y0 + 9), 13, (60, 60, 255), bold=True)
    cv2.line(img, (x(t), y0 - 8), (x(t), h), (255, 255, 255), 2)
    return img


def _beep_track(path: Path, seconds: float, at: list[float], rate: int = 22050) -> None:
    """A silent mono track with a two-tone alarm at each time in `at`."""
    x = np.zeros(int(seconds * rate) + 1, np.float32)
    for t in at:
        for k, f in enumerate((880.0, 1175.0, 880.0, 1175.0)):
            i = int((t + 0.16 * k) * rate)
            n = min(int(0.14 * rate), len(x) - i)
            if n > 0 and i >= 0:
                x[i:i + n] = 0.35 * np.sin(2 * np.pi * f * np.arange(n) / rate)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((x * 32767).astype("<i2").tobytes())


def render_clip(out: Path, video: Path, seg: dict, runs: list, titles: list[str], traces: list,
                dets: list, a: float, b: float, beep_run: int = -1, width: int = 1280) -> bool:
    """Write one MP4 of seconds [a, b] of a segment, one panel per run."""
    import cv2

    fps = float(seg["fps"])
    f0 = int(round(a * fps))
    n = int(round((b - a) * fps))
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, seg["f0"] + f0)
    ff = _tool(FFMPEG, "ffmpeg")
    proc = None
    alerts = [e["t"] - f0 / fps for e in runs[beep_run].results[seg["seg_id"]]["events"]
              if event_class(e["kind"]) == "alert" and a <= e["t"] <= b]
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "beep.wav"
        _beep_track(wav, n / fps, alerts)
        for i in range(n):
            ok, img = cap.read()
            if not ok:
                break
            t = (f0 + i) / fps
            panels = []
            for run, ti, tr, de in zip(runs, titles, traces, dets):
                p = draw_panel(img.copy(), seg, run, tr, de, t, ti, a, b)
                if len(runs) > 1:
                    p = cv2.resize(p, (960, int(round(p.shape[0] * 960 / p.shape[1] / 2)) * 2),
                                   interpolation=cv2.INTER_AREA)
                panels.append(p)
            frame = np.hstack(panels)
            if len(runs) == 1 and frame.shape[1] != width:
                frame = cv2.resize(frame, (width, int(round(frame.shape[0] * width / frame.shape[1] / 2)) * 2))
            if proc is None:
                h, w = frame.shape[:2]
                proc = subprocess.Popen(
                    [ff, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                     "-r", f"{fps:.5f}", "-i", "-", "-i", str(wav), "-c:v", "libx264", "-preset", "veryfast",
                     "-crf", "23", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "64k", "-shortest",
                     "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
            proc.stdin.write(frame.tobytes())
        cap.release()
        if proc is None:
            return False
        proc.stdin.close()
        return proc.wait() == 0


def pick(items: list[dict], per_kind: int | None, labels: dict) -> list[dict]:
    """At most `per_kind` items of each kind, spread over the videos in turn."""
    out = []
    for code in KINDS:
        by_vid: dict[str, list[dict]] = {}
        for it in items:
            if it["code"] == code:
                by_vid.setdefault(labels[it["seg_id"]]["clip_id"], []).append(it)
        # the middle one first, so the sample is not always the first event of a session
        queues = [sorted(v, key=lambda i, n=len(v), v=v: abs(v.index(i) - n // 2)) for v in by_vid.values()]
        got = []
        while any(queues) and (per_kind is None or len(got) < per_kind):
            for q in queues:
                if q and (per_kind is None or len(got) < per_kind):
                    got.append(q.pop(0))
        out += got
    return out


def _boxes(run, video_id: str, root: Path, cache: Path) -> dict | None:
    """The run's cached boxes, with the rider check's probability as a 7th value if the run used it."""
    if "+" in (run.detector_tag or ""):
        try:
            return {"frames": load_cached_frames(run.detector_tag, video_id, root)}
        except (FileNotFoundError, ValueError):
            pass
    tag = find_detector_tag(cache, video_id, run.detector_tag)
    return load_detections(str(cache), tag, video_id) if tag else None


def write_clips(run_dirs, out, root=".", labels=None, cache_dir=None, per_kind=None, kinds=KINDS,
                only=None, titles=None, page_title="Clips", jobs: int = 4, log=print) -> Path:
    """Render clips for the last run in `run_dirs` (an earlier one is shown beside it) and an index page."""
    from concurrent.futures import ThreadPoolExecutor

    root, out = Path(root).resolve(), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(cache_dir) if cache_dir else root / "runs" / "cache"
    runs = [load_run(d) for d in run_dirs]
    titles = titles or [r.name for r in runs]
    segs = load_segments(root, labels)
    items = run_items(runs[-1], segs, root, tuple(kinds))
    if only:
        want = [(s, float(t)) for s, t in only]
        items = [i for i in items if any(i["seg_id"] == s and abs(i["t"] - t) < 0.6 for s, t in want)]
    items = pick(items, per_kind, segs)
    done = []

    def one(it):
        seg = resolve_frame_range(segs[it["seg_id"]], root / segs[it["seg_id"]]["path"])
        dur = (seg["f1"] - seg["f0"]) / float(seg["fps"])
        pre, post = SPAN[it["code"]]
        end = max(it["t"], it["alert"] or it["t"])
        a, b = max(0.0, it["t"] - pre), min(dur - 0.1, end + post)
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{it['code']}_{it['seg_id']}_{it['t']:07.2f}.mp4")
        tr = [TraceView(r.trace(it["seg_id"])) for r in runs]
        de = []
        for r in runs:
            de.append(_boxes(r, seg["clip_id"], root, cache))
        ok = render_clip(out / name, root / seg["path"], seg, runs, titles, tr, de, a, b)
        return dict(it, file=name, seg=seg) if ok else None

    with ThreadPoolExecutor(max(1, jobs)) as ex:
        for r in ex.map(one, items):
            if r:
                done.append(r)
    index = out / "index.html"
    index.write_text(_page(done, page_title, titles))
    log(f"wrote {len(done)} clips to {out}")
    return index


def _page(done: list[dict], title: str, titles: list[str]) -> str:
    e = html.escape
    parts = [
        "<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>",
        f"<title>{e(title)}</title><style>",
        "body{font:16px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1500px;padding:24px;background:#f6f8fa;color:#16191d}",
        "h1{font-size:26px;margin:0 0 6px}h2{font-size:20px;margin:32px 0 8px}p{margin:4px 0 12px;max-width:80ch}",
        ".g{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:18px}",
        ".w .g{grid-template-columns:repeat(auto-fill,minmax(700px,1fr))}",
        "figure{margin:0;background:#fff;border:1px solid #d9dee3;border-radius:8px;overflow:hidden}",
        "video{display:block;width:100%;background:#000}figcaption{padding:8px 12px;font-size:14px}",
        "figcaption small{color:#5b646e;display:block}</style>",
        f"<body class={'w' if len(titles) > 1 else 'n'}><h1>{e(title)}</h1>",
        "<p>The colored box is the person the system took for the rider, gray boxes are other people it "
        "saw. The bar at the bottom shows the labeled ride in green, the labeled fall in dark red and the "
        "system's alert in bright red. The beep is where the alarm would sound.</p>",
    ]
    if len(titles) > 1:
        parts.append(f"<p>Left: {e(titles[0])}. Right: {e(titles[1])}.</p>")
    for code in KINDS:
        rows = [d for d in done if d["code"] == code]
        if not rows:
            continue
        parts.append(f"<h2>{e(TITLES[code])} ({len(rows)} shown)</h2><div class=g>")
        for d in rows:
            lag = f"alert {d['alert'] - d['t']:.1f} s after the fall began" if d.get("alert") else ""
            parts.append(
                f"<figure><video controls preload=metadata src='{e(d['file'])}'></video><figcaption>"
                f"{e(d['seg']['clip_id'])}, {d['t']:.1f} s{': ' + lag if lag else ''}"
                f"<small>{e(d['text'])}</small></figcaption></figure>")
        parts.append("</div>")
    return "".join(parts)
