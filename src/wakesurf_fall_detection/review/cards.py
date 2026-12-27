"""PNG failure cards: a strip of frames around each failure with overlays burned in.

A card lets the owner skim dozens of failures without playing video: the frames
show what the detector saw, the timeline shows where in the shot it happened and
the caption says what the system did and why.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .outcomes import OUTCOME_LABELS, TraceView, event_class, failure_items, score_segment
from .runs import (
    find_detector_tag,
    load_detections,
    load_run,
    load_segments,
    resolve_frame_range,
)

# BGR colors
STATE_BGR = {
    "idle": (163, 148, 138),
    "starting": (6, 154, 201),
    "riding": (85, 157, 46),
    "fall_suspected": (0, 123, 224),
    "rider_down": (61, 41, 209),
    "recovery": (216, 125, 59),
}
OTHER_BGR = (214, 91, 142)
PERSON_BGR = (217, 163, 0)
BOARD_BGR = (0, 194, 242)
RIDER_BGR = (255, 80, 255)
RIDE_BGR = (154, 199, 127)
FALL_BGR = (43, 18, 176)
CODE_BGR = {
    "missed": (47, 24, 192),
    "false_alarm": (11, 70, 181),
    "late": (0, 106, 154),
    "nobody_riding": (153, 90, 109),
    "spurious": (0, 106, 111),
    "caught": (69, 122, 33),
    "warned": (181, 109, 47),
    "unjudged": (128, 114, 107),
}
BG = (250, 248, 246)
INK = (29, 25, 22)
MUTED = (112, 100, 91)


def _font_scale(px: int) -> float:
    return px / 22.0


def _text(img, s: str, org, px: int = 16, color=INK, bold: bool = False):
    import cv2

    cv2.putText(
        img, s, org, cv2.FONT_HERSHEY_SIMPLEX, _font_scale(px), color, 2 if bold else 1, cv2.LINE_AA
    )


def _text_w(s: str, px: int, bold: bool = False) -> int:
    import cv2

    return cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, _font_scale(px), 2 if bold else 1)[0][0]


def _dashed_rect(img, p1, p2, color, th: int, dash: int = 8):
    import cv2

    (x1, y1), (x2, y2) = p1, p2
    for a, b, fixed, horiz in (
        (x1, x2, y1, True),
        (x1, x2, y2, True),
        (y1, y2, x1, False),
        (y1, y2, x2, False),
    ):
        for s in range(int(a), int(b), dash * 2):
            e = min(s + dash, int(b))
            p, q = ((s, fixed), (e, fixed)) if horiz else ((fixed, s), (fixed, e))
            cv2.line(img, p, q, color, th, cv2.LINE_AA)


def _wrap(s: str, px: int, width: int) -> list[str]:
    words, lines, cur = s.split(), [], ""
    for w in words:
        nxt = f"{cur} {w}".strip()
        if _text_w(nxt, px) > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = nxt
    return lines + ([cur] if cur else [])


def read_frames(path: Path, frames: list[int]) -> dict[int, np.ndarray]:
    """Decode the requested absolute frame numbers with one seek and a forward read."""
    import cv2

    want = sorted(set(frames))
    out: dict[int, np.ndarray] = {}
    if not want:
        return out
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, want[0])
    i = want[0]
    j = 0
    while j < len(want):
        ok, fr = cap.read()
        if not ok:
            break
        if i == want[j]:
            out[i] = fr
            j += 1
        i += 1
    cap.release()
    return out


def draw_frame(
    img,
    dets: list | None,
    det_conf: float,
    rider,
    state: str | None,
    tst: float | None,
    t: float,
    flash: str | None,
) -> np.ndarray:
    """Burn the viewer's overlays into one full-resolution frame."""
    import cv2

    h, w = img.shape[:2]
    k = max(1, round(h / 480))
    for d in dets or []:
        cls = str(d[5]) if len(d) > 5 else "person"
        col = BOARD_BGR if cls == "surfboard" else PERSON_BGR
        p1, p2 = (int(d[0]), int(d[1])), (int(d[2]), int(d[3]))
        if d[4] < det_conf:
            _dashed_rect(img, p1, p2, col, k, dash=6 * k)
        else:
            cv2.rectangle(img, p1, p2, col, k + 1, cv2.LINE_AA)
            _text(img, f"{d[4]:.2f}", (p1[0], min(h - 4, p2[1] + 18 * k)), 14 * k, col, bold=True)
    if rider:
        p1, p2 = (int(rider[0]), int(rider[1])), (int(rider[2]), int(rider[3]))
        cv2.rectangle(img, p1, p2, (0, 0, 0), 5 * k, cv2.LINE_AA)
        cv2.rectangle(img, p1, p2, RIDER_BGR, 3 * k, cv2.LINE_AA)
    if flash:
        col = STATE_BGR["rider_down"] if flash == "ALERT" else STATE_BGR["fall_suspected"]
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), col, 10 * k)
    # state banner
    st = (state or "no trace").upper().replace("_", " ")
    seen = "" if tst is None else ("  seen" if tst < 0.05 else f"  lost {tst:.1f}s")
    label = f"{t:5.2f}s {st}{seen}{'  ' + flash if flash else ''}"
    px = 22 * k
    bw = _text_w(label, px, True) + 30 * k
    cv2.rectangle(img, (0, 0), (bw, 36 * k), (20, 20, 20), -1)
    cv2.rectangle(img, (0, 0), (10 * k, 36 * k), STATE_BGR.get(state or "", OTHER_BGR), -1)
    _text(img, label, (18 * k, 26 * k), px, (255, 255, 255), bold=True)
    return img


def draw_timeline(
    width: int,
    dur: float,
    seg: dict,
    trace: TraceView,
    events: list[dict],
    window: tuple[float, float],
    marks: list[float],
    ev_t: float,
) -> np.ndarray:
    import cv2

    lane, pad_l, pad_r = 22, 90, 16
    hgt = 2 * lane + 50
    img = np.full((hgt, width, 3), BG, np.uint8)
    x = lambda t: int(pad_l + (t / max(dur, 0.01)) * (width - pad_l - pad_r))  # noqa: E731
    y0, y1 = 6, 6 + lane + 6
    _text(img, "truth", (10, y0 + 16), 15, MUTED)
    _text(img, "system", (10, y1 + 16), 15, MUTED)
    cv2.rectangle(img, (pad_l, y0), (width - pad_r, y0 + lane), (235, 230, 226), -1)
    for a, b in seg.get("riding") or []:
        cv2.rectangle(img, (x(a), y0), (max(x(b), x(a) + 1), y0 + lane), RIDE_BGR, -1)
    for f in seg.get("falls") or []:
        cv2.rectangle(img, (x(f["t"]) - 2, y0), (x(f["t"]) + 2, y0 + lane), FALL_BGR, -1)
    cv2.rectangle(img, (pad_l, y1), (width - pad_r, y1 + lane), (235, 230, 226), -1)
    rows = trace.rows
    for i, r in enumerate(rows):
        t1 = rows[i + 1]["t"] if i + 1 < len(rows) else r["t"] + 1 / 30
        col = STATE_BGR.get(str(r.get("state")), OTHER_BGR)
        cv2.rectangle(img, (x(r["t"]), y1 + 3), (max(x(t1), x(r["t"]) + 1), y1 + lane - 3), col, -1)
    for e in events:
        c = event_class(e.get("kind", ""))
        if c == "alert":
            pts = np.array(
                [
                    [x(e["t"]), y1 - 3],
                    [x(e["t"]) + 6, y1 + lane // 2],
                    [x(e["t"]), y1 + lane + 3],
                    [x(e["t"]) - 6, y1 + lane // 2],
                ]
            )
            cv2.fillPoly(img, [pts], STATE_BGR["rider_down"])
            cv2.polylines(img, [pts], True, INK, 1, cv2.LINE_AA)
        elif c == "suspicion":
            pts = np.array(
                [[x(e["t"]), y1 + 2], [x(e["t"]) + 5, y1 + 11], [x(e["t"]) - 5, y1 + 11]]
            )
            cv2.fillPoly(img, [pts], (255, 255, 255))
            cv2.polylines(img, [pts], True, INK, 1, cv2.LINE_AA)
    wy = y1 + lane + 6
    cv2.rectangle(img, (x(window[0]), y0 - 3), (x(window[1]), y1 + lane + 3), INK, 2)
    for t in marks:
        cv2.line(img, (x(t), wy), (x(t), wy + 6), MUTED, 1)
    cv2.line(img, (x(ev_t), y0 - 3), (x(ev_t), wy + 10), CODE_BGR["missed"], 2)
    step = next((s for s in (1, 2, 5, 10, 15, 30, 60) if dur / s <= (width - pad_l) / 80), 60)
    t = 0.0
    while t <= dur + 1e-6:
        _text(img, f"{t:g}s", (x(t) - 8, hgt - 6), 13, MUTED)
        t += step
    return img


def _window(item: dict, dur: float) -> tuple[float, float]:
    code, t, te = item["code"], item["t"], item["t_event"]
    if code in ("false_alarm", "nobody_riding"):
        a, b = t - 3.0, t + 0.6
    elif code == "spurious":
        a, b = t - 1.0, t + 1.5
    elif code == "late":
        a, b = t - 0.5, te + 0.5
    elif code == "missed":
        a, b = t - 1.0, t + min(item["fall"].get("post_s") or 3.0, 3.0)
    else:
        f = item.get("fall") or {}
        a, b = t - 1.0, t + max(f.get("alert_latency") or 0.0, 2.0) + 0.3
    a, b = max(0.0, a), min(dur, b)
    if b - a < 0.5:
        a, b = max(0.0, b - 1.5), max(b, min(dur, a + 1.5))
    return a, b


def render_card(
    item: dict,
    seg: dict,
    run_name: str,
    video: Path,
    trace: TraceView,
    events: list[dict],
    dets: dict | None,
    det_conf: float,
    root_label: str,
    n_frames: int = 12,
    cols: int = 6,
    tile_w: int = 300,
) -> np.ndarray:
    import cv2

    fps = float(seg.get("fps") or 30.0)
    f0, f1 = int(seg["f0"]), int(seg["f1"])
    dur = (f1 - f0) / fps
    a, b = _window(item, dur - 1 / fps)
    times = list(np.linspace(a, b, n_frames))
    j = int(np.argmin([abs(t - item["t_event"]) for t in times]))
    times[j] = min(max(item["t_event"], a), b)  # the event frame itself is always in the strip
    nums = [min(f1 - 1, f0 + int(round(t * fps))) for t in times]
    frames = read_frames(video, nums)
    flashes = [
        (e["t"], "ALERT" if c == "alert" else "SUSPICION")
        for e in events
        if (c := event_class(e.get("kind", "")))
    ]
    tiles = []
    for n in nums:
        t = (n - f0) / fps
        img = frames.get(n)
        if img is None:
            img = np.zeros((360, 640, 3), np.uint8)
            _text(img, "frame unavailable", (20, 180), 24, (255, 255, 255))
        img = img.copy()
        r = trace.at(t + 0.5 / fps) if trace else None
        fl = next((k for te, k in flashes if 0 <= t - te < 0.4), None)
        frame_dets = dets["frames"][n] if dets and n < len(dets["frames"]) else None
        draw_frame(
            img,
            frame_dets,
            det_conf,
            r.get("primary") if r else None,
            str(r.get("state")) if r else None,
            r.get("time_since_track") if r else None,
            t,
            fl,
        )
        th = int(round(img.shape[0] * tile_w / img.shape[1]))
        tiles.append(cv2.resize(img, (tile_w, th), interpolation=cv2.INTER_AREA))
    th = max(t.shape[0] for t in tiles)
    rows_n = (len(tiles) + cols - 1) // cols
    gap = 6
    width = cols * tile_w + (cols + 1) * gap
    grid = np.full((rows_n * (th + gap) + gap, width, 3), BG, np.uint8)
    for i, tile in enumerate(tiles):
        r_, c_ = divmod(i, cols)
        y, x = gap + r_ * (th + gap), gap + c_ * (tile_w + gap)
        grid[y : y + tile.shape[0], x : x + tile_w] = tile
        if abs(times[i] - item["t_event"]) < 0.5 / fps + 1e-6:
            cv2.rectangle(
                grid,
                (x - 3, y - 3),
                (x + tile_w + 2, y + tile.shape[0] + 2),
                CODE_BGR.get(item["code"], INK),
                3,
            )
    tl = draw_timeline(width, dur, seg, trace, events, (a, b), times, item["t_event"])
    head_px, cap_px = 22, 17
    title = (
        f"{OUTCOME_LABELS.get(item['code'], item['code'])}  |  {seg['seg_id']}  |  run {run_name}"
    )
    cap_lines = _wrap(item["text"], cap_px, width - 24)
    head_h = 16 + 30 + 24 * len(cap_lines) + 6
    head = np.full((head_h, width, 3), BG, np.uint8)
    cv2.rectangle(head, (0, 0), (8, head_h), CODE_BGR.get(item["code"], INK), -1)
    _text(head, title, (18, 34), head_px, INK, bold=True)
    for i, ln in enumerate(cap_lines):
        _text(head, ln, (18, 34 + 26 + 24 * i), cap_px, INK)
    foot = np.full((26, width, 3), BG, np.uint8)
    _text(
        foot,
        f"frames {a:.2f}-{b:.2f} s of the shot, magenta = locked rider, cyan = person, "
        f"yellow = board, dashed = below conf {det_conf:.2f}, {root_label}",
        (12, 18),
        13,
        MUTED,
    )
    return np.vstack([head, grid, tl, foot])


def write_cards(
    run_dir: str | Path,
    out: str | Path,
    root: str | Path = ".",
    labels: list[Path] | None = None,
    cache_dir: str | Path | None = None,
    only_failures: bool = False,
    n_frames: int = 12,
    segs: list[str] | None = None,
    skip_codes: set[str] | None = None,
) -> list[Path]:
    """Write one PNG per failure (and per fall unless only_failures) for one run."""
    import cv2

    root = Path(root).resolve()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(cache_dir).resolve() if cache_dir else root / "runs" / "cache"
    run = load_run(run_dir)
    labels_by_id = load_segments(root, labels)
    written = []
    for sid in run.order:
        if segs and sid not in segs:
            continue
        seg = labels_by_id.get(sid)
        if seg is None or not seg.get("path") or not (root / seg["path"]).exists():
            continue
        seg = resolve_frame_range(seg, root / seg["path"])
        res = run.results[sid]
        rec = score_segment(seg, res["events"], res["warm"])
        if not rec["in_domain"]:
            continue
        tv = TraceView(run.trace(sid))
        items = failure_items(
            rec, tv, res["events"], include_falls=not only_failures, riding=seg.get("riding") or []
        )
        items = [i for i in items if i["code"] not in (skip_codes or set())]
        if not items:
            continue
        clip = seg.get("clip_id") or sid
        tag = find_detector_tag(cache, clip, run.detector_tag)
        dets = load_detections(str(cache), tag, clip) if tag else None
        video = root / seg["path"]
        if not video.exists():
            continue
        for item in items:
            img = render_card(
                item,
                seg,
                run.name,
                video,
                tv,
                res["events"],
                dets,
                run.det_conf,
                f"detector {tag or 'none'}",
                n_frames=n_frames,
            )
            # The run name keeps cards from several runs in one folder from overwriting each other.
            name = re.sub(
                r"[^A-Za-z0-9_.-]", "_", f"{run.name}__{item['code']}_{sid}_{item['t']:07.2f}"
            )
            p = out / f"{name}.png"
            cv2.imwrite(str(p), img)
            written.append(p)
    return written
