"""Overlay rendering for the live demo and saved review clips."""

from __future__ import annotations

from .features import FrameFeatures
from .state_machine import RiderState
from .tracker import Track

STATE_COLORS = {
    RiderState.IDLE: (160, 160, 160),
    RiderState.STARTING: (0, 200, 255),
    RiderState.RIDING: (60, 200, 60),
    RiderState.FALL_SUSPECTED: (0, 165, 255),
    RiderState.RIDER_DOWN: (0, 0, 255),
    RiderState.RECOVERY: (255, 120, 0),
}
OTHER_TRACK_COLOR = (170, 170, 170)  # non-rider people: present but not what we decide on


def draw_overlay(
    frame_bgr,
    tracks: list[Track],
    state: RiderState,
    feats: FrameFeatures,
    locked_id: int | None = None,
    mode: str | None = None,
    alarm: bool = False,
):
    """Draw tracks and a status banner in place and return the frame.

    The locked rider (`locked_id`) gets a thick box in the state color and a
    RIDER label, so a reviewer can see at a glance whether the lock is on the
    right person; other tracks are thin and gray. Without a lock every track
    is drawn in the state color, as before. `alarm` keeps the RIDER DOWN text up
    after the alert: some machines are in that state for one frame only.
    """
    import cv2

    color = STATE_COLORS[state]
    for tr in tracks:
        if not tr.matched:
            continue
        x1, y1, x2, y2 = (int(v) for v in tr.xyxy)
        is_rider = locked_id is not None and tr.track_id == locked_id
        if locked_id is None:
            box_color, thickness, label = color, 2, f"#{tr.track_id} {tr.cls} {tr.conf:.2f}"
        elif is_rider:
            box_color, thickness, label = color, 4, f"RIDER #{tr.track_id} {tr.conf:.2f}"
        else:
            box_color, thickness, label = OTHER_TRACK_COLOR, 1, f"#{tr.track_id}"
        if tr.rider is not None:  # rider check: how sure it is that this person is riding
            label = f"{'RIDER' if is_rider else 'riding'} {tr.rider:.0%}"
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), box_color, thickness)
        cv2.putText(
            frame_bgr,
            label,
            (x1, max(y1 - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6 if is_rider else 0.5,
            box_color,
            2 if is_rider else 1,
            cv2.LINE_AA,
        )

    seen = "now" if feats.track_present else f"{feats.time_since_track:4.1f}s ago"
    parts = [state.value.upper()]
    if mode:
        parts.append(f"[{mode}]")
    parts.append(f"t={feats.t:6.1f}s")
    parts.append(f"rider seen {seen}")
    if feats.doubt is not None:
        limit = "" if feats.alert_at is None else f" of {feats.alert_at:.1f}"
        parts.append(f"riding {feats.riding or 0:.0%}  doubt {feats.doubt:.1f}{limit}s")
    if mode not in ("dwell", "evidence"):
        # The rule machine decides on these, the others ignore them.
        parts.append(f"up={feats.rider_up_conf:.2f} swim={feats.person_in_water_conf:.2f}")
    banner = "  ".join(parts)
    cv2.rectangle(frame_bgr, (0, 0), (frame_bgr.shape[1], 28), (20, 20, 20), -1)
    cv2.putText(
        frame_bgr, banner, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA
    )
    if alarm or state == RiderState.RIDER_DOWN:
        cv2.putText(
            frame_bgr,
            "RIDER DOWN",
            (frame_bgr.shape[1] // 2 - 120, frame_bgr.shape[0] // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.4,
            (0, 0, 255),
            3,
            cv2.LINE_AA,
        )
    return frame_bgr
