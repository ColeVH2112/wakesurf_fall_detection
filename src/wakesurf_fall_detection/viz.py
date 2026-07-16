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


def draw_overlay(frame_bgr, tracks: list[Track], state: RiderState, feats: FrameFeatures):
    import cv2

    color = STATE_COLORS[state]
    for tr in tracks:
        if not tr.matched:
            continue
        x1, y1, x2, y2 = (int(v) for v in tr.xyxy)
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame_bgr,
            f"#{tr.track_id} {tr.cls} {tr.conf:.2f}",
            (x1, max(y1 - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    banner = f"{state.value.upper()}  t={feats.t:6.1f}s  up={feats.rider_up_conf:.2f} swim={feats.person_in_water_conf:.2f} lost={feats.frames_since_track}"
    cv2.rectangle(frame_bgr, (0, 0), (frame_bgr.shape[1], 28), (20, 20, 20), -1)
    cv2.putText(
        frame_bgr, banner, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA
    )
    if state == RiderState.RIDER_DOWN:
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
