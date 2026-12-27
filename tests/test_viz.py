"""Overlay: the locked rider must stand out from other tracks."""

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from wakesurf_fall_detection import FrameFeatures, RiderState  # noqa: E402
from wakesurf_fall_detection.tracker import Track  # noqa: E402
from wakesurf_fall_detection.viz import OTHER_TRACK_COLOR, STATE_COLORS, draw_overlay  # noqa: E402

RIDER = Track(track_id=3, xyxy=(100.0, 100.0, 160.0, 220.0), cls="person", conf=0.9)
OTHER = Track(track_id=8, xyxy=(300.0, 120.0, 340.0, 200.0), cls="person", conf=0.8)


def test_locked_rider_drawn_thicker_in_state_color():
    frame = np.zeros((300, 480, 3), dtype=np.uint8)
    feats = FrameFeatures(t=3.0, track_present=True)
    draw_overlay(frame, [RIDER, OTHER], RiderState.RIDING, feats, locked_id=3, mode="dwell")
    state = STATE_COLORS[RiderState.RIDING]
    # Rider: 4 px border in the state color (check 1 px inside the left edge).
    assert tuple(int(v) for v in frame[160, 101]) == state
    # Other track: 1 px gray border; 1 px inside its left edge is still black.
    assert tuple(int(v) for v in frame[160, 300]) == OTHER_TRACK_COLOR
    assert tuple(int(v) for v in frame[160, 302]) == (0, 0, 0)


def test_overlay_without_lock_keeps_old_look():
    frame = np.zeros((300, 480, 3), dtype=np.uint8)
    feats = FrameFeatures(t=1.0, track_present=False, time_since_track=0.7)
    out = draw_overlay(frame, [RIDER], RiderState.FALL_SUSPECTED, feats)
    assert tuple(int(v) for v in out[160, 100]) == STATE_COLORS[RiderState.FALL_SUSPECTED]


def test_alarm_text_stays_up_after_the_alert():
    def red(state, alarm):
        frame = np.zeros((300, 480, 3), dtype=np.uint8)
        draw_overlay(frame, [], state, FrameFeatures(t=1.0), locked_id=3, mode="evidence", alarm=alarm)
        return int((frame[100:200] == (0, 0, 255)).all(axis=-1).sum())

    assert red(RiderState.RECOVERY, True) == red(RiderState.RIDER_DOWN, False) > 500
    assert red(RiderState.RECOVERY, False) == 0


def test_rider_check_labels_and_doubt_say_what_they_are(monkeypatch):
    texts = []
    monkeypatch.setattr(cv2, "putText", lambda img, s, *a, **k: texts.append(s))
    feats = FrameFeatures(t=3.0, track_present=True, riding=0.98, doubt=0.31, alert_at=0.7)
    people = [Track(3, RIDER.xyxy, "person", 0.9, rider=0.98), Track(8, OTHER.xyxy, "person", 0.8, rider=0.97)]
    draw_overlay(np.zeros((300, 480, 3), np.uint8), people, RiderState.RIDING, feats, locked_id=3, mode="evidence")
    assert texts[:2] == ["RIDER 98%", "riding 97%"]  # a second box on the rider is not "not riding"
    assert "riding 98%  doubt 0.3 of 0.7s" in texts[2]
