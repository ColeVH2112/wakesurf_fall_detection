"""RiderSelector "age" policy: the rider lock is elected by detected time, not
by the decision machine, and is released at the end of a run."""

import pytest

from wakesurf_fall_detection import RiderSelector
from wakesurf_fall_detection.tracker import Track

RIDER_BOX = (400.0, 200.0, 440.0, 320.0)
PASSENGER_BOX = (40.0, 300.0, 140.0, 460.0)
ROI = (200.0, 0.0, 640.0, 480.0)  # tow zone excludes the passenger corner


def track(tid, box, hits=1, matched=True, cls="person"):
    return Track(track_id=tid, xyxy=box, cls=cls, conf=0.9, hits=hits, matched=matched)


def feed(sel, frames, fps=30.0, t0=0.0, riding=False):
    """frames: list of track lists, one per frame. Returns selections."""
    out = []
    for i, tracks in enumerate(frames):
        out.append(sel.select(tracks, t0 + i / fps, riding=riding))
    return out


@pytest.mark.parametrize("fps", [15.0, 30.0, 60.0])
def test_does_not_lock_before_lock_after_s(fps):
    sel = RiderSelector(policy="age", lock_after_s=0.5)
    n = int(fps * 1.0)
    got = feed(sel, [[track(1, RIDER_BOX, hits=i + 1)] for i in range(n)], fps=fps)
    first_lock = next(i for i, g in enumerate(got) if g is not None)
    # Locked on the first frame whose accumulated detected time reaches 0.5 s.
    assert abs(first_lock / fps - 0.5) <= 1 / fps + 1e-9
    assert all(g is None for g in got[:first_lock])
    assert sel.locked_id == 1


def test_ignores_people_outside_roi():
    sel = RiderSelector(roi=ROI, policy="age", lock_after_s=0.5)
    frames = [[track(2, PASSENGER_BOX, hits=500 + i)] for i in range(60)]
    assert all(g is None for g in feed(sel, frames))
    assert sel.locked_id is None
    frames = [[track(2, PASSENGER_BOX, hits=600), track(1, RIDER_BOX, hits=i + 1)] for i in range(30)]
    got = feed(sel, frames, t0=2.0)
    assert got[-1] is not None and got[-1].track_id == 1
    assert sel.locked_id == 1


def test_elects_longest_detected_among_ready_tracks():
    sel = RiderSelector(policy="age", lock_after_s=0.5)
    a = RIDER_BOX
    b = (500.0, 200.0, 540.0, 320.0)
    frames = [[track(1, a)] for _ in range(10)] + [[track(1, a), track(2, b)] for _ in range(30)]
    got = feed(sel, frames)
    assert next(g for g in got if g is not None).track_id == 1


def test_gaps_do_not_count_as_detected_time():
    sel = RiderSelector(policy="age", lock_after_s=0.5)
    # Seen on alternate frames only (a flickering whitecap): ~0 s accumulated.
    frames = [[track(1, RIDER_BOX)] if i % 2 == 0 else [] for i in range(60)]
    assert all(g is None for g in feed(sel, frames))
    assert sel.seen_seconds(1) < 0.5


def test_lock_is_independent_of_riding_flag():
    sel = RiderSelector(policy="age", lock_after_s=0.5)
    feed(sel, [[track(1, RIDER_BOX)] for _ in range(20)], riding=False)
    assert sel.locked_id == 1


def test_locked_rider_missing_returns_none_and_reacquires_nearby():
    sel = RiderSelector(policy="age", lock_after_s=0.5)
    feed(sel, [[track(1, RIDER_BOX)] for _ in range(20)])
    assert sel.select([track(2, PASSENGER_BOX, hits=999)], 1.0, riding=True) is None
    reborn = track(7, (395.0, 240.0, 430.0, 300.0))
    got = sel.select([reborn], 1.5, riding=True)
    assert got is not None and got.track_id == 7 and sel.locked_id == 7


def test_releases_after_gap_when_not_riding_and_reelects():
    sel = RiderSelector(policy="age", lock_after_s=0.5, reacquire_max_gap_s=2.0)
    feed(sel, [[track(1, RIDER_BOX)] for _ in range(20)])
    assert sel.locked_id == 1
    # Rider gone; a second person (outside the reacquire radius) is present.
    other = (100.0, 50.0, 140.0, 170.0)
    frames = [[track(5, other)] for _ in range(90)]  # 3 s
    got = feed(sel, frames, t0=1.0, riding=False)
    assert sel.locked_id == 5
    assert got[-1].track_id == 5
    # Not before the gap expired.
    assert all(g is None for g in got[: int(2.0 * 30)])


def test_lock_held_through_gap_while_riding():
    sel = RiderSelector(policy="age", lock_after_s=0.5, reacquire_max_gap_s=2.0)
    feed(sel, [[track(1, RIDER_BOX)] for _ in range(20)])
    other = (100.0, 50.0, 140.0, 170.0)
    feed(sel, [[track(5, other)] for _ in range(150)], t0=1.0, riding=True)
    assert sel.locked_id == 1  # a riding run never hands the lock to someone else


def test_unlock_lets_the_next_rider_be_elected_at_once():
    sel = RiderSelector(policy="age", lock_after_s=0.5)
    other = (100.0, 50.0, 140.0, 170.0)
    feed(sel, [[track(1, RIDER_BOX), track(5, other)] for _ in range(20)])
    assert sel.locked_id == 1
    sel.unlock()  # what the session does on recovery_complete / start_abandoned
    got = sel.select([track(5, other)], 1.0, riding=False)
    assert got is not None and got.track_id == 5 and sel.locked_id == 5


def test_state_policy_is_unchanged_default():
    sel = RiderSelector()
    assert sel.policy == "state"
    got = sel.select([track(1, RIDER_BOX, hits=3), track(2, PASSENGER_BOX, hits=9)], 0.0, False)
    assert got.track_id == 2 and sel.locked_id is None


def test_unknown_policy_raises():
    with pytest.raises(ValueError, match="lock policy"):
        RiderSelector(policy="sticky")
