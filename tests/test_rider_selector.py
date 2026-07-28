"""RiderSelector tests — the rider-identity lock that stops a passenger from
silently becoming "primary" the moment the rider falls (red-team fault C1).
"""

from wakesurf_fall_detection import RiderSelector
from wakesurf_fall_detection.tracker import Track

RIDER_BOX = (400.0, 200.0, 440.0, 320.0)
PASSENGER_BOX = (40.0, 300.0, 140.0, 460.0)  # far corner: boat occupant


def track(tid, box, hits=1, matched=True, cls="person"):
    return Track(track_id=tid, xyxy=box, cls=cls, conf=0.9, hits=hits, matched=matched)


def test_unlocked_elects_longest_lived():
    sel = RiderSelector()
    got = sel.select([track(1, RIDER_BOX, hits=3), track(2, PASSENGER_BOX, hits=9)], 0.0, False)
    assert got.track_id == 2  # pre-lock: hits heuristic (no ROI configured)


def test_locked_rider_vanishing_returns_none_not_passenger():
    """The C1 regression: rider falls (track gone), passenger has more hits.
    A locked selector must report ABSENCE, not promote the passenger."""
    sel = RiderSelector()
    rider = track(1, RIDER_BOX, hits=5)
    passenger = track(2, PASSENGER_BOX, hits=500)
    sel.select([rider, passenger], 0.0, riding=True)
    sel.lock(track(1, RIDER_BOX, hits=5))
    got = sel.select([passenger], 0.5, riding=True)  # rider's track broke
    assert got is None
    got = sel.select([passenger], 3.0, riding=True)  # still gone much later
    assert got is None


def test_lock_survives_id_switch_via_proximity_reacquire():
    """Rider resurfaces with a fresh track ID near their last position —
    the lock transfers instead of the rider losing primary forever."""
    sel = RiderSelector()
    sel.select([track(1, RIDER_BOX, hits=5)], 0.0, riding=True)
    sel.lock(track(1, RIDER_BOX, hits=5))
    sel.select([], 0.5, riding=True)  # submerged
    reborn = track(7, (395.0, 240.0, 430.0, 300.0), hits=1)  # near last box
    got = sel.select([reborn, track(2, PASSENGER_BOX, hits=500)], 1.5, riding=True)
    assert got is not None and got.track_id == 7
    assert sel.locked_id == 7


def test_distant_new_track_is_not_adopted():
    sel = RiderSelector()
    sel.select([track(1, RIDER_BOX, hits=5)], 0.0, riding=True)
    sel.lock(track(1, RIDER_BOX, hits=5))
    sel.select([], 0.5, riding=True)
    got = sel.select([track(9, PASSENGER_BOX, hits=1)], 1.0, riding=True)
    assert got is None  # passenger corner is far outside the search radius


def test_huge_box_cannot_steal_lock_on_single_frame_drop():
    """Review-verified defect: the reacquire region previously grew by the
    CANDIDATE's own extent, so any huge near-camera person box overlapping
    the search area inherited the lock the frame the rider's track blinked."""
    sel = RiderSelector()
    sel.select([track(1, RIDER_BOX, hits=5)], 0.0, riding=True)
    sel.lock(track(1, RIDER_BOX, hits=5))
    sel.select([], 0.03, riding=True)  # single-frame drop (routine in spray)
    off_center_giant = track(9, (600.0, 0.0, 1100.0, 600.0), hits=3)
    assert sel.select([off_center_giant], 0.07, riding=True) is None
    centered_giant = track(10, (0.0, 0.0, 840.0, 520.0), hits=3)  # center matches rider's
    assert sel.select([centered_giant], 0.1, riding=True) is None  # area sanity rejects
    assert sel.locked_id == 1  # lock still waiting for the real rider


def test_roi_excludes_out_of_zone_people_from_election():
    """With a tow-zone ROI, boat occupants can't be elected at all."""
    sel = RiderSelector(roi=(200.0, 0.0, 640.0, 480.0))
    got = sel.select(
        [track(1, RIDER_BOX, hits=2), track(2, PASSENGER_BOX, hits=900)], 0.0, False
    )
    assert got.track_id == 1


def test_stale_lock_clears_when_not_riding():
    sel = RiderSelector(reacquire_max_gap_s=2.0)
    sel.select([track(1, RIDER_BOX, hits=5)], 0.0, riding=False)
    sel.lock(track(1, RIDER_BOX, hits=5))
    sel.select([], 0.5, riding=False)
    sel.select([], 3.0, riding=False)  # gap > max while idle -> unlock
    assert sel.locked_id is None
    got = sel.select([track(3, PASSENGER_BOX, hits=4)], 3.5, riding=False)
    assert got is not None and got.track_id == 3  # fresh election allowed


def test_unmatched_tracks_are_invisible_to_selection():
    sel = RiderSelector()
    sel.select([track(1, RIDER_BOX, hits=5)], 0.0, riding=True)
    sel.lock(track(1, RIDER_BOX, hits=5))
    ghost = track(1, RIDER_BOX, hits=5, matched=False)  # coasting, unmatched
    assert sel.select([ghost], 0.5, riding=True) is None
