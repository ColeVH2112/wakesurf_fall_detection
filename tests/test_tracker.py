from wakesurf_fall_detection import Detection, SimpleIoUTracker


def det(x1, y1, x2, y2, conf=0.8, cls="person"):
    return Detection(xyxy=(x1, y1, x2, y2), conf=conf, cls=cls)


def test_track_identity_persists_across_frames():
    tracker = SimpleIoUTracker()
    (t1,) = tracker.update([det(100, 100, 150, 220)])
    (t2,) = tracker.update([det(105, 102, 155, 224)])
    assert t1.track_id == t2.track_id
    assert t2.hits == 2


def test_distant_detection_spawns_new_track():
    tracker = SimpleIoUTracker()
    tracker.update([det(100, 100, 150, 220)])
    tracks = tracker.update([det(100, 100, 150, 220), det(500, 300, 540, 400)])
    assert len(tracks) == 2
    assert len({t.track_id for t in tracks}) == 2


def test_primary_person_box_prefers_longest_lived_track():
    tracker = SimpleIoUTracker()
    for _ in range(5):
        tracker.update([det(100, 100, 150, 220)])
    tracker.update([det(100, 100, 150, 220), det(500, 300, 540, 400)])
    assert tracker.primary_person_box() == (100, 100, 150, 220)


def test_primary_none_when_track_unmatched():
    tracker = SimpleIoUTracker()
    tracker.update([det(100, 100, 150, 220)])
    tracker.update([])  # rider vanished this frame
    assert tracker.primary_person_box() is None


def test_track_survives_short_gap_and_reattaches():
    tracker = SimpleIoUTracker()
    (t1,) = tracker.update([det(100, 100, 150, 220)])
    for _ in range(5):
        tracker.update([])
    (t2,) = tracker.update([det(102, 101, 152, 222)])
    assert t2.track_id == t1.track_id
