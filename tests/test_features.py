"""FeatureExtractor tests — especially the primary-track attribution that
keeps passenger boxes from polluting the rider's state signal.
"""

from wakesurf_fall_detection import Detection, FeatureExtractor
from wakesurf_fall_detection.features import split_person_conf
from wakesurf_fall_detection.tracker import Track

H = 480
FPS = 15

TALL_RIDER = (400.0, 200.0, 440.0, 320.0)  # aspect 3.0, 25% frame height -> rider
SQUAT_SWIMMER = (300.0, 240.0, 360.0, 265.0)  # aspect 0.42 -> in-water


def track(box, cls="person", conf=0.9, hits=10):
    return Track(track_id=1, xyxy=box, cls=cls, conf=conf, hits=hits)


def test_split_person_conf_tall_is_rider():
    rider, swim = split_person_conf(Detection(TALL_RIDER, 0.9, "person"), H)
    assert rider == 0.9 and swim == 0.0


def test_split_person_conf_squat_is_swimmer():
    rider, swim = split_person_conf(Detection(SQUAT_SWIMMER, 0.9, "person"), H)
    assert rider == 0.0 and swim == 0.9


def test_passenger_swimmer_box_does_not_pollute_rider_state():
    """The regression from real boat footage: rider upright, a passenger's
    squat box also in frame. person_in_water_conf must stay ~0."""
    fx = FeatureExtractor(fps=FPS, frame_height=H, ema_alpha=1.0)
    detections = [
        Detection(TALL_RIDER, 0.9, "person"),      # the rider (primary)
        Detection(SQUAT_SWIMMER, 0.8, "person"),   # a seated passenger
    ]
    feats = fx.update(0.0, detections, track(TALL_RIDER), splash_score=0.0)
    assert feats.rider_up_conf > 0.5
    assert feats.person_in_water_conf == 0.0  # passenger did NOT leak in


def test_primary_swimmer_track_reports_in_water():
    fx = FeatureExtractor(fps=FPS, frame_height=H, ema_alpha=1.0)
    feats = fx.update(0.0, [Detection(SQUAT_SWIMMER, 0.9, "person")], track(SQUAT_SWIMMER))
    assert feats.person_in_water_conf > 0.5
    assert feats.rider_up_conf == 0.0


def test_finetuned_classes_read_directly_from_primary():
    fx = FeatureExtractor(fps=FPS, frame_height=H, ema_alpha=1.0)
    # A fine-tuned model labels the class directly; no geometry shim needed.
    feats = fx.update(0.0, [], track(SQUAT_SWIMMER, cls="rider_up", conf=0.77))
    assert feats.rider_up_conf == 0.77


def test_board_loose_taken_frame_wide():
    fx = FeatureExtractor(fps=FPS, frame_height=H, ema_alpha=1.0)
    detections = [Detection((100.0, 100.0, 140.0, 130.0), 0.6, "board_loose")]
    feats = fx.update(0.0, detections, track(TALL_RIDER))
    assert feats.board_loose_conf == 0.6


def test_bare_box_tuple_still_accepted():
    """Backward-compat: a plain box tuple (not a Track) uses the geometry shim."""
    fx = FeatureExtractor(fps=FPS, frame_height=H, ema_alpha=1.0)
    feats = fx.update(0.0, [], TALL_RIDER)
    assert feats.rider_up_conf > 0.5
    assert feats.track_present is True


def test_no_primary_means_track_absent():
    fx = FeatureExtractor(fps=FPS, frame_height=H, ema_alpha=1.0)
    feats = fx.update(0.0, [Detection(SQUAT_SWIMMER, 0.8, "person")], None)
    assert feats.track_present is False
    assert feats.rider_up_conf == 0.0
    assert feats.person_in_water_conf == 0.0  # non-primary swimmer ignored


def test_time_since_track_accumulates_with_fps():
    fx = FeatureExtractor(fps=FPS, frame_height=H)
    fx.update(0.0, [], track(TALL_RIDER))
    f1 = fx.update(1 / FPS, [], None)
    f2 = fx.update(2 / FPS, [], None)
    assert f1.frames_since_track == 1
    assert abs(f2.time_since_track - 2 / FPS) < 1e-9


def test_box_height_velocity_negative_when_shrinking():
    fx = FeatureExtractor(fps=FPS, frame_height=H, vel_window_s=1.0)
    fx.update(0.0, [], track((400.0, 100.0, 440.0, 340.0)))  # tall
    fx.update(0.3, [], track((400.0, 100.0, 440.0, 250.0)))  # shorter
    feats = fx.update(0.6, [], track((400.0, 100.0, 440.0, 180.0)))  # shorter still
    assert feats.box_height_vel is not None and feats.box_height_vel < 0
