import pytest

from wakesurf_fall_detection import evaluate_events, load_timelines


def test_perfect_detection():
    m = evaluate_events(alert_times=[10.5, 42.1], fall_times=[10.0, 41.0], riding_seconds=3600)
    assert m.recall == 1.0
    assert m.n_false_alarms == 0
    assert m.median_latency == pytest.approx(0.8)


def test_early_alert_matches_with_pre_slack_and_clamps_latency():
    m = evaluate_events(alert_times=[9.4], fall_times=[10.0], riding_seconds=600)
    assert m.n_detected == 1
    assert m.latencies == [0.0]


def test_unmatched_alert_is_false_alarm():
    m = evaluate_events(alert_times=[10.5, 200.0], fall_times=[10.0], riding_seconds=1800)
    assert m.n_detected == 1
    assert m.n_false_alarms == 1
    assert m.false_alarms_per_hour == 2.0


def test_missed_fall_lowers_recall():
    m = evaluate_events(alert_times=[], fall_times=[10.0, 20.0], riding_seconds=600)
    assert m.recall == 0.0
    assert m.median_latency is None


def test_fall_free_clip_has_vacuous_recall():
    m = evaluate_events(alert_times=[], fall_times=[], riding_seconds=600)
    assert m.recall == 1.0


def test_alarms_with_zero_riding_time_are_not_hidden():
    m = evaluate_events(alert_times=[5.0], fall_times=[], riding_seconds=0)
    assert m.n_false_alarms == 1
    assert m.false_alarms_per_hour == float("inf")


def test_one_alert_cannot_match_two_falls():
    m = evaluate_events(alert_times=[10.5], fall_times=[10.0, 11.0], riding_seconds=600)
    assert m.n_detected == 1


def test_load_timelines(tmp_path):
    csv_path = tmp_path / "timelines.csv"
    csv_path.write_text(
        "video_id,t_seconds,label\n"
        "vid1,2.0,start\n"
        "vid1,8.0,riding\n"
        "vid1,30.0,fall\n"
        "vid1,31.0,swimming\n"
        "vid1,60.0,riding\n"
        "vid1,90.0,end\n"
        "vid2,1.0,riding\n"
        "vid2,50.0,end\n"
    )
    timelines = load_timelines(str(csv_path))
    assert timelines["vid1"].falls == [30.0]
    # the fall marker closes the riding segment — riding time ends at the fall
    assert timelines["vid1"].riding_segments == [(8.0, 30.0), (60.0, 90.0)]
    assert timelines["vid1"].riding_seconds == 52.0
    assert timelines["vid2"].riding_seconds == 49.0
