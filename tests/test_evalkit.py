"""evalkit pieces that need no replay: statistics, scoring rules, the detection
cache format and config overrides."""

import json

import pytest

from wakesurf_fall_detection.evalkit.cache import (
    detections_at,
    frame_record,
    load_cached_frames,
    write_cache,
)
from wakesurf_fall_detection.evalkit.datasets import (
    available_datasets,
    filter_segments,
    holdouts_in,
    load_segments,
)
from wakesurf_fall_detection.evalkit.replay import (
    apply_overrides,
    git_revision,
    min_alert_delay_s,
    overrides_from_sets,
    parse_set,
    resolve_config,
    source_fingerprint,
)
from wakesurf_fall_detection.evalkit.scoring import flat_summary, score
from wakesurf_fall_detection.evalkit.stats import (
    bootstrap_rate_per_hour,
    mcnemar_exact,
    poisson_rate_ci,
    wilson,
)
from wakesurf_fall_detection.features import Detection


def seg(seg_id="s1", falls=(), riding=((0.0, 10.0),), dur_s=10.0, **kw):
    s = {
        "seg_id": seg_id, "clip_id": kw.pop("clip_id", seg_id), "source": kw.pop("source", "src"),
        "dataset": kw.pop("dataset", "synth"), "path": "x.mp4", "f0": 0,
        "f1": int(round(dur_s * 10)), "fps": 10.0, "kind": "wakesurf", "slow_motion": False,
        "riding": [list(r) for r in riding], "falls": list(falls), "starts_riding": True,
    }
    s.update(kw)
    return s


def fall(t, post=3.0, pre=5.0, typ="wipeout", starts_riding=True):
    return {"t": t, "type": typ, "post_s": post, "pre_ride_s": pre, "starts_riding": starts_riding}


def run(*items):
    return {"results": [{"seg_id": sid, "warm": warm, "events": [{"kind": k, "t": t, "meta": {}}
                                                                 for k, t in evs]}
                        for sid, warm, evs in items]}


# ----------------------------------------------------------------------------- stats


def test_wilson_matches_prototype_values():
    assert wilson(0, 0) == [0.0, 1.0]
    assert wilson(22, 33) == [0.496, 0.802]  # the baseline's quoted "CI 50-80%"
    lo, hi = wilson(1, 1)
    assert lo == pytest.approx(0.207, abs=1e-3) and hi == 1.0


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(0, 5) == pytest.approx(2 / 32)
    assert mcnemar_exact(3, 10) == pytest.approx(mcnemar_exact(10, 3))
    assert mcnemar_exact(5, 5) == 1.0


def test_bootstrap_resamples_whole_videos():
    # All false alarms in one of four videos: some resamples have none at all.
    out = bootstrap_rate_per_hour([(4, 900.0), (0, 900.0), (0, 900.0), (0, 900.0)], seed=1)
    assert out["rate"] == 4.0
    assert out["ci95"][0] == 0.0 and out["ci95"][1] > 4.0
    assert 0.2 < out["zero_share"] < 0.5  # (3/4)^4 = 0.32
    assert bootstrap_rate_per_hour([])["rate"] is None
    zero = bootstrap_rate_per_hour([(0, 60.0), (0, 60.0)])
    assert zero["ci95"] == [0.0, 0.0] and zero["zero_share"] == 1.0
    assert zero["degenerate"] and out["degenerate"]  # no events / only 4 videos
    spread = bootstrap_rate_per_hour([(1, 600.0)] * 3 + [(0, 600.0)] * 3)
    assert not spread["degenerate"]


def test_exact_poisson_interval_is_not_zero_at_zero_events():
    # Regression: a run with no false alarms printed a [0.0, 0.0] bootstrap
    # interval, as if 2 minutes of riding proved there are none.
    lo, hi = poisson_rate_ci(0, 1.0)
    assert lo == 0.0 and hi == pytest.approx(3.7, abs=0.05)  # -ln(0.025) = 3.689
    clips_hours = 117.4 / 3600
    assert poisson_rate_ci(0, clips_hours) == [0.0, pytest.approx(113.1, abs=0.1)]
    # Garwood values from scipy chi2 for k = 5 and 34 events in 18.3 riding minutes.
    assert poisson_rate_ci(5, 18.3 / 60) == [5.3, 38.3]
    assert poisson_rate_ci(34, 18.3 / 60) == [77.2, 155.8]
    assert poisson_rate_ci(3, 0.0) is None


def test_zero_false_alarm_run_reports_an_honest_rate_interval():
    segs = [seg("a", clip_id="v1", dur_s=60.0, riding=((0.0, 60.0),)),
            seg("b", clip_id="v2", dur_s=60.0, riding=((0.0, 60.0),))]
    summary, _ = score(run(("a", True, []), ("b", True, [])), segs)
    assert summary["false_alarms"] == 0
    assert summary["false_alarms_per_riding_hour_ci95_video_bootstrap"] == [0.0, 0.0]
    assert summary["video_bootstrap_degenerate"] is True
    lo, hi = summary["false_alarms_per_riding_hour_ci95_exact"]
    assert lo == 0.0 and hi == pytest.approx(3.689 / (120 / 3600), rel=0.01)


# ----------------------------------------------------------------------------- scoring


def test_trigger_window_edges_and_spurious():
    segs = [seg(falls=[fall(5.0)])]
    for t, hit in ((4.7, True), (4.69, False), (6.0, True), (6.01, False)):
        summary, rows = score(run(("s1", True, [("fall_suspected", t)])), segs)
        assert summary["TRIGGER_recall"] == ("1/1" if hit else "0/1"), t
        # A missed-window suspicion inside riding is spurious; a hit is not.
        assert summary["spurious_suspicions"] == (0 if hit else 1), t


def test_suspicion_outside_riding_is_not_spurious():
    segs = [seg(falls=[], riding=((0.0, 3.0),))]
    summary, _ = score(run(("s1", False, [("fall_suspected", 4.0)])), segs)
    assert summary["spurious_suspicions"] == 0


def test_footage_after_the_fall_gates_each_layer():
    segs = [
        seg("short", falls=[fall(5.0, post=0.9)]),  # in neither layer
        seg("mid", falls=[fall(5.0, post=1.5)]),  # TRIGGER only
        seg("long", falls=[fall(5.0, post=2.0)]),  # both layers
    ]
    evs = [("fall_suspected", 5.2), ("rider_down", 5.8)]
    summary, rows = score(run(("short", True, evs), ("mid", True, evs), ("long", True, evs)), segs)
    assert summary["TRIGGER_recall"] == "2/2"
    assert summary["ALERT_recall"] == "1/1"
    assert summary["alerts_on_falls_with_short_footage"] == 2
    assert summary["false_alarms"] == 0
    assert [r["falls"][0]["status"] for r in rows] == [
        "alert_on_short_clip", "alert_on_short_clip", "TP"]


def test_pre_ok_needs_warm_start_or_enough_prior_riding():
    segs = [seg(falls=[fall(1.0, pre=1.0)])]
    evs = [("fall_suspected", 1.2)]
    assert score(run(("s1", True, evs)), segs)[0]["TRIGGER_recall"] == "1/1"
    assert score(run(("s1", False, evs)), segs)[0]["TRIGGER_recall"] == "0/0"
    segs = [seg(falls=[fall(2.0, pre=1.6, starts_riding=False)])]
    assert score(run(("s1", False, [("fall_suspected", 2.1)])), segs)[0]["TRIGGER_recall"] == "1/1"


def test_premature_alert_is_a_false_alarm_and_alert_matches_once():
    segs = [seg(falls=[fall(5.0)])]
    summary, rows = score(run(("s1", True, [("rider_down", 4.5), ("rider_down", 5.5),
                                             ("rider_down", 5.6)])), segs)
    assert summary["ALERT_recall"] == "1/1"
    assert summary["false_alarms"] == 2
    assert summary["of_which_premature"] == 1
    whens = sorted(d["when"] for d in rows[0]["false_alarm_details"])
    assert whens == ["during_riding", "premature"]
    assert summary["false_alarms_per_riding_hour"] == pytest.approx(2 / (10 / 3600), abs=0.1)


def test_offdomain_and_slow_motion_shots_are_not_scored():
    segs = [seg("a", kind="no_rider", falls=[fall(5.0)]),
            seg("b", slow_motion=True, falls=[fall(5.0)])]
    summary, rows = score(run(("a", True, [("rider_down", 1.0)]),
                              ("b", True, [("rider_down", 1.0)])), segs)
    assert summary["alerts_on_offdomain_or_slowmo_shots"] == 2
    assert summary["false_alarms"] == 0 and rows == []
    summary, _ = score(run(("b", True, [("rider_down", 1.0)])), segs, include_slow=True)
    assert summary["false_alarms"] == 1


def test_alert_evaluable_depends_on_footage_after_the_fall_and_the_machine():
    segs = [seg(falls=[fall(5.0, post=0.8)])]  # footage ends at 5.8
    evs = [("fall_suspected", 5.2), ("rider_down", 5.7)]
    s_short, _ = score(run(("s1", True, evs)), segs, min_alert_delay_s=0.7)
    assert s_short["ALERT_recall_enough_footage"] == "1/1"  # 0.8 s after >= 0.7
    s_long, rows = score(run(("s1", True, evs)), segs, min_alert_delay_s=1.5)
    assert s_long["ALERT_recall_enough_footage"] == "0/0"  # the rule machine needs 1.5 s
    assert rows[0]["falls"][0]["footage_after_suspicion_s"] == pytest.approx(0.6)
    assert score(run(("s1", True, evs)), segs)[0]["ALERT_recall_enough_footage"] == "0/0"


def test_alert_evaluable_does_not_depend_on_what_the_system_did():
    # Regression: falls with no suspicion, or a suspicion outside the trigger
    # window, used to drop out of the denominator and the count read 1/1.
    segs = [
        seg("missed", falls=[fall(5.0, post=2.0)]),  # nothing raised at all
        seg("late", falls=[fall(5.0, post=3.0)]),  # suspicion 1.5 s late, alert in time
        seg("hit", falls=[fall(5.0, post=1.0)]),  # suspicion and alert, short footage
        seg("short", falls=[fall(5.0, post=0.5)]),  # too short for any alert: excluded
        seg("cold", falls=[fall(1.0, post=3.0, pre=1.0)]),  # rider could not be riding
    ]
    summary, rows = score(run(
        ("missed", True, []),
        ("late", True, [("fall_suspected", 6.5), ("rider_down", 7.0)]),
        ("hit", True, [("fall_suspected", 5.2), ("rider_down", 5.7)]),
        ("short", True, []),
        ("cold", False, []),
    ), segs, min_alert_delay_s=0.7)
    assert summary["ALERT_recall_enough_footage"] == "2/3"
    assert summary["min_alert_delay_s"] == 0.7
    by = {r["seg"]: r["falls"][0] for r in rows}
    assert by["missed"]["alert_evaluable"] and not by["missed"]["alert_in_footage"]
    assert by["late"]["alert_evaluable"] and by["late"]["first_suspicion"] is None
    assert not by["short"]["alert_evaluable"] and not by["cold"]["alert_evaluable"]
    assert "ALERT_evaluable_after_suspicion" not in summary


def test_alert_after_the_labeled_footage_is_not_a_hit():
    # The label's post_s can end before the shot does (a cut the scene split missed).
    segs = [seg(falls=[fall(5.0, post=1.0)])]
    summary, rows = score(run(("s1", True, [("rider_down", 6.4)])), segs, min_alert_delay_s=0.7)
    assert summary["ALERT_recall_enough_footage"] == "0/1"
    assert rows[0]["falls"][0]["alert"] == 6.4 and not rows[0]["falls"][0]["alert_in_footage"]


def test_recall_first_view_counts_every_fall_type():
    segs = [seg("w", falls=[fall(5.0, post=0.4)]),
            seg("d", falls=[fall(5.0, post=0.4, typ="drop")]),
            seg("m", falls=[fall(5.0)])]
    summary, rows = score(run(("w", True, [("rider_down", 6.5)]),  # alert only, late
                              ("d", True, [("fall_suspected", 4.8)]),  # 0.2 s early
                              ("m", True, [("fall_suspected", 8.5)])), segs)  # too late
    assert summary["ANY_WARNING_recall"] == "2/3"
    assert summary["ANY_WARNING_by_type"] == {"drop": "1/1", "wipeout": "1/2"}
    assert summary["suspicion_within_1s_all_falls"] == "1/3"
    by = {r["seg"]: r["events"][0] for r in rows}
    assert by["w"]["first_warning_kind"] == "rider_down"
    assert by["w"]["warning_latency_s"] == pytest.approx(1.5)
    assert by["d"]["warning_latency_s"] == pytest.approx(-0.2)
    assert not by["m"]["warned"]
    # The drop is not a wipeout, so the layered score ignores it entirely.
    assert summary["TRIGGER_recall"] == "0/1"


def test_any_type_view_credits_alerts_on_drops_and_splits_the_leftovers():
    # One continuous session: a wipeout at 20 s, a drop at 50 s, riding 10-20 and 40-50.
    session = seg("s", dur_s=100.0, riding=((10.0, 20.0), (40.0, 50.0)),
                  falls=[fall(20.0, post=80.0), fall(50.0, post=50.0, typ="drop")])
    events = [("rider_down", 15.0),   # rider still up, nowhere near a fall
              ("rider_down", 20.7),   # the wipeout
              ("rider_down", 30.0),   # rider waiting in the water
              ("rider_down", 48.5),   # rider still up, 1.5 s before the drop
              ("rider_down", 50.8)]   # the drop
    summary, rows = score(run(("s", True, events)), [session])
    # The wipeout-only layer is unchanged: the alert on the drop is a false alarm there.
    assert summary["ALERT_recall"] == "1/1" and summary["false_alarms"] == 4
    assert summary["ALERT_recall_any_type"] == "2/2"
    assert summary["ALERT_any_type_by_type"] == {"drop": "1/1", "wipeout": "1/1"}
    assert summary["ALERT_any_type_median_latency_s"] == pytest.approx(0.75)
    assert summary["false_alarms_while_riding"] == 2
    assert summary["false_alarms_while_riding_within_3s_before_a_fall"] == 1
    assert summary["false_alarms_while_riding_per_riding_hour"] == pytest.approx(360.0)
    assert summary["alerts_outside_riding"] == 1
    assert summary["alerts_outside_riding_per_session_hour"] == pytest.approx(36.0)
    assert summary["session_minutes"] == pytest.approx(1.67)
    assert rows[0]["false_alarms_while_riding"] == [15.0, 48.5]
    assert rows[0]["alerts_outside_riding"] == [30.0]
    assert [e["alert_within_3s"] for e in rows[0]["events"]] == [20.7, 50.8]


def test_alarm_after_a_rider_rode_out_of_the_picture_is_counted_apart():
    # The labeled riding ends at 20 s because the rider left the picture, still up.
    session = seg("s", dur_s=60.0, riding=((10.0, 20.0), (24.0, 40.0)), left_frame=[{"t": 20.0}, {"t": 40.0}])
    events = [("rider_down", 22.0), ("rider_down", 23.0), ("rider_down", 30.0), ("rider_down", 45.0),
              ("rider_down", 51.0)]
    summary, rows = score(run(("s", True, events)), [session])
    assert rows[0]["false_alarms_while_riding"] == [30.0]
    assert rows[0]["alerts_outside_riding"] == [22.0, 23.0, 45.0, 51.0]
    assert rows[0]["alerts_after_rider_left"] == [22.0, 23.0, 45.0]  # 51.0 is too late to be about that rider
    assert summary["alerts_after_rider_left"] == 3 and summary["alerts_outside_riding"] == 4


def test_any_type_view_needs_two_seconds_of_footage_and_a_rider_who_could_ride():
    ride = ((0.0, 5.0),)
    segs = [seg("short", riding=ride, falls=[fall(5.0, post=0.4, typ="drop")]),
            seg("cold", riding=ride, falls=[fall(5.0, pre=0.5, starts_riding=False)]),
            seg("miss", riding=ride, falls=[fall(5.0, typ="drop")])]
    summary, rows = score(run(("short", True, [("rider_down", 5.3)]),
                              ("cold", False, [("rider_down", 5.5)]),
                              ("miss", True, [("rider_down", 8.5)])), segs)
    assert summary["ALERT_recall_any_type"] == "0/1"  # only "miss" is scorable, alert too late
    assert summary["false_alarms_while_riding"] == 0   # none of the alerts is inside riding
    assert summary["alerts_outside_riding"] == 1       # the late one on "miss"
    by = {r["seg"]: r["events"][0] for r in rows}
    assert by["short"]["alert_within_3s"] == 5.3 and not by["short"]["alert_scorable"]
    assert by["miss"]["alert_within_3s"] is None and by["miss"]["alert_scorable"]


def test_breakdowns_by_dataset_and_source():
    segs = [seg("a", dataset="one", source="x", falls=[fall(5.0)]),
            seg("b", dataset="two", source="y", falls=[fall(5.0)])]
    summary, _ = score(run(("a", True, [("fall_suspected", 5.1)]),
                           ("b", True, [("rider_down", 2.0)])), segs)
    assert summary["by_dataset"]["one"]["trigger"] == "1/1"
    assert summary["by_dataset"]["two"]["false_alarms"] == 1
    assert summary["by_source"]["y"]["false_alarms"] == 1
    assert summary["videos"] == 2
    flat = flat_summary(summary)
    assert flat["TRIGGER_recall_frac"] == 0.5
    assert flat["one.trigger"] == "1/1" and "by_source" not in flat
    assert flat["TRIGGER_recall_ci95_lo"] == summary["TRIGGER_recall_ci95"][0]


def test_unknown_segments_in_results_are_ignored():
    summary, rows = score(run(("ghost", True, [("rider_down", 1.0)])), [seg()])
    assert summary["false_alarms"] == 0 and rows == []


# ----------------------------------------------------------------------------- cache


def test_cache_round_trip_is_byte_compatible(tmp_path):
    dets = [Detection(xyxy=(1.04, 2.0, 30.26, 40.5), conf=0.912345, cls="person"),
            Detection(xyxy=(5.0, 6.0, 7.0, 8.0), conf=0.06, cls="surfboard")]
    frames = [frame_record(dets), [], frame_record(dets[:1])]
    path = tmp_path / "runs" / "cache" / "t" / "vid.json"
    write_cache(path, "w.pt", 960, 0.05, frames)
    text = path.read_text()
    # The exact layout of every existing cache: json.dump defaults, keys in this order.
    assert text == json.dumps(
        {"weights": "w.pt", "imgsz": 960, "conf_floor": 0.05, "frames": frames})
    assert text.startswith('{"weights": "w.pt", "imgsz": 960, "conf_floor": 0.05, "frames": [[[1.0,')
    loaded = load_cached_frames("t", "vid", tmp_path)
    assert loaded[0][0] == (1.0, 2.0, 30.3, 40.5, 0.9123, "person")
    assert [d.cls for d in detections_at(loaded, 0, 0.05)] == ["person", "surfboard"]
    assert [d.cls for d in detections_at(loaded, 0, 0.25)] == ["person"]
    assert detections_at(loaded, 0, 0.9123)[0].conf == 0.9123  # threshold is inclusive
    assert detections_at(loaded, 1, 0.0) == [] and detections_at(loaded, 99, 0.0) == []
    with pytest.raises(FileNotFoundError, match="evalkit cache"):
        load_cached_frames("t", "missing", tmp_path)


def test_cache_videos_with_injected_detector(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from wakesurf_fall_detection.evalkit.cache import cache_videos

    vid = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for _ in range(5):
        w.write(np.zeros((48, 64, 3), np.uint8))
    w.release()
    calls = []

    def fake(frame):
        calls.append(frame.shape)
        return [Detection(xyxy=(1.0, 2.0, 3.0, 4.0), conf=0.5, cls="person")]

    s = seg("v", path=str(vid))
    out = cache_videos([s, dict(s, seg_id="v2")], "fake", "w.pt", 640, root=tmp_path,
                       detector=fake, log=lambda *_: None)
    assert out["cached"] == ["v"] and len(calls) == 5
    assert len(load_cached_frames("fake", "v", tmp_path)) == 5
    again = cache_videos([s], "fake", "w.pt", 640, root=tmp_path, detector=fake,
                         log=lambda *_: None)
    assert again["skipped"] == ["v"] and len(calls) == 5  # existing caches are never redone


# ----------------------------------------------------------------------------- config


def test_overrides_parse_yaml_values_and_nest():
    assert parse_set("dwell.vanish_s=0.3") == (["dwell", "vanish_s"], 0.3)
    assert parse_set("decision.logic=rule") == (["decision", "logic"], "rule")
    assert parse_set("dwell.rearm_on_clear=false") == (["dwell", "rearm_on_clear"], False)
    assert parse_set("detector.roi=[0.1, 0.1, 0.9, 0.9]")[1] == [0.1, 0.1, 0.9, 0.9]
    with pytest.raises(ValueError):
        parse_set("dwell.vanish_s")
    base = {"dwell": {"vanish_s": 0.2, "confirm_s": 0.5}}
    out = apply_overrides(base, overrides_from_sets(["dwell.vanish_s=0.4", "dwell.arm_s=1"]))
    assert out == {"dwell": {"vanish_s": 0.4, "confirm_s": 0.5, "arm_s": 1.0}}
    assert isinstance(out["dwell"]["arm_s"], float)  # ints become floats for numbers
    assert base["dwell"]["vanish_s"] == 0.2  # the input is not mutated
    # A key the schema does not know but the base config has is still settable.
    assert apply_overrides({"viewer": {"port": 1}}, {"viewer.port": 2}) == {"viewer": {"port": 2}}


@pytest.mark.parametrize("key, value, match", [
    ("dwel.vanish_s", 0.3, "unknown config section 'dwel'"),
    ("new.key", 1, "unknown config section 'new'"),
    ("detector.conff", 0.1, "unknown key under 'detector'"),
    ("tracker.knd", "simple", "unknown key under 'tracker'"),
    ("decision.logc", "rule", "unknown key under 'decision'"),
    ("dwell.vanish", 0.3, "unknown key under 'dwell'"),
    ("dwell.vanish_s", "abc", "dwell.vanish_s must be a number"),
    ("dwell.vanish_s", True, "dwell.vanish_s must be a number"),
    ("dwell.rearm_on_clear", "yes", "must be a boolean"),
    ("state_machine.confirm_window_s", [1], "must be a number"),
    ("detector.imgsz", 960.5, "must be a integer"),
    ("detector.roi", [0.1, 0.2], "detector.roi must be"),
    ("tracker.kind", "deepsort", "tracker.kind must be one of"),
    ("decision.logic", "magic", "decision.logic must be one of"),
    ("rider_lock.policy", 3, "rider_lock.policy must be one of"),
])
def test_misspelled_or_wrong_typed_overrides_are_rejected(tmp_path, key, value, match):
    # Regression: these used to create unused entries, and the run silently
    # used the defaults while run.json recorded the override as applied.
    p = tmp_path / "c.yaml"
    p.write_text("decision: {logic: dwell}\ndwell: {confirm_s: 0.7}\n")
    with pytest.raises(ValueError, match=match):
        resolve_config(p, {key: value})


def test_wrong_typed_value_in_the_config_file_is_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("decision: {logic: dwell}\ndwell: {confirm_s: abc}\n")
    with pytest.raises(ValueError, match="dwell.confirm_s must be a number"):
        resolve_config(p)


def test_resolve_config_validates_and_disables_side_effects(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("decision: {logic: dwell}\ndwell: {confirm_s: 0.7}\nalerts: {sound: true}\n")
    cfg = resolve_config(p, {"dwell.vanish_s": 0.3}, conf=0.3)
    assert cfg["detector"]["conf"] == 0.3
    assert cfg["alerts"]["sound"] is False and cfg["clips"]["enabled"] is False
    assert min_alert_delay_s(cfg) == pytest.approx(1.0)  # vanish 0.3 + confirm 0.7
    assert min_alert_delay_s({"decision": {"logic": "rule"}}) == 1.5
    assert min_alert_delay_s({"decision": {"logic": "dwell"}}) == pytest.approx(0.7)
    with pytest.raises(ValueError, match="dwell"):
        resolve_config(p, {"dwell.vanish": 0.3})
    with pytest.raises(ValueError, match="decision.logic"):
        resolve_config(p, {"decision.logic": "magic"})


def test_load_segments_defaults_and_duplicates(tmp_path):
    d = tmp_path / "data" / "labels" / "eval"
    d.mkdir(parents=True)
    s = {k: v for k, v in seg("a").items() if k not in ("dataset", "source", "kind")}
    (d / "one.segments.json").write_text(json.dumps([s]))
    segs, files = load_segments(None, tmp_path)
    assert segs[0]["dataset"] == "one" and segs[0]["source"] == "a"
    assert segs[0]["kind"] == "wakesurf" and files[0].name == "one.segments.json"
    assert filter_segments(segs, ["a"]) == segs and filter_segments(segs, ["zzz"]) == []
    (d / "two.segments.json").write_text(json.dumps([s]))
    with pytest.raises(ValueError, match="duplicate"):
        load_segments(None, tmp_path)
    (d / "two.segments.json").write_text(json.dumps([{"seg_id": "b"}]))
    with pytest.raises(ValueError, match="lacks"):
        load_segments(["two"], tmp_path)


def test_sealed_test_sets_load_only_when_named(tmp_path):
    d = tmp_path / "data" / "labels" / "eval"
    d.mkdir(parents=True)
    (d / "one.segments.json").write_text(json.dumps([seg("a")]))
    (d / "cwsa2test.segments.json").write_text(json.dumps([seg("t", dataset="cwsa2test")]))
    (d / "streamstest6.segments.json").write_text(json.dumps([seg("u", dataset="streamstest6")]))
    assert [s["seg_id"] for s in load_segments(None, tmp_path)[0]] == ["a"]
    assert [s["seg_id"] for s in load_segments(["cwsa2test"], tmp_path)[0]] == ["t"]
    assert available_datasets(tmp_path) == ["one"]
    assert available_datasets(tmp_path, include_holdout=True) == [
        "cwsa2test", "one", "streamstest6"]
    assert holdouts_in(load_segments(["one", "streamstest6"], tmp_path)[0]) == ["streamstest6"]


# ----------------------------------------------------------------------------- provenance


def test_class_map_and_keep_rename_and_filter_cached_boxes():
    from wakesurf_fall_detection.evalkit.cache import cached_classes, parse_class_map, parse_keep

    frames = ((((1.0, 2.0, 3.0, 4.0, 0.9, "rider"), (5.0, 6.0, 7.0, 8.0, 0.8, "board"),
                (1.0, 1.0, 2.0, 2.0, 0.7, "buoy")),))
    cmap = parse_class_map('{"rider": "person", "board": "surfboard"}')
    assert [d.cls for d in detections_at(frames, 0, 0.25)] == ["rider", "board", "buoy"]
    assert [d.cls for d in detections_at(frames, 0, 0.25, cmap)] == ["person", "surfboard", "buoy"]
    keep = parse_keep("person, surfboard")
    assert [d.cls for d in detections_at(frames, 0, 0.25, cmap, keep)] == ["person", "surfboard"]
    assert cached_classes(frames, cmap) == {"person", "surfboard", "buoy"}
    assert parse_class_map(None) is None and parse_keep("") is None
    with pytest.raises(ValueError):
        parse_class_map('["rider"]')


def test_git_record_identifies_uncommitted_code(tmp_path):
    # Regression: the record was HEAD plus a dirty flag that ignored untracked
    # files, so runs on two versions of an untracked module looked identical.
    import shutil
    import subprocess

    fp = source_fingerprint()
    assert len(fp["src_sha256"]) == 64 and fp["src_files"] > 10
    assert source_fingerprint() == fp  # stable while the code is unchanged
    if shutil.which("git") is None:
        pytest.skip("git not installed")
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid",
           "PATH": __import__("os").environ["PATH"]}
    git = lambda *a: subprocess.run(["git", *a], cwd=tmp_path, check=True,  # noqa: E731
                                    capture_output=True, env=env)
    git("init", "-q")
    (tmp_path / "README").write_text("x")
    git("add", "README")
    git("commit", "-q", "-m", "init")
    clean = git_revision(tmp_path)
    assert clean["dirty"] is False and clean["untracked_src"] == 0 and clean["rev"]
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "new_machine.py").write_text("x = 1\n")
    (tmp_path / "notes.txt").write_text("not code")
    dirty = git_revision(tmp_path)
    assert dirty["dirty"] is True and dirty["untracked_src"] == 1
    assert dirty["src_sha256"] == fp["src_sha256"]


def test_labels_readme_states_the_corrected_eligible_count():
    from wakesurf_fall_detection.evalkit.datasets import repo_root

    text = (repo_root() / "data" / "labels" / "eval" / "README.md").read_text()
    assert "from 723 eligible" in text and "753" not in text
    sel = (repo_root() / "runs" / "scratch_backup_2026-11-17" / "probes" / "cwsa_heldout" / "out"
           / "selection.json")
    if sel.exists():
        assert json.loads(sel.read_text())["n_eligible"] == 723
