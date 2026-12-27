"""Alert-sink tests — the alert must exist on every platform (fault C4)."""

import subprocess
import time

import pytest

from wakesurf_fall_detection import alerts
from wakesurf_fall_detection.alerts import (
    CommandSink,
    CompositeSink,
    ConsoleSink,
    NullSink,
    make_alert_sink,
)


def test_sound_disabled_yields_null_sink():
    assert isinstance(make_alert_sink({"sound": False}), NullSink)


def test_sink_none_yields_null_sink():
    assert isinstance(make_alert_sink({"sink": "none"}), NullSink)


def test_auto_always_returns_a_fireable_sink(monkeypatch):
    started, popen = [], subprocess.Popen
    # The player starts, and what it plays is nothing: no real alarm while the tests run.
    monkeypatch.setattr(alerts.subprocess, "Popen",
                        lambda args, **kw: started.append(args) or popen("true", **{**kw, "shell": True}))
    sink = make_alert_sink({})
    sink.fire({})  # must not raise on any platform
    assert started or isinstance(sink, ConsoleSink)


def test_console_sink_rings_the_bell(capsys):
    make_alert_sink({"sink": "console"}).fire({})
    out = capsys.readouterr().out
    assert "\a" in out and "RIDER DOWN" in out


def test_unknown_sink_kind_raises():
    with pytest.raises(ValueError, match="unknown alerts.sink"):
        make_alert_sink({"sink": "quantum"})


def test_command_sink_without_command_fails_loudly():
    """A configured command sink with no command would silently never alert."""
    with pytest.raises(ValueError, match="alerts.command is empty"):
        make_alert_sink({"sink": "command"})


def test_command_sink_runs_configured_command(tmp_path):
    marker = tmp_path / "fired"
    sink = make_alert_sink({"sink": "command", "command": f"touch {marker}"})
    assert isinstance(sink, CommandSink)
    sink.fire({})
    for _ in range(40):  # detached process; poll briefly
        if marker.exists():
            break
        time.sleep(0.05)
    assert marker.exists()


def test_extra_command_composes_with_primary_sink(tmp_path):
    marker = tmp_path / "fired"
    sink = make_alert_sink({"sink": "console", "command": f"touch {marker}"})
    assert isinstance(sink, CompositeSink)
    sink.fire({})
    for _ in range(40):
        if marker.exists():
            break
        time.sleep(0.05)
    assert marker.exists()


def test_console_sink_is_default_fallback_shape():
    # ConsoleSink is the lowest common denominator; ensure direct use works.
    ConsoleSink().fire({"reason": "test"})


def test_early_warning_off_by_default():
    from wakesurf_fall_detection.alerts import make_early_warning_sink

    assert isinstance(make_early_warning_sink({}), NullSink)
    assert isinstance(make_early_warning_sink({"sink": "console"}), NullSink)


def test_early_warning_silent_when_alarm_disabled():
    from wakesurf_fall_detection.alerts import make_early_warning_sink

    assert isinstance(make_early_warning_sink({"early_warning": True, "sound": False}), NullSink)
    assert isinstance(make_early_warning_sink({"early_warning": True, "sink": "none"}), NullSink)


def test_early_warning_console_line_has_no_bell(capsys):
    from wakesurf_fall_detection.alerts import make_early_warning_sink

    make_early_warning_sink({"early_warning": True, "sink": "console"}).fire({})
    out = capsys.readouterr().out
    assert "fall suspected" in out and "\a" not in out and "RIDER DOWN" not in out


def test_early_warning_never_runs_the_alarm_command(tmp_path):
    """The configured command is the alarm (a buzzer): a suspicion must not run it."""
    from wakesurf_fall_detection.alerts import make_early_warning_sink

    marker = tmp_path / "fired"
    sink = make_early_warning_sink(
        {"early_warning": True, "sink": "command", "command": f"touch {marker}"}
    )
    sink.fire({})
    time.sleep(0.3)
    assert not marker.exists()


def test_early_warning_auto_uses_a_different_sound_than_the_alarm(monkeypatch):
    import wakesurf_fall_detection.alerts as alerts

    monkeypatch.setattr(alerts.sys, "platform", "darwin")
    monkeypatch.setattr(alerts.Path, "exists", lambda self: True)
    early = alerts.make_early_warning_sink({"early_warning": True})
    alarm = alerts.make_alert_sink({})
    assert isinstance(early, CompositeSink)
    sound = [s for s in early.sinks if isinstance(s, alerts.SoundCommandSink)][0]
    assert sound.args[-1] != alarm.args[-1]


def wait_for(check, seconds=3.0):
    end = time.monotonic() + seconds
    while not check() and time.monotonic() < end:
        time.sleep(0.02)
    return check()


def test_command_runs_in_a_shell_and_knows_which_alert_it_is(tmp_path):
    from wakesurf_fall_detection.alerts import make_camera_lost_sink

    out = tmp_path / "log"
    cfg = {"sink": "command", "command": f"true && echo $ALERT_KIND >> {out}"}
    make_alert_sink(cfg).fire({})
    assert wait_for(lambda: out.exists() and out.read_text() == "rider_down\n")
    make_camera_lost_sink(cfg).fire({})
    assert wait_for(lambda: out.read_text() == "rider_down\ncamera_lost\n")


def test_a_command_that_fails_rings_the_bell_instead(capsys):
    make_alert_sink({"sink": "command", "command": "echo no buzzer >&2; exit 3"}).fire({})
    seen = []
    assert wait_for(lambda: "alerts.command failed" in "".join(seen + [seen.append(capsys.readouterr().out) or ""]))
    text = "".join(seen)
    assert "\a*** RIDER DOWN ***" in text and "(3): no buzzer" in text


@pytest.mark.parametrize("command, warns", [
    ("no-such-buzzer --on", True), ("cd /tmp && true", False), ("PIN=4 true", False), ("touch x", False),
])
def test_a_command_that_does_not_exist_is_reported_at_startup(capsys, command, warns):
    make_alert_sink({"sink": "command", "command": command})
    assert ("not found" in capsys.readouterr().out) == warns


def test_a_sound_that_cannot_play_rings_the_bell(capsys):
    from wakesurf_fall_detection.alerts import SoundCommandSink

    SoundCommandSink(["no-such-player", "x.wav"]).fire({})
    out = capsys.readouterr().out
    assert "\a*** RIDER DOWN ***" in out and "the alert sound did not run" in out


def test_a_player_that_starts_and_fails_rings_the_bell(capsys):
    from wakesurf_fall_detection.alerts import SoundCommandSink

    # No sound device, and an error message that is not UTF-8.
    SoundCommandSink(["sh", "-c", "printf 'no device \\377' >&2; exit 1"]).fire({})
    seen = []
    assert wait_for(lambda: "the alert sound failed" in "".join(seen + [seen.append(capsys.readouterr().out) or ""]))
    text = "".join(seen)
    assert "\a*** RIDER DOWN ***" in text and "(1): no device" in text


def test_a_command_that_hangs_is_reported(capsys, monkeypatch):
    monkeypatch.setattr(alerts, "HANGS_S", 0.2)
    make_alert_sink({"sink": "command", "command": "sleep 0.6"}).fire({})
    seen = []
    assert wait_for(lambda: "is still running" in "".join(seen + [seen.append(capsys.readouterr().out) or ""]))
    # With the bell, in case it is the only alarm. It may also be a long siren, so no second alarm line.
    assert "\aWARNING" in "".join(seen) and "".join(seen).count("RIDER DOWN") == 0


def test_an_early_warning_that_cannot_play_does_not_ring_the_bell(capsys, monkeypatch):
    monkeypatch.setattr(alerts.sys, "platform", "darwin")
    monkeypatch.setattr(alerts.Path, "exists", lambda self: True)
    early = [s for s in alerts.make_early_warning_sink({"early_warning": True}).sinks if hasattr(s, "args")][0]
    early.args = ["no-such-player"]
    early.fire({})
    out = capsys.readouterr().out
    assert "WARNING: the alert sound did not run" in out and "\a" not in out and "RIDER DOWN" not in out


def test_a_command_that_hangs_does_not_pile_up(capsys, tmp_path):
    end = tmp_path / "end"
    sink = make_alert_sink({"sink": "command", "command": f"while [ ! -e {end} ]; do sleep 0.02; done"})
    try:
        for _ in range(alerts.MAX_RUNNING):
            sink.fire({})
        assert capsys.readouterr().out == ""
        sink.fire({})
        sink.fire({})
        out = capsys.readouterr().out
        assert out.count("\a*** RIDER DOWN ***") == 2 and "still busy" in out
        assert len(sink._running) == alerts.MAX_RUNNING
    finally:
        end.touch()


def test_an_alarm_without_a_terminal_does_not_end_the_run(monkeypatch):
    class Gone:
        def write(self, text):
            raise BrokenPipeError

        def flush(self):
            raise BrokenPipeError

    monkeypatch.setattr("sys.stdout", Gone())
    ConsoleSink().fire({})
    make_alert_sink({"sink": "command", "command": "true"}).fire({})


def test_camera_lost_sink_follows_the_alarm_switches(capsys):
    from wakesurf_fall_detection.alerts import make_camera_lost_sink

    assert isinstance(make_camera_lost_sink({"sound": False}), NullSink)
    assert isinstance(make_camera_lost_sink({"sink": "none", "command": "true"}), NullSink)
    make_camera_lost_sink({"sink": "console"}).fire({})
    assert capsys.readouterr().out == "\a*** CAMERA LOST ***\n"
    # A terminal that hangs must not hold up the sound or the command.
    sinks = make_camera_lost_sink({"sink": "command", "command": "true"}).sinks
    assert [type(s) for s in sinks] == [CommandSink, ConsoleSink]
