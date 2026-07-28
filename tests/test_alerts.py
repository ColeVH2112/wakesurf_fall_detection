"""Alert-sink tests — the alert must exist on every platform (fault C4)."""

import time

import pytest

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


def test_auto_always_returns_a_fireable_sink():
    sink = make_alert_sink({})
    sink.fire({})  # must not raise on any platform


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
