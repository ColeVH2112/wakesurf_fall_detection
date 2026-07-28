"""Driver-facing alert sinks.

The alert IS the product, so it must fire on whatever the pipeline runs on —
not just a Mac. Sinks are tiny, non-blocking, and selected by config:

    alerts:
      sound: true          # false -> no sink at all
      sink: auto           # auto | afplay | aplay | command | console | none
      command: null        # shell command for sink=command (e.g. a GPIO buzzer
                           # script or an NMEA/CAN send); runs detached per alert

`auto` picks the best available option for the platform: afplay on macOS,
aplay/paplay on Linux if present, otherwise a terminal bell — which is at
least *something* on a headless board, and loudly visible in logs.
"""

from __future__ import annotations

import shlex
import shutil
import subprocess
import sys
from pathlib import Path

MAC_ALERT_SOUND = "/System/Library/Sounds/Sosumi.aiff"


def _spawn(cmd: list[str]) -> None:
    try:
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass


class NullSink:
    def fire(self, meta: dict) -> None:
        pass


class ConsoleSink:
    """Terminal bell + line — the lowest common denominator."""

    def fire(self, meta: dict) -> None:
        print("\a*** RIDER DOWN ***")


class SoundCommandSink:
    """Plays a sound via an external player (afplay/aplay/paplay), detached."""

    def __init__(self, argv: list[str]):
        self.argv = argv

    def fire(self, meta: dict) -> None:
        _spawn(self.argv)


class CommandSink:
    """Runs an arbitrary configured command per alert (buzzer, GPIO, NMEA...)."""

    def __init__(self, command: str):
        self.argv = shlex.split(command)

    def fire(self, meta: dict) -> None:
        _spawn(self.argv)


class CompositeSink:
    def __init__(self, sinks: list):
        self.sinks = sinks

    def fire(self, meta: dict) -> None:
        for sink in self.sinks:
            sink.fire(meta)


def _auto_sink():
    if sys.platform == "darwin" and Path(MAC_ALERT_SOUND).exists():
        return SoundCommandSink(["afplay", MAC_ALERT_SOUND])
    for player in ("paplay", "aplay"):
        exe = shutil.which(player)
        if exe:
            # Any distro-standard bell-ish sample; fall back to console if the
            # canonical freedesktop sample is missing.
            sample = "/usr/share/sounds/freedesktop/stereo/complete.oga"
            if player == "aplay":
                sample = "/usr/share/sounds/alsa/Front_Center.wav"
            if Path(sample).exists():
                return SoundCommandSink([exe, sample])
    return ConsoleSink()


def make_alert_sink(cfg: dict):
    """Build the configured alert sink; always returns something fire()-able."""
    if not cfg.get("sound", True):
        return NullSink()
    kind = cfg.get("sink", "auto")
    command = cfg.get("command")

    sinks: list = []
    if kind == "none":
        return NullSink()
    elif kind == "auto":
        sinks.append(_auto_sink())
    elif kind == "afplay":
        sinks.append(SoundCommandSink(["afplay", MAC_ALERT_SOUND]))
    elif kind == "aplay":
        sinks.append(SoundCommandSink(["aplay", "/usr/share/sounds/alsa/Front_Center.wav"]))
    elif kind == "console":
        sinks.append(ConsoleSink())
    elif kind == "command":
        if not command:
            raise ValueError(
                "alerts.sink is 'command' but alerts.command is empty — the alert "
                "would silently never fire"
            )
    else:
        raise ValueError(f"unknown alerts.sink: {kind!r}")

    if command:
        sinks.append(CommandSink(command))
    if not sinks:
        return NullSink()
    return sinks[0] if len(sinks) == 1 else CompositeSink(sinks)
