"""Driver-facing alert sinks.

The alert IS the product, so it must fire on whatever the pipeline runs on —
not just a Mac. Sinks are tiny, non-blocking, and selected by config:

    alerts:
      sound: true          # false -> no sink at all
      sink: auto           # auto | afplay | aplay | command | console | none
      command: null        # shell command (e.g. a GPIO buzzer script or an NMEA/CAN
                           # send); runs detached per alert, with ALERT_KIND set to
                           # rider_down or camera_lost
      early_warning: false # true -> a softer, different cue when a fall is first
                           # SUSPECTED, ahead of the full rider_down alarm

`auto` picks the best available option for the platform: afplay on macOS,
aplay/paplay on Linux if present, otherwise a terminal bell — which is at
least *something* on a headless board, and loudly visible in logs. A sound or
command that cannot be run falls back to that bell and says so.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

MAC_ALERT_SOUND = "/System/Library/Sounds/Sosumi.aiff"
# The camera is lost: nobody is watching the rider.
MAC_LOST_SOUND = "/System/Library/Sounds/Basso.aiff"
LINUX_LOST_SAMPLE = "/usr/share/sounds/freedesktop/stereo/dialog-error.oga"
# Early warning: short and quiet, and clearly not the alarm.
MAC_EARLY_SOUND = "/System/Library/Sounds/Tink.aiff"
LINUX_EARLY_SAMPLES = (
    "/usr/share/sounds/freedesktop/stereo/message.oga",
    "/usr/share/sounds/freedesktop/stereo/dialog-information.oga",
)


RIDER_DOWN, CAMERA_LOST, FALL_SUSPECTED = "rider_down", "camera_lost", "fall_suspected"
HANGS_S = 10.0  # an alert program that runs longer than this is reported, and left running
MAX_RUNNING = 5  # alert programs of one sink at a time: one that hangs must not pile up


def say(text: str) -> None:
    """Print at once. A terminal or pipe that is gone must not end the watch."""
    try:
        print(text, flush=True)
    except (OSError, ValueError):
        pass


class NullSink:
    def fire(self, meta: dict) -> None:
        pass


class ConsoleSink:
    """Terminal bell + line — the lowest common denominator."""

    def __init__(self, kind: str = RIDER_DOWN):
        self.kind = kind

    def fire(self, meta: dict) -> None:
        say(f"\a*** {self.kind.replace('_', ' ').upper()} ***")


class EarlyWarningConsoleSink:
    """Console line for a suspected fall. No terminal bell: the bell belongs to
    the real alarm, and the two must stay distinguishable."""

    def fire(self, meta: dict) -> None:
        say("~ fall suspected ~ watch the rider")


class _ProgramSink:
    """Runs a program per alert, detached. It may be the only alarm there is, so
    one that does not start, fails or hangs is reported with the terminal bell."""

    def __init__(self, name: str, args: str | list[str], kind: str):
        self.name, self.args, self.kind = name, args, kind
        self._running: list[subprocess.Popen] = []

    def fire(self, meta: dict) -> None:
        self._running = [p for p in self._running if p.poll() is None]
        if len(self._running) >= MAX_RUNNING:
            self._report(f"is still busy with the last {MAX_RUNNING} alerts")
            return
        try:
            proc = subprocess.Popen(
                self.args, shell=isinstance(self.args, str), env={**os.environ, "ALERT_KIND": self.kind},
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )
            self._running.append(proc)
            threading.Thread(target=self._watch, args=(proc,), daemon=True).start()
        except (OSError, RuntimeError) as e:  # no such program, or no process or thread left
            self._report(f"did not run: {e}")

    def _watch(self, proc: subprocess.Popen) -> None:
        try:
            err = proc.communicate(timeout=HANGS_S)[1]
        except subprocess.TimeoutExpired:  # hangs, or a long siren: no second alarm line
            bell = "" if self.kind == FALL_SUSPECTED else "\a"
            say(f"{bell}WARNING: {self.name} is still running after {HANGS_S:.0f} s")
            err = proc.communicate()[1]
        if proc.returncode:
            self._report(f"failed ({proc.returncode}): {err.decode(errors='replace').strip()[-300:]}")

    def _report(self, problem: str) -> None:
        if self.kind != FALL_SUSPECTED:  # the bell belongs to the alarms
            ConsoleSink(self.kind).fire({})
        say(f"WARNING: {self.name} {problem}")


class SoundCommandSink(_ProgramSink):
    """Plays a sound via an external player (afplay/aplay/paplay)."""

    def __init__(self, argv: list[str], kind: str = RIDER_DOWN):
        super().__init__("the alert sound", argv, kind)


class CommandSink(_ProgramSink):
    """Runs the configured shell command (buzzer, GPIO, NMEA...)."""

    def __init__(self, command: str, kind: str = RIDER_DOWN):
        super().__init__("alerts.command", command, kind)


class CompositeSink:
    def __init__(self, sinks: list):
        self.sinks = sinks

    def fire(self, meta: dict) -> None:
        for sink in self.sinks:
            sink.fire(meta)


def _check_command(command: str) -> None:
    """Say at startup, and not at the first fall, that a program does not exist."""
    program = command.split()[0]
    found = subprocess.run(["sh", "-c", 'command -v -- "$1"', "sh", os.path.expanduser(program)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if found.returncode and "=" not in program:
        print(f"WARNING: alerts.command: {program!r} not found, so this alarm will not work")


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
        _check_command(command)
        sinks.append(CommandSink(command))
    if not sinks:
        return NullSink()
    return sinks[0] if len(sinks) == 1 else CompositeSink(sinks)


def make_camera_lost_sink(cfg: dict):
    """Sink for a live run in which nobody is watching the rider.

    Another sound than the alarm where the platform has one, the configured
    alerts.command, and a console line with the bell. Silent when alarms are off."""
    kind = cfg.get("sink", "auto")
    if not cfg.get("sound", True) or kind == "none":
        return NullSink()
    sinks: list = []
    if kind in ("auto", "afplay") and sys.platform == "darwin" and Path(MAC_LOST_SOUND).exists():
        sinks.append(SoundCommandSink(["afplay", MAC_LOST_SOUND], CAMERA_LOST))
    elif kind == "auto" and shutil.which("paplay") and Path(LINUX_LOST_SAMPLE).exists():
        sinks.append(SoundCommandSink([shutil.which("paplay"), LINUX_LOST_SAMPLE], CAMERA_LOST))
    if cfg.get("command"):
        sinks.append(CommandSink(cfg["command"], CAMERA_LOST))
    sinks.append(ConsoleSink(CAMERA_LOST))  # last: a terminal that hangs must not hold up the sound
    return sinks[0] if len(sinks) == 1 else CompositeSink(sinks)


def _early_sound_sink(kind: str):
    """The platform's soft cue, or None when there is no suitable player/sample."""
    if kind in ("auto", "afplay") and sys.platform == "darwin" and Path(MAC_EARLY_SOUND).exists():
        # Half volume on top of a short sample: it should not be mistaken for the alarm.
        return SoundCommandSink(["afplay", "-v", "0.5", MAC_EARLY_SOUND], FALL_SUSPECTED)
    if kind == "auto":
        exe = shutil.which("paplay")
        if exe:
            for sample in LINUX_EARLY_SAMPLES:
                if Path(sample).exists():
                    return SoundCommandSink([exe, sample], FALL_SUSPECTED)
    return None


def make_early_warning_sink(cfg: dict):
    """Sink for the early-warning tier (fired on fall_suspected).

    Off unless alerts.early_warning is true, and silent whenever the alarm
    itself is disabled (sound: false or sink: none). It gives a console line
    plus, where the platform has one, a softer sound than the alarm. A
    configured alerts.command (buzzer) is NOT run: it belongs to the alarm.
    """
    if not cfg.get("early_warning", False):
        return NullSink()
    if not cfg.get("sound", True):
        return NullSink()
    kind = cfg.get("sink", "auto")
    if kind == "none":
        return NullSink()
    sinks: list = [EarlyWarningConsoleSink()]
    if kind not in ("console", "command"):
        sound = _early_sound_sink(kind)
        if sound is not None:
            sinks.append(sound)
    return sinks[0] if len(sinks) == 1 else CompositeSink(sinks)
