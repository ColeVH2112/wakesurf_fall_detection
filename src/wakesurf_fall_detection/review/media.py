"""Make every source video playable in Chrome and Safari.

Browsers reliably decode H.264 (8-bit 4:2:0), VP9 and AV1 in mp4/webm. Anything
else gets a whole-video H.264 proxy under the site's media/ folder. A whole-video
proxy keeps absolute frame numbers identical to the detection cache.

The player maps a frame index to a media time as start + frame / fps, so it needs a
constant frame rate. A variable-frame-rate source (common on phones) also gets a proxy,
re-timed to one output frame per decoded frame at a constant rate.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

FFPROBE = "/opt/homebrew/bin/ffprobe"
FFMPEG = "/opt/homebrew/bin/ffmpeg"
PLAYABLE_CODECS = {"h264", "vp9", "av1"}
PLAYABLE_PIX = {"yuv420p", "yuvj420p", None}
# A frame interval more than this fraction of a nominal frame off 1/fps means variable timing.
VFR_TOLERANCE = 0.25
VFR_SCAN_S = 30


def _tool(path: str, name: str) -> str | None:
    return path if Path(path).exists() else shutil.which(name)


def probe(path: Path) -> dict | None:
    """Codec, container, size, fps, start time and frame timing of the first video stream."""
    exe = _tool(FFPROBE, "ffprobe")
    if exe is None or not path.exists():
        return None
    cmd = [
        exe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,pix_fmt,width,height,avg_frame_rate,r_frame_rate,start_time,"
        "nb_frames,duration:format=format_name,duration",
        "-of",
        "json",
        str(path),
    ]
    try:
        out = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    except (subprocess.CalledProcessError, json.JSONDecodeError):
        return None
    st = (out.get("streams") or [{}])[0]
    fmt = out.get("format") or {}
    rates = {k: _rate(st.get(k)) for k in ("avg_frame_rate", "r_frame_rate")}
    rate = rates["avg_frame_rate"] or rates["r_frame_rate"]
    fps = float(rate) if rate else None
    duration = _float(st.get("duration")) or _float(fmt.get("duration"))
    n = _float(st.get("nb_frames"))
    vfr = False
    if rates["avg_frame_rate"] and rates["r_frame_rate"]:
        a, r = rates["avg_frame_rate"], rates["r_frame_rate"]
        vfr = abs(a - r) / a > Fraction(1, 1000)
    if not vfr and fps:
        vfr = _irregular_timing(exe, path, fps)
    return {
        "codec": st.get("codec_name"),
        "pix_fmt": st.get("pix_fmt"),
        "width": st.get("width"),
        "height": st.get("height"),
        "fps": fps,
        "rate": str(rate) if rate else None,
        "vfr": vfr,
        "frames": int(n) if n else None,
        "duration": duration,
        "start_time": float(st.get("start_time") or 0.0),
        "container": fmt.get("format_name", ""),
    }


def _rate(v: str | None) -> Fraction | None:
    try:
        fr = Fraction(v or "0/0")
    except (ValueError, ZeroDivisionError):
        return None
    return fr if fr > 0 else None


def _float(v) -> float | None:
    try:
        return float(v) if v not in (None, "N/A") else None
    except (TypeError, ValueError):
        return None


def _irregular_timing(exe: str, path: Path, fps: float) -> bool:
    """True when frame intervals in the first VFR_SCAN_S seconds stray from 1/fps.

    ffprobe can report equal nominal and average rates for a file whose frames are not
    evenly spaced, so read the packet timestamps (no decoding, ~30 ms).
    """
    cmd = [
        exe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-read_intervals",
        f"%+{VFR_SCAN_S}",
        "-show_entries",
        "packet=pts_time",
        "-of",
        "csv=p=0",
        str(path),
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    except subprocess.CalledProcessError:
        return False
    pts = sorted(x for x in (_float(v.strip().rstrip(",")) for v in out.split()) if x is not None)
    if len(pts) < 3:
        return False
    step = 1.0 / fps
    return any(abs((b - a) - step) > VFR_TOLERANCE * step for a, b in zip(pts, pts[1:]))


def count_frames(path: Path) -> int | None:
    """Exact number of video frames, read from the packets (no decoding)."""
    exe = _tool(FFPROBE, "ffprobe")
    if exe is None or not path.exists():
        return None
    cmd = [
        exe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_packets",
        "-show_entries",
        "stream=nb_read_packets",
        "-of",
        "csv=p=0",
        str(path),
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        return int(out.strip().split(",")[0]) or None
    except (subprocess.CalledProcessError, ValueError, IndexError):
        return None


def is_playable(info: dict, suffix: str) -> bool:
    """H.264/VP9/AV1 in 8-bit 4:2:0 inside a real mp4 or webm at a constant frame rate.

    mkv and mov get a proxy, and so does variable frame rate: the player's frame <-> time
    mapping would drift from the decode-order frame index the detection cache uses.
    """
    if info.get("vfr"):
        return False
    cont = info.get("container", "")
    codec = info.get("codec")
    if suffix in (".mp4", ".m4v"):
        container_ok = "mp4" in cont
    elif suffix == ".webm":
        container_ok = "webm" in cont and codec != "h264"
    else:
        container_ok = False
    return codec in PLAYABLE_CODECS and info.get("pix_fmt") in PLAYABLE_PIX and container_ok


def make_proxy(src: Path, dst: Path, rate: str | None = None) -> bool:
    """Whole-video H.264 proxy, faststart, one output frame per decoded frame.

    With `rate` (e.g. "30000/1001") frame N is re-timed to N / rate from zero, which turns
    a variable-frame-rate source into a constant one without dropping or duplicating
    frames, so frame indices still match the detection cache.
    """
    exe = _tool(FFMPEG, "ffmpeg")
    if exe is None:
        return False
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part.mp4")
    cmd = [
        exe,
        "-y",
        "-v",
        "error",
        "-i",
        str(src),
        "-map",
        "0:v:0",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        # Timestamps are already exactly N / rate, so cfr neither drops nor duplicates.
        *(["-vf", f"setpts=N/(({rate})*TB)", "-r", rate, "-fps_mode", "cfr"] if rate else []),
        *([] if rate else ["-fps_mode", "passthrough"]),
        "-movflags",
        "+faststart",
        "-an",
        str(tmp),
    ]
    try:
        subprocess.run(cmd, capture_output=True, check=True)
    except subprocess.CalledProcessError:
        tmp.unlink(missing_ok=True)
        return False
    tmp.replace(dst)
    return True


def site_video(src: Path, site: Path, proxy_name: str) -> tuple[str | None, dict | None, str]:
    """(URL relative to the site, probe info, note) for one source video."""
    if not src.exists():
        return None, None, f"video not found: {src}"
    info = probe(src)
    if info is None:
        return os.path.relpath(src, site), None, "ffprobe unavailable, linked the original"
    if is_playable(info, src.suffix.lower()):
        return os.path.relpath(src, site), info, ""
    dst = site / "media" / f"{proxy_name}.mp4"
    if make_proxy(src, dst, rate=info.get("rate")):
        # Describe the file the browser plays: the proxy starts at 0 even when the source
        # had a start offset, and its timing is constant.
        pinfo = probe(dst) or {**info, "start_time": 0.0, "vfr": False}
        why = f"{info['codec']}, variable frame rate" if info.get("vfr") else info["codec"]
        return os.path.relpath(dst, site), pinfo, f"H.264 proxy made from {why}"
    return os.path.relpath(src, site), info, f"proxy failed, {info['codec']} may not play"
