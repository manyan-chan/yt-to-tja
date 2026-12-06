"""Utility helpers: FFmpeg verification, filename sanitization, offset math, and zip packaging."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import unicodedata
import zipfile
from pathlib import Path
from typing import Dict, Any


class DependencyError(RuntimeError):
    """Raised when a required external binary (such as ffmpeg) is missing."""


def check_ffmpeg(require_ffprobe: bool = False) -> str:
    """Verify that ffmpeg is available in the system PATH.

    Returns the resolved path to ffmpeg, or raises DependencyError with clear
    installation instructions if missing.
    """
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        raise DependencyError(
            "FFmpeg was not found in your system PATH. YT-to-TJA requires FFmpeg to "
            "convert audio to 44100 Hz stereo Ogg Vorbis (.ogg).\n"
            "Install it via:\n"
            "  - Ubuntu/Debian: sudo apt-get install ffmpeg\n"
            "  - macOS:         brew install ffmpeg\n"
            "  - Windows:       winget install Gyan.FFmpeg (then restart your terminal)"
        )
    if require_ffprobe and not shutil.which("ffprobe"):
        raise DependencyError(
            "ffprobe was not found in your system PATH (normally bundled with FFmpeg). "
            "Please reinstall FFmpeg and ensure both ffmpeg and ffprobe are on PATH."
        )
    return ffmpeg_path


def sanitize_filename(name: str, max_length: int = 80, fallback: str = "untitled_song") -> str:
    """Convert an arbitrary song title into a clean, cross-platform folder name."""
    if not name:
        return fallback
    normalized = unicodedata.normalize("NFKC", name).strip()
    # Replace characters illegal on Windows/macOS/Linux filesystems
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", normalized)
    # Collapse consecutive whitespace/underscores
    cleaned = re.sub(r"[\s_]+", " ", cleaned).strip(" ._-")
    if not cleaned:
        return fallback
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip(" ._-")
    return cleaned or fallback


def sanitize_tja_header_value(value: str) -> str:
    """Strip newlines and control characters from a TJA header field."""
    if not value:
        return ""
    return re.sub(r"[\r\n\x00-\x1f]+", " ", value).strip()


def calculate_tja_offset(first_beat_sec: float, offset_adjust_sec: float = 0.0) -> float:
    """Calculate the TJA OFFSET value in seconds.

    In OpenTaiko / TJAPlayer3:
      OFFSET is negative when the first musical beat occurs AFTER audio time 0.0.
      Example: first beat at 1.25s -> OFFSET:-1.250
      A positive offset_adjust_sec shifts the chart later (making OFFSET more negative).
    """
    effective_first_beat = first_beat_sec + offset_adjust_sec
    offset = -effective_first_beat
    # Avoid "-0.000" formatting quirks
    if abs(offset) < 1e-6:
        return 0.0
    return round(offset, 3)


def format_tja_offset(offset_sec: float) -> str:
    """Format TJA offset to 3 decimal places without negative zero."""
    if abs(offset_sec) < 1e-6:
        return "0.000"
    return f"{offset_sec:.3f}"


def probe_audio_file(audio_path: Path) -> Dict[str, Any]:
    """Inspect an audio file with ffprobe and return basic stream metadata."""
    check_ffmpeg(require_ffprobe=True)
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_name,sample_rate,channels,duration:format=format_name,duration",
        "-of",
        "json",
        str(audio_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    payload = json.loads(result.stdout)
    streams = payload.get("streams") or []
    stream = streams[0] if streams else {}
    fmt = payload.get("format") or {}
    duration_raw = stream.get("duration") or fmt.get("duration") or 0.0
    return {
        "codec_name": stream.get("codec_name", ""),
        "sample_rate": int(stream.get("sample_rate", 0) or 0),
        "channels": int(stream.get("channels", 0) or 0),
        "format_name": fmt.get("format_name", ""),
        "duration": float(duration_raw),
    }


def zip_song_folder(song_dir: Path, zip_path: Path | None = None) -> Path:
    """Create a .zip archive containing the song folder (ready to drop into OpenTaiko/Songs)."""
    song_dir = Path(song_dir).resolve()
    if zip_path is None:
        zip_path = song_dir.parent / f"{song_dir.name}.zip"
    zip_path = Path(zip_path).resolve()
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(song_dir.rglob("*")):
            if file_path.is_file():
                arcname = Path(song_dir.name) / file_path.relative_to(song_dir)
                zf.write(file_path, arcname.as_posix())
    return zip_path


def install_song_folder(song_dir: Path, target_parent_dir: Path) -> Path:
    """Copy a generated song folder into an OpenTaiko Songs directory (e.g. '11 My Songs')."""
    song_dir = Path(song_dir).resolve()
    target_parent_dir = Path(target_parent_dir)
    if not song_dir.is_dir():
        raise FileNotFoundError(f"Generated song folder not found: {song_dir}")

    target_parent_dir.mkdir(parents=True, exist_ok=True)
    dest_dir = target_parent_dir / song_dir.name
    shutil.copytree(song_dir, dest_dir, dirs_exist_ok=True)
    return dest_dir
