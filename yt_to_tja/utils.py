"""Utility helpers: FFmpeg verification, filename sanitization, offset math, and zip packaging."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import unicodedata
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


class DependencyError(RuntimeError):
    """Raised when a required external binary (such as ffmpeg) is missing."""


def _prepend_to_path(directory: Path) -> None:
    """Prepend `directory` to `os.environ['PATH']` cleanly without duplicates."""
    dir_str = str(directory)
    current = os.environ.get("PATH", "")
    parts = [p for p in current.split(os.pathsep) if p]
    norm_target = os.path.normcase(os.path.normpath(dir_str))
    existing_norms = {os.path.normcase(os.path.normpath(p)) for p in parts}
    if norm_target not in existing_norms:
        os.environ["PATH"] = dir_str + (os.pathsep + current if current else "")


def _windows_ffmpeg_candidate_dirs() -> List[Path]:
    """Return common Windows FFmpeg install locations in priority order."""
    candidates: List[Path] = [Path(r"C:\Program Files\ShareX")]
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        candidates.append(Path(local_app) / "Microsoft" / "WinGet" / "Links")
        candidates.append(Path(local_app) / "Microsoft" / "WinGet" / "Packages")
    candidates.append(Path(r"C:\ffmpeg\bin"))
    user_prof = os.environ.get("USERPROFILE")
    home_dir = Path(user_prof) if user_prof else Path.home()
    candidates.append(home_dir / "scoop" / "shims")
    candidates.append(Path(r"C:\ProgramData\chocolatey\bin"))
    return candidates


def _find_binary_in_dir(
    directory: Path,
    binary_names: Sequence[str],
    recursive_depth: int = 0,
) -> Optional[Path]:
    """Find the first matching executable file inside `directory` (optionally bounded recursive)."""
    if not directory.exists() or not directory.is_dir():
        return None
    for name in binary_names:
        direct = directory / name
        if direct.is_file():
            return direct
    if recursive_depth <= 0:
        return None
    # Bounded breadth-first scan for WinGet Packages nested `*/ffmpeg-*/bin/ffmpeg.exe`
    frontier: List[Tuple[Path, int]] = [(directory, 0)]
    while frontier:
        cur_dir, depth = frontier.pop(0)
        if depth >= recursive_depth:
            continue
        try:
            entries = sorted(cur_dir.iterdir())
        except OSError:
            continue
        for entry in entries:
            if not entry.is_dir():
                continue
            for name in binary_names:
                cand = entry / name
                if cand.is_file():
                    return cand
            if depth + 1 < recursive_depth:
                frontier.append((entry, depth + 1))
    return None


def _discover_ffmpeg_binary(
    binary_stem: str = "ffmpeg",
    extra_dirs: Optional[Sequence[Path]] = None,
) -> Optional[Path]:
    """Probe FFMPEG_PATH, PATH, and common Windows install directories for ffmpeg/ffprobe."""
    names: Tuple[str, ...] = (f"{binary_stem}.exe", binary_stem) if os.name == "nt" else (binary_stem, f"{binary_stem}.exe")

    # 1. Explicit FFMPEG_PATH override (file path or directory)
    valid_names_lower = {n.lower() for n in names}
    ffmpeg_names_lower = {"ffmpeg.exe", "ffmpeg"}
    env_override = (os.environ.get("FFMPEG_PATH") or "").strip().strip('"')
    if env_override:
        p = Path(env_override)
        if p.is_file():
            is_exec_ok = (os.name == "nt") or os.access(p, os.X_OK)
            if binary_stem == "ffmpeg":
                if p.name.lower() in valid_names_lower and is_exec_ok:
                    _prepend_to_path(p.parent)
                    return p
            elif p.name.lower() in ffmpeg_names_lower or p.name.lower() in valid_names_lower:
                sib = p if (p.name.lower() in valid_names_lower and is_exec_ok) else _find_binary_in_dir(p.parent, names, recursive_depth=0)
                if sib and ((os.name == "nt") or os.access(sib, os.X_OK)):
                    _prepend_to_path(sib.parent)
                    return sib
        elif p.is_dir():
            found = _find_binary_in_dir(p, names, recursive_depth=1)
            if found and ((os.name == "nt") or os.access(found, os.X_OK)):
                _prepend_to_path(found.parent)
                return found

    # 2. Existing system PATH
    which_hit = shutil.which(binary_stem)
    if which_hit:
        return Path(which_hit)

    # 3. Fallback search directories (Windows common install roots + any caller-supplied dirs)
    search_dirs: List[Path] = list(extra_dirs) if extra_dirs is not None else _windows_ffmpeg_candidate_dirs()
    for d in search_dirs:
        is_winget_pkg = d.name.lower() == "packages" and "winget" in str(d).lower()
        found = _find_binary_in_dir(d, names, recursive_depth=3 if is_winget_pkg else 0)
        if found:
            _prepend_to_path(found.parent)
            return found

    return None


def check_ffmpeg(require_ffprobe: bool = False) -> str:
    """Verify that ffmpeg is available via FFMPEG_PATH, PATH, or common install directories.

    When discovered outside PATH, prepends its directory to `os.environ['PATH']` cleanly
    so subprocesses (`ffmpeg`, `ffprobe`, `yt-dlp`) find it automatically.
    Returns the resolved path to ffmpeg, or raises DependencyError with clear instructions.
    """
    ffmpeg_found = _discover_ffmpeg_binary("ffmpeg")
    if not ffmpeg_found:
        raise DependencyError(
            "FFmpeg was not found in your system PATH, FFMPEG_PATH, or standard install directories. "
            "YT-to-TJA requires FFmpeg to convert audio to 44100 Hz stereo Ogg Vorbis (.ogg).\n"
            "Install it via:\n"
            "  - Ubuntu/Debian: sudo apt-get install ffmpeg\n"
            "  - macOS:         brew install ffmpeg\n"
            "  - Windows:       winget install Gyan.FFmpeg (or set FFMPEG_PATH to your ffmpeg.exe)"
        )
    if require_ffprobe:
        ffprobe_found = _discover_ffmpeg_binary("ffprobe")
        if not ffprobe_found:
            # Also check immediately next to the discovered ffmpeg binary
            sib_probe = _find_binary_in_dir(
                ffmpeg_found.parent,
                ("ffprobe.exe", "ffprobe") if os.name == "nt" else ("ffprobe", "ffprobe.exe"),
            )
            if sib_probe:
                _prepend_to_path(sib_probe.parent)
            else:
                raise DependencyError(
                    "ffprobe was not found in your system PATH or alongside FFmpeg. "
                    "Please reinstall FFmpeg and ensure both ffmpeg and ffprobe are available."
                )
    return str(ffmpeg_found)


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
