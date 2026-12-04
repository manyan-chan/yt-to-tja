"""Step 1: YouTube audio extraction (via yt-dlp) and strict 44.1kHz stereo Ogg Vorbis conversion (via ffmpeg)."""

from __future__ import annotations

import subprocess
import tempfile
import urllib.request
from pathlib import Path
from typing import Callable, Optional, Tuple

import yt_dlp

from yt_to_tja.config import SongMetadata
from yt_to_tja.utils import check_ffmpeg, sanitize_filename

TARGET_SAMPLE_RATE = 44100
TARGET_CHANNELS = 2
AUDIO_FILENAME = "audio.ogg"


ProgressCallback = Callable[[float, str], None]


def convert_to_taiko_ogg(source_audio: Path, destination_ogg: Path) -> Path:
    """Convert any audio file strictly to 44100 Hz stereo Ogg Vorbis (.ogg).

    Uses FFmpeg with libvorbis directly via subprocess to guarantee exact format
    compatibility with OpenTaiko and TJAPlayer3.
    """
    ffmpeg_bin = check_ffmpeg()
    source_audio = Path(source_audio)
    destination_ogg = Path(destination_ogg)

    if not source_audio.exists():
        raise FileNotFoundError(f"Source audio file not found: {source_audio}")

    destination_ogg.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(source_audio),
        "-vn",  # strip any video/cover streams
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-ac",
        str(TARGET_CHANNELS),
        "-c:a",
        "libvorbis",
        "-q:a",
        "6",
        str(destination_ogg),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        stderr_tail = (proc.stderr or "").strip()[-800:]
        raise RuntimeError(
            f"FFmpeg failed to convert {source_audio.name} to 44100Hz stereo Ogg Vorbis:\n{stderr_tail}"
        )

    if not destination_ogg.exists() or destination_ogg.stat().st_size == 0:
        raise RuntimeError(f"FFmpeg produced an empty output file: {destination_ogg}")

    return destination_ogg


def _download_thumbnail(thumbnail_url: str, output_dir: Path) -> Optional[Path]:
    """Best-effort download of the video thumbnail for UI preview / jacket reference."""
    if not thumbnail_url:
        return None
    try:
        ext = ".jpg"
        lower_url = thumbnail_url.lower().split("?")[0]
        if lower_url.endswith(".png"):
            ext = ".png"
        elif lower_url.endswith(".webp"):
            ext = ".webp"
        thumb_path = output_dir / f"thumbnail{ext}"
        req = urllib.request.Request(
            thumbnail_url,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            thumb_path.write_bytes(resp.read())
        return thumb_path
    except Exception:
        return None


def download_youtube_audio(
    url: str,
    output_base_dir: Path,
    title_override: Optional[str] = None,
    artist_override: Optional[str] = None,
    cookies_file: Optional[Path] = None,
    cookies_from_browser: Optional[str] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> Tuple[SongMetadata, Path, Path]:
    """Download best-quality audio & metadata from YouTube and convert to audio.ogg.

    Returns:
        (metadata, song_folder_path, audio_ogg_path)
    """
    check_ffmpeg()
    output_base_dir = Path(output_base_dir)
    output_base_dir.mkdir(parents=True, exist_ok=True)

    if not url or not url.strip():
        raise ValueError("A YouTube URL must be provided.")
    url = url.strip()

    if progress_callback:
        progress_callback(0.05, "Fetching YouTube metadata and downloading best audio...")

    with tempfile.TemporaryDirectory(prefix="yt_to_tja_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        out_template = str(tmp_dir / "source.%(ext)s")

        def _yt_progress_hook(d: dict) -> None:
            if not progress_callback:
                return
            status = d.get("status")
            if status == "downloading":
                total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                downloaded = d.get("downloaded_bytes") or 0
                frac = (downloaded / total) if total else 0.0
                progress_callback(0.05 + 0.30 * min(max(frac, 0.0), 1.0), "Downloading YouTube audio...")
            elif status == "finished":
                progress_callback(0.35, "Download finished. Converting to 44.1kHz stereo Ogg Vorbis...")

        import shutil

        js_runtimes = {}
        for rt in ("deno", "node", "bun", "quickjs"):
            rt_path = shutil.which(rt)
            if rt_path:
                js_runtimes[rt] = {"path": rt_path}

        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": out_template,
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "progress_hooks": [_yt_progress_hook],
        }
        if js_runtimes:
            ydl_opts["js_runtimes"] = js_runtimes
        if cookies_file:
            ydl_opts["cookiefile"] = str(cookies_file)
        if cookies_from_browser:
            ydl_opts["cookiesfrombrowser"] = (cookies_from_browser,)

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                if info is None:
                    raise RuntimeError("yt-dlp returned no information for the provided URL.")
                # Handle playlist/entries fallback if extract_info returned a wrapper
                if "entries" in info and info["entries"]:
                    info = info["entries"][0]
                downloaded_path = Path(ydl.prepare_filename(info))
        except Exception as exc:
            msg = str(exc)
            hint = ""
            if "403" in msg or "Sign in" in msg:
                hint = (
                    "\nHint: YouTube blocked the media download with HTTP 403 (common from cloud/datacenter IPs "
                    "or unauthenticated sessions). Try passing --cookies-from-browser chrome (or --cookies cookies.txt), "
                    "or use --input / the 'Local Audio File' tab with a downloaded audio file."
                )
            raise RuntimeError(f"Failed to download audio from YouTube URL '{url}': {exc}{hint}") from exc

        if not downloaded_path.exists():
            # Fallback: find any downloaded file in tmp_dir
            candidates = [p for p in tmp_dir.iterdir() if p.is_file()]
            if not candidates:
                raise RuntimeError("yt-dlp did not produce an audio file.")
            downloaded_path = candidates[0]

        raw_title = title_override or info.get("track") or info.get("title") or "Untitled Song"
        raw_artist = (
            artist_override
            or info.get("artist")
            or info.get("creator")
            or info.get("uploader")
            or info.get("channel")
            or "Unknown Artist"
        )
        thumbnail_url = info.get("thumbnail")
        duration_sec = float(info.get("duration") or 0.0)

        folder_name = sanitize_filename(raw_title)
        song_dir = output_base_dir / folder_name
        song_dir.mkdir(parents=True, exist_ok=True)

        audio_ogg_path = song_dir / AUDIO_FILENAME
        if progress_callback:
            progress_callback(0.40, "Converting audio to 44100 Hz stereo Ogg Vorbis...")
        convert_to_taiko_ogg(downloaded_path, audio_ogg_path)

        thumb_path = _download_thumbnail(thumbnail_url, song_dir) if thumbnail_url else None

        metadata = SongMetadata(
            title=str(raw_title).strip(),
            artist=str(raw_artist).strip(),
            source_url=url,
            thumbnail_url=thumbnail_url,
            thumbnail_path=thumb_path,
            duration_sec=duration_sec,
        )
        return metadata, song_dir, audio_ogg_path


def prepare_local_audio(
    input_audio_path: Path,
    output_base_dir: Path,
    title_override: Optional[str] = None,
    artist_override: Optional[str] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> Tuple[SongMetadata, Path, Path]:
    """Prepare a local audio file (WAV/MP3/OGG/FLAC/M4A) into a Taiko song folder with audio.ogg."""
    check_ffmpeg()
    input_audio_path = Path(input_audio_path)
    if not input_audio_path.exists():
        raise FileNotFoundError(f"Input audio file not found: {input_audio_path}")

    output_base_dir = Path(output_base_dir)
    output_base_dir.mkdir(parents=True, exist_ok=True)

    raw_title = title_override or input_audio_path.stem
    raw_artist = artist_override or "Local Audio"
    folder_name = sanitize_filename(raw_title)
    song_dir = output_base_dir / folder_name
    song_dir.mkdir(parents=True, exist_ok=True)

    audio_ogg_path = song_dir / AUDIO_FILENAME
    if progress_callback:
        progress_callback(0.25, "Converting local audio to 44100 Hz stereo Ogg Vorbis...")
    convert_to_taiko_ogg(input_audio_path, audio_ogg_path)

    metadata = SongMetadata(
        title=str(raw_title).strip(),
        artist=str(raw_artist).strip(),
        source_url=str(input_audio_path),
    )
    return metadata, song_dir, audio_ogg_path
