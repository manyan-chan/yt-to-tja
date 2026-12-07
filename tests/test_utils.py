"""Unit tests for yt_to_tja.utils (offset math, filename sanitization, FFmpeg check, zip packaging)."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from yt_to_tja.utils import (
    DependencyError,
    calculate_tja_offset,
    check_ffmpeg,
    format_tja_offset,
    install_song_folder,
    sanitize_filename,
    zip_song_folder,
)


def test_offset_sign_convention():
    """Verify TJA OFFSET is negative when first beat occurs after 0.0s."""
    assert calculate_tja_offset(1.25) == -1.25
    assert format_tja_offset(calculate_tja_offset(1.25)) == "-1.250"

    assert calculate_tja_offset(0.0) == 0.0
    assert format_tja_offset(calculate_tja_offset(0.0)) == "0.000"

    # Positive adjustment shifts chart later -> OFFSET becomes more negative
    assert calculate_tja_offset(1.25, offset_adjust_sec=0.05) == -1.3
    assert format_tja_offset(calculate_tja_offset(1.25, offset_adjust_sec=0.05)) == "-1.300"

    # Negative adjustment shifts chart earlier -> OFFSET becomes less negative
    assert calculate_tja_offset(1.25, offset_adjust_sec=-0.25) == -1.0
    assert format_tja_offset(calculate_tja_offset(1.25, offset_adjust_sec=-0.25)) == "-1.000"


def test_sanitize_filename():
    assert sanitize_filename('Bad Apple!! [HD] / Feat: "Nomico"?') == "Bad Apple!! [HD] Feat Nomico"
    assert sanitize_filename("   ...   ") == "untitled_song"
    assert sanitize_filename("") == "untitled_song"
    long_name = "A" * 120
    assert len(sanitize_filename(long_name, max_length=50)) == 50


def test_check_ffmpeg_present():
    ffmpeg_path = check_ffmpeg(require_ffprobe=True)
    assert ffmpeg_path and Path(ffmpeg_path).exists()


def test_check_ffmpeg_missing_error(monkeypatch):
    monkeypatch.delenv("FFMPEG_PATH", raising=False)
    monkeypatch.setattr("shutil.which", lambda _: None)
    monkeypatch.setattr("yt_to_tja.utils._windows_ffmpeg_candidate_dirs", lambda: [])
    with pytest.raises(DependencyError) as exc_info:
        check_ffmpeg()
    assert "FFmpeg was not found in your system PATH" in str(exc_info.value)


def test_discover_ffmpeg_binary_ignores_bogus_ffmpeg_path_file(tmp_path: Path, monkeypatch):
    from yt_to_tja.utils import _discover_ffmpeg_binary

    bogus = tmp_path / "readme.txt"
    bogus.write_text("not an ffmpeg executable", encoding="utf-8")

    monkeypatch.setenv("FFMPEG_PATH", str(bogus))
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr("shutil.which", lambda _: None)

    assert _discover_ffmpeg_binary("ffmpeg", extra_dirs=[]) is None
    assert _discover_ffmpeg_binary("ffprobe", extra_dirs=[]) is None


def test_zip_song_folder(tmp_path: Path):
    song_dir = tmp_path / "Senbonzakura"
    song_dir.mkdir()
    (song_dir / "audio.ogg").write_bytes(b"OggS_fake_audio")
    (song_dir / "chart.tja").write_text("TITLE:Test\n", encoding="utf-8")

    zip_path = zip_song_folder(song_dir)
    assert zip_path.exists()
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
    assert "Senbonzakura/audio.ogg" in names
    assert "Senbonzakura/chart.tja" in names


def test_install_song_folder(tmp_path: Path):
    src_root = tmp_path / "out"
    song_dir = src_root / "My Song"
    song_dir.mkdir(parents=True)
    (song_dir / "audio.ogg").write_bytes(b"OggS_fake_audio")
    (song_dir / "chart.tja").write_text("TITLE:My Song\n", encoding="utf-8")

    opentaiko_dir = tmp_path / "OpenTaiko Hub" / "Songs" / "11 My Songs"
    installed = install_song_folder(song_dir, opentaiko_dir)
    assert installed == opentaiko_dir / "My Song"
    assert (installed / "audio.ogg").read_bytes() == b"OggS_fake_audio"
    assert (installed / "chart.tja").read_text(encoding="utf-8") == "TITLE:My Song\n"
