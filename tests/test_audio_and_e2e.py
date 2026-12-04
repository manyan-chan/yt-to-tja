"""End-to-end integration tests: synthetic percussive audio -> 44.1kHz stereo audio.ogg -> librosa -> chart.tja + zip + CLI."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

from main import main as cli_main
from yt_to_tja.config import ChartConfig
from yt_to_tja.generator import validate_tja
from yt_to_tja.pipeline import run_pipeline
from yt_to_tja.utils import probe_audio_file
from yt_to_tja.visualizer import render_tja_visual_preview


def _synthesize_taiko_test_wav(
    wav_path: Path,
    bpm: float = 120.0,
    lead_silence_sec: float = 1.25,
    num_measures: int = 10,
    sr: int = 48000,  # Intentionally 48kHz mono to verify FFmpeg resamples strictly to 44.1kHz stereo OGG
) -> None:
    """Create a realistic royalty-free percussive rhythm WAV with known BPM, lead silence, kicks, snares, and a roll."""
    beat_dur = 60.0 / bpm
    measure_dur = 4.0 * beat_dur
    total_dur = lead_silence_sec + num_measures * measure_dur + 0.5
    n_samples = int(round(total_dur * sr))
    y = np.zeros(n_samples, dtype=np.float32)

    rng = np.random.default_rng(42)

    def add_kick(t_sec: float, amp: float = 0.85) -> None:
        start = int(round(t_sec * sr))
        dur_s = int(0.11 * sr)
        end = min(n_samples, start + dur_s)
        if start >= n_samples:
            return
        t = np.arange(end - start, dtype=np.float32) / sr
        # Pitch-dropping 130Hz -> 55Hz Taiko Don punch
        freq = 55.0 + 85.0 * np.exp(-t * 32.0)
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        env = np.exp(-t * 28.0)
        y[start:end] += amp * env * np.sin(phase)

    def add_rim_ka(t_sec: float, amp: float = 0.72) -> None:
        start = int(round(t_sec * sr))
        dur_s = int(0.065 * sr)
        end = min(n_samples, start + dur_s)
        if start >= n_samples:
            return
        t = np.arange(end - start, dtype=np.float32) / sr
        # Crisp high-frequency rim/ka click + filtered bright burst (3.5kHz - 6kHz)
        env = np.exp(-t * 55.0)
        tone = 0.6 * np.sin(2.0 * np.pi * 3600.0 * t) + 0.4 * np.sin(2.0 * np.pi * 5200.0 * t)
        noise = rng.normal(0.0, 0.35, size=len(t)).astype(np.float32)
        y[start:end] += amp * env * (tone + noise)

    def add_sustained_roll(t_start: float, t_len: float, amp: float = 0.82) -> None:
        start = int(round(t_start * sr))
        end = min(n_samples, start + int(round(t_len * sr)))
        if start >= n_samples:
            return
        t = np.arange(end - start, dtype=np.float32) / sr
        # Continuous loud buzzing chord/drumroll sustain
        sig = (
            0.55 * np.sin(2.0 * np.pi * 220.0 * t)
            + 0.35 * np.sin(2.0 * np.pi * 440.0 * t)
            + 0.25 * rng.normal(0.0, 0.3, size=len(t)).astype(np.float32)
        )
        y[start:end] += amp * sig

    for m in range(num_measures):
        m_start = lead_silence_sec + m * measure_dur
        is_chorus = 4 <= m <= 7
        if m == 8:
            add_sustained_roll(m_start, 3.0 * beat_dur, amp=0.92)
            continue

        # Beat 1: Don (extra loud in chorus)
        add_kick(m_start + 0.0 * beat_dur, amp=0.95 if is_chorus else 0.72)
        # Beat 2: Ka
        add_rim_ka(m_start + 1.0 * beat_dur, amp=0.80 if is_chorus else 0.60)
        # Beat 3: Don
        add_kick(m_start + 2.0 * beat_dur, amp=0.85 if is_chorus else 0.68)
        # Beat 4: Ka
        add_rim_ka(m_start + 3.0 * beat_dur, amp=0.80 if is_chorus else 0.60)

        if is_chorus:
            # Energetic 8th and 16th-note chorus fills
            add_kick(m_start + 0.5 * beat_dur, amp=0.70)
            add_rim_ka(m_start + 1.5 * beat_dur, amp=0.68)
            add_kick(m_start + 2.25 * beat_dur, amp=0.68)
            add_kick(m_start + 2.5 * beat_dur, amp=0.72)
            add_rim_ka(m_start + 3.5 * beat_dur, amp=0.70)

    # Normalize gently to prevent clipping
    peak = float(np.max(np.abs(y)))
    if peak > 0.95:
        y = y * (0.95 / peak)

    sf.write(str(wav_path), y, sr, subtype="PCM_16")


def test_end_to_end_pipeline_audio_format_timing_and_tja(tmp_path: Path):
    src_wav = tmp_path / "synthetic_taiko_120bpm.wav"
    _synthesize_taiko_test_wav(src_wav, bpm=120.0, lead_silence_sec=1.25, num_measures=10, sr=48000)

    out_base = tmp_path / "out"
    config = ChartConfig(
        difficulties=["Easy", "Normal", "Hard", "Oni"],
        chart_style="Arcade Fun",
        stem_mode="fast",
        enable_gogo_time=True,
        sensitivity=0.55,
        big_note_sensitivity=0.60,
        drumroll_sensitivity=0.65,
    )

    result = run_pipeline(
        input_audio=src_wav,
        output_base_dir=out_base,
        config=config,
        title_override="E2E Taiko Test!",
        artist_override="YT-to-TJA Test Suite",
        create_zip=True,
    )

    # 1. Verify audio.ogg is strictly 44100 Hz stereo Ogg Vorbis via ffprobe
    assert result.audio_path.exists()
    assert result.audio_path.name == "audio.ogg"
    audio_info = probe_audio_file(result.audio_path)
    assert audio_info["codec_name"] == "vorbis"
    assert audio_info["sample_rate"] == 44100
    assert audio_info["channels"] == 2
    assert audio_info["duration"] > 15.0

    # 2. Verify tempo detection locked onto 120 BPM (or double/half harmonic within 2 BPM)
    detected_bpm = result.analysis.bpm
    assert (
        abs(detected_bpm - 120.0) <= 2.0
        or abs(detected_bpm - 240.0) <= 3.0
    ), f"Expected ~120 BPM, got {detected_bpm}"

    # 3. Verify negative OFFSET accurately aligns with the 1.25s lead-in without drift
    assert result.analysis.offset_sec < 0.0, f"Expected negative OFFSET, got {result.analysis.offset_sec}"
    # First beat should be close to 1.25s (within ~1 beat tolerance depending on onset attack)
    assert abs(result.analysis.first_beat_sec - 1.25) <= 0.15, (
        f"Expected first beat near 1.25s, got {result.analysis.first_beat_sec}s"
    )
    assert f"OFFSET:{result.analysis.offset_sec:.3f}" in result.tja_content

    # 4. Verify chart.tja exists and passes strict OpenTaiko/TJAPlayer3 validation
    assert result.tja_path.exists()
    assert result.tja_path.name == "chart.tja"
    assert validate_tja(result.tja_content) == []

    # 5. Verify both Don & Ka notes were detected across courses
    oni = [s for s in result.course_stats if s.course == "Oni"][0]
    assert oni.total_notes >= 12
    assert (oni.don + oni.big_don) > 0
    assert (oni.ka + oni.big_ka) > 0

    # 6. Verify .zip archive contains audio.ogg and chart.tja inside the song folder
    assert result.zip_path is not None and result.zip_path.exists()
    with zipfile.ZipFile(result.zip_path, "r") as zf:
        archived = set(zf.namelist())
    folder_name = result.output_dir.name
    assert f"{folder_name}/audio.ogg" in archived
    assert f"{folder_name}/chart.tja" in archived

    # 7. Verify SVG visual preview renders cleanly
    preview_html = render_tja_visual_preview(result.tja_content, course="Oni")
    assert "<svg" in preview_html and "</svg>" in preview_html


def test_cli_entrypoint_end_to_end(tmp_path: Path):
    src_wav = tmp_path / "cli_clip.wav"
    _synthesize_taiko_test_wav(src_wav, bpm=120.0, lead_silence_sec=1.0, num_measures=8, sr=44100)
    out_dir = tmp_path / "cli_out"

    exit_code = cli_main(
        [
            "--input",
            str(src_wav),
            "--output-dir",
            str(out_dir),
            "--title",
            "CLI Verification Song",
            "--artist",
            "CLI Tester",
            "--difficulties",
            "Easy",
            "Oni",
            "--style",
            "Arcade Fun",
            "--stem-mode",
            "fast",
        ]
    )
    assert exit_code == 0
    song_dir = out_dir / "CLI Verification Song"
    assert (song_dir / "audio.ogg").exists()
    assert (song_dir / "chart.tja").exists()
    assert (out_dir / "CLI Verification Song.zip").exists()
    assert validate_tja((song_dir / "chart.tja").read_text(encoding="utf-8")) == []
