"""Unit tests for .tja syntax strictness, spectral heuristics, and Arcade Fun chart generation."""

from __future__ import annotations

from typing import List

import pytest

from yt_to_tja.config import AnalysisResult, ChartConfig, GridStepFeature, SongMetadata
from yt_to_tja.generator import VALID_NOTE_CHARS, generate_tja, validate_tja
from yt_to_tja.utils import calculate_tja_offset


def _make_synthetic_analysis(
    num_measures: int = 12,
    bpm: float = 140.0,
    first_beat_sec: float = 1.25,
) -> AnalysisResult:
    """Build a rich synthetic 16th-note feature grid with kicks, snares, loud accents, and a sustained roll."""
    subdivisions = 16
    beat_dur = 60.0 / bpm
    step_dur = beat_dur / 4.0
    steps: List[GridStepFeature] = []
    measure_energies: List[float] = []

    for m in range(num_measures):
        is_chorus = 4 <= m <= 7
        is_roll_measure = m == 9
        energy = 0.92 if is_chorus else (0.85 if is_roll_measure else 0.45)
        measure_energies.append(energy)

        for s in range(subdivisions):
            idx = m * subdivisions + s
            t = first_beat_sec + idx * step_dur

            if is_roll_measure and 0 <= s <= 10:
                # Sustained high-energy drumroll region
                steps.append(
                    GridStepFeature(
                        measure_index=m,
                        step_index=s,
                        time_sec=round(t, 4),
                        onset_strength=0.4,
                        is_onset_peak=False,
                        rms=0.95,
                        spectral_centroid=1400.0,
                        spectral_bandwidth=1200.0,
                        high_low_ratio=0.3,
                    )
                )
                continue

            # Musical pattern: quarter kicks (Don), backbeat snares (Ka), 8th/16th fills in chorus
            if s == 0:
                # Downbeat strong Don; extra loud accent at chorus start & measure 2
                loud = (m in (2, 4, 6))
                steps.append(
                    GridStepFeature(
                        measure_index=m,
                        step_index=s,
                        time_sec=round(t, 4),
                        onset_strength=9.5 if loud else 5.5,
                        is_onset_peak=True,
                        rms=0.92 if loud else 0.62,
                        spectral_centroid=450.0,
                        spectral_bandwidth=600.0,
                        high_low_ratio=0.05,
                    )
                )
            elif s in (4, 12):
                # Backbeat crisp Ka
                steps.append(
                    GridStepFeature(
                        measure_index=m,
                        step_index=s,
                        time_sec=round(t, 4),
                        onset_strength=6.2 if is_chorus else 4.8,
                        is_onset_peak=True,
                        rms=0.68 if is_chorus else 0.50,
                        spectral_centroid=4200.0,
                        spectral_bandwidth=2900.0,
                        high_low_ratio=2.8,
                    )
                )
            elif s == 8:
                # Beat 3 Don
                steps.append(
                    GridStepFeature(
                        measure_index=m,
                        step_index=s,
                        time_sec=round(t, 4),
                        onset_strength=5.2,
                        is_onset_peak=True,
                        rms=0.58,
                        spectral_centroid=520.0,
                        spectral_bandwidth=650.0,
                        high_low_ratio=0.08,
                    )
                )
            elif is_chorus and s in (2, 6, 9, 10, 14):
                # Chorus 8th/16th burst notes (mix of Don and Ka)
                is_hi = s in (6, 10, 14)
                steps.append(
                    GridStepFeature(
                        measure_index=m,
                        step_index=s,
                        time_sec=round(t, 4),
                        onset_strength=4.6,
                        is_onset_peak=True,
                        rms=0.55,
                        spectral_centroid=3800.0 if is_hi else 550.0,
                        spectral_bandwidth=2600.0 if is_hi else 700.0,
                        high_low_ratio=2.2 if is_hi else 0.09,
                    )
                )
            else:
                steps.append(
                    GridStepFeature(
                        measure_index=m,
                        step_index=s,
                        time_sec=round(t, 4),
                        onset_strength=0.2,
                        is_onset_peak=False,
                        rms=0.08,
                        spectral_centroid=1200.0,
                        spectral_bandwidth=1100.0,
                        high_low_ratio=0.2,
                    )
                )

    duration = first_beat_sec + num_measures * 4.0 * beat_dur
    return AnalysisResult(
        bpm=bpm,
        first_beat_sec=first_beat_sec,
        offset_sec=calculate_tja_offset(first_beat_sec),
        demo_start_sec=round(first_beat_sec + 4 * 4.0 * beat_dur, 2),
        duration_sec=round(duration, 3),
        sample_rate=44100,
        num_measures=num_measures,
        subdivisions_per_measure=subdivisions,
        steps=steps,
        measure_energies=measure_energies,
        gogo_ranges=[(4, 7)],
        median_centroid=1500.0,
        median_bandwidth=1400.0,
    )


def test_generated_tja_strict_syntax_all_difficulties():
    metadata = SongMetadata(title="Synthetic Taiko Anthem", artist="Test Composer")
    analysis = _make_synthetic_analysis(num_measures=12, bpm=140.0, first_beat_sec=1.25)
    config = ChartConfig(
        difficulties=["Easy", "Normal", "Hard", "Oni"],
        chart_style="Arcade Fun",
        enable_gogo_time=True,
        sensitivity=0.55,
        big_note_sensitivity=0.65,
        drumroll_sensitivity=0.65,
    )

    tja_text, stats = generate_tja(metadata, analysis, config)

    # 1. Strict syntax validator passes with zero errors
    errors = validate_tja(tja_text)
    assert errors == [], f"Unexpected TJA validation errors: {errors}"

    # 2. Verify essential headers and exact negative OFFSET sign
    assert "TITLE:Synthetic Taiko Anthem" in tja_text
    assert "SUBTITLE:--Test Composer" in tja_text
    assert "BPM:140.00" in tja_text
    assert "WAVE:audio.ogg" in tja_text
    assert "OFFSET:-1.250" in tja_text
    assert "DEMOSTART:" in tja_text
    assert "COURSE:Oni" in tja_text
    assert "LEVEL:7" in tja_text
    assert "#GOGOSTART" in tja_text
    assert "#GOGOEND" in tja_text

    # 3. Verify every measure line inside #START..#END ends with ',' and has 16 valid chars
    in_chart = False
    measure_lines = []
    for raw in tja_text.splitlines():
        line = raw.strip()
        if line == "#START":
            in_chart = True
            continue
        if line == "#END":
            in_chart = False
            continue
        if in_chart and line and not line.startswith("#"):
            assert line.endswith(","), f"Measure missing comma: {line}"
            body = line[:-1]
            assert len(body) == 16, f"Expected 16th-note subdivision length 16, got {len(body)}: {line}"
            assert set(body).issubset(VALID_NOTE_CHARS)
            measure_lines.append(body)

    assert len(measure_lines) > 0

    # 4. Verify all 4 courses were generated with sensible progression and note variety
    assert [s.course for s in stats] == ["Easy", "Normal", "Hard", "Oni"]
    oni = stats[-1]
    easy = stats[0]
    assert oni.total_notes >= easy.total_notes
    assert oni.don + oni.big_don > 0, "Expected Don notes from low-frequency kicks"
    assert oni.ka + oni.big_ka > 0, "Expected Ka notes from high-frequency snares"
    assert oni.big_don + oni.big_ka > 0, "Expected Big note peak accents"
    assert oni.drumrolls > 0, "Expected at least one drumroll from sustained high-energy section"
    assert oni.gogo_measures == 4


@pytest.mark.parametrize("style", ["Arcade Fun", "Stream Heavy", "Strict Spectral"])
def test_all_chart_styles_produce_valid_tja(style: str):
    metadata = SongMetadata(title=f"Style Test {style}", artist="Tester")
    analysis = _make_synthetic_analysis(num_measures=10, bpm=150.0, first_beat_sec=0.75)
    config = ChartConfig(difficulties=["Easy", "Normal", "Hard", "Oni"], chart_style=style)
    tja_text, stats = generate_tja(metadata, analysis, config)
    assert validate_tja(tja_text) == []
    assert "OFFSET:-0.750" in tja_text
    assert len(stats) == 4


def test_validator_rejects_broken_tja_cases():
    base = (
        "TITLE:Broken\n"
        "SUBTITLE:--Test\n"
        "BPM:120.00\n"
        "WAVE:audio.ogg\n"
        "OFFSET:-1.000\n"
        "DEMOSTART:0.00\n"
        "COURSE:Oni\n"
        "LEVEL:7\n"
        "#START\n"
    )

    # Missing trailing comma
    errs = validate_tja(base + "1000200010002000\n#END\n")
    assert any("comma" in e.lower() for e in errs)

    # Invalid note character '9' / 'X'
    errs = validate_tja(base + "1000X00010002000,\n#END\n")
    assert any("invalid note character" in e.lower() for e in errs)

    # Non-musical subdivision length (15 chars)
    errs = validate_tja(base + "100020001000200,\n#END\n")
    assert any("subdivision" in e.lower() for e in errs)

    # Unclosed drumroll (5 without 8)
    errs = validate_tja(base + "5000000000000000,\n#END\n")
    assert any("unclosed drumroll" in e.lower() for e in errs)

    # Note inside active drumroll
    errs = validate_tja(base + "5000100080000000,\n#END\n")
    assert any("inside an active drumroll" in e.lower() for e in errs)

    # Unclosed #GOGOSTART
    errs = validate_tja(base + "#GOGOSTART\n1000200010002000,\n#END\n")
    assert any("unclosed '#gogostart'" in e.lower() for e in errs)

    # Missing #END
    errs = validate_tja(base + "1000200010002000,\n")
    assert any("#END" in e for e in errs)
