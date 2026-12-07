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
    assert any(f"LEVEL:{lv}" in tja_text for lv in range(6, 11))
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

    # Mismatched BALLOON header count vs '7' balloon notes
    errs = validate_tja(base + "7000080000000000,\n#END\n")
    assert any("balloon" in e.lower() for e in errs)


def test_phrase_group_repetition_matches_chorus1_and_chorus2():
    """Measures sharing a phrase_group_id (Chorus 1 & Chorus 2) produce consistent patterns."""
    analysis = _make_synthetic_analysis(num_measures=20, bpm=150.0, first_beat_sec=1.0)
    # Two separate Go-Go choruses (m4..m7 and m12..m15) linked by identical phrase_group_ids
    analysis.gogo_ranges = [(4, 7), (12, 15)]
    group_ids = list(range(20))
    for offset in range(4):
        group_ids[12 + offset] = group_ids[4 + offset]
    analysis.phrase_group_ids = group_ids

    tja_text, _ = generate_tja(
        SongMetadata(title="Chorus Memory Test", artist="Tester"),
        analysis,
        ChartConfig(difficulties=["Oni"], drumroll_sensitivity=0.0),
    )
    assert validate_tja(tja_text) == []

    # Extract Oni measures
    oni_measures = [
        ln.strip()[:-1]
        for ln in tja_text.splitlines()
        if ln.strip().endswith(",")
    ]
    assert len(oni_measures) >= 16
    # Bars 0, 1, 2 of Chorus 2 (m12..m14) should match Chorus 1 (m4..m6) rhythmically!
    for off in (0, 1, 2):
        r1 = [c in "1234" for c in oni_measures[4 + off]]
        r2 = [c in "1234" for c in oni_measures[12 + off]]
        assert r1 == r2, f"Expected Chorus 2 bar {12+off} to match Chorus 1 bar {4+off}: {oni_measures[4+off]} vs {oni_measures[12+off]}"


def test_active_high_rms_chorus_not_overwritten_by_drumrolls():
    """Loud rhythmic choruses with active transient peaks must NOT be wiped by sustained drumrolls."""
    analysis = _make_synthetic_analysis(num_measures=16, bpm=145.0, first_beat_sec=0.5)
    # Make chorus measures 4..7 very loud RMS AND full of crisp rhythmic transients
    for s in analysis.steps:
        if 4 <= s.measure_index <= 7:
            s.rms = 0.98
            if s.step_index % 2 == 0:
                s.is_onset_peak = True
                s.onset_strength = 8.5

    tja_text, _ = generate_tja(
        SongMetadata(title="No Chorus Wipe Test", artist="Tester"),
        analysis,
        ChartConfig(difficulties=["Hard", "Oni"], drumroll_sensitivity=0.8),
    )
    assert validate_tja(tja_text) == []

    # Verify measures 4..6 inside Go-Go Chorus remain playable notes, NOT overwritten by '5'/'6' rolls
    oni_block = tja_text.split("COURSE:Oni", 1)[1]
    oni_measures = [ln.strip()[:-1] for ln in oni_block.splitlines() if ln.strip().endswith(",")]
    for m_idx in (4, 5, 6):
        assert "5" not in oni_measures[m_idx] and "6" not in oni_measures[m_idx], (
            f"Active rhythmic chorus measure {m_idx} was overwritten by a drumroll: {oni_measures[m_idx]}"
        )
        assert sum(1 for c in oni_measures[m_idx] if c in "1234") >= 4


def test_balloon_header_counts_match_exact_balloon_events():
    """BALLOON: header counts must exactly match the number of '7'...'8' pairs in each course."""
    analysis = _make_synthetic_analysis(num_measures=40, bpm=154.0, first_beat_sec=1.0)
    analysis.gogo_ranges = [(8, 15), (24, 31)]
    # Make pre-Go-Go measures 7 & 23 genuine sustained holds/risers (high RMS, low transient peaks)
    for s in analysis.steps:
        if s.measure_index in (7, 23) and 4 <= s.step_index <= 13:
            s.rms = 0.85
            s.is_onset_peak = (s.step_index == 4)
            s.onset_strength = 4.5 if s.step_index == 4 else 0.4
    tja_text, _ = generate_tja(
        SongMetadata(title="Balloon Count Test", artist="Tester"),
        analysis,
        ChartConfig(difficulties=["Easy", "Normal", "Hard", "Oni"], drumroll_sensitivity=0.6),
    )
    assert validate_tja(tja_text) == []

    blocks = tja_text.split("COURSE:")[1:]
    assert len(blocks) == 4
    for block in blocks:
        balloon_line = [ln.strip() for ln in block.splitlines() if ln.strip().startswith("BALLOON:")][0]
        raw_vals = balloon_line.split(":", 1)[1].strip()
        header_counts = [int(x) for x in raw_vals.split(",") if x.strip()] if raw_vals else []
        measures = [ln.strip()[:-1] for ln in block.splitlines() if ln.strip().endswith(",")]
        actual_sevens = sum(m.count("7") for m in measures)
        assert len(header_counts) == actual_sevens, (
            f"BALLOON header has {len(header_counts)} entries ({header_counts}) but chart has {actual_sevens} '7' notes"
        )
        assert actual_sevens >= 1, "Expected at least one pre-Go-Go balloon on a 40-measure song"
        assert all(3 <= c <= 20 for c in header_counts)


def test_pre_gogo_vocal_pickup_not_wiped_by_balloon():
    """Active vocal/transient pickups right before #GOGOSTART must NOT be overwritten by a balloon."""
    analysis = _make_synthetic_analysis(num_measures=24, bpm=160.0, first_beat_sec=1.0)
    analysis.gogo_ranges = [(8, 15)]
    # Fill measure 7 (pre-Go-Go) with rapid vocal pickup transients!
    for s in analysis.steps:
        if s.measure_index == 7 and s.step_index in (4, 6, 8, 10, 12, 14):
            s.rms = 0.82
            s.is_onset_peak = True
            s.onset_strength = 8.0
    tja_text, _ = generate_tja(
        SongMetadata(title="Vocal Pickup Protection", artist="Tester"),
        analysis,
        ChartConfig(difficulties=["Oni"], drumroll_sensitivity=0.7),
    )
    assert validate_tja(tja_text) == []
    oni_measures = [ln.strip()[:-1] for ln in tja_text.splitlines() if ln.strip().endswith(",")]
    assert "7" not in oni_measures[7], f"Active vocal pickup in m7 was wiped by a balloon: {oni_measures[7]}"


def test_gogo_dead_air_does_not_hallucinate_five_note_burst():
    """Templates must NOT hallucinate 5-note bursts on held/dead-air Go-Go bars with zero odd-16th transients."""
    analysis = _make_synthetic_analysis(num_measures=16, bpm=150.0, first_beat_sec=1.0)
    analysis.gogo_ranges = [(4, 11)]
    # Bar 5 (m % 4 == 1 inside Go-Go!) has ONLY Beat 1 and Beat 3 hits — dead air everywhere else
    for s in analysis.steps:
        if s.measure_index == 5:
            if s.step_index in (0, 8):
                s.is_onset_peak = True
                s.onset_strength = 6.0
                s.rms = 0.70
            else:
                s.is_onset_peak = False
                s.onset_strength = 0.0
                s.rms = 0.20
    tja_text, _ = generate_tja(
        SongMetadata(title="No Ghost Burst Test", artist="Tester"),
        analysis,
        ChartConfig(difficulties=["Oni"], drumroll_sensitivity=0.0),
    )
    assert validate_tja(tja_text) == []
    oni_measures = [ln.strip()[:-1] for ln in tja_text.splitlines() if ln.strip().endswith(",")]
    # Should NOT hallucinate a 5-note 16th run on bar 5's empty air!
    assert "11111" not in oni_measures[5].replace("2", "1").replace("3", "1").replace("4", "1")
    assert sum(1 for c in oni_measures[5] if c in "1234") <= 4


def test_padded_measure0_positive_offset_preserves_soft_pickup():
    """Positive OFFSET: (3 beats of pre-audio zeros in Measure 0) must not dilute a soft 1-beat pickup below rms_floor."""
    bpm = 140.0
    beat_dur = 60.0 / bpm
    step_dur = beat_dur / 4.0
    # 3 beats of pre-audio padding before t=0 -> first_beat_sec = -3*beat_dur -> positive OFFSET
    first_beat_sec = round(-3.0 * beat_dur, 4)
    analysis = _make_synthetic_analysis(num_measures=10, bpm=bpm, first_beat_sec=first_beat_sec)

    # Measure 0 steps 0..11 are pre-audio (time_sec < 0 -> zero RMS/onset); steps 12..15 are a soft 1-beat pickup
    for s in analysis.steps:
        if s.measure_index == 0:
            if s.step_index < 12:
                s.time_sec = round(first_beat_sec + s.step_index * step_dur, 4)
                s.rms = 0.0
                s.onset_strength = 0.0
                s.is_onset_peak = False
            else:
                s.time_sec = round((s.step_index - 12) * step_dur, 4)
                # Soft pickup: above rms_floor on its own, but 4/16 dilution would drop it below rms_floor!
                s.rms = 0.16
                s.onset_strength = 4.8 if s.step_index in (12, 14) else 0.3
                s.is_onset_peak = s.step_index in (12, 14)

    tja_text, _ = generate_tja(
        SongMetadata(title="Positive Offset Pickup Test", artist="Tester"),
        analysis,
        ChartConfig(difficulties=["Oni"], drumroll_sensitivity=0.0),
    )
    assert validate_tja(tja_text) == []
    assert "OFFSET:1.286" in tja_text or analysis.offset_sec > 0.0
    oni_measures = [ln.strip()[:-1] for ln in tja_text.splitlines() if ln.strip().endswith(",")]
    # Leading pre-audio steps stay '0', while the soft pickup on beat 4 (steps 12..15) is preserved!
    assert oni_measures[0][:12] == "0" * 12
    assert any(c in "1234" for c in oni_measures[0][12:]), (
        f"Soft pickup in padded Measure 0 was diluted and dropped: {oni_measures[0]}"
    )


def test_quiet_verse_and_loud_chorus_both_preserve_downbeats():
    """Local adaptive normalization places notes in quiet verses AND protects Beat 1 downbeats."""
    analysis = _make_synthetic_analysis(num_measures=16, bpm=136.0, first_beat_sec=0.8)
    analysis.gogo_ranges = [(8, 15)]
    # Make measures 0..7 a quiet acoustic verse (much lower onset & RMS than loud chorus 8..15)
    for m in range(8):
        analysis.measure_energies[m] = 0.22
    for m in range(8, 16):
        analysis.measure_energies[m] = 0.95
    for s in analysis.steps:
        if s.measure_index < 8:
            s.rms *= 0.25
            s.onset_strength *= 0.25

    tja_text, stats = generate_tja(
        SongMetadata(title="Quiet Verse Dynamic Test", artist="Tester"),
        analysis,
        ChartConfig(difficulties=["Easy", "Normal", "Hard", "Oni"], drumroll_sensitivity=0.0),
    )
    assert validate_tja(tja_text) == []

    # Hierarchical monotonicity: Oni >= Hard >= Normal >= Easy
    by_name = {st.course: st for st in stats}
    assert by_name["Oni"].total_notes >= by_name["Hard"].total_notes >= by_name["Normal"].total_notes >= by_name["Easy"].total_notes

    oni_block = tja_text.split("COURSE:Oni", 1)[1]
    oni_measures = [ln.strip()[:-1] for ln in oni_block.splitlines() if ln.strip().endswith(",")]
    quiet_verse_notes = sum(sum(1 for c in m if c in "1234") for m in oni_measures[:8])
    quiet_downbeats = sum(1 for m in oni_measures[:8] if m[0] in "1234")
    assert quiet_verse_notes >= 16, f"Quiet verse was starved of notes ({quiet_verse_notes})"
    assert quiet_downbeats >= 6, f"Quiet verse dropped too many Beat 1 downbeats ({quiet_downbeats}/8)"


def test_triplet_measure_emission_is_valid_tja():
    """Measures detected as 12-step triplets emit valid 12-character TJA lines."""
    analysis = _make_synthetic_analysis(num_measures=8, bpm=130.0, first_beat_sec=0.5)
    analysis.measure_is_triplet = [m == 3 for m in range(8)]
    analysis.triplet_steps = {
        3: [
            GridStepFeature(
                measure_index=3,
                step_index=s,
                time_sec=round(0.5 + 3 * (240.0 / 130.0) + s * (240.0 / 130.0 / 12.0), 4),
                onset_strength=6.0 if s in (0, 2, 3, 6, 8, 9) else 0.5,
                is_onset_peak=s in (0, 2, 3, 6, 8, 9),
                rms=0.65,
                spectral_centroid=2800.0 if s % 3 == 2 else 600.0,
                spectral_bandwidth=1800.0,
                high_low_ratio=1.5 if s % 3 == 2 else 0.1,
            )
            for s in range(12)
        ]
    }

    tja_text, _ = generate_tja(
        SongMetadata(title="Triplet Waltz Test", artist="Tester"),
        analysis,
        ChartConfig(difficulties=["Hard", "Oni"], drumroll_sensitivity=0.0),
    )
    assert validate_tja(tja_text) == []
    oni_block = tja_text.split("COURSE:Oni", 1)[1]
    oni_measures = [ln.strip()[:-1] for ln in oni_block.splitlines() if ln.strip().endswith(",")]
    assert len(oni_measures[3]) == 12, f"Expected 12-step triplet measure at m3, got len={len(oni_measures[3])}"


def test_normal_enforces_eighth_cluster_cap_and_avoids_ping_pong():
    """Normal must cap cross-bar 8th-note chains to <=4 (<=3 in Verse) and avoid long D-K-D-K ping-pong streaks."""
    analysis = _make_synthetic_analysis(num_measures=24, bpm=154.0, first_beat_sec=0.5)
    analysis.gogo_ranges = [(8, 15)]
    # Make every 8th-note slot strong with alternating centroid to aggressively tempt D-K-D-K chains!
    for s in analysis.steps:
        if s.step_index % 2 == 0:
            s.is_onset_peak = True
            s.onset_strength = 8.0
            s.rms = 0.85
            is_ka = (s.step_index // 2) % 2 == 1
            s.spectral_centroid = 3400.0 if is_ka else 500.0
            s.high_low_ratio = 2.0 if is_ka else 0.08
        else:
            s.is_onset_peak = True
            s.onset_strength = 4.5
            s.rms = 0.70

    tja_text, _ = generate_tja(
        SongMetadata(title="Normal Flow Test", artist="Tester"),
        analysis,
        ChartConfig(difficulties=["Normal", "Oni"], drumroll_sensitivity=0.0),
    )
    assert validate_tja(tja_text) == []

    normal_block = tja_text.split("COURSE:Normal", 1)[1].split("COURSE:", 1)[0]
    normal_measures = [ln.strip()[:-1] for ln in normal_block.splitlines() if ln.strip().endswith(",")]
    flat = "".join(normal_measures)

    # 1. Zero odd 16ths on Normal
    assert all(flat[i] == "0" for i in range(1, len(flat), 2)), "Normal placed notes on odd 16th slots"

    # 2. Max consecutive 8th-note chain across bar boundaries <= 4 (preset.max_gogo_cluster_len)
    max_eighth_chain = 0
    cur_chain = 0
    for i in range(0, len(flat), 2):
        if flat[i] in "1234":
            cur_chain += 1
            max_eighth_chain = max(max_eighth_chain, cur_chain)
        else:
            cur_chain = 0
    assert max_eighth_chain <= 4, f"Normal produced an 8th-note chain of length {max_eighth_chain} (> 4)"

    # 3. No long D-K-D-K single-note alternation streaks (>= 6 consecutive switches)
    colors = [("1" if ch in "13" else "2") for ch in flat if ch in "1234"]
    max_alt = 0
    cur_alt = 0
    for i in range(1, len(colors)):
        if colors[i] != colors[i - 1]:
            cur_alt += 1
            max_alt = max(max_alt, cur_alt)
        else:
            cur_alt = 0
    assert max_alt < 6, f"Normal produced {max_alt} consecutive D-K-D-K switches"


def test_easy_caps_monotone_don_runs():
    """Easy must cap monotone Don runs so it never produces 20-30 straight identical notes."""
    analysis = _make_synthetic_analysis(num_measures=32, bpm=150.0, first_beat_sec=0.5)
    # Slightly Don-leaning timbre across all 32 measures (mimics vocal/kick heavy J-Pop tracks)
    for s in analysis.steps:
        if s.step_index % 4 == 0:
            s.is_onset_peak = True
            s.onset_strength = 6.5
            s.rms = 0.72
            s.spectral_centroid = 1400.0 if (s.step_index == 8) else 750.0
            s.high_low_ratio = 0.45 if (s.step_index == 8) else 0.14

    tja_text, _ = generate_tja(
        SongMetadata(title="Easy Monotone Cap Test", artist="Tester"),
        analysis,
        ChartConfig(difficulties=["Easy", "Oni"], drumroll_sensitivity=0.0),
    )
    assert validate_tja(tja_text) == []

    easy_block = tja_text.split("COURSE:Easy", 1)[1].split("COURSE:", 1)[0]
    easy_measures = [ln.strip()[:-1] for ln in easy_block.splitlines() if ln.strip().endswith(",")]
    colors = [("1" if ch in "13" else "2") for ch in "".join(easy_measures) if ch in "1234"]
    assert len(colors) >= 32

    max_mono = 1
    cur_mono = 1
    for i in range(1, len(colors)):
        if colors[i] == colors[i - 1]:
            cur_mono += 1
            max_mono = max(max_mono, cur_mono)
        else:
            cur_mono = 1
    assert max_mono <= 10, f"Easy produced an overly long monotone run of {max_mono} notes"


def test_oni_gogo_unlocks_five_note_bursts_on_active_audio():
    """Oni Go-Go should unlock 5-note alternating-hand bursts when active odd-16th transients are present."""
    analysis = _make_synthetic_analysis(num_measures=20, bpm=154.0, first_beat_sec=0.5)
    analysis.gogo_ranges = [(4, 15)]
    for s in analysis.steps:
        if 4 <= s.measure_index <= 15:
            s.rms = 0.90
            if s.step_index in (0, 1, 2, 3, 4, 6, 8, 9, 10, 11, 12, 14):
                s.is_onset_peak = True
                s.onset_strength = 7.5 if (s.step_index % 2 == 0) else 6.2

    tja_text, _ = generate_tja(
        SongMetadata(title="Oni Five Note Burst Test", artist="Tester"),
        analysis,
        ChartConfig(difficulties=["Oni"], drumroll_sensitivity=0.0),
    )
    assert validate_tja(tja_text) == []
    oni_measures = [ln.strip()[:-1] for ln in tja_text.splitlines() if ln.strip().endswith(",")]
    flat = "".join(oni_measures[4:16])
    # Count contiguous 16th-note runs of length >= 5
    cluster_lens = []
    cur = 0
    for ch in flat:
        if ch in "1234":
            cur += 1
        else:
            if cur >= 2:
                cluster_lens.append(cur)
            cur = 0
    if cur >= 2:
        cluster_lens.append(cur)
    assert any(cl >= 5 for cl in cluster_lens), (
        f"Expected >= 1 five-note (or longer) burst in active Oni Go-Go, got clusters: {cluster_lens}"
    )


def test_phrase_group_blocks_transitive_mega_grouping():
    """Slightly drifting adjacent measures must NOT chain transitively into one mega-group."""
    import numpy as np
    from yt_to_tja.analyzer import _compute_measure_similarities_and_groups

    num_measures = 24
    subdivisions = 16
    steps = []
    # Smoothly drift spectral/onset envelope across bars so adjacent bars look similar,
    # while distant bars are distinct — transitive chaining would falsely merge them all.
    for m in range(num_measures):
        phase = m / float(num_measures)
        for s in range(subdivisions):
            steps.append(
                GridStepFeature(
                    measure_index=m,
                    step_index=s,
                    time_sec=round(m * 1.6 + s * 0.1, 4),
                    onset_strength=5.0 * max(0.0, np.sin(s * 0.5 + phase * 3.0) + 1.0),
                    is_onset_peak=(s % 2 == 0),
                    rms=0.65,
                    spectral_centroid=1000.0 + 400.0 * phase + 150.0 * (s % 4),
                    spectral_bandwidth=1200.0,
                    high_low_ratio=0.4 + 0.3 * phase,
                    vocal_onset=3.0 * max(0.0, np.cos(s * 0.4 + phase * 2.5) + 1.0),
                )
            )

    n_frames = num_measures * 16
    chroma = np.ones((12, n_frames), dtype=np.float64)
    mfcc = np.ones((13, n_frames), dtype=np.float64)
    measure_active_layers = ["vocals"] * num_measures
    measure_starts = [m * 1.6 for m in range(num_measures)]

    _, _, group_ids, _ = _compute_measure_similarities_and_groups(
        steps=steps,
        chroma=chroma,
        mfcc=mfcc,
        measure_active_layers=measure_active_layers,
        num_measures=num_measures,
        subdivisions=subdivisions,
        measure_starts=measure_starts,
        default_measure_dur=1.6,
        frame_dur=0.1,
    )
    from collections import Counter

    counts = Counter(g for g in group_ids if g >= 0)
    assert not counts or max(counts.values()) <= 4, f"Transitive mega-group detected: {counts}"


def test_normal_avoids_quarter_note_metronome_and_uses_eighth_phrasing():
    """Normal must have <25% pure quarter-note bars, zero >=4-bar quarter runs, and zero >=6-note 8th chains."""
    analysis = _make_synthetic_analysis(num_measures=32, bpm=154.0, first_beat_sec=0.5)
    analysis.gogo_ranges = [(16, 23)]
    # Realistic rhythmic track: strong quarter beats + lively vocal/drum 8th off-beats throughout Verse & Go-Go
    for s in analysis.steps:
        in_gogo = 16 <= s.measure_index <= 23
        if s.step_index in (0, 4, 8, 12):
            s.is_onset_peak = True
            s.onset_strength = 7.5 if in_gogo else 6.2
            s.rms = 0.85 if in_gogo else 0.65
        elif s.step_index in (2, 6, 10, 14):
            # Active 8th-note vocal phrasing in both Verse and Go-Go
            active_offbeat = (s.step_index in (2, 10)) if (s.measure_index % 2 == 0) else (s.step_index in (6, 14))
            s.is_onset_peak = active_offbeat
            s.onset_strength = (6.0 if in_gogo else 4.8) if active_offbeat else 1.2
            s.vocal_onset = 0.75 if active_offbeat else 0.1
            s.rms = 0.78 if in_gogo else 0.58

    tja_text, _ = generate_tja(
        SongMetadata(title="Normal Anti-Metronome Test", artist="Tester"),
        analysis,
        ChartConfig(difficulties=["Normal", "Oni"], drumroll_sensitivity=0.0),
    )
    assert validate_tja(tja_text) == []

    normal_block = tja_text.split("COURSE:Normal", 1)[1].split("COURSE:", 1)[0]
    normal_measures = [ln.strip()[:-1] for ln in normal_block.splitlines() if ln.strip().endswith(",")]
    active_bars = [m for m in normal_measures if any(c in "1234" for c in m)]
    assert len(active_bars) >= 24

    pure_quarter_count = 0
    max_quarter_run = 0
    cur_quarter_run = 0
    for m in active_bars:
        has_q = any(m[s] in "1234" for s in (0, 4, 8, 12))
        has_8 = any(m[s] in "1234" for s in (2, 6, 10, 14))
        if has_q and not has_8:
            pure_quarter_count += 1
            cur_quarter_run += 1
            max_quarter_run = max(max_quarter_run, cur_quarter_run)
        else:
            cur_quarter_run = 0

    pure_quarter_pct = pure_quarter_count / float(len(active_bars))
    eighth_bar_pct = (len(active_bars) - pure_quarter_count) / float(len(active_bars))
    assert eighth_bar_pct >= 0.50, (
        f"Normal had too few bars with 8th notes: {len(active_bars) - pure_quarter_count}/{len(active_bars)} ({eighth_bar_pct:.1%})"
    )
    assert pure_quarter_pct < 0.25, (
        f"Normal had too many pure quarter-note bars: {pure_quarter_count}/{len(active_bars)} ({pure_quarter_pct:.1%})"
    )
    assert max_quarter_run < 4, f"Normal produced {max_quarter_run} consecutive pure quarter-note bars"

    # Verify zero 8th-note chains >= 6 notes
    flat = "".join(normal_measures)
    max_8th_chain = 0
    cur_chain = 0
    for i in range(0, len(flat), 2):
        if flat[i] in "1234":
            cur_chain += 1
            max_8th_chain = max(max_8th_chain, cur_chain)
        else:
            cur_chain = 0
    assert max_8th_chain < 6, f"Normal produced an 8th-note chain of {max_8th_chain} notes (>= 6)"


def test_hard_and_oni_allow_same_color_triplets_and_climax_big_notes():
    """Hard/Oni must allow contrasting 111/222 triplets and consecutive climax Big Note accents (3/4)."""
    from yt_to_tja.generator import _pick_best_cluster_motif, CLUSTER_VOCAB_ARCADE

    # Contrasting entry (preceding Ka '2' + neutral-to-Don timbre) should pick clean '111' on Hard & Oni!
    pat_hard = _pick_best_cluster_motif(
        [-0.25, -0.25, -0.25],
        CLUSTER_VOCAB_ARCADE[3],
        prefer_compound=False,
        prev_cluster_pat=None,
        prev_note_color="2",
        prefer_same_color_triplets=True,
    )
    assert pat_hard == "111", f"Expected Hard contrasting triplet to pick '111', got {pat_hard!r}"

    pat_oni = _pick_best_cluster_motif(
        [0.35, 0.35, 0.35],
        CLUSTER_VOCAB_ARCADE[3],
        prefer_compound=True,
        prev_cluster_pat=None,
        prev_note_color="1",
        prefer_same_color_triplets=False,
    )
    assert pat_oni == "222", f"Expected Oni contrasting Ka triplet to pick '222', got {pat_oni!r}"

    # Verify consecutive quarter-beat Big Note phrase on a climax pre-Go-Go bar (m7)
    analysis = _make_synthetic_analysis(num_measures=16, bpm=154.0, first_beat_sec=0.5)
    analysis.gogo_ranges = [(8, 15)]
    for m in range(16):
        analysis.measure_energies[m] = 0.85 if m >= 7 else 0.55
    for s in analysis.steps:
        if s.measure_index == 7:
            # Clean 4-quarter climax build on bar 7 (pre-Go-Go!)
            if s.step_index in (0, 4, 8, 12):
                s.is_onset_peak = True
                s.onset_strength = 9.0
                s.rms = 0.90
            else:
                s.is_onset_peak = False
                s.onset_strength = 0.0
                s.rms = 0.10

    tja_text, _ = generate_tja(
        SongMetadata(title="Climax Big Note Test", artist="Tester"),
        analysis,
        ChartConfig(difficulties=["Normal", "Oni"], drumroll_sensitivity=0.0),
    )
    assert validate_tja(tja_text) == []
    oni_block = tja_text.split("COURSE:Oni", 1)[1]
    oni_measures = [ln.strip()[:-1] for ln in oni_block.splitlines() if ln.strip().endswith(",")]
    big_in_m7 = sum(1 for ch in oni_measures[7] if ch in ("3", "4"))
    assert big_in_m7 >= 2, f"Expected >=2 consecutive climax Big Notes in pre-Go-Go bar 7, got: {oni_measures[7]}"


def test_dynamic_level_calibrated_to_nijiiro_benchmarks():
    """_compute_dynamic_level must match official Namco/Nijiiro star ratings (Senbonzakura & boss songs)."""
    from yt_to_tja.config import DEFAULT_DIFFICULTY_PRESETS
    from yt_to_tja.generator import _compute_dynamic_level

    bpm = 154.0
    n_bars = 112
    dur = n_bars * (240.0 / bpm)  # ~174.5s

    # Easy ~1.28 NPS (2 notes/bar) -> Lv.3
    easy_lv = _compute_dynamic_level(["1000000020000000,"] * n_bars, bpm, dur, DEFAULT_DIFFICULTY_PRESETS["Easy"], None)
    assert easy_lv == 3, f"Expected Easy ~1.28 NPS -> Lv.3, got Lv.{easy_lv}"

    # Normal ~2.25 NPS (3.5 notes/bar) -> Lv.5
    normal_ms = ["1010100010000000," if i % 2 == 0 else "1000100020000000," for i in range(n_bars)]
    normal_lv = _compute_dynamic_level(normal_ms, bpm, dur, DEFAULT_DIFFICULTY_PRESETS["Normal"], None)
    assert normal_lv == 5, f"Expected Normal ~2.25 NPS -> Lv.5, got Lv.{normal_lv}"

    # Hard ~3.20 NPS (5 notes/bar) -> Lv.6
    hard_lv = _compute_dynamic_level(["1000200011100000,"] * n_bars, bpm, dur, DEFAULT_DIFFICULTY_PRESETS["Hard"], None)
    assert hard_lv == 6, f"Expected Hard ~3.20 NPS -> Lv.6, got Lv.{hard_lv}"

    # Oni ~4.50 NPS (7 notes/bar) -> Lv.7 (like official Senbonzakura Oni Lv.7!)
    oni_lv = _compute_dynamic_level(["1020111010202220,"[:16] + ","] * n_bars, bpm, dur, DEFAULT_DIFFICULTY_PRESETS["Oni"], None)
    assert oni_lv in (7, 8), f"Expected Oni ~4.5-5.1 NPS -> Lv.7-8, got Lv.{oni_lv}"

    # Boss Oni ~7.8 NPS at 185 BPM -> Lv.10
    boss_bpm = 185.0
    boss_dur = 80 * (240.0 / boss_bpm)
    boss_lv = _compute_dynamic_level(["1121201011221020,"] * 80, boss_bpm, boss_dur, DEFAULT_DIFFICULTY_PRESETS["Oni"], None)
    assert boss_lv in (9, 10), f"Expected Boss Oni ~7.8 NPS 185 BPM -> Lv.9-10, got Lv.{boss_lv}"


def test_hard_smooth_pacing_no_metronome_and_clean_same_color_triplets():
    """Hard must pace smoothly across Verse & Go-Go (no metronome Verse + sudden multi-triplet Go-Go cliff!)."""
    analysis = _make_synthetic_analysis(num_measures=32, bpm=154.0, first_beat_sec=0.5)
    analysis.gogo_ranges = [(16, 23)]
    for s in analysis.steps:
        in_gogo = 16 <= s.measure_index <= 23
        if s.step_index in (0, 4, 8, 12):
            s.is_onset_peak = True
            s.onset_strength = 8.0 if in_gogo else 6.0
            s.rms = 0.88 if in_gogo else 0.62
        elif s.step_index in (2, 6, 10, 14):
            s.is_onset_peak = True
            s.onset_strength = 6.8 if in_gogo else 4.8
            s.rms = 0.80 if in_gogo else 0.56
        elif s.step_index in (1, 5, 9, 13):
            # Strong odd-16ths in Go-Go (would tempt 2+ clusters/bar) and moderate in Verse
            s.is_onset_peak = in_gogo or (s.measure_index % 4 == 3)
            s.onset_strength = 6.2 if in_gogo else (3.6 if s.measure_index % 4 == 3 else 1.8)
            s.rms = 0.78 if in_gogo else 0.50

    tja_text, _ = generate_tja(
        SongMetadata(title="Hard Smooth Pacing Test", artist="Tester"),
        analysis,
        ChartConfig(difficulties=["Hard", "Oni"], drumroll_sensitivity=0.0),
    )
    assert validate_tja(tja_text) == []

    hard_block = tja_text.split("COURSE:Hard", 1)[1].split("COURSE:", 1)[0]
    hard_measures = [ln.strip()[:-1] for ln in hard_block.splitlines() if ln.strip().endswith(",")]
    active = [m for m in hard_measures if len(m) == 16 and any(c in "1234" for c in m)]

    # 1. No quarter-note metronome (>2 consecutive quarter-only bars)
    max_q_run = cur_q = 0
    for m in active:
        has_q = any(m[s] in "1234" for s in (0, 4, 8, 12))
        has_sub = any(m[s] in "1234" for s in (1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15))
        if has_q and not has_sub:
            cur_q += 1
            max_q_run = max(max_q_run, cur_q)
        else:
            cur_q = 0
    assert max_q_run < 4, f"Hard fell into a {max_q_run}-bar quarter-note metronome"

    # 2. Smooth pacing between Verse & Go-Go (no massive spike!)
    verse_npm = sum(sum(1 for c in hard_measures[m] if c in "1234") for m in range(16)) / 16.0
    gogo_npm = sum(sum(1 for c in hard_measures[m] if c in "1234") for m in range(16, 24)) / 8.0
    assert gogo_npm - verse_npm <= 2.6, f"Hard difficulty cliff too steep: Verse={verse_npm:.2f}, GoGo={gogo_npm:.2f}"
    assert gogo_npm <= 7.5, f"Hard Go-Go spiked too dense: {gogo_npm:.2f} notes/bar"

    # 3. At most 1 16th-note cluster per bar, max cluster length <= 3, and all 3-note triplets are same-color (111/222)!
    for m_idx, m in enumerate(hard_measures[:32]):
        clusters = []
        cur = []
        for s_idx, ch in enumerate(m):
            if ch in "1234":
                cur.append((s_idx, "1" if ch in "13" else "2"))
            else:
                if len(cur) >= 2:
                    clusters.append(cur)
                cur = []
        if len(cur) >= 2:
            clusters.append(cur)
        assert len(clusters) <= 1, f"Hard bar {m_idx} had {len(clusters)} 16th clusters (> 1): {m}"
        for cl in clusters:
            assert len(cl) <= 3, f"Hard bar {m_idx} had a {len(cl)}-note 16th cluster (> 3): {m}"
            if len(cl) == 3:
                cols = "".join(c for _, c in cl)
                assert cols in ("111", "222"), f"Hard bar {m_idx} used compound triplet {cols!r} instead of 111/222: {m}"


def test_oni_cluster_exit_color_contrast_and_namco_five_note_vocab():
    """Verify Idea 2 (Namco 5/9-note vocab) & Idea 3 (exit-color contrast next_note_color)."""
    from yt_to_tja.generator import CLUSTER_VOCAB_ARCADE, _pick_best_cluster_motif

    # Official Namco top 5-note & 9-note clusters must be present
    for pat in ("11111", "11221", "11112", "22221", "22111", "12221"):
        assert pat in CLUSTER_VOCAB_ARCADE[5]
    assert 9 in CLUSTER_VOCAB_ARCADE and len(CLUSTER_VOCAB_ARCADE[9]) >= 4

    # Exit-color contrast: when next_note_color == '1' (Don) and preceding is '1' (Don),
    # a slightly Don-leading cluster should end on '2' (Ka) -> '112' so '112 -> 1' contrasts cleanly!
    pat_exit_d = _pick_best_cluster_motif(
        [-0.15, -0.15, 0.15],
        CLUSTER_VOCAB_ARCADE[3],
        prefer_compound=True,
        prev_cluster_pat=None,
        prev_note_color="2",
        prefer_same_color_triplets=False,
        next_note_color="1",
    )
    assert pat_exit_d == "112", f"Expected exit-contrast '112' before Don '1', got {pat_exit_d!r}"

    pat_exit_k = _pick_best_cluster_motif(
        [0.15, 0.15, -0.15],
        CLUSTER_VOCAB_ARCADE[3],
        prefer_compound=True,
        prev_cluster_pat=None,
        prev_note_color="1",
        prefer_same_color_triplets=False,
        next_note_color="2",
    )
    assert pat_exit_k == "221", f"Expected exit-contrast '221' before Ka '2', got {pat_exit_k!r}"


def test_asymmetric_beat_position_anchoring_beat1_don_beat4_ka():
    """Verify Idea 4: Beat 1 anchors strongly Don and Beat 4 is stronger Ka than Beat 2 on neutral audio."""
    from yt_to_tja.generator import _spectral_ka_score

    def _neutral_step(step_idx: int) -> GridStepFeature:
        return GridStepFeature(
            measure_index=0,
            step_index=step_idx,
            time_sec=step_idx * 0.1,
            onset_strength=5.0,
            is_onset_peak=True,
            rms=0.6,
            spectral_centroid=1500.0,
            spectral_bandwidth=1500.0,
            high_low_ratio=0.5,
        )

    s_b1 = _spectral_ka_score(_neutral_step(0), 1500.0, 1500.0, 0.5, use_groove_anchor=True)
    s_b2 = _spectral_ka_score(_neutral_step(4), 1500.0, 1500.0, 0.5, use_groove_anchor=True)
    s_b3 = _spectral_ka_score(_neutral_step(8), 1500.0, 1500.0, 0.5, use_groove_anchor=True)
    s_b4 = _spectral_ka_score(_neutral_step(12), 1500.0, 1500.0, 0.5, use_groove_anchor=True)

    assert s_b1 < s_b3 < 0.0, f"Expected Beat 1 < Beat 3 < 0 (Don), got B1={s_b1:.3f}, B3={s_b3:.3f}"
    assert s_b4 > s_b2 > 0.0, f"Expected Beat 4 > Beat 2 > 0 (Ka), got B4={s_b4:.3f}, B2={s_b2:.3f}"


def test_big_notes_offbeat_8th_three_note_runs_and_strict_clearance():
    """Verify Idea 5: syncopated 8th off-beat Big Notes, 3-note BBB- climax runs, and >=0.5b post-Big clearance."""
    from yt_to_tja.evaluator import evaluate_tja_namco_quality

    analysis = _make_synthetic_analysis(num_measures=24, bpm=154.0, first_beat_sec=0.5)
    analysis.gogo_ranges = [(8, 15)]
    for m in range(24):
        analysis.measure_energies[m] = 0.88 if 7 <= m <= 15 else 0.55

    # Bar 7 (pre-Go-Go): clean 3-quarter BBB- climax phrase (beats 0, 4, 8; empty beat 12)
    # Bar 9 (inside Go-Go, cleanly separated from m7 & m11 climaxes): loud isolated syncopated 8th off-beat on step 6!
    for s in analysis.steps:
        if s.measure_index == 7:
            if s.step_index in (0, 4, 8):
                s.is_onset_peak = True
                s.onset_strength = 9.5
                s.rms = 0.92
            else:
                s.is_onset_peak = False
                s.onset_strength = 0.0
                s.rms = 0.08
        elif s.measure_index == 9:
            if s.step_index in (0, 6, 12):
                s.is_onset_peak = True
                s.onset_strength = 12.0 if s.step_index == 6 else 3.2
                s.rms = 0.96 if s.step_index == 6 else 0.45
            else:
                s.is_onset_peak = False
                s.onset_strength = 0.0
                s.rms = 0.10

    tja_text, _ = generate_tja(
        SongMetadata(title="Big Note Grammar Test", artist="Tester"),
        analysis,
        ChartConfig(difficulties=["Easy", "Normal", "Hard", "Oni"], drumroll_sensitivity=0.0),
    )
    assert validate_tja(tja_text) == []
    report = evaluate_tja_namco_quality(tja_text)
    for cname, cm in report.courses.items():
        assert cm.big_post_clearance_ok_rate >= 0.99, (
            f"{cname} violated post-Big clearance: {cm.big_post_clearance_ok_rate:.1%}"
        )

    oni_block = tja_text.split("COURSE:Oni", 1)[1]
    oni_ms = [ln.strip()[:-1] for ln in oni_block.splitlines() if ln.strip().endswith(",")]
    # Bar 7 should contain a same-color 2-note Big climax accent (<=2/bar local burst cap)
    b7_bigs = [c for c in oni_ms[7] if c in ("3", "4")]
    assert len(b7_bigs) == 2 and len(set(b7_bigs)) == 1, f"Expected same-color 2-note Big climax on m7, got {oni_ms[7]}"
    for cname, cm in report.courses.items():
        assert cm.max_big_notes_per_bar <= 2 and cm.max_big_notes_per_4bars <= 4, (
            f"{cname} exceeded Big-Note local burst cap: {cm.max_big_notes_per_bar}/bar, {cm.max_big_notes_per_4bars}/4-bars"
        )
    # Bar 9 step 6 should allow a syncopated 8th off-beat Big Note!
    assert oni_ms[9][6] in ("3", "4"), f"Expected syncopated 8th off-beat Big Note at m9[6], got {oni_ms[9]}"


def test_cross_bar_roll_clearance_kusudama_and_lower_course_extra_rolls():
    """Verify Idea 6: cross-bar post-roll clearance >=1.0b on Easy/Normal, Kusudama ('9'...'8'), and extra lower rolls."""
    from yt_to_tja.evaluator import evaluate_tja_namco_quality
    from yt_to_tja.visualizer import render_tja_visual_preview

    analysis = _make_synthetic_analysis(num_measures=40, bpm=165.0, first_beat_sec=0.5)
    analysis.gogo_ranges = [(8, 15), (24, 31)]
    for m in range(40):
        analysis.measure_energies[m] = 0.90 if (8 <= m <= 15 or 24 <= m <= 31) else 0.65
    # Add sustained riser before Go-Go 1 (m7) & Go-Go 2 (m23) + dense non-Go-Go instrumental fills (m18, m20)
    for s in analysis.steps:
        if s.measure_index in (7, 23) and 4 <= s.step_index <= 13:
            s.rms = 0.88
            s.is_onset_peak = s.step_index == 4
            s.onset_strength = 4.5 if s.step_index == 4 else 0.3
        elif s.measure_index in (18, 20):
            s.rms = 0.82
            s.is_onset_peak = True
            s.onset_strength = 7.2 if s.step_index % 2 == 0 else 5.8

    tja_text, stats = generate_tja(
        SongMetadata(title="Roll & Kusudama Test", artist="Tester"),
        analysis,
        ChartConfig(
            difficulties=["Easy", "Normal", "Hard", "Oni"],
            drumroll_sensitivity=0.65,
            enable_kusudama=True,
        ),
    )
    assert validate_tja(tja_text) == []

    # Easy & Normal must have strictly >=1.0 beat post-roll clearance across measure boundaries
    report = evaluate_tja_namco_quality(tja_text)
    assert report.courses["Easy"].roll_post_clearance_1b_rate >= 0.95
    assert report.courses["Normal"].roll_post_clearance_1b_rate >= 0.95

    # Easy must have >= Oni's roll/balloon count (extra yellow fills on lower courses) AND a Kusudama '9'
    easy_block = tja_text.split("COURSE:Easy", 1)[1].split("COURSE:", 1)[0]
    easy_ms = "".join(ln.strip()[:-1] for ln in easy_block.splitlines() if ln.strip().endswith(","))
    oni_block = tja_text.split("COURSE:Oni", 1)[1]
    oni_ms = "".join(ln.strip()[:-1] for ln in oni_block.splitlines() if ln.strip().endswith(","))
    assert "9" in easy_ms, "Expected Kusudama '9' on Easy when enable_kusudama=True"
    assert "9" not in oni_ms, "Oni must never emit Kusudama '9'"
    by_c = {st.course: st for st in stats}
    assert by_c["Easy"].drumrolls >= by_c["Oni"].drumrolls

    # Visualizer renders Kusudama cleanly
    html = render_tja_visual_preview(tja_text, course="Easy", max_measures=40)
    assert "<svg" in html


def test_finale_expressive_scroll_barlineoff_edit_and_hybrid48():
    """Verify Ideas 7 & 11: finale Big Note, subtle #SCROLL & #BARLINEOFF, COURSE:Edit, and 48-step hybrid measure."""
    analysis = _make_synthetic_analysis(num_measures=40, bpm=160.0, first_beat_sec=0.5)
    analysis.gogo_ranges = [(8, 15), (28, 35)]
    for m in range(40):
        if 8 <= m <= 15 or 28 <= m <= 35:
            analysis.measure_energies[m] = 0.92
        elif 18 <= m <= 23:
            # Quiet 6-bar bridge -> triggers subtle #SCROLL 0.85 -> 1.00
            analysis.measure_energies[m] = 0.25
        elif m == 27:
            # Silent dramatic pause right before final Go-Go drop -> triggers #BARLINEOFF / #BARLINEON
            analysis.measure_energies[m] = 0.05
        else:
            analysis.measure_energies[m] = 0.55

    for s in analysis.steps:
        if s.measure_index == 27:
            s.rms = 0.0
            s.onset_strength = 0.0
            s.is_onset_peak = False
        elif s.measure_index == 10 and s.step_index in (0, 1, 2, 4, 6):
            # First half has straight 16th burst; second half gets strong 12th triplet -> 48-step hybrid!
            s.is_onset_peak = True
            s.onset_strength = 7.5
            s.rms = 0.85

    # Mark measure 10 as triplet with stronger second-half triplet onsets
    analysis.measure_is_triplet = [m == 10 for m in range(40)]
    analysis.triplet_steps = {
        10: [
            GridStepFeature(
                measure_index=10,
                step_index=t_i,
                time_sec=round(0.5 + 10 * 1.5 + t_i * (1.5 / 12.0), 4),
                onset_strength=8.0 if t_i >= 6 else 1.5,
                is_onset_peak=(t_i >= 6),
                rms=0.80,
                spectral_centroid=2400.0 if t_i % 3 == 2 else 600.0,
                spectral_bandwidth=1500.0,
                high_low_ratio=1.2 if t_i % 3 == 2 else 0.1,
            )
            for t_i in range(12)
        ]
    }

    tja_text, stats = generate_tja(
        SongMetadata(title="Expressive & Edit Test", artist="Tester"),
        analysis,
        ChartConfig(
            difficulties=["Easy", "Normal", "Hard", "Oni"],
            include_edit_course=True,
            enable_expressive_polish=True,
            drumroll_sensitivity=0.0,
        ),
    )
    assert validate_tja(tja_text) == []
    assert [s.course for s in stats] == ["Easy", "Normal", "Hard", "Oni", "Edit"]
    assert "COURSE:Edit" in tja_text
    assert "#SCROLL 0.85" in tja_text
    assert "#SCROLL 1.15" in tja_text
    assert "#SCROLL 1.25" in tja_text
    assert "#BARLINEOFF" in tja_text and "#BARLINEON" in tja_text

    # Hybrid 48-step measure emitted on Oni at measure 10 (or 12-step if no odd-16th in h1)
    oni_block = tja_text.split("COURSE:Oni", 1)[1].split("COURSE:Edit", 1)[0]
    oni_ms = [ln.strip()[:-1] for ln in oni_block.splitlines() if ln.strip().endswith(",")]
    assert len(oni_ms[10]) in (12, 48), f"Expected 48-step hybrid or 12-step triplet at m10, got len={len(oni_ms[10])}"

    # Finale resolution: every course ends on Big Note ('3'/'4') or Roll/Balloon ('8')
    from yt_to_tja.evaluator import evaluate_tja_namco_quality

    report = evaluate_tja_namco_quality(tja_text)
    for cname, cm in report.courses.items():
        assert cm.finale_char in ("3", "4", "8"), f"{cname} ended weakly on {cm.finale_char!r}"


def test_shinuchi_inverse_scoring_and_oni_star_band_separation():
    """Verify Idea 12: inverse Nijiiro SCOREINIT:normal,shinuchi & Oni ★6..★10 stream-length separation."""
    from yt_to_tja.config import DEFAULT_DIFFICULTY_PRESETS
    from yt_to_tja.generator import _compute_dynamic_level, _compute_shinuchi_scoring

    # Shin-uchi scales inversely with note count so FC approaches ~1,000,000 across all difficulties
    si_easy, sh_easy, _ = _compute_shinuchi_scoring(150, 10, DEFAULT_DIFFICULTY_PRESETS["Easy"])
    si_hard, sh_hard, _ = _compute_shinuchi_scoring(420, 20, DEFAULT_DIFFICULTY_PRESETS["Hard"])
    si_oni, sh_oni, _ = _compute_shinuchi_scoring(700, 25, DEFAULT_DIFFICULTY_PRESETS["Oni"])
    assert sh_easy > sh_hard > sh_oni > 0
    assert si_easy > si_hard > si_oni > 0
    assert 850_000 <= sh_oni * 700 <= 1_100_000

    # Oni ★6 -> ★10 progression driven by NPS + 16th share + max 16th-cluster length
    oni_p = DEFAULT_DIFFICULTY_PRESETS["Oni"]
    lv6 = _compute_dynamic_level(["1020102010002000,"] * 80, 140.0, 80 * 240.0 / 140.0, oni_p, None)
    lv8 = _compute_dynamic_level(["1020112010202210,"] * 80, 165.0, 80 * 240.0 / 165.0, oni_p, None)
    lv10 = _compute_dynamic_level(["1122112211221121,"] * 80, 195.0, 80 * 240.0 / 195.0, oni_p, None)
    assert lv6 <= 7
    assert 7 <= lv8 <= 9
    assert lv10 == 10
    assert lv6 < lv8 < lv10


def test_full_song_passes_namco_quality_rubric_evaluator():
    """End-to-end automated AI Agent Quality Rubric check on a realistic 64-measure J-Pop/Vocaloid song."""
    from yt_to_tja.evaluator import evaluate_tja_namco_quality

    bpm = 160.0
    num_measures = 64
    subdivisions = 16
    beat_dur = 60.0 / bpm
    step_dur = beat_dur / 4.0
    steps: List[GridStepFeature] = []
    measure_energies: List[float] = []
    gogo_ranges = [(16, 23), (44, 55)]  # Chorus 1 (8 bars) + Final Chorus (12 bars) = ~31% of song
    gogo_set = {m for a, b in gogo_ranges for m in range(a, b + 1)}

    for m in range(num_measures):
        in_gogo = m in gogo_set
        is_bridge = 36 <= m <= 41
        is_pre_gogo = m in (15, 43)
        energy = 0.90 if in_gogo else (0.30 if is_bridge else (0.72 if is_pre_gogo else 0.56))
        measure_energies.append(energy)

        for s in range(subdivisions):
            t = 0.8 + (m * subdivisions + s) * step_dur
            if is_pre_gogo and 4 <= s <= 12:
                # Sustained pre-chorus riser -> balloon
                steps.append(
                    GridStepFeature(
                        measure_index=m,
                        step_index=s,
                        time_sec=round(t, 4),
                        onset_strength=5.0 if s == 4 else 0.3,
                        is_onset_peak=(s == 4),
                        rms=0.86,
                        spectral_centroid=1600.0,
                        spectral_bandwidth=1400.0,
                        high_low_ratio=0.4,
                    )
                )
                continue

            # Rich Vocaloid-like rhythmic texture: kicks on 0/8, snares on 4/12, lively 8ths & 16th fills
            if s == 0:
                is_accent = (m % 4 == 0)
                steps.append(
                    GridStepFeature(
                        measure_index=m, step_index=s, time_sec=round(t, 4),
                        onset_strength=9.2 if is_accent else 6.8, is_onset_peak=True,
                        rms=0.90 if in_gogo else 0.65, spectral_centroid=450.0,
                        spectral_bandwidth=600.0, high_low_ratio=0.06,
                        kick_energy=0.9, snare_energy=0.1,
                    )
                )
            elif s in (4, 12):
                is_b4 = (s == 12)
                steps.append(
                    GridStepFeature(
                        measure_index=m, step_index=s, time_sec=round(t, 4),
                        onset_strength=6.8 if in_gogo else 5.4, is_onset_peak=True,
                        rms=0.78 if in_gogo else 0.56,
                        spectral_centroid=4200.0 if is_b4 else 2800.0,
                        spectral_bandwidth=2600.0,
                        high_low_ratio=2.8 if is_b4 else 1.4,
                        kick_energy=0.1, snare_energy=0.9 if is_b4 else 0.65,
                    )
                )
            elif s == 8:
                steps.append(
                    GridStepFeature(
                        measure_index=m, step_index=s, time_sec=round(t, 4),
                        onset_strength=6.2 if in_gogo else 5.0, is_onset_peak=True,
                        rms=0.75 if in_gogo else 0.55, spectral_centroid=550.0,
                        spectral_bandwidth=700.0, high_low_ratio=0.09,
                        kick_energy=0.8, snare_energy=0.15,
                    )
                )
            elif s in (2, 6, 10, 14):
                active8 = in_gogo or (not is_bridge and ((s in (2, 10)) if m % 2 == 0 else (s in (6, 14))))
                is_hi = s in (6, 14)
                steps.append(
                    GridStepFeature(
                        measure_index=m, step_index=s, time_sec=round(t, 4),
                        onset_strength=(6.0 if in_gogo else 4.9) if active8 else 1.0,
                        is_onset_peak=active8,
                        rms=(0.76 if in_gogo else 0.55) if active8 else 0.25,
                        spectral_centroid=3400.0 if is_hi else 680.0,
                        spectral_bandwidth=2200.0 if is_hi else 800.0,
                        high_low_ratio=1.9 if is_hi else 0.14,
                        kick_energy=0.2 if is_hi else 0.7, snare_energy=0.75 if is_hi else 0.2,
                    )
                )
            elif (in_gogo and s in (1, 5, 9, 13)) or (not is_bridge and m % 2 == 1 and s in (5, 13)):
                is_hi = s in (5, 13)
                steps.append(
                    GridStepFeature(
                        measure_index=m, step_index=s, time_sec=round(t, 4),
                        onset_strength=5.6 if in_gogo else 4.6, is_onset_peak=True,
                        rms=0.74 if in_gogo else 0.52,
                        spectral_centroid=3000.0 if is_hi else 700.0,
                        spectral_bandwidth=1900.0 if is_hi else 800.0,
                        high_low_ratio=1.5 if is_hi else 0.16,
                        kick_energy=0.25 if is_hi else 0.65, snare_energy=0.65 if is_hi else 0.25,
                    )
                )
            else:
                steps.append(
                    GridStepFeature(
                        measure_index=m, step_index=s, time_sec=round(t, 4),
                        onset_strength=0.2, is_onset_peak=False, rms=0.12,
                        spectral_centroid=1200.0, spectral_bandwidth=1100.0, high_low_ratio=0.25,
                    )
                )

    # Link Chorus 1 (16..23) <-> Final Chorus (44..51) via phrase_group_ids
    group_ids = list(range(num_measures))
    for off in range(8):
        group_ids[44 + off] = group_ids[16 + off]
    for off in range(8):
        group_ids[24 + off] = group_ids[4 + off]

    analysis = AnalysisResult(
        bpm=bpm,
        first_beat_sec=0.8,
        offset_sec=-0.8,
        demo_start_sec=round(0.8 + 16 * 4.0 * beat_dur, 2),
        duration_sec=round(0.8 + num_measures * 4.0 * beat_dur, 3),
        sample_rate=44100,
        num_measures=num_measures,
        subdivisions_per_measure=subdivisions,
        steps=steps,
        measure_energies=measure_energies,
        gogo_ranges=gogo_ranges,
        phrase_group_ids=group_ids,
        median_centroid=1500.0,
        median_bandwidth=1400.0,
    )

    tja_text, _ = generate_tja(
        SongMetadata(title="Synthetic Vocaloid Anthem", artist="Namco Rubric Suite"),
        analysis,
        ChartConfig(
            difficulties=["Easy", "Normal", "Hard", "Oni"],
            chart_style="Arcade Fun",
            enable_gogo_time=True,
            enable_expressive_polish=True,
            drumroll_sensitivity=0.6,
        ),
    )

    report = evaluate_tja_namco_quality(tja_text)
    failed = [f"{c.name} ({c.value} vs {c.target})" for c in report.checks if not c.passed]
    assert report.score >= 88.0, (
        f"Namco Quality Rubric score too low: {report.score:.1f}/100. Failed: {failed}\n{report.summary_markdown()}"
    )
    # Critical hard invariants must ALWAYS pass
    by_name = {c.name: c for c in report.checks}
    assert by_name["Strict TJA Syntax"].passed
    assert by_name["Inverse Shin-uchi SCOREINIT"].passed
    assert by_name["Cross-Course Go-Go Alignment"].passed
    if "Hard Single-Color 16th Discipline" in by_name:
        assert by_name["Hard Single-Color 16th Discipline"].passed
    for cname in ("Easy", "Normal", "Hard", "Oni"):
        assert by_name[f"{cname} Finale Resolution (3/4/8)"].passed
        if f"{cname} Big-Note Post-Clearance (>=0.5b)" in by_name:
            assert by_name[f"{cname} Big-Note Post-Clearance (>=0.5b)"].passed
        if f"{cname} Anti-Ping-Pong Cap (D-K-D-K)" in by_name:
            assert by_name[f"{cname} Anti-Ping-Pong Cap (D-K-D-K)"].passed
        if f"{cname} Big-Note Budget Cap" in by_name:
            assert by_name[f"{cname} Big-Note Budget Cap"].passed
        if f"{cname} No Big-Notes Buried in 8th Streams" in by_name:
            assert by_name[f"{cname} No Big-Notes Buried in 8th Streams"].passed


def test_hard_and_oni_break_long_don_ka_ping_pong_and_avoid_mid_stream_big_notes():
    """Even under alternating kick/snare audio, Hard & Oni must break D-K-D-K chains and avoid mid-8th-stream Big Notes."""
    from yt_to_tja.evaluator import evaluate_tja_namco_quality

    analysis = _make_synthetic_analysis(num_measures=24, bpm=154.0, first_beat_sec=0.5)
    analysis.gogo_ranges = [(8, 15)]
    # Aggressively alternate kick (Don) / snare (Ka) on every single 8th note with loud snares on offbeats!
    for s in analysis.steps:
        if s.step_index % 2 == 0:
            is_ka = (s.step_index // 2) % 2 == 1
            s.is_onset_peak = True
            s.onset_strength = 9.0 if (is_ka and s.step_index in (2, 10)) else 6.5
            s.rms = 0.85
            s.kick_energy = 0.05 if is_ka else 0.92
            s.snare_energy = 0.92 if is_ka else 0.05
            s.spectral_centroid = 4200.0 if is_ka else 450.0
            s.high_low_ratio = 2.8 if is_ka else 0.06
        else:
            s.is_onset_peak = False
            s.onset_strength = 0.2
            s.rms = 0.25

    tja_text, _ = generate_tja(
        SongMetadata(title="Anti Ping-Pong & Clean Big Note Test", artist="Tester"),
        analysis,
        ChartConfig(difficulties=["Hard", "Oni"], drumroll_sensitivity=0.0),
    )
    assert validate_tja(tja_text) == []
    report = evaluate_tja_namco_quality(tja_text)
    for cname in ("Hard", "Oni"):
        cm = report.courses[cname]
        assert cm.max_alt_chain <= 8, f"{cname} produced a {cm.max_alt_chain}-note D-K-D-K ping-pong chain"
        assert cm.big_in_running_8ths_ratio <= 0.20, (
            f"{cname} buried {cm.big_in_running_8ths_ratio:.1%} of Big Notes inside running 8th streams"
        )
        assert cm.big_note_ratio <= (0.11 if cname == "Hard" else 0.085), (
            f"{cname} exceeded Big-Note density cap: {cm.big_note_ratio:.1%}"
        )


def test_bpm_activity_scaling_and_high_bpm_easy_balloon_ceiling():
    """Verify BPM-aware density scaling (128 BPM > 185 BPM) and Easy balloon HPS <= 6.5 even at 201 BPM."""
    from yt_to_tja.config import DEFAULT_DIFFICULTY_PRESETS
    from yt_to_tja.generator import _compute_balloon_hits, _compute_tempo_activity_mult

    slow = _make_synthetic_analysis(num_measures=24, bpm=128.0, first_beat_sec=0.5)
    fast = _make_synthetic_analysis(num_measures=24, bpm=185.0, first_beat_sec=0.5)
    m_slow = _compute_tempo_activity_mult(slow, slow.steps)
    m_fast = _compute_tempo_activity_mult(fast, fast.steps)
    assert m_slow > m_fast, f"Expected 128 BPM multiplier ({m_slow:.3f}) > 185 BPM ({m_fast:.3f})"

    # High-BPM short Easy balloon (0.40s at 201 BPM) must stay strictly <= 6.5 hps!
    easy_p = DEFAULT_DIFFICULTY_PRESETS["Easy"]
    hits_short = _compute_balloon_hits(0.40, easy_p)
    assert hits_short / 0.40 <= 6.5, f"Short 0.40s Easy balloon exceeded 6.5 hps: {hits_short} hits ({hits_short/0.40:.1f} hps)"
    assert hits_short >= 2


def test_chorus_rhythmic_hook_locking_across_chord_changes():
    """Verify Go-Go bars with identical rhythm lock onto a shared chorus hook even without phrase_group_ids."""
    analysis = _make_synthetic_analysis(num_measures=24, bpm=154.0, first_beat_sec=0.5)
    analysis.gogo_ranges = [(8, 15)]
    # Distinct phrase_group_ids (simulating chord progression changes), identical rhythmic onset pattern on bars 8, 10, 12!
    analysis.phrase_group_ids = list(range(24))
    for s in analysis.steps:
        if s.measure_index in (8, 10, 12):
            active = s.step_index in (0, 2, 4, 6, 7, 8, 10, 12)
            s.is_onset_peak = active
            s.onset_strength = 8.0 if active else 0.1
            s.rms = 0.85 if active else 0.15

    tja_text, _ = generate_tja(
        SongMetadata(title="Chorus Hook Locking Test", artist="Tester"),
        analysis,
        ChartConfig(difficulties=["Oni"], drumroll_sensitivity=0.0),
    )
    assert validate_tja(tja_text) == []
    oni_ms = [ln.strip()[:-1] for ln in tja_text.splitlines() if ln.strip().endswith(",")]
    r8 = [c in "1234" for c in oni_ms[8]]
    r10 = [c in "1234" for c in oni_ms[10]]
    r12 = [c in "1234" for c in oni_ms[12]]
    assert r8 == r10 == r12, f"Expected lag-2 chorus hook lock across m8/m10/m12: {oni_ms[8]} vs {oni_ms[10]} vs {oni_ms[12]}"


def test_per_beat_48_step_poly_subdivision_hybrid_bars():
    """Verify per-beat 48-step poly-subdivision emits valid 48-char bars on Hard/Oni/Edit and stays 16-step on Easy."""
    analysis = _make_synthetic_analysis(num_measures=16, bpm=180.0, first_beat_sec=0.5)
    analysis.gogo_ranges = [(4, 11)]
    analysis.measure_is_triplet = [m == 6 for m in range(16)]
    # Only Beat 3 (index 2) is a triplet beat; Beats 1, 2, 4 stay straight 16th!
    analysis.measure_beat_triplets = [(False, False, True, False) if m == 6 else (False, False, False, False) for m in range(16)]
    analysis.triplet_steps = {
        6: [
            GridStepFeature(
                measure_index=6,
                step_index=t_i,
                time_sec=round(0.5 + 6 * (240.0 / 180.0) + t_i * (240.0 / 180.0 / 12.0), 4),
                onset_strength=8.5 if 6 <= t_i <= 8 else 1.5,
                is_onset_peak=(6 <= t_i <= 8),
                rms=0.85,
                spectral_centroid=2600.0 if t_i == 8 else 550.0,
                spectral_bandwidth=1500.0,
                high_low_ratio=1.4 if t_i == 8 else 0.1,
            )
            for t_i in range(12)
        ]
    }
    tja_text, _ = generate_tja(
        SongMetadata(title="Per-Beat 48-Step Hybrid Test", artist="Tester"),
        analysis,
        ChartConfig(difficulties=["Easy", "Hard", "Oni"], drumroll_sensitivity=0.0),
    )
    assert validate_tja(tja_text) == []
    easy_ms = [ln.strip()[:-1] for ln in tja_text.split("COURSE:Easy", 1)[1].split("COURSE:", 1)[0].splitlines() if ln.strip().endswith(",")]
    hard_ms = [ln.strip()[:-1] for ln in tja_text.split("COURSE:Hard", 1)[1].split("COURSE:", 1)[0].splitlines() if ln.strip().endswith(",")]
    oni_ms = [ln.strip()[:-1] for ln in tja_text.split("COURSE:Oni", 1)[1].splitlines() if ln.strip().endswith(",")]
    assert len(easy_ms[6]) == 16, f"Easy should stay 16-step on mixed beat bar, got {len(easy_ms[6])}"
    assert len(hard_ms[6]) == 48, f"Hard should emit 48-step hybrid bar at m6, got {len(hard_ms[6])}"
    assert len(oni_ms[6]) == 48, f"Oni should emit 48-step hybrid bar at m6, got {len(oni_ms[6])}"
    # Beat 3 (chars 24..35) must contain triplet notes on stride 4 (24, 28, 32)
    assert any(oni_ms[6][pos] in "1234" for pos in (28, 32)), f"Expected triplet notes in Beat 3 of {oni_ms[6]}"


def test_slow_intro_bpmchange_triggers_only_on_non_harmonic_tempo_shift():
    """Verify _detect_slow_intro_bpm_change catches an 80->128 BPM intro drop and NEVER false-triggers at constant 154 BPM."""
    import numpy as np
    from yt_to_tja.analyzer import _detect_slow_intro_bpm_change

    sr = 22050
    hop = 256
    frame_dur = hop / float(sr)
    dur = 60.0
    n_f = int(round(dur / frame_dur))
    times = np.arange(n_f, dtype=np.float64) * frame_dur

    def _pulse_env(beat_times: np.ndarray, amp_arr: np.ndarray) -> np.ndarray:
        env = np.zeros(n_f, dtype=np.float64)
        for bt, a in zip(beat_times, amp_arr):
            idx = int(round(bt / frame_dur))
            if 0 <= idx < n_f:
                env[idx] = max(env[idx], a)
        return env

    # Case 1: Genuine 80 BPM ballad intro [0..15s] -> 128 BPM main [15..60s]
    intro_bt = np.arange(0.75, 15.0, 60.0 / 80.0)
    main_bt = np.arange(15.0, 59.5, 60.0 / 128.0)
    env_shift = _pulse_env(np.concatenate([intro_bt, main_bt]), np.concatenate([np.full(len(intro_bt), 0.45), np.full(len(main_bt), 1.0)]))
    perc_shift = np.where(times < 15.0, 0.12, 0.85)
    rms_shift = np.where(times < 15.0, 0.35, 0.85)

    res_shift = _detect_slow_intro_bpm_change(env_shift, perc_shift, rms_shift, sr, hop, 128.0, 0.0, dur)
    assert res_shift is not None, "Expected slow-intro #BPMCHANGE detection on 80 -> 128 BPM track"
    ibpm, _, bpm_changes, _, _ = res_shift
    assert 76.0 <= ibpm <= 84.0, f"Expected intro BPM ~80, got {ibpm}"
    assert len(bpm_changes) == 1
    main_detected = next(iter(bpm_changes.values()))
    assert 125.0 <= main_detected <= 131.0, f"Expected main BPM ~128, got {main_detected}"

    # Case 2: Constant 154 BPM track with quiet intro -> MUST NOT trigger #BPMCHANGE!
    const_bt = np.arange(0.5, 59.5, 60.0 / 154.0)
    env_const = _pulse_env(const_bt, np.where(const_bt < 12.0, 0.5, 1.0))
    perc_const = np.where(times < 12.0, 0.15, 0.85)
    rms_const = np.where(times < 12.0, 0.35, 0.85)
    res_const = _detect_slow_intro_bpm_change(env_const, perc_const, rms_const, sr, hop, 154.0, 0.5 % (60.0 / 154.0), dur)
    assert res_const is None, f"Constant 154 BPM track falsely triggered slow-intro #BPMCHANGE: {res_const}"


def test_iconic_gogo_hook_color_lock_and_lift_self_balancing():
    """Verify Go-Go lag-2 color+rhythm hook lock & Oni Go-Go Lift self-balancing <= 1.50x."""
    from yt_to_tja.evaluator import evaluate_tja_namco_quality

    analysis = _make_synthetic_analysis(num_measures=32, bpm=180.0, first_beat_sec=0.5)
    analysis.gogo_ranges = [(12, 23)]
    analysis.phrase_group_ids = list(range(32))
    for m in range(32):
        analysis.measure_energies[m] = 0.92 if 12 <= m <= 23 else 0.22
    for s in analysis.steps:
        if 12 <= s.measure_index <= 23:
            active = s.step_index in (0, 2, 4, 5, 6, 8, 10, 12, 13, 14)
            s.is_onset_peak = active
            s.onset_strength = 8.5 if active else 0.1
            s.rms = 0.88 if active else 0.20
            s.kick_energy = 0.85 if s.step_index in (0, 8) else 0.2
            s.snare_energy = 0.85 if s.step_index in (4, 12) else 0.2
        else:
            active = s.step_index in (0, 2, 4, 8, 10, 12)
            s.is_onset_peak = active
            s.onset_strength = 4.2 if s.step_index in (0, 4, 8, 12) else (3.0 if active else 0.2)
            s.rms = 0.40 if active else 0.20

    tja_text, _ = generate_tja(
        SongMetadata(title="Iconic Hook & Lift Test", artist="Tester"),
        analysis,
        ChartConfig(difficulties=["Oni"], drumroll_sensitivity=0.0),
    )
    assert validate_tja(tja_text) == []
    rep = evaluate_tja_namco_quality(tja_text)
    assert rep.courses["Oni"].gogo_nps_lift <= 1.50, (
        f"Oni Go-Go lift exceeded 1.50x despite self-balancing guard: {rep.courses['Oni'].gogo_nps_lift:.2f}x"
    )
    oni_ms = [ln.strip()[:-1] for ln in tja_text.splitlines() if ln.strip().endswith(",")]
    # Bars 12 and 14 (lag-2 inside Go-Go) should share exact or cleanly color-inverted hook!
    inv12 = oni_ms[12].translate(str.maketrans("1234", "2143"))
    assert oni_ms[14] in (oni_ms[12], inv12) or [c in "1234" for c in oni_ms[14]] == [c in "1234" for c in oni_ms[12]]


def test_bpm_octave_disambiguation_promotes_fast_tempo_and_keeps_slow_ballad():
    """Verify _detect_precise_bpm_and_phase avoids half-time lock on 200 BPM tracks without doubling true 96 BPM tracks."""
    import numpy as np
    from yt_to_tja.analyzer import _detect_precise_bpm_and_phase

    sr, hop = 22050, 256
    frame_dur = hop / float(sr)
    dur = 45.0
    n_frames = int(dur / frame_dur)
    times = np.arange(n_frames, dtype=np.float64) * frame_dur

    def _make_pulse(beat_times: np.ndarray, weights: np.ndarray) -> np.ndarray:
        env = np.zeros(n_frames, dtype=np.float64)
        for t_b, w in zip(beat_times, weights):
            idx = int(round(t_b / frame_dur))
            if 0 <= idx < n_frames:
                env[idx] += w
        return env

    # Case 1: 200 BPM rock/Vocaloid track (strong alternating kick/snare beats, weaker 8th offbeats)
    bt_200 = np.arange(0.3, dur - 0.5, 60.0 / 200.0)
    w_200 = np.where((np.arange(len(bt_200)) % 2) == 0, 1.0, 0.85)
    off_200 = bt_200 + 0.5 * (60.0 / 200.0)
    env_200 = _make_pulse(bt_200, w_200) + _make_pulse(off_200, np.full_like(off_200, 0.25))
    bpm_fast, _ = _detect_precise_bpm_and_phase(env_200, sr, hop)
    assert 198.0 <= bpm_fast <= 202.0, f"Expected ~200 BPM (not half-time 100), got {bpm_fast}"

    # Case 2: Genuine 96 BPM ballad (quarter beats strong, 8th offbeats weak -> must NOT double to 192!)
    bt_96 = np.arange(0.3, dur - 0.5, 60.0 / 96.0)
    off_96 = bt_96 + 0.5 * (60.0 / 96.0)
    env_96 = _make_pulse(bt_96, np.ones_like(bt_96)) + _make_pulse(off_96, np.full_like(off_96, 0.22))
    bpm_slow, _ = _detect_precise_bpm_and_phase(env_96, sr, hop)
    assert 94.0 <= bpm_slow <= 98.0, f"Expected ~96 BPM ballad (not doubled 192), got {bpm_slow}"

    # Case 3: Genuine 94 BPM orchestral track with high off-beat sustain (hr_1x ~ 0.80, hr_2x >= hr_1x -> keep ~94!)
    bt_94 = np.arange(0.35, dur - 0.5, 60.0 / 94.0)
    off_94 = bt_94 + 0.5 * (60.0 / 94.0)
    env_94 = _make_pulse(bt_94, np.ones_like(bt_94)) + _make_pulse(off_94, np.full_like(off_94, 0.55)) + 0.25
    bpm_orch, _ = _detect_precise_bpm_and_phase(env_94, sr, hop)
    assert 92.0 <= bpm_orch <= 96.0, f"Expected ~94 BPM orchestral track (not doubled 188), got {bpm_orch}"


def test_slow_intro_rejects_polyrhythmic_subharmonic_and_aligns_main_mod4_downbeat():
    """Verify _detect_slow_intro_bpm_change rejects 2:3 aliases on constant-BPM tracks and aligns mod-4 downbeats."""
    import numpy as np
    from yt_to_tja.analyzer import _detect_slow_intro_bpm_change

    sr, hop = 22050, 256
    frame_dur = hop / float(sr)
    dur = 60.0
    n_frames = int(dur / frame_dur)
    times = np.arange(n_frames, dtype=np.float64) * frame_dur

    def _pulse(bt: np.ndarray, w: np.ndarray) -> np.ndarray:
        env = np.zeros(n_frames, dtype=np.float64)
        for t_b, val in zip(bt, w):
            idx = int(round(t_b / frame_dur))
            if 0 <= idx < n_frames:
                env[idx] += val
        return env

    # Case 1: Constant 118 BPM track with soft intro and mild 3-beat accenting (2:3 alias = 78.67 BPM) -> MUST return None!
    b118 = 60.0 / 118.0
    bt_118 = np.arange(0.5, dur - 0.5, b118)
    w_118 = np.where(bt_118 < 9.0, np.where((np.arange(len(bt_118)) % 3) == 0, 0.55, 0.35), 1.0)
    env_118 = _pulse(bt_118, w_118)
    perc_118 = np.where(times < 9.0, 0.12, 0.85)
    rms_118 = np.where(times < 9.0, 0.32, 0.88)
    res_alias = _detect_slow_intro_bpm_change(env_118, perc_118, rms_118, sr, hop, 118.0, 0.5 % b118, dur)
    assert res_alias is None, f"2:3 subharmonic alias falsely triggered slow-intro: {res_alias}"

    # Case 2: Genuine 80 -> 129 BPM slow intro with strong Beat-1 mod-4 bass/chroma downbeats
    b80, b129 = 60.0 / 80.0, 60.0 / 129.0
    t_main_true = 16.0
    intro_bt = np.arange(1.0, 14.0, b80)
    main_bt = np.arange(t_main_true, dur - 0.5, b129)
    env_shift = _pulse(intro_bt, np.full_like(intro_bt, 0.55)) + _pulse(main_bt, np.ones_like(main_bt))
    # Strong bass & chroma downbeat markers strictly on every 4th beat starting at t_main_true
    # (offset by -ONSET_LATENCY_COMP_SEC because _detect_precise_bpm_and_phase shifts beats back by 35ms)
    from scipy.ndimage import gaussian_filter1d
    from yt_to_tja.analyzer import ONSET_LATENCY_COMP_SEC

    db_bt = main_bt[::4] - ONSET_LATENCY_COMP_SEC
    bass_d = gaussian_filter1d(_pulse(db_bt, np.ones_like(db_bt)), sigma=1.2)
    chroma_d = gaussian_filter1d(_pulse(db_bt, np.ones_like(db_bt)), sigma=1.5)
    perc_s = np.where(times < 14.5, 0.08, 0.90)
    rms_s = np.where(times < 14.5, 0.30, 0.90)
    res_shift = _detect_slow_intro_bpm_change(
        env_shift, perc_s, rms_s, sr, hop, 129.0, t_main_true % b129, dur, bass_diff=bass_d, chroma_diff=chroma_d
    )
    assert res_shift is not None
    ibpm, _, bpm_changes, mstarts, _ = res_shift
    assert 76.0 <= ibpm <= 84.0
    m_chg = next(iter(bpm_changes.keys()))
    t_chg = mstarts[m_chg]
    # t_chg must land on a true 4-beat downbeat (integer multiple of 4*b129 away from t_main_true)
    bar_dur = 4.0 * b129
    phase_err = abs(((t_chg - t_main_true + 0.5 * bar_dur) % bar_dur) - 0.5 * bar_dur)
    assert phase_err < 0.08, f"Slow-intro transition t={t_chg:.3f}s missed mod-4 downbeat (err={phase_err:.3f}s)"


def test_procedural_gogo_cap_trims_instead_of_dropping_chorus():
    """Verify _detect_measure_energies_and_gogo skips instrumental intro riffs and trims (never drops) long choruses."""
    from yt_to_tja.analyzer import _detect_measure_energies_and_gogo

    nm = 46
    subs = 16
    steps = []
    layers = []
    for m in range(nm):
        # Bars 8..11: loud instrumental intro riff (no vocals); bars 25..44: loud 20-bar vocal chorus
        is_riff = 8 <= m <= 11
        is_chorus = 25 <= m <= 44
        rms_val = 0.95 if is_riff else (0.90 if is_chorus else 0.48)
        onset_val = 0.85 if (is_riff or is_chorus) else 0.45
        layer = "instrumental" if (is_riff or m < 4) else "vocals"
        layers.append(layer)
        for s in range(subs):
            steps.append(
                GridStepFeature(
                    measure_index=m,
                    step_index=s,
                    time_sec=(m * subs + s) * 0.12,
                    onset_strength=onset_val,
                    is_onset_peak=(s % 4 == 0),
                    rms=rms_val,
                    spectral_centroid=1600.0,
                    spectral_bandwidth=1200.0,
                    high_low_ratio=0.5,
                    kick_energy=0.8 if (is_riff or is_chorus) else 0.3,
                    snare_energy=0.8 if (is_riff or is_chorus) else 0.3,
                    active_layer=layer,
                )
            )

    _, gogo_ranges = _detect_measure_energies_and_gogo(steps, nm, subs, measure_active_layers=layers)
    total_bars = sum(e - s + 1 for s, e in gogo_ranges)
    share = total_bars / float(nm)
    assert 0.18 <= share <= 0.52, f"Expected healthy Go-Go share 18%-52%, got {share:.1%} ({gogo_ranges})"
    # Must cover the vocal chorus (>=25), NOT just the instrumental intro riff!
    assert any(e >= 30 for _, e in gogo_ranges), f"Expected vocal chorus Go-Go coverage, got {gogo_ranges}"


def test_procedural_pass5c_preserves_climax_big_pair_roll_breaks_and_short_clip_cap(monkeypatch):
    """Pass 5c resets monochrome runs across rolls, preserves Pass 5a climax Big-Note pairs, and Pass 5a caps <4-bar clips."""
    import numpy as np
    from yt_to_tja.config import DEFAULT_DIFFICULTY_PRESETS
    from yt_to_tja.generator import _assemble_course_from_masks

    # Isolate Pass 4b / 5a / 5c from Viterbi's Beat-4 Ka heuristic so exact monochrome boundaries trigger Pass 5c
    monkeypatch.setattr("yt_to_tja.generator._optimize_colors_viterbi_and_motifs", lambda *a, **kw: 0)

    # 1. Climax Big-Note pair (3000000030000000) hit by Pass 5c monochrome cap must stay same-color (4..4)
    nm = 6
    analysis = _make_synthetic_analysis(num_measures=nm, bpm=140.0, first_beat_sec=0.5)
    analysis.gogo_ranges = [(4, 5)]
    analysis.measure_energies = [0.75] * nm
    for s in analysis.steps:
        s.spectral_centroid = 500.0
        s.high_low_ratio = 0.05
        s.onset_strength = 6.0
        s.rms = 0.75

    # Normal same_cap_fin=12: 11 Dons in bars 0..2 + Beat 1 Don & Beat 3 Ka in bar 3 (so Pass 4b sees <=12 Dons).
    # Pass 5a unifies bar 3's [step 0, step 8] into Big Dons '3' & '3' (13 consecutive Dons -> triggers Pass 5c right on step 8!).
    masks_climax = [
        "1000100010001000",  # 4 hits
        "1000100010001000",  # 8 hits
        "1000100010000000",  # 11 hits
        "1000000010000000",  # pre-Go-Go bar 3: Pass 5a upgrades steps 0 & 8 to same-color Big Notes (#12, #13)
        "1000000010000000",
        "1000000000000000",
    ]
    cfg = ChartConfig(difficulties=["Normal"], drumroll_sensitivity=0.0, big_note_sensitivity=0.9)
    raw_ka = [-0.8] * len(analysis.steps)
    raw_ka[3 * 16 + 8] = 0.95
    raw_ka[4 * 16 + 8] = 0.95
    lines, _, _, _ = _assemble_course_from_masks(
        analysis=analysis,
        preset=DEFAULT_DIFFICULTY_PRESETS["Normal"],
        config=cfg,
        measure_masks=masks_climax,
        roll_events=[],
        balloon_counts=[],
        blocked_indices=set(),
        raw_ka_scores=raw_ka,
        centroid_thresh=1500.0,
        bandwidth_thresh=1400.0,
        hlr_thresh=0.3,
        onsets_arr=np.array([6.0]),
        rms_floor=0.05,
        gogo_ranges=[(4, 5)],
        gogo_measure_set={4, 5},
    )
    meas_lines = [ln[:-1] for ln in lines if ln.endswith(",")]
    bar3 = meas_lines[3]
    bigs_bar3 = [ch for ch in bar3 if ch in ("3", "4")]
    assert len(bigs_bar3) == 2, f"Expected 2 climax Big Notes on pre-Go-Go bar 3, got {bar3!r}"
    assert bigs_bar3 == ["4", "4"], f"Pass 5c should flip the whole climax Big-Note pair to '4'/'4', got {bar3!r}"

    # 2. Drumroll between two monochrome Don groups (within <=16 steps) resets the run in Pass 5c
    nm_r = 7
    an_r = _make_synthetic_analysis(num_measures=nm_r, bpm=140.0, first_beat_sec=0.5)
    an_r.gogo_ranges = []
    an_r.measure_energies = [0.6] * nm_r
    for s in an_r.steps:
        s.spectral_centroid = 500.0
        s.high_low_ratio = 0.05
        s.onset_strength = 6.0
        s.rms = 0.70
    # 6 Kas in bars 0..1 (satisfies Normal's ~29% Ka target so don_bias stays near 0), then 8 Dons in bars 2..3
    # (last at step 60), roll in bar 4 steps 64..70, then 8 Dons starting at step 76 (gap 76 - 60 == 16 <= 16!).
    # Each side has 8 Dons (<=12), combined 16 > 12 -> Pass 5c must reset across the roll and NOT flip post-roll Dons!
    masks_roll = [
        "1000100010001000",  # bar 0: 4 Kas
        "1000100000000000",  # bar 1: 2 Kas
        "1000100010001000",  # bar 2: 4 Dons
        "1000100010001000",  # bar 3: 4 Dons (last at step 60)
        "0000000000001000",  # bar 4: roll 64..70, then Don at step 76
        "1000100010001000",  # bar 5: 4 Dons
        "1000100010000000",  # bar 6: 3 Dons
    ]
    raw_ka_r = [-0.95] * len(an_r.steps)
    for k_pos in (0, 4, 8, 12, 16, 20):
        raw_ka_r[k_pos] = 0.95
    roll_ev = [(4 * 16, 4 * 16 + 6, "5")]
    blocked_r = set(range(4 * 16, 4 * 16 + 7))
    lines_r, _, _, _ = _assemble_course_from_masks(
        analysis=an_r,
        preset=DEFAULT_DIFFICULTY_PRESETS["Normal"],
        config=ChartConfig(difficulties=["Normal"], drumroll_sensitivity=0.5, big_note_sensitivity=0.0),
        measure_masks=masks_roll,
        roll_events=roll_ev,
        balloon_counts=[],
        blocked_indices=blocked_r,
        raw_ka_scores=raw_ka_r,
        centroid_thresh=1500.0,
        bandwidth_thresh=1400.0,
        hlr_thresh=0.3,
        onsets_arr=np.array([6.0]),
        rms_floor=0.05,
        gogo_ranges=[],
        gogo_measure_set=set(),
    )
    meas_r = [ln[:-1] for ln in lines_r if ln.endswith(",")]
    # Bars 5 and 6 (after the roll) must remain all Don ('1'), never flipped by Pass 5c across the roll!
    assert "2" not in meas_r[5] and "2" not in meas_r[6], (
        f"Pass 5c failed to reset monochrome count across drumroll: {meas_r}"
    )

    # 3. Short clip (< 4 measures) obeys the 4-bar Big-Note cap (<= 4 big notes total) even in Pass 5a/5b
    monkeypatch.undo()
    an_short = _make_synthetic_analysis(num_measures=3, bpm=140.0, first_beat_sec=0.5)
    an_short.gogo_ranges = [(1, 2)]
    an_short.measure_energies = [0.95, 0.95, 0.95]
    tja_short, stats_short = generate_tja(
        SongMetadata(title="Short Clip Big Cap", artist="Tester"),
        an_short,
        ChartConfig(difficulties=["Normal", "Oni"], drumroll_sensitivity=0.0, big_note_sensitivity=1.0),
    )
    assert validate_tja(tja_short) == []
    for st in stats_short:
        assert st.big_don + st.big_ka <= 4, f"{st.course} exceeded 4-bar Big-Note cap on 3-bar clip: {st}"


def test_procedural_hard_stamina_chain_cap_and_barline_cluster_dechaining():
    """Verify procedural Hard breaks 25+ note non-stop 8th/16th walls & 1110 | 1110 barline chains at 200 BPM."""
    from yt_to_tja.evaluator import evaluate_tja_namco_quality
    from yt_to_tja.generator import _enforce_procedural_hard_stamina_and_breathing

    # 1. Direct unit check on a 200 BPM 16-step grid with 28-note non-Go-Go wall + Go-Go 1110 | 1110
    nm = 32
    an = _make_synthetic_analysis(num_measures=nm, bpm=200.0, first_beat_sec=0.5)
    gogo_set = set(range(16, 24))
    grid = ["0"] * (nm * 16)
    for m in range(nm - 1):
        b = m * 16
        for s in (0, 2, 4, 6, 8, 10, 12, 14):
            grid[b + s] = "1" if s in (0, 2, 10, 12, 14) else "2"
    # Protected Big Note on bar 4 Beat 1 & intact 3-note 16th cluster on bar 6 Beat 3
    grid[4 * 16 + 0] = "3"
    grid[6 * 16 + 8] = "1"
    grid[6 * 16 + 9] = "1"
    grid[6 * 16 + 10] = "1"
    grid[6 * 16 + 11] = "0"
    # Back-to-back 1110 | 1110 across barline 18 -> 19 inside Go-Go
    grid[18 * 16 + 12] = "1"
    grid[18 * 16 + 13] = "1"
    grid[18 * 16 + 14] = "1"
    grid[18 * 16 + 15] = "0"
    grid[19 * 16 + 0] = "1"
    grid[19 * 16 + 1] = "1"
    grid[19 * 16 + 2] = "1"
    grid[19 * 16 + 3] = "0"
    grid[(nm - 1) * 16 + 0] = "3"

    _enforce_procedural_hard_stamina_and_breathing(grid, an.steps, gogo_set, dom_bpm=200.0, subdivisions=16)

    # Check non-Go-Go <= 8 and Go-Go <= 12 continuous <=0.5b chains
    hits = [i for i, ch in enumerate(grid) if ch in ("1", "2", "3", "4")]
    cur = 1
    max_ng = max_gg = 1
    for k in range(1, len(hits)):
        if hits[k] - hits[k - 1] <= 2:
            cur += 1
        else:
            cur = 1
        if (hits[k] // 16) in gogo_set:
            max_gg = max(max_gg, cur)
        else:
            max_ng = max(max_ng, cur)
    assert max_ng <= 8, f"Procedural Hard non-Go-Go continuous chain exceeded 8 at 200 BPM: {max_ng}"
    assert max_gg <= 12, f"Procedural Hard Go-Go continuous chain exceeded 12 at 200 BPM: {max_gg}"
    assert grid[4 * 16 + 0] == "3"
    assert grid[6 * 16 + 8 : 6 * 16 + 11] == ["1", "1", "1"]
    # Bar 18 Beat 4 must NOT still chain a 16th cluster into Bar 19 Beat 1
    assert not (grid[18 * 16 + 13] in "1234" and grid[19 * 16 + 1] in "1234")

    # 2. Full procedural 200 BPM dense chart passes tightened Hard evaluator rubric checks
    an2 = _make_synthetic_analysis(num_measures=40, bpm=200.0, first_beat_sec=0.5)
    an2.gogo_ranges = [(16, 27)]
    for m in range(40):
        an2.measure_energies[m] = 0.90 if 16 <= m <= 27 else 0.70
    for s in an2.steps:
        s.is_onset_peak = (s.step_index % 2 == 0) or (s.measure_index in range(16, 28) and s.step_index in (1, 9, 13))
        s.onset_strength = 8.5 if s.is_onset_peak else 1.0
        s.rms = 0.85

    tja_text, _ = generate_tja(
        SongMetadata(title="Procedural 200 BPM Hard Breath", artist="Tester"),
        an2,
        ChartConfig(difficulties=["Hard", "Oni"], drumroll_sensitivity=0.0),
    )
    assert validate_tja(tja_text) == []
    rep = evaluate_tja_namco_quality(tja_text)
    by_name = {c.name: c for c in rep.checks}
    assert by_name["Hard Max Continuous 8th/16th Chain (<=0.5b)"].passed, by_name["Hard Max Continuous 8th/16th Chain (<=0.5b)"]
    assert by_name["Hard Phrase Breathing Room (Max <1.5b Streak)"].passed, by_name["Hard Phrase Breathing Room (Max <1.5b Streak)"]


def test_intro_phase_jump_bpmchange_bridges_half_beat_pause():
    """Verify _detect_intro_phase_jump_bpm_change bridges a half-beat breath pause before drum drop
    while ignoring constant-phase and soft legato intros."""
    import numpy as np
    from yt_to_tja.analyzer import _detect_intro_phase_jump_bpm_change

    sr, hop = 22050, 256
    frame_dur = hop / float(sr)
    dur = 60.0
    n_f = int(round(dur / frame_dur))
    times = np.arange(n_f, dtype=np.float64) * frame_dur
    bpm = 140.0
    beat_dur = 60.0 / bpm

    def _pulse(beat_times: np.ndarray, amp_arr: np.ndarray) -> np.ndarray:
        env = np.zeros(n_f, dtype=np.float64)
        for bt, a in zip(beat_times, amp_arr):
            idx = int(round(bt / frame_dur))
            if 0 <= idx < n_f:
                env[idx] = max(env[idx], a)
        return env

    # Case 1: Crisp 140 BPM acoustic intro [0.85..11.2s] -> half-beat (+0.214s) breath pause -> 140 BPM rock [13.06..59s]
    intro_bt = np.arange(0.85, 11.2, beat_dur)
    main_bt = np.arange(0.85 + 7 * 4 * beat_dur + 0.5 * beat_dur, dur - 0.5, beat_dur)
    all_bt = np.concatenate([intro_bt, main_bt])
    all_w = np.concatenate([np.full(len(intro_bt), 0.70), np.full(len(main_bt), 1.0)])
    full_n = _pulse(all_bt, all_w)
    perc_n = _pulse(main_bt, np.ones(len(main_bt)))
    tempo_env = 0.60 * perc_n + 0.40 * full_n
    rms = np.where(times < 12.2, 0.55, 0.85)

    res = _detect_intro_phase_jump_bpm_change(tempo_env, full_n, perc_n, rms, sr, hop, bpm, dur)
    assert res is not None, "Expected phase-jump bridge for 0.5-beat breath pause before drum drop"
    bpm_main, intro_origin, bpm_changes, mstarts, total_m, _ = res
    assert 139.0 <= bpm_main <= 141.0
    assert len(bpm_changes) == 2, f"Expected single bridge measure + return #BPMCHANGE, got {bpm_changes}"
    m_bridge, m_main = sorted(bpm_changes.keys())
    assert m_main == m_bridge + 1
    assert abs(bpm_changes[m_main] - bpm_main) < 0.05
    # Main section start must land squarely on main_bt's phase!
    t_main = mstarts[m_main]
    main_phase_err = abs(((t_main - main_bt[0] + 0.5 * beat_dur) % beat_dur) - 0.5 * beat_dur)
    assert main_phase_err < 0.045, f"Main phase missed after bridge: err={main_phase_err:.4f}s"
    # Intro start must align with intro phase!
    intro_phase_err = abs(((intro_origin - intro_bt[0] + 0.5 * beat_dur) % beat_dur) - 0.5 * beat_dur)
    assert intro_phase_err < 0.045, f"Intro phase missed: err={intro_phase_err:.4f}s"

    # Case 2: Constant-phase 140 BPM track -> MUST return None!
    const_bt = np.arange(0.85, dur - 0.5, beat_dur)
    full_const = _pulse(const_bt, np.ones_like(const_bt))
    perc_const = _pulse(const_bt[const_bt >= 12.5], np.ones(int(np.sum(const_bt >= 12.5))))
    tempo_const = 0.60 * perc_const + 0.40 * full_const
    assert _detect_intro_phase_jump_bpm_change(tempo_const, full_const, perc_const, rms, sr, hop, bpm, dur) is None


def test_waveform_attack_phase_refinement():
    """Verify _refine_phase_with_waveform_attack corrects an early onset-lagged phi onto crisp 5ms transients."""
    import numpy as np
    from yt_to_tja.analyzer import _compute_waveform_attack_env, _refine_phase_with_waveform_attack

    sr = 22050
    dur = 20.0
    bpm = 140.0
    beat_dur = 60.0 / bpm
    y = np.zeros(int(sr * dur), dtype=np.float32)
    true_phi = 0.225
    # Crisp 20ms percussive bursts placed directly at true_phi + k * beat_dur
    burst_len = int(0.020 * sr)
    t_b = np.arange(burst_len, dtype=np.float32) / float(sr)
    burst = np.exp(-t_b / 0.008) * np.sin(2.0 * np.pi * 180.0 * t_b)
    for bt in np.arange(true_phi, dur - 0.5, beat_dur):
        idx = int(round(bt * sr))
        if idx + burst_len <= len(y):
            y[idx : idx + burst_len] += burst

    att_env, att_dt = _compute_waveform_attack_env(y, sr)
    # Simulate ONSET_LATENCY_COMP_SEC pushing phi ~22ms too early
    early_phi = (true_phi - 0.022) % beat_dur
    refined_phi, delta = _refine_phase_with_waveform_attack(att_env, att_dt, bpm, early_phi)
    err = abs(((refined_phi - true_phi + 0.5 * beat_dur) % beat_dur) - 0.5 * beat_dur)
    assert delta > 0.015, f"Expected positive correction toward true attack, got delta={delta:.4f}s"
    assert err < 0.006, f"Expected refined phase within 6ms of true attack, got err={err:.4f}s"


def test_live_rubato_beat_grid_tracks_ritardando_and_skips_constant_bpm():
    """Verify _detect_live_rubato_beat_grid tracks >6% orchestral tempo swings and never fires on constant BPM."""
    import numpy as np
    from scipy.ndimage import gaussian_filter1d
    from yt_to_tja.analyzer import _detect_live_rubato_beat_grid

    sr, hop = 22050, 256
    frame_dur = hop / float(sr)
    dur = 180.0
    n_f = int(round(dur / frame_dur))

    def _pulse(beat_times: np.ndarray) -> np.ndarray:
        env = np.zeros(n_f, dtype=np.float64)
        for bt in beat_times:
            idx = int(round(bt / frame_dur))
            if 0 <= idx < n_f:
                env[idx] = 1.0
        return gaussian_filter1d(env, sigma=0.85)

    # Case 1: Live rubato curve sweeping 164 -> 154 -> 166 BPM over 180s
    t = 0.75
    true_beats = []
    while t < dur - 0.5:
        true_beats.append(t)
        frac = t / dur
        local_bpm = 164.0 if frac < 0.25 else (154.0 if frac < 0.72 else 166.0)
        t += 60.0 / local_bpm
    true_beats_arr = np.array(true_beats, dtype=np.float64)
    env_rub = _pulse(true_beats_arr)
    m_dur_0 = 4.0 * (60.0 / 164.0)
    const_starts = [0.75 + m * m_dur_0 for m in range(int(dur / m_dur_0))]

    res = _detect_live_rubato_beat_grid(env_rub, sr, hop, 164.0, const_starts, {}, dur)
    assert res is not None, "Expected _detect_live_rubato_beat_grid to track 164->150->166 BPM swing"
    init_bpm, bpm_changes, new_starts, _ = res
    assert len(bpm_changes) >= 2
    assert any(v < 156.0 for v in bpm_changes.values()), f"Expected slow bridge <=156 BPM, got {bpm_changes}"

    # Verify tracked beats stay within 45ms median error against ground truth
    grid_beats = []
    cb = init_bpm
    for m, ms_t in enumerate(new_starts):
        if m in bpm_changes:
            cb = bpm_changes[m]
        for k in range(4):
            bt_k = ms_t + k * (60.0 / cb)
            if 2.0 <= bt_k <= dur - 2.0:
                grid_beats.append(bt_k)
    med_abs = float(np.median([np.min(np.abs(true_beats_arr - gb)) for gb in grid_beats]))
    assert med_abs < 0.045, f"Rubato grid median error too high: {med_abs:.4f}s"

    # Case 2: Constant 164 BPM track -> MUST return None!
    const_bt = np.arange(0.75, dur - 0.5, 60.0 / 164.0)
    env_const = _pulse(const_bt)
    assert _detect_live_rubato_beat_grid(env_const, sr, hop, 164.0, const_starts, {}, dur) is None


def test_preview_html_chunks_long_200bar_svg_and_guards_malformed_measure():
    """render_tja_preview_html keeps every <svg> <= 30,000px on 200-bar charts and survives #MEASURE 4/0."""
    import re
    from yt_to_tja.visualizer import render_tja_preview_html

    lines = [
        "TITLE:Long 200-Bar Song",
        "SUBTITLE:--Tester",
        "BPM:160.00",
        "WAVE:audio.ogg",
        "OFFSET:-1.000",
        "DEMOSTART:15.00",
        "GENRE:Variety",
        "SCOREMODE:2",
        "",
        "COURSE:Oni",
        "LEVEL:9",
        "BALLOON:",
        "SCOREINIT:340,1000",
        "SCOREDIFF:90",
        "",
        "#START",
    ]
    for m in range(200):
        if m == 10:
            lines.append("#MEASURE 4/0")  # Malformed denominator must NOT crash with ZeroDivisionError!
        if m == 32:
            lines.append("#GOGOSTART")
        if m == 64:
            lines.append("#GOGOEND")
        if m == 63:
            # Roll crossing chunk boundary (measure 63 -> 64)
            lines.append("5000000000000000,")
        elif m == 64:
            lines.append("0000800010201020,")
        else:
            lines.append("1020112010201000,")
    lines.extend(["#END", ""])
    tja_text = "\n".join(lines)

    rendered = render_tja_preview_html(tja_text, course="Oni")
    widths = [int(w) for w in re.findall(r'<svg[^>]*\bwidth="(\d+)"', rendered)]
    assert len(widths) >= 4, f"Expected chunked <svg> blocks for 200 measures, got {len(widths)} ({widths})"
    assert all(w <= 30000 for w in widths), f"Found oversized <svg> exceeding 30,000px: {widths}"
    assert sum(widths) == 200 * 240
    assert "taiko-playhead" in rendered
    assert "taiko-active-bar" in rendered


def test_ultra_short_high_bpm_balloon_stays_within_hps_ceiling():
    """Very short high-BPM balloons must clamp down to 1 hit so HPS never violates evaluator ceilings."""
    from yt_to_tja.config import DEFAULT_DIFFICULTY_PRESETS
    from yt_to_tja.rhythm import _compute_balloon_hits

    for course, dur_sec, ceiling in (
        ("Easy", 0.25, 6.5),
        ("Easy", 0.30, 6.5),
        ("Normal", 0.20, 8.5),
        ("Hard", 0.15, 11.5),
    ):
        hits = _compute_balloon_hits(dur_sec, DEFAULT_DIFFICULTY_PRESETS[course])
        assert hits == 1, f"Expected 1 hit for {course} {dur_sec}s balloon, got {hits}"
        assert hits / dur_sec <= ceiling


def test_validator_balloon_mismatch_mentions_kusudama():
    """Validator BALLOON mismatch error must clarify that both '7' and '9' count toward BALLOON:."""
    tja = "\n".join(
        [
            "TITLE:Kusudama Check",
            "BPM:140.00",
            "WAVE:audio.ogg",
            "OFFSET:0.000",
            "COURSE:Easy",
            "LEVEL:3",
            "BALLOON:",
            "#START",
            "9000000080000000,",
            "#END",
        ]
    )
    errs = validate_tja(tja)
    assert errs, "Expected BALLOON count mismatch error for kusudama '9'"
    assert any("kusudama" in e.lower() and "'7'/'9'" in e for e in errs), f"Unexpected errors: {errs}"










