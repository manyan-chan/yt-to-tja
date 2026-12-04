"""Data models and configuration defaults for YT-to-TJA."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


DIFFICULTY_ORDER = ("Easy", "Normal", "Hard", "Oni")

STEM_MODES = (
    "demucs",  # High Quality: Demucs (htdemucs) 4-stem separation (vocals, drums, bass, other) with HPSS fallback
    "fast",    # Fast / CPU-only: librosa STFT HPSS harmonic-percussive separation
)

CHART_STYLES = (
    "Arcade Fun",       # Namco/OpenTaiko-inspired readable patterns, phrasing, Go-Go Time, breathing room
    "Stream Heavy",     # Higher 16th-note burst density and lively Oni-style streams
    "Strict Spectral",  # Pure spectral onset-to-note mapping without pattern sculpting
)


@dataclass(frozen=True)
class DifficultyPreset:
    """Heuristics parameters for a single Taiko difficulty course."""

    name: str
    default_level: int
    # Allowed 16th-note step indices within a 16-step 4/4 measure (0..15)
    allowed_steps: tuple[int, ...]
    # Minimum spacing in 16th-note steps between consecutive regular notes
    min_step_gap: int
    # Base percentile threshold (0..100) for onset strength; higher = fewer notes
    onset_percentile: float
    # Percentile threshold for Big notes (3 / 4)
    big_note_percentile: float
    # Minimum sustained high-energy length (in 16th-note steps) to emit a drumroll
    min_roll_steps: int
    # Minimum gap (in 16th-note steps) between drumrolls
    roll_cooldown_steps: int
    # Maximum consecutive tight-cluster notes before forcing a breathing rest
    max_cluster_len: int
    # Maximum consecutive tight-cluster notes during Go-Go Time climax sections
    max_gogo_cluster_len: int
    # Standard OpenTaiko / TJAPlayer3 scoring defaults
    score_init: int
    score_diff: int
    # Empirical official Namco Don proportion target (Easy ~78%, Normal ~72%, Hard ~63%, Oni ~57%)
    target_don_ratio: float = 0.62
    # Target notes per active measure (Verse -> Go-Go)
    target_verse_npm: float = 4.0
    target_gogo_npm: float = 5.5
    # Balloon hits per second when generating balloons (7...8)
    balloon_hps: float = 6.0


DEFAULT_DIFFICULTY_PRESETS: Dict[str, DifficultyPreset] = {
    "Easy": DifficultyPreset(
        name="Easy",
        default_level=3,
        allowed_steps=(0, 4, 8, 12),
        min_step_gap=4,
        onset_percentile=68.0,
        big_note_percentile=84.0,
        min_roll_steps=8,
        roll_cooldown_steps=48,
        max_cluster_len=2,
        max_gogo_cluster_len=3,
        score_init=400,
        score_diff=120,
        target_don_ratio=0.78,
        target_verse_npm=2.0,
        target_gogo_npm=2.8,
        balloon_hps=4.0,
    ),
    "Normal": DifficultyPreset(
        name="Normal",
        default_level=5,
        allowed_steps=(0, 2, 4, 6, 8, 10, 12, 14),
        min_step_gap=2,
        onset_percentile=56.0,
        big_note_percentile=85.0,
        min_roll_steps=8,
        roll_cooldown_steps=44,
        max_cluster_len=3,
        max_gogo_cluster_len=4,
        score_init=500,
        score_diff=150,
        target_don_ratio=0.72,
        target_verse_npm=3.8,
        target_gogo_npm=4.8,
        balloon_hps=5.5,
    ),
    "Hard": DifficultyPreset(
        name="Hard",
        default_level=6,
        allowed_steps=tuple(range(16)),
        min_step_gap=1,
        onset_percentile=46.0,
        big_note_percentile=85.0,
        min_roll_steps=8,
        roll_cooldown_steps=40,
        max_cluster_len=3,
        max_gogo_cluster_len=3,
        score_init=600,
        score_diff=180,
        target_don_ratio=0.60,
        target_verse_npm=5.2,
        target_gogo_npm=6.4,
        balloon_hps=8.5,
    ),
    "Oni": DifficultyPreset(
        name="Oni",
        default_level=7,
        allowed_steps=tuple(range(16)),
        min_step_gap=1,
        onset_percentile=36.0,
        big_note_percentile=84.0,
        min_roll_steps=8,
        roll_cooldown_steps=36,
        max_cluster_len=5,
        max_gogo_cluster_len=8,
        score_init=700,
        score_diff=210,
        target_don_ratio=0.56,
        target_verse_npm=6.8,
        target_gogo_npm=9.6,
        balloon_hps=9.5,
    ),
}


@dataclass
class ChartConfig:
    """User-configurable parameters for chart generation."""

    difficulties: List[str] = field(default_factory=lambda: list(DIFFICULTY_ORDER))
    # Charting style controlling fun-factor pattern sculpting
    chart_style: str = "Arcade Fun"
    # Stem separation mode: "demucs" (High Quality 4-stem with HPSS fallback) or "fast" (HPSS CPU-only)
    stem_mode: str = "demucs"
    # Enable automatic #GOGOSTART / #GOGOEND climax sections on chorus/drops
    enable_gogo_time: bool = True
    # Sensitivity from 0.0 (sparse / strict) to 1.0 (dense / sensitive); 0.5 is balanced
    sensitivity: float = 0.5
    # Big-note accent sensitivity from 0.0 (rare) to 1.0 (frequent); 0.5 is balanced
    big_note_sensitivity: float = 0.5
    # Drumroll sensitivity from 0.0 (disabled/rare) to 1.0 (frequent); 0.5 is balanced
    drumroll_sensitivity: float = 0.5
    # Optional manual overrides
    bpm_override: Optional[float] = None
    offset_adjust_sec: float = 0.0
    level_overrides: Dict[str, int] = field(default_factory=dict)
    genre: str = "Variety"
    subdivisions_per_measure: int = 16


@dataclass
class SongMetadata:
    """Metadata extracted from YouTube or provided for a local audio file."""

    title: str
    artist: str = "Unknown Artist"
    source_url: str = ""
    thumbnail_url: Optional[str] = None
    thumbnail_path: Optional[Path] = None
    duration_sec: float = 0.0


@dataclass
class GridStepFeature:
    """Audio features sampled at a single 16th-note grid subdivision."""

    measure_index: int
    step_index: int  # 0..15 within a 4/4 measure
    time_sec: float
    onset_strength: float
    is_onset_peak: bool
    rms: float
    spectral_centroid: float
    spectral_bandwidth: float
    high_low_ratio: float
    # Optional HPSS / Demucs per-stem features (0..1 normalized)
    perc_onset: float = 0.0
    harm_onset: float = 0.0
    kick_energy: float = 0.0
    snare_energy: float = 0.0
    melody_brightness: float = 0.5
    vocal_onset: float = 0.0
    vocal_rms: float = 0.0
    vocal_pitch_jump: float = 0.0
    other_onset: float = 0.0
    active_layer: str = "mixed"  # "vocals", "instrumental", or "mixed"


@dataclass
class AnalysisResult:
    """Full rhythmic and spectral analysis extracted from audio.ogg."""

    bpm: float
    first_beat_sec: float
    offset_sec: float  # Negative when first beat occurs after 0.0s
    demo_start_sec: float
    duration_sec: float
    sample_rate: int
    num_measures: int
    subdivisions_per_measure: int
    steps: List[GridStepFeature]
    # Measure-level normalized energy (0.0..1.0) and detected high-energy chorus spans [(start_m, end_m)]
    measure_energies: List[float] = field(default_factory=list)
    gogo_ranges: List[Tuple[int, int]] = field(default_factory=list)
    # Optional mid-song #BPMCHANGE corrections {measure_index: new_bpm} for drifting live/acoustic tracks
    measure_bpm_changes: Dict[int, float] = field(default_factory=dict)
    # Musical phrase self-similarity: for measure m, best prior matching measure index & cosine similarity
    measure_similar_ref: List[Optional[int]] = field(default_factory=list)
    measure_similar_score: List[float] = field(default_factory=list)
    # All-pairs phrase cluster IDs (e.g., Chorus 1 & Chorus 2 share the same group ID; -1 = ungrouped)
    phrase_group_ids: List[int] = field(default_factory=list)
    # Within-measure symmetry: cosine similarity between first half (0..7) and second half (8..15)
    measure_half_similarity: List[float] = field(default_factory=list)
    # Per-measure triplet detection (True when 12-step triplet grid clearly beats 16-step straight grid)
    measure_is_triplet: List[bool] = field(default_factory=list)
    # Optional 12-step features for measures detected as triplets: {measure_index: [12 GridStepFeature]}
    triplet_steps: Dict[int, List[GridStepFeature]] = field(default_factory=dict)
    # Which separation backend actually ran ("demucs" or "hpss") and per-measure active layer ("vocals"/"instrumental")
    stem_backend: str = "hpss"
    measure_active_layers: List[str] = field(default_factory=list)
    # Summary feature distributions used for adaptive thresholding
    median_centroid: float = 1500.0
    median_bandwidth: float = 1500.0
    rms_percentiles: Dict[int, float] = field(default_factory=dict)
    onset_percentiles: Dict[int, float] = field(default_factory=dict)


@dataclass
class CourseStats:
    """Summary counts and fun-factor diagnostics for a generated difficulty course."""

    course: str
    level: int
    measures: int
    don: int
    ka: int
    big_don: int
    big_ka: int
    drumrolls: int
    total_notes: int
    notes_per_second: float
    gogo_measures: int = 0
    don_ka_ratio: str = "50% / 50%"
    pattern_clusters: int = 0


@dataclass
class PipelineResult:
    """Complete output artifacts produced by YT-to-TJA."""

    metadata: SongMetadata
    analysis: AnalysisResult
    output_dir: Path
    audio_path: Path
    tja_path: Path
    zip_path: Optional[Path]
    tja_content: str
    course_stats: List[CourseStats]
