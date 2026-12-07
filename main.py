#!/usr/bin/env python3
"""YT-to-TJA CLI entrypoint.

Usage:
    python main.py --url "https://www.youtube.com/watch?v=..."
    python main.py --input path/to/song.wav --title "My Track" --artist "Me"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from yt_to_tja.config import (
    ALL_DIFFICULTY_ORDER,
    CHART_STYLES,
    CREATIVITY_LEVELS,
    ChartConfig,
    DEFAULT_OPENTAIKO_SONGS_DIR,
    DIFFICULTY_ORDER,
    STEM_MODES,
)
from yt_to_tja.evaluator import evaluate_tja_namco_quality
from yt_to_tja.pipeline import run_pipeline
from yt_to_tja.utils import DependencyError, format_tja_offset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yt-to-tja",
        description="Convert a YouTube URL (or local audio file) into a playable Taiko no Tatsujin (.ogg + .tja) song folder.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--url",
        type=str,
        help="YouTube video URL to download and convert.",
    )
    source.add_argument(
        "--input",
        type=Path,
        help="Path to a local audio file (.wav, .mp3, .ogg, .flac, .m4a) to convert instead of downloading from YouTube.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Base output directory where the song folder and .zip will be created (default: ./output).",
    )
    parser.add_argument(
        "--difficulties",
        nargs="+",
        choices=list(ALL_DIFFICULTY_ORDER),
        default=list(DIFFICULTY_ORDER),
        help="Difficulties to generate in chart.tja (default: Easy Normal Hard Oni; optional: Edit).",
    )
    parser.add_argument(
        "--style",
        type=str,
        choices=list(CHART_STYLES),
        default="Arcade Fun",
        help="Charting style: 'Arcade Fun', 'ML Transformer' (neural model trained on Namco charts), 'Stream Heavy', or 'Strict Spectral' (default: 'Arcade Fun').",
    )
    parser.add_argument(
        "--creativity",
        type=str,
        choices=list(CREATIVITY_LEVELS),
        default="Balanced",
        help="Unified creativity preset for ML & procedural generators: 'Safe', 'Balanced' (default), or 'Creative'.",
    )
    parser.add_argument(
        "--ml-model",
        type=Path,
        default=None,
        help="Optional path to a trained TaikoChartTransformer .pt checkpoint (used with --style 'ML Transformer').",
    )
    parser.add_argument(
        "--ml-temperature",
        type=float,
        default=None,
        help="Optional explicit sampling temperature override for 'ML Transformer' (default: controlled by --creativity preset).",
    )
    parser.add_argument(
        "--stem-mode",
        type=str,
        choices=list(STEM_MODES),
        default="demucs",
        help="Stem separation mode: 'demucs' (High Quality 4-stem vocals/drums/bass/other with HPSS fallback) or 'fast' (HPSS CPU-only) (default: 'demucs').",
    )
    parser.add_argument(
        "--no-gogo",
        action="store_true",
        help="Disable automatic #GOGOSTART / #GOGOEND climax sections.",
    )
    parser.add_argument(
        "--sensitivity",
        type=float,
        default=0.5,
        help="Onset sensitivity from 0.0 (sparse) to 1.0 (dense) (default: 0.5).",
    )
    parser.add_argument(
        "--big-note-sensitivity",
        type=float,
        default=0.5,
        help="Peak accent sensitivity for Big Don/Ka notes from 0.0 to 1.0 (default: 0.5).",
    )
    parser.add_argument(
        "--drumroll-sensitivity",
        type=float,
        default=0.5,
        help="Sustained high-energy drumroll sensitivity from 0.0 (off) to 1.0 (frequent) (default: 0.5).",
    )
    parser.add_argument(
        "--bpm",
        type=float,
        default=None,
        help="Optional manual BPM override (skips auto-tempo estimation).",
    )
    parser.add_argument(
        "--offset-adjust",
        type=float,
        default=0.0,
        help="Fine-tune offset adjustment in seconds (positive shifts chart later / more negative OFFSET).",
    )
    parser.add_argument(
        "--title",
        type=str,
        default=None,
        help="Override song TITLE metadata and folder name.",
    )
    parser.add_argument(
        "--artist",
        type=str,
        default=None,
        help="Override song SUBTITLE / artist metadata.",
    )
    parser.add_argument(
        "--genre",
        type=str,
        default="Variety",
        help="TJA GENRE header (default: Variety).",
    )
    parser.add_argument(
        "--cookies",
        type=Path,
        default=None,
        help="Optional Netscape-format cookies.txt file for authenticated YouTube downloads.",
    )
    parser.add_argument(
        "--cookies-from-browser",
        type=str,
        default=None,
        help="Optional browser name (e.g., chrome, firefox, edge) to load YouTube cookies from.",
    )
    parser.add_argument(
        "--no-zip",
        action="store_true",
        help="Skip creating a .zip archive of the resulting song folder.",
    )
    parser.add_argument(
        "--install-dir",
        type=Path,
        default=None,
        help="OpenTaiko Songs folder to copy the finished track into (default: auto-copy to OpenTaiko Hub '11 My Songs' when using default --output-dir).",
    )
    parser.add_argument(
        "--no-install",
        action="store_true",
        help="Skip auto-copying the finished track to OpenTaiko Hub's '11 My Songs' folder.",
    )
    parser.add_argument(
        "--eval",
        dest="run_eval",
        action="store_true",
        help="Run the automated 125-song Namco Quality Rubric evaluator on the generated chart.tja.",
    )
    return parser


def _cli_progress(fraction: float, message: str) -> None:
    pct = int(round(fraction * 100))
    print(f"[{pct:3d}%] {message}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = ChartConfig(
        difficulties=list(args.difficulties),
        chart_style=args.style,
        creativity=args.creativity,
        stem_mode=args.stem_mode,
        enable_gogo_time=not args.no_gogo,
        sensitivity=max(0.0, min(1.0, args.sensitivity)),
        big_note_sensitivity=max(0.0, min(1.0, args.big_note_sensitivity)),
        drumroll_sensitivity=max(0.0, min(1.0, args.drumroll_sensitivity)),
        bpm_override=args.bpm,
        offset_adjust_sec=args.offset_adjust,
        genre=args.genre,
        ml_model_path=args.ml_model,
        ml_temperature=(
            max(0.0, min(2.0, args.ml_temperature))
            if args.ml_temperature is not None
            else None
        ),
    )

    resolved_install_dir: Optional[Path] = None
    if not args.no_install:
        if args.install_dir is not None:
            resolved_install_dir = args.install_dir
        elif args.output_dir == Path("output") and DEFAULT_OPENTAIKO_SONGS_DIR.exists():
            resolved_install_dir = DEFAULT_OPENTAIKO_SONGS_DIR

    try:
        result = run_pipeline(
            url=args.url,
            input_audio=args.input,
            output_base_dir=args.output_dir,
            config=config,
            title_override=args.title,
            artist_override=args.artist,
            cookies_file=args.cookies,
            cookies_from_browser=args.cookies_from_browser,
            create_zip=not args.no_zip,
            install_dir=resolved_install_dir,
            progress_callback=_cli_progress,
        )
    except DependencyError as exc:
        print(f"\n[ERROR] Missing dependency:\n{exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1

    print("\n=== YT-to-TJA Conversion Complete ===")
    print(f"  Title:       {result.metadata.title}")
    print(f"  Artist:      {result.metadata.artist}")
    print(f"  Style:       {config.chart_style} (Creativity: {config.creativity}, Go-Go Time: {'ON' if config.enable_gogo_time else 'OFF'})")
    print(f"  Stems:       {result.analysis.stem_backend.upper()} (requested: {config.stem_mode})")
    print(f"  Duration:    {result.analysis.duration_sec:.2f}s")
    print(f"  BPM:         {result.analysis.bpm:.2f}")
    print(f"  First Beat:  {result.analysis.first_beat_sec:.3f}s")
    print(f"  TJA Offset:  {format_tja_offset(result.analysis.offset_sec)}s")
    print(f"  Demo Start:  {result.analysis.demo_start_sec:.2f}s")
    print(f"  Folder:      {result.output_dir}")
    print(f"  Audio:       {result.audio_path}")
    print(f"  Chart:       {result.tja_path}")
    if result.zip_path:
        print(f"  Zip Archive: {result.zip_path}")
    if result.installed_dir:
        print(f"  OpenTaiko:   {result.installed_dir}")

    print("\n  Generated Courses:")
    print(
        f"  {'Course':<8} {'Lv':>2} {'Meas':>5} {'Don':>5} {'Ka':>5} {'BigD':>5} {'BigK':>5} "
        f"{'Rolls':>5} {'Total':>6} {'NPS':>6} {'GoGo':>5} {'Clusters':>8}  Balance"
    )
    for st in result.course_stats:
        print(
            f"  {st.course:<8} {st.level:>2} {st.measures:>5} {st.don:>5} {st.ka:>5} "
            f"{st.big_don:>5} {st.big_ka:>5} {st.drumrolls:>5} {st.total_notes:>6} "
            f"{st.notes_per_second:>6.2f} {st.gogo_measures:>5} {st.pattern_clusters:>8}  {st.don_ka_ratio}"
        )

    if args.run_eval:
        report = evaluate_tja_namco_quality(result.tja_content)
        passed_cnt = sum(1 for c in report.checks if c.passed)
        status_txt = "PASS" if report.passed else "NEEDS WORK"
        print(f"\n=== Namco Quality Rubric: {report.score:.1f}/100 ({status_txt}, {passed_cnt}/{len(report.checks)} checks) ===")
        for chk in report.checks:
            mark = "PASS" if chk.passed else "FAIL"
            print(f"  [{mark}] {chk.category:<18} | {chk.name:<38} | {chk.value:<18} (target: {chk.target})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
