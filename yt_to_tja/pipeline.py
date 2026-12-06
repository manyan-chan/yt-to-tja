"""End-to-end orchestration pipeline for YT-to-TJA."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from yt_to_tja.analyzer import analyze_audio
from yt_to_tja.config import ChartConfig, PipelineResult
from yt_to_tja.downloader import download_youtube_audio, prepare_local_audio
from yt_to_tja.generator import generate_tja, validate_tja
from yt_to_tja.utils import check_ffmpeg, install_song_folder, zip_song_folder

CHART_FILENAME = "chart.tja"
ProgressCallback = Callable[[float, str], None]


def run_pipeline(
    url: Optional[str] = None,
    input_audio: Optional[Path] = None,
    output_base_dir: Path = Path("output"),
    config: Optional[ChartConfig] = None,
    title_override: Optional[str] = None,
    artist_override: Optional[str] = None,
    cookies_file: Optional[Path] = None,
    cookies_from_browser: Optional[str] = None,
    create_zip: bool = True,
    install_dir: Optional[Path] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> PipelineResult:
    """Execute the full YT-to-TJA pipeline from YouTube URL or local audio file.

    Steps:
      1. Verify FFmpeg and extract/convert audio strictly to 44100 Hz stereo audio.ogg.
      2. Analyze audio.ogg with librosa (BPM, offset, 16th-note onset & spectral features).
      3. Generate multi-difficulty OpenTaiko/TJAPlayer3 chart.tja and validate syntax.
      4. Optionally zip the song folder for instant simulator import.
    """
    if not url and not input_audio:
        raise ValueError("Either a YouTube URL (--url) or a local audio path (--input) must be provided.")
    if url and input_audio:
        raise ValueError("Please provide either a YouTube URL or a local audio file, not both.")

    check_ffmpeg()
    config = config or ChartConfig()
    output_base_dir = Path(output_base_dir)

    if url:
        metadata, song_dir, audio_path = download_youtube_audio(
            url=url,
            output_base_dir=output_base_dir,
            title_override=title_override,
            artist_override=artist_override,
            cookies_file=cookies_file,
            cookies_from_browser=cookies_from_browser,
            progress_callback=progress_callback,
        )
    else:
        metadata, song_dir, audio_path = prepare_local_audio(
            input_audio_path=Path(input_audio),  # type: ignore[arg-type]
            output_base_dir=output_base_dir,
            title_override=title_override,
            artist_override=artist_override,
            progress_callback=progress_callback,
        )

    analysis = analyze_audio(
        audio_path=audio_path,
        config=config,
        progress_callback=progress_callback,
    )
    metadata.duration_sec = analysis.duration_sec

    if config.chart_style == "ML Transformer":
        if progress_callback:
            progress_callback(0.82, "Generating multi-difficulty chart.tja with ML Transformer...")
        from yt_to_tja.ml.inference import generate_tja_ml

        tja_content, course_stats = generate_tja_ml(
            audio_path=audio_path,
            metadata=metadata,
            analysis=analysis,
            config=config,
            model_path=config.ml_model_path,
            temperature=config.ml_temperature,
        )
    else:
        if progress_callback:
            progress_callback(0.82, "Generating multi-difficulty OpenTaiko / TJAPlayer3 chart.tja...")

        tja_content, course_stats = generate_tja(
            metadata=metadata,
            analysis=analysis,
            config=config,
        )

    validation_errors = validate_tja(tja_content)
    if validation_errors:
        joined = "\n  - ".join(validation_errors[:10])
        raise RuntimeError(f"Generated TJA failed internal syntax validation:\n  - {joined}")

    tja_path = song_dir / CHART_FILENAME
    tja_path.write_text(tja_content, encoding="utf-8")

    zip_path: Optional[Path] = None
    if create_zip:
        if progress_callback:
            progress_callback(0.92, "Packaging song folder into .zip archive...")
        zip_path = zip_song_folder(song_dir)

    installed_dir: Optional[Path] = None
    if install_dir is not None:
        if progress_callback:
            progress_callback(0.96, f"Copying song folder to {install_dir}...")
        installed_dir = install_song_folder(song_dir, Path(install_dir))

    if progress_callback:
        progress_callback(1.0, "Done! Song folder and chart.tja are ready.")

    return PipelineResult(
        metadata=metadata,
        analysis=analysis,
        output_dir=song_dir,
        audio_path=audio_path,
        tja_path=tja_path,
        zip_path=zip_path,
        tja_content=tja_content,
        course_stats=course_stats,
        installed_dir=installed_dir,
    )
