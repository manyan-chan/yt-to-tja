#!/usr/bin/env python3
"""YT-to-TJA Local Web UI powered by Gradio.

Launch:
    python app.py
    python app.py --port 7860
"""

from __future__ import annotations

import argparse
import html
import inspect
from pathlib import Path
from typing import Any, List, Optional, Tuple

import gradio as gr

from yt_to_tja.config import (
    ALL_DIFFICULTY_ORDER,
    CHART_STYLES,
    CREATIVITY_LEVELS,
    ChartConfig,
    DEFAULT_OPENTAIKO_SONGS_DIR,
    DIFFICULTY_ORDER,
    get_creativity_profile,
)
from yt_to_tja.evaluator import NamcoQualityReport, evaluate_tja_namco_quality
from yt_to_tja.pipeline import run_pipeline
from yt_to_tja.utils import DependencyError, check_ffmpeg, format_tja_offset
from yt_to_tja.visualizer import TAIKO_PREVIEW_SYNC_JS, render_tja_preview_html

DEFAULT_OUTPUT_DIR = Path("output")

CUSTOM_CSS = """
.taiko-banner {
    background: linear-gradient(135deg, #d9381e 0%, #f36f21 48%, #2196f3 100%);
    border-radius: 12px;
    padding: 18px 22px;
    color: #ffffff !important;
    margin-bottom: 12px;
}
.taiko-banner h1, .taiko-banner p {
    color: #ffffff !important;
    margin: 0;
}
.taiko-banner p {
    opacity: 0.94;
    margin-top: 6px;
    font-size: 0.96rem;
}
.taiko-banner code {
    color: #ffffff !important;
    background: rgba(0, 0, 0, 0.24) !important;
    padding: 1px 6px;
    border-radius: 5px;
}
.metric-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
    gap: 10px;
    margin: 6px 0 10px 0;
}
.metric-card {
    background: #181825;
    border: 1px solid #313244;
    border-radius: 10px;
    padding: 10px 12px;
    color: #cdd6f4;
}
.metric-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #a6adc8;
}
.metric-val {
    font-size: 20px;
    font-weight: 700;
    margin-top: 2px;
    color: #ffffff;
}
.rubric-banner {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 14px;
    border-radius: 10px;
    margin-bottom: 8px;
    font-family: sans-serif;
}
.rubric-pass {
    background: #143322;
    border: 1px solid #2ea043;
    color: #d2f4dc;
}
.rubric-warn {
    background: #3a2314;
    border: 1px solid #d97706;
    color: #fde68a;
}
"""


def _render_metrics_html(
    title: str,
    artist: str,
    bpm: float,
    first_beat: float,
    offset_sec: float,
    demo_start: float,
    duration: float,
    gogo_count: int,
) -> str:
    safe_title = html.escape(title or "")
    safe_artist = html.escape(artist or "")
    return (
        f"<div style='font-family:sans-serif;margin-bottom:6px;'>"
        f"<div style='font-size:16px;font-weight:700;'>{safe_title} "
        f"<span style='font-weight:400;opacity:0.75;'>— {safe_artist}</span></div></div>"
        "<div class='metric-grid'>"
        f"<div class='metric-card'><div class='metric-label'>Detected BPM</div><div class='metric-val'>{bpm:.2f}</div></div>"
        f"<div class='metric-card'><div class='metric-label'>TJA OFFSET</div><div class='metric-val'>{format_tja_offset(offset_sec)}s</div></div>"
        f"<div class='metric-card'><div class='metric-label'>First Beat</div><div class='metric-val'>{first_beat:.3f}s</div></div>"
        f"<div class='metric-card'><div class='metric-label'>Demo Start</div><div class='metric-val'>{demo_start:.2f}s</div></div>"
        f"<div class='metric-card'><div class='metric-label'>Duration</div><div class='metric-val'>{duration:.1f}s</div></div>"
        f"<div class='metric-card'><div class='metric-label'>Go-Go Sections</div><div class='metric-val'>{gogo_count}</div></div>"
        "</div>"
    )


def _render_rubric_html(report: NamcoQualityReport) -> str:
    passed_cnt = sum(1 for c in report.checks if c.passed)
    total_cnt = len(report.checks)
    cls = "rubric-pass" if report.passed else "rubric-warn"
    badge = "PASS" if report.passed else "NEEDS WORK"
    return (
        f"<div class='rubric-banner {cls}'>"
        f"<div><strong>Namco Quality Rubric:</strong> {report.score:.1f} / 100 "
        f"<span style='opacity:0.85;'>({passed_cnt}/{total_cnt} checks passed)</span></div>"
        f"<div style='font-weight:700;letter-spacing:0.06em;'>{badge}</div>"
        "</div>"
    )


def _convert_handler(
    source_mode: str,
    youtube_url: str,
    local_audio: Optional[str],
    difficulties: List[str],
    chart_style: str,
    creativity: str,
    stem_mode_label: str,
    enable_gogo: bool,
    sensitivity: float,
    big_note_sensitivity: float,
    drumroll_sensitivity: float,
    ml_temperature: float,
    ml_model_path_str: str,
    bpm_override: Optional[float],
    offset_adjust: float,
    title_override: str,
    artist_override: str,
    genre: str,
    cookies_from_browser: str,
    auto_install_opentaiko: bool,
    install_dir_str: str,
    output_dir_str: str,
    progress: gr.Progress = gr.Progress(),
) -> Tuple[Any, ...]:
    """Run YT-to-TJA pipeline and populate all Gradio preview and download outputs."""
    if not difficulties:
        difficulties = ["Oni"]

    url_arg = youtube_url.strip() if source_mode == "YouTube URL" else None
    local_arg = Path(local_audio) if (source_mode == "Local Audio File" and local_audio) else None

    if not url_arg and not local_arg:
        raise gr.Error(
            "Please paste a YouTube URL (or switch to the Local Audio File tab and upload an audio clip)."
        )

    parsed_bpm: Optional[float] = None
    if bpm_override is not None and float(bpm_override) > 0:
        parsed_bpm = float(bpm_override)

    ml_model_arg: Optional[Path] = None
    if ml_model_path_str and ml_model_path_str.strip():
        ml_model_arg = Path(ml_model_path_str.strip())

    browser_arg = (cookies_from_browser or "").strip()
    if browser_arg.lower() in ("", "none"):
        browser_arg = None

    stem_mode = "fast" if "Fast" in (stem_mode_label or "") else "demucs"
    c_prof = get_creativity_profile(creativity)
    temp_val = max(0.0, min(2.0, float(ml_temperature)))
    temp_override: Optional[float] = (
        None if abs(temp_val - c_prof.ml_temperature) < 1e-4 else temp_val
    )
    config = ChartConfig(
        difficulties=list(difficulties),
        chart_style=chart_style,
        creativity=c_prof.name,
        stem_mode=stem_mode,
        enable_gogo_time=bool(enable_gogo),
        sensitivity=float(sensitivity),
        big_note_sensitivity=float(big_note_sensitivity),
        drumroll_sensitivity=float(drumroll_sensitivity),
        bpm_override=parsed_bpm,
        offset_adjust_sec=float(offset_adjust or 0.0),
        genre=(genre or "Variety").strip(),
        ml_model_path=ml_model_arg,
        ml_temperature=temp_override,
    )

    def _on_progress(frac: float, msg: str) -> None:
        progress(frac, desc=msg)

    install_dir_arg: Optional[Path] = None
    if auto_install_opentaiko and (install_dir_str or "").strip():
        install_dir_arg = Path(install_dir_str.strip())

    try:
        result = run_pipeline(
            url=url_arg,
            input_audio=local_arg,
            output_base_dir=Path(output_dir_str or DEFAULT_OUTPUT_DIR),
            config=config,
            title_override=title_override.strip() or None,
            artist_override=artist_override.strip() or None,
            cookies_from_browser=browser_arg,
            create_zip=True,
            install_dir=install_dir_arg,
            progress_callback=_on_progress,
        )
    except DependencyError as exc:
        raise gr.Error(str(exc)) from exc
    except Exception as exc:
        raise gr.Error(f"Conversion failed: {exc}") from exc

    metrics_html = _render_metrics_html(
        title=result.metadata.title,
        artist=result.metadata.artist,
        bpm=result.analysis.bpm,
        first_beat=result.analysis.first_beat_sec,
        offset_sec=result.analysis.offset_sec,
        demo_start=result.analysis.demo_start_sec,
        duration=result.analysis.duration_sec,
        gogo_count=len(result.analysis.gogo_ranges) if config.enable_gogo_time else 0,
    )

    stats_rows = [
        [
            st.course,
            st.level,
            st.measures,
            st.don,
            st.ka,
            st.big_don,
            st.big_ka,
            st.drumrolls,
            st.total_notes,
            st.notes_per_second,
            st.gogo_measures,
            st.pattern_clusters,
            st.don_ka_ratio,
        ]
        for st in result.course_stats
    ]

    rubric_report = evaluate_tja_namco_quality(result.tja_content)
    rubric_html = _render_rubric_html(rubric_report)
    rubric_rows = [
        [
            chk.category,
            chk.name,
            "PASS" if chk.passed else "FAIL",
            chk.value,
            chk.target,
        ]
        for chk in rubric_report.checks
    ]

    default_preview_course = "Oni" if "Oni" in [s.course for s in result.course_stats] else result.course_stats[-1].course
    lane_html = render_tja_preview_html(result.tja_content, course=default_preview_course)

    thumb_out = str(result.metadata.thumbnail_path) if result.metadata.thumbnail_path and result.metadata.thumbnail_path.exists() else None
    zip_out = str(result.zip_path) if result.zip_path else None
    audio_out = str(result.audio_path)

    installed_note = f" Installed to `{result.installed_dir}`." if result.installed_dir else ""
    status_msg = (
        f"Ready! Generated `{result.output_dir.name}` "
        f"({len(result.course_stats)} courses, Namco Rubric **{rubric_report.score:.1f}/100**, "
        f"44.1kHz stereo `audio.ogg` + OpenTaiko `chart.tja`).{installed_note}"
    )

    return (
        status_msg,
        metrics_html,
        thumb_out,
        audio_out,
        zip_out,
        lane_html,
        gr.update(choices=[s.course for s in result.course_stats], value=default_preview_course),
        stats_rows,
        rubric_html,
        rubric_rows,
        result.tja_content,
        result.tja_content,  # state copy for switching preview course
    )


def _update_lane_preview(tja_content: str, selected_course: str) -> str:
    if not tja_content:
        return "<div style='padding:12px;color:#888;'>Generate a chart to preview its Taiko note lane.</div>"
    return render_tja_preview_html(tja_content, course=selected_course)


def build_demo(output_dir: Path = DEFAULT_OUTPUT_DIR) -> gr.Blocks:
    """Construct the Gradio Blocks application (compatible with Gradio 4.44+, 5.x, and 6.x)."""
    ffmpeg_ok = True
    ffmpeg_warning = ""
    try:
        check_ffmpeg()
    except DependencyError as exc:
        ffmpeg_ok = False
        ffmpeg_warning = str(exc)

    html_supports_js_on_load = "js_on_load" in inspect.signature(gr.HTML.__init__).parameters
    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs: dict[str, Any] = {"title": "YT-to-TJA — YouTube to Taiko Beatmap Generator"}
    if not html_supports_js_on_load and "js" in blocks_params:
        blocks_kwargs["js"] = TAIKO_PREVIEW_SYNC_JS
    if "css" in blocks_params:
        blocks_kwargs["css"] = CUSTOM_CSS
    if "theme" in blocks_params:
        blocks_kwargs["theme"] = gr.themes.Soft(primary_hue="orange", secondary_hue="sky")

    with gr.Blocks(**blocks_kwargs) as demo:
        tja_state = gr.State(value="")
        output_dir_state = gr.State(value=str(output_dir))

        gr.HTML(
            """
            <div class="taiko-banner">
              <h1>🥁 YT-to-TJA — YouTube to Taiko no Tatsujin Chart Generator</h1>
              <p>Convert any YouTube song into a playable OpenTaiko / TJAPlayer3 folder with 44.1 kHz stereo <code>audio.ogg</code> and Arcade-Fun or ML Transformer multi-difficulty <code>chart.tja</code>.</p>
            </div>
            """
        )

        if not ffmpeg_ok:
            gr.Markdown(f"> **Warning — FFmpeg Missing:** {ffmpeg_warning}")

        with gr.Row():
            with gr.Column(scale=5):
                source_mode = gr.Radio(
                    choices=["YouTube URL", "Local Audio File"],
                    value="YouTube URL",
                    label="Audio Source",
                )
                youtube_url = gr.Textbox(
                    label="YouTube URL",
                    placeholder="https://www.youtube.com/watch?v=...",
                    visible=True,
                )
                local_audio = gr.Audio(
                    label="Upload Local Audio (.wav, .mp3, .ogg, .flac, .m4a)",
                    type="filepath",
                    visible=False,
                )

                difficulties = gr.CheckboxGroup(
                    choices=list(ALL_DIFFICULTY_ORDER),
                    value=list(DIFFICULTY_ORDER),
                    label="Difficulties to Generate (incl. Edit / Ura Oni)",
                )

                with gr.Row():
                    chart_style = gr.Radio(
                        choices=list(CHART_STYLES),
                        value="Arcade Fun",
                        label="Charting Style (Fun Factor)",
                        info="Arcade Fun uses procedural Namco motifs; ML Transformer uses the neural model trained on ~3,000 official songs.",
                    )
                    creativity = gr.Radio(
                        choices=list(CREATIVITY_LEVELS),
                        value="Balanced",
                        label="Creativity",
                        info="Safe = tighter & predictable; Balanced = catchy chorus hooks + varied verses; Creative = playful rhythms & wider motif variety.",
                    )
                with gr.Row():
                    stem_mode_radio = gr.Radio(
                        choices=["High Quality (Demucs)", "Fast (HPSS CPU-only)"],
                        value="High Quality (Demucs)",
                        label="Stem Separation Mode",
                        info="Demucs isolates vocals & drums for singing-accurate charting; Fast uses CPU HPSS.",
                    )
                    enable_gogo = gr.Checkbox(
                        value=True,
                        label="Auto Go-Go Time (#GOGOSTART)",
                        info="Highlights chorus / climax measures with Go-Go Time & dynamic density boost.",
                    )

                with gr.Row(visible=False) as ml_options_row:
                    ml_temperature = gr.Slider(
                        minimum=0.0,
                        maximum=1.5,
                        step=0.01,
                        value=0.95,
                        label="ML Sampling Temperature Override",
                        info="Auto-synced with Creativity (Safe 0.78 / Balanced 0.95 / Creative 1.08); drag manually to override.",
                    )
                    ml_model_path = gr.Textbox(
                        label="ML Checkpoint Path (optional)",
                        placeholder="models/taiko_transformer_best.pt",
                        value="",
                    )

                sensitivity = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    step=0.05,
                    value=0.50,
                    label="Note Density / Onset Sensitivity",
                    info="Higher = more notes across all difficulties.",
                )
                with gr.Row():
                    big_note_sensitivity = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        step=0.05,
                        value=0.50,
                        label="Big Note Accent Sensitivity (3 / 4)",
                    )
                    drumroll_sensitivity = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        step=0.05,
                        value=0.50,
                        label="Drumroll Sensitivity (5 — 8)",
                    )

                with gr.Accordion("Advanced Timing, Auth & Metadata Overrides", open=False):
                    with gr.Row():
                        bpm_override = gr.Number(
                            label="Manual BPM Override (0 = Auto)",
                            value=0,
                            precision=2,
                        )
                        offset_adjust = gr.Slider(
                            minimum=-0.50,
                            maximum=0.50,
                            step=0.005,
                            value=0.0,
                            label="Offset Fine-Tune (seconds)",
                        )
                    with gr.Row():
                        title_override = gr.Textbox(label="Custom Song Title (optional)")
                        artist_override = gr.Textbox(label="Custom Artist / Subtitle (optional)")
                    with gr.Row():
                        genre = gr.Textbox(label="Genre Header", value="Variety")
                        cookies_from_browser = gr.Dropdown(
                            choices=["None", "chrome", "edge", "firefox", "brave", "opera"],
                            value="None",
                            allow_custom_value=True,
                            label="YouTube Cookies From Browser",
                            info="Optional browser profile for age-restricted or login-gated YouTube videos.",
                        )
                    with gr.Row():
                        auto_install_opentaiko = gr.Checkbox(
                            value=DEFAULT_OPENTAIKO_SONGS_DIR.exists(),
                            label="Auto-put into OpenTaiko Hub (11 My Songs)",
                        )
                        install_dir_input = gr.Textbox(
                            label="OpenTaiko Songs Destination",
                            value=str(DEFAULT_OPENTAIKO_SONGS_DIR),
                        )

                generate_btn = gr.Button("Generate Playable Taiko Song Folder", variant="primary", size="lg")
                status_md = gr.Markdown("Paste a YouTube link or upload audio, then click **Generate**.")

            with gr.Column(scale=7):
                metrics_html = gr.HTML(
                    "<div style='padding:14px;border:1px dashed #45475a;border-radius:10px;color:#888;'>"
                    "Detected BPM, TJA Offset, First Beat, and Go-Go Time summary will appear here."
                    "</div>"
                )
                with gr.Row():
                    thumb_preview = gr.Image(label="Thumbnail", height=140, interactive=False)
                    audio_preview = gr.Audio(
                        label="Converted 44.1 kHz Stereo audio.ogg",
                        interactive=False,
                        elem_id="taiko-audio-preview",
                    )
                    zip_download = gr.File(label="Download Playable Song Folder (.zip)", interactive=False)

                preview_course = gr.Dropdown(
                    choices=list(ALL_DIFFICULTY_ORDER),
                    value="Oni",
                    label="Visual Lane Preview Course",
                )
                lane_html_kwargs: dict[str, Any] = {"elem_id": "taiko-lane-preview"}
                if html_supports_js_on_load:
                    lane_html_kwargs["js_on_load"] = TAIKO_PREVIEW_SYNC_JS
                lane_preview = gr.HTML(
                    "<div style='padding:14px;border:1px dashed #45475a;border-radius:10px;color:#888;'>"
                    "Audio-synced Taiko note-lane preview (measure timestamps, section/#GOGOSTART badges, and live playhead) will render here."
                    "</div>",
                    **lane_html_kwargs,
                )

                stats_table = gr.Dataframe(
                    headers=[
                        "Course",
                        "Lv",
                        "Measures",
                        "Don (1)",
                        "Ka (2)",
                        "Big Don (3)",
                        "Big Ka (4)",
                        "Rolls",
                        "Total",
                        "NPS",
                        "Go-Go M",
                        "Clusters",
                        "Don/Ka Balance",
                    ],
                    label="Generated Difficulty Breakdown & Fun Diagnostics",
                    interactive=False,
                )

                with gr.Accordion("Namco Quality Rubric Audit (125-Song Benchmark)", open=True):
                    rubric_html = gr.HTML(
                        "<div style='padding:10px;border:1px dashed #45475a;border-radius:10px;color:#888;'>"
                        "Automated Namco Quality Rubric score and pass/fail breakdown will appear after generation."
                        "</div>"
                    )
                    rubric_table = gr.Dataframe(
                        headers=["Category", "Check", "Status", "Measured", "Target"],
                        label="Rubric Checks",
                        interactive=False,
                    )

                with gr.Accordion("Generated chart.tja Preview", open=False):
                    tja_code = gr.Code(label="chart.tja", language=None, lines=22)

        def _toggle_source(mode: str):
            return (
                gr.update(visible=(mode == "YouTube URL")),
                gr.update(visible=(mode == "Local Audio File")),
            )

        def _toggle_ml_options(style: str):
            return gr.update(visible=(style == "ML Transformer"))

        def _sync_temp_to_creativity(level: str):
            return gr.update(value=get_creativity_profile(level).ml_temperature)

        source_mode.change(
            fn=_toggle_source,
            inputs=[source_mode],
            outputs=[youtube_url, local_audio],
        )

        chart_style.change(
            fn=_toggle_ml_options,
            inputs=[chart_style],
            outputs=[ml_options_row],
        )

        creativity.change(
            fn=_sync_temp_to_creativity,
            inputs=[creativity],
            outputs=[ml_temperature],
        )

        generate_btn.click(
            fn=_convert_handler,
            inputs=[
                source_mode,
                youtube_url,
                local_audio,
                difficulties,
                chart_style,
                creativity,
                stem_mode_radio,
                enable_gogo,
                sensitivity,
                big_note_sensitivity,
                drumroll_sensitivity,
                ml_temperature,
                ml_model_path,
                bpm_override,
                offset_adjust,
                title_override,
                artist_override,
                genre,
                cookies_from_browser,
                auto_install_opentaiko,
                install_dir_input,
                output_dir_state,
            ],
            outputs=[
                status_md,
                metrics_html,
                thumb_preview,
                audio_preview,
                zip_download,
                lane_preview,
                preview_course,
                stats_table,
                rubric_html,
                rubric_table,
                tja_code,
                tja_state,
            ],
        )

        preview_course.change(
            fn=_update_lane_preview,
            inputs=[tja_state, preview_course],
            outputs=[lane_preview],
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the YT-to-TJA local Gradio Web UI.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host address to bind (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=7860, help="Port to listen on (default: 7860).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory for generated songs.")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link.")
    args = parser.parse_args()

    demo = build_demo(output_dir=args.output_dir)
    launch_params = inspect.signature(demo.launch).parameters
    launch_kwargs: dict[str, Any] = {
        "server_name": args.host,
        "server_port": args.port,
        "share": args.share,
    }
    if "theme" in launch_params:
        launch_kwargs["theme"] = gr.themes.Soft(primary_hue="orange", secondary_hue="sky")
    if "css" in launch_params:
        launch_kwargs["css"] = CUSTOM_CSS
    if "js" in launch_params and "js_on_load" not in inspect.signature(gr.HTML.__init__).parameters:
        launch_kwargs["js"] = TAIKO_PREVIEW_SYNC_JS
    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
