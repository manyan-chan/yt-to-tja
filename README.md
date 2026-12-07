# 🥁 YT-to-TJA

Convert any YouTube URL (or local audio file) into a playable **Taiko no Tatsujin** simulator folder (`audio.ogg` + `chart.tja`) compatible with **OpenTaiko** and **TJAPlayer3** — powered by either the **Beat-Aligned `TaikoChartTransformer` ML model** or **Arcade-Fun procedural Namco heuristics**.

## Features

- **YouTube Audio Extraction (`yt-dlp` + `ffmpeg`):** Downloads highest-quality audio, title, artist/uploader, and thumbnail (with optional `--cookies` / `--cookies-from-browser`), then strictly encodes `audio.ogg` as **44100 Hz stereo Ogg Vorbis**.
- **Stem Separation & Precision Beat Analysis (`demucs` + `librosa`):**
  - 4-stem GPU/CPU Demucs separation (`--stem-mode demucs`) or lightweight CPU HPSS (`--stem-mode fast`).
  - Phase-verified `BPM` detection with automatic `#BPMCHANGE` tempo-drift tracking and accurate OpenTaiko/TJAPlayer3 `OFFSET:` calculation.
  - Chorus / climax detection for automatic **Go-Go Time** (`#GOGOSTART` / `#GOGOEND`).
- **Two Charting Engines:**
  - **`ML Transformer` (Neural):** A ~19.9M-parameter Beat-Aligned Bidirectional Audio Encoder + Causal Autoregressive Chart Decoder (RoPE + SwiGLU + FlashAttention + sliding KV cache + measure-pooled Go-Go head) trained on ~3,000 official OpenTaiko Hub charts (~11,000 courses), paired with audio-aware Taiko ergonomic post-polish (`yt_to_tja/ml/polish.py`).
  - **`Arcade Fun` / `Stream Heavy` / `Strict Spectral` (Procedural):** Hierarchical difficulty generation (`Oni -> Hard -> Normal -> Easy`, plus optional **`Edit` / Ura Oni**), canonical alternating-hand cluster motifs (`DDD`, `DDK`, `KKD`, `DKD`, `DDKK`, `DDDKD`), Viterbi Don/Ka coloring, dynamic Nijiiro star ratings, and Shin-uchi inverse scoring.
- **Full 5-Difficulty Support & Strict Validation:**
  - Generates **Easy, Normal, Hard, Oni, and optional Edit (Ura Oni)** courses in a single `.tja`.
  - Strict OpenTaiko/TJAPlayer3 syntax validator (`yt_to_tja/validator.py`).
  - Automated **125-Song Namco Quality Rubric Evaluator** (`yt_to_tja/evaluator.py`), available standalone, via CLI `--eval`, and directly inside the Gradio Web UI.
- **CLI & Local Web UI:**
  - CLI (`main.py`) with full style, difficulty, ML temperature/checkpoint, cookie auth, and `--eval` support.
  - Gradio Web UI (`app.py`) with interactive sliders, Edit/ML controls, visual Taiko note-lane preview, live Namco Quality Rubric audit card, audio preview, and one-click `.zip` download.

## Setup

### 1. System Requirement: FFmpeg
Ensure `ffmpeg` and `ffprobe` are installed and on your `PATH`:
- **Ubuntu/Debian:** `sudo apt-get install ffmpeg`
- **macOS:** `brew install ffmpeg`
- **Windows:** `winget install Gyan.FFmpeg`

### 2. Python Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(For AMD ROCm or CUDA GPU acceleration, install the matching PyTorch wheel for your GPU.)*

## Usage

### CLI
```bash
# Procedural Arcade Fun (4 difficulties + .zip archive)
python main.py --url "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

# Neural ML Transformer + Demucs timing + Edit (Ura Oni) + Namco rubric evaluation
python main.py --input my_song.ogg --style "ML Transformer" --difficulties Easy Normal Hard Oni Edit --eval

# Fast CPU-only HPSS timing + custom ML temperature
python main.py --url "https://www.youtube.com/watch?v=..." --style "ML Transformer" --stem-mode fast --ml-temperature 0.75

# Custom ML checkpoint or browser cookies for gated YouTube videos
python main.py --url "https://www.youtube.com/watch?v=..." --style "ML Transformer" --ml-model models/taiko_transformer_best.pt --cookies-from-browser chrome
```

### Local Web UI
```bash
python app.py
```
Then open `http://127.0.0.1:7860` in your browser.

### Standalone Namco Quality Evaluator
Evaluate any `.tja` file against the 125-song official Namco quality rubric:
```bash
python -m yt_to_tja.evaluator path/to/chart.tja
```

## Training the ML Transformer (`models/taiko_transformer_best.pt`)

Model checkpoints (`models/*.pt`) and precomputed feature caches (`data/`) are gitignored due to file size. To use `--style "ML Transformer"`, train a local checkpoint from an OpenTaiko Hub `Songs/` library:

### 1. Build the Beat-Aligned Feature Cache
Extracts 212-dim features (196-dim multi-scale log-Mel + onset-flux + band-energy + 16-dim Demucs 4-stem channels, backward-compatible with v1/v2 196-dim checkpoints) aligned to a 48-tick/measure grid (excluding misaligned outlier songs via `--max-align-lag-ms` / `--min-align-ratio`):
```bash
python -m yt_to_tja.ml.build_dataset --songs-dir "/path/to/OpenTaiko Hub/Songs" --out-dir data/namco_cache --workers 16
```

### 2. Train `TaikoChartTransformer`
Trains with measure-pooled Go-Go regularization, per-song Go-Go weighting, SpecAugment frequency + time masking, exposure-bias previous-token corruption, and periodic autoregressive Namco rubric validation on held-out songs:
```bash
python -u -m yt_to_tja.ml.train --cache-dir data/namco_cache --out-dir models --epochs 25 --batch-size 24 --lr 5e-4 --num-workers 4
```
The best inference checkpoint saves to `models/taiko_transformer_best.pt` (automatically discovered by `main.py` and `app.py`).

## Repository Layout

- `yt_to_tja/analyzer.py`, `yt_to_tja/stems.py`, `yt_to_tja/downloader.py`: Audio extraction, Demucs/HPSS stems, BPM/offset/Go-Go analysis.
- `yt_to_tja/generator.py`, `rhythm.py`, `coloring.py`, `scoring.py`, `validator.py`: Modular procedural charting engine, Nijiiro scoring, and strict `.tja` validator.
- `yt_to_tja/ml/`: Neural `TaikoChartTransformer` (`model.py`), multi-scale Mel extractor (`features.py`), TJA parser (`tja_parser.py`), dataset builder (`build_dataset.py`), trainer (`train.py`), inference (`inference.py`), and ergonomic post-polish (`polish.py`).
- `yt_to_tja/evaluator.py`: Automated 125-song Namco Quality Rubric scorer.
- `main.py`, `app.py`, `yt_to_tja/visualizer.py`: CLI, Gradio Web UI, and visual lane renderer.

## Installing into OpenTaiko / TJAPlayer3
Unzip the downloaded `.zip` (or copy the generated song folder containing `audio.ogg` and `chart.tja`) into your simulator's `Songs/` directory and refresh the song list.

## Running Tests
```bash
pytest -v
```
