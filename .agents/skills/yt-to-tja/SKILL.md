---
name: yt-to-tja
description: >-
  Workflows, hardware setup, ML training/inference procedures, and TJA validation
  rules for the yt-to-tja (YouTube-to-Taiko no Tatsujin) repository. Use this skill
  whenever modifying the audio analyzer, procedural or ML chart generators,
  retraining the TaikoChartTransformer on OpenTaiko Hub songs, debugging GPU/ROCm
  execution, or testing chart generation in this repo.
---

# YT-to-TJA Agent Runbook

This repository converts YouTube URLs or local audio into playable OpenTaiko / TJAPlayer3 song folders (`44.1 kHz` stereo `audio.ogg` + multi-difficulty `chart.tja`) using either procedural Namco heuristics (`Arcade Fun`) or the trained Beat-Aligned `TaikoChartTransformer` (`ML Transformer`).

For detailed module architecture, token vocabulary, and dataset specs, see [references/architecture.md](./references/architecture.md).

## Environment & Hardware Rules

- **Python interpreter:** Always use `.\.venv\Scripts\python.exe` (Windows PowerShell 5.1; avoid bash `&&` chaining).
- **Dual-GPU selection (AMD ROCm):**
  - `cuda:0` is the integrated AMD Radeon Graphics (do not use for training/inference).
  - `cuda:1` is the discrete **AMD Radeon RX 9070 (16 GB VRAM, `bf16` FlashAttention supported)**.
  - Code automatically picks `cuda:1` via `_select_best_torch_device(torch)` in `yt_to_tja/stems.py`.
- **Sandbox boundaries:**
  - Pure-Python unit tests run fine inside the sandbox.
  - ROCm GPU execution (throws `hipErrorInvalidKernelFile` in sandbox), reading `C:\Users\user\AppData\Local\OpenTaiko Hub\Songs`, and invoking `ffmpeg`/`ffprobe` require running outside the sandbox (`BypassSandbox: true`).

## Core Workflows

### 1. Generate a Chart (CLI / Web UI)

```powershell
# Best quality: Demucs GPU timing + ML Transformer GPU chart generation
.\.venv\Scripts\python.exe main.py --input "path/to/song.ogg" --style "ML Transformer" --stem-mode demucs

# Fast mode: CPU HPSS timing + ML Transformer GPU chart generation
.\.venv\Scripts\python.exe main.py --url "<YOUTUBE_URL>" --style "ML Transformer" --stem-mode fast

# Procedural Namco heuristic mode (uses Demucs vocal/drum stems directly)
.\.venv\Scripts\python.exe main.py --url "<YOUTUBE_URL>" --style "Arcade Fun" --stem-mode demucs

# Launch Gradio UI (http://127.0.0.1:7860)
.\.venv\Scripts\python.exe app.py
```

### 2. Rebuild Beat-Aligned ML Feature Cache

Source dataset: `C:\Users\user\AppData\Local\OpenTaiko Hub\Songs` (~2,991 standard songs once `08 Live Festival Mode`, `10 Taiko Towers`, and `11 My Songs` are excluded). Output cache: `data/namco_cache/` (gitignored; ~3 min on RX 9070 + 16 threads).

```powershell
.\.venv\Scripts\python.exe -m yt_to_tja.ml.build_dataset --out-dir data/namco_cache --workers 16
```

Verify from the printed summary:
- `align_lag_median_ms` is near `0.0` (p90 `<= 15 ms`).
- Roll starts (`5 + 6 + 7`) match roll ends (`8`) within `< 0.1%`.
- Splits (`train` / `val` / `test`) are grouped strictly by `normalize_title_key(title)`.

### 3. Train or Resume `TaikoChartTransformer`

Trains the 19.73M-parameter model in `bf16` FlashAttention on `cuda:1` (~2.25 min/epoch with `batch_size=24`, ~58 min for 25 epochs). Best inference weights save to `models/taiko_transformer_best.pt` (selected by composite `val_select = val_note + val_gogo_select_weight * (0.5 * val_gogo + 0.5 * (1 - gogo_f1))`).

```powershell
# Fresh training run
.\.venv\Scripts\python.exe -u -m yt_to_tja.ml.train --cache-dir data/namco_cache --out-dir models --epochs 25 --batch-size 24 --lr 5e-4 --num-workers 4

# Resume from last checkpoint
.\.venv\Scripts\python.exe -u -m yt_to_tja.ml.train --resume models/taiko_transformer_last.pt --epochs 35
```

Baseline benchmark to beat on the 652-chart held-out test set:
- `test note_loss <= 0.0901`, `onsetF1 >= 0.894`, `DK_acc >= 0.877`, `gogoF1 >= 0.710`, `density_ratio ~0.95–1.02`.

## Validation Checklist

Run after any change to analysis, chart generation, TJA formatting, or ML code:

1. **Unit tests:**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest tests/test_ml_components.py tests/test_tja_syntax.py -v
   ```
   (Run full `pytest -v` outside the sandbox when `ffmpeg` E2E tests are needed.)
2. **Strict TJA syntax:** Every generated `.tja` must return `[]` from `validate_tja(tja_content)` in `yt_to_tja/generator.py`.
3. **Real-audio smoke check:** Test generation against an existing local track (e.g. `output/Senbonzakura (Demucs GPU v10)/audio.ogg`) and confirm monotonic NPS progression (`Easy < Normal < Hard < Oni`), sensible Don/Ka balance, valid Go-Go spans, and crisp compressed measure lengths.

## Critical Invariants (Do Not Break)

- **`OFFSET:` sign convention:** Negative when audio starts before Beat 1 (`chart_start_sec = -OFFSET`).
- **TJA syntax rules (`validate_tja`):**
  - Measure character counts must be in `(1, 2, 4, 8, 12, 16, 24, 32, 48, 64)`.
  - Every `5`/`6`/`7`/`9` roll/balloon must close with `8` before any hit note or `#END`, with no stray `8`.
  - `BALLOON:` header entry count must equal the exact number of `'7'`/`'9'` (balloon/kusudama) notes in that course.
  - `#GOGOSTART` / `#GOGOEND` must be strictly balanced and closed before `#END`.
- **Artifact hygiene:** Keep `data/` and `models/*.pt` gitignored; never commit large caches or weights.
