# YT-to-TJA Architecture & ML Reference

## Pipeline Overview

```text
YouTube URL / Local Audio
   └─► downloader.py (yt-dlp + ffmpeg -> 44.1 kHz stereo audio.ogg)
        └─► analyzer.py (+ stems.py htdemucs on GPU or CPU HPSS)
             ├─ BPM, #BPMCHANGE drift correction, OFFSET, DEMOSTART
             ├─ 16th-note / 12th-note triplet grid features & phrase groups
             └─► Chart Generation (branched in pipeline.py by config.chart_style):
                  ├─ "Arcade Fun" / "Stream Heavy" / "Strict Spectral"
                  │    └─► generator.py (Viterbi DP + Namco motifs + Demucs stems)
                  └─ "ML Transformer"
                       └─► ml/inference.py (MultiScaleMelExtractor + TaikoChartTransformer)
                            └─► validate_tja() (hard syntax gate) -> chart.tja + .zip
```

### How Demucs GPU and ML Transformer Interact
- **Shared timing:** When `--style "ML Transformer" --stem-mode demucs` is used, Demucs (`htdemucs`) runs on `cuda:1` inside `analyzer.py` to provide isolated drum/bass signals for BPM, `#BPMCHANGE`, and Measure 1 `OFFSET`.
- **Demucs stem features (v3):** `TaikoChartTransformer` consumes 212-dim features (`196` base multi-scale log-Mel + onset flux + band energies, plus `16` Demucs 4-stem channels for drums/bass/other/vocals). Older v1/v2 `196`-dim checkpoints remain supported by slicing `[:196]`.

---

## Module Map

| Path | Responsibility |
| :--- | :--- |
| `yt_to_tja/config.py` | Dataclasses (`ChartConfig`, `AnalysisResult`, `CourseStats`), `CHART_STYLES`, `DEFAULT_DIFFICULTY_PRESETS` |
| `yt_to_tja/downloader.py` | `yt-dlp` download + strict `44100 Hz` stereo Ogg Vorbis conversion |
| `yt_to_tja/stems.py` | Cached `htdemucs` 4-stem separation + `_select_best_torch_device` (picks RX 9070 `cuda:1`) |
| `yt_to_tja/analyzer.py` | Zero-drift BPM, `#BPMCHANGE`, downbeat `OFFSET`, HPSS/Demucs timbre, Go-Go, phrase similarity, triplets |
| `yt_to_tja/generator.py` | Procedural Namco generator (`generate_tja`), dynamic `LEVEL`, Shin-uchi scoring, and `validate_tja` |
| `yt_to_tja/pipeline.py` | End-to-end orchestration dispatching between `generate_tja` and `generate_tja_ml` |
| `yt_to_tja/ml/__init__.py` | Shared constants (`TICKS_PER_BEAT=12`, token IDs `0..10`, course/genre ID maps, `BASE_AUDIO_FEAT_DIM=196`, `STEM_FEAT_DIM=16`, `AUDIO_FEAT_DIM=212`) |
| `yt_to_tja/ml/tja_parser.py` | OpenTaiko Hub `.tja` parser (`#BPMCHANGE`, `#MEASURE`, `#DELAY`, `#BRANCHSTART`, `#GOGOSTART`) + `compress_measure_tokens` |
| `yt_to_tja/ml/features.py` | `MultiScaleMelExtractor` (GPU/CPU) + `build_grid_from_analysis` |
| `yt_to_tja/ml/build_dataset.py` | Parallel audio loader + GPU extractor building `data/namco_cache/` and `manifest.json` |
| `yt_to_tja/ml/model.py` | `TaikoChartTransformer` (Bidirectional Audio Encoder + Aligned Causal Chart Decoder + KV cache + legal roll masking) |
| `yt_to_tja/ml/train.py` | `NamcoChartDataset`, SpecAugment, `bf16` training loop, validation/test evaluator |
| `yt_to_tja/ml/inference.py` | Batched multi-difficulty inference (`generate_tja_ml`), Go-Go hysteresis, slider-to-logit biases, TJA formatting |
| `main.py` / `app.py` | CLI and Gradio Web UI entrypoints |

---

## ML Data & Model Specification (v1)

### Beat-Aligned Grid (`TICKS_PER_BEAT = 12`)
- **48 ticks per 4/4 measure** (`36` for 3/4, `24` for 2/4, `60` for 5/4) losslessly represents `1, 2, 3, 4, 6, 8, 12, 16, 24, 48` divisions (~99% of official Namco measures, including mixed 16th + triplet bars).
- At output time, `compress_measure_tokens()` divides each 48-tick bar by the `gcd` of non-zero note indices into clean `VALID_MEASURE_DIVISORS`.

### Audio Features (`AUDIO_FEAT_DIM = 212`, `float16`)
Computed at `sr=22050`, `hop=256` (~11.61 ms/frame) on GPU, sampled as the mean at `tick_time + 5 ms` and `tick_time + 20 ms`:
- `0..143`: 3-scale per-song z-normalized log-Mel spectrograms (`n_fft = 512, 1024, 2048`, 48 Mel bins each, 30–10000 Hz).
- `144..191`: Positive 2-frame (~23 ms) spectral flux on the `n_fft=1024` log-Mel spectrogram.
- `192..195`: 4 song-normalized loudness/band envelopes (`RMS`, `low 30–200 Hz`, `mid 200–2500 Hz`, `high 2500–10000 Hz`).
- `196..211`: 16 Demucs 4-stem (`drums`/`bass`/`other`/`vocals`) RMS, onset flux, chorus contrast, and percussion/mix cues (sliced to `[:196]` for v1/v2 checkpoints).

### Token Vocabulary (`NUM_NOTE_CLASSES = 10`, `VOCAB_SIZE = 11`)
| ID | Meaning | TJA Output |
| :-: | :--- | :---: |
| `0` | Empty | `0` |
| `1` | Don | `1` |
| `2` | Ka | `2` |
| `3` | Big Don | `3` |
| `4` | Big Ka | `4` |
| `5` | Drumroll Start | `5` |
| `6` | Big Drumroll Start | `6` |
| `7` | Balloon Start (also absorbs Kusudama `9` during parsing) | `7` |
| `8` | Roll / Balloon End | `8` |
| `9` | Active Roll Continuation (internal state token) | `0` |
| `10` | `TOK_BOS` (decoder input start token only) | — |

### Model Architecture (`ModelConfig` defaults, 19.73M params)
- **Bidirectional Audio Encoder:** 4 RoPE + SwiGLU + RMSNorm blocks (`d_model=384`, `n_heads=6`, `ff_dim=1024`), preceded by a depthwise `Conv1d(kernel=5)` + metrical embeddings (`tick_in_beat`, `beat_in_meas`, `meas_mod4`, continuous `[log2(bpm/120), meas_len/48-1, song_progress]`). Outputs `enc_out` and song-level `gogo_logits`.
  - Songs longer than `max_train_len=1536` ticks use Hann-blended overlapping windows (`encode_audio_long`).
- **1-to-1 Aligned Causal Chart Decoder:** 6 RoPE + SwiGLU + RMSNorm causal blocks with per-layer FiLM conditioning on `(course_id, level, genre_id)`. Input at tick `t` is `enc_out[t] + tok_emb(prev_tok) + cond`.
- **Constrained KV-Cached Decoding:** All requested courses (e.g., Easy/Normal/Hard/Oni) decode simultaneously in one batch (`B=4`) with a 1,536-tick sliding KV cache, enforcing strict roll state transitions (`5/6/7 -> 9* -> 8`), 6-tick post-roll cooldown, and masking 48th-only ticks (`{1, 5, 7, 11}`).
