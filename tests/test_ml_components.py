"""Unit tests for the ML Beat-Aligned Audio-to-TJA stack."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from yt_to_tja.config import AnalysisResult, ChartConfig, SongMetadata
from yt_to_tja.generator import validate_tja
from yt_to_tja.ml import (
    AUDIO_FEAT_DIM,
    TOK_BALLOON_START,
    TOK_BIG_DON,
    TOK_BIG_KA,
    TOK_DON,
    TOK_EMPTY,
    TOK_KA,
    TOK_ROLL_CONT,
    TOK_ROLL_END,
    TOK_ROLL_START,
)
from yt_to_tja.ml.inference import (
    _gogo_probs_to_ranges,
    _polish_ml_course_tokens,
    generate_tja_ml,
)
from yt_to_tja.ml.model import ModelConfig, TaikoChartTransformer
from yt_to_tja.ml.tja_parser import compress_measure_tokens


def test_compress_measure_tokens_lossless():
    # Pure empty 48-tick bar -> "0"
    assert compress_measure_tokens([0] * 48) == "0"

    # Quarter notes (0, 12, 24, 36) -> 4 chars
    q = [0] * 48
    q[0], q[12], q[24], q[36] = 1, 2, 1, 2
    assert compress_measure_tokens(q) == "1212"

    # 16th notes (every 3 ticks) -> 16 chars
    s16 = [0] * 48
    s16[0], s16[3], s16[6], s16[24] = 1, 1, 2, 1
    out16 = compress_measure_tokens(s16)
    assert len(out16) == 16
    assert out16 == "1120000010000000"

    # 12th-note triplets (every 4 ticks) -> 12 chars
    t12 = [0] * 48
    t12[0], t12[4], t12[8] = 1, 2, 1
    out12 = compress_measure_tokens(t12)
    assert len(out12) == 12
    assert out12 == "121000000000"

    # Roll continuation (9) maps back to '0'
    r = [0] * 48
    r[0] = TOK_ROLL_START
    for i in range(1, 24):
        r[i] = TOK_ROLL_CONT
    r[24] = TOK_ROLL_END
    assert compress_measure_tokens(r) == "58"


def test_model_forward_and_kv_generate_legal_rolls():
    cfg = ModelConfig(
        d_model=64,
        n_heads=4,
        enc_layers=2,
        dec_layers=2,
        ff_dim=128,
        dropout=0.0,
        max_train_len=96,
        max_rope_len=512,
    )
    model = TaikoChartTransformer(cfg)
    model.eval()

    B, T = 2, 144  # > max_train_len to exercise sliding KV window + encode_audio_long!
    audio = torch.randn(1, T, AUDIO_FEAT_DIM)
    tib = torch.arange(T).unsqueeze(0) % 12
    bim = (torch.arange(T).unsqueeze(0) // 12) % 4
    mm4 = (torch.arange(T).unsqueeze(0) // 48) % 4
    cont = torch.zeros(1, T, 3)

    # Teacher-forced forward
    prev = torch.zeros(1, T, dtype=torch.long)
    note_logits, gogo_logits = model(
        audio[:, :96], tib[:, :96], bim[:, :96], mm4[:, :96], cont[:, :96],
        prev[:, :96], torch.tensor([3]), torch.tensor([8]), torch.tensor([0]),
    )
    assert note_logits.shape == (1, 96, 10)
    assert gogo_logits.shape == (1, 96)

    # Long encoding + batched KV-cached generation
    enc_out, gogo_long = model.encode_audio_long(audio, tib, bim, mm4, cont, win_len=96)
    assert enc_out.shape == (1, T, 64)
    assert gogo_long.shape == (1, T)

    toks = model.generate(
        enc_out=enc_out.expand(B, -1, -1),
        tick_in_beat=tib.squeeze(0),
        course_id=torch.tensor([0, 3]),
        level=torch.tensor([3, 8]),
        genre_id=torch.tensor([0, 0]),
        temperature=1.0,
        top_p=0.95,
        seed=123,
    )
    assert toks.shape == (B, T)

    # Verify strict roll state-machine validity across every batch item
    for b in range(B):
        in_roll = False
        for tk in toks[b].tolist():
            if not in_roll:
                assert tk not in (TOK_ROLL_END, TOK_ROLL_CONT)
                if tk in (TOK_ROLL_START, 6, TOK_BALLOON_START):
                    in_roll = True
            else:
                assert tk in (TOK_ROLL_END, TOK_ROLL_CONT)
                if tk == TOK_ROLL_END:
                    in_roll = False
        assert not in_roll


def test_generate_tja_ml_validates_cleanly(tmp_path: Path):
    # Create a tiny untrained checkpoint
    cfg = ModelConfig(d_model=64, n_heads=4, enc_layers=1, dec_layers=1, ff_dim=128, dropout=0.0, max_train_len=96)
    model = TaikoChartTransformer(cfg)
    ckpt_path = tmp_path / "tiny_model.pt"
    torch.save({"model_config": cfg.to_dict(), "model_state": model.state_dict()}, ckpt_path)

    # Create 8 seconds of synthetic audio
    sr = 22050
    t = np.linspace(0, 8.0, int(sr * 8.0), endpoint=False, dtype=np.float32)
    wav = 0.3 * np.sin(2.0 * np.pi * 440.0 * t)
    audio_path = tmp_path / "audio.ogg"
    sf.write(str(audio_path), wav, sr)

    analysis = AnalysisResult(
        bpm=120.0,
        first_beat_sec=0.0,
        offset_sec=0.0,
        demo_start_sec=0.0,
        duration_sec=8.0,
        sample_rate=sr,
        num_measures=4,
        subdivisions_per_measure=16,
        steps=[],
    )
    meta = SongMetadata(title="ML Smoke Test", artist="Unit Test", duration_sec=8.0)
    chart_cfg = ChartConfig(difficulties=["Easy", "Normal", "Hard", "Oni"])

    tja_text, stats = generate_tja_ml(
        audio_path=audio_path,
        metadata=meta,
        analysis=analysis,
        config=chart_cfg,
        model_path=ckpt_path,
    )
    errors = validate_tja(tja_text)
    assert errors == [], f"ML TJA failed validate_tja: {errors}"
    assert [s.course for s in stats] == ["Easy", "Normal", "Hard", "Oni"]


def test_gogo_probs_to_ranges_completes_truncated_final_chorus():
    nm = 115
    probs = np.zeros(nm * 48, dtype=np.float32)
    probs[36 * 48 : 52 * 48] = 0.95  # 16-bar Chorus 1
    probs[88 * 48 : 96 * 48] = 0.95  # 8-bar start of Final Chorus

    # Sustained chorus RMS through m103, then outro drop
    bar_rms = np.full(nm, 0.70, dtype=np.float32)
    bar_rms[36:52] = 0.96
    bar_rms[88:96] = 0.96
    bar_rms[96:104] = 0.90  # 0.90 / 0.96 = 0.937 >= 0.78 -> should complete 16-bar chorus
    bar_rms[104:] = 0.65

    ranges = _gogo_probs_to_ranges(probs, nm, bar_rms=bar_rms)
    assert ranges == [(36, 51), (88, 103)]

    # If energy drops immediately after m95, do NOT over-extend
    bar_rms_drop = bar_rms.copy()
    bar_rms_drop[96:104] = 0.45
    ranges_drop = _gogo_probs_to_ranges(probs, nm, bar_rms=bar_rms_drop)
    assert ranges_drop == [(36, 51), (88, 95)]


def test_polish_ml_fixes_ping_pong_clearance_repetition_grammar_and_finale():
    from yt_to_tja.evaluator import evaluate_tja_namco_quality

    nm = 40
    T = nm * 48
    feats = np.full((T, AUDIO_FEAT_DIM), 0.5, dtype=np.float32)
    feats[:, 144:192] = 0.8
    feats[:, -4] = 0.85
    feats[:, -3] = 0.7  # low
    feats[:, -1] = 0.4  # high
    cfg = ChartConfig(difficulties=["Easy", "Normal", "Hard", "Oni"])
    gogo = [(16, 23)]

    # 1. Easy: 12 identical bare "1," bars + roll with only 6-tick clearance + unresolved finale
    easy_raw = np.zeros(T, dtype=np.int64)
    for m in range(nm - 1):
        easy_raw[m * 48] = TOK_DON
    # Put a roll at bar 10 ticks 0..30 and a colliding hit at tick 36 (only 6 ticks gap < 12!)
    r0 = 10 * 48
    easy_raw[r0] = TOK_ROLL_START
    easy_raw[r0 + 1 : r0 + 30] = TOK_ROLL_CONT
    easy_raw[r0 + 30] = TOK_ROLL_END
    easy_raw[r0 + 36] = TOK_DON

    # 2. Normal: 2-bar A-B loop repeated 10x + unresolved finale + no rolls
    norm_raw = np.zeros(T, dtype=np.int64)
    for m in range(nm - 1):
        base = m * 48
        if m % 2 == 0:
            norm_raw[base] = TOK_DON
            norm_raw[base + 12] = TOK_DON
            norm_raw[base + 24] = TOK_DON
        else:
            norm_raw[base] = TOK_KA
            norm_raw[base + 12] = TOK_KA
            norm_raw[base + 24] = TOK_KA

    # 3. Hard: 32-note D-K ping-pong + buried big note in 8ths + mixed len=6 16th cluster + unresolved finale
    hard_raw = np.zeros(T, dtype=np.int64)
    for m in range(nm - 1):
        base = m * 48
        for s in range(0, 48, 6):
            hard_raw[base + s] = TOK_DON if ((m * 8 + s // 6) % 2 == 0) else TOK_KA
    # Buried big note mid-8ths at bar 5 beat 2
    hard_raw[5 * 48 + 12] = TOK_BIG_KA
    # Mixed-color 6-note 16th cluster at bar 8
    for k, tk in enumerate((TOK_DON, TOK_KA, TOK_DON, TOK_KA, TOK_DON, TOK_KA)):
        hard_raw[8 * 48 + k * 3] = tk

    # 4. Oni: Ka-led 21212121 ping-pong + tick-47 barline roll with 0 clearance + 2-note mono 16th pairs + unresolved finale
    oni_raw = np.zeros(T, dtype=np.int64)
    for m in range(nm - 1):
        base = m * 48
        for s in range(0, 48, 6):
            oni_raw[base + s] = TOK_KA if (s % 12 == 0) else TOK_DON
    # Barline roll ending at tick 47 right before bar 12 beat 1
    rb = 11 * 48
    oni_raw[rb : rb + 48] = TOK_EMPTY
    oni_raw[rb] = TOK_ROLL_START
    oni_raw[rb + 1 : rb + 47] = TOK_ROLL_CONT
    oni_raw[rb + 47] = TOK_ROLL_END
    # Mono 2-note 16th clusters in bars 20..29
    for m in range(20, 30):
        base = m * 48
        oni_raw[base : base + 48] = TOK_EMPTY
        oni_raw[base] = TOK_DON
        oni_raw[base + 3] = TOK_DON
        oni_raw[base + 24] = TOK_DON
        oni_raw[base + 27] = TOK_DON

    polished = {
        "Easy": _polish_ml_course_tokens(easy_raw, "Easy", nm, feats, gogo, cfg),
        "Normal": _polish_ml_course_tokens(norm_raw, "Normal", nm, feats, gogo, cfg),
        "Hard": _polish_ml_course_tokens(hard_raw, "Hard", nm, feats, gogo, cfg),
        "Oni": _polish_ml_course_tokens(oni_raw, "Oni", nm, feats, gogo, cfg),
    }

    # Build a valid multi-course TJA and evaluate with Namco rubric
    tja_lines = [
        "TITLE:ML Polish Test",
        "SUBTITLE:--Unit Test",
        "BPM:150.00",
        "WAVE:audio.ogg",
        "OFFSET:0.000",
        "DEMOSTART:0.00",
        "GENRE:Vocaloid",
        "SCOREMODE:2",
        "",
    ]
    for cname, lvl in (("Easy", 3), ("Normal", 5), ("Hard", 6), ("Oni", 8)):
        toks = polished[cname]
        # Verify strict roll state-machine validity
        in_r = False
        for tk in toks.tolist():
            if not in_r:
                assert tk not in (TOK_ROLL_END, TOK_ROLL_CONT)
                if tk in (TOK_ROLL_START, 6, TOK_BALLOON_START):
                    in_r = True
            else:
                assert tk in (TOK_ROLL_END, TOK_ROLL_CONT)
                if tk == TOK_ROLL_END:
                    in_r = False
        assert not in_r

        n_bal = int(np.sum(toks == TOK_BALLOON_START))
        tja_lines.extend(
            [
                f"COURSE:{cname}",
                f"LEVEL:{lvl}",
                f"BALLOON:{','.join(['5'] * n_bal)}",
                f"SCOREINIT:{1400 - lvl * 100},{4000 - lvl * 300}",
                "SCOREDIFF:100",
                "",
                "#START",
            ]
        )
        for m in range(nm):
            if m == 16:
                tja_lines.append("#GOGOSTART")
            tja_lines.append(compress_measure_tokens(toks[m * 48 : (m + 1) * 48]) + ",")
            if m == 23:
                tja_lines.append("#GOGOEND")
        tja_lines.extend(["#END", ""])

    tja_text = "\n".join(tja_lines)
    assert validate_tja(tja_text) == []

    rep = evaluate_tja_namco_quality(tja_text)
    assert rep.courses["Easy"].roll_post_clearance_1b_rate >= 0.99
    # Easy should break the 38x identical "1," monotony into >=6 distinct patterns with no long streaks
    easy_bars = [compress_measure_tokens(polished["Easy"][m * 48 : (m + 1) * 48]) for m in range(nm - 1)]
    assert len(set(easy_bars)) >= 6
    max_easy_streak = max(
        sum(1 for _ in grp)
        for _, grp in __import__("itertools").groupby(easy_bars)
    )
    assert max_easy_streak <= 2
    assert rep.courses["Easy"].finale_char in ("3", "4", "8")

    assert rep.courses["Normal"].max_alt_chain <= 6
    assert rep.courses["Normal"].finale_char in ("3", "4", "8")
    assert rep.courses["Normal"].roll_count + rep.courses["Normal"].balloon_count >= 2

    assert rep.courses["Hard"].max_alt_chain <= 7
    assert rep.courses["Hard"].cluster16_single_color_ratio >= 0.99
    assert rep.courses["Hard"].cluster16_len5plus_ratio == 0.0
    assert rep.courses["Hard"].big_in_running_8ths_ratio == 0.0
    assert rep.courses["Hard"].finale_char in ("3", "4", "8")

    assert rep.courses["Oni"].max_alt_chain <= 8
    assert rep.courses["Oni"].beat1_don_ratio >= 0.78
    assert rep.courses["Oni"].roll_post_clearance_half_rate >= 0.99
    assert rep.courses["Oni"].cluster16_odd_ratio >= 0.80
    assert rep.courses["Oni"].finale_char in ("3", "4", "8")
