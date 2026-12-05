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


def test_compute_deterministic_seed_is_sha256_stable():
    import hashlib
    from yt_to_tja.ml.inference import compute_deterministic_seed

    s1 = compute_deterministic_seed("千本桜 & <Test>", 154.04, 4800)
    s2 = compute_deterministic_seed("千本桜 & <Test>", 154.01, 4800)
    expected = int.from_bytes(hashlib.sha256("千本桜 & <Test>|154.0|4800".encode("utf-8")).digest()[:4], "big") % (2**31 - 1)
    assert s1 == s2 == expected
    assert 0 <= s1 < 2**31 - 1


def test_rotary_embedding_extends_dynamically_for_long_tracks():
    from yt_to_tja.ml.model import RotaryEmbedding

    rope_small = RotaryEmbedding(head_dim=32, max_len=64)
    rope_large = RotaryEmbedding(head_dim=32, max_len=512)
    x = torch.randn(2, 4, 24, 32)

    out_dyn = rope_small(x, offset=200)
    out_ref = rope_large(x, offset=200)
    assert out_dyn.shape == x.shape
    assert torch.allclose(out_dyn, out_ref, atol=1e-5)
    assert rope_small.cos_cached.shape[0] >= 224


def test_tja_parser_resets_course_level_bpm_and_offset(tmp_path: Path):
    from yt_to_tja.ml.tja_parser import parse_tja_file

    audio_file = tmp_path / "song.ogg"
    audio_file.write_bytes(b"OggS")  # existence check only during parse_tja_file
    tja_path = tmp_path / "song.tja"
    tja_path.write_text(
        "\n".join(
            [
                "TITLE:Leak Check",
                "BPM:150",
                "WAVE:song.ogg",
                "OFFSET:-1.000",
                "",
                "COURSE:Oni",
                "LEVEL:8",
                "BPM:180",
                "OFFSET:-0.250",
                "#START",
                "1212,",
                "1212,",
                "1212,",
                "1212,",
                "#END",
                "",
                "COURSE:Hard",
                "LEVEL:6",
                "#START",
                "1212,",
                "1212,",
                "1212,",
                "1212,",
                "#END",
                "",
            ]
        ),
        encoding="utf-8",
    )

    song = parse_tja_file(tja_path)
    assert song is not None
    assert abs(song.base_bpm - 150.0) < 1e-4
    assert abs(song.offset - (-1.0)) < 1e-4
    by_course = {c.course: c for c in song.charts}
    assert set(by_course.keys()) == {"Oni", "Hard"}
    # Oni used its override (180 BPM, -0.25s offset -> starts at +0.25s)
    assert abs(float(by_course["Oni"].tick_bpm[0]) - 180.0) < 1e-3
    assert abs(float(by_course["Oni"].tick_times[0]) - 0.25) < 1e-4
    # Hard MUST reset back to global 150 BPM, -1.0s offset (starts at +1.0s)
    assert abs(float(by_course["Hard"].tick_bpm[0]) - 150.0) < 1e-3
    assert abs(float(by_course["Hard"].tick_times[0]) - 1.00) < 1e-4


def test_polish_enforces_big_note_budget_and_clearance_after_pass5():
    nm = 64
    T = nm * 48
    feats = np.full((T, AUDIO_FEAT_DIM), 0.5, dtype=np.float32)
    cfg = ChartConfig(difficulties=["Easy"], drumroll_sensitivity=0.0)

    # 64 identical repeated Easy bars already packed with 20% Big Dons so Pass 5 triggers heavily
    easy_raw = np.zeros(T, dtype=np.int64)
    for m in range(nm):
        base = m * 48
        easy_raw[base] = TOK_BIG_DON if (m % 5 == 0) else TOK_DON
        easy_raw[base + 24] = TOK_DON

    pol = _polish_ml_course_tokens(easy_raw, "Easy", nm, feats, [], cfg)
    hits = np.where((pol >= TOK_DON) & (pol <= TOK_BIG_KA))[0]
    bigs = [int(i) for i in hits if pol[i] in (TOK_BIG_DON, TOK_BIG_KA)]
    # Exclude the single finale promotion from the pre-finale 20% cap
    non_final_bigs = [i for i in bigs if i != int(hits[-1])]
    assert len(non_final_bigs) <= max(1, int(0.20 * len(hits)))
    # Every Big Note must preserve >= 6 ticks post-clearance
    for pos_i, idx in enumerate(hits):
        if pol[idx] in (TOK_BIG_DON, TOK_BIG_KA) and pos_i + 1 < len(hits):
            assert int(hits[pos_i + 1] - idx) >= 6


def test_mel_extractor_is_cached_per_device():
    from yt_to_tja.ml.inference import _get_mel_extractor

    ex1 = _get_mel_extractor(torch.device("cpu"))
    ex2 = _get_mel_extractor(torch.device("cpu"))
    assert ex1 is ex2


def test_v2_gogo_pooling_corrupt_prev_tokens_and_alignment_filter():
    from yt_to_tja.ml.train import _corrupt_prev_tokens, compute_losses, filter_misaligned_charts

    cfg_v2 = ModelConfig(
        d_model=64,
        n_heads=4,
        enc_layers=1,
        dec_layers=1,
        ff_dim=128,
        dropout=0.0,
        max_train_len=96,
        gogo_pooling=True,
        gogo_dropout=0.35,
    )
    model_v2 = TaikoChartTransformer(cfg_v2)
    model_v2.eval()

    # Non-multiple of 48 length (100 ticks) exercises tail padding in measure-level pooling
    B, T = 2, 100
    audio = torch.randn(B, T, AUDIO_FEAT_DIM)
    tib = torch.arange(T).unsqueeze(0).expand(B, -1) % 12
    bim = (torch.arange(T).unsqueeze(0).expand(B, -1) // 12) % 4
    mm4 = (torch.arange(T).unsqueeze(0).expand(B, -1) // 48) % 4
    cont = torch.zeros(B, T, 3)
    prev = torch.zeros(B, T, dtype=torch.long)

    note_logits, gogo_logits = model_v2(
        audio, tib, bim, mm4, cont, prev,
        torch.tensor([0, 3]), torch.tensor([3, 8]), torch.tensor([0, 1]),
    )
    assert note_logits.shape == (B, T, 10)
    assert gogo_logits.shape == (B, T)
    # Within each 48-tick bar, pooled Go-Go logits must be bar-coherent (constant across the 48 ticks)
    assert torch.allclose(gogo_logits[:, 0:48], gogo_logits[:, 0:1].expand(B, 48))
    assert torch.allclose(gogo_logits[:, 48:96], gogo_logits[:, 48:49].expand(B, 48))

    # Weighted & label-smoothed loss runs cleanly
    targets = torch.zeros(B, T, dtype=torch.long)
    gogo_t = torch.ones(B, T, dtype=torch.float32)
    weights = torch.tensor([0.25, 0.25], dtype=torch.float32)
    tot, n_l, g_l = compute_losses(
        note_logits, gogo_logits, targets, gogo_t,
        gogo_label_smoothing=0.05, gogo_sample_weights=weights,
    )
    assert torch.isfinite(tot) and torch.isfinite(n_l) and torch.isfinite(g_l)

    # Alignment outlier filter
    songs = [
        {"song_id": 1, "align_lag_ms": 5.0, "align_ratio": 2.5},
        {"song_id": 2, "align_lag_ms": 50.0, "align_ratio": 2.5},
        {"song_id": 3, "align_lag_ms": 0.0, "align_ratio": 1.0},
    ]
    charts = [{"song_id": 1}, {"song_id": 2}, {"song_id": 3}]
    kept, dropped = filter_misaligned_charts(charts, songs=songs, max_align_lag_ms=35.0, min_align_ratio=1.35)
    assert [c["song_id"] for c in kept] == [1]
    assert dropped == 2

    # Exposure-bias prev_toks corruption preserves roll state tokens (5..9) and BOS
    np.random.seed(7)
    pt = np.array([10, TOK_DON, TOK_KA, TOK_ROLL_START, TOK_ROLL_CONT, TOK_ROLL_END, TOK_DON, TOK_KA], dtype=np.int64)
    tib_arr = np.arange(len(pt), dtype=np.int64) * 3 % 12
    _corrupt_prev_tokens(pt, tib_arr, len(pt), corrupt_prob=1.0, spurious_hit_prob=0.0)
    assert pt[0] == 10
    assert pt[3] == TOK_ROLL_START and pt[4] == TOK_ROLL_CONT and pt[5] == TOK_ROLL_END


def test_gradio_html_escaping_and_cli_eval_flag():
    import app
    import main as cli_main

    rendered = app._render_metrics_html(
        title="<script>alert(1)</script> & Rock",
        artist="A < B & C",
        bpm=150.0,
        first_beat=0.1,
        offset_sec=-0.1,
        demo_start=10.0,
        duration=120.0,
        gogo_count=2,
    )
    assert "<script>" not in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt; &amp; Rock" in rendered
    assert "A &lt; B &amp; C" in rendered

    parser = cli_main.build_parser()
    parsed = parser.parse_args(["--input", "song.ogg", "--style", "ML Transformer", "--difficulties", "Oni", "Edit", "--eval"])
    assert parsed.run_eval is True
    assert parsed.difficulties == ["Oni", "Edit"]


def test_load_resumed_history_preserves_prior_epochs(tmp_path: Path):
    import json
    from yt_to_tja.ml.train import _load_resumed_history

    hp = tmp_path / "train_history.json"
    hp.write_text(
        json.dumps([{"epoch": 1, "val_note": 0.2}, {"epoch": 2, "val_note": 0.15}, {"epoch": 3, "val_note": 0.14}]),
        encoding="utf-8",
    )
    resumed = _load_resumed_history(hp, start_epoch=3)
    assert [r["epoch"] for r in resumed] == [1, 2]
    assert _load_resumed_history(tmp_path / "missing.json", start_epoch=2) == []


def test_polish_breaks_long_monochrome_don_walls_with_musical_subphrases():
    nm = 20
    T = nm * 48
    feats = np.full((T, AUDIO_FEAT_DIM), 0.5, dtype=np.float32)
    feats[:, -3] = 0.4  # low
    feats[:, -1] = 0.7  # high
    cfg = ChartConfig(difficulties=["Normal", "Hard"], drumroll_sensitivity=0.0)

    # 80 consecutive solid-Don 8th notes on Hard (with 3-note 16th clusters inside)
    hard_raw = np.zeros(T, dtype=np.int64)
    for m in range(nm):
        base = m * 48
        for off in (0, 6, 12, 18, 24, 30, 36, 42):
            hard_raw[base + off] = TOK_DON
        if m % 4 == 3:
            hard_raw[base + 27] = TOK_DON  # 3-note 16th cluster at ticks 24, 27, 30

    pol = _polish_ml_course_tokens(hard_raw, "Hard", nm, feats, [], cfg)
    hits = np.where((pol >= TOK_DON) & (pol <= TOK_BIG_KA))[0]
    max_same = cur_same = 1
    for k in range(1, len(hits)):
        c_prev = 0 if pol[hits[k - 1]] in (TOK_DON, TOK_BIG_DON) else 1
        c_cur = 0 if pol[hits[k]] in (TOK_DON, TOK_BIG_DON) else 1
        if c_cur == c_prev:
            cur_same += 1
            max_same = max(max_same, cur_same)
        else:
            cur_same = 1
    assert max_same <= 8
    # Verify Hard 16th clusters remain 100% single-color
    from yt_to_tja.ml.polish import _find_16th_clusters

    for cl in _find_16th_clusters(pol):
        cols = {0 if pol[t] in (TOK_DON, TOK_BIG_DON) else 1 for t in cl}
        assert len(cols) == 1


def test_polish_and_evaluator_local_big_note_cap_intro_blips_and_finale_clearance():
    import subprocess
    import sys

    from yt_to_tja.evaluator import evaluate_tja_namco_quality

    # 1. Verify standalone evaluator does not pull in yt_dlp (imports validate_tja from validator)
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, yt_to_tja.evaluator; assert 'yt_dlp' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"evaluator imported yt_dlp: {res.stderr}"

    nm = 48
    T = nm * 48
    feats = np.full((T, AUDIO_FEAT_DIM), 0.5, dtype=np.float32)
    feats[:, -4] = 0.8
    cfg = ChartConfig(difficulties=["Hard", "Oni"], drumroll_sensitivity=0.0)

    # 2. Hard: stray intro blip at m=3 followed by 14 empty bars, plus a 4-bar Big-Note hallucination burst (12 big notes in 4 bars, <11% global!)
    hard_raw = np.zeros(T, dtype=np.int64)
    hard_raw[3 * 48 + 36] = TOK_DON  # Isolated intro blip -> 14 empty bars before m=18
    for m in range(18, nm - 1):
        base = m * 48
        for off in (0, 6, 12, 18, 24, 30, 36, 42):
            hard_raw[base + off] = TOK_DON if (off % 12 == 0) else TOK_KA
    # Dump 3 Big Notes per bar across bars 30..33 (12 in 4 bars, ~4.8% global)
    for m in range(30, 34):
        base = m * 48
        hard_raw[base : base + 48] = TOK_EMPTY
        hard_raw[base] = TOK_BIG_DON
        hard_raw[base + 12] = TOK_BIG_KA
        hard_raw[base + 24] = TOK_BIG_DON
        hard_raw[base + 36] = TOK_KA

    # 3. Oni: two stray intro blips (m=3 and m=11), dense body, and cramped 16th finale (12222 at m=47)
    oni_raw = np.zeros(T, dtype=np.int64)
    oni_raw[3 * 48 + 36] = TOK_BIG_KA
    oni_raw[11 * 48 + 36] = TOK_BIG_KA
    for m in range(20, nm - 1):
        base = m * 48
        for off in (0, 6, 12, 18, 24, 30, 36, 42):
            oni_raw[base + off] = TOK_DON if (off % 12 == 0) else TOK_KA
    # Cramped 12222 finale landing on strong Beat 3 (ticks 12, 15, 18, 21, 24)
    fin_base = (nm - 1) * 48
    for off, tk in ((12, TOK_DON), (15, TOK_KA), (18, TOK_KA), (21, TOK_KA), (24, TOK_KA)):
        oni_raw[fin_base + off] = tk

    def _wrap_tja(hard_arr: np.ndarray, oni_arr: np.ndarray) -> str:
        lines = [
            "TITLE:Local Cap & Intro Test",
            "SUBTITLE:--Unit Test",
            "BPM:180.00",
            "WAVE:audio.ogg",
            "OFFSET:0.000",
            "DEMOSTART:0.00",
            "GENRE:Game Music",
            "SCOREMODE:2",
            "",
        ]
        for cname, lvl, arr in (("Hard", 7, hard_arr), ("Oni", 10, oni_arr)):
            lines.extend([f"COURSE:{cname}", f"LEVEL:{lvl}", "BALLOON:", "SCOREINIT:400,1200", "SCOREDIFF:100", "", "#START"])
            for m in range(nm):
                lines.append(compress_measure_tokens(arr[m * 48 : (m + 1) * 48]) + ",")
            lines.extend(["#END", ""])
        return "\n".join(lines)

    # Raw chart must be caught by evaluator checks!
    raw_rep = evaluate_tja_namco_quality(_wrap_tja(hard_raw, oni_raw))
    assert raw_rep.courses["Hard"].max_big_notes_per_bar == 3
    assert raw_rep.courses["Hard"].max_big_notes_per_4bars == 12
    assert raw_rep.courses["Hard"].leading_blip_gap_bars == 14
    assert raw_rep.courses["Oni"].leading_blip_gap_bars == 8
    raw_by_name = {c.name: c for c in raw_rep.checks}
    assert not raw_by_name["Hard Big-Note Local Burst Cap"].passed
    assert not raw_by_name["Hard Clean Intro Entry (No Isolated Blip)"].passed
    assert not raw_by_name["Oni Clean Intro Entry (No Isolated Blip)"].passed

    # Polished chart must pass all three!
    hard_pol = _polish_ml_course_tokens(hard_raw, "Hard", nm, feats, [(24, 35)], cfg)
    oni_pol = _polish_ml_course_tokens(oni_raw, "Oni", nm, feats, [(24, 35)], cfg)
    pol_tja = _wrap_tja(hard_pol, oni_pol)
    assert validate_tja(pol_tja) == []
    pol_rep = evaluate_tja_namco_quality(pol_tja)
    pol_by_name = {c.name: c for c in pol_rep.checks}

    assert pol_rep.courses["Hard"].max_big_notes_per_bar <= 2
    assert pol_rep.courses["Hard"].max_big_notes_per_4bars <= 4
    assert pol_rep.courses["Hard"].leading_blip_gap_bars == 0
    assert pol_by_name["Hard Big-Note Local Burst Cap"].passed
    assert pol_by_name["Hard Clean Intro Entry (No Isolated Blip)"].passed

    assert pol_rep.courses["Oni"].leading_blip_gap_bars == 0
    assert pol_rep.courses["Oni"].finale_char in ("3", "4")
    assert pol_rep.courses["Oni"].finale_big_pre_clearance_ok
    assert pol_by_name["Oni Clean Intro Entry (No Isolated Blip)"].passed
    assert pol_by_name["Oni Finale Big-Note Pre-Clearance (>=0.5b)"].passed
    # Specifically verify Oni finale 12222 on Beat 3 -> 0000122040000000 (ticks 12, 15, 18, 24; tick 21 cleared)
    assert compress_measure_tokens(oni_pol[fin_base : fin_base + 48]) == "0000122040000000"


def test_polish_oni_even_16ths_same_color_chunking_8th_groove_and_beat4_bias():
    from yt_to_tja.evaluator import evaluate_tja_namco_quality

    nm = 32
    T = nm * 48
    feats = np.full((T, AUDIO_FEAT_DIM), 0.5, dtype=np.float32)
    feats[:, 144:192] = 0.4
    feats[:, -4] = 0.6
    feats[:, -3] = 0.5
    feats[:, -1] = 0.55
    cfg = ChartConfig(difficulties=["Oni"], drumroll_sensitivity=0.0)

    # Craft Oni sequence with:
    # - Lots of even-length DKDK 4-note and 2-note 16th clusters (low odd_ratio, low trans16_same_color)
    # - Jittery alternating 8th-note groove (>85% 8th switch rate)
    # - Starved Beat-4 Ka (0%) with elevated Beat-2 Ka (~40%)
    oni_raw = np.zeros(T, dtype=np.int64)
    for m in range(nm):
        base = m * 48
        if m % 2 == 0:
            # 4-note alternating DKDK 16th cluster on Beat 1 + alternating 8ths on beats 2-4
            oni_raw[base + 0] = TOK_DON
            oni_raw[base + 3] = TOK_KA
            oni_raw[base + 6] = TOK_DON
            oni_raw[base + 9] = TOK_KA
            oni_raw[base + 18] = TOK_DON
            oni_raw[base + 24] = TOK_KA
            oni_raw[base + 30] = TOK_DON
            oni_raw[base + 36] = TOK_DON
        else:
            # Jittery alternating 8th groove with Beat-2 Ka and Beat-4 Don
            oni_raw[base + 0] = TOK_DON
            oni_raw[base + 6] = TOK_KA
            oni_raw[base + 12] = TOK_KA
            oni_raw[base + 18] = TOK_DON
            oni_raw[base + 24] = TOK_KA
            oni_raw[base + 30] = TOK_DON
            oni_raw[base + 36] = TOK_DON
            oni_raw[base + 42] = TOK_KA

    pol = _polish_ml_course_tokens(oni_raw, "Oni", nm, feats, [(16, 25)], cfg)
    lines = [
        "TITLE:Oni Ergonomics Regression",
        "SUBTITLE:--Test",
        "BPM:140.00",
        "WAVE:audio.ogg",
        "OFFSET:0.000",
        "DEMOSTART:0.00",
        "GENRE:Anime",
        "SCOREMODE:2",
        "",
        "COURSE:Oni",
        "LEVEL:8",
        "BALLOON:",
        "SCOREINIT:400,1200",
        "SCOREDIFF:100",
        "",
        "#START",
    ]
    for m in range(nm):
        lines.append(compress_measure_tokens(pol[m * 48 : (m + 1) * 48]) + ",")
    lines.append("#END")
    tja = "\n".join(lines) + "\n"

    assert validate_tja(tja) == []
    rep = evaluate_tja_namco_quality(tja)
    m_oni = rep.courses["Oni"]
    assert m_oni.cluster16_odd_ratio >= 0.70, f"odd ratio {m_oni.cluster16_odd_ratio:.2%}"
    assert 0.45 <= m_oni.trans16_same_color_ratio <= 0.78, f"16th same {m_oni.trans16_same_color_ratio:.2%}"
    assert 0.42 <= m_oni.trans8_switch_color_ratio <= 0.78, f"8th switch {m_oni.trans8_switch_color_ratio:.2%}"
    assert (m_oni.beat4_ka_ratio >= m_oni.beat2_ka_ratio - 0.03) or (m_oni.beat4_ka_ratio >= 0.45), (
        f"B4={m_oni.beat4_ka_ratio:.2%} vs B2={m_oni.beat2_ka_ratio:.2%}"
    )


def test_reconcile_ml_course_suite_ratios_gogo_lift_quiet_intro_and_finale():
    from yt_to_tja.ml.polish import _reconcile_ml_course_suite
    from yt_to_tja.scoring import enforce_monotonic_course_levels

    nm = 36
    T = nm * 48
    feats = np.full((T, AUDIO_FEAT_DIM), 0.4, dtype=np.float32)
    feats[:, 144:192] = 0.5
    feats[:, -4] = 0.7
    # Bar 0 is silent; bars 1..4 are active quiet intro vocals; bars 5..35 are main song
    feats[:48, -4] = 0.02
    feats[48 : 5 * 48, -4] = 0.45
    gogo_ranges = [(20, 31)]
    cfg = ChartConfig(difficulties=["Easy", "Normal", "Hard", "Oni"], drumroll_sensitivity=0.0)

    easy = np.zeros(T, dtype=np.int64)
    normal = np.zeros(T, dtype=np.int64)
    hard = np.zeros(T, dtype=np.int64)
    oni = np.zeros(T, dtype=np.int64)

    for m in range(5, 34):
        b = m * 48
        in_gg = 20 <= m <= 31
        # Oni: sparse verses (1-2 notes), dense Go-Go (10 notes) -> triggers >1.50x lift relief
        if in_gg:
            for off in (0, 6, 12, 18, 24, 27, 30, 36, 42):
                oni[b + off] = TOK_DON if off % 12 == 0 else TOK_KA
        else:
            oni[b + 0] = TOK_DON
            oni[b + 24] = TOK_KA
        # Hard: too close to Oni (>0.82x) -> triggers Hard/Oni thinning
        for off in (0, 6, 12, 18, 24, 30, 36, 42):
            hard[b + off] = TOK_DON if off % 12 == 0 else TOK_KA
        # Normal: too sparse (<0.24x) -> triggers Normal/Oni enrichment
        normal[b + 0] = TOK_DON
        # Easy: reasonable quarter anchor
        easy[b + 0] = TOK_DON
        if in_gg:
            easy[b + 24] = TOK_KA

    # Place finale Big Note on bar 33 Beat 1 for every course
    for arr in (easy, normal, hard, oni):
        arr[33 * 48] = TOK_BIG_DON

    suite = _reconcile_ml_course_suite(
        {"Easy": easy, "Normal": normal, "Hard": hard, "Oni": oni},
        ["Easy", "Normal", "Hard", "Oni"],
        nm,
        feats,
        gogo_ranges,
        cfg,
    )

    # Bar 0 (silent) remains empty; bars 1..4 (active quiet intro) receive phrasing!
    assert np.all(suite["Oni"][:48] == TOK_EMPTY)
    assert int(np.sum(suite["Oni"][48 : 5 * 48] != TOK_EMPTY)) >= 4

    # Cross-difficulty note ratios are in official Namco bands
    o_n = int(np.sum((suite["Oni"] >= TOK_DON) & (suite["Oni"] <= TOK_BIG_KA)))
    h_n = int(np.sum((suite["Hard"] >= TOK_DON) & (suite["Hard"] <= TOK_BIG_KA)))
    n_n = int(np.sum((suite["Normal"] >= TOK_DON) & (suite["Normal"] <= TOK_BIG_KA)))
    e_n = int(np.sum((suite["Easy"] >= TOK_DON) & (suite["Easy"] <= TOK_BIG_KA)))
    assert 0.50 <= h_n / o_n <= 0.78
    assert 0.28 <= n_n / o_n <= 0.54
    assert 0.16 <= e_n / o_n <= 0.36

    # Normal must NOT leak long consecutive 8th-note streams during suite reconciliation
    n_hits = np.where((suite["Normal"] >= TOK_DON) & (suite["Normal"] <= TOK_BIG_KA))[0]
    max_n_8th = cur_n_8th = 1 if len(n_hits) > 0 else 0
    for k in range(1, len(n_hits)):
        if int(n_hits[k] - n_hits[k - 1]) == 6:
            cur_n_8th += 1
            max_n_8th = max(max_n_8th, cur_n_8th)
        else:
            cur_n_8th = 1
    assert max_n_8th <= 4, f"Normal suite reconciliation leaked an {max_n_8th}-note 8th stream"

    # Every course preserves a Finale Big Note (3 or 4)
    for cname, arr in suite.items():
        nz = np.where((arr != TOK_EMPTY) & (arr != TOK_ROLL_CONT))[0]
        assert int(arr[nz[-1]]) in (TOK_BIG_DON, TOK_BIG_KA), f"{cname} lost finale Big Note"

    # Monotonic LEVEL helper resolves Hard==Oni collisions while honoring overrides
    adj = enforce_monotonic_course_levels({"Easy": 3, "Normal": 5, "Hard": 7, "Oni": 7})
    assert adj["Easy"] < adj["Normal"] < adj["Hard"] < adj["Oni"]
    adj_ov = enforce_monotonic_course_levels({"Easy": 3, "Normal": 5, "Hard": 7, "Oni": 7}, {"Oni": 7})
    assert adj_ov["Oni"] == 7 and adj_ov["Hard"] == 6


def test_polish_pass3b_live_odd_ratio_and_normal_8th_chain_cap():
    from yt_to_tja.ml.polish import _find_16th_clusters, _run_light_safety_cleanup

    # 1. Pass 3b updates odd_cnt / total_cnt live and stops once odd_ratio >= 0.86
    nm = 24
    T = nm * 48
    feats = np.full((T, AUDIO_FEAT_DIM), 0.5, dtype=np.float32)
    feats[:, 144:192] = 0.6
    feats[:, -4] = 0.7
    feats[:, -3] = 0.6
    feats[:, -1] = 0.4
    cfg = ChartConfig(difficulties=["Oni"], drumroll_sensitivity=0.0, big_note_sensitivity=0.0)

    oni_raw = np.zeros(T, dtype=np.int64)
    # 14 odd 3-note clusters (bars 0..13) + 5 even 2-note clusters (bars 14..18) => 14/19 = 0.737 < 0.75
    for m in range(14):
        b = m * 48
        oni_raw[b + 0] = TOK_DON
        oni_raw[b + 3] = TOK_DON
        oni_raw[b + 6] = TOK_KA
        oni_raw[b + 24] = TOK_DON
    for m in range(14, 19):
        b = m * 48
        oni_raw[b + 0] = TOK_DON
        oni_raw[b + 3] = TOK_KA
        oni_raw[b + 24] = TOK_DON
    # Quiet anchor on bar 19 so finale isn't inside the even clusters
    oni_raw[19 * 48] = TOK_DON

    pol = _polish_ml_course_tokens(oni_raw, "Oni", nm, feats, [], cfg)
    cls = _find_16th_clusters(pol)
    odd_c = sum(1 for cl in cls if len(cl) % 2 == 1)
    even_c = len(cls) - odd_c
    # After extending 3 of the 5 even clusters, odd_ratio hits 17/19 = 0.895 >= 0.86 -> last 2 even clusters stay untouched!
    assert odd_c / float(len(cls)) >= 0.86
    assert even_c == 2, f"Pass 3b over-edited trailing even clusters (expected 2 left, got {even_c})"

    # 2. _run_light_safety_cleanup caps a pre-existing Normal 8th-note stream to <= 4 while keeping finale Big Don
    norm = np.zeros(4 * 48, dtype=np.int64)
    for k in range(10):
        norm[k * 6] = TOK_DON if k % 2 == 0 else TOK_KA
    norm[3 * 48] = TOK_BIG_DON
    rms_t = np.full(len(norm), 0.5, dtype=np.float32)
    low_t = np.full(len(norm), 0.6, dtype=np.float32)
    high_t = np.full(len(norm), 0.4, dtype=np.float32)
    _run_light_safety_cleanup(norm, "Normal", 4, rms_t, low_t, high_t)

    nh = np.where((norm >= TOK_DON) & (norm <= TOK_BIG_KA))[0]
    max_8 = cur_8 = 1
    for k in range(1, len(nh)):
        if int(nh[k] - nh[k - 1]) == 6:
            cur_8 += 1
            max_8 = max(max_8, cur_8)
        else:
            cur_8 = 1
    assert max_8 <= 4, f"_run_light_safety_cleanup left a {max_8}-note 8th chain on Normal"
    assert int(norm[nh[-1]]) == TOK_BIG_DON


def test_audio_phrase_symmetry_breath_protection_and_groove_grouping():
    from yt_to_tja.ml.polish import (
        _apply_audio_phrase_symmetry,
        _group_ping_pong_chains,
        _is_protected_breath_slot,
    )

    # 1. Audio self-similarity copies bars 0..2 of a matched 4-bar phrase while leaving bar 3 as turnaround
    nm = 16
    T = nm * 48
    rng = np.random.default_rng(123)
    feats = np.zeros((T, AUDIO_FEAT_DIM), dtype=np.float32)
    feats[:, -4] = 0.75
    # Create distinct 4-bar audio motif for bars 0..3 and repeat it on bars 8..11
    motif_mel = rng.standard_normal((4 * 48, 48)).astype(np.float32)
    other_mel = rng.standard_normal((4 * 48, 48)).astype(np.float32)
    feats[0 : 4 * 48, :48] = motif_mel
    feats[4 * 48 : 8 * 48, :48] = other_mel
    feats[8 * 48 : 12 * 48, :48] = motif_mel + 0.02 * rng.standard_normal((4 * 48, 48)).astype(np.float32)
    feats[12 * 48 : 16 * 48, :48] = rng.standard_normal((4 * 48, 48)).astype(np.float32)

    toks = np.zeros(T, dtype=np.int64)
    for m in range(4):
        b = m * 48
        toks[b + 0] = TOK_DON
        toks[b + 12] = TOK_DON
        toks[b + 24] = TOK_KA
    # Bars 8..11 start with drifted colors, plus a distinct bar-11 turnaround
    for m in range(8, 12):
        b = m * 48
        toks[b + 0] = TOK_KA
        toks[b + 12] = TOK_DON
        toks[b + 24] = TOK_DON
    toks[11 * 48 + 36] = TOK_KA  # Distinct bar-3 turnaround

    _apply_audio_phrase_symmetry(toks, "Hard", nm, feats, [], ticks_per_meas=48)
    for k in range(3):
        assert np.array_equal(toks[(8 + k) * 48 : (9 + k) * 48], toks[k * 48 : (k + 1) * 48])
    # Bar 11 (turnaround) must stay untouched
    assert toks[11 * 48 + 36] == TOK_KA

    # 2. _is_protected_breath_slot protects quiet bars, empty recovery bars, and bar-4 breath tails
    bar_rms = np.full(8, 0.8, dtype=np.float32)
    bar_rms[2] = 0.20  # quiet vocal breath bar
    flux = np.full(8 * 48, 0.5, dtype=np.float32)
    arr = np.zeros(8 * 48, dtype=np.int64)
    # Bar 3 (m % 4 == 3): 2 hits in beats 1-2, intentional empty breath tail on beats 3-4
    arr[3 * 48 + 0] = TOK_DON
    arr[3 * 48 + 12] = TOK_KA
    # Bar 4: active bar with hits in both halves
    arr[4 * 48 + 0] = TOK_DON
    arr[4 * 48 + 36] = TOK_KA
    assert _is_protected_breath_slot(arr, 2 * 48 + 12, bar_rms, 0.8, flux, 0.5)  # quiet bar
    assert _is_protected_breath_slot(arr, 5 * 48 + 0, bar_rms, 0.8, flux, 0.5)   # empty recovery bar
    assert _is_protected_breath_slot(arr, 3 * 48 + 30, bar_rms, 0.8, flux, 0.5)  # bar-4 breath tail
    assert not _is_protected_breath_slot(arr, 4 * 48 + 12, bar_rms, 0.8, flux, 0.5)

    # 3. _group_ping_pong_chains turns long 12121212 into ergonomic 2-note pairs (11221122)
    pp = np.zeros(2 * 48, dtype=np.int64)
    for k in range(16):
        pp[k * 6] = TOK_DON if (k % 2 == 0) else TOK_KA
    _group_ping_pong_chains(pp, "Hard", alt_cap=5, ticks_per_meas=48)
    cols = [0 if pp[k * 6] == TOK_DON else 1 for k in range(16)]
    max_alt = cur_alt = 1
    for i in range(1, len(cols)):
        if cols[i] != cols[i - 1]:
            cur_alt += 1
            max_alt = max(max_alt, cur_alt)
        else:
            cur_alt = 1
    assert max_alt <= 3, f"Expected grouped 2-note pairs (max_alt<=3), got cols={cols}"


def test_musical_finale_strong_beat_landing_and_closing_cadence():
    from yt_to_tja.evaluator import evaluate_tja_namco_quality

    nm = 32
    T = nm * 48
    feats = np.full((T, AUDIO_FEAT_DIM), 0.5, dtype=np.float32)
    feats[:, 144:192] = 0.6
    feats[:, -4] = 0.85
    # Realistic audio decay: bar 28 strong through beat 1..3, bar 29 Beat 1 strong landing, bars 30-31 fadeout
    feats[29 * 48 : 29 * 48 + 12, -4] = 0.82
    feats[29 * 48 + 12 : 30 * 48, -4] = 0.35
    feats[30 * 48 :, -4] = 0.08
    feats[29 * 48 : 29 * 48 + 12, 144:192] = 0.90
    feats[29 * 48 + 12 :, 144:192] = 0.15
    cfg = ChartConfig(difficulties=["Hard"], drumroll_sensitivity=0.0)

    # Hard raw chart with abrupt Beat-2 finale on bar 29 (`2400,` -> `0, 0,`)
    hard_raw = np.zeros(T, dtype=np.int64)
    for m in range(29):
        b = m * 48
        for off in (0, 6, 12, 18, 24, 30, 36, 42):
            hard_raw[b + off] = TOK_DON if (off % 24 < 12) else TOK_KA
    hard_raw[29 * 48 + 0] = TOK_KA
    hard_raw[29 * 48 + 12] = TOK_BIG_KA  # Weak Beat-2 finale!

    def _to_tja(arr: np.ndarray) -> str:
        lines = [
            "TITLE:Finale Check",
            "SUBTITLE:--Test",
            "BPM:200.00",
            "WAVE:audio.ogg",
            "OFFSET:0.000",
            "DEMOSTART:0.00",
            "GENRE:Game Music",
            "SCOREMODE:2",
            "",
            "COURSE:Hard",
            "LEVEL:7",
            "BALLOON:",
            "SCOREINIT:500,1500",
            "SCOREDIFF:100",
            "",
            "#START",
        ]
        for m in range(nm):
            lines.append(compress_measure_tokens(arr[m * 48 : (m + 1) * 48]) + ",")
        lines.append("#END")
        return "\n".join(lines) + "\n"

    # Raw Beat-2 finale MUST be flagged by evaluator!
    raw_rep = evaluate_tja_namco_quality(_to_tja(hard_raw))
    raw_chk = {c.name: c for c in raw_rep.checks}
    assert not raw_chk["Hard Finale Strong-Beat Landing (Beat 1/3)"].passed
    assert not raw_rep.courses["Hard"].finale_strong_beat_ok

    # Polished chart anchors finale on Beat 1/3, prunes weak tail, shapes 3-note closing pickup, and passes!
    hard_pol = _polish_ml_course_tokens(hard_raw, "Hard", nm, feats, [(16, 25)], cfg)
    pol_tja = _to_tja(hard_pol)
    assert validate_tja(pol_tja) == []
    pol_rep = evaluate_tja_namco_quality(pol_tja)
    pol_chk = {c.name: c for c in pol_rep.checks}
    assert pol_rep.courses["Hard"].finale_char in ("3", "4")
    assert pol_rep.courses["Hard"].finale_strong_beat_ok
    assert pol_chk["Hard Finale Strong-Beat Landing (Beat 1/3)"].passed
    assert pol_chk["Hard Finale Big-Note Pre-Clearance (>=0.5b)"].passed

    # Verify crisp 3-note closing 16th pickup leads into the strong-beat finale
    nz = np.where((hard_pol != TOK_EMPTY) & (hard_pol != TOK_ROLL_CONT))[0]
    fin_t = int(nz[-1])
    assert (fin_t % 48) in (0, 24)
    pickup_ticks = [k for k in range(fin_t - 12, fin_t) if TOK_DON <= int(hard_pol[k]) <= TOK_BIG_KA]
    assert pickup_ticks == [fin_t - 12, fin_t - 9, fin_t - 6]


def test_hard_16th_combo_density_scales_with_length_and_flagged_by_evaluator():
    from yt_to_tja.evaluator import evaluate_tja_namco_quality
    from yt_to_tja.ml.polish import _find_16th_clusters

    nm = 160
    T = nm * 48
    feats = np.full((T, AUDIO_FEAT_DIM), 0.5, dtype=np.float32)
    feats[:, 144:192] = 0.85  # High-energy 200 BPM boss track flux
    feats[:, -4] = 0.85
    feats[:, -3] = 0.55
    feats[:, -1] = 0.45
    gogo = [(32, 47), (96, 119), (136, 151)]
    cfg = ChartConfig(difficulties=["Hard"], drumroll_sensitivity=0.0)

    # Flat 8th-note Hard chart with only 6 clusters across 158 active bars (~3.8%!)
    hard_raw = np.zeros(T, dtype=np.int64)
    for m in range(nm - 2):
        b = m * 48
        for off in (0, 6, 12, 18, 24, 30, 36, 42):
            hard_raw[b + off] = TOK_DON if (off % 24 < 12) else TOK_KA
    for m in (15, 35, 55, 75, 105, 135):
        b = m * 48
        hard_raw[b + 24] = TOK_DON
        hard_raw[b + 27] = TOK_DON
        hard_raw[b + 30] = TOK_DON
        hard_raw[b + 33] = TOK_EMPTY
    hard_raw[(nm - 2) * 48] = TOK_BIG_DON

    def _to_tja(arr: np.ndarray) -> str:
        lines = [
            "TITLE:Boss Hard Scaling",
            "SUBTITLE:--Test",
            "BPM:200.00",
            "WAVE:audio.ogg",
            "OFFSET:0.000",
            "DEMOSTART:0.00",
            "GENRE:Game Music",
            "SCOREMODE:2",
            "",
            "COURSE:Hard",
            "LEVEL:7",
            "BALLOON:",
            "SCOREINIT:500,1500",
            "SCOREDIFF:100",
            "",
            "#START",
        ]
        for m in range(nm):
            lines.append(compress_measure_tokens(arr[m * 48 : (m + 1) * 48]) + ",")
        lines.append("#END")
        return "\n".join(lines) + "\n"

    # Raw flat chart must FAIL evaluator's Hard 16th-Combo Density check
    raw_rep = evaluate_tja_namco_quality(_to_tja(hard_raw))
    raw_chk = {c.name: c for c in raw_rep.checks}
    assert not raw_chk["Hard 16th-Combo Density"].passed

    # Polished Hard scales 16th combos proportionally (~25%+ of active bars), stays 100% single-color & len<=3
    hard_pol = _polish_ml_course_tokens(hard_raw, "Hard", nm, feats, gogo, cfg)
    pol_tja = _to_tja(hard_pol)
    assert validate_tja(pol_tja) == []
    cls = _find_16th_clusters(hard_pol)
    assert len(cls) >= 32, f"Expected >=32 scaled Hard 16th combos on 158 active bars, got {len(cls)}"
    for cl in cls:
        assert len(cl) <= 3
        cols = {0 if hard_pol[t] in (TOK_DON, TOK_BIG_DON) else 1 for t in cl}
        assert len(cols) == 1
    pol_rep = evaluate_tja_namco_quality(pol_tja)
    pol_chk = {c.name: c for c in pol_rep.checks}
    assert pol_chk["Hard 16th-Combo Density"].passed
    assert pol_chk["Hard Single-Color 16th Discipline"].passed
    assert pol_chk["Hard Max 16th Cluster Cap (len>=5)"].passed


def test_length_scaled_specials_gogo_spans_and_hard_breathing_check():
    from yt_to_tja.analyzer import _detect_measure_energies_and_gogo
    from yt_to_tja.config import GridStepFeature
    from yt_to_tja.evaluator import evaluate_tja_namco_quality

    # 1. ML Pass 1 specials scale proportionally on a 200-bar 200 BPM song + use wider 2-beat spans
    nm = 200
    T = nm * 48
    feats = np.full((T, AUDIO_FEAT_DIM), 0.5, dtype=np.float32)
    feats[:, 144:192] = 0.7
    feats[:, -4] = 0.8
    cfg = ChartConfig(difficulties=["Hard"], drumroll_sensitivity=0.5)
    gogo = [(24, 39), (88, 103), (152, 167)]

    raw_200 = np.zeros(T, dtype=np.int64)
    for m in range(nm - 2):
        b = m * 48
        raw_200[b + 0] = TOK_DON
        raw_200[b + 24] = TOK_KA
    pol_200 = _polish_ml_course_tokens(raw_200, "Hard", nm, feats, gogo, cfg, bpm=200.0)
    rolls = int(np.sum((pol_200 == TOK_ROLL_START) | (pol_200 == 6)))
    bals = int(np.sum(pol_200 == TOK_BALLOON_START))
    assert (rolls + bals) >= 4, f"Expected >=4 scaled specials on 200-bar song, got {rolls + bals}"
    assert bals >= 2, f"Expected >=2 scaled balloons on 200-bar song, got {bals}"
    # Verify high-BPM (200 BPM) balloon got 2-beat (24-tick) span instead of cramped 1-beat (12-tick)
    b_start = int(np.where(pol_200 == TOK_BALLOON_START)[0][0])
    b_end = b_start + 1
    while b_end < T and pol_200[b_end] != TOK_ROLL_END:
        b_end += 1
    assert (b_end - b_start) == 24

    # 2. ML _gogo_probs_to_ranges suppresses tiny 4-bar flickers at 200 BPM / 200 bars while keeping >=6-bar choruses
    probs = np.zeros(nm * 48, dtype=np.float32)
    probs[20 * 48 : 24 * 48] = 0.95   # Tiny 4-bar flicker -> dropped at 200 BPM
    probs[60 * 48 : 72 * 48] = 0.95   # Real 12-bar chorus -> kept
    probs[140 * 48 : 152 * 48] = 0.95 # Real 12-bar chorus -> kept
    ranges = _gogo_probs_to_ranges(probs, nm, bpm=200.0)
    assert ranges == [(60, 71), (140, 151)]

    # 3. Procedural Go-Go multi-chorus scaling expands a single 12-bar peak on a 180-bar song into >=2 distinct choruses
    nm_p = 180
    steps_p = []
    for m in range(nm_p):
        # One 12-bar loud peak (40..51) + two moderate 16-bar choruses (96..111, 144..159) + quieter verses (0.35)
        if 40 <= m <= 51:
            bar_r, ons = 1.0, 0.9
        elif (96 <= m <= 111) or (144 <= m <= 159):
            bar_r, ons = 0.62, 0.65
        else:
            bar_r, ons = 0.35, 0.35
        for s in range(16):
            steps_p.append(
                GridStepFeature(
                    measure_index=m,
                    step_index=s,
                    time_sec=(m * 16 + s) * 0.075,
                    onset_strength=ons,
                    is_onset_peak=(s % 4 == 0),
                    rms=bar_r,
                    spectral_centroid=1500.0,
                    spectral_bandwidth=1200.0,
                    high_low_ratio=0.5,
                )
            )
    _, gogo_p = _detect_measure_energies_and_gogo(steps_p, nm_p, 16)
    assert len(gogo_p) >= 2, f"Expected multi-chorus Go-Go split on 180-bar song, got {gogo_p}"
    assert max(e - s + 1 for s, e in gogo_p) <= 24

    # 4. Evaluator Hard Phrase Breathing Room catches 200-note no-rest marathon and passes breathable chart
    def _hard_tja(bar_lines):
        return "\n".join([
            "TITLE:Breath Test",
            "SUBTITLE:--Test",
            "BPM:200.00",
            "WAVE:audio.ogg",
            "OFFSET:0.000",
            "DEMOSTART:0.00",
            "GENRE:Game Music",
            "SCOREMODE:2",
            "",
            "COURSE:Hard",
            "LEVEL:7",
            "BALLOON:",
            "SCOREINIT:500,1500",
            "SCOREDIFF:100",
            "",
            "#START",
            *bar_lines,
            "#END",
            "",
        ])

    marathon_bars = ["11221122,"] * 30 + ["3,"]  # 240 notes with 0 rests >= 1.5 beats!
    rep_bad = evaluate_tja_namco_quality(_hard_tja(marathon_bars))
    chk_bad = {c.name: c for c in rep_bad.checks}
    assert not chk_bad["Hard Phrase Breathing Room (Max <1.5b Streak)"].passed
    assert rep_bad.courses["Hard"].max_no_breath_streak >= 200

    breath_bars = (["11221122,", "11221122,", "11221122,", "11221000,"] * 7) + ["3,"]
    rep_ok = evaluate_tja_namco_quality(_hard_tja(breath_bars))
    chk_ok = {c.name: c for c in rep_ok.checks}
    assert chk_ok["Hard Phrase Breathing Room (Max <1.5b Streak)"].passed
    assert rep_ok.courses["Hard"].max_no_breath_streak <= 32








