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
    chart_cfg = ChartConfig(difficulties=["Easy", "Normal", "Hard", "Oni"], stem_mode="fast")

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
    feats[:, 192] = 0.85
    feats[:, 193] = 0.7  # low
    feats[:, 195] = 0.4  # high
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
    feats[:, 193] = 0.4  # low
    feats[:, 195] = 0.7  # high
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
    feats[:, 192] = 0.8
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
    feats[:, 192] = 0.6
    feats[:, 193] = 0.5
    feats[:, 195] = 0.55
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
    feats[:, 192] = 0.7
    # Bar 0 is silent; bars 1..4 are active quiet intro vocals; bars 5..35 are main song
    feats[:48, 192] = 0.02
    feats[48 : 5 * 48, 192] = 0.45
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
    feats[:, 192] = 0.7
    feats[:, 193] = 0.6
    feats[:, 195] = 0.4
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
    feats[:, 192] = 0.75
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
    feats[:, 192] = 0.85
    # Realistic audio decay: bar 28 strong through beat 1..3, bar 29 Beat 1 strong landing, bars 30-31 fadeout
    feats[29 * 48 : 29 * 48 + 12, 192] = 0.82
    feats[29 * 48 + 12 : 30 * 48, 192] = 0.35
    feats[30 * 48 :, 192] = 0.08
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
    feats[:, 192] = 0.85
    feats[:, 193] = 0.55
    feats[:, 195] = 0.45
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
    feats[:, 192] = 0.8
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


def test_hard_continuous_chain_cap_barline_clusters_and_evaluator_rubric():
    from yt_to_tja.evaluator import evaluate_tja_namco_quality
    from yt_to_tja.ml.polish import (
        _enrich_hard_16th_combos,
        _enforce_hard_continuous_chain_cap,
        _find_16th_clusters,
        _reconcile_ml_course_suite,
        _run_light_safety_cleanup,
    )

    def _max_fast_chain(arr: np.ndarray, gogo_set: set[int], only_gogo: bool | None = None) -> int:
        hits = np.where((arr >= TOK_DON) & (arr <= TOK_BIG_KA))[0]
        if len(hits) == 0:
            return 0
        best = cur = 1
        for k in range(1, len(hits)):
            tp, tc = int(hits[k - 1]), int(hits[k])
            if (tc - tp) <= 6:
                cur += 1
            else:
                cur = 1
            in_gg = (tc // 48) in gogo_set
            if only_gogo is None or (in_gg == only_gogo):
                best = max(best, cur)
        return best

    def _to_tja(arr: np.ndarray, nm: int, bpm_val: float = 200.0, gogo: list[tuple[int, int]] | None = None) -> str:
        gg_set = {m for s, e in (gogo or []) for m in range(s, e + 1)}
        lines = [
            "TITLE:Universal Collapse Stamina Check",
            "SUBTITLE:--Test",
            f"BPM:{bpm_val:.2f}",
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
        in_gg = False
        for m in range(nm):
            want = m in gg_set
            if want and not in_gg:
                lines.append("#GOGOSTART")
                in_gg = True
            elif not want and in_gg:
                lines.append("#GOGOEND")
                in_gg = False
            lines.append(compress_measure_tokens(arr[m * 48 : (m + 1) * 48]) + ",")
        if in_gg:
            lines.append("#GOGOEND")
        lines.append("#END")
        return "\n".join(lines) + "\n"

    # 1. Full 200 BPM ML polish: 29-note non-Go-Go 8th walls + 26-note Go-Go wall with 1110 | 1110 barline chain
    nm = 40
    T = nm * 48
    gogo = [(20, 31)]
    gogo_set = set(range(20, 32))
    feats = np.full((T, AUDIO_FEAT_DIM), 0.5, dtype=np.float32)
    feats[:, 144:192] = 0.75
    feats[:, 192] = 0.85
    feats[:, 193] = 0.55
    feats[:, 195] = 0.45
    cfg = ChartConfig(difficulties=["Hard"], drumroll_sensitivity=0.0)

    hard_raw = np.zeros(T, dtype=np.int64)
    # Non-Go-Go bars 0..19: solid 8th-note 11222111 walls (160 notes straight!) + protected Big Note + intact 3-note cluster
    for m in range(38):
        b = m * 48
        for off in (0, 6, 12, 18, 24, 30, 36, 42):
            hard_raw[b + off] = TOK_DON if off in (0, 6, 30, 36, 42) else TOK_KA
    # Protected Big Note on bar 4 Beat 1 and intact 3-note 16th cluster on bar 6 Beat 3
    hard_raw[4 * 48 + 0] = TOK_BIG_DON
    hard_raw[6 * 48 + 24] = TOK_DON
    hard_raw[6 * 48 + 27] = TOK_DON
    hard_raw[6 * 48 + 30] = TOK_DON
    hard_raw[6 * 48 + 33] = TOK_EMPTY
    # Oni-style barline-chained 1110 | 1110 inside Go-Go (bars 24 -> 25)
    hard_raw[24 * 48 + 36] = TOK_DON
    hard_raw[24 * 48 + 39] = TOK_DON
    hard_raw[24 * 48 + 42] = TOK_DON
    hard_raw[24 * 48 + 45] = TOK_EMPTY
    hard_raw[25 * 48 + 0] = TOK_DON
    hard_raw[25 * 48 + 3] = TOK_DON
    hard_raw[25 * 48 + 6] = TOK_DON
    hard_raw[25 * 48 + 9] = TOK_EMPTY
    hard_raw[38 * 48 + 0] = TOK_BIG_DON

    # Raw chart MUST fail both Hard stamina & phrase breathing checks in evaluator.py
    raw_rep = evaluate_tja_namco_quality(_to_tja(hard_raw, nm, bpm_val=200.0, gogo=gogo))
    raw_chk = {c.name: c for c in raw_rep.checks}
    assert not raw_chk["Hard Max Continuous 8th/16th Chain (<=0.5b)"].passed
    assert not raw_chk["Hard Phrase Breathing Room (Max <1.5b Streak)"].passed
    assert raw_rep.courses["Hard"].max_fast_chain >= 25

    # Polished 200 BPM Hard breaks walls cleanly into breathable phrases and de-chains 1110 | 1110
    hard_pol = _polish_ml_course_tokens(hard_raw, "Hard", nm, feats, gogo, cfg, bpm=200.0)
    pol_tja = _to_tja(hard_pol, nm, bpm_val=200.0, gogo=gogo)
    assert validate_tja(pol_tja) == []

    # Verify strict BPM-aware chain caps (<= 8 non-Go-Go, <= 12 Go-Go at 200 BPM)
    assert _max_fast_chain(hard_pol, gogo_set, only_gogo=False) <= 8
    assert _max_fast_chain(hard_pol, gogo_set, only_gogo=True) <= 12

    # Verify Beat 1 downbeats, Big Note at bar 4 Beat 1, and intact 3-note cluster at bar 6 Beat 3 survived
    assert hard_pol[4 * 48 + 0] in (TOK_BIG_DON, TOK_BIG_KA)
    assert all(TOK_DON <= int(hard_pol[6 * 48 + off]) <= TOK_BIG_KA for off in (24, 27, 30))
    for m in range(38):
        assert TOK_DON <= int(hard_pol[m * 48]) <= TOK_BIG_KA, f"Beat 1 was dropped on bar {m}"

    # Verify NO back-to-back 1110 | 1110 barline chains survive (all Hard 16th clusters spaced >= 18 ticks at 200 BPM)
    cls_pol = _find_16th_clusters(hard_pol)
    for i in range(1, len(cls_pol)):
        gap_cl = cls_pol[i][0] - cls_pol[i - 1][-1]
        assert gap_cl >= 18, f"Back-to-back Hard 16th clusters remained at 200 BPM: {cls_pol[i - 1]} -> {cls_pol[i]} (gap={gap_cl})"

    # Evaluator MUST pass both tightened Hard stamina & phrase breathing checks!
    pol_rep = evaluate_tja_namco_quality(pol_tja)
    pol_chk = {c.name: c for c in pol_rep.checks}
    assert pol_chk["Hard Max Continuous 8th/16th Chain (<=0.5b)"].passed, pol_chk["Hard Max Continuous 8th/16th Chain (<=0.5b)"]
    assert pol_chk["Hard Phrase Breathing Room (Max <1.5b Streak)"].passed, pol_chk["Hard Phrase Breathing Room (Max <1.5b Streak)"]
    assert pol_rep.courses["Hard"].max_fast_chain <= 12
    assert pol_rep.courses["Hard"].max_no_breath_streak <= 44

    # 2. BPM-awareness: 140 BPM uses <= 10 non-Go-Go / <= 14 Go-Go, whereas 200 BPM tightens to <= 8 / <= 12
    wall_140 = np.zeros(8 * 48, dtype=np.int64)
    for m in range(7):
        for off in (0, 6, 12, 18, 24, 30, 36, 42):
            wall_140[m * 48 + off] = TOK_DON
    wall_140[7 * 48] = TOK_BIG_DON
    wall_200 = wall_140.copy()
    rms_w = np.full(len(wall_140), 0.7, dtype=np.float32)
    _enforce_hard_continuous_chain_cap(wall_140, 8, [], rms_w, rms_w, bpm=140.0)
    _enforce_hard_continuous_chain_cap(wall_200, 8, [], rms_w, rms_w, bpm=200.0)
    assert _max_fast_chain(wall_140, set()) <= 10
    assert _max_fast_chain(wall_200, set()) <= 8
    assert _max_fast_chain(wall_140, set()) > _max_fast_chain(wall_200, set())

    # 3. _enrich_hard_16th_combos at 200 BPM never creates 1110 | 1110 and leaves >= 12-tick entry/release around injected combos
    nm_e = 36
    T_e = nm_e * 48
    arr_e = np.zeros(T_e, dtype=np.int64)
    for m in range(nm_e - 2):
        for off in (0, 6, 12, 18, 24, 30, 36, 42):
            arr_e[m * 48 + off] = TOK_DON if (off % 24 < 12) else TOK_KA
    # Pre-place a Beat-1 1110 on bar 16 so bar 15 Beat-4 MUST NOT receive 1110
    arr_e[16 * 48 + 0] = TOK_DON
    arr_e[16 * 48 + 3] = TOK_DON
    arr_e[16 * 48 + 6] = TOK_DON
    arr_e[16 * 48 + 9] = TOK_EMPTY
    arr_e[(nm_e - 2) * 48] = TOK_BIG_DON
    flx_e = np.full(T_e, 0.85, dtype=np.float32)
    low_e = np.full(T_e, 0.55, dtype=np.float32)
    hi_e = np.full(T_e, 0.45, dtype=np.float32)
    added_e = _enrich_hard_16th_combos(arr_e, nm_e, [(8, 23)], flx_e, low_e, hi_e, bpm=200.0)
    assert added_e > 0
    cls_e = _find_16th_clusters(arr_e)
    for i in range(1, len(cls_e)):
        assert (cls_e[i][0] - cls_e[i - 1][-1]) >= 18
    # Every newly injected 16th cluster at 200 BPM must have >= 12-tick release (no hit at cl[-1] + 6)
    for cl in cls_e:
        if cl[0] == 16 * 48:
            continue
        assert cl[-1] + 6 >= T_e or not (TOK_DON <= int(arr_e[cl[-1] + 6]) <= TOK_BIG_KA), (
            f"Injected 200 BPM Hard cluster {cl} lacked >=1.0-beat release"
        )

    # 4. Suite reconciliation & _run_light_safety_cleanup cannot re-bridge Hard breath gaps or 1110 | 1110
    oni_dense = np.zeros(T, dtype=np.int64)
    for m in range(38):
        for off in (0, 3, 6, 12, 18, 24, 27, 30, 36, 42):
            oni_dense[m * 48 + off] = TOK_DON if (off % 24 < 12) else TOK_KA
    oni_dense[38 * 48] = TOK_BIG_DON
    suite = _reconcile_ml_course_suite(
        {"Hard": hard_pol.copy(), "Oni": oni_dense},
        ["Hard", "Oni"],
        nm,
        feats,
        gogo,
        cfg,
        bpm=200.0,
    )
    assert _max_fast_chain(suite["Hard"], gogo_set, only_gogo=False) <= 8
    assert _max_fast_chain(suite["Hard"], gogo_set, only_gogo=True) <= 12

    # Direct _run_light_safety_cleanup check on raw 25-note wall + 1110 | 1110
    raw_clean = hard_raw.copy()
    _run_light_safety_cleanup(
        raw_clean, "Hard", nm, feats[:, 192], feats[:, 193], feats[:, 195],
        gogo_ranges=gogo, flux=feats[:, 144], bpm=200.0,
    )
    assert _max_fast_chain(raw_clean, gogo_set, only_gogo=False) <= 8
    assert _max_fast_chain(raw_clean, gogo_set, only_gogo=True) <= 12
    cls_rc = _find_16th_clusters(raw_clean)
    for i in range(1, len(cls_rc)):
        assert (cls_rc[i][0] - cls_rc[i - 1][-1]) >= 18


def test_audio_grounded_don_ka_fidelity_in_polish():
    from yt_to_tja.ml.polish import (
        _apply_audio_phrase_symmetry,
        _enrich_hard_16th_combos,
        _group_ping_pong_chains,
    )

    # 1a. _apply_audio_phrase_symmetry rejects moderate Mel cosine (~0.89 < 0.92) so dense tracks don't false-trigger
    nm = 16
    T = nm * 48
    rng = np.random.default_rng(42)
    feats = np.zeros((T, AUDIO_FEAT_DIM), dtype=np.float32)
    feats[:, 192] = 0.8
    base_mel = rng.standard_normal((4 * 48, 48)).astype(np.float32)
    ortho_mel = rng.standard_normal((4 * 48, 48)).astype(np.float32)
    # Construct ~0.89 Mel cosine (cos ~ 1 / sqrt(1 + 0.52^2) ~ 0.887)
    feats[0 : 4 * 48, :48] = base_mel
    feats[4 * 48 : 8 * 48, :48] = rng.standard_normal((4 * 48, 48)).astype(np.float32)
    feats[8 * 48 : 12 * 48, :48] = base_mel + 0.52 * ortho_mel
    feats[12 * 48 : 16 * 48, :48] = rng.standard_normal((4 * 48, 48)).astype(np.float32)

    toks = np.zeros(T, dtype=np.int64)
    for m in range(4):
        b = m * 48
        toks[b + 0], toks[b + 12], toks[b + 24] = TOK_DON, TOK_DON, TOK_DON
    for m in range(8, 12):
        b = m * 48
        toks[b + 0], toks[b + 12], toks[b + 24] = TOK_KA, TOK_KA, TOK_KA

    _apply_audio_phrase_symmetry(toks, "Hard", nm, feats, [], ticks_per_meas=48)
    # Bars 8..10 must NOT be overwritten with Don-only template
    for m in range(8, 11):
        assert toks[m * 48 + 0] == TOK_KA
        assert toks[m * 48 + 12] == TOK_KA

    # 1b. High Mel (~0.97) but inverted onset-flux & timbre contour must also NOT stamp stale colors
    feats_inv = feats.copy()
    feats_inv[8 * 48 : 12 * 48, :48] = base_mel + 0.15 * ortho_mel  # ~0.988 cosine
    # Bar 0..2: strong flux on Beat 1/3, dark timbre (-0.4); Bar 8..10: strong flux on Beat 2/4, bright timbre (+0.4)
    for m in range(4):
        b = m * 48
        feats_inv[b : b + 12, 144:192] = 0.9
        feats_inv[b + 24 : b + 36, 144:192] = 0.9
        feats_inv[b + 12 : b + 24, 144:192] = 0.1
        feats_inv[b + 36 : b + 48, 144:192] = 0.1
        feats_inv[b : b + 48, 193] = 0.8
        feats_inv[b : b + 48, 195] = 0.3
    for m in range(8, 12):
        b = m * 48
        feats_inv[b : b + 12, 144:192] = 0.1
        feats_inv[b + 24 : b + 36, 144:192] = 0.1
        feats_inv[b + 12 : b + 24, 144:192] = 0.9
        feats_inv[b + 36 : b + 48, 144:192] = 0.9
        feats_inv[b : b + 48, 193] = 0.3
        feats_inv[b : b + 48, 195] = 0.8

    toks_inv = toks.copy()
    _apply_audio_phrase_symmetry(toks_inv, "Hard", nm, feats_inv, [], ticks_per_meas=48)
    for m in range(8, 11):
        assert toks_inv[m * 48 + 0] == TOK_KA
        assert toks_inv[m * 48 + 24] == TOK_KA

    # 1c. Mid-high Mel (~0.935) + matching flux/timbre contour copies rhythm while keeping target Don/Ka colors
    feats_mid = np.zeros((T, AUDIO_FEAT_DIM), dtype=np.float32)
    feats_mid[:, 192] = 0.8
    feats_mid[0 : 4 * 48, :48] = base_mel
    feats_mid[4 * 48 : 8 * 48, :48] = rng.standard_normal((4 * 48, 48)).astype(np.float32)
    # 0.37 noise -> cos ~ 1 / sqrt(1 + 0.37^2) ~ 0.938 (in [0.92, 0.95) rhythm-only tier!)
    feats_mid[8 * 48 : 12 * 48, :48] = base_mel + 0.37 * ortho_mel
    feats_mid[12 * 48 : 16 * 48, :48] = rng.standard_normal((4 * 48, 48)).astype(np.float32)
    for m in (*range(4), *range(8, 12)):
        b = m * 48
        feats_mid[b : b + 12, 144:192] = 0.9
        feats_mid[b + 12 : b + 24, 144:192] = 0.2
        feats_mid[b + 24 : b + 36, 144:192] = 0.9
        feats_mid[b + 36 : b + 48, 144:192] = 0.2
        feats_mid[b : b + 24, 193] = 0.7
        feats_mid[b : b + 24, 195] = 0.4
        feats_mid[b + 24 : b + 48, 193] = 0.4
        feats_mid[b + 24 : b + 48, 195] = 0.7

    toks_mid = np.zeros(T, dtype=np.int64)
    for m in range(4):
        b = m * 48
        toks_mid[b + 0], toks_mid[b + 12], toks_mid[b + 24], toks_mid[b + 36] = TOK_DON, TOK_DON, TOK_DON, TOK_DON
    for m in range(8, 12):
        b = m * 48
        # Target has Ka at Beat 1 & Beat 3 (missing Beat 2 & Beat 4)
        toks_mid[b + 0], toks_mid[b + 24] = TOK_KA, TOK_KA

    _apply_audio_phrase_symmetry(toks_mid, "Hard", nm, feats_mid, [], ticks_per_meas=48)
    for m in range(8, 11):
        b = m * 48
        # Rhythm positions from bars 0..2 were aligned (hits at 0, 12, 24, 36)
        assert toks_mid[b + 12] != TOK_EMPTY and toks_mid[b + 36] != TOK_EMPTY
        # Existing target Ka colors at Beat 1 & Beat 3 were preserved (NOT stamped to Don)
        assert toks_mid[b + 0] == TOK_KA
        assert toks_mid[b + 24] == TOK_KA
        # Newly filled tick 36 in bright second half chose Ka from audio brightness
        assert toks_mid[b + 36] == TOK_KA

    # 2a. _group_ping_pong_chains breaks a 6-note alternating chain at the minimum audio-aligned point (1 flip, not 3)
    pp6 = np.zeros(48, dtype=np.int64)
    low6 = np.full(48, 0.5, dtype=np.float32)
    high6 = np.full(48, 0.5, dtype=np.float32)
    # Orig: D K D K D K at ticks 0, 6, 12, 18, 24, 30; tick 18 (index 3) is actually bassy Don (low > high)
    for k in range(6):
        pp6[k * 6] = TOK_DON if (k % 2 == 0) else TOK_KA
    low6[0], high6[0] = 0.8, 0.3
    low6[6], high6[6] = 0.3, 0.8
    low6[12], high6[12] = 0.8, 0.3
    low6[18], high6[18] = 0.85, 0.25  # Bassy kick where Transformer put Ka -> best break point!
    low6[24], high6[24] = 0.8, 0.3
    low6[30], high6[30] = 0.3, 0.8
    orig6 = pp6.copy()
    _group_ping_pong_chains(pp6, "Hard", alt_cap=5, ticks_per_meas=48, low_t=low6, high_t=high6)
    flips = [k for k in range(6) if pp6[k * 6] != orig6[k * 6]]
    assert flips == [3], f"Expected minimal single audio-aligned flip at index 3, got flips={flips}"
    assert pp6[18] == TOK_DON

    # 2b. _group_ping_pong_chains chooses KKDD phase over blind DDKK when audio strongly favors KKDD
    pp8 = np.zeros(48, dtype=np.int64)
    low8 = np.zeros(48, dtype=np.float32)
    high8 = np.zeros(48, dtype=np.float32)
    for k in range(8):
        pp8[k * 6] = TOK_DON if (k % 2 == 0) else TOK_KA
        # Audio strongly wants K K D D K K D D
        want_ka = (k // 2) % 2 == 0
        high8[k * 6] = 0.95 if want_ka else 0.15
        low8[k * 6] = 0.15 if want_ka else 0.95
    _group_ping_pong_chains(pp8, "Hard", alt_cap=5, ticks_per_meas=48, low_t=low8, high_t=high8)
    got8 = [0 if pp8[k * 6] == TOK_DON else 1 for k in range(8)]
    assert got8 == [1, 1, 0, 0, 1, 1, 0, 0], f"Expected audio-driven KKDDKKDD, got {got8}"

    # 3. _enrich_hard_16th_combos follows existing Ka/Don anchors & high_t vs low_t instead of hard-coding B1=Don, B3=Ka
    nm_h = 32
    T_h = nm_h * 48
    arr_h = np.zeros(T_h, dtype=np.int64)
    flux_h = np.full(T_h, 0.85, dtype=np.float32)
    low_h = np.full(T_h, 0.50, dtype=np.float32)
    high_h = np.full(T_h, 0.50, dtype=np.float32)
    for m in range(nm_h - 2):
        b = m * 48
        # Beat 1 anchored as Ka (2), Beat 3 anchored as Don (1) across every bar!
        for off in (0, 6, 12, 18):
            arr_h[b + off] = TOK_KA
            high_h[b + off] = 0.85
            low_h[b + off] = 0.25
        for off in (24, 30, 36, 42):
            arr_h[b + off] = TOK_DON
            high_h[b + off] = 0.25
            low_h[b + off] = 0.85
    arr_h[(nm_h - 2) * 48] = TOK_BIG_DON

    added_h = _enrich_hard_16th_combos(arr_h, nm_h, [(8, 23)], flux_h, low_h, high_h, bpm=150.0)
    assert added_h > 0
    # Every newly added Beat-1 cluster must stay Ka (2220) and every Beat-3 cluster must stay Don (1110)!
    from yt_to_tja.ml.polish import _find_16th_clusters

    cls_h = _find_16th_clusters(arr_h)
    b1_cls = [cl for cl in cls_h if (cl[0] % 48) == 0]
    b3_cls = [cl for cl in cls_h if (cl[0] % 48) == 24]
    assert len(b1_cls) >= 2 and len(b3_cls) >= 2
    for cl in b1_cls:
        assert all(arr_h[t] == TOK_KA for t in cl), f"Beat-1 Ka anchor was overwritten to Don in {cl}"
    for cl in b3_cls:
        assert all(arr_h[t] == TOK_DON for t in cl), f"Beat-3 Don anchor was overwritten to Ka in {cl}"

    # 4. Full Hard polish Beat-1 Don anchoring never splits a Beat-1 2220 cluster into mixed 1220
    feats_b1 = np.full((T_h, AUDIO_FEAT_DIM), 0.5, dtype=np.float32)
    feats_b1[:, 144:192] = 0.7
    feats_b1[:, 192] = 0.8
    feats_b1[:, 193] = 0.45
    feats_b1[:, 195] = 0.65
    cfg_h = ChartConfig(difficulties=["Hard"], drumroll_sensitivity=0.0)
    pol_h = _polish_ml_course_tokens(arr_h, "Hard", nm_h, feats_b1, [(8, 23)], cfg_h, bpm=150.0)
    for cl in _find_16th_clusters(pol_h):
        cols_cl = {0 if pol_h[t] in (TOK_DON, TOK_BIG_DON) else 1 for t in cl}
        assert len(cols_cl) == 1, f"Hard 16th cluster became mixed-color after Beat-1 anchoring: {cl}"


def test_reconcile_breaks_bare_single_note_chains_and_enriches_flat_oni():
    from yt_to_tja.evaluator import evaluate_tja_namco_quality
    from yt_to_tja.ml.polish import _find_16th_clusters, _reconcile_ml_course_suite

    nm = 40
    T = nm * 48
    feats = np.full((T, AUDIO_FEAT_DIM), 0.5, dtype=np.float32)
    feats[:, 144:192] = 0.65
    feats[:, 192] = 0.72
    feats[:, 193] = 0.48
    feats[:, 195] = 0.58
    gogo_ranges = [(16, 27)]
    cfg = ChartConfig(difficulties=["Easy", "Normal", "Hard", "Oni"], drumroll_sensitivity=0.0)

    easy_raw = np.zeros(T, dtype=np.int64)
    normal_raw = np.zeros(T, dtype=np.int64)
    hard_raw = np.zeros(T, dtype=np.int64)
    oni_raw = np.zeros(T, dtype=np.int64)

    for m in range(nm - 1):
        b = m * 48
        # Easy: long bare Beat-1 chain (1, 1, 1, 1...)
        easy_raw[b] = TOK_DON
        # Normal: sparse quarter-note loop (1, 0, 2, 0...)
        normal_raw[b] = TOK_DON
        normal_raw[b + 24] = TOK_KA
        # Hard: active 8th-note bars (polish will enrich 16th bursts)
        for off in (0, 6, 12, 18, 24, 30, 36, 42):
            hard_raw[b + off] = TOK_DON if off in (0, 12, 24) else TOK_KA
        # Oni: boring flat quarter-note loop (1222, 1222, 1221, 1222...) with 0 16th clusters!
        oni_raw[b + 0] = TOK_DON
        oni_raw[b + 12] = TOK_KA
        oni_raw[b + 24] = TOK_KA
        oni_raw[b + 36] = TOK_DON if (m % 4 == 2) else TOK_KA

    for arr in (easy_raw, normal_raw, hard_raw, oni_raw):
        arr[(nm - 1) * 48] = TOK_BIG_DON

    pol_map = {
        cname: _polish_ml_course_tokens(arr, cname, nm, feats, gogo_ranges, cfg, bpm=166.0)
        for cname, arr in (("Easy", easy_raw), ("Normal", normal_raw), ("Hard", hard_raw), ("Oni", oni_raw))
    }
    suite = _reconcile_ml_course_suite(pol_map, ["Easy", "Normal", "Hard", "Oni"], nm, feats, gogo_ranges, cfg, bpm=166.0)

    lines = [
        "TITLE:Monotony Regression",
        "SUBTITLE:--Test",
        "BPM:166.00",
        "WAVE:audio.ogg",
        "OFFSET:0.000",
        "DEMOSTART:10.00",
        "GENRE:Variety",
        "SCOREMODE:2",
        "",
    ]
    for cname, lvl, si in (("Easy", 3, 1600), ("Normal", 4, 1100), ("Hard", 5, 700), ("Oni", 7, 500)):
        lines.extend([f"COURSE:{cname}", f"LEVEL:{lvl}", "BALLOON:", f"SCOREINIT:{si},{si * 3}", "SCOREDIFF:100", "", "#START"])
        for m in range(nm):
            lines.append(compress_measure_tokens(suite[cname][m * 48 : (m + 1) * 48]) + ",")
        lines.extend(["#END", ""])
    tja = "\n".join(lines)

    assert validate_tja(tja) == []
    rep = evaluate_tja_namco_quality(tja)
    hard_c = len(_find_16th_clusters(suite["Hard"]))
    oni_c = len(_find_16th_clusters(suite["Oni"]))
    assert oni_c >= max(10, hard_c), f"Expected Oni 16th clusters ({oni_c}) >= max(10, Hard={hard_c})"
    assert rep.courses["Easy"].max_bare_single_streak <= 4
    assert rep.courses["Normal"].max_bare_single_streak <= 3
    assert rep.courses["Oni"].max_flat_quarter_rhythm_streak <= 5
    by_name = {c.name: c for c in rep.checks}
    assert by_name["Oni 16th-Combo Phrasing Floor"].passed
    assert by_name["Easy Max Bare Single-Note Bar Streak"].passed
    assert by_name["Oni Max Flat Quarter-Note Bar Streak"].passed


def test_normal_outro_relieves_4bar_and_alternating_loops():
    """Verify Normal breaks alternating every-2nd-bar (02020202) and 4-bar outro loops."""
    from yt_to_tja.ml.polish import _polish_ml_course_tokens
    from yt_to_tja.ml.tja_parser import compress_measure_tokens

    nm = 36
    T = nm * 48
    feats = np.full((T, AUDIO_FEAT_DIM), 0.5, dtype=np.float32)
    feats[:, 144:192] = 0.55
    feats[:, 192] = 0.70
    feats[:, 193] = 0.45
    feats[:, 195] = 0.55
    cfg = ChartConfig(difficulties=["Normal"], drumroll_sensitivity=0.0)

    norm_raw = np.zeros(T, dtype=np.int64)
    # Verse bars 0..18: varied quarter/8th patterns
    for m in range(19):
        b = m * 48
        norm_raw[b] = TOK_DON
        norm_raw[b + 12] = TOK_DON if (m % 2 == 0) else TOK_KA
        norm_raw[b + 24] = TOK_KA
        if m % 3 == 0:
            norm_raw[b + 36] = TOK_DON
    # Outro bars 19..34: 4-bar / alternating loop like 10202202, 02020202, 10220202, 02020202
    for idx, m in enumerate(range(19, 35)):
        b = m * 48
        if idx % 2 == 1:
            for off in (6, 18, 30, 42):
                norm_raw[b + off] = TOK_KA
        elif idx % 4 == 0:
            norm_raw[b + 0] = TOK_DON
            norm_raw[b + 12] = TOK_KA
            norm_raw[b + 24] = TOK_KA
            norm_raw[b + 30] = TOK_KA
            norm_raw[b + 42] = TOK_KA
        else:
            norm_raw[b + 0] = TOK_DON
            norm_raw[b + 12] = TOK_KA
            norm_raw[b + 18] = TOK_KA
            norm_raw[b + 30] = TOK_KA
            norm_raw[b + 42] = TOK_KA
    norm_raw[35 * 48] = TOK_BIG_DON

    pol = _polish_ml_course_tokens(norm_raw, "Normal", nm, feats, [(8, 15)], cfg, bpm=184.0)
    outro_bars = [compress_measure_tokens(pol[m * 48 : (m + 1) * 48]) for m in range(19, 35)]
    assert outro_bars.count("02020202") <= 3, f"Normal outro kept repeating 02020202: {outro_bars}"
    assert len(set(outro_bars)) >= 5, f"Normal outro lacked bar diversity: {outro_bars}"


def test_hard_lv7_allows_mixed_16th_combos_and_passes_evaluator():
    """Verify Hard Lv 7+ preserves/generates 112/221/121 16th combos while keeping len<=3 and passing rubric."""
    from yt_to_tja.evaluator import evaluate_tja_namco_quality
    from yt_to_tja.ml.polish import _find_16th_clusters, _polish_ml_course_tokens
    from yt_to_tja.ml.tja_parser import compress_measure_tokens

    nm = 40
    T = nm * 48
    feats = np.full((T, AUDIO_FEAT_DIM), 0.5, dtype=np.float32)
    feats[:, 144:192] = 0.68
    feats[:, 192] = 0.78
    feats[:, 193] = 0.45
    feats[:, 195] = 0.60
    gogo = [(16, 27)]
    cfg = ChartConfig(difficulties=["Hard"], drumroll_sensitivity=0.0)

    hard_raw = np.zeros(T, dtype=np.int64)
    for m in range(nm - 1):
        b = m * 48
        hard_raw[b] = TOK_DON
        hard_raw[b + 12] = TOK_KA
        if m % 2 == 0:
            # 112 / 221 / 111 3-note 16th clusters
            hard_raw[b + 24] = TOK_DON
            hard_raw[b + 27] = TOK_DON
            hard_raw[b + 30] = TOK_KA if (m % 4 == 0) else TOK_DON
        else:
            hard_raw[b + 24] = TOK_KA
            hard_raw[b + 36] = TOK_DON
    hard_raw[(nm - 1) * 48] = TOK_BIG_DON

    pol = _polish_ml_course_tokens(hard_raw, "Hard", nm, feats, gogo, cfg, bpm=184.0, course_level=7)
    cls = _find_16th_clusters(pol)
    assert cls
    assert all(len(cl) <= 3 for cl in cls)
    mixed_cnt = sum(1 for cl in cls if len({0 if pol[t] in (TOK_DON, TOK_BIG_DON) else 1 for t in cl}) > 1)
    assert mixed_cnt >= 2, f"Expected mixed 112/221/121 16th combos on Hard Lv 7, got {mixed_cnt}"

    lines = [
        "TITLE:Hard Lv7 Mixed Test",
        "SUBTITLE:--Tester",
        "BPM:184.00",
        "WAVE:audio.ogg",
        "OFFSET:0.000",
        "DEMOSTART:10.00",
        "GENRE:Variety",
        "SCOREMODE:2",
        "",
        "COURSE:Hard",
        "LEVEL:7",
        "BALLOON:",
        "SCOREINIT:470,1480",
        "SCOREDIFF:120",
        "",
        "#START",
    ]
    in_gg = False
    gg_set = set(range(16, 28))
    for m in range(nm):
        if (m in gg_set) and not in_gg:
            lines.append("#GOGOSTART")
            in_gg = True
        elif (m not in gg_set) and in_gg:
            lines.append("#GOGOEND")
            in_gg = False
        lines.append(compress_measure_tokens(pol[m * 48 : (m + 1) * 48]) + ",")
    if in_gg:
        lines.append("#GOGOEND")
    lines.extend(["#END", ""])
    tja = "\n".join(lines)

    assert validate_tja(tja) == []
    rep = evaluate_tja_namco_quality(tja)
    by_name = {c.name: c for c in rep.checks}
    assert by_name["Hard Single-Color 16th Discipline"].passed, by_name["Hard Single-Color 16th Discipline"]


def test_creativity_cli_presets_verse_symmetry_and_hard_mixed_bands():
    import main as cli_main
    from yt_to_tja.config import get_creativity_profile
    from yt_to_tja.ml.polish import _apply_audio_phrase_symmetry, _find_16th_clusters

    # 1. CLI --creativity defaults to Balanced with ml_temperature=None (preset controlled), explicit override works
    parser = cli_main.build_parser()
    a_def = parser.parse_args(["--input", "song.ogg"])
    assert a_def.creativity == "Balanced"
    assert a_def.ml_temperature is None
    a_cre = parser.parse_args(["--input", "song.ogg", "--creativity", "Creative"])
    assert a_cre.creativity == "Creative"
    assert a_cre.ml_temperature is None
    a_ovr = parser.parse_args(["--input", "song.ogg", "--creativity", "Safe", "--ml-temperature", "0.65"])
    assert a_ovr.creativity == "Safe"
    assert abs(a_ovr.ml_temperature - 0.65) < 1e-6

    p_safe = get_creativity_profile("Safe")
    p_bal = get_creativity_profile("Balanced")
    p_cre = get_creativity_profile("Creative")
    assert p_safe.ml_temperature == 0.78 and p_safe.ml_top_p == 0.88
    assert p_bal.ml_temperature == 0.95 and p_bal.ml_top_p == 0.92
    assert p_cre.ml_temperature == 1.08 and p_cre.ml_top_p == 0.95

    # 2. _apply_audio_phrase_symmetry preserves Go-Go chorus hooks across all modes,
    #    while Balanced skips verbatim color stamping in verses and Creative disables verse copying!
    nm = 24
    T = nm * 48
    rng = np.random.default_rng(99)
    feats = np.zeros((T, AUDIO_FEAT_DIM), dtype=np.float32)
    feats[:, 192] = 0.8
    # Identical verse motif on bars 0..3 and 4..7 (non-Go-Go), identical chorus motif on bars 8..11 and 12..15 (Go-Go)
    v_mel = rng.standard_normal((4 * 48, 48)).astype(np.float32)
    c_mel = rng.standard_normal((4 * 48, 48)).astype(np.float32)
    feats[0 : 4 * 48, :48] = v_mel
    feats[4 * 48 : 8 * 48, :48] = v_mel + 0.01 * rng.standard_normal((4 * 48, 48)).astype(np.float32)
    feats[8 * 48 : 12 * 48, :48] = c_mel
    feats[12 * 48 : 16 * 48, :48] = c_mel + 0.01 * rng.standard_normal((4 * 48, 48)).astype(np.float32)
    feats[16 * 48 :, :48] = rng.standard_normal((8 * 48, 48)).astype(np.float32)
    gogo = [(8, 15)]

    base_toks = np.zeros(T, dtype=np.int64)
    # Verse 1 (bars 0..2): Don on beats 1,2,3; Verse 2 (bars 4..6): Ka on beats 1,3 (missing beat 2)
    for m in range(3):
        b = m * 48
        base_toks[b + 0], base_toks[b + 12], base_toks[b + 24] = TOK_DON, TOK_DON, TOK_DON
    for m in range(4, 7):
        b = m * 48
        base_toks[b + 0], base_toks[b + 24] = TOK_KA, TOK_KA
    # Chorus 1 (bars 8..10): Don on beats 1,2,3; Chorus 2 (bars 12..14): Ka on beats 1,2,3
    for m in range(8, 11):
        b = m * 48
        base_toks[b + 0], base_toks[b + 12], base_toks[b + 24] = TOK_DON, TOK_DON, TOK_DON
    for m in range(12, 15):
        b = m * 48
        base_toks[b + 0], base_toks[b + 12], base_toks[b + 24] = TOK_KA, TOK_KA, TOK_KA

    t_safe = base_toks.copy()
    _apply_audio_phrase_symmetry(t_safe, "Hard", nm, feats, gogo, ticks_per_meas=48, creativity="Safe")
    assert t_safe[4 * 48 + 0] == TOK_DON  # Safe copied verbatim color in verse
    assert t_safe[12 * 48 + 0] == TOK_DON  # Safe copied chorus hook

    t_bal = base_toks.copy()
    _apply_audio_phrase_symmetry(t_bal, "Hard", nm, feats, gogo, ticks_per_meas=48, creativity="Balanced")
    assert t_bal[4 * 48 + 0] == TOK_KA     # Balanced preserved verse Ka color!
    assert t_bal[4 * 48 + 12] != TOK_EMPTY  # Balanced copied verse rhythm skeleton
    assert t_bal[12 * 48 + 0] == TOK_DON   # Balanced preserved full-color Go-Go chorus hook

    t_cre = base_toks.copy()
    _apply_audio_phrase_symmetry(t_cre, "Hard", nm, feats, gogo, ticks_per_meas=48, creativity="Creative")
    assert t_cre[4 * 48 + 0] == TOK_KA     # Creative did not copy verse
    assert t_cre[4 * 48 + 12] == TOK_EMPTY  # Creative skipped cross-verse copying completely
    assert t_cre[12 * 48 + 0] == TOK_DON   # Creative STILL preserved Go-Go chorus hook!

    # 3. Hard Lv 6 stays single-color in Balanced, and caps Creative Lv 6 mixed 16ths <= 12% (>=88% single-color)
    nm_h = 40
    T_h = nm_h * 48
    feats_h = np.full((T_h, AUDIO_FEAT_DIM), 0.5, dtype=np.float32)
    feats_h[:, 144:192] = 0.7
    feats_h[:, 192] = 0.75
    hard_raw = np.zeros(T_h, dtype=np.int64)
    for m in range(nm_h - 1):
        b = m * 48
        hard_raw[b] = TOK_DON
        hard_raw[b + 12] = TOK_KA
        if m % 2 == 0:
            hard_raw[b + 24], hard_raw[b + 27], hard_raw[b + 30] = TOK_DON, TOK_DON, TOK_DON
        else:
            hard_raw[b + 24], hard_raw[b + 36] = TOK_KA, TOK_DON
    hard_raw[(nm_h - 1) * 48] = TOK_BIG_DON

    pol_bal6 = _polish_ml_course_tokens(hard_raw, "Hard", nm_h, feats_h, [(16, 27)], ChartConfig(creativity="Balanced", drumroll_sensitivity=0.0), course_level=6)
    cls_bal6 = _find_16th_clusters(pol_bal6)
    assert all(len({0 if pol_bal6[t] in (TOK_DON, TOK_BIG_DON) else 1 for t in cl}) == 1 for cl in cls_bal6)

    pol_cre6 = _polish_ml_course_tokens(hard_raw, "Hard", nm_h, feats_h, [(16, 27)], ChartConfig(creativity="Creative", drumroll_sensitivity=0.0), course_level=6)
    cls_cre6 = _find_16th_clusters(pol_cre6)
    mixed_cre6 = sum(1 for cl in cls_cre6 if len({0 if pol_cre6[t] in (TOK_DON, TOK_BIG_DON) else 1 for t in cl}) > 1)
    single_cre6_ratio = (len(cls_cre6) - mixed_cre6) / float(len(cls_cre6))
    assert mixed_cre6 >= 1, f"Expected Creative Hard Lv6 to allow <=12% mixed 16th accents, got {mixed_cre6}/{len(cls_cre6)}"
    assert single_cre6_ratio >= 0.88, f"Creative Hard Lv6 dropped below 88% single-color: {single_cre6_ratio:.1%}"


def test_hard_lv6_creative_balanced_and_post_reconcile_mixed_16th_consistency():
    from yt_to_tja.evaluator import evaluate_tja_namco_quality
    from yt_to_tja.ml.inference import assemble_tja_from_tokens
    from yt_to_tja.ml.polish import _find_16th_clusters, _reconcile_ml_course_suite

    nm = 48
    T = nm * 48
    feats = np.full((T, AUDIO_FEAT_DIM), 0.5, dtype=np.float32)
    feats[:, 144:192] = 0.8
    feats[:, 192] = 0.78
    feats[:, 193] = 0.55
    feats[:, 195] = 0.50
    gogo = [(16, 27)]

    # Build Hard (heavily packed with mixed 112/221 clusters!) + Oni so suite reconciliation runs full Hard enrichment & repetition relief
    hard_raw = np.zeros(T, dtype=np.int64)
    oni_raw = np.zeros(T, dtype=np.int64)
    for m in range(nm - 1):
        b = m * 48
        hard_raw[b] = TOK_DON
        hard_raw[b + 12] = TOK_KA
        if m % 2 == 0:
            # All mixed 112/221 clusters in raw input to stress-test clamp + downstream enrichment/repetition relief
            hard_raw[b + 24] = TOK_DON
            hard_raw[b + 27] = TOK_DON
            hard_raw[b + 30] = TOK_KA
        else:
            hard_raw[b + 24] = TOK_KA
            hard_raw[b + 36] = TOK_DON
        # Dense Oni so _enrich_hard_16th_combos triggers during suite reconciliation
        for off in (0, 6, 12, 18, 24, 27, 30, 36, 42):
            oni_raw[b + off] = TOK_DON if (off % 12 == 0) else TOK_KA
    hard_raw[(nm - 1) * 48] = TOK_BIG_DON
    oni_raw[(nm - 1) * 48] = TOK_BIG_DON

    for mode in ("Creative", "Balanced"):
        cfg = ChartConfig(
            difficulties=["Hard", "Oni"],
            creativity=mode,
            drumroll_sensitivity=0.0,
            level_overrides={"Hard": 6, "Oni": 8},
        )
        pol_h = _polish_ml_course_tokens(hard_raw, "Hard", nm, feats, gogo, cfg, bpm=150.0, course_level=6)
        pol_o = _polish_ml_course_tokens(oni_raw, "Oni", nm, feats, gogo, cfg, bpm=150.0, course_level=8)
        reconciled = _reconcile_ml_course_suite(
            polished_map={"Hard": pol_h, "Oni": pol_o},
            ordered_difficulties=["Hard", "Oni"],
            num_measures=nm,
            audio_feats_np=feats,
            gogo_ranges=gogo,
            config=cfg,
            bpm=150.0,
            course_levels={"Hard": 6, "Oni": 8},
        )
        cls = _find_16th_clusters(reconciled["Hard"])
        assert cls
        single_ratio = sum(
            1 for cl in cls if len({0 if reconciled["Hard"][t] in (TOK_DON, TOK_BIG_DON) else 1 for t in cl}) == 1
        ) / float(len(cls))
        assert single_ratio >= 0.88, f"{mode} Hard Lv6 drifted below 88% after reconcile: {single_ratio:.1%}"
        if mode == "Balanced":
            assert single_ratio == 1.0, f"Balanced Hard Lv6 must be 100% single-color, got {single_ratio:.1%}"

        tja_text, _ = assemble_tja_from_tokens(
            course_tokens=reconciled,
            ordered_difficulties=["Hard", "Oni"],
            num_measures=nm,
            bpm=150.0,
            duration_sec=nm * (240.0 / 150.0),
            offset_sec=0.0,
            demo_start_sec=10.0,
            title=f"Hard Lv6 {mode}",
            artist="Test",
            genre="Variety",
            gogo_ranges=gogo,
            config=cfg,
        )
        assert validate_tja(tja_text) == []
        rep = evaluate_tja_namco_quality(tja_text)
        by_name = {c.name: c for c in rep.checks}
        assert by_name["Hard Single-Color 16th Discipline"].passed, (
            f"{mode} Hard Lv6 failed evaluator: {by_name['Hard Single-Color 16th Discipline']}"
        )

    # Also verify dynamic level drop: tokens polished at conditioned Lv 7 (~30% mixed),
    # then assembled with final dynamic LEVEL=6 -> assemble_tja_from_tokens clamps to >=88% single-color!
    cfg_drop = ChartConfig(
        difficulties=["Hard"],
        creativity="Balanced",
        drumroll_sensitivity=0.0,
        level_overrides={"Hard": 6},
    )
    pol_h7 = _polish_ml_course_tokens(hard_raw, "Hard", nm, feats, gogo, ChartConfig(creativity="Balanced", drumroll_sensitivity=0.0), bpm=150.0, course_level=7)
    tja_drop, _ = assemble_tja_from_tokens(
        course_tokens={"Hard": pol_h7},
        ordered_difficulties=["Hard"],
        num_measures=nm,
        bpm=150.0,
        duration_sec=nm * (240.0 / 150.0),
        offset_sec=0.0,
        demo_start_sec=10.0,
        title="Hard Lv7-to-Lv6 Drop",
        artist="Test",
        genre="Variety",
        gogo_ranges=gogo,
        config=cfg_drop,
    )
    assert validate_tja(tja_drop) == []
    rep_drop = evaluate_tja_namco_quality(tja_drop)
    by_name_drop = {c.name: c for c in rep_drop.checks}
    assert by_name_drop["Hard Single-Color 16th Discipline"].passed, by_name_drop["Hard Single-Color 16th Discipline"]


def test_gogo_fusion_me_plus_2_gap_never_exceeds_52_percent_ceiling():
    from yt_to_tja.ml.inference import _fuse_gogo_ranges

    # num_measures = 100 -> max_gogo_bars = int(0.52 * 100) = 52
    # Existing ML spans: (4, 19) [16 bars] + (28, 47) [20 bars] = 36 bars (rem = 16)
    # Candidate audio span starts at me + 2 = 49 -> (49, 64) [16 bars].
    # Without the me+2 collision check, 36 + 16 = 52 passes pre-merge, then _merge_and_cap bridges bar 48 -> 53 bars (>52)!
    nm = 100
    max_cap = int(0.52 * nm)
    probs = np.full(nm * 48, 0.35, dtype=np.float32)
    energies = [0.85] * nm

    fused = _fuse_gogo_ranges(
        ml_ranges=[(4, 19), (28, 47)],
        audio_ranges=[(49, 64)],
        num_measures=nm,
        gogo_probs=probs,
        measure_energies=energies,
        bpm=140.0,
    )
    total_bars = sum(e - s + 1 for s, e in fused)
    assert total_bars <= max_cap, f"Go-Go fusion exceeded 52% ceiling ({total_bars} > {max_cap}): {fused}"

    # Also verify under-covered (<18%) case with candidate at me + 2 near cap
    nm2 = 50  # max_gogo_bars = 26
    probs2 = np.full(nm2 * 48, 0.40, dtype=np.float32)
    energies2 = [0.90] * nm2
    fused2 = _fuse_gogo_ranges(
        ml_ranges=[(4, 11)],  # 8 bars (16% < 18%)
        audio_ranges=[(13, 30)],  # starts at me + 2 = 13, 18 bars -> 8 + 18 = 26, bridging bar 12 would be 27 > 26!
        num_measures=nm2,
        gogo_probs=probs2,
        measure_energies=energies2,
        bpm=140.0,
    )
    total_bars2 = sum(e - s + 1 for s, e in fused2)
    assert total_bars2 <= int(0.52 * nm2), f"Under-covered fusion exceeded 52% ceiling ({total_bars2} > 26): {fused2}"


def test_gogo_coverage_fusion_recovers_missed_chorus_and_respects_ceiling():
    from yt_to_tja.ml.inference import _fuse_gogo_ranges

    nm = 85
    probs = np.full(nm * 48, 0.15, dtype=np.float32)
    # ML only caught a single 8-bar span (9.4% share, like Price - Persona 5), missing Chorus 1!
    probs[56 * 48 : 64 * 48] = 0.85
    probs[20 * 48 : 32 * 48] = 0.34  # Sub-threshold ML activity on Chorus 1
    energies = [0.45] * nm
    for m in range(20, 32):
        energies[m] = 0.88  # Chorus 1 audio peak
    for m in range(56, 68):
        energies[m] = 0.92  # Chorus 2 audio peak

    fused = _fuse_gogo_ranges(
        ml_ranges=[(56, 63)],
        audio_ranges=[(20, 31), (56, 67)],
        num_measures=nm,
        gogo_probs=probs,
        measure_energies=energies,
        bpm=130.0,
    )
    total_bars = sum(e - s + 1 for s, e in fused)
    share = total_bars / float(nm)
    assert len(fused) == 2, f"Expected both Chorus 1 & Chorus 2 fused, got {fused}"
    assert fused[0] == (20, 31)
    assert fused[1] == (56, 67)
    assert 0.18 <= share <= 0.52, f"Expected fused share in [18%, 52%], got {share:.1%}"

    # Verify upper <=52% ceiling is strictly respected even if audio_ranges cover 80% of the song
    fused_capped = _fuse_gogo_ranges(
        ml_ranges=[(4, 11)],
        audio_ranges=[(16, 47), (52, 79)],
        num_measures=nm,
        gogo_probs=probs,
        measure_energies=[0.90] * nm,
        bpm=130.0,
    )
    capped_bars = sum(e - s + 1 for s, e in fused_capped)
    assert capped_bars <= int(0.52 * nm), f"Exceeded 52% Go-Go ceiling: {capped_bars}/{nm}"


def test_ffmpeg_auto_discovery_probes_env_and_windows_fallback_dirs(tmp_path: Path, monkeypatch):
    import os
    import shutil
    from yt_to_tja.utils import _discover_ffmpeg_binary, check_ffmpeg

    fake_dir = tmp_path / "ShareX"
    fake_dir.mkdir()
    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    probe_name = "ffprobe.exe" if os.name == "nt" else "ffprobe"
    fake_ffmpeg = fake_dir / exe_name
    fake_ffprobe = fake_dir / probe_name
    fake_ffmpeg.write_bytes(b"stub")
    fake_ffprobe.write_bytes(b"stub")

    # 1. Explicit FFMPEG_PATH override finds binary and prepends its parent to PATH cleanly (without duplicates)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("FFMPEG_PATH", str(fake_ffmpeg))
    monkeypatch.setattr(shutil, "which", lambda name: None)
    found = check_ffmpeg(require_ffprobe=True)
    assert Path(found) == fake_ffmpeg
    path_parts = [p for p in os.environ["PATH"].split(os.pathsep) if p]
    assert path_parts[0] == str(fake_dir)
    # Second call must not duplicate the entry
    check_ffmpeg(require_ffprobe=True)
    assert os.environ["PATH"].split(os.pathsep).count(str(fake_dir)) == 1

    # 2. Fallback directory discovery (simulating WinGet Packages nested tree)
    winget_root = tmp_path / "WinGet" / "Packages"
    nested_bin = winget_root / "Gyan.FFmpeg_1" / "ffmpeg-7.0" / "bin"
    nested_bin.mkdir(parents=True)
    nested_ff = nested_bin / exe_name
    nested_ff.write_bytes(b"stub")

    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv("FFMPEG_PATH", raising=False)
    found_nested = _discover_ffmpeg_binary("ffmpeg", extra_dirs=[winget_root])
    assert found_nested == nested_ff
    assert os.environ["PATH"].split(os.pathsep)[0] == str(nested_bin)


def test_evaluator_monotony_checks_and_audio_synced_preview():
    import json
    import re
    from yt_to_tja.evaluator import evaluate_tja_namco_quality
    from yt_to_tja.ml.polish import _relieve_bar_repetition
    from yt_to_tja.visualizer import TAIKO_PREVIEW_SYNC_JS, render_tja_preview_html

    # 1. Craft a Normal chart with a stuck mid-song + outro alternating-anchor loop -> evaluator MUST flag it!
    stuck_lines = [
        "TITLE:Stuck Loop Test",
        "SUBTITLE:--Tester",
        "BPM:150.00",
        "WAVE:audio.ogg",
        "OFFSET:-1.500",
        "DEMOSTART:10.00",
        "GENRE:Pop",
        "SCOREMODE:2",
        "",
        "COURSE:Normal",
        "LEVEL:5",
        "BALLOON:",
        "SCOREINIT:650,1800",
        "SCOREDIFF:150",
        "",
        "#START",
    ]
    for m in range(32):
        if m == 12:
            stuck_lines.append("#GOGOSTART")
        if m == 20:
            stuck_lines.append("#GOGOEND")
        if m == 31:
            stuck_lines.append("3000,")
        elif m >= 20:
            # Stuck identical outro loop (11 bars of 1020)
            stuck_lines.append("1020,")
        else:
            # Stuck alternating-anchor mid-song verse loop (X every even bar)
            stuck_lines.append("10102000," if (m % 2 == 0) else ("10201000," if (m % 4 == 1) else "10202000,"))
    stuck_lines.extend(["#END", ""])
    stuck_tja = "\n".join(stuck_lines)

    rep = evaluate_tja_namco_quality(stuck_tja)
    nm_m = rep.courses["Normal"]
    assert nm_m.max_outro_repeat_run >= 8
    assert nm_m.alternating_anchor_loop_len >= 5
    assert nm_m.unique_bar_ratio_outro < 0.25
    by_name = {c.name: c for c in rep.checks}
    assert "Normal Anti-Monotony & Outro Variety" in by_name
    assert not by_name["Normal Anti-Monotony & Outro Variety"].passed

    # 2. Verify _relieve_bar_repetition breaks mid-song verse alternating-anchor loops on Hard too
    nm_h = 32
    T_h = nm_h * 48
    hard_loop = np.zeros(T_h, dtype=np.int64)
    for m in range(nm_h - 1):
        b = m * 48
        if m % 2 == 0:
            hard_loop[b], hard_loop[b + 12], hard_loop[b + 24], hard_loop[b + 36] = TOK_DON, TOK_DON, TOK_KA, TOK_DON
        else:
            hard_loop[b], hard_loop[b + 12], hard_loop[b + 24] = TOK_DON, TOK_KA, TOK_KA
    hard_loop[(nm_h - 1) * 48] = TOK_BIG_DON
    flux = np.full(T_h, 0.6, dtype=np.float32)
    low_t = np.full(T_h, 0.5, dtype=np.float32)
    high_t = np.full(T_h, 0.6, dtype=np.float32)
    rms_t = np.full(T_h, 0.7, dtype=np.float32)
    changed = _relieve_bar_repetition(
        hard_loop, "Hard", nm_h, flux, low_t, high_t, 0.10, rms_t, gogo_ranges=[(20, 27)], creativity="Balanced"
    )
    assert changed
    verse_bars = [tuple(hard_loop[m * 48 : (m + 1) * 48].tolist()) for m in range(16)]
    assert len(set(verse_bars)) >= 4, f"Expected Hard mid-song verse loop to diversify, got {len(set(verse_bars))} unique bars"

    # 3. Verify audio-synced Gradio measure preview renders timestamps (-OFFSET = 1.5s), #GOGOSTART badges, & playhead JSON
    preview_html = render_tja_preview_html(stuck_tja, course="Normal")
    assert "taiko-lane-sync-root" in preview_html
    assert "taiko-playhead" in preview_html
    assert "#GOGOSTART" in preview_html
    assert "M1 · 0:01" in preview_html
    assert "requestAnimationFrame" in TAIKO_PREVIEW_SYNC_JS
    m_attr = re.search(r"data-measures='([^']+)'", preview_html)
    assert m_attr is not None
    import html as _html
    payload = json.loads(_html.unescape(m_attr.group(1)))
    assert len(payload) == 32
    assert abs(payload[0]["s"] - 1.5) < 1e-3  # chart_start_sec == -OFFSET == +1.5s
    assert payload[12]["gogo"] is True
    assert payload[0]["sec"] == "INTRO"
    assert payload[25]["sec"] == "OUTRO"


def test_v3_demucs_stem_features_and_legacy_checkpoint_compat(tmp_path: Path):
    """Verify 212-dim Demucs stem features, MultiScaleGoGoHead, focal+dice loss, and v2 196-dim checkpoint loading."""
    from yt_to_tja.ml import BASE_AUDIO_FEAT_DIM, STEM_FEAT_DIM
    from yt_to_tja.ml.features import FEAT_SR, MultiScaleMelExtractor
    from yt_to_tja.ml.train import compute_losses

    assert BASE_AUDIO_FEAT_DIM == 196
    assert STEM_FEAT_DIM == 16
    assert AUDIO_FEAT_DIM == 212

    sr = FEAT_SR
    dur = 6.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    # Build synthetic 4-stem mix: kick pulses in drums, bassline, bright synth in other, chorus vocals in second half
    drums = 0.25 * np.sin(2.0 * np.pi * 80.0 * t) * (np.sin(2.0 * np.pi * 2.0 * t) > 0.7).astype(np.float32)
    bass = 0.18 * np.sin(2.0 * np.pi * 110.0 * t)
    other = 0.20 * np.sin(2.0 * np.pi * 880.0 * t)
    vocals = np.where(t >= 3.0, 0.30 * np.sin(2.0 * np.pi * 440.0 * t), 0.0).astype(np.float32)
    mix = drums + bass + other + vocals

    ext = MultiScaleMelExtractor(device="cpu")
    feats_no_stems, _ = ext.extract_frame_features(mix, stems=None)
    feats_with_stems, _ = ext.extract_frame_features(
        mix,
        stems={"drums": drums, "bass": bass, "other": other, "vocals": vocals},
    )
    assert feats_no_stems.shape[1] == AUDIO_FEAT_DIM
    assert feats_with_stems.shape == feats_no_stems.shape
    assert np.all(np.isfinite(feats_with_stems))
    # Base 0..195 channels must be identical whether stems are provided or not
    assert np.allclose(feats_no_stems[:, :BASE_AUDIO_FEAT_DIM], feats_with_stems[:, :BASE_AUDIO_FEAT_DIM], atol=1e-5)
    # Stem channels 196..211 must be strictly zero without stems and non-zero with stems
    assert np.all(feats_no_stems[:, BASE_AUDIO_FEAT_DIM:] == 0.0)
    assert float(np.max(np.abs(feats_with_stems[:, BASE_AUDIO_FEAT_DIM:]))) > 0.5
    # Vocal chorus contrast (col 207) should be clearly higher in the second half (chorus) than first half (silent vocals)
    mid_f = feats_with_stems.shape[0] // 2
    assert float(np.mean(feats_with_stems[mid_f + 20 :, 207])) > float(np.mean(feats_with_stems[: mid_f - 20, 207])) + 0.3

    # MultiScaleGoGoHead forward + encode_audio_long + focal+dice loss backward
    cfg_v3 = ModelConfig(
        audio_dim=AUDIO_FEAT_DIM,
        d_model=64,
        n_heads=4,
        enc_layers=1,
        dec_layers=1,
        ff_dim=128,
        dropout=0.1,
        max_train_len=192,
        gogo_pooling=True,
        gogo_multiscale=True,
        gogo_bar_dim=48,
    )
    model_v3 = TaikoChartTransformer(cfg_v3)
    B, T = 2, 192  # 4 measures
    audio_b = torch.randn(B, T, AUDIO_FEAT_DIM)
    tib = torch.arange(T).unsqueeze(0).expand(B, -1) % 12
    bim = (torch.arange(T).unsqueeze(0).expand(B, -1) // 12) % 4
    mm4 = (torch.arange(T).unsqueeze(0).expand(B, -1) // 48) % 4
    cont = torch.zeros(B, T, 3)
    prev = torch.zeros(B, T, dtype=torch.long)
    targets = torch.zeros(B, T, dtype=torch.long)
    gogo_tgt = torch.zeros(B, T, dtype=torch.float32)
    gogo_tgt[:, 96:] = 1.0
    sample_w = torch.tensor([0.25, 0.5], dtype=torch.float32)

    note_logits, gogo_logits = model_v3(
        audio_b, tib, bim, mm4, cont, prev,
        torch.tensor([3, 2]), torch.tensor([8, 6]), torch.tensor([0, 1]),
    )
    assert note_logits.shape == (B, T, 10)
    assert gogo_logits.shape == (B, T)
    loss, n_loss, g_loss = compute_losses(
        note_logits, gogo_logits, targets, gogo_tgt,
        gogo_weight=0.35, gogo_label_smoothing=0.05, gogo_sample_weights=sample_w,
        gogo_focal_gamma=1.5, gogo_dice_weight=0.35,
    )
    assert torch.isfinite(loss) and torch.isfinite(g_loss)
    loss.backward()
    assert model_v3.audio_proj.weight.grad is not None
    assert model_v3.gogo_head.conv7.weight.grad is not None

    # v3.1 GlobalGoGoHead (pure 104-dim song-structure Bar RoPE Transformer) + encode_audio_long
    cfg_v31 = ModelConfig(
        audio_dim=AUDIO_FEAT_DIM,
        d_model=64,
        n_heads=4,
        enc_layers=1,
        dec_layers=1,
        ff_dim=128,
        dropout=0.1,
        max_train_len=192,
        gogo_pooling=True,
        gogo_global_bigru=True,
        gogo_bar_dim=128,
    )
    model_v31 = TaikoChartTransformer(cfg_v31).eval()
    T_long = 14 * 48  # 14 bars (> max_train_len=192 and >= 12 bars to exercise far-bar self-similarity)
    audio_long = torch.randn(1, T_long, AUDIO_FEAT_DIM)
    tib_l = torch.arange(T_long).unsqueeze(0) % 12
    bim_l = (torch.arange(T_long).unsqueeze(0) // 12) % 4
    mm4_l = (torch.arange(T_long).unsqueeze(0) // 48) % 4
    cont_l = torch.zeros(1, T_long, 3)
    cont_l[0, :, 2] = torch.linspace(0.0, 1.0, T_long)
    enc_l, gogo_l = model_v31.encode_audio_long(audio_long, tib_l, bim_l, mm4_l, cont_l, win_len=192)
    assert enc_l.shape == (1, T_long, 64)
    assert gogo_l.shape == (1, T_long)
    assert torch.all(torch.isfinite(gogo_l))

    # Backward compatibility: legacy 196-dim v2 checkpoint must still run through generate_tja_ml cleanly
    cfg_v2 = ModelConfig(
        audio_dim=BASE_AUDIO_FEAT_DIM,
        d_model=64,
        n_heads=4,
        enc_layers=1,
        dec_layers=1,
        ff_dim=128,
        dropout=0.0,
        max_train_len=96,
        gogo_pooling=True,
        gogo_multiscale=False,
    )
    model_v2 = TaikoChartTransformer(cfg_v2)
    ckpt_v2 = tmp_path / "legacy_v2.pt"
    torch.save({"model_config": cfg_v2.to_dict(), "model_state": model_v2.state_dict()}, ckpt_v2)

    audio_path = tmp_path / "audio_v2.ogg"
    sf.write(str(audio_path), mix, sr)
    analysis = AnalysisResult(
        bpm=120.0,
        first_beat_sec=0.0,
        offset_sec=0.0,
        demo_start_sec=0.0,
        duration_sec=dur,
        sample_rate=sr,
        num_measures=3,
        subdivisions_per_measure=16,
        steps=[],
        demucs_stems={"drums": drums, "bass": bass, "other": other, "vocals": vocals},
    )
    tja_text, _ = generate_tja_ml(
        audio_path=audio_path,
        metadata=SongMetadata(title="V2 Compat", artist="Test", duration_sec=dur),
        analysis=analysis,
        config=ChartConfig(difficulties=["Oni"], stem_mode="fast"),
        model_path=ckpt_v2,
    )
    assert validate_tja(tja_text) == []


def test_gogo_probs_to_ranges_partial_final_chorus_extension_under_cap():
    """Extending final chorus in 4-bar chunks must keep partial extensions that fit <= 52% cap."""
    nm = 80  # int(0.52 * 80) == 41 max Go-Go bars
    probs = np.zeros(nm * 48, dtype=np.float32)
    probs[8 * 48 : 24 * 48] = 0.95   # 16-bar Chorus 1
    probs[32 * 48 : 44 * 48] = 0.95  # 12-bar Chorus 2 (other_bars = 28)
    probs[56 * 48 : 64 * 48] = 0.95  # 8-bar start of Final Chorus (total = 36)

    # Energy stays at chorus level for +8 bars (bars 64..71), where +8 would reach 44 > 41
    # while +4 reaches 40 <= 41. Must stop at +4 (56..67) instead of discarding everything.
    bar_rms = np.full(nm, 0.55, dtype=np.float32)
    bar_rms[8:24] = 0.95
    bar_rms[32:44] = 0.95
    bar_rms[56:72] = 0.94

    ranges = _gogo_probs_to_ranges(probs, nm, bar_rms=bar_rms)
    assert ranges == [(8, 23), (32, 43), (56, 67)]
    total_bars = sum(e - s + 1 for s, e in ranges)
    assert total_bars == 40 <= int(0.52 * nm)


def test_ml_output_headers_don_ka_format_and_synced_gogo_ranges(tmp_path: Path, monkeypatch):
    """ML output must emit SONGVOL/SEVOL, match procedural don_ka_ratio format, and sync analysis.gogo_ranges."""
    from yt_to_tja.ml import inference as inf_mod

    cfg = ModelConfig(d_model=64, n_heads=4, enc_layers=1, dec_layers=1, ff_dim=128, dropout=0.0, max_train_len=96)
    model = TaikoChartTransformer(cfg)
    ckpt_path = tmp_path / "tiny_sync.pt"
    torch.save({"model_config": cfg.to_dict(), "model_state": model.state_dict()}, ckpt_path)

    sr = 22050
    nm = 16
    dur = 16.0  # 240 BPM -> 1.0s per 4/4 measure
    t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    wav = 0.3 * np.sin(2.0 * np.pi * 440.0 * t)
    audio_path = tmp_path / "audio.wav"
    sf.write(str(audio_path), wav, sr)

    # Seed stale procedural Go-Go ranges (1 span) while ML fusion emits 2 spans
    analysis = AnalysisResult(
        bpm=240.0,
        first_beat_sec=0.0,
        offset_sec=0.0,
        demo_start_sec=0.0,
        duration_sec=dur,
        sample_rate=sr,
        num_measures=nm,
        subdivisions_per_measure=16,
        steps=[],
        gogo_ranges=[(0, 3)],
    )
    monkeypatch.setattr(inf_mod, "_gogo_probs_to_ranges", lambda *a, **kw: [(4, 7), (12, 15)])
    monkeypatch.setattr(inf_mod, "_fuse_gogo_ranges", lambda *a, **kw: [(4, 7), (12, 15)])

    meta = SongMetadata(title="ML Parity Test", artist="Unit Test", duration_sec=dur)
    chart_cfg = ChartConfig(difficulties=["Easy", "Oni"], stem_mode="fast", enable_gogo_time=True)

    tja_text, stats = generate_tja_ml(
        audio_path=audio_path,
        metadata=meta,
        analysis=analysis,
        config=chart_cfg,
        model_path=ckpt_path,
    )
    assert validate_tja(tja_text) == []
    assert "SONGVOL:100" in tja_text
    assert "SEVOL:100" in tja_text
    for st in stats:
        if st.total_notes > 0:
            assert "Don /" in st.don_ka_ratio and st.don_ka_ratio.endswith("% Ka")

    # Verify analysis.gogo_ranges was synced to the fused ML spans and matches emitted #GOGOSTART blocks
    assert analysis.gogo_ranges == [(4, 7), (12, 15)]
    oni_block = tja_text.split("COURSE:Oni", 1)[1].split("#END", 1)[0]
    assert oni_block.count("#GOGOSTART") == len(analysis.gogo_ranges) == 2


def test_train_eval_autoregressive_passes_bpm_level_and_reconciles(tmp_path: Path, monkeypatch):
    """evaluate_autoregressive_namco must pass bpm, course_level, and run _reconcile_ml_course_suite."""
    from yt_to_tja.ml import train as train_mod

    nm = 32
    T = nm * 48
    npz_name = "song_0001.npz"
    audio = np.full((T, AUDIO_FEAT_DIM), 0.5, dtype=np.float16)
    tib = (np.arange(T, dtype=np.int16) % 12)
    bim = ((np.arange(T, dtype=np.int16) // 12) % 4)
    mm4 = ((np.arange(T, dtype=np.int16) // 48) % 4)
    tbpm = np.full(T, 190.0, dtype=np.float32)
    mlen = np.full(T, 48.0, dtype=np.float32)
    np.savez(
        tmp_path / npz_name,
        audio_0=audio,
        c0_tick_in_beat=tib,
        c0_beat_in_meas=bim,
        c0_meas_mod4=mm4,
        c0_tick_bpm=tbpm,
        c0_meas_len_ticks=mlen,
    )

    song_entry = {
        "title": "ValParity",
        "genre": "Vocaloid",
        "genre_id": 2,
        "base_bpm": 190.0,
        "duration_sec": 40.4,
        "npz": npz_name,
        "charts": [
            {"course": "Easy", "level": 3, "chart_idx": 0, "audio_idx": 0, "num_measures": nm, "num_ticks": T},
            {"course": "Normal", "level": 5, "chart_idx": 0, "audio_idx": 0, "num_measures": nm, "num_ticks": T},
            {"course": "Hard", "level": 7, "chart_idx": 0, "audio_idx": 0, "num_measures": nm, "num_ticks": T},
            {"course": "Oni", "level": 9, "chart_idx": 0, "audio_idx": 0, "num_measures": nm, "num_ticks": T},
        ],
    }

    gogo_calls = []
    polish_calls = []
    reconcile_calls = []

    orig_gogo = train_mod._gogo_probs_to_ranges
    orig_polish = train_mod._polish_ml_course_tokens
    orig_reconcile = train_mod._reconcile_ml_course_suite

    def spy_gogo(*args, **kwargs):
        gogo_calls.append(kwargs.get("bpm"))
        return orig_gogo(*args, **kwargs)

    def spy_polish(*args, **kwargs):
        polish_calls.append((args[1], kwargs.get("bpm"), kwargs.get("course_level")))
        return orig_polish(*args, **kwargs)

    def spy_reconcile(*args, **kwargs):
        reconcile_calls.append((kwargs.get("bpm"), dict(kwargs.get("course_levels") or {})))
        return orig_reconcile(*args, **kwargs)

    monkeypatch.setattr(train_mod, "_gogo_probs_to_ranges", spy_gogo)
    monkeypatch.setattr(train_mod, "_polish_ml_course_tokens", spy_polish)
    monkeypatch.setattr(train_mod, "_reconcile_ml_course_suite", spy_reconcile)

    cfg = ModelConfig(d_model=32, n_heads=4, enc_layers=1, dec_layers=1, ff_dim=64, dropout=0.0, max_train_len=96)
    model = TaikoChartTransformer(cfg)

    res = train_mod.evaluate_autoregressive_namco(
        model=model,
        cache_dir=tmp_path,
        songs=[song_entry],
        device=torch.device("cpu"),
        use_bf16=False,
        max_songs=1,
    )
    assert res["n_songs"] == 1
    assert gogo_calls == [190.0]
    assert polish_calls == [
        ("Easy", 190.0, 3),
        ("Normal", 190.0, 5),
        ("Hard", 190.0, 7),
        ("Oni", 190.0, 9),
    ]
    assert reconcile_calls == [(190.0, {"Easy": 3, "Normal": 5, "Hard": 7, "Oni": 9})]


def test_global_gogo_head_padded_batch_matches_unbatched_inference():
    """Batched Stage-2 forward_bars with valid_bar_mask must match B=1 inference with zero conv bleed."""
    from yt_to_tja.ml.model import GlobalGoGoHead

    torch.manual_seed(7)
    head = GlobalGoGoHead(d_model=64, hidden=64, dropout=0.0).eval()

    m_short, m_long = 20, 52
    ba_short = torch.randn(1, m_short, GlobalGoGoHead.AUX_DIM)
    ba_long = torch.randn(1, m_long, GlobalGoGoHead.AUX_DIM)

    with torch.no_grad():
        logits_single = head.forward_bars(None, ba_short, valid_bar_mask=None)

        # Batch the short song with a longer song and verify even padded positions cannot bleed into bound_conv3/7
        ba_batch = torch.zeros(2, m_long, GlobalGoGoHead.AUX_DIM)
        ba_batch[0, :m_short] = ba_short[0]
        ba_batch[0, m_short:] = 5.0  # hostile non-zero padding to stress mask isolation
        ba_batch[1] = ba_long[0]

        vmask = torch.zeros(2, m_long, dtype=torch.bool)
        vmask[0, :m_short] = True
        vmask[1, :m_long] = True

        logits_batch = head.forward_bars(None, ba_batch, valid_bar_mask=vmask)

    assert logits_batch.shape == (2, m_long, 1)
    assert torch.allclose(logits_batch[0, :m_short], logits_single[0], atol=1e-5)


def test_global_gogo_head_stem_dropout_matches_fast_mode_inference():
    """Stage-2 stem dropout mask must exactly match extract_bar_aux under --stem-mode fast (zeroed stems)."""
    from yt_to_tja.ml import BASE_AUDIO_FEAT_DIM
    from yt_to_tja.ml.model import GlobalGoGoHead

    torch.manual_seed(11)
    num_bars, pool = 24, 48
    T = num_bars * pool
    audio_with_stems = torch.randn(1, T, AUDIO_FEAT_DIM)
    audio_fast = audio_with_stems.clone()
    audio_fast[:, :, BASE_AUDIO_FEAT_DIM:] = 0.0

    cont = torch.zeros(1, T, 3)
    cont[0, :, 0] = 0.2
    cont[0, :, 2] = torch.linspace(0.0, 1.0, T)

    ba_stems = GlobalGoGoHead.extract_bar_aux(
        audio_feats=audio_with_stems,
        cont_feats=cont,
        num_bars=num_bars,
        pool=pool,
        batch_size=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    ba_fast = GlobalGoGoHead.extract_bar_aux(
        audio_feats=audio_fast,
        cont_feats=cont,
        num_bars=num_bars,
        pool=pool,
        batch_size=1,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    ba_dropped = GlobalGoGoHead.mask_stem_bar_aux(ba_stems)
    assert torch.allclose(ba_dropped, ba_fast, atol=1e-6)
    assert torch.all(ba_fast[:, :, 63:71] == 0.5)
    assert torch.all(ba_fast[:, :, 92:96] == 0.0)
    assert torch.all(ba_fast[:, :, 100:104] == 0.0)
    # Mix features & mix ranks/deltas must remain intact
    assert torch.allclose(ba_dropped[:, :, :4], ba_stems[:, :, :4])
    assert torch.allclose(ba_dropped[:, :, 62], ba_stems[:, :, 62])
    assert torch.allclose(ba_dropped[:, :, 71], ba_stems[:, :, 71])
    assert torch.allclose(ba_dropped[:, :, 88:92], ba_stems[:, :, 88:92])
    assert torch.allclose(ba_dropped[:, :, 96:100], ba_stems[:, :, 96:100])


def test_hard_16th_combos_require_audio_coherence_and_bridge() -> None:
    """Injected Hard 111/222 clusters require subdivision flux and preserve/add a lead-in bridge."""
    from yt_to_tja.ml import TOK_BIG_DON, TOK_DON, TOK_KA
    from yt_to_tja.ml.polish import _enrich_hard_16th_combos, _find_16th_clusters

    nm = 32
    T = nm * 48
    # 1. Flat quarter-note bars with flux ONLY on quarter beats (zero 16th-subdivision flux) -> no isolated 1110/2220
    arr_flat = np.zeros(T, dtype=np.int64)
    flux_q = np.zeros(T, dtype=np.float32)
    for m in range(nm - 2):
        for off in (0, 12, 24, 36):
            arr_flat[m * 48 + off] = TOK_DON if off in (0, 24) else TOK_KA
            flux_q[m * 48 + off] = 0.85
    arr_flat[(nm - 2) * 48] = TOK_BIG_DON
    low = np.full(T, 0.5, dtype=np.float32)
    high = np.full(T, 0.5, dtype=np.float32)
    added_flat = _enrich_hard_16th_combos(arr_flat, nm, [(8, 23)], flux_q, low, high, bpm=150.0)
    assert added_flat == 0, f"Expected 0 111/222 injections without 16th-subdivision flux, got {added_flat}"

    # 2. High-BPM (200 BPM) 8th-note bars WITH subdivision flux -> injected clusters keep a lead-in bridge
    arr_200 = np.zeros(T, dtype=np.int64)
    flux_sub = np.full(T, 0.6, dtype=np.float32)
    for m in range(nm - 2):
        for off in (0, 6, 12, 18, 24, 30, 36, 42):
            arr_200[m * 48 + off] = TOK_DON if (off % 24 < 12) else TOK_KA
    arr_200[(nm - 2) * 48] = TOK_BIG_DON
    added_200 = _enrich_hard_16th_combos(arr_200, nm, [(8, 23)], flux_sub, low, high, bpm=200.0)
    assert added_200 > 0
    for cl in _find_16th_clusters(arr_200):
        t0 = cl[0]
        if t0 >= 12:
            assert any(TOK_DON <= int(arr_200[k]) <= TOK_BIG_DON + 1 for k in range(t0 - 12, t0 - 5)), (
                f"Injected 200 BPM cluster at {t0} lost its lead-in bridge"
            )


def test_oni_low_mono_combo_chains_and_hard_3x_triplets() -> None:
    """Oni keeps mono clusters low and chains complex combos; Hard <180 BPM allows 3x triplets."""
    from yt_to_tja.config import ChartConfig
    from yt_to_tja.ml import AUDIO_FEAT_DIM, TOK_BIG_DON, TOK_DON, TOK_KA
    from yt_to_tja.ml.polish import (
        _color_of,
        _dechain_hard_16th_clusters,
        _find_16th_clusters,
        _polish_ml_course_tokens,
    )

    # 1. Hard < 180 BPM allows 3x consecutive-beat triplets (1110 2220 1110), while dechaining a 4th
    arr_h = np.zeros(8 * 48, dtype=np.int64)
    for beat_t, tk in ((0, TOK_DON), (12, TOK_KA), (24, TOK_DON), (36, TOK_KA)):
        arr_h[48 + beat_t] = tk
        arr_h[48 + beat_t + 3] = tk
        arr_h[48 + beat_t + 6] = tk
    arr_h[7 * 48] = TOK_BIG_DON
    _dechain_hard_16th_clusters(arr_h, ticks_per_meas=48, bpm=150.0)
    cls_h = _find_16th_clusters(arr_h)
    assert len(cls_h) == 3, f"Expected 3x triplets preserved at 150 BPM, got {len(cls_h)}: {cls_h}"

    # 2. Oni diversifies excessive mono clusters (<= 18% Balanced) and chains complex Go-Go combos
    nm = 28
    T = nm * 48
    arr_o = np.zeros(T, dtype=np.int64)
    for m in range(nm - 2):
        b = m * 48
        # Lone mono 1110 on Beat 1 + 8ths on Beats 2..4
        tk = TOK_DON if (m % 2 == 0) else TOK_KA
        arr_o[b] = tk
        arr_o[b + 3] = tk
        arr_o[b + 6] = tk
        for off in (12, 18, 24, 30, 36, 42):
            arr_o[b + off] = TOK_DON if (off % 24 < 12) else TOK_KA
    arr_o[(nm - 2) * 48] = TOK_BIG_DON
    feats_o = np.zeros((T, AUDIO_FEAT_DIM), dtype=np.float32)
    feats_o[:, 144:192] = 0.7
    feats_o[:, 192] = 0.7
    feats_o[:, 193] = 0.5
    feats_o[:, 195] = 0.5

    pol_o = _polish_ml_course_tokens(
        arr_o,
        "Oni",
        nm,
        feats_o,
        [(8, 19)],
        ChartConfig(),
        bpm=155.0,
        course_level=9,
    )
    cls_o = _find_16th_clusters(pol_o)
    mono_o = [cl for cl in cls_o if len({_color_of(int(pol_o[t])) for t in cl}) == 1]
    assert len(mono_o) / float(max(1, len(cls_o))) <= 0.20, (
        f"Oni mono ratio too high: {len(mono_o)}/{len(cls_o)}"
    )
    # Go-Go bars should gain chained Beat-3 complex combos alongside Beat-1
    gogo_cls = [cl for cl in cls_o if 8 <= (cl[0] // 48) <= 19]
    assert len(gogo_cls) > 12, f"Expected chained complex combos in Oni Go-Go, got {len(gogo_cls)} clusters"


def test_stem_aware_symmetry_intro_bursts_and_triplets() -> None:
    """Verify stem-gated symmetry, per-course Hard intro phrasing, off-Beat-1/3 bursts, and 12th triplets."""
    from yt_to_tja.config import ChartConfig
    from yt_to_tja.ml import AUDIO_FEAT_DIM, TOK_BIG_DON, TOK_DON, TOK_EMPTY, TOK_KA
    from yt_to_tja.ml.model import ModelConfig, TaikoChartTransformer
    from yt_to_tja.ml.polish import (
        _apply_audio_phrase_symmetry,
        _cleanup_and_form_triplets,
        _enrich_hard_16th_combos,
        _extract_stem_signals,
        _find_16th_clusters,
        _find_triplet_clusters,
        _reconcile_ml_course_suite,
        detect_triplet_beat_mask,
    )
    from yt_to_tja.ml.tja_parser import compress_measure_tokens

    # 1. Stem-gated _apply_audio_phrase_symmetry: identical Mel backing (0.99) but diverging vocal+drum flux must NOT clone
    nm = 16
    T = nm * 48
    rng = np.random.default_rng(7)
    feats = np.zeros((T, AUDIO_FEAT_DIM), dtype=np.float32)
    base_mel = rng.standard_normal((4 * 48, 48)).astype(np.float32)
    for blk in range(4):
        feats[blk * 4 * 48 : (blk + 1) * 4 * 48, :48] = base_mel
    feats[:, 144:192] = 0.6
    feats[:, 192] = 0.7
    feats[:, 196] = 0.8  # drums_rms
    feats[:, 199] = 0.8  # vocals_rms
    # Phrase 0 (bars 0..3): vocals peak on beats 1 & 2; Phrase 2 (bars 8..11): vocals peak on beats 3 & 4
    for m in range(4):
        b = m * 48
        feats[b : b + 24, 200] = 0.9
        feats[b : b + 24, 203] = 0.9
        feats[b + 24 : b + 48, 200] = 0.1
        feats[b + 24 : b + 48, 203] = 0.1
    for m in range(8, 12):
        b = m * 48
        feats[b : b + 24, 200] = 0.1
        feats[b : b + 24, 203] = 0.1
        feats[b + 24 : b + 48, 200] = 0.9
        feats[b + 24 : b + 48, 203] = 0.9

    toks = np.zeros(T, dtype=np.int64)
    for m in range(4):
        b = m * 48
        toks[b], toks[b + 3], toks[b + 6] = TOK_DON, TOK_DON, TOK_DON
    for m in range(8, 12):
        b = m * 48
        toks[b + 24], toks[b + 36] = TOK_KA, TOK_KA
    _apply_audio_phrase_symmetry(toks, "Oni", nm, feats, [(0, 15)], ticks_per_meas=48, creativity="Balanced")
    assert toks[8 * 48 + 3] == TOK_EMPTY and toks[8 * 48 + 24] == TOK_KA

    # 2. Per-course Hard active intro phrasing even when Oni already starts at bar 0
    nm_i = 24
    T_i = nm_i * 48
    feats_i = np.zeros((T_i, AUDIO_FEAT_DIM), dtype=np.float32)
    feats_i[:, 144:192] = 0.45
    feats_i[:, 192] = 0.65
    feats_i[:, 199] = 0.75  # strong vocals in intro
    feats_i[:, 203] = 0.55
    feats_i[:, 210] = 0.85  # voc_dom high
    # Vocal transient peaks at Beat 1 & Beat 2.5 & Beat 4 in intro bars 0..4
    for m in range(5):
        b = m * 48
        feats_i[b + 18, 144:192] = 1.2
        feats_i[b + 18, 203] = 1.4
        feats_i[b + 18, 195] = 0.9
        feats_i[b + 18, 193] = 0.2
    oni_i = np.zeros(T_i, dtype=np.int64)
    hard_i = np.zeros(T_i, dtype=np.int64)
    for m in range(nm_i - 1):
        b = m * 48
        for off in (0, 6, 12, 18, 24, 30, 36, 42):
            oni_i[b + off] = TOK_DON if off % 12 == 0 else TOK_KA
        if m >= 5:
            for off in (0, 12, 24, 30, 36):
                hard_i[b + off] = TOK_DON if off in (0, 24) else TOK_KA
    oni_i[(nm_i - 1) * 48] = TOK_BIG_DON
    hard_i[(nm_i - 1) * 48] = TOK_BIG_DON
    suite_i = _reconcile_ml_course_suite(
        {"Hard": hard_i, "Oni": oni_i},
        ["Hard", "Oni"],
        nm_i,
        feats_i,
        [(12, 19)],
        ChartConfig(difficulties=["Hard", "Oni"], drumroll_sensitivity=0.0),
    )
    hard_intro_hits = int(np.sum((suite_i["Hard"][: 5 * 48] >= TOK_DON) & (suite_i["Hard"][: 5 * 48] <= TOK_BIG_DON + 1)))
    assert hard_intro_hits >= 10, f"Expected active Hard intro phrasing when Oni starts at bar 0, got {hard_intro_hits}"

    # 3. Audio-peaked Hard 16th burst placement lands on Beat 2 (12) instead of blind Beat 1/3
    nm_b = 28
    T_b = nm_b * 48
    arr_b = np.zeros(T_b, dtype=np.int64)
    flux_b = np.full(T_b, 0.08, dtype=np.float32)
    low_b = np.full(T_b, 0.5, dtype=np.float32)
    high_b = np.full(T_b, 0.5, dtype=np.float32)
    for m in range(nm_b - 2):
        b = m * 48
        for off in (0, 6, 12, 18, 24, 30, 36, 42):
            arr_b[b + off] = TOK_DON if off in (0, 24) else TOK_KA
        # Sharp transient burst specifically on Beat 2 (12, 15, 18)
        flux_b[b + 12] = 0.9
        flux_b[b + 15] = 1.2
        flux_b[b + 18] = 1.2
    arr_b[(nm_b - 2) * 48] = TOK_BIG_DON
    added_b = _enrich_hard_16th_combos(arr_b, nm_b, [(8, 21)], flux_b, low_b, high_b, bpm=150.0)
    assert added_b > 0
    cls_b = _find_16th_clusters(arr_b)
    assert any((cl[0] % 48) == 12 for cl in cls_b), f"Expected Beat-2 audio-peaked cluster, got {cls_b}"

    # 4. 12th-note triplet detection, completion, clean 12-div output, and decoder masking
    nm_t = 8
    T_t = nm_t * 48
    feats_t = np.zeros((T_t, AUDIO_FEAT_DIM), dtype=np.float32)
    feats_t[:, 144:192] = 0.1
    for m in range(2, 6):
        b = m * 48
        for beat in range(4):
            bt = b + beat * 12
            feats_t[bt + 0, 144:192] = 0.9
            feats_t[bt + 4, 144:192] = 0.9
            feats_t[bt + 8, 144:192] = 0.9
    stems_t = _extract_stem_signals(feats_t, T_t)
    t_mask = detect_triplet_beat_mask(stems_t.mus_flux, T_t, 48)
    assert np.all(t_mask[2 * 4 : 6 * 4]) and not np.any(t_mask[: 2 * 4])

    arr_t = np.zeros(T_t, dtype=np.int64)
    arr_t[2 * 48 + 0] = TOK_DON
    arr_t[2 * 48 + 4] = TOK_DON
    arr_t[2 * 48 + 3] = TOK_KA  # stray conflicting 16th inside triplet beat
    _cleanup_and_form_triplets(arr_t, nm_t, stems_t, t_mask, "Hard", allow_mixed_hard=False, ticks_per_meas=48)
    t_cls = _find_triplet_clusters(arr_t)
    assert t_cls == [[2 * 48, 2 * 48 + 4, 2 * 48 + 8]], f"Expected clean completed 12th triplet, got {t_cls}"
    assert len(compress_measure_tokens(arr_t[2 * 48 : 3 * 48])) == 12

    # Smoke check model.generate with triplet_tick_mask parameter
    m_cfg = ModelConfig(audio_dim=AUDIO_FEAT_DIM, d_model=64, n_heads=2, ff_dim=128, enc_layers=1, dec_layers=1, max_train_len=64)
    model = TaikoChartTransformer(m_cfg)
    model.eval()
    enc = torch.zeros((1, 48, 64))
    tib = torch.arange(48) % 12
    trip_t = torch.zeros(48, dtype=torch.bool)
    trip_t[:24] = True
    out_tok = model.generate(
        enc_out=enc,
        tick_in_beat=tib,
        course_id=torch.tensor([3]),
        level=torch.tensor([8]),
        genre_id=torch.tensor([0]),
        triplet_tick_mask=trip_t,
        seed=1,
    )
    assert out_tok.shape == (1, 48)
















