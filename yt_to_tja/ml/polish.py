"""Audio-aware Taiko ergonomic post-polish passes for raw Transformer token sequences."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from yt_to_tja.config import ChartConfig, get_creativity_profile
from yt_to_tja.ml import (
    TOK_BALLOON_START,
    TOK_BIG_DON,
    TOK_BIG_KA,
    TOK_BIG_ROLL_START,
    TOK_DON,
    TOK_EMPTY,
    TOK_KA,
    TOK_ROLL_CONT,
    TOK_ROLL_END,
    TOK_ROLL_START,
)


def _build_roll_mask(toks: np.ndarray) -> np.ndarray:
    """Return boolean mask [T] True on any tick belonging to a roll/balloon (5/6/7/8/9)."""
    return (toks >= TOK_ROLL_START) & (toks <= TOK_ROLL_CONT)


def _is_hit(tk: int) -> bool:
    return TOK_DON <= tk <= TOK_BIG_KA


def _color_of(tk: int) -> int:
    """0 for Don/BigDon, 1 for Ka/BigKa."""
    return 0 if tk in (TOK_DON, TOK_BIG_DON) else 1


def _with_color(tk: int, col: int) -> int:
    if tk in (TOK_BIG_DON, TOK_BIG_KA):
        return TOK_BIG_DON if col == 0 else TOK_BIG_KA
    return TOK_DON if col == 0 else TOK_KA


def _find_16th_clusters(arr: np.ndarray) -> List[List[int]]:
    h = np.where((arr >= TOK_DON) & (arr <= TOK_BIG_KA))[0]
    if len(h) < 2:
        return []
    res: List[List[int]] = []
    cur = [int(h[0])]
    for k in range(1, len(h)):
        if int(h[k] - h[k - 1]) == 3:
            cur.append(int(h[k]))
        else:
            if len(cur) >= 2:
                res.append(cur)
            cur = [int(h[k])]
    if len(cur) >= 2:
        res.append(cur)
    return res


def _bar_rhythm_mask(arr: np.ndarray, m_idx: int, ticks_per_meas: int = 48) -> Tuple[int, ...]:
    """Return a color-agnostic rhythmic mask (0=empty, 1=hit, 2=roll/balloon) for one bar."""
    seg = arr[m_idx * ticks_per_meas : (m_idx + 1) * ticks_per_meas]
    return tuple(
        1 if _is_hit(int(tk)) else (2 if TOK_ROLL_START <= int(tk) <= TOK_ROLL_CONT else 0)
        for tk in seg
    )


@dataclass(frozen=True)
class StemSignals:
    """Per-tick audio & Demucs 4-stem signals extracted from `audio_feats_np`."""

    has_stems: bool
    mix_flux: np.ndarray
    rms_t: np.ndarray
    low_t: np.ndarray
    high_t: np.ndarray
    drums_rms: np.ndarray
    other_rms: np.ndarray
    vocals_rms: np.ndarray
    drums_flux: np.ndarray
    other_flux: np.ndarray
    vocals_flux: np.ndarray
    kick_flux: np.ndarray
    snare_flux: np.ndarray
    voc_dom: np.ndarray
    mus_flux: np.ndarray
    ka_bias: np.ndarray


def _extract_stem_signals(audio_feats_np: Optional[np.ndarray], T: int) -> StemSignals:
    """Extract mix + Demucs 4-stem cues (`196..211`) with clean mix fallback for fast mode/tests."""
    if audio_feats_np is not None and len(audio_feats_np) >= T and audio_feats_np.shape[1] >= 196:
        mix_flux = np.mean(audio_feats_np[:T, 144:192].astype(np.float32), axis=1)
        rms_t = audio_feats_np[:T, 192].astype(np.float32)
        low_t = audio_feats_np[:T, 193].astype(np.float32)
        high_t = audio_feats_np[:T, 195].astype(np.float32)
    else:
        mix_flux = np.ones(T, dtype=np.float32)
        rms_t = np.ones(T, dtype=np.float32)
        low_t = np.ones(T, dtype=np.float32)
        high_t = np.ones(T, dtype=np.float32)

    mel_diff = high_t - low_t
    has_stems = bool(
        audio_feats_np is not None
        and len(audio_feats_np) >= T
        and audio_feats_np.shape[1] >= 212
        and float(np.std(audio_feats_np[:T, 200:204])) > 1e-3
        and float(np.max(audio_feats_np[:T, 196:204])) > 1e-4
    )
    if not has_stems:
        zeros = np.zeros(T, dtype=np.float32)
        return StemSignals(
            has_stems=False,
            mix_flux=mix_flux,
            rms_t=rms_t,
            low_t=low_t,
            high_t=high_t,
            drums_rms=zeros,
            other_rms=zeros,
            vocals_rms=zeros,
            drums_flux=zeros,
            other_flux=zeros,
            vocals_flux=zeros,
            kick_flux=zeros,
            snare_flux=zeros,
            voc_dom=zeros,
            mus_flux=mix_flux,
            ka_bias=mel_diff,
        )

    drums_rms = audio_feats_np[:T, 196].astype(np.float32)
    other_rms = audio_feats_np[:T, 198].astype(np.float32)
    vocals_rms = audio_feats_np[:T, 199].astype(np.float32)
    drums_flux = audio_feats_np[:T, 200].astype(np.float32)
    other_flux = audio_feats_np[:T, 202].astype(np.float32)
    vocals_flux = audio_feats_np[:T, 203].astype(np.float32)
    kick_flux = audio_feats_np[:T, 208].astype(np.float32)
    snare_flux = audio_feats_np[:T, 209].astype(np.float32)
    voc_dom = np.clip(audio_feats_np[:T, 210].astype(np.float32), 0.0, 1.0)

    # Blend mix + Demucs drums/vocals/other onset flux so intros & vocal phrasing count alongside percussion
    vocal_w = np.clip(0.25 + 0.55 * voc_dom, 0.25, 0.80)
    drum_w = np.clip(0.25 + 0.55 * (1.0 - voc_dom) * np.clip(drums_rms, 0.0, 1.2), 0.15, 0.80)
    other_w = 0.22 * np.clip(other_rms, 0.15, 1.2)
    w_sum = 0.45 + drum_w + vocal_w + other_w
    mus_flux = ((0.45 * mix_flux + drum_w * drums_flux + vocal_w * vocals_flux + other_w * other_flux) / w_sum).astype(np.float32)

    # Hybrid Don/Ka color cue: kick vs snare leads when drums hit strongly; pitch/brightness leads when vocals/melody lead
    drum_trans = kick_flux + snare_flux
    drum_diff = np.clip((snare_flux - kick_flux) * 0.45, -0.90, 0.90)
    drum_act = np.clip((drums_rms - 0.10) / 0.30, 0.0, 1.0) * np.clip((drum_trans - 0.15) / 0.45, 0.0, 1.0)
    # Reduce drum dominance slightly during strong vocal phrases when drum hits are weak
    w_drum = 0.72 * drum_act * (1.0 - 0.30 * voc_dom)
    ka_bias = (w_drum * drum_diff + (1.0 - 0.65 * w_drum) * mel_diff).astype(np.float32)

    return StemSignals(
        has_stems=True,
        mix_flux=mix_flux,
        rms_t=rms_t,
        low_t=low_t,
        high_t=high_t,
        drums_rms=drums_rms,
        other_rms=other_rms,
        vocals_rms=vocals_rms,
        drums_flux=drums_flux,
        other_flux=other_flux,
        vocals_flux=vocals_flux,
        kick_flux=kick_flux,
        snare_flux=snare_flux,
        voc_dom=voc_dom,
        mus_flux=mus_flux,
        ka_bias=ka_bias,
    )


def _stem_color_for_tick(stems: StemSignals, t: int, default: int = 0) -> int:
    """Choose Don (0) or Ka (1) at tick `t` using stem-aware hybrid contrast."""
    if t < 0 or t >= len(stems.ka_bias):
        return default
    b = float(stems.ka_bias[t])
    if abs(b) < 0.025:
        return default
    return 1 if b > 0.0 else 0


def _choose_stem_aligned_pattern(
    patterns: Sequence[Tuple[int, ...]],
    ticks: Sequence[int],
    ka_bias: np.ndarray,
    fallback_idx: int = 0,
) -> Tuple[int, ...]:
    """Select the Don/Ka pattern from `patterns` whose contour best aligns with `ka_bias` at `ticks`."""
    if not patterns:
        return ()
    if len(patterns) == 1 or len(ticks) == 0 or len(ka_bias) == 0:
        return patterns[fallback_idx % len(patterns)]
    best_pat = patterns[fallback_idx % len(patterns)]
    best_sc = -1e9
    for idx, pat in enumerate(patterns):
        sc = 0.0
        for col, ti in zip(pat, ticks):
            if 0 <= ti < len(ka_bias):
                sc += float(ka_bias[ti]) * (1.0 if col == 1 else -1.0)
        # Tiny tie-break rotation so truly neutral passages don't freeze on index 0
        sc += 1e-4 * (1 if idx == (fallback_idx % len(patterns)) else 0)
        if sc > best_sc:
            best_sc = sc
            best_pat = pat
    return best_pat


def _find_triplet_clusters(arr: np.ndarray) -> List[List[int]]:
    """Return contiguous 12th-note triplet clusters (gap == 4 on tick_in_beat in {0, 4, 8})."""
    h = np.where((arr >= TOK_DON) & (arr <= TOK_BIG_KA))[0]
    if len(h) < 2:
        return []
    res: List[List[int]] = []
    cur = [int(h[0])]
    for k in range(1, len(h)):
        tp, tc = int(h[k - 1]), int(h[k])
        if (tc - tp) == 4 and (tp % 12) in (0, 4, 8) and (tc % 12) in (0, 4, 8):
            cur.append(tc)
        else:
            if len(cur) >= 2 and any((t % 12) in (4, 8) for t in cur):
                res.append(cur)
            cur = [tc]
    if len(cur) >= 2 and any((t % 12) in (4, 8) for t in cur):
        res.append(cur)
    return res


def _measure_has_triplets(arr: np.ndarray, m_idx: int, ticks_per_meas: int = 48) -> bool:
    """Return True if measure `m_idx` contains any hit on 12th-note triplet ticks (4 or 8 mod 12)."""
    s_t = m_idx * ticks_per_meas
    e_t = min(len(arr), s_t + ticks_per_meas)
    if s_t >= e_t:
        return False
    seg = arr[s_t:e_t]
    for off, tk in enumerate(seg):
        if _is_hit(int(tk)) and (off % 12) in (4, 8):
            return True
    return False


def detect_triplet_beat_mask(flux: np.ndarray, num_ticks: int, ticks_per_meas: int = 48) -> np.ndarray:
    """Detect beats where audio transients clearly exhibit 12th-note triplet feel ({4, 8} > {3, 9} & {6})."""
    n_beats = max(0, min(num_ticks, len(flux)) // 12)
    if n_beats == 0:
        return np.zeros(0, dtype=np.bool_)
    pos_f = flux[: n_beats * 12]
    nz = pos_f[pos_f > 1e-4]
    flux_ref = float(np.percentile(nz, 75)) if len(nz) > 0 else 0.0
    if flux_ref <= 1e-4:
        return np.zeros(n_beats, dtype=np.bool_)

    raw = np.zeros(n_beats, dtype=np.bool_)
    for b_i in range(n_beats):
        b0 = b_i * 12
        f3, f4, f6, f8, f9 = float(flux[b0 + 3]), float(flux[b0 + 4]), float(flux[b0 + 6]), float(flux[b0 + 8]), float(flux[b0 + 9])
        trip_off = 0.5 * (f4 + f8)
        min_trip = min(f4, f8)
        sixt_off = 0.5 * (f3 + f9)
        if min_trip >= 0.25 * flux_ref and trip_off >= 1.30 * max(sixt_off, 0.04) and trip_off >= 1.08 * max(f6, 0.04):
            raw[b_i] = True

    # Require >= 2 triplet beats inside a measure (or adjacent beat pair) to reject single-tick noise
    beats_per_meas = max(1, ticks_per_meas // 12)
    smoothed = np.zeros(n_beats, dtype=np.bool_)
    for b_i in range(n_beats):
        if not raw[b_i]:
            continue
        m_start = (b_i // beats_per_meas) * beats_per_meas
        m_end = min(n_beats, m_start + beats_per_meas)
        in_meas_cnt = int(np.sum(raw[m_start:m_end]))
        adj_pair = (b_i > 0 and raw[b_i - 1]) or (b_i + 1 < n_beats and raw[b_i + 1])
        if in_meas_cnt >= 2 or adj_pair:
            smoothed[b_i] = True
    return smoothed


def _cleanup_and_form_triplets(
    out: np.ndarray,
    num_measures: int,
    stems: StemSignals,
    triplet_beat_mask: np.ndarray,
    diff_name: str,
    allow_mixed_hard: bool = False,
    ticks_per_meas: int = 48,
) -> None:
    """Keep genuine 12th-note triplets crisp on triplet-feel beats and snap stray {4, 8} ticks in straight bars."""
    T = len(out)
    if T < 12 or len(triplet_beat_mask) == 0:
        return

    roll_mask = _build_roll_mask(out)
    eff_flux = stems.mus_flux
    pos_f = eff_flux[eff_flux > 1e-4]
    flux_ref = float(np.percentile(pos_f, 75)) if len(pos_f) > 0 else 0.0
    beats_per_meas = max(1, ticks_per_meas // 12)
    n_beats = min(len(triplet_beat_mask), T // 12)

    for b_i in range(n_beats):
        b0 = b_i * 12
        if b0 + 11 >= T or np.any(roll_mask[max(0, b0 - 3) : min(T, b0 + 15)]):
            continue
        if np.any((out[max(0, b0 - 5) : min(T, b0 + 12)] == TOK_BIG_DON) | (out[max(0, b0 - 5) : min(T, b0 + 12)] == TOK_BIG_KA)):
            continue
        if triplet_beat_mask[b_i]:
            # Clear stray conflicting 16th-only off-ticks (3, 9) if a triplet note sits in this beat
            has_trip = _is_hit(int(out[b0 + 4])) or _is_hit(int(out[b0 + 8]))
            if has_trip:
                for off16 in (3, 9):
                    if out[b0 + off16] in (TOK_DON, TOK_KA):
                        out[b0 + off16] = TOK_EMPTY
            # On Hard/Oni/Edit, cleanly complete partial 2-note triplets when triplet audio flux peaks
            if diff_name in ("Hard", "Oni", "Edit") and not _is_hit(int(out[b0 + 3])) and not _is_hit(int(out[b0 + 6])) and not _is_hit(int(out[b0 + 9])):
                h0, h4, h8 = _is_hit(int(out[b0])), _is_hit(int(out[b0 + 4])), _is_hit(int(out[b0 + 8]))
                cnt = int(h0) + int(h4) + int(h8)
                if cnt == 2 and flux_ref > 1e-4:
                    miss_off = 8 if not h8 else (4 if not h4 else 0)
                    if float(eff_flux[b0 + miss_off]) >= 0.25 * flux_ref:
                        # Avoid extending beyond 3 notes on Hard if next beat starts with a hit immediately at b0+12
                        if diff_name == "Hard" and miss_off == 8 and (b0 + 16 < T) and _is_hit(int(out[b0 + 12])) and _is_hit(int(out[b0 + 16])):
                            continue
                        if diff_name == "Hard" and not allow_mixed_hard:
                            col = _color_of(int(out[b0])) if h0 else _color_of(int(out[b0 + 4]))
                        else:
                            col = _stem_color_for_tick(stems, b0 + miss_off, default=0)
                        out[b0 + miss_off] = TOK_DON if col == 0 else TOK_KA
        else:
            # Non-triplet beat: if entire measure lacks triplet feel, snap lone stray {4, 8} hits to crisp 16ths
            m_i = b_i // beats_per_meas
            m_b0 = m_i * beats_per_meas
            m_b1 = min(n_beats, m_b0 + beats_per_meas)
            if np.any(triplet_beat_mask[m_b0:m_b1]):
                continue
            for off_t, cand_snaps in ((4, (3, 6)), (8, (9, 6))):
                t_pos = b0 + off_t
                if not _is_hit(int(out[t_pos])) or out[t_pos] in (TOK_BIG_DON, TOK_BIG_KA):
                    continue
                has_trip_nbr = (t_pos >= 4 and _is_hit(int(out[t_pos - 4])) and ((t_pos - 4) % 12) in (0, 4)) or (
                    t_pos + 4 < T and _is_hit(int(out[t_pos + 4])) and ((t_pos + 4) % 12) in (4, 8)
                )
                if has_trip_nbr:
                    continue
                for sn in cand_snaps:
                    dst = b0 + sn
                    if dst < T and out[dst] == TOK_EMPTY and not np.any(roll_mask[max(0, dst - 6) : min(T, dst + 7)]):
                        if not any(_is_hit(int(out[k])) for k in range(max(0, dst - 2), min(T, dst + 3))):
                            out[dst] = out[t_pos]
                            out[t_pos] = TOK_EMPTY
                            break


def _enrich_oni_rhythmic_variety(
    out: np.ndarray,
    num_measures: int,
    gogo_ranges: List[Tuple[int, int]],
    flux: np.ndarray,
    rms_t: np.ndarray,
    low_t: np.ndarray,
    high_t: np.ndarray,
    end_tick: int,
    ticks_per_meas: int = 48,
    hard_cluster_count: Optional[int] = None,
    bpm: float = 140.0,
    stems: Optional[StemSignals] = None,
) -> int:
    """Enrich sparse/monotonous Oni/Edit charts with audio-grounded 8th syncopation and odd 16th compounds.

    Only activates when Oni/Edit has abnormally few 16th-note clusters relative to song length
    or fewer clusters than Hard. Preserves Oni ergonomics: odd-length clusters (DDK/KKD/DKK/DDKDD),
    mixed-color chunking, DDK->D / KKD->K exit-color contrast, >=0.5b Big-Note clearance,
    and >=1.0b release after high-BPM Beat-4 pickups. Returns number of 16th clusters added.
    """
    T = min(len(out), end_tick)
    if num_measures < 24 or T < 24 * ticks_per_meas:
        return 0

    high_bpm = bpm >= 180.0
    roll_mask = _build_roll_mask(out)
    gogo_set = {m for s_m, e_m in gogo_ranges for m in range(s_m, e_m + 1)}
    max_bar = min(num_measures - 2, T // ticks_per_meas)

    active_bars: List[int] = []
    bar_hit_cnts: Dict[int, int] = {}
    bar_rms = np.zeros(num_measures, dtype=np.float32)
    for m in range(max_bar):
        s_t = m * ticks_per_meas
        e_t = s_t + ticks_per_meas
        seg = out[s_t:e_t]
        h_c = int(np.sum((seg >= TOK_DON) & (seg <= TOK_BIG_KA)))
        bar_hit_cnts[m] = h_c
        bar_rms[m] = float(np.mean(rms_t[s_t:e_t])) if e_t <= len(rms_t) else 0.0
        if h_c > 0 and not np.any(roll_mask[s_t:e_t]):
            active_bars.append(m)

    n_active = len(active_bars)
    if n_active < 16:
        return 0

    existing_clusters = _find_16th_clusters(out[:T])
    cur_c = len(existing_clusters)
    max_cap = max(14, int(round(0.75 * n_active)))
    min_trigger = max(12, int(round(0.18 * n_active)))
    goal_c = max(min_trigger, int(round(0.26 * n_active)))
    if hard_cluster_count is not None and hard_cluster_count >= 10:
        hard_floor = min(max_cap, max(min_trigger, int(round(1.10 * hard_cluster_count))))
        min_trigger = max(min_trigger, hard_floor)
        goal_c = max(goal_c, hard_floor)

    if cur_c >= min_trigger:
        return 0

    pos_rms = bar_rms[bar_rms > 1e-4]
    med_bar_rms = float(np.median(pos_rms)) if len(pos_rms) > 0 else 0.0
    eff_flux = stems.mus_flux if stems is not None else flux
    ka_bias = stems.ka_bias if stems is not None else (high_t - low_t)
    pos_eff = eff_flux[eff_flux > 1e-4] if len(eff_flux) > 0 else np.empty(0, dtype=np.float32)
    eff_ref = float(np.percentile(pos_eff, 75)) if len(pos_eff) > 0 else 0.0

    # Phase A: break flat quarter-note monotony (hits <= 4, all on quarter ticks) with audio-aligned 8th pickups
    flat_q_bars: List[Tuple[float, int]] = []
    for m in active_bars:
        if _measure_has_triplets(out, m, ticks_per_meas):
            continue
        s_t = m * ticks_per_meas
        seg = out[s_t : s_t + ticks_per_meas]
        hit_offs = [idx for idx, tk in enumerate(seg) if _is_hit(int(tk))]
        if 2 <= len(hit_offs) <= 4 and all((off % 12) == 0 for off in hit_offs):
            if med_bar_rms > 1e-4 and float(bar_rms[m]) < 0.35 * med_bar_rms:
                continue
            prio = (0.7 if m in gogo_set else 0.0) + (0.25 if (m % 2 == 1) else 0.0) + float(np.max(eff_flux[s_t : s_t + ticks_per_meas]))
            flat_q_bars.append((prio, m))

    if len(flat_q_bars) >= max(8, int(0.25 * n_active)):
        flat_q_bars.sort(reverse=True)
        pick_goal = max(0, len(flat_q_bars) - int(0.22 * n_active))
        picked = 0
        for _, m in flat_q_bars:
            if picked >= pick_goal:
                break
            b = m * ticks_per_meas
            # Pick highest audio-flux 8th-note syncopation slot across the measure
            cand_offs = sorted((6, 18, 30, 42), key=lambda off: float(eff_flux[b + off]), reverse=True)
            for off in cand_offs:
                t_pos = b + off
                if t_pos + 6 >= T:
                    continue
                if np.any(roll_mask[max(0, t_pos - 6) : min(T, t_pos + 7)]):
                    continue
                if np.any((out[max(0, t_pos - 6) : min(T, t_pos + 7)] == TOK_BIG_DON) | (out[max(0, t_pos - 6) : min(T, t_pos + 7)] == TOK_BIG_KA)):
                    continue
                if any(_is_hit(int(out[k])) for k in range(max(0, t_pos - 5), min(T, t_pos + 6))):
                    continue
                col = 1 if float(ka_bias[t_pos]) > 0.0 else 0
                out[t_pos] = TOK_DON if col == 0 else TOK_KA
                bar_hit_cnts[m] = bar_hit_cnts.get(m, 0) + 1
                picked += 1
                break

    # Phase B: inject crisp odd-length Oni 16th compounds (DDK/DKK/KKD and occasional DDKDD)
    cluster_bars: set[int] = {cl[0] // ticks_per_meas for cl in existing_clusters}
    cluster_ticks: set[int] = {t for cl in existing_clusters for t in cl}
    added = 0

    def _can_place_oni_burst(t0: int, n_notes: int) -> bool:
        span_end = t0 + 3 * (n_notes - 1)
        if t0 < 3 or span_end + 6 >= T:
            return False
        off = t0 % ticks_per_meas
        if (span_end % ticks_per_meas) > 42 and (span_end // ticks_per_meas) == (t0 // ticks_per_meas):
            return False
        if off > 36 and n_notes == 3:
            return False
        if off > 24 and n_notes >= 5:
            return False
        if np.any(roll_mask[max(0, t0 - 6) : min(T, span_end + 7)]):
            return False
        big_hi = min(T, span_end + (12 if high_bpm else 7))
        if np.any((out[max(0, t0 - 6) : big_hi] == TOK_BIG_DON) | (out[max(0, t0 - 6) : big_hi] == TOK_BIG_KA)):
            return False
        # Do not merge with adjacent 16ths before t0 or after span_end
        if _is_hit(int(out[t0 - 3])) or _is_hit(int(out[span_end + 3])):
            return False
        # Keep bursts clear of non-adjacent overlapping hits inside the burst
        for k in range(t0 + 1, span_end):
            if ((k - t0) % 3) != 0 and out[k] != TOK_EMPTY:
                return False
        # Space injected Oni clusters by >= 1 beat (12 ticks) from existing clusters
        if any(ct in cluster_ticks for ct in range(max(0, t0 - 11), min(T, span_end + 12))):
            return False
        if high_bpm and (span_end % ticks_per_meas) >= 36 and (span_end + 6 < T) and _is_hit(int(out[span_end + 6])):
            return False
        return True

    def _place_oni_burst(t0: int, pat: Tuple[int, ...]) -> None:
        n_notes = len(pat)
        span_end = t0 + 3 * (n_notes - 1)
        for idx_n, col in enumerate(pat):
            ti = t0 + 3 * idx_n
            out[ti] = TOK_DON if col == 0 else TOK_KA
            cluster_ticks.add(ti)
        # Ensure crisp 16th rest after the burst
        if span_end + 3 < T and out[span_end + 3] in (TOK_DON, TOK_KA):
            out[span_end + 3] = TOK_EMPTY
        # Reinforce DDK->D / KKD->K exit-color contrast on an immediately following standalone 8th landing
        t_land = span_end + 6
        if (
            t_land < T
            and _is_hit(int(out[t_land]))
            and out[t_land] not in (TOK_BIG_DON, TOK_BIG_KA)
            and (t_land % ticks_per_meas) != 0
            and t_land not in cluster_ticks
            and not any(_is_hit(int(out[k])) for k in range(span_end + 1, t_land))
        ):
            out[t_land] = _with_color(int(out[t_land]), 1 - pat[-1])

    cands: List[Tuple[float, int, int]] = []
    for m in active_bars:
        if m in cluster_bars or _measure_has_triplets(out, m, ticks_per_meas):
            continue
        if med_bar_rms > 1e-4 and float(bar_rms[m]) < 0.30 * med_bar_rms:
            continue
        in_gg = m in gogo_set
        is_turn4 = (m % 4 == 3)
        is_turn2 = (m % 4 == 1)
        b = m * ticks_per_meas
        h_c = bar_hit_cnts.get(m, 0)
        if h_c < 2:
            continue
        offs_base = (24, 0, 12, 36, 6, 18, 30) if not high_bpm else (24, 0, 12, 6, 18, 30)
        rot = m % len(offs_base)
        offs = offs_base[rot:] + offs_base[:rot]
        best_off = -1
        best_sc = -1e9
        for off in offs:
            t0 = b + off
            if not _can_place_oni_burst(t0, 3):
                continue
            f0, f3, f6 = float(eff_flux[t0]), float(eff_flux[t0 + 3]), float(eff_flux[t0 + 6])
            if eff_ref > 0.05:
                if (t0 % 6) == 0:
                    if f3 < 0.22 * eff_ref or (f3 + f6) < 0.34 * eff_ref:
                        continue
                else:
                    if min(f0, f6) < 0.18 * eff_ref or max(f0, f6) < 0.24 * eff_ref:
                        continue
            anchor_b = 0.28 if _is_hit(int(out[t0])) else 0.0
            f_sc = 0.55 * f0 + 1.15 * (f3 + f6)
            prio = (0.55 if in_gg else 0.0) + (0.35 if is_turn4 else (0.15 if is_turn2 else 0.0))
            flat_b = 0.20 if h_c <= 4 else 0.0
            sc = prio + anchor_b + flat_b + f_sc
            if sc > best_sc + 1e-4:
                best_sc = sc
                best_off = off
        if best_off >= 0:
            cands.append((best_sc, m, best_off))

    cands.sort(reverse=True)
    motifs_3_b1 = ((0, 0, 1), (0, 1, 1), (0, 1, 0))  # DDK, DKK, DKD (Beat-1 Don preserved)
    motifs_3_mid = ((0, 0, 1), (1, 1, 0), (0, 1, 1), (1, 0, 0), (0, 1, 0), (1, 0, 1))
    motifs_5 = ((0, 0, 1, 0, 0), (1, 1, 0, 1, 1), (0, 0, 1, 1, 0), (1, 1, 0, 0, 1))
    for _, m, off in cands:
        if cur_c >= goal_c:
            break
        t0 = m * ticks_per_meas + off
        # Occasional 5-note compound in Go-Go on < 185 BPM when audio flux spans 5 ticks
        use_5 = (
            (m in gogo_set)
            and off in (12, 24)
            and bpm < 185.0
            and (added % 5 == 2)
            and _can_place_oni_burst(t0, 5)
            and (eff_ref <= 0.05 or float(eff_flux[t0 + 9]) >= 0.20 * eff_ref)
        )
        if use_5:
            c0 = _color_of(int(out[t0])) if _is_hit(int(out[t0])) else (1 if float(ka_bias[t0]) > 0.0 else 0)
            opts5 = [p for p in motifs_5 if p[0] == c0] or list(motifs_5)
            pat5 = _choose_stem_aligned_pattern(opts5, (t0, t0 + 3, t0 + 6, t0 + 9, t0 + 12), ka_bias, added)
            _place_oni_burst(t0, pat5)
            cluster_bars.add(m)
            cur_c += 1
            added += 1
            continue
        if not _can_place_oni_burst(t0, 3):
            continue
        if off == 0:
            pat3 = _choose_stem_aligned_pattern(motifs_3_b1, (t0, t0 + 3, t0 + 6), ka_bias, added)
        else:
            c0 = _color_of(int(out[t0])) if _is_hit(int(out[t0])) else (1 if float(ka_bias[t0]) > 0.0 else 0)
            opts3 = [p for p in motifs_3_mid if p[0] == c0] or list(motifs_3_mid)
            pat3 = _choose_stem_aligned_pattern(opts3, (t0, t0 + 3, t0 + 6), ka_bias, added)
        _place_oni_burst(t0, pat3)
        cluster_bars.add(m)
        cur_c += 1
        added += 1

    return added


def _enforce_big_note_clearance_and_budget(
    out: np.ndarray,
    diff_name: str,
    big_cap: float,
    rms_t: np.ndarray,
    ticks_per_meas: int = 48,
    max_big_per_bar: int = 2,
    max_big_per_4bars: int = 4,
) -> None:
    """Enforce >=0.5b post-clearance, Hard/Oni running-8th guard, local Big-Note window caps, and global budget cap."""
    T = len(out)
    hit_idx = np.where((out >= TOK_DON) & (out <= TOK_BIG_KA))[0]
    for hi_pos, idx in enumerate(hit_idx):
        tk = int(out[idx])
        if tk not in (TOK_BIG_DON, TOK_BIG_KA):
            continue
        # Post-clearance >= 0.5 beat (6 ticks)
        if hi_pos + 1 < len(hit_idx) and (hit_idx[hi_pos + 1] - idx) < 6:
            out[idx] = TOK_DON if tk == TOK_BIG_DON else TOK_KA
            continue
        # Hard/Oni/Edit: no non-Beat-1 big notes buried inside running 8th streams
        if diff_name in ("Hard", "Oni", "Edit") and (idx % ticks_per_meas) != 0:
            if hi_pos > 0 and hi_pos + 1 < len(hit_idx):
                dt_prev = int(idx - hit_idx[hi_pos - 1])
                dt_next = int(hit_idx[hi_pos + 1] - idx)
                if dt_prev == 6 and dt_next == 6:
                    out[idx] = TOK_DON if tk == TOK_BIG_DON else TOK_KA

    hit_idx = np.where((out >= TOK_DON) & (out <= TOK_BIG_KA))[0]
    if len(hit_idx) == 0:
        return
    last_hit_t = int(hit_idx[-1])

    def _downgrade_priority(idx: int) -> Tuple[int, int, float]:
        # Downgrade non-finale, non-Beat-1, lowest-RMS Big Notes first
        return (
            1 if idx == last_hit_t else 0,
            1 if (idx % ticks_per_meas) == 0 else 0,
            float(rms_t[idx]) if idx < len(rms_t) else 0.0,
        )

    # Local Big-Note window cap 1: <= max_big_per_bar per measure
    n_bars = (T + ticks_per_meas - 1) // ticks_per_meas
    if max_big_per_bar > 0:
        for m in range(n_bars):
            s_t = m * ticks_per_meas
            e_t = min(T, s_t + ticks_per_meas)
            bar_bigs = [s_t + int(k) for k in np.where((out[s_t:e_t] == TOK_BIG_DON) | (out[s_t:e_t] == TOK_BIG_KA))[0]]
            if len(bar_bigs) > max_big_per_bar:
                bar_bigs.sort(key=_downgrade_priority)
                for idx in bar_bigs[: len(bar_bigs) - max_big_per_bar]:
                    out[idx] = TOK_DON if out[idx] == TOK_BIG_DON else TOK_KA

    # Local Big-Note window cap 2: <= max_big_per_4bars per sliding 4-bar window
    if max_big_per_4bars > 0:
        win_starts = range(max(1, n_bars - 3))
        for m in win_starts:
            s_t = m * ticks_per_meas
            e_t = min(T, (m + 4) * ticks_per_meas)
            win_bigs = [s_t + int(k) for k in np.where((out[s_t:e_t] == TOK_BIG_DON) | (out[s_t:e_t] == TOK_BIG_KA))[0]]
            if len(win_bigs) > max_big_per_4bars:
                win_bigs.sort(key=_downgrade_priority)
                for idx in win_bigs[: len(win_bigs) - max_big_per_4bars]:
                    out[idx] = TOK_DON if out[idx] == TOK_BIG_DON else TOK_KA

    # Global Big-Note budget cap (downgrade weakest-RMS non-final big notes first)
    if len(hit_idx) >= 60:
        big_idx = [int(i) for i in hit_idx if out[i] in (TOK_BIG_DON, TOK_BIG_KA)]
        max_big = max(1, int(big_cap * len(hit_idx)))
        if len(big_idx) > max_big:
            removable = [i for i in big_idx if i != last_hit_t]
            removable.sort(key=lambda idx: (0 if (idx % ticks_per_meas) != 0 else 1, float(rms_t[idx])))
            for idx in removable[: len(big_idx) - max_big]:
                out[idx] = TOK_DON if out[idx] == TOK_BIG_DON else TOK_KA


def _resolve_hard_cluster_color(
    out: np.ndarray,
    cl: List[int],
    low_t: Optional[np.ndarray],
    high_t: Optional[np.ndarray],
) -> int:
    """Pick a single color for a Hard 16th cluster from majority vote, breaking ties via audio brightness."""
    d_cnt = sum(1 for t in cl if _color_of(int(out[t])) == 0)
    k_cnt = len(cl) - d_cnt
    if d_cnt > k_cnt:
        return 0
    if k_cnt > d_cnt:
        return 1
    if low_t is not None and high_t is not None:
        diffs = [float(high_t[t] - low_t[t]) for t in cl if t < len(high_t) and t < len(low_t)]
        if diffs:
            mean_br = float(np.mean(diffs))
            if abs(mean_br) > 0.03:
                return 1 if mean_br > 0.0 else 0
    return _color_of(int(out[cl[0]]))


def _hard_mixed_ratio_bounds(
    creativity: str,
    course_level: Optional[int],
) -> Optional[Tuple[float, float]]:
    """Return allowed (min_mixed, max_mixed) 16th-cluster ratio for Hard, or None for 100% single-color.

    Aligns with evaluator.py's Hard Single-Color 16th Discipline gate (>=88% on Lv<=6, >=65% on Lv>=7):
      - Safe / Balanced: strictly single-color on Lv<=6; preset band on Lv>=7.
      - Creative: caps Lv 6 mixed ratio to <=12% (>=88% single-color) and uses 25%-35% on Lv>=7.
    """
    c_prof = get_creativity_profile(creativity)
    if course_level is None or course_level < c_prof.hard_mixed_min_level:
        return None
    if course_level < 7:
        # Evaluator requires >=88% single-color (<=12% mixed) on Hard Lv <= 6
        return (0.05, 0.12)
    return c_prof.hard_mixed_ratio_range


def _clamp_hard_mixed_16th_ratio(
    out: np.ndarray,
    gogo_ranges: List[Tuple[int, int]],
    low_t: Optional[np.ndarray],
    high_t: Optional[np.ndarray],
    creativity: str = "Balanced",
    course_level: Optional[int] = None,
    ticks_per_meas: int = 48,
    allow_promote: bool = True,
) -> bool:
    """Enforce Hard 16th-cluster single-color / mixed-color bounds consistently across polish & assembly.

    Returns True if any token was modified.
    """
    cls_all_h = _find_16th_clusters(out)
    if not cls_all_h:
        return False

    bounds = _hard_mixed_ratio_bounds(creativity, course_level)
    changed = False

    if bounds is None:
        # Strictly 100% single-color Hard 16th clusters
        for cl in cls_all_h:
            if len({_color_of(int(out[t])) for t in cl}) > 1:
                col = _resolve_hard_cluster_color(out, cl, low_t, high_t)
                for t in cl:
                    out[t] = _with_color(int(out[t]), col)
                changed = True
        return changed

    min_mix_h, max_mix_h = bounds
    mono_floor_h = 1.0 - max_mix_h
    mono_ceil_h = 1.0 - min_mix_h
    mono_target_h = 1.0 - 0.5 * (min_mix_h + max_mix_h)
    gogo_set_h = {m for s_m, e_m in gogo_ranges for m in range(s_m, e_m + 1)}

    mono_all_h = [cl for cl in cls_all_h if len({_color_of(int(out[t])) for t in cl}) == 1]
    mono_ratio_all = len(mono_all_h) / float(len(cls_all_h))

    if mono_ratio_all < mono_floor_h - 1e-9:
        mixed_all = [cl for cl in cls_all_h if len({_color_of(int(out[t])) for t in cl}) > 1]
        # Use exact ceil(mono_floor_h * N) so single-color ratio is guaranteed >= mono_floor_h
        target_mono_cnt = int(np.ceil((mono_floor_h - 1e-9) * len(cls_all_h)))
        need_mono = max(1, target_mono_cnt - len(mono_all_h))
        # Preserve Go-Go / turnaround mixed clusters first; convert non-Go-Go excess back to single-color
        mixed_all.sort(
            key=lambda cl: (
                1 if ((cl[0] // ticks_per_meas) in gogo_set_h or (cl[0] // ticks_per_meas) % 4 == 3) else 0,
                cl[0],
            )
        )
        for cl in mixed_all[:need_mono]:
            col = _resolve_hard_cluster_color(out, cl, low_t, high_t)
            for t in cl:
                out[t] = _with_color(int(out[t]), col)
            changed = True
        return changed

    if allow_promote:
        cls_3 = [cl for cl in cls_all_h if len(cl) == 3]
        max_mixed_allowed = int(np.floor((max_mix_h + 1e-9) * len(cls_all_h)))
        cur_mixed_cnt = len(cls_all_h) - len(mono_all_h)
        if len(cls_3) >= 6 and cur_mixed_cnt < max_mixed_allowed:
            mono_3 = [cl for cl in cls_3 if len({_color_of(int(out[t])) for t in cl}) == 1]
            mono_ratio_h = len(mono_3) / float(len(cls_3))
            if mono_ratio_h > mono_ceil_h:
                desired_add = max(1, int(round((mono_ratio_h - mono_target_h) * len(cls_3))))
                need_mix = min(desired_add, max_mixed_allowed - cur_mixed_cnt)
                if need_mix > 0:
                    cands_mix = [
                        cl
                        for cl in mono_3
                        if ((cl[0] // ticks_per_meas) in gogo_set_h or (cl[0] // ticks_per_meas) % 4 == 3)
                        and all(out[t] not in (TOK_BIG_DON, TOK_BIG_KA) for t in cl)
                    ]
                    if len(cands_mix) < need_mix:
                        cands_mix = [
                            cl
                            for cl in mono_3
                            if all(out[t] not in (TOK_BIG_DON, TOK_BIG_KA) for t in cl)
                        ]
                    for m_idx_h, cl in enumerate(cands_mix[:need_mix]):
                        c_base = _color_of(int(out[cl[0]]))
                        if m_idx_h % 3 == 2 and (cl[0] % ticks_per_meas) != 0:
                            pat = (c_base, 1 - c_base, c_base)  # 121 / 212
                        else:
                            pat = (c_base, c_base, 1 - c_base)  # 112 / 221
                        for t, col in zip(cl, pat):
                            out[t] = _with_color(int(out[t]), col)
                        changed = True

    return changed


def _apply_audio_phrase_symmetry(
    out: np.ndarray,
    diff_name: str,
    num_measures: int,
    audio_feats_np: np.ndarray,
    gogo_ranges: List[Tuple[int, int]],
    ticks_per_meas: int = 48,
    creativity: str = "Safe",
) -> None:
    """Preserve intentional 4-bar (A1-A2-A3-B) & repeated chorus motifs when audio self-similarity is high.

    Keeps Go-Go chorus hooks intact across all creativity modes while relaxing non-Go-Go verse
    copying according to `creativity`:
      - `Safe`: tight symmetry in both choruses and verses.
      - `Balanced`: chorus hooks stay full-color; non-Go-Go verses copy rhythm skeleton only (no verbatim color stamping).
      - `Creative`: chorus hooks stay intact; disables intra-verse A-A-A and cross-verse verbatim copying.
    """
    c_prof = get_creativity_profile(creativity)
    T = len(out)
    n_ticks = num_measures * ticks_per_meas
    if (
        audio_feats_np is None
        or len(audio_feats_np) < n_ticks
        or audio_feats_np.shape[1] < 196
        or num_measures < 16
    ):
        return

    mel48 = audio_feats_np[:n_ticks, :48].astype(np.float32)
    if float(np.std(mel48)) < 1e-3:
        return  # Skip constant/synthetic unit-test fixtures

    # Build 4-beat sub-bar mel fingerprints [M, 192] for crisp rhythmic + melodic similarity
    beat_len = ticks_per_meas // 4
    bar_vecs = mel48.reshape(num_measures, 4, beat_len, 48).mean(axis=2).reshape(num_measures, 192)
    norms = np.linalg.norm(bar_vecs, axis=1, keepdims=True)
    if float(np.max(norms)) < 1e-5:
        return
    bar_norm = bar_vecs / np.maximum(norms, 1e-8)
    sim = bar_norm @ bar_norm.T  # [M, M]

    # Build 8th-note (or 4-beat fallback) onset-flux and timbre (high - low) contours [M, n_slots]
    n_slots = 8 if (ticks_per_meas % 8) == 0 else 4
    slot_len = ticks_per_meas // n_slots

    flux_t = np.mean(audio_feats_np[:n_ticks, 144:192].astype(np.float32), axis=1)
    has_flux = float(np.std(flux_t)) >= 1e-3
    bar_flux = flux_t.reshape(num_measures, n_slots, slot_len).mean(axis=2)
    flux_centered = bar_flux - bar_flux.mean(axis=1, keepdims=True)
    flux_norms = np.linalg.norm(flux_centered, axis=1, keepdims=True)
    flux_flat = (flux_norms[:, 0] < 1e-4)
    flux_unit = flux_centered / np.maximum(flux_norms, 1e-8)
    flux_corr = flux_unit @ flux_unit.T  # [M, M] Pearson correlation per bar

    low_t = audio_feats_np[:n_ticks, 193].astype(np.float32)
    high_t = audio_feats_np[:n_ticks, 195].astype(np.float32)
    bright_t = high_t - low_t
    has_timbre = float(np.std(bright_t)) >= 1e-3
    bar_bright = bright_t.reshape(num_measures, n_slots, slot_len).mean(axis=2)
    bright_scale = max(0.20, float(np.std(bar_bright))) if has_timbre else 1.0
    bright_centered = bar_bright - bar_bright.mean(axis=1, keepdims=True)
    bright_norms = np.linalg.norm(bright_centered, axis=1, keepdims=True)
    bright_flat = (bright_norms[:, 0] < 1e-4)
    bright_unit = bright_centered / np.maximum(bright_norms, 1e-8)
    timbre_corr = bright_unit @ bright_unit.T  # [M, M] Pearson correlation per bar

    rms_t = audio_feats_np[:n_ticks, 192].astype(np.float32)
    bar_rms = rms_t.reshape(num_measures, ticks_per_meas).mean(axis=1)
    stems = _extract_stem_signals(audio_feats_np, T)
    ka_bias = stems.ka_bias
    has_stems = stems.has_stems
    if has_stems:
        def _build_bar_contour_corr(sig_1d: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            b_mat = sig_1d[:n_ticks].reshape(num_measures, n_slots, slot_len).mean(axis=2)
            b_rms = sig_1d[:n_ticks].reshape(num_measures, ticks_per_meas).mean(axis=1)
            b_cent = b_mat - b_mat.mean(axis=1, keepdims=True)
            b_norm = np.linalg.norm(b_cent, axis=1, keepdims=True)
            b_flat = b_norm[:, 0] < 1e-4
            b_unit = b_cent / np.maximum(b_norm, 1e-8)
            return b_unit @ b_unit.T, b_flat, b_rms

        voc_corr, voc_flat, bar_voc_rms = _build_bar_contour_corr(stems.vocals_flux)
        drm_corr, drm_flat, bar_drm_rms = _build_bar_contour_corr(stems.drums_flux)
        med_voc = float(np.median(bar_voc_rms[bar_voc_rms > 1e-4])) if np.any(bar_voc_rms > 1e-4) else 0.0
        med_drm = float(np.median(bar_drm_rms[bar_drm_rms > 1e-4])) if np.any(bar_drm_rms > 1e-4) else 0.0

        def _stem_pair_match(m_a: int, m_b: int) -> Tuple[bool, float]:
            # Require BOTH vocals and drums contours & energy to match when active
            scores: List[float] = []
            if med_voc > 1e-4 and (bar_voc_rms[m_a] >= 0.25 * med_voc or bar_voc_rms[m_b] >= 0.25 * med_voc):
                if voc_flat[m_a] != voc_flat[m_b]:
                    return False, 0.0
                if not (0.68 <= (float(bar_voc_rms[m_a]) + 1e-5) / (float(bar_voc_rms[m_b]) + 1e-5) <= 1.48):
                    return False, 0.0
                vc = 1.0 if (voc_flat[m_a] and voc_flat[m_b]) else float(voc_corr[m_a, m_b])
                if vc < 0.70:
                    return False, vc
                scores.append(vc)
            if med_drm > 1e-4 and (bar_drm_rms[m_a] >= 0.25 * med_drm or bar_drm_rms[m_b] >= 0.25 * med_drm):
                if drm_flat[m_a] != drm_flat[m_b]:
                    return False, 0.0
                if not (0.68 <= (float(bar_drm_rms[m_a]) + 1e-5) / (float(bar_drm_rms[m_b]) + 1e-5) <= 1.48):
                    return False, 0.0
                dc = 1.0 if (drm_flat[m_a] and drm_flat[m_b]) else float(drm_corr[m_a, m_b])
                if dc < 0.70:
                    return False, dc
                scores.append(dc)
            return True, (min(scores) if scores else 1.0)
    else:
        def _stem_pair_match(m_a: int, m_b: int) -> Tuple[bool, float]:
            return True, 1.0

    orig = out.copy()  # Read source motifs from immutable pre-pass snapshot (no transitive stamping!)
    roll_mask = _build_roll_mask(orig)
    gogo_set = {m for s_m, e_m in gogo_ranges for m in range(s_m, e_m + 1)}

    def _bar_has_roll_or_adj(m_idx: int) -> bool:
        s_t = max(0, m_idx * ticks_per_meas - 6)
        e_t = min(T, (m_idx + 1) * ticks_per_meas + 6)
        return bool(np.any(roll_mask[s_t:e_t]))

    def _bar_hits(m_idx: int) -> int:
        seg = orig[m_idx * ticks_per_meas : (m_idx + 1) * ticks_per_meas]
        return int(np.sum((seg >= TOK_DON) & (seg <= TOK_BIG_KA)))

    def _pair_flux_corr(m_a: int, m_b: int) -> float:
        if not has_flux:
            return 1.0
        if flux_flat[m_a] and flux_flat[m_b]:
            return 1.0
        if flux_flat[m_a] or flux_flat[m_b]:
            return 0.0
        return float(flux_corr[m_a, m_b])

    def _pair_timbre_metrics(m_a: int, m_b: int) -> Tuple[float, float]:
        if not has_timbre:
            return 1.0, 0.0
        t_diff = float(np.mean(np.abs(bar_bright[m_a] - bar_bright[m_b])))
        if bright_flat[m_a] and bright_flat[m_b]:
            t_c = 1.0
        elif bright_flat[m_a] or bright_flat[m_b]:
            t_c = 0.0
        else:
            t_c = float(timbre_corr[m_a, m_b])
        return t_c, t_diff

    def _copy_bar_from_orig(src_m: int, dst_m: int, copy_colors: bool) -> None:
        s_src = src_m * ticks_per_meas
        s_dst = dst_m * ticks_per_meas
        src_seg = orig[s_src : s_src + ticks_per_meas]
        if copy_colors:
            out[s_dst : s_dst + ticks_per_meas] = src_seg
            return
        dst_orig = orig[s_dst : s_dst + ticks_per_meas]
        dst_kb = ka_bias[s_dst : s_dst + ticks_per_meas]
        new_bar = np.full(ticks_per_meas, TOK_EMPTY, dtype=out.dtype)
        for off in range(ticks_per_meas):
            src_tk = int(src_seg[off])
            if not _is_hit(src_tk):
                new_bar[off] = src_tk
                continue
            dst_tk = int(dst_orig[off])
            if _is_hit(dst_tk):
                col = _color_of(dst_tk)
            elif abs(float(dst_kb[off])) > 0.04:
                col = 1 if float(dst_kb[off]) > 0.0 else 0
            else:
                col = _color_of(src_tk)
            new_bar[off] = _with_color(src_tk, col)
        out[s_dst : s_dst + ticks_per_meas] = new_bar

    # 1. Cross-phrase 4-bar & chorus symmetry: anchor bars 0..2, keep bar 3 as turnaround
    #    Skip late outro bars so endings develop organically instead of repeating verbatim.
    last_gg_end = max((e for _, e in gogo_ranges), default=-1)
    outro_start_m = max(int(0.78 * num_measures), last_gg_end + 1 if last_gg_end >= 0 else 0)
    safe_end_m = min(num_measures - 4, outro_start_m) if num_measures >= 24 else (num_measures - 4)
    for m in range(4, safe_end_m, 4):
        if any(_bar_has_roll_or_adj(m + k) or _measure_has_triplets(orig, m + k, ticks_per_meas) for k in range(3)):
            continue
        cur_gogo = tuple((m + k) in gogo_set for k in range(3))
        is_gogo_phrase = any(cur_gogo)
        # In Creative mode, skip cross-phrase verse copying while preserving Go-Go chorus hooks
        if (not is_gogo_phrase) and c_prof.verse_symmetry_mode == "off":
            continue
        cur_rms = float(np.mean(bar_rms[m : m + 3]))
        if cur_rms < 1e-4:
            continue

        best_r = -1
        best_score = -1.0
        best_full_color = False
        for r in range(0, m - 3, 4):
            # Avoid stamping consecutive identical 4-bar verse blocks in the second half of the song
            if r >= m - 4 and m >= (num_measures // 2) and not any(cur_gogo):
                continue
            # Require matching Go-Go state across bars 0..2 so chorus lift is never diluted
            if tuple((r + k) in gogo_set for k in range(3)) != cur_gogo:
                continue
            s_vals = [float(sim[m + k, r + k]) for k in range(3)]
            mean_s = sum(s_vals) / 3.0
            min_s = min(s_vals)
            if mean_s < 0.92 or min_s < 0.88:
                continue
            if any(_bar_has_roll_or_adj(r + k) or _measure_has_triplets(orig, r + k, ticks_per_meas) for k in range(3)):
                continue
            ref_rms = float(np.mean(bar_rms[r : r + 3]))
            if ref_rms < 1e-4 or not (0.80 <= (cur_rms / ref_rms) <= 1.25):
                continue
            ref_hits = sum(_bar_hits(r + k) for k in range(3))
            cur_hits = sum(_bar_hits(m + k) for k in range(3))
            if ref_hits < 4 or cur_hits < 3:
                continue

            # Verify matching onset-flux rhythmic contour
            f_vals = [_pair_flux_corr(m + k, r + k) for k in range(3)]
            mean_f = sum(f_vals) / 3.0
            min_f = min(f_vals)
            if has_flux and (mean_f < 0.65 or min_f < 0.50):
                continue

            # Verify matching high-vs-low timbre contour & level
            t_pairs = [_pair_timbre_metrics(m + k, r + k) for k in range(3)]
            t_corrs = [p[0] for p in t_pairs]
            t_diffs = [p[1] for p in t_pairs]
            mean_tc = sum(t_corrs) / 3.0
            min_tc = min(t_corrs)
            max_td = max(t_diffs)
            if has_timbre and (mean_tc < 0.60 or min_tc < 0.45 or max_td > 0.65 * bright_scale):
                continue

            stem_pairs = [_stem_pair_match(m + k, r + k) for k in range(3)]
            if not all(ok for ok, _ in stem_pairs):
                continue
            min_stem_c = min(sc for _, sc in stem_pairs)

            score = mean_s + 0.10 * mean_f + 0.10 * mean_tc + 0.12 * min_stem_c
            if score > best_score:
                best_score = score
                best_r = r
                best_full_color = (
                    mean_s >= 0.95
                    and min_s >= 0.92
                    and (not has_flux or (mean_f >= 0.78 and min_f >= 0.68))
                    and (not has_timbre or (mean_tc >= 0.75 and max_td <= 0.35 * bright_scale))
                    and (not has_stems or min_stem_c >= 0.84)
                )

        if best_r >= 0:
            # In Balanced mode, keep chorus hooks full-color while copying rhythm skeleton only in non-Go-Go verses
            use_full_color = best_full_color if (is_gogo_phrase or c_prof.verse_symmetry_mode == "tight") else False
            for k in range(3):
                _copy_bar_from_orig(best_r + k, m + k, copy_colors=use_full_color)

    # 2. Intra-phrase A-A-A-B lock when audio bars 0, 1, 2 are genuinely near-identical (leave bar 3 as B turnaround)
    for m in range(0, safe_end_m, 4):
        if any(_bar_has_roll_or_adj(m + k) or _measure_has_triplets(orig, m + k, ticks_per_meas) for k in range(3)):
            continue
        if len({(m + k) in gogo_set for k in range(3)}) != 1:
            continue
        is_gogo_intra = (m in gogo_set)
        if (not is_gogo_intra) and (not c_prof.allow_intra_verse_aaa):
            continue
        s1 = float(sim[m + 1, m])
        s2 = float(sim[m + 2, m])
        min_intra_sim = 0.94 if (is_gogo_intra or c_prof.verse_symmetry_mode == "tight") else 0.955
        if min(s1, s2) < min_intra_sim:
            continue
        if _bar_hits(m) < 2 or _bar_hits(m + 1) < 2 or _bar_hits(m + 2) < 2:
            continue
        f1, f2 = _pair_flux_corr(m + 1, m), _pair_flux_corr(m + 2, m)
        if has_flux and min(f1, f2) < 0.65:
            continue
        tc1, td1 = _pair_timbre_metrics(m + 1, m)
        tc2, td2 = _pair_timbre_metrics(m + 2, m)
        if has_timbre and (min(tc1, tc2) < 0.60 or max(td1, td2) > 0.55 * bright_scale):
            continue
        ok_st1, sc_st1 = _stem_pair_match(m + 1, m)
        ok_st2, sc_st2 = _stem_pair_match(m + 2, m)
        if not (ok_st1 and ok_st2):
            continue
        # In Balanced/Creative Oni Go-Go, require very tight vocal+drum similarity before verbatim 3-bar cloning
        min_stem_intra = 0.84 if (has_stems and diff_name in ("Oni", "Edit") and c_prof.name != "Safe") else 0.78
        full_intra = (
            (is_gogo_intra or c_prof.verse_symmetry_mode == "tight")
            and min(s1, s2) >= 0.96
            and (not has_flux or min(f1, f2) >= 0.78)
            and (not has_timbre or (min(tc1, tc2) >= 0.75 and max(td1, td2) <= 0.35 * bright_scale))
            and (not has_stems or min(sc_st1, sc_st2) >= min_stem_intra)
        )
        _copy_bar_from_orig(m, m + 1, copy_colors=full_intra)
        _copy_bar_from_orig(m, m + 2, copy_colors=full_intra)


def _group_ping_pong_chains(
    out: np.ndarray,
    diff_name: str,
    alt_cap: int,
    ticks_per_meas: int = 48,
    low_t: Optional[np.ndarray] = None,
    high_t: Optional[np.ndarray] = None,
) -> None:
    """Break long D-K-D-K-D-K alternating chains with minimum audio-aligned flips.

    Uses exact Viterbi DP over each alternating span (> alt_cap) to maximize agreement with
    both the Transformer's original Don/Ka predictions and local audio brightness
    (`high_t - low_t`) while enforcing ergonomic alternating (`<= 3` Easy/Normal/Hard,
    `<= 4` Oni/Edit) and same-color (`<= 3`) limits. Preserves Beat-1 anchor colors,
    Big Notes, Oni 16th compounds, and Hard single-color 16th clusters.
    """
    T = len(out)
    has_audio = (
        low_t is not None
        and high_t is not None
        and len(low_t) >= T
        and len(high_t) >= T
        and float(np.max(np.abs(high_t[:T] - low_t[:T]))) >= 1e-4
    )

    clusters_final = _find_16th_clusters(out) if diff_name in ("Hard", "Oni", "Edit") else []
    hard_cluster_map: Dict[int, List[int]] = {}
    oni_cluster_ticks: set[int] = set()
    if diff_name == "Hard":
        for cl in clusters_final:
            for t in cl:
                hard_cluster_map[t] = cl
    elif diff_name in ("Oni", "Edit"):
        oni_cluster_ticks = {t for cl in clusters_final for t in cl}

    hit_idx = np.where((out >= TOK_DON) & (out <= TOK_BIG_KA))[0]
    if len(hit_idx) <= alt_cap:
        return

    # Find contiguous alternating spans where consecutive hits are within <= 13 ticks (<= 1.05 beats)
    spans: List[Tuple[int, int]] = []
    start_k = 0
    for k in range(1, len(hit_idx)):
        tp = int(hit_idx[k - 1])
        tc = int(hit_idx[k])
        if (tc - tp) <= 13 and _color_of(int(out[tc])) != _color_of(int(out[tp])):
            continue
        if (k - start_k) > alt_cap:
            spans.append((start_k, k - 1))
        start_k = k
    if (len(hit_idx) - start_k) > alt_cap:
        spans.append((start_k, len(hit_idx) - 1))

    max_alt_dp = max(2, min(alt_cap, 4 if diff_name in ("Oni", "Edit") else 3))
    max_same_dp = 3

    for s_k, e_k in spans:
        span_ticks = [int(hit_idx[k_pos]) for k_pos in range(s_k, e_k + 1)]
        L = len(span_ticks)
        orig_cols = [_color_of(int(out[t])) for t in span_ticks]
        locked = [t in oni_cluster_ticks for t in span_ticks]

        def _note_score(i_pos: int, col: int) -> float:
            t_cur = span_ticks[i_pos]
            orig_w = 1.0
            if (t_cur % ticks_per_meas) == 0:
                orig_w += 0.35  # Preserve Transformer's Beat-1 color (Don or Ka)
            if diff_name == "Hard" and t_cur in hard_cluster_map:
                orig_w += 0.50
            if out[t_cur] in (TOK_BIG_DON, TOK_BIG_KA):
                orig_w += 0.80
            sc = orig_w if col == orig_cols[i_pos] else 0.0
            if has_audio and high_t is not None and low_t is not None:
                br = float(np.clip(float(high_t[t_cur] - low_t[t_cur]), -0.8, 0.8))
                sc += 1.2 * ((1.0 if col == 1 else -1.0) * br)
            return sc

        # DP state: (col, alt_len, same_len) -> best score
        dp_cur: Dict[Tuple[int, int, int], float] = {}
        backptrs: List[Dict[Tuple[int, int, int], Tuple[int, int, int]]] = []
        allowed0 = (orig_cols[0],) if locked[0] else (0, 1)
        for c0 in allowed0:
            dp_cur[(c0, 1, 1)] = _note_score(0, c0)

        for i_pos in range(1, L):
            dp_nxt: Dict[Tuple[int, int, int], float] = {}
            bp_cur: Dict[Tuple[int, int, int], Tuple[int, int, int]] = {}
            is_lck = locked[i_pos]
            allowed_c = (orig_cols[i_pos],) if is_lck else (0, 1)
            scores_c = {c: _note_score(i_pos, c) for c in allowed_c}
            for state, prev_sc in dp_cur.items():
                pc, p_alt, p_same = state
                for c in allowed_c:
                    if c == pc:
                        n_same = p_same + 1
                        if not is_lck and n_same > max_same_dp:
                            continue
                        n_same_c = min(n_same, max_same_dp)
                        n_alt_c = 1
                        tie_pen = -0.05 if n_same_c >= 3 else 0.0
                    else:
                        n_alt = p_alt + 1
                        if not is_lck and n_alt > max_alt_dp:
                            continue
                        n_alt_c = min(n_alt, max_alt_dp)
                        n_same_c = 1
                        tie_pen = 0.0
                    nxt_state = (c, n_alt_c, n_same_c)
                    cand_sc = prev_sc + scores_c[c] + tie_pen
                    if nxt_state not in dp_nxt or cand_sc > dp_nxt[nxt_state]:
                        dp_nxt[nxt_state] = cand_sc
                        bp_cur[nxt_state] = state
            backptrs.append(bp_cur)
            dp_cur = dp_nxt

        if not dp_cur:
            continue
        best_state = max(dp_cur.items(), key=lambda kv: kv[1])[0]
        chosen_cols = [0] * L
        cur_st = best_state
        for i_pos in range(L - 1, 0, -1):
            chosen_cols[i_pos] = cur_st[0]
            cur_st = backptrs[i_pos - 1][cur_st]
        chosen_cols[0] = cur_st[0]

        touched_clusters: set[int] = set()
        for i_pos, t_cur in enumerate(span_ticks):
            if locked[i_pos]:
                continue
            target_col = chosen_cols[i_pos]
            if target_col == orig_cols[i_pos]:
                continue
            if diff_name == "Hard" and t_cur in hard_cluster_map:
                cl = hard_cluster_map[t_cur]
                if cl[0] not in touched_clusters:
                    touched_clusters.add(cl[0])
                    for ct in cl:
                        out[ct] = _with_color(int(out[ct]), target_col)
            else:
                out[t_cur] = _with_color(int(out[t_cur]), target_col)

    # Final verification pass: guarantee strict <= alt_cap even across phase/cluster boundaries
    hit_idx = np.where((out >= TOK_DON) & (out <= TOK_BIG_KA))[0]
    cur_alt = 1
    for k in range(1, len(hit_idx)):
        tp, tc = int(hit_idx[k - 1]), int(hit_idx[k])
        cp, cc = _color_of(int(out[tp])), _color_of(int(out[tc]))
        if cc != cp and (tc - tp) <= 13:
            cur_alt += 1
            if cur_alt > alt_cap:
                # Choose the more audio-compatible flip between tc->cp and tp->cc when safe
                flip_prev = False
                if (
                    has_audio
                    and high_t is not None
                    and low_t is not None
                    and (tp % ticks_per_meas) != 0
                    and tp not in oni_cluster_ticks
                    and (diff_name != "Hard" or tp not in hard_cluster_map)
                    and out[tp] not in (TOK_BIG_DON, TOK_BIG_KA)
                ):
                    gain_flip_tc = (1.0 if cp == 1 else -1.0) * float(high_t[tc] - low_t[tc])
                    gain_flip_tp = (1.0 if cc == 1 else -1.0) * float(high_t[tp] - low_t[tp])
                    if (tc % ticks_per_meas) == 0 or gain_flip_tp > gain_flip_tc + 0.05:
                        flip_prev = True
                if flip_prev:
                    out[tp] = _with_color(int(out[tp]), cc)
                elif diff_name == "Hard" and tc in hard_cluster_map:
                    for ct in hard_cluster_map[tc]:
                        out[ct] = _with_color(int(out[ct]), cp)
                else:
                    out[tc] = _with_color(int(out[tc]), cp)
                cur_alt = 1
        else:
            cur_alt = 1


def _is_protected_breath_slot(
    arr: np.ndarray,
    ti: int,
    bar_rms: np.ndarray,
    med_bar_rms: float,
    flux: np.ndarray,
    med_flux: float,
    ticks_per_meas: int = 48,
) -> bool:
    """Return True if tick `ti` sits in an intentional vocal/melody breath or quiet recovery rest."""
    T = len(arr)
    m_i = ti // ticks_per_meas
    off = ti % ticks_per_meas
    if m_i >= len(bar_rms):
        return True
    # 1. Quiet vocal/melody dip bar
    if med_bar_rms > 1e-4 and float(bar_rms[m_i]) < 0.42 * med_bar_rms:
        return True
    # 2. Weak local onset flux (no clear musical attack here)
    if med_flux > 1e-4 and ti < len(flux) and float(flux[ti]) < 0.45 * med_flux:
        return True
    s_t = m_i * ticks_per_meas
    e_t = min(T, s_t + ticks_per_meas)
    bar_seg = arr[s_t:e_t]
    # 3. Intentional completely empty recovery bar (e.g. post-chorus breather)
    if not np.any(bar_seg != TOK_EMPTY):
        return True
    # 4. Phrase-end breathing cadence: bar 4 (m % 4 == 3) has hits in beats 1-2 and empty beats 3-4
    if (m_i % 4 == 3) and off >= 24:
        first_half_hits = int(np.sum((bar_seg[:24] >= TOK_DON) & (bar_seg[:24] <= TOK_BIG_KA)))
        second_half_any = bool(np.any(bar_seg[24:] != TOK_EMPTY))
        if first_half_hits >= 2 and not second_half_any:
            return True
    return False


def _dechain_hard_16th_clusters(
    out: np.ndarray,
    ticks_per_meas: int = 48,
    bpm: float = 140.0,
) -> int:
    """Break Oni-style back-to-back 16th-note clusters on Hard (e.g. Beat-4 1110 | Beat-1 1110).

    Requires >= 1.0-beat (12-tick) inter-cluster IOI (< 180 BPM) or >= 1.5-beat (18-tick) IOI
    (>= 180 BPM), preserving Beat-1 anchors, Big Notes, and any closing finale 16th pickup.
    Returns number of clusters simplified.
    """
    T = len(out)
    if T == 0:
        return 0
    clusters = _find_16th_clusters(out)
    if len(clusters) < 2:
        return 0

    roll_mask = _build_roll_mask(out)
    hit_idx = np.where((out >= TOK_DON) & (out <= TOK_BIG_KA))[0]
    last_h = int(hit_idx[-1]) if len(hit_idx) > 0 else -1
    min_cluster_ioi = 18 if bpm >= 180.0 else 12

    def _is_finale_pickup(cl: List[int]) -> bool:
        return (
            last_h >= 0
            and out[last_h] in (TOK_BIG_DON, TOK_BIG_KA)
            and cl[-1] == last_h - 6
        )

    def _simplify_cluster(cl: List[int]) -> bool:
        # Keep the strongest on-beat anchor (quarter beat preferred, else start of cluster) and Big Notes / finale
        anchor = next((t for t in cl if (t % 12) == 0), cl[0])
        changed = False
        for t in cl:
            if t == anchor or t == last_h or out[t] in (TOK_BIG_DON, TOK_BIG_KA):
                continue
            out[t] = TOK_EMPTY
            changed = True
        return changed

    simplified = 0
    kept_prev: List[int] = clusters[0]
    run_len = 1
    for cl in clusters[1:]:
        gap = cl[0] - kept_prev[-1]
        has_roll = bool(np.any(roll_mask[kept_prev[-1] + 1 : cl[0]])) if cl[0] > kept_prev[-1] + 1 else False
        # At < 180 BPM, allow up to 3x consecutive-beat triplets (gap >= 6, e.g. 1110 2220 1110);
        # simplify if gap < 6, >= 180 BPM with gap < 18, or a 4th+ consecutive tight cluster.
        too_close = (not has_roll) and (
            (bpm >= 180.0 and gap < min_cluster_ioi)
            or (bpm < 180.0 and (gap < 6 or (gap < min_cluster_ioi and run_len >= 3)))
        )
        if too_close:
            # Prefer preserving a closing finale pickup or a Beat-1 cluster over a trailing Beat-4 pickup
            keep_cur = _is_finale_pickup(cl) or (
                (cl[0] % ticks_per_meas) == 0
                and (kept_prev[0] % ticks_per_meas) != 0
                and not _is_finale_pickup(kept_prev)
            )
            if keep_cur:
                if _simplify_cluster(kept_prev):
                    simplified += 1
                kept_prev = cl
                run_len = 1
            else:
                if _simplify_cluster(cl):
                    simplified += 1
        else:
            if not has_roll and gap < min_cluster_ioi:
                run_len += 1
            else:
                run_len = 1
            kept_prev = cl

    return simplified


def _enrich_hard_16th_combos(
    out: np.ndarray,
    num_measures: int,
    gogo_ranges: List[Tuple[int, int]],
    flux: np.ndarray,
    low_t: np.ndarray,
    high_t: np.ndarray,
    ticks_per_meas: int = 48,
    oni_cluster_count: Optional[int] = None,
    bpm: float = 140.0,
    allow_mixed: bool = False,
    stems: Optional[StemSignals] = None,
) -> int:
    """Scale Hard multi-note 16th-note combos (1110 / 2220 / paired 1110 2220) proportionally to song length & energy.

    Maintains 100% single-color Hard 16th discipline, strict len <= 3 cap, >= 0.5-beat (>= 1.0-beat
    at >= 180 BPM) landing/release around injected clusters, and forbids back-to-back barline
    chains (1110 | 1110). Returns number of clusters added.
    """
    T = len(out)
    if num_measures < 24 or T < num_measures * ticks_per_meas:
        return 0

    high_bpm = bpm >= 180.0
    min_cluster_gap = 18 if high_bpm else 12
    roll_mask = _build_roll_mask(out)
    gogo_set = {m for s_m, e_m in gogo_ranges for m in range(s_m, e_m + 1)}
    eff_flux = stems.mus_flux if stems is not None else flux
    ka_bias = stems.ka_bias if stems is not None else (high_t - low_t)

    active_bars: List[int] = []
    bar_hit_cnts: Dict[int, int] = {}
    for m in range(num_measures - 2):  # Leave final 2 bars for finale cadence
        if _measure_has_triplets(out, m, ticks_per_meas):
            continue
        s_t = m * ticks_per_meas
        e_t = s_t + ticks_per_meas
        seg = out[s_t:e_t]
        h_c = int(np.sum((seg >= TOK_DON) & (seg <= TOK_BIG_KA)))
        bar_hit_cnts[m] = h_c
        if h_c > 0 and not np.any(roll_mask[s_t:e_t]):
            active_bars.append(m)

    n_active = len(active_bars)
    if n_active < 16:
        return 0

    existing_clusters = _find_16th_clusters(out)
    cur_c = len(existing_clusters)

    gogo_active = sum(1 for m in active_bars if m in gogo_set)
    gogo_frac = gogo_active / float(max(1, n_active))
    pos_flux = eff_flux[eff_flux > 1e-4] if len(eff_flux) > 0 else np.empty(0, dtype=np.float32)
    flux_q75 = float(np.percentile(eff_flux, 75)) if len(eff_flux) > 0 else 0.5
    flux_ref = float(np.percentile(pos_flux, 75)) if len(pos_flux) > 0 else 0.0
    energy_factor = float(np.clip((flux_q75 - 0.25) / 0.65, 0.0, 1.0))

    # Scale target proportionally: ~20%-30% of active bars (and ~25%-35% of Oni when Oni is dense)
    target_ratio = 0.21 + 0.07 * energy_factor + 0.05 * min(1.0, gogo_frac / 0.30)
    min_trigger = max(10, int(round(0.18 * n_active)))
    goal_c = max(14, int(round(target_ratio * n_active)))
    if oni_cluster_count is not None and oni_cluster_count >= 32:
        oni_floor = int(round(0.26 * oni_cluster_count))
        oni_cap = max(goal_c, int(round(0.35 * n_active)))
        min_trigger = max(min_trigger, min(oni_floor, oni_cap))
        goal_c = max(goal_c, min(int(round(0.30 * oni_cluster_count)), oni_cap))

    if cur_c >= min_trigger:
        return 0

    cluster_bars: set[int] = {cl[0] // ticks_per_meas for cl in existing_clusters}
    cluster_ticks: set[int] = {t for cl in existing_clusters for t in cl}
    added = 0

    def _can_place_3note(t0: int) -> bool:
        if t0 < 3 or t0 + 9 >= T:
            return False
        if np.any(roll_mask[max(0, t0 - 6) : min(T, t0 + 12)]):
            return False
        # Protect Big Notes and their >=0.5b post-clearance
        big_hi = min(T, t0 + (13 if high_bpm else 10))
        if np.any((out[max(0, t0 - 6) : big_hi] == TOK_BIG_DON) | (out[max(0, t0 - 6) : big_hi] == TOK_BIG_KA)):
            return False
        # Must not merge into a preceding 16th note (strict len == 3)
        if _is_hit(int(out[t0 - 3])):
            return False
        # Avoid colliding with an existing 16th cluster in the same beat
        if _is_hit(int(out[t0 + 3])) or _is_hit(int(out[t0 + 9])):
            return False
        # Never allow tick 45 to slam into next measure's Beat 1 (t0 + 6 == 42 -> tick 45 empty -> 6 ticks to 48)
        off = t0 % ticks_per_meas
        if off > 36:
            return False
        # Prevent Oni-style back-to-back 16th clusters across barlines or beats (e.g. 1110 | 1110)
        pad_lo = max(0, t0 - min_cluster_gap + 1)
        pad_hi = min(T, t0 + 6 + min_cluster_gap)
        if any(ct in cluster_ticks for ct in range(pad_lo, pad_hi)):
            return False
        # At >= 180 BPM, require >= 1.0-beat (12-tick) release after Beat-4 clusters (never slam into Beat 1)
        if high_bpm and off == 36 and (t0 + 12 < T) and _is_hit(int(out[t0 + 12])):
            return False
        return True

    def _has_subdivision_flux(t0: int) -> bool:
        if flux_ref <= 0.05:
            return True
        f0 = float(eff_flux[t0])
        f3 = float(eff_flux[t0 + 3])
        f6 = float(eff_flux[t0 + 6])
        if (t0 % 6) == 0:
            # Middle tick t0+3 is a true 16th-only subdivision — require genuine transient energy there
            return f3 >= 0.22 * flux_ref and (f3 + f6) >= 0.34 * flux_ref
        # Off-8th start (t0 % 6 == 3): t0 and t0+6 are both 16th-only ticks
        return min(f0, f6) >= 0.18 * flux_ref and max(f0, f6) >= 0.24 * flux_ref

    def _has_bridge_context(t0: int) -> bool:
        # Require a lead-in hit within [t0-12, t0-6] or (at <180 BPM) a landing hit at t0+12
        lo_br = max(0, t0 - 12)
        hi_br = max(0, t0 - 5)
        if any(_is_hit(int(out[k])) for k in range(lo_br, hi_br)):
            return True
        if not high_bpm and t0 + 12 < T and _is_hit(int(out[t0 + 12])):
            return True
        return False

    def _ensure_leadin_bridge(t0: int, first_col: int) -> None:
        if t0 < 12:
            return
        if any(_is_hit(int(out[k])) for k in range(t0 - 12, t0 - 5)):
            return
        # Prefer quarter-note anchor at t0-12, else 8th-note lead-in at t0-6
        for t_br in (t0 - 12, t0 - 6):
            if t_br < 0 or t_br in cluster_ticks:
                continue
            if np.any(roll_mask[max(0, t_br - 3) : min(T, t_br + 4)]):
                continue
            if any(_is_hit(int(out[k])) for k in range(max(0, t_br - 5), min(T, t_br + 6))):
                continue
            if np.any((out[max(0, t_br - 6) : min(T, t_br + 7)] == TOK_BIG_DON) | (out[max(0, t_br - 6) : min(T, t_br + 7)] == TOK_BIG_KA)):
                continue
            out[t_br] = TOK_KA if first_col == 0 else TOK_DON
            return

    def _place_3note(t0: int, col: int, pattern: Optional[Tuple[int, int, int]] = None) -> None:
        cols = pattern if pattern is not None else (col, col, col)
        out[t0] = TOK_DON if cols[0] == 0 else TOK_KA
        out[t0 + 3] = TOK_DON if cols[1] == 0 else TOK_KA
        out[t0 + 6] = TOK_DON if cols[2] == 0 else TOK_KA
        out[t0 + 9] = TOK_EMPTY  # Crisp 16th rest after the 3-note burst
        cluster_ticks.update((t0, t0 + 3, t0 + 6))
        if high_bpm:
            # Keep lead-in entry bridge intact; open >= 1.0-beat (12-tick) release after injected high-BPM 16th combos
            rel_t = t0 + 12
            if rel_t < T and (rel_t % ticks_per_meas) != 0 and out[rel_t] in (TOK_DON, TOK_KA) and rel_t not in cluster_ticks:
                out[rel_t] = TOK_EMPTY
        elif (t0 % ticks_per_meas) == 36:
            # Beat-4 pickup at < 180 BPM: keep Beat-1 landing crisp by clearing Beat 1.5 off-beat if regular
            rel_off = t0 + 18
            if rel_off < T and out[rel_off] in (TOK_DON, TOK_KA) and rel_off not in cluster_ticks:
                out[rel_off] = TOK_EMPTY
        _ensure_leadin_bridge(t0, cols[0])

    # Priority 1: Audio-peaked paired call-and-response ((0, 24) or (12, 36)) on active Go-Go bars
    paired_goal = cur_c + max(0, int(round(0.24 * (goal_c - cur_c))))
    paired_cands: List[Tuple[float, int, int, int]] = []
    for m in active_bars:
        if m not in gogo_set or m in cluster_bars or bar_hit_cnts.get(m, 0) < 4:
            continue
        b = m * ticks_per_meas
        pair_opts = ((0, 24), (12, 36)) if not high_bpm else ((0, 24),)
        best_p: Optional[Tuple[float, int, int]] = None
        for p1, p2 in pair_opts:
            if _can_place_3note(b + p1) and _can_place_3note(b + p2) and _has_subdivision_flux(b + p1) and _has_subdivision_flux(b + p2):
                sc = float(
                    eff_flux[b + p1 + 3] + eff_flux[b + p1 + 6] + 0.4 * eff_flux[b + p1]
                    + eff_flux[b + p2 + 3] + eff_flux[b + p2 + 6] + 0.4 * eff_flux[b + p2]
                )
                if bar_hit_cnts[m] >= 6:
                    sc += 0.25
                if best_p is None or sc > best_p[0]:
                    best_p = (sc, p1, p2)
        if best_p is not None:
            paired_cands.append((best_p[0], m, best_p[1], best_p[2]))
    paired_cands.sort(reverse=True)
    paired_bars_used: set[int] = set()
    for _, m, p1, p2 in paired_cands:
        if cur_c + 2 > paired_goal or cur_c + 2 > goal_c:
            break
        # Space paired call-and-response bars at >= 180 BPM; at < 180 BPM allow 3x triplet phrasing across barlines
        if high_bpm and ((m - 1) in paired_bars_used or (m + 1) in paired_bars_used):
            continue
        b = m * ticks_per_meas
        t_a, t_b = b + p1, b + p2
        if not (_can_place_3note(t_a) and _can_place_3note(t_b)):
            continue
        # Choose colors from existing anchor hits and stem-aware ka_bias
        c1_anchor = (
            _color_of(int(out[t_a]))
            if _is_hit(int(out[t_a]))
            else (_color_of(int(out[t_a + 6])) if _is_hit(int(out[t_a + 6])) else None)
        )
        c3_anchor = (
            _color_of(int(out[t_b]))
            if _is_hit(int(out[t_b]))
            else (_color_of(int(out[t_b + 6])) if _is_hit(int(out[t_b + 6])) else None)
        )
        br1 = float(np.mean(ka_bias[t_a : min(T, t_a + 9)])) if t_a < len(ka_bias) else 0.0
        br3 = float(np.mean(ka_bias[t_b : min(T, t_b + 9)])) if t_b < len(ka_bias) else 0.0

        if c1_anchor is not None and c3_anchor is not None:
            col1, col3 = c1_anchor, c3_anchor
            if col1 == col3:
                if col1 == 0 and br3 > 0.08 and br3 > br1 + 0.08:
                    col3 = 1
                elif col1 == 1 and br3 < -0.08 and br3 < br1 - 0.08:
                    col3 = 0
        elif c1_anchor is not None:
            col1 = c1_anchor
            col3 = (1 if br3 > 0.0 else 0) if abs(br3) > 0.03 else (1 - col1)
        elif c3_anchor is not None:
            col3 = c3_anchor
            col1 = (1 if br1 > 0.0 else 0) if abs(br1) > 0.03 else (1 - col3)
        else:
            if abs(br1) > 0.03 or abs(br3) > 0.03:
                col1 = 1 if br1 > 0.0 else 0
                col3 = 1 if br3 > 0.0 else 0
            else:
                col1, col3 = 0, 1

        if allow_mixed and len(paired_bars_used) % 3 == 1:
            opts1 = ((col1, col1, 1 - col1), (col1, 1 - col1, col1), (col1, col1, col1))
            opts3 = ((col3, col3, 1 - col3), (col3, 1 - col3, col3), (col3, col3, col3))
            pat1 = _choose_stem_aligned_pattern(opts1, (t_a, t_a + 3, t_a + 6), ka_bias, len(paired_bars_used))
            pat3 = _choose_stem_aligned_pattern(opts3, (t_b, t_b + 3, t_b + 6), ka_bias, len(paired_bars_used) + 1)
            _place_3note(t_a, col1, pattern=pat1)
            if t_a + 18 < T and _is_hit(int(out[t_a + 12])) and out[t_a + 18] in (TOK_DON, TOK_KA):
                out[t_a + 18] = TOK_EMPTY
            _place_3note(t_b, col3, pattern=pat3)
        else:
            _place_3note(t_a, col1)
            if t_a + 18 < T and _is_hit(int(out[t_a + 12])) and out[t_a + 18] in (TOK_DON, TOK_KA):
                out[t_a + 18] = TOK_EMPTY
            _place_3note(t_b, col3)
        if p2 == 24 and (high_bpm or _is_hit(int(out[b + 36]))) and out[b + 42] in (TOK_DON, TOK_KA):
            out[b + 42] = TOK_EMPTY
        paired_bars_used.add(m)
        cluster_bars.add(m)
        cur_c += 2
        added += 2

    # Priority 2: Single 3-note combos placed at ANY audio-peaked beat or off-beat across the bar
    single_cands: List[Tuple[float, int, int]] = []
    for m in active_bars:
        if m in cluster_bars:
            continue
        in_gg = m in gogo_set
        is_turn4 = (m % 4 == 3)
        is_turn2 = (m % 4 == 1)
        if not (in_gg or is_turn4 or is_turn2):
            continue
        b = m * ticks_per_meas
        h_c = bar_hit_cnts.get(m, 0)
        if h_c < 3:
            continue
        offs_base_h = (24, 0, 12, 36, 6, 18, 30) if not high_bpm else (24, 0, 12, 6, 18, 30)
        rot_h = m % len(offs_base_h)
        offs = offs_base_h[rot_h:] + offs_base_h[:rot_h]
        best_off = -1
        best_sc = -1e9
        for off in offs:
            t0 = b + off
            if not (_can_place_3note(t0) and _has_subdivision_flux(t0) and _has_bridge_context(t0)):
                continue
            anchor_bonus = 0.25 if _is_hit(int(out[t0])) else 0.0
            f_sc = 0.45 * float(eff_flux[t0]) + 1.15 * float(eff_flux[t0 + 3] + eff_flux[t0 + 6])
            prio = (0.40 if in_gg else 0.0) + (0.28 if is_turn4 else (0.12 if is_turn2 else 0.0))
            flat_bonus = 0.15 if h_c >= 6 else 0.0
            sc = prio + anchor_bonus + flat_bonus + f_sc
            if sc > best_sc + 1e-4:
                best_sc = sc
                best_off = off
        if best_off >= 0:
            single_cands.append((best_sc, m, best_off))

    single_cands.sort(reverse=True)
    for _, m, off in single_cands:
        if cur_c >= goal_c:
            break
        t0 = m * ticks_per_meas + off
        if not _can_place_3note(t0):
            continue
        if _is_hit(int(out[t0])):
            col = _color_of(int(out[t0]))
        elif _is_hit(int(out[t0 + 6])):
            col = _color_of(int(out[t0 + 6]))
        else:
            br = float(np.mean(ka_bias[t0 : min(T, t0 + 9)])) if t0 < len(ka_bias) else 0.0
            if abs(br) > 0.03:
                col = 1 if br > 0.0 else 0
            else:
                prev_hits = [k for k in range(max(0, t0 - 18), t0) if _is_hit(int(out[k]))]
                if prev_hits:
                    col = 1 - _color_of(int(out[prev_hits[-1]]))
                else:
                    col = 0
        if allow_mixed and ((m in gogo_set or (m % 4 == 3)) and (added % 3 == 1)):
            mix_opts = ((0, 0, 1), (1, 1, 0), (0, 1, 0)) if col == 0 else ((1, 1, 0), (0, 0, 1), (1, 0, 1))
            mix_pat = _choose_stem_aligned_pattern(mix_opts, (t0, t0 + 3, t0 + 6), ka_bias, m + added)
            _place_3note(t0, col, pattern=mix_pat)
        else:
            _place_3note(t0, col)
        # On Beat-3 combos inside dense bars, clear tick 42 only if Beat 4 (tick 36) still bridges the phrase
        if off == 24 and bar_hit_cnts.get(m, 0) >= (6 if high_bpm else 7) and _is_hit(int(out[m * ticks_per_meas + 36])) and out[m * ticks_per_meas + 42] in (TOK_DON, TOK_KA):
            out[m * ticks_per_meas + 42] = TOK_EMPTY
        cluster_bars.add(m)
        cur_c += 1
        added += 1

    # Re-enforce len <= 3 across all Hard 16th clusters (and single-color when allow_mixed=False)
    for cl in _find_16th_clusters(out):
        if len(cl) >= 4:
            for drop_pos in range(3, len(cl), 4):
                out[cl[drop_pos]] = TOK_EMPTY
            cl = cl[:3]
        if not allow_mixed:
            col = _resolve_hard_cluster_color(out, cl, low_t, high_t)
            for t in cl:
                out[t] = _with_color(int(out[t]), col)

    return added


def _enforce_hard_continuous_chain_cap(
    out: np.ndarray,
    num_measures: int,
    gogo_ranges: List[Tuple[int, int]],
    flux: np.ndarray,
    rms_t: np.ndarray,
    ticks_per_meas: int = 48,
    bpm: float = 140.0,
) -> None:
    """Enforce BPM-aware Hard stamina & phrase breathing caps without harming Beat 1, Big Notes, or 16th clusters.

    1. De-chains Oni-style back-to-back 16th clusters across barlines/beats (e.g. 1110 | 1110).
    2. Caps uninterrupted <= 0.5-beat (gap <= 6 ticks) 8th/16th chains on Hard:
         - < 180 BPM: <= 10 non-Go-Go, <= 14 Go-Go
         - >= 180 BPM: <= 8 non-Go-Go, <= 12 Go-Go
       Drops the weakest off-beat 8th note (never Beat 1, finale, Big Notes, or inside a 16th cluster)
       to open a clean >= 1.0-beat (12-tick) breath gap.
    3. Guarantees realistic Namco Hard phrase breathing (>= 1.5-beat / 18-tick rest every <= 32 notes
       at >= 180 BPM, <= 36 notes at < 180 BPM) by opening clean bar-end Beat-4 rests on phrase boundaries.
    """
    T = len(out)
    if T == 0:
        return

    # Step 1: De-chain any back-to-back Hard 16th clusters (e.g. 1110 | 1110)
    _dechain_hard_16th_clusters(out, ticks_per_meas=ticks_per_meas, bpm=bpm)

    gogo_set = {m for s_m, e_m in gogo_ranges for m in range(s_m, e_m + 1)}
    non_gogo_cap = 8 if bpm >= 180.0 else 10
    gogo_cap = 12 if bpm >= 180.0 else 14
    phrase_cap = 32 if bpm >= 180.0 else 36

    roll_mask = _build_roll_mask(out)
    cluster_ticks = {t for cl in _find_16th_clusters(out) for t in cl}
    hit_idx = np.where((out >= TOK_DON) & (out <= TOK_BIG_KA))[0]
    if len(hit_idx) <= non_gogo_cap:
        return

    last_h = int(hit_idx[-1])
    energy_sig = flux if (flux is not None and len(flux) >= T and float(np.std(flux[:T])) >= 1e-4) else rms_t

    def _tick_energy(t_c: int) -> float:
        if energy_sig is not None and t_c < len(energy_sig):
            return float(energy_sig[t_c])
        if rms_t is not None and t_c < len(rms_t):
            return float(rms_t[t_c])
        return 0.0

    # Step 2: Cap continuous <= 0.5-beat (gap <= 6 ticks) 8th/16th chains
    chain: List[int] = [int(hit_idx[0])]
    for k in range(1, len(hit_idx)):
        tp, tc = int(hit_idx[k - 1]), int(hit_idx[k])
        has_roll = bool(np.any(roll_mask[tp + 1 : tc])) if tc > tp + 1 else False
        if (tc - tp) <= 6 and not has_roll:
            chain.append(tc)
        else:
            chain = [tc]

        cap = gogo_cap if (tc // ticks_per_meas) in gogo_set else non_gogo_cap
        while len(chain) > cap:
            mid_pos = max(1, len(chain) // 2)
            # Rank droppable candidates in chain[1:]:
            #   Tier 0: second-half off-beat 8th (% 12 == 6) opening >= 12-tick gap
            #   Tier 1: first-half off-beat 8th (% 12 == 6) opening >= 12-tick gap
            #   Tier 2: non-Beat-1, non-Beat-3 quarter (Beat 2/4) opening >= 12-tick gap
            #   Tier 3: Beat 3 quarter (last resort if only quarters/clusters exist)
            cands: List[Tuple[int, float, int, int, int]] = []
            for pos in range(1, len(chain)):
                t_c = chain[pos]
                if (
                    t_c == last_h
                    or (t_c % ticks_per_meas) == 0
                    or out[t_c] in (TOK_BIG_DON, TOK_BIG_KA)
                    or t_c in cluster_ticks
                ):
                    continue
                prev_t = chain[pos - 1]
                next_t = chain[pos + 1] if pos + 1 < len(chain) else (int(hit_idx[k + 1]) if k + 1 < len(hit_idx) else T + 48)
                if (next_t - prev_t) < 12:
                    continue
                off_bar = t_c % ticks_per_meas
                if (t_c % 12) == 6:
                    tier = 0 if pos >= mid_pos else 1
                elif off_bar in (12, 36):
                    tier = 2
                else:
                    tier = 3
                breath_pref = 0 if off_bar in (42, 18) else 1
                # Avoid severing the sole lead-in (t_c+6 in cluster) or landing (t_c-12 in cluster) bridge of a 16th cluster
                is_cluster_bridge = 1 if ((t_c + 6) in cluster_ticks or (t_c - 12) in cluster_ticks) else 0
                cands.append((tier, is_cluster_bridge, _tick_energy(t_c), breath_pref, -pos, pos))

            if not cands:
                break
            cands.sort()
            drop_pos = cands[0][5]
            drop_t = chain[drop_pos]
            out[drop_t] = TOK_EMPTY
            chain = chain[drop_pos + 1 :]

    # Step 3: Guarantee Hard phrase breathing room (>= 1.5-beat / 18-tick rest every <= phrase_cap notes)
    hit_idx = np.where((out >= TOK_DON) & (out <= TOK_BIG_KA))[0]
    if len(hit_idx) <= phrase_cap:
        return
    last_h = int(hit_idx[-1])
    cluster_ticks = {t for cl in _find_16th_clusters(out) for t in cl}

    streak: List[int] = [int(hit_idx[0])]
    for k in range(1, len(hit_idx)):
        tp, tc = int(hit_idx[k - 1]), int(hit_idx[k])
        has_roll = bool(np.any(roll_mask[tp + 1 : tc])) if tc > tp + 1 else False
        if (tc - tp) < 18 and not has_roll:
            streak.append(tc)
        else:
            streak = [tc]

        if len(streak) > phrase_cap:
            # Find candidate bars in the back two-thirds of the streak to open a clean Beat-4 tail breath
            lo_m = streak[max(0, len(streak) // 3)] // ticks_per_meas
            hi_m = min(num_measures - 1, streak[-1] // ticks_per_meas)
            bar_cands: List[Tuple[int, int, int, float, int]] = []
            for m_i in range(lo_m, hi_m + 1):
                b_s = m_i * ticks_per_meas
                tail_s = b_s + 31  # Leaving tick 30 intact -> 48 - 30 = 18 ticks (1.50 beats) to next Beat 1!
                tail_e = min(T, b_s + ticks_per_meas)
                if tail_s >= tail_e or tail_e > last_h - 12:
                    continue
                if np.any(roll_mask[b_s:tail_e]):
                    continue
                tail_seg = out[tail_s:tail_e]
                if np.any((tail_seg == TOK_BIG_DON) | (tail_seg == TOK_BIG_KA)):
                    continue
                tail_hits = [tail_s + int(off_i) for off_i in np.where((tail_seg >= TOK_DON) & (tail_seg <= TOK_BIG_KA))[0]]
                if not tail_hits:
                    continue
                if any(t_h in cluster_ticks for t_h in tail_hits):
                    continue
                # Verify clearing tail_hits actually opens a >= 18-tick gap!
                prev_hits = [t_s for t_s in streak if t_s < tail_s]
                next_hits = [t_s for t_s in streak if t_s >= tail_e]
                left_t = prev_hits[-1] if prev_hits else (b_s - 48)
                right_t = next_hits[0] if next_hits else (int(hit_idx[k + 1]) if k + 1 < len(hit_idx) else T + 48)
                if (right_t - left_t) < 18:
                    continue
                phrase_rank = 0 if (m_i % 4 == 3) else (1 if (m_i % 2 == 1) else 2)
                gogo_rank = 1 if m_i in gogo_set else 0
                tot_e = sum(_tick_energy(t_h) for t_h in tail_hits)
                bar_cands.append((phrase_rank, gogo_rank, len(tail_hits), tot_e, m_i))

            if bar_cands:
                bar_cands.sort()
                best_m = bar_cands[0][4]
                tail_s = best_m * ticks_per_meas + 31
                tail_e = min(T, (best_m + 1) * ticks_per_meas)
                out[tail_s:tail_e] = TOK_EMPTY
                streak = [t_s for t_s in streak if t_s >= tail_e]


def _relieve_bar_repetition(
    out: np.ndarray,
    diff_name: str,
    num_measures: int,
    flux: np.ndarray,
    low_t: np.ndarray,
    high_t: np.ndarray,
    big_cap: float,
    rms_t: np.ndarray,
    ticks_per_meas: int = 48,
    bpm: float = 140.0,
    end_tick: Optional[int] = None,
    gogo_ranges: Optional[List[Tuple[int, int]]] = None,
    creativity: str = "Balanced",
    allow_mixed_hard: bool = False,
    stems: Optional[StemSignals] = None,
) -> bool:
    """Break consecutive identical-bar, 4-bar phrase, and alternating-anchor loops across verses and outros.

    Catches exact bar repeats, color-agnostic rhythmic loops, 4-bar phrase loops, and every-other-bar
    anchor repeats (both mid-song verses and outro) without disturbing Go-Go chorus hooks needlessly,
    the final closing bar, or course ergonomic constraints. Returns True if any measure was modified.
    """
    T = len(out) if end_tick is None else min(len(out), end_tick)
    if T < ticks_per_meas or num_measures < 3:
        return False

    c_prof = get_creativity_profile(creativity)
    eff_flux = stems.mus_flux if stems is not None else flux
    ka_bias = stems.ka_bias if stems is not None else (high_t - low_t)
    gogo_set = {m for s_m, e_m in (gogo_ranges or []) for m in range(s_m, e_m + 1)}
    roll_mask = _build_roll_mask(out)
    nonzero = np.where((out[:T] != TOK_EMPTY) & (out[:T] != TOK_ROLL_CONT))[0]
    finale_m = (int(nonzero[-1]) // ticks_per_meas) if len(nonzero) > 0 else num_measures
    max_m = min(num_measures, finale_m, T // ticks_per_meas)

    def _bar_sig(m_idx: int) -> Tuple[int, ...]:
        return tuple(int(x) for x in out[m_idx * ticks_per_meas : (m_idx + 1) * ticks_per_meas])

    sig_counts: Dict[Tuple[int, ...], int] = {}
    for m_i in range(max_m):
        s_i = _bar_sig(m_i)
        sig_counts[s_i] = sig_counts.get(s_i, 0) + 1

    easy_cadences: Tuple[Tuple[Tuple[int, int], ...], ...] = (
        ((24, TOK_KA),),
        ((36, TOK_DON),),
        ((12, TOK_DON), (24, TOK_KA)),
        ((24, TOK_DON), (36, TOK_KA)),
        ((12, TOK_KA), (36, TOK_DON)),
        ((0, TOK_BIG_DON), (24, TOK_DON)),
        ((24, TOK_KA), (36, TOK_KA)),
        ((12, TOK_DON), (36, TOK_KA)),
    )
    norm_offsets: Tuple[Tuple[int, ...], ...] = (
        (36,),
        (24,),
        (12, 36),
        (30,),
        (24, 36),
        (18, 36),
        (24, 30),
        (36, 42),
        (18, 30),
        (6, 18),
    )

    var_cursor = 0
    streak = 1
    rhythm_streak = 1
    phrase4_streak = 0
    prev_sig: Optional[Tuple[int, ...]] = None
    prev_rhy: Optional[Tuple[int, ...]] = None
    changed_any = False
    outro_start_m = max(0, max_m - max(12, int(round(0.30 * num_measures)))) if num_measures >= 24 else max_m

    def _recent_sig_count(target_sig: Tuple[int, ...], cur_m: int, window: int = 10) -> int:
        lo = max(0, cur_m - window)
        return sum(1 for k_m in range(lo, cur_m) if _bar_sig(k_m) == target_sig)

    def _recent_rhy_count(target_rhy: Tuple[int, ...], cur_m: int, window: int = 8) -> int:
        lo = max(0, cur_m - window)
        return sum(1 for k_m in range(lo, cur_m) if _bar_rhythm_mask(out, k_m, ticks_per_meas) == target_rhy)

    for m in range(max_m):
        sig = _bar_sig(m)
        m_start = m * ticks_per_meas
        hit_offs = [idx for idx, tk in enumerate(sig) if _is_hit(tk)]
        has_hits = len(hit_offs) > 0
        has_roll = any(TOK_ROLL_START <= tk <= TOK_ROLL_CONT for tk in sig)
        if not has_hits or has_roll:
            prev_sig = None
            prev_rhy = None
            streak = 0
            rhythm_streak = 0
            phrase4_streak = 0
            continue

        rhy = _bar_rhythm_mask(out, m, ticks_per_meas)
        if prev_sig is not None and sig == prev_sig:
            streak += 1
        else:
            streak = 1
            prev_sig = sig

        if prev_rhy is not None and rhy == prev_rhy:
            rhythm_streak += 1
        else:
            rhythm_streak = 1
            prev_rhy = rhy

        if m >= 4 and sig == _bar_sig(m - 4):
            phrase4_streak += 1
        else:
            phrase4_streak = 0

        in_outro = m >= outro_start_m
        in_gogo_m = m in gogo_set
        in_verse_m = not in_gogo_m
        alt2_repeat = m >= 4 and sig == _bar_sig(m - 2) and (
            sig == _bar_sig(m - 4)
            or ((in_outro or (in_verse_m and c_prof.name != "Safe")) and _bar_rhythm_mask(out, m - 4, ticks_per_meas) == rhy)
        )
        recent_cnt = _recent_sig_count(sig, m, window=12 if in_outro else 10)
        recent_rhy_cnt = _recent_rhy_count(rhy, m, window=10 if in_outro else 8)
        is_sparse_bare = len(hit_offs) <= 1
        is_flat_quarter = (2 <= len(hit_offs) <= 4) and all((off % 12) == 0 for off in hit_offs)
        sig_count_thresh = max(6, min(10, int(round(0.07 * num_measures))))

        if diff_name == "Easy":
            need_vary = (
                streak >= 3
                or (is_sparse_bare and rhythm_streak >= 3)
                or (len(hit_offs) >= 2 and alt2_repeat)
                or (phrase4_streak >= (3 if in_outro else (4 if in_verse_m else 6)))
                or ((m % 4 == 3) and sig_counts.get(sig, 0) >= sig_count_thresh)
            )
        elif diff_name == "Normal":
            norm_streak_lim = 3 if (in_verse_m and c_prof.name == "Creative") else 4
            norm_p4_lim = 3 if (in_outro or (in_verse_m and c_prof.name != "Safe")) else 5
            norm_rec_lim = 2 if in_outro else (3 if (in_verse_m and c_prof.name == "Creative") else 4)
            need_vary = (
                streak >= norm_streak_lim
                or ((len(hit_offs) <= 2 or is_flat_quarter) and rhythm_streak >= 4)
                or alt2_repeat
                or phrase4_streak >= norm_p4_lim
                or recent_cnt >= norm_rec_lim
                or (in_outro and recent_rhy_cnt >= 3)
                or ((m % 4 == 3) and sig_counts.get(sig, 0) >= sig_count_thresh)
            )
        elif diff_name == "Hard":
            hard_streak_lim = 3 if (in_verse_m and c_prof.name == "Creative") else 4
            hard_p4_lim = 3 if in_outro else (4 if (in_verse_m and c_prof.name != "Safe") else 6)
            need_vary = (
                streak >= hard_streak_lim
                or ((is_sparse_bare or is_flat_quarter) and rhythm_streak >= 4)
                or ((in_outro or in_verse_m) and alt2_repeat)
                or phrase4_streak >= hard_p4_lim
                or (in_outro and recent_cnt >= 3)
                or (in_verse_m and c_prof.name == "Creative" and recent_cnt >= 3)
            )
        else:
            oni_p4_lim = 4 if in_outro else (5 if (in_verse_m and c_prof.name == "Creative") else 8)
            need_vary = (
                streak >= 4
                or ((is_sparse_bare or is_flat_quarter) and rhythm_streak >= 4)
                or ((in_outro or (in_verse_m and c_prof.name == "Creative")) and alt2_repeat)
                or phrase4_streak >= oni_p4_lim
            )

        if not need_vary:
            continue

        varied = False
        if diff_name == "Easy":
            best_cand: Optional[Tuple[int, List[Tuple[int, int]]]] = None
            for k_c in range(len(easy_cadences)):
                cad = easy_cadences[(var_cursor + k_c) % len(easy_cadences)]
                ok = True
                trial = list(sig)
                for off_t, tk_new in cad:
                    t_abs = m_start + off_t
                    if np.any(roll_mask[max(0, t_abs - 12) : min(len(out), t_abs + 12)]):
                        ok = False
                        break
                    if tk_new in (TOK_BIG_DON, TOK_BIG_KA):
                        if any(_is_hit(int(out[k])) for k in range(t_abs + 1, min(len(out), t_abs + 6))):
                            ok = False
                            break
                    elif trial[off_t] == TOK_EMPTY:
                        if any(_is_hit(int(out[k])) for k in range(max(0, t_abs - 11), min(len(out), t_abs + 12))):
                            ok = False
                            break
                    trial[off_t] = tk_new
                trial_sig = tuple(trial)
                if ok and trial_sig != sig:
                    score_use = sig_counts.get(trial_sig, 0)
                    if best_cand is None or score_use < best_cand[0]:
                        best_cand = (score_use, list(cad))
                        if score_use == 0:
                            break
            if best_cand is not None:
                sig_counts[sig] = max(0, sig_counts.get(sig, 1) - 1)
                for off_t, tk_new in best_cand[1]:
                    out[m_start + off_t] = tk_new
                new_sig = _bar_sig(m)
                sig_counts[new_sig] = sig_counts.get(new_sig, 0) + 1
                var_cursor += 1
                varied = True
        elif diff_name == "Normal":
            # When stuck in flat quarter-note rhythm streaks, break the rhythmic skeleton (add an 8th pickup or drop a weak quarter)
            if is_flat_quarter and rhythm_streak >= 4:
                for off_8 in sorted((18, 30, 42), key=lambda o: float(flux[m_start + o]), reverse=True):
                    t_abs = m_start + off_8
                    if out[t_abs] == TOK_EMPTY and _can_insert_clean_hit(out, roll_mask, t_abs, min_spacing=6, min_roll_clear=12, max_8th_chain=4):
                        sig_counts[sig] = max(0, sig_counts.get(sig, 1) - 1)
                        out[t_abs] = TOK_KA if float(high_t[t_abs]) > float(low_t[t_abs]) else TOK_DON
                        new_sig = _bar_sig(m)
                        sig_counts[new_sig] = sig_counts.get(new_sig, 0) + 1
                        var_cursor += 1
                        varied = True
                        break
                if not varied:
                    for off_drop in (12, 36, 24):
                        t_abs = m_start + off_drop
                        if _is_hit(int(out[t_abs])) and out[t_abs] not in (TOK_BIG_DON, TOK_BIG_KA) and len(hit_offs) >= 3:
                            sig_counts[sig] = max(0, sig_counts.get(sig, 1) - 1)
                            out[t_abs] = TOK_EMPTY
                            new_sig = _bar_sig(m)
                            sig_counts[new_sig] = sig_counts.get(new_sig, 0) + 1
                            var_cursor += 1
                            varied = True
                            break
            if not varied:
                norm_cands: List[Tuple[int, int, int, List[int]]] = []
                # 1. Color-flip motifs
                for k_c in range(len(norm_offsets)):
                    offs = norm_offsets[(var_cursor + k_c) % len(norm_offsets)]
                    trial = list(sig)
                    changed = False
                    for off_t in offs:
                        t_abs = m_start + off_t
                        if _is_hit(trial[off_t]) and trial[off_t] not in (TOK_BIG_DON, TOK_BIG_KA) and len(hit_offs) >= 2:
                            trial[off_t] = TOK_KA if _color_of(trial[off_t]) == 0 else TOK_DON
                            changed = True
                        elif trial[off_t] == TOK_EMPTY and off_t in (18, 24, 30, 36):
                            if _can_insert_clean_hit(out, roll_mask, t_abs, min_spacing=6, min_roll_clear=12, max_8th_chain=4):
                                trial[off_t] = TOK_KA if (off_t in (30, 36)) else TOK_DON
                                changed = True
                    if changed:
                        trial_sig = tuple(trial)
                        if trial_sig != sig:
                            r_c = _recent_sig_count(trial_sig, m, window=10)
                            g_c = sig_counts.get(trial_sig, 0)
                            if r_c == 0 or g_c < sig_counts.get(sig, 1):
                                norm_cands.append((r_c, g_c, 0, trial))
                # 2. Rhythmic syncopation shifts (dotted-quarter, beat-displacement pickups) & contrasting 2/3-note turnarounds
                shift_pairs = ((18, 12), (30, 24), (42, 36), (6, 0), (12, 18), (24, 30), (36, 42))
                for src_off, dst_off in shift_pairs:
                    if _is_hit(sig[src_off]) and sig[src_off] not in (TOK_BIG_DON, TOK_BIG_KA) and sig[dst_off] == TOK_EMPTY:
                        trial = list(sig)
                        moved_tk = trial[src_off]
                        trial[src_off] = TOK_EMPTY
                        out[m_start : m_start + ticks_per_meas] = trial
                        can_put = _can_insert_clean_hit(out, roll_mask, m_start + dst_off, min_spacing=6, min_roll_clear=12, max_8th_chain=4)
                        out[m_start : m_start + ticks_per_meas] = sig
                        if can_put:
                            trial[dst_off] = TOK_DON if dst_off == 0 else moved_tk
                            trial_sig = tuple(trial)
                            if trial_sig != sig:
                                r_c = _recent_sig_count(trial_sig, m, window=10)
                                g_c = sig_counts.get(trial_sig, 0)
                                norm_cands.append((r_c, g_c, 1, trial))
                # 2b. Dotted-quarter syncopation motifs (0, 18, 36) & contrasting 2/3-note Don/Ka turnarounds
                no_bar_big_n = not any(tk in (TOK_BIG_DON, TOK_BIG_KA) for tk in sig)
                if no_bar_big_n and len(hit_offs) >= 2:
                    dotted_motifs: Tuple[Tuple[Tuple[int, int], ...], ...] = (
                        ((0, TOK_DON), (18, TOK_KA), (36, TOK_DON)),
                        ((0, TOK_DON), (18, TOK_DON), (30, TOK_KA), (36, TOK_KA)),
                        ((0, TOK_DON), (12, TOK_DON), (30, TOK_KA), (42, TOK_DON)),
                        ((0, TOK_DON), (18, TOK_KA), (24, TOK_DON), (36, TOK_KA)),
                    )
                    for mot in dotted_motifs:
                        trial = [TOK_EMPTY] * ticks_per_meas
                        for m_off, m_tk in mot:
                            trial[m_off] = m_tk
                        trial_sig = tuple(trial)
                        if trial_sig != sig and not np.any(roll_mask[max(0, m_start - 12) : min(len(out), m_start + ticks_per_meas + 12)]):
                            r_c = _recent_sig_count(trial_sig, m, window=10)
                            g_c = sig_counts.get(trial_sig, 0)
                            norm_cands.append((r_c, g_c, 1, trial))
                if len(hit_offs) >= 4:
                    for off_drop in (42, 30, 18, 12):
                        if _is_hit(sig[off_drop]) and sig[off_drop] not in (TOK_BIG_DON, TOK_BIG_KA):
                            trial = list(sig)
                            trial[off_drop] = TOK_EMPTY
                            trial_sig = tuple(trial)
                            r_c = _recent_sig_count(trial_sig, m, window=10)
                            g_c = sig_counts.get(trial_sig, 0)
                            norm_cands.append((r_c, g_c, 2, trial))
                if norm_cands:
                    norm_cands.sort(key=lambda item: (item[0], item[1], item[2]))
                    best_r, best_g = norm_cands[0][0], norm_cands[0][1]
                    tied = [c for c in norm_cands if c[0] == best_r and c[1] == best_g]
                    best_trial = tied[var_cursor % len(tied)][3]
                    trial_sig = tuple(best_trial)
                    sig_counts[sig] = max(0, sig_counts.get(sig, 1) - 1)
                    out[m_start : m_start + ticks_per_meas] = best_trial
                    sig_counts[trial_sig] = sig_counts.get(trial_sig, 0) + 1
                    var_cursor += 1
                    varied = True
        elif diff_name == "Hard":
            if _measure_has_triplets(out, m, ticks_per_meas):
                continue
            can_tail = not np.any(roll_mask[max(0, m_start + 18) : min(len(out), m_start + 48)])
            no_tail_big = not np.any(
                (out[max(0, m_start + 18) : min(len(out), m_start + 54)] == TOK_BIG_DON)
                | (out[max(0, m_start + 18) : min(len(out), m_start + 54)] == TOK_BIG_KA)
            )
            bar_16th_offs = {
                off for k_i in range(1, len(hit_offs))
                if (hit_offs[k_i] - hit_offs[k_i - 1]) == 3
                for off in (hit_offs[k_i - 1], hit_offs[k_i])
            }
            hard_mode = var_cursor % 4
            if can_tail and no_tail_big and (hard_mode == 0 or (streak >= 4 and not bar_16th_offs)):
                # Option A: Audio-peaked 3-note 16th turnaround (Beat 2/2.5/3/3.5 ranked by flux)
                cand_h_offs = [off_c for off_c in (12, 18, 24, 30) if not any(_is_hit(int(out[m_start + k])) for k in (off_c - 3, off_c + 9) if 0 <= m_start + k < len(out))]
                if not cand_h_offs:
                    cand_h_offs = [24]
                best_h_off = max(
                    cand_h_offs,
                    key=lambda o_c: float(eff_flux[m_start + o_c + 3] + eff_flux[m_start + o_c + 6]),
                )
                t_b = m_start + best_h_off
                tail_col = 1 if float(ka_bias[t_b]) > 0.02 else (0 if float(ka_bias[t_b]) < -0.02 else (1 if _color_of(int(out[m_start])) == 0 else 0))
                sig_counts[sig] = max(0, sig_counts.get(sig, 1) - 1)
                if bpm >= 180.0 and t_b >= 6 and out[t_b - 6] in (TOK_DON, TOK_KA) and (t_b - 9 < 0 or not _is_hit(int(out[t_b - 9]))):
                    out[t_b - 6] = TOK_EMPTY
                out[t_b : min(m_start + ticks_per_meas, t_b + 12)] = TOK_EMPTY
                if allow_mixed_hard and (var_cursor % 3 == 1):
                    p3 = _choose_stem_aligned_pattern(
                        ((tail_col, tail_col, 1 - tail_col), (tail_col, 1 - tail_col, tail_col)),
                        (t_b, t_b + 3, t_b + 6),
                        ka_bias,
                        var_cursor,
                    )
                else:
                    p3 = (tail_col, tail_col, tail_col)
                out[t_b] = TOK_DON if p3[0] == 0 else TOK_KA
                out[t_b + 3] = TOK_DON if p3[1] == 0 else TOK_KA
                out[t_b + 6] = TOK_DON if p3[2] == 0 else TOK_KA
                new_sig = _bar_sig(m)
                sig_counts[new_sig] = sig_counts.get(new_sig, 0) + 1
                var_cursor += 1
                varied = True
            elif can_tail and no_tail_big and hard_mode == 1 and not bar_16th_offs and not any(tk in (TOK_BIG_DON, TOK_BIG_KA) for tk in sig):
                # Option B: Dotted-quarter syncopation groove (Beat 1 -> Beat 2.5 -> Beat 4) with stem-aligned colors
                if not np.any(roll_mask[max(0, m_start - 6) : min(len(out), m_start + 54)]):
                    sig_counts[sig] = max(0, sig_counts.get(sig, 1) - 1)
                    b1_c = _color_of(int(out[m_start])) if _is_hit(int(out[m_start])) else 0
                    opp_c = 1 - b1_c
                    out[m_start : m_start + ticks_per_meas] = TOK_EMPTY
                    out[m_start + 0] = TOK_DON if b1_c == 0 else TOK_KA
                    out[m_start + 18] = TOK_DON if (1 if float(ka_bias[m_start + 18]) > 0.03 else (0 if float(ka_bias[m_start + 18]) < -0.03 else opp_c)) == 0 else TOK_KA
                    out[m_start + 30] = TOK_DON if (1 if float(ka_bias[m_start + 30]) > 0.03 else (0 if float(ka_bias[m_start + 30]) < -0.03 else opp_c)) == 0 else TOK_KA
                    out[m_start + 36] = TOK_DON if (1 if float(ka_bias[m_start + 36]) > 0.03 else (0 if float(ka_bias[m_start + 36]) < -0.03 else b1_c)) == 0 else TOK_KA
                    new_sig = _bar_sig(m)
                    sig_counts[new_sig] = sig_counts.get(new_sig, 0) + 1
                    var_cursor += 1
                    varied = True
            if (not varied) and can_tail and no_tail_big and hard_mode in (1, 2):
                # Option C: Highest-flux Beat-displacement 8th pickup
                cand_8_h = sorted((6, 18, 30, 42), key=lambda off_p: float(eff_flux[m_start + off_p]), reverse=True)
                for off_p in cand_8_h:
                    t_abs = m_start + off_p
                    if out[t_abs] == TOK_EMPTY and _can_insert_clean_hit(out, roll_mask, t_abs, min_spacing=6, min_roll_clear=6):
                        sig_counts[sig] = max(0, sig_counts.get(sig, 1) - 1)
                        col = 1 if float(ka_bias[t_abs]) > 0.0 else 0
                        out[t_abs] = TOK_DON if col == 0 else TOK_KA
                        new_sig = _bar_sig(m)
                        sig_counts[new_sig] = sig_counts.get(new_sig, 0) + 1
                        var_cursor += 1
                        varied = True
                        break
            if (not varied) and can_tail and no_tail_big:
                # Option D: Contrasting 2-note / 3-note Don/Ka tail turnaround (outside 16th clusters & Big Notes)
                tail_cands = [
                    off_t for off_t in (24, 30, 36, 42)
                    if _is_hit(int(out[m_start + off_t]))
                    and out[m_start + off_t] not in (TOK_BIG_DON, TOK_BIG_KA)
                    and off_t not in bar_16th_offs
                ]
                if tail_cands:
                    flip_span = tail_cands[-min(3, len(tail_cands)):] if len(tail_cands) >= 2 else tail_cands
                    opp_c = 1 - _color_of(int(out[m_start + flip_span[0]]))
                    sig_counts[sig] = max(0, sig_counts.get(sig, 1) - 1)
                    for off_t in flip_span:
                        out[m_start + off_t] = _with_color(int(out[m_start + off_t]), opp_c)
                    new_sig = _bar_sig(m)
                    sig_counts[new_sig] = sig_counts.get(new_sig, 0) + 1
                    var_cursor += 1
                    varied = True
        else:
            if _measure_has_triplets(out, m, ticks_per_meas):
                continue
            # Oni/Edit: break quarter-note/sparse rhythm monotony with an audio-aligned 8th pickup or 3-note burst
            inserted_rhythm = False
            if is_sparse_bare or is_flat_quarter:
                can_burst = (
                    not np.any(roll_mask[max(0, m_start + 18) : min(len(out), m_start + 48)])
                    and not np.any(
                        (out[max(0, m_start + 18) : min(len(out), m_start + 48)] == TOK_BIG_DON)
                        | (out[max(0, m_start + 18) : min(len(out), m_start + 48)] == TOK_BIG_KA)
                    )
                    and not _is_hit(int(out[m_start + 21]))
                    and not _is_hit(int(out[m_start + 33]))
                )
                if can_burst and (var_cursor % 2 == 0):
                    sig_counts[sig] = max(0, sig_counts.get(sig, 1) - 1)
                    c0 = _color_of(int(out[m_start + 24])) if _is_hit(int(out[m_start + 24])) else (1 if float(ka_bias[m_start + 24]) > 0.0 else 0)
                    opts_o = ((0, 0, 1), (0, 1, 1), (0, 1, 0)) if c0 == 0 else ((1, 1, 0), (1, 0, 0), (1, 0, 1))
                    pat = _choose_stem_aligned_pattern(opts_o, (m_start + 24, m_start + 27, m_start + 30), ka_bias, var_cursor)
                    out[m_start + 24] = TOK_DON if pat[0] == 0 else TOK_KA
                    out[m_start + 27] = TOK_DON if pat[1] == 0 else TOK_KA
                    out[m_start + 30] = TOK_DON if pat[2] == 0 else TOK_KA
                    if out[m_start + 36] in (TOK_DON, TOK_KA):
                        out[m_start + 36] = _with_color(int(out[m_start + 36]), 1 - pat[2])
                    new_sig = _bar_sig(m)
                    sig_counts[new_sig] = sig_counts.get(new_sig, 0) + 1
                    var_cursor += 1
                    varied = True
                    inserted_rhythm = True
                if not inserted_rhythm:
                    cand_8ths = sorted((6, 18, 30, 42), key=lambda off_p: float(eff_flux[m_start + off_p]), reverse=True)
                    for off_p in cand_8ths:
                        t_abs = m_start + off_p
                        if out[t_abs] != TOK_EMPTY:
                            continue
                        if np.any(roll_mask[max(0, t_abs - 6) : min(len(out), t_abs + 7)]):
                            continue
                        if np.any((out[max(0, t_abs - 6) : min(len(out), t_abs + 7)] == TOK_BIG_DON) | (out[max(0, t_abs - 6) : min(len(out), t_abs + 7)] == TOK_BIG_KA)):
                            continue
                        if any(_is_hit(int(out[k])) for k in range(max(0, t_abs - 5), min(len(out), t_abs + 6))):
                            continue
                        sig_counts[sig] = max(0, sig_counts.get(sig, 1) - 1)
                        col = 1 if float(ka_bias[t_abs]) > 0.0 else 0
                        out[t_abs] = TOK_DON if col == 0 else TOK_KA
                        new_sig = _bar_sig(m)
                        sig_counts[new_sig] = sig_counts.get(new_sig, 0) + 1
                        var_cursor += 1
                        varied = True
                        inserted_rhythm = True
                        break
            if not inserted_rhythm:
                tail_hits = [
                    m_start + off_t
                    for off_t in (36, 42)
                    if _is_hit(int(out[m_start + off_t])) and out[m_start + off_t] not in (TOK_BIG_DON, TOK_BIG_KA)
                ]
                if tail_hits:
                    opp_c = 1 - _color_of(int(out[tail_hits[0]]))
                    sig_counts[sig] = max(0, sig_counts.get(sig, 1) - 1)
                    for t_c in tail_hits:
                        out[t_c] = _with_color(int(out[t_c]), opp_c)
                    new_sig = _bar_sig(m)
                    sig_counts[new_sig] = sig_counts.get(new_sig, 0) + 1
                    var_cursor += 1
                    varied = True

        if varied:
            changed_any = True
            prev_sig = _bar_sig(m)
            prev_rhy = _bar_rhythm_mask(out, m, ticks_per_meas)
            streak = 1
            rhythm_streak = 1

    # Break stuck 2-bar (A-B-A-B-A-B) and 4-bar (A-B-C-D-A-B-C-D) loops on Easy/Normal/Hard
    if diff_name in ("Easy", "Normal", "Hard"):
        hard_cl_map = {ct: cl for cl in _find_16th_clusters(out) for ct in cl} if diff_name == "Hard" else {}
        cycle_count = 0
        cycle4_count = 0
        for m in range(2, max_m):
            sig_m = _bar_sig(m)
            if not any(_is_hit(tk) for tk in sig_m) or any(TOK_ROLL_START <= tk <= TOK_ROLL_CONT for tk in sig_m):
                cycle_count = 0
                cycle4_count = 0
                continue
            if sig_m == _bar_sig(m - 2) and (_bar_sig(m - 1) == _bar_sig(m - 3) if m >= 3 else False):
                cycle_count += 1
            else:
                cycle_count = 0
            if m >= 7 and sig_m == _bar_sig(m - 4) and _bar_sig(m - 1) == _bar_sig(m - 5) and _bar_sig(m - 2) == _bar_sig(m - 6):
                cycle4_count += 1
            else:
                cycle4_count = 0
            c2_lim = 2 if (diff_name == "Hard" and m not in gogo_set and c_prof.name == "Creative") else 3
            if cycle_count >= c2_lim or cycle4_count >= 2:
                # Preserve Go-Go chorus hooks on Hard in Safe mode
                if diff_name == "Hard" and m in gogo_set and c_prof.name == "Safe":
                    continue
                m_start = m * ticks_per_meas
                for off_t in (36, 24, 12, 30, 18):
                    t_cand = m_start + off_t
                    if _is_hit(int(out[t_cand])) and out[t_cand] not in (TOK_BIG_DON, TOK_BIG_KA):
                        opp = 1 - _color_of(int(out[t_cand]))
                        if diff_name == "Hard" and t_cand in hard_cl_map:
                            for ct in hard_cl_map[t_cand]:
                                out[ct] = _with_color(int(out[ct]), opp)
                        else:
                            out[t_cand] = TOK_KA if opp == 1 else TOK_DON
                        cycle_count = 0
                        cycle4_count = 0
                        changed_any = True
                        break

    _enforce_big_note_clearance_and_budget(out, diff_name, big_cap, rms_t, ticks_per_meas)
    return changed_any


def _apply_musical_finale(
    out: np.ndarray,
    diff_name: str,
    num_measures: int,
    rms_t: np.ndarray,
    flux: np.ndarray,
    low_t: np.ndarray,
    high_t: np.ndarray,
    big_cap: float,
    ticks_per_meas: int = 48,
    allow_mixed_hard: bool = False,
) -> None:
    """Anchor the finale Big Note (3/4) on a strong musical landing (Beat 1 or Beat 3) with a clean closing cadence.

    Preserves charts that already end cleanly on a roll/balloon ('8').
    Prunes weak off-beat/Beat-2/Beat-4 trailing tail hits after the strong landing, guarantees >=0.5b
    pre-clearance, and on Hard/Oni/Edit shapes a crisp 3-note 16th pickup into the Beat-1/3 finale
    when the pre-finale beat carries active audio energy and no pickup already exists.
    """
    T = len(out)
    if T == 0:
        return
    nonzero = np.where((out != TOK_EMPTY) & (out != TOK_ROLL_CONT))[0]
    if len(nonzero) == 0:
        return

    last_t = int(nonzero[-1])
    if out[last_t] == TOK_ROLL_END:
        return  # Already resolved cleanly on a closing drumroll/balloon
    if out[last_t] not in (TOK_DON, TOK_KA, TOK_BIG_DON, TOK_BIG_KA):
        return

    roll_mask = _build_roll_mask(out)
    pos_rms = rms_t[rms_t > 1e-4] if len(rms_t) >= T else np.array([], dtype=np.float32)
    med_rms = float(np.median(pos_rms)) if len(pos_rms) > 0 else 0.5
    pos_flux = flux[flux > 1e-4] if len(flux) >= T else np.array([], dtype=np.float32)
    med_flux = float(np.median(pos_flux)) if len(pos_flux) > 0 else 0.5
    real_audio = len(rms_t) >= T and float(np.std(rms_t[:T])) >= 1e-3

    last_m = last_t // ticks_per_meas
    off_last = last_t % ticks_per_meas
    already_strong = off_last in (0, 24)
    in_dead_tail = real_audio and (float(rms_t[last_t]) < 0.25 * med_rms)

    if already_strong and not in_dead_tail:
        target_t = last_t
    else:
        # Search Beat 1 (0) and Beat 3 (24) around the ending for the last strong musical landing
        m_lo = max(0, last_m - 2)
        m_hi = min(num_measures - 1, last_m + 1)
        best_t = -1
        best_sc = -1e9
        for m in range(m_lo, m_hi + 1):
            for off in (0, 24):
                cand = m * ticks_per_meas + off
                if cand >= T:
                    continue
                if np.any(roll_mask[max(0, cand - 6) : min(T, cand + 1)]):
                    continue
                # Never jump ahead into complete silence past last_t
                if cand > last_t and real_audio and float(rms_t[cand]) < 0.30 * med_rms:
                    continue
                e_rms = float(rms_t[cand]) / (med_rms + 1e-6) if cand < len(rms_t) else 1.0
                e_flx = float(flux[cand]) / (med_flux + 1e-6) if cand < len(flux) else 1.0
                dead_pen = -3.0 if (real_audio and e_rms < 0.25) else 0.0
                # Strong Beat-1 preference unless audio clearly decays mid-bar after Beat 3
                b1_bonus = 0.55 if off == 0 else 0.0
                b3_decay_bonus = 0.0
                if off == 24 and real_audio and cand + 24 <= T and cand >= 12:
                    pre_r = float(np.mean(rms_t[cand - 12 : cand + 12]))
                    post_r = float(np.mean(rms_t[cand + 12 : cand + 24]))
                    if pre_r > 1e-4 and post_r < 0.78 * pre_r:
                        b3_decay_bonus = 0.45
                hit_bonus = 0.25 if _is_hit(int(out[cand])) else 0.0
                prox_pen = -0.025 * abs(cand - last_t)
                sc = (0.70 * min(2.0, e_rms) + 0.55 * min(2.0, e_flx)) + dead_pen + b1_bonus + b3_decay_bonus + hit_bonus + prox_pen
                if sc > best_sc:
                    best_sc = sc
                    best_t = cand
        target_t = best_t if best_t >= 0 else last_t

    # Choose Big-Note color anchored to target_t (prefer Big Don on Beat 1 unless clearly bright/Ka)
    if _is_hit(int(out[target_t])):
        col = _color_of(int(out[target_t]))
        if (target_t % ticks_per_meas) == 0 and out[target_t] != TOK_BIG_KA:
            # Beat-1 finale favors Big Don unless audio is distinctly bright
            if target_t < len(high_t) and float(high_t[target_t]) <= float(low_t[target_t]) + 0.20:
                col = 0
    else:
        if (target_t % ticks_per_meas) == 0:
            col = 1 if (target_t < len(high_t) and float(high_t[target_t]) > float(low_t[target_t]) + 0.25) else 0
        else:
            col = _color_of(int(out[last_t]))

    # Prune weak trailing tail hits after target_t
    if target_t + 1 < T:
        out[target_t + 1 :] = TOK_EMPTY

    # Guarantee >= 0.5 beat (6 ticks) pre-clearance before the finale Big Note
    for k in range(max(0, target_t - 5), target_t):
        if _is_hit(int(out[k])):
            out[k] = TOK_EMPTY

    out[target_t] = TOK_BIG_DON if col == 0 else TOK_BIG_KA

    # On Hard/Oni/Edit, shape a crisp closing 3-note 16th pickup cadence into the strong finale landing
    # when the pre-finale beat is musically active, clear of rolls/Big Notes, and lacks an existing pickup.
    if (
        diff_name in ("Hard", "Oni", "Edit")
        and num_measures >= 16
        and target_t >= ticks_per_meas
        and (target_t % ticks_per_meas) in (0, 24)
    ):
        cad_lo = target_t - 24
        cad_hi = target_t - 6
        pre_rms_ok = (not real_audio) or (float(rms_t[target_t - 12]) >= 0.25 * med_rms)
        no_roll_near = not np.any(roll_mask[max(0, target_t - ticks_per_meas) : target_t + 1])
        no_big_near = not np.any(
            (out[max(0, target_t - 18) : target_t] == TOK_BIG_DON)
            | (out[max(0, target_t - 18) : target_t] == TOK_BIG_KA)
        )
        # Check if a 16th-note pickup already exists in the last 1.5 beats before target_t
        pre_hits = [k for k in range(cad_lo, target_t) if _is_hit(int(out[k]))]
        has_existing_16th = any((pre_hits[i + 1] - pre_hits[i]) == 3 for i in range(len(pre_hits) - 1))
        # Only shape if pre-finale bar has active charting (avoid inventing notes after long silence)
        prev_bar_hits = int(np.sum((out[max(0, target_t - ticks_per_meas) : target_t] >= TOK_DON) & (out[max(0, target_t - ticks_per_meas) : target_t] <= TOK_BIG_KA)))
        if pre_rms_ok and no_roll_near and no_big_near and (not has_existing_16th) and prev_bar_hits >= 2:
            # Place crisp 3-note 16th pickup at [target_t-12, target_t-9, target_t-6] -> 6-tick (0.5b) clearance to finale!
            if target_t >= 15 and _is_hit(int(out[target_t - 15])):
                out[target_t - 15] = TOK_EMPTY  # Ensure strict 3-note cluster
            if diff_name == "Hard" and not allow_mixed_hard:
                # Open a clean 1.0-beat breath before the closing 3-note Hard pickup (e.g. ...10002220, -> 3,)
                if (
                    target_t >= 18
                    and ((target_t - 18) % ticks_per_meas) != 0
                    and out[target_t - 18] in (TOK_DON, TOK_KA)
                    and not (target_t >= 21 and _is_hit(int(out[target_t - 21])))
                ):
                    out[target_t - 18] = TOK_EMPTY
                # Single-color contrasting pickup (2220 -> Big Don, 1110 -> Big Ka)
                p_tk = TOK_KA if col == 0 else TOK_DON
                out[target_t - 12] = p_tk
                out[target_t - 9] = p_tk
                out[target_t - 6] = p_tk
            else:
                # Iconic 3-note compound pickup: DDK -> Big Don, KKD -> Big Ka
                if col == 0:
                    out[target_t - 12] = TOK_DON
                    out[target_t - 9] = TOK_DON
                    out[target_t - 6] = TOK_KA
                else:
                    out[target_t - 12] = TOK_KA
                    out[target_t - 9] = TOK_KA
                    out[target_t - 6] = TOK_DON

    # Keep the finale's bar/4-bar window compliant with local Big-Note caps (preserving target_t)
    _enforce_big_note_clearance_and_budget(out, diff_name, big_cap, rms_t, ticks_per_meas)


def _polish_ml_course_tokens(
    toks: np.ndarray,
    diff_name: str,
    num_measures: int,
    audio_feats_np: np.ndarray,
    gogo_ranges: List[Tuple[int, int]],
    config: ChartConfig,
    ticks_per_meas: int = 48,
    bpm: float = 140.0,
    course_level: Optional[int] = None,
    triplet_beat_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply lightweight, audio-aware Taiko ergonomic polish to raw Transformer tokens.

    Preserves the Transformer's audio alignment, macro energy dynamics, and phrasing while
    eliminating known autoregressive artifacts:
      1. Roll/balloon grid alignment, Easy/Normal >=1.0b clearance, Hard/Oni >=0.5b clearance,
         and minimum musical special coverage on full-length songs.
      2. Big-note >=0.5b post-clearance, running-8th guard, and Namco budget caps (pre-cluster).
      3. Hard single-color/<=3-note 16th discipline and Oni odd-length/mixed-color 16th grammar
         with DDK/KKD exit-color contrast.
      4. Beat-1 Don anchoring and Oni Beat-4 vs Beat-2 Ka balance.
      5. Lower-difficulty & global bar-repetition relief on 4-bar phrase boundaries, followed by
         re-verifying Big-Note clearance & budget cap so injected/shifted notes stay compliant.
      6. Final strict anti-ping-pong safety sweep (guarantees <= alt_cap).
      7. Namco Finale Resolution (final hit promoted to Big Don/Ka if not already 3/4/8).
    """
    out = toks.astype(np.int64, copy=True)
    T = len(out)
    if T == 0:
        return out

    # Per-tick mix + Demucs 4-stem cues (cols 144..211)
    stems = _extract_stem_signals(audio_feats_np, T)
    flux = stems.mus_flux
    rms_t = stems.rms_t
    ka_bias = stems.ka_bias
    low_t = np.maximum(0.0, -ka_bias).astype(np.float32) if stems.has_stems else stems.low_t
    high_t = np.maximum(0.0, ka_bias).astype(np.float32) if stems.has_stems else stems.high_t
    if triplet_beat_mask is None:
        triplet_beat_mask = detect_triplet_beat_mask(flux, T, ticks_per_meas)

    is_easy_norm = diff_name in ("Easy", "Normal")
    min_roll_clear = 12 if is_easy_norm else 6
    alt_cap = {"Easy": 5, "Normal": 5, "Hard": 5, "Oni": 7, "Edit": 9}.get(diff_name, 7)
    big_cap = {"Easy": 0.20, "Normal": 0.14, "Hard": 0.10, "Oni": 0.08, "Edit": 0.06}.get(diff_name, 0.08)

    # ------------------------------------------------------------------
    # Pass 0: Clean Leading Intro (Prune Isolated Stray Blips Before >=4 Empty Bars)
    # ------------------------------------------------------------------
    if num_measures >= 16:
        bar_hits: List[int] = []
        bar_any: List[bool] = []
        for m_i in range(num_measures):
            s_t = m_i * ticks_per_meas
            e_t = min(T, s_t + ticks_per_meas)
            seg = out[s_t:e_t]
            h_cnt = int(np.sum((seg >= TOK_DON) & (seg <= TOK_BIG_KA)))
            bar_hits.append(h_cnt)
            bar_any.append(bool(np.any(seg != TOK_EMPTY)))

        sustained_m: Optional[int] = None
        for m_i in range(num_measures):
            win_end = min(num_measures, m_i + 4)
            active_hit_bars = sum(1 for k in range(m_i, win_end) if bar_hits[k] > 0)
            total_win_hits = sum(bar_hits[m_i:win_end])
            if bar_hits[m_i] > 0 and (active_hit_bars >= 2 or total_win_hits >= 4):
                sustained_m = m_i
                break

        if sustained_m is not None and sustained_m > 0:
            # Verify there is meaningful content from sustained_m onward before pruning intro blips
            post_hits = sum(bar_hits[sustained_m:])
            if post_hits >= 8:
                spans: List[Tuple[int, int]] = []
                m_i = 0
                while m_i < sustained_m:
                    if bar_any[m_i]:
                        sp_s = m_i
                        while m_i < sustained_m and bar_any[m_i]:
                            m_i += 1
                        spans.append((sp_s, m_i - 1))
                    else:
                        m_i += 1
                anchor_m = sustained_m
                for sp_s, sp_e in reversed(spans):
                    gap_bars = anchor_m - sp_e - 1
                    if gap_bars >= 4:
                        out[sp_s * ticks_per_meas : min(T, (sp_e + 1) * ticks_per_meas)] = TOK_EMPTY
                    else:
                        anchor_m = sp_s

    # ------------------------------------------------------------------
    # Pass 1: Roll & Balloon Hygiene + Post-Clearance + Minimum Specials
    # ------------------------------------------------------------------
    i = 0
    while i < T:
        if out[i] in (TOK_ROLL_START, TOK_BIG_ROLL_START, TOK_BALLOON_START):
            j = i + 1
            while j < T and out[j] != TOK_ROLL_END:
                j += 1
            if j >= T:
                # Close dangling roll safely
                j = min(T - 1, max(i + 12, T - 1))
                out[i + 1 : j] = TOK_ROLL_CONT
                out[j] = TOK_ROLL_END

            # Pull roll end slightly earlier onto a clean 16th boundary if sitting on an odd 48th tick
            if j < T - 1 and (j % 3) != 0 and (j - (j % 3)) >= i + 12:
                new_j = j - (j % 3)
                out[new_j] = TOK_ROLL_END
                out[new_j + 1 : j + 1] = TOK_EMPTY
                j = new_j

            # Enforce post-roll clearance (>=12 ticks Easy/Normal, >=6 ticks Hard/Oni/Edit)
            colliding = [k for k in range(j + 1, min(T, j + min_roll_clear)) if out[k] != TOK_EMPTY]
            if colliding:
                # First try trimming the roll end earlier onto a clean 6-tick boundary if length remains >=12
                earliest_col = colliding[0]
                target_j = earliest_col - min_roll_clear
                target_j -= target_j % 3
                if target_j >= i + 12:
                    out[target_j] = TOK_ROLL_END
                    out[target_j + 1 : j + 1] = TOK_EMPTY
                    j = target_j
                else:
                    # Otherwise clear colliding non-roll hits right after the roll
                    for k in range(j + 1, min(T, j + min_roll_clear)):
                        if _is_hit(int(out[k])):
                            out[k] = TOK_EMPTY
            i = j + 1
        else:
            if out[i] in (TOK_ROLL_END, TOK_ROLL_CONT):
                out[i] = TOK_EMPTY
            i += 1

    # Ensure full-length songs have length-scaled musical specials (rolls + balloons) when enabled
    if config.drumroll_sensitivity > 0.05 and num_measures >= 32:
        roll_cnt = int(np.sum((out == TOK_ROLL_START) | (out == TOK_BIG_ROLL_START)))
        bal_cnt = int(np.sum(out == TOK_BALLOON_START))
        special_starts = list(np.where((out == TOK_ROLL_START) | (out == TOK_BIG_ROLL_START) | (out == TOK_BALLOON_START))[0])
        min_specials = max(2, min(10, int(round(num_measures / 48.0))))
        min_balloons = max(1, min(4, int(round(num_measures / 96.0)))) if diff_name in ("Normal", "Hard", "Oni") else 1
        if (roll_cnt + bal_cnt) < min_specials or (diff_name in ("Normal", "Hard", "Oni") and bal_cnt < min_balloons):
            # Candidate phrase-boundary bars: bar immediately before each Go-Go start, Go-Go ends, or 8-bar phrase ends
            cand_bars: List[int] = []
            for gs, ge in gogo_ranges:
                if gs - 1 >= 4:
                    cand_bars.append(gs - 1)
                if ge >= 8 and ge < num_measures - 3:
                    cand_bars.append(ge)
            for m in range(7, num_measures - 4, 8):
                if m not in cand_bars:
                    cand_bars.append(m)

            for m in cand_bars:
                if (roll_cnt + bal_cnt) >= min_specials and bal_cnt >= min_balloons:
                    break
                # At high BPM (>=170), prefer a 2-beat span (ticks 12..36 = 0.6s at 200 BPM) when clear,
                # falling back to 1-beat (ticks 24..36), always leaving >=1.0-beat clearance before next barline!
                e_t = m * ticks_per_meas + 36
                if bpm >= 170.0:
                    s_wide = m * ticks_per_meas + 12
                    wide_hits = int(np.sum((out[s_wide : e_t + 1] >= TOK_DON) & (out[s_wide : e_t + 1] <= TOK_BIG_KA)))
                    wide_clear = not np.any(_build_roll_mask(out[max(0, s_wide - 12) : min(T, e_t + min_roll_clear + 1)]))
                    s_t = s_wide if (wide_clear and wide_hits <= 5) else (m * ticks_per_meas + 24)
                else:
                    s_t = m * ticks_per_meas + 24
                if e_t + min_roll_clear >= T:
                    continue
                # Don't crowd existing specials (keep >= 8 bars apart)
                if any(abs(s_t - sp) < 8 * ticks_per_meas for sp in special_starts):
                    continue
                # Skip if already inside a roll
                if np.any(_build_roll_mask(out[max(0, s_t - 12) : min(T, e_t + min_roll_clear + 1)])):
                    continue
                # Prefer placing on bars where the tail isn't packed with dense 16th streams
                tail_hits = int(np.sum((out[s_t : e_t + 1] >= TOK_DON) & (out[s_t : e_t + 1] <= TOK_BIG_KA)))
                max_tail_hits = 5 if (e_t - s_t) >= 24 else 4
                if tail_hits > max_tail_hits:
                    continue
                use_tok = TOK_BALLOON_START if bal_cnt < min_balloons else TOK_ROLL_START
                out[s_t] = use_tok
                out[s_t + 1 : e_t] = TOK_ROLL_CONT
                out[e_t] = TOK_ROLL_END
                for k in range(e_t + 1, min(T, e_t + min_roll_clear)):
                    if _is_hit(int(out[k])):
                        out[k] = TOK_EMPTY
                special_starts.append(s_t)
                if use_tok == TOK_BALLOON_START:
                    bal_cnt += 1
                else:
                    roll_cnt += 1

    roll_mask = _build_roll_mask(out)

    # ------------------------------------------------------------------
    # Pass 2: Big-Note Clearance, Running-8th Guard, & Budget Cap
    # ------------------------------------------------------------------
    _enforce_big_note_clearance_and_budget(out, diff_name, big_cap, rms_t, ticks_per_meas)

    # Pass 2b: Oni/Edit phrase-landmark Big-Note accents when chart is ultra-sparse on accents (<1.5%)
    if (
        diff_name in ("Oni", "Edit")
        and num_measures >= 32
        and config.big_note_sensitivity >= 0.30
    ):
        hit_idx = np.where((out >= TOK_DON) & (out <= TOK_BIG_KA))[0]
        if len(hit_idx) >= 120:
            cur_big = int(np.sum((out == TOK_BIG_DON) | (out == TOK_BIG_KA)))
            if cur_big / float(len(hit_idx)) < 0.015:
                target_big = min(int(0.025 * len(hit_idx)), max(cur_big + 6, int(0.02 * len(hit_idx))))
                gogo_starts = {gs for gs, _ in gogo_ranges}
                hit_pos_map = {int(t_h): i_h for i_h, t_h in enumerate(hit_idx)}
                cands_b: List[Tuple[float, int]] = []
                for m_i in range(num_measures):
                    t_b1 = m_i * ticks_per_meas
                    if t_b1 >= T or out[t_b1] not in (TOK_DON, TOK_KA):
                        continue
                    hi_pos = hit_pos_map.get(t_b1)
                    if hi_pos is None:
                        continue
                    # Require clean >=0.5b post-clearance so 16th streams stay safe (Beat-1 pickups into 30.. are authentic!)
                    if hi_pos + 1 < len(hit_idx) and (int(hit_idx[hi_pos + 1]) - t_b1) < 6:
                        continue
                    if m_i in gogo_starts or (m_i % 4 == 0):
                        prio = (2.5 if m_i in gogo_starts else (1.0 if m_i % 8 == 0 else 0.4)) + float(rms_t[t_b1])
                        cands_b.append((prio, t_b1))
                cands_b.sort(reverse=True)
                for _, t_b1 in cands_b:
                    if cur_big >= target_big:
                        break
                    out[t_b1] = TOK_BIG_DON if out[t_b1] == TOK_DON else TOK_BIG_KA
                    cur_big += 1
                _enforce_big_note_clearance_and_budget(out, diff_name, big_cap, rms_t, ticks_per_meas)

    # ------------------------------------------------------------------
    # Pass 2c: Audio Self-Similarity Phrase & Chorus Symmetry (A-A-A-B)
    # ------------------------------------------------------------------
    c_prof = get_creativity_profile(getattr(config, "creativity", "Balanced"))
    _apply_audio_phrase_symmetry(
        out,
        diff_name,
        num_measures,
        audio_feats_np,
        gogo_ranges,
        ticks_per_meas,
        creativity=c_prof.name,
    )

    # ------------------------------------------------------------------
    # Pass 3: 16th-Note & 12th-Triplet Cluster Grammar (Hard & Oni / Edit)
    # ------------------------------------------------------------------
    hard_mix_bounds = _hard_mixed_ratio_bounds(c_prof.name, course_level) if diff_name == "Hard" else None
    allow_mixed_hard = hard_mix_bounds is not None
    _cleanup_and_form_triplets(
        out,
        num_measures,
        stems,
        triplet_beat_mask,
        diff_name,
        allow_mixed_hard=allow_mixed_hard,
        ticks_per_meas=ticks_per_meas,
    )
    roll_mask = _build_roll_mask(out)
    if diff_name == "Hard":
        # 3a. Cap len<=3, upgrade/clean 2-note 16ths into 3-note bursts, and preserve single-color on Lv<=6 (or allow 112/221/121 on Lv>=7)
        clusters = _find_16th_clusters(out)
        for cl in clusters:
            if len(cl) >= 4:
                # Keep first 3 notes, insert a 16th rest at index 3 to prevent len>=5 streams
                for drop_pos in range(3, len(cl), 4):
                    out[cl[drop_pos]] = TOK_EMPTY
            elif len(cl) == 2:
                t0, t1 = cl[0], cl[1]
                t2 = t1 + 3
                can_extend = (
                    t2 + 3 < T
                    and not roll_mask[t2]
                    and out[t2] == TOK_EMPTY
                    and out[t2 + 3] == TOK_EMPTY
                    and (t2 + 6 >= T or out[t2 + 6] not in (TOK_ROLL_START, TOK_BIG_ROLL_START, TOK_BALLOON_START))
                    and out[t1] not in (TOK_BIG_DON, TOK_BIG_KA)
                )
                if can_extend and float(flux[t2]) >= 0.45 * float(flux[t1]):
                    c0 = _color_of(int(out[t0]))
                    c1 = _color_of(int(out[t1]))
                    out[t0] = _with_color(int(out[t0]), c0)
                    out[t1] = _with_color(int(out[t1]), c1 if allow_mixed_hard else c0)
                    if allow_mixed_hard and c0 == c1 and float(high_t[t2] - low_t[t2]) * (1.0 if c0 == 0 else -1.0) > 0.06:
                        c2 = 1 - c0
                    else:
                        c2 = c0
                    out[t2] = TOK_DON if c2 == 0 else TOK_KA
                else:
                    # Trim the weaker off-16th note
                    drop_t = t1 if (t1 % 6) != 0 else t0
                    if out[drop_t] not in (TOK_BIG_DON, TOK_BIG_KA):
                        out[drop_t] = TOK_EMPTY

        # Enforce len <= 3 across all remaining Hard 16th clusters; enforce 100% single-color when Lv<=6
        cur_h_cls = _find_16th_clusters(out)
        for cl in cur_h_cls:
            if len(cl) >= 5:
                for drop_pos in range(3, len(cl), 4):
                    out[cl[drop_pos]] = TOK_EMPTY
                cl = cl[:3]
            if not allow_mixed_hard:
                col = _resolve_hard_cluster_color(out, cl, low_t, high_t)
                for t in cl:
                    out[t] = _with_color(int(out[t]), col)

        # Keep mixed-color Hard 16th combos inside the Creativity preset's target band
        _clamp_hard_mixed_16th_ratio(
            out,
            gogo_ranges,
            low_t,
            high_t,
            creativity=c_prof.name,
            course_level=course_level,
            ticks_per_meas=ticks_per_meas,
            allow_promote=True,
        )

        # Break any pre-existing Oni-style back-to-back 16th clusters across barlines (e.g. 1110 | 1110)
        _dechain_hard_16th_clusters(out, ticks_per_meas=ticks_per_meas, bpm=bpm)

        # Scale Hard multi-note 16th combos (1110 / 2220 / paired + Lv7+ 112/221) on audio peaks
        _enrich_hard_16th_combos(
            out,
            num_measures,
            gogo_ranges,
            flux,
            low_t,
            high_t,
            ticks_per_meas,
            bpm=bpm,
            allow_mixed=allow_mixed_hard,
            stems=stems,
        )

        # Enforce BPM-aware Hard continuous <=0.5b chain cap and phrase breathing room
        _enforce_hard_continuous_chain_cap(
            out, num_measures, gogo_ranges, flux, rms_t, ticks_per_meas=ticks_per_meas, bpm=bpm
        )

    elif diff_name in ("Oni", "Edit"):
        # 3b. Oni/Edit: convert excessive even-length 16th clusters (len 2, 4, 6) into crisp odd Namco clusters
        gogo_set = {m for s_m, e_m in gogo_ranges for m in range(s_m, e_m + 1)}
        clusters = _find_16th_clusters(out)
        if clusters:
            odd_cnt = sum(1 for cl in clusters if len(cl) % 2 == 1)
            total_cnt = len(clusters)
            odd_ratio = odd_cnt / float(total_cnt)
            if odd_ratio < 0.86:
                for cl in clusters:
                    if total_cnt <= 0:
                        break
                    odd_ratio = odd_cnt / float(total_cnt)
                    if odd_ratio >= 0.86:
                        break
                    if len(cl) == 2:
                        t0, t1 = cl[0], cl[1]
                        t2 = t1 + 3
                        in_gg = (t0 // ticks_per_meas) in gogo_set
                        can_extend = (
                            t2 + 3 < T
                            and not roll_mask[t2]
                            and out[t2] == TOK_EMPTY
                            and out[t2 + 3] == TOK_EMPTY
                            and out[t1] not in (TOK_BIG_DON, TOK_BIG_KA)
                        )
                        # Check if extending to t2 aligns well with audio flux, beat landing, or Go-Go energy
                        flux_thresh = 0.32 if in_gg else 0.45
                        if can_extend and (float(flux[t2]) >= flux_thresh * float(flux[t1]) or (t2 % 12) == 0):
                            c0 = _color_of(int(out[t0]))
                            c2 = 1 if (c0 == 0 and float(high_t[t2]) >= float(low_t[t2])) else (1 - c0)
                            out[t2] = TOK_DON if c2 == 0 else TOK_KA
                            odd_cnt += 1
                        elif total_cnt < max(12, int(round(0.16 * num_measures))) and odd_ratio >= 0.72:
                            # Keep sparse Oni 16th pickups intact when overall odd_ratio is already healthy
                            continue
                        elif (t1 % 6) != 0 and out[t1] not in (TOK_BIG_DON, TOK_BIG_KA) and float(flux[t1]) < 0.90 * float(flux[t0]):
                            out[t1] = TOK_EMPTY
                            total_cnt -= 1
                        elif (t0 % 6) != 0 and out[t0] not in (TOK_BIG_DON, TOK_BIG_KA) and (t0 % ticks_per_meas) != 0:
                            # Off-8th leading pickup into an 8th note: trim the weaker off-16th when odd_ratio is low
                            if odd_ratio < 0.78:
                                out[t0] = TOK_EMPTY
                                total_cnt -= 1
                        elif (t1 % 6) != 0 and out[t1] not in (TOK_BIG_DON, TOK_BIG_KA) and odd_ratio < 0.75:
                            out[t1] = TOK_EMPTY
                            total_cnt -= 1
                    elif len(cl) in (4, 6) and odd_ratio < 0.78:
                        # Turn even 4/6-note 16th runs into authentic 5/7-note compounds or crisp 3/5-note bursts
                        t_first, t_last = cl[0], cl[-1]
                        t_ext = t_last + 3
                        can_extend = (
                            t_ext + 3 < T
                            and not roll_mask[t_ext]
                            and out[t_ext] == TOK_EMPTY
                            and out[t_ext + 3] == TOK_EMPTY
                            and out[t_last] not in (TOK_BIG_DON, TOK_BIG_KA)
                        )
                        if can_extend and (float(flux[t_ext]) >= 0.35 * float(flux[t_last]) or (t_ext % 12) == 0):
                            c_prev = _color_of(int(out[t_last]))
                            c_ext = 1 - c_prev if (len(cl) >= 4 and _color_of(int(out[cl[-2]])) == c_prev) else c_prev
                            out[t_ext] = TOK_DON if c_ext == 0 else TOK_KA
                            odd_cnt += 1
                        elif (t_last % 6) != 0 and out[t_last] not in (TOK_BIG_DON, TOK_BIG_KA):
                            out[t_last] = TOK_EMPTY
                            odd_cnt += 1
                        elif (t_first % 6) != 0 and (t_first % ticks_per_meas) != 0 and out[t_first] not in (TOK_BIG_DON, TOK_BIG_KA):
                            out[t_first] = TOK_EMPTY
                            odd_cnt += 1

        # 3c. Balance Oni 16th-note same-color chunking & chain complex combos:
        #     - Keep mono-color clusters low (<=18% Balanced, <=14% Creative) by diversifying into DDK/DKK/KKD/DDKDD/DDKKD.
        #     - If too alternating (<50% same-color 16th transitions, e.g. DKDK jitter), chunk into DDK/KKD/DDKD!
        clusters = _find_16th_clusters(out)
        if len(clusters) >= 6:
            mono_clusters = [
                cl for cl in clusters if len({_color_of(int(out[t])) for t in cl}) == 1
            ]
            mono_ratio = len(mono_clusters) / float(len(clusters))
            oni_mono_trig = 0.14 if c_prof.name == "Creative" else (0.24 if c_prof.name == "Safe" else 0.18)
            oni_mono_targ = 0.08 if c_prof.name == "Creative" else (0.16 if c_prof.name == "Safe" else 0.12)
            if mono_ratio > oni_mono_trig:
                # Diversify excess monochromatic clusters into iconic compounds (wider pool in Creative mode)
                need_convert = int(round((mono_ratio - oni_mono_targ) * len(clusters)))
                motifs_2 = ((0, 1), (1, 0))
                motifs_3 = (
                    ((0, 0, 1), (0, 1, 1), (1, 1, 0), (1, 0, 0), (0, 1, 0), (1, 0, 1))
                    if c_prof.name == "Creative"
                    else ((0, 0, 1), (0, 1, 1), (1, 1, 0), (1, 0, 0))
                )
                motifs_4 = ((0, 0, 1, 1), (1, 1, 0, 0), (0, 1, 1, 0), (1, 0, 0, 1))
                motifs_5 = ((0, 0, 1, 0, 0), (0, 1, 1, 1, 0), (1, 1, 0, 1, 1), (0, 0, 1, 1, 0), (0, 0, 1, 0, 1))
                motifs_6 = ((0, 0, 1, 1, 0, 0), (1, 1, 0, 0, 1, 1), (0, 0, 1, 0, 0, 1))
                motifs_7 = ((0, 0, 1, 1, 0, 0, 1), (1, 1, 0, 0, 1, 1, 0), (0, 0, 0, 1, 1, 1, 0))
                conv = 0
                for cl in mono_clusters:
                    if conv >= need_convert:
                        break
                    m_len = len(cl)
                    if m_len == 2:
                        opts_m = motifs_2 if (cl[0] % ticks_per_meas) != 0 else ((0, 1),)
                        pat = _choose_stem_aligned_pattern(opts_m, cl, ka_bias, conv)
                    elif m_len == 3:
                        opts_m = tuple(p for p in motifs_3 if p[0] == 0) if (cl[0] % ticks_per_meas) == 0 else motifs_3
                        pat = _choose_stem_aligned_pattern(opts_m, cl, ka_bias, conv)
                    elif m_len == 4:
                        opts_m = tuple(p for p in motifs_4 if p[0] == 0) if (cl[0] % ticks_per_meas) == 0 else motifs_4
                        pat = _choose_stem_aligned_pattern(opts_m, cl, ka_bias, conv)
                    elif m_len == 5:
                        opts_m = tuple(p for p in motifs_5 if p[0] == 0) if (cl[0] % ticks_per_meas) == 0 else motifs_5
                        pat = _choose_stem_aligned_pattern(opts_m, cl, ka_bias, conv)
                    elif m_len == 6:
                        opts_m = tuple(p for p in motifs_6 if p[0] == 0) if (cl[0] % ticks_per_meas) == 0 else motifs_6
                        pat = _choose_stem_aligned_pattern(opts_m, cl, ka_bias, conv)
                    elif m_len == 7:
                        opts_m = tuple(p for p in motifs_7 if p[0] == 0) if (cl[0] % ticks_per_meas) == 0 else motifs_7
                        pat = _choose_stem_aligned_pattern(opts_m, cl, ka_bias, conv)
                    elif m_len >= 8:
                        c_start = 0 if (cl[0] % ticks_per_meas) == 0 else _color_of(int(out[cl[0]]))
                        pat = tuple((c_start + (k_i // 2)) % 2 for k_i in range(m_len))
                    else:
                        continue
                    for t, col in zip(cl, pat):
                        out[t] = _with_color(int(out[t]), col)
                    conv += 1

            # Check 16th-note same-color transition ratio; fix excessive DKDK alternation (<50%)
            t16_same = 0
            t16_tot = 0
            for cl in clusters:
                for k_i in range(1, len(cl)):
                    t16_tot += 1
                    if _color_of(int(out[cl[k_i]])) == _color_of(int(out[cl[k_i - 1]])):
                        t16_same += 1
            if t16_tot >= 10 and (t16_same / float(t16_tot)) < 0.50:
                target_same = int(np.ceil(0.56 * t16_tot))
                # Sort clusters by lowest internal same-color ratio first (most jittery DKDK clusters first!)
                scored_cls: List[Tuple[float, List[int]]] = []
                for cl in clusters:
                    n_tr = len(cl) - 1
                    if n_tr <= 0:
                        continue
                    s_tr = sum(
                        1 for k_i in range(1, len(cl)) if _color_of(int(out[cl[k_i]])) == _color_of(int(out[cl[k_i - 1]]))
                    )
                    if s_tr < n_tr:
                        scored_cls.append((s_tr / float(n_tr), cl))
                scored_cls.sort(key=lambda item: item[0])
                chunk_motifs = {
                    2: ((0, 0), (1, 1)),
                    3: ((0, 0, 1), (1, 1, 0)),
                    4: ((0, 0, 1, 1), (1, 1, 0, 0), (0, 0, 1, 0)),
                    5: ((0, 0, 1, 1, 0), (1, 1, 0, 0, 1), (0, 0, 0, 1, 1)),
                    7: ((0, 0, 1, 1, 0, 0, 1), (1, 1, 0, 0, 1, 1, 0)),
                }
                c_idx = 0
                for _, cl in scored_cls:
                    if t16_same >= target_same:
                        break
                    old_s = sum(
                        1 for k_i in range(1, len(cl)) if _color_of(int(out[cl[k_i]])) == _color_of(int(out[cl[k_i - 1]]))
                    )
                    m_len = len(cl)
                    if m_len in chunk_motifs:
                        opts = chunk_motifs[m_len]
                        c0 = _color_of(int(out[cl[0]]))
                        if (cl[0] % ticks_per_meas) == 0:
                            opts_f = tuple(p for p in opts if p[0] == 0) or opts
                        else:
                            opts_f = tuple(p for p in opts if p[0] == c0) or opts
                        pat = _choose_stem_aligned_pattern(opts_f, cl, ka_bias, c_idx)
                        new_s = sum(1 for k_i in range(1, m_len) if pat[k_i] == pat[k_i - 1])
                        if new_s > old_s:
                            for t, col in zip(cl, pat):
                                out[t] = _with_color(int(out[t]), col)
                            t16_same += new_s - old_s
                            c_idx += 1
                    elif m_len >= 6:
                        # Chunk arbitrary long alternating runs into 2-2 pairs (DDKKDD...)
                        c_start = 0 if (cl[0] % ticks_per_meas) == 0 else _color_of(int(out[cl[0]]))
                        pat_l = [(c_start + (k_i // 2)) % 2 for k_i in range(m_len)]
                        new_s = sum(1 for k_i in range(1, m_len) if pat_l[k_i] == pat_l[k_i - 1])
                        if new_s > old_s:
                            for t, col in zip(cl, pat_l):
                                out[t] = _with_color(int(out[t]), col)
                            t16_same += new_s - old_s

        # Chain complex combos in Oni Go-Go bars that currently have only a lone 3-note cluster,
        # scanning ALL non-colliding beat/off-beat slots and gating on real audio transient peaks
        pos_f_oni = flux[flux > 1e-4] if len(flux) > 0 else np.empty(0, dtype=np.float32)
        flux_ref_oni = float(np.percentile(pos_f_oni, 75)) if len(pos_f_oni) > 0 else 0.0
        if flux_ref_oni > 0.05 and len(gogo_set) > 0:
            clusters_now = _find_16th_clusters(out)
            bar_cls: Dict[int, List[List[int]]] = {}
            for cl in clusters_now:
                bar_cls.setdefault(cl[0] // ticks_per_meas, []).append(cl)
            chain_pats = ((0, 0, 1), (1, 1, 0), (0, 1, 1), (1, 0, 0), (0, 1, 0), (1, 0, 1))
            chained_cnt = 0
            for m in sorted(gogo_set):
                if m >= num_measures - 2 or _measure_has_triplets(out, m, ticks_per_meas):
                    continue
                m_cls = bar_cls.get(m, [])
                if len(m_cls) != 1 or len(m_cls[0]) != 3:
                    continue
                b = m * ticks_per_meas
                if np.any(roll_mask[b : min(T, b + ticks_per_meas)]):
                    continue
                if np.any((out[b : min(T, b + ticks_per_meas)] == TOK_BIG_DON) | (out[b : min(T, b + ticks_per_meas)] == TOK_BIG_KA)):
                    continue
                cl0 = m_cls[0]
                best_tc = -1
                best_sc = -1e9
                for cand_off in (0, 6, 12, 18, 24, 30, 36):
                    t_c = b + cand_off
                    if t_c + 9 >= T:
                        continue
                    if abs(t_c - cl0[0]) < 15:
                        continue
                    if any(_is_hit(int(out[k])) for k in range(max(0, t_c - 3), min(T, t_c + 10)) if (k - t_c) not in (0, 6)):
                        continue
                    f3, f6 = float(flux[t_c + 3]), float(flux[t_c + 6])
                    if max(f3, f6) < 0.34 * flux_ref_oni or (f3 + f6) < 0.45 * flux_ref_oni:
                        continue
                    sc_c = f3 + f6 + 0.4 * float(flux[t_c])
                    if sc_c > best_sc:
                        best_sc = sc_c
                        best_tc = t_c
                if best_tc < 0:
                    continue
                prev_end_col = _color_of(int(out[cl0[-1]]))
                opts = [p for p in chain_pats if (p[0] == 0 if (best_tc % ticks_per_meas) == 0 else p[0] != prev_end_col)] or list(chain_pats)
                pat_c = _choose_stem_aligned_pattern(opts, (best_tc, best_tc + 3, best_tc + 6), ka_bias, chained_cnt)
                for idx_p, col_p in enumerate(pat_c):
                    out[best_tc + 3 * idx_p] = TOK_DON if col_p == 0 else TOK_KA
                if best_tc + 9 < T and out[best_tc + 9] in (TOK_DON, TOK_KA):
                    out[best_tc + 9] = TOK_EMPTY
                chained_cnt += 1

        # Reinforce DDK -> D and KKD -> K exit-color contrast on standalone 8th landings (t_end + 6)
        clusters = _find_16th_clusters(out)
        cluster_ticks = {t for cl in clusters for t in cl}
        for cl in clusters:
            if len(cl) == 3:
                cols = [_color_of(int(out[t])) for t in cl]
                if cols in ([0, 0, 1], [1, 1, 0]):
                    land = cl[-1] + 6
                    if land < T and _is_hit(int(out[land])) and land not in cluster_ticks:
                        # Ensure no note between cl[-1] and land
                        if not any(_is_hit(int(out[k])) for k in range(cl[-1] + 1, land)):
                            desired = 1 - cols[-1]
                            out[land] = _with_color(int(out[land]), desired)

    # ------------------------------------------------------------------
    # Pass 3c: Oni/Edit Rhythmic & Odd-Cluster Enrichment when Transformer is overly flat
    # ------------------------------------------------------------------
    if diff_name in ("Oni", "Edit") and num_measures >= 24:
        _enrich_oni_rhythmic_variety(
            out,
            num_measures,
            gogo_ranges,
            flux,
            rms_t,
            low_t,
            high_t,
            end_tick=T,
            ticks_per_meas=ticks_per_meas,
            bpm=bpm,
            stems=stems,
        )

    # ------------------------------------------------------------------
    # Pass 4: Motif-Aware Beat-1 Don Anchoring & Oni Beat-4 vs Beat-2 Ka Balance
    # ------------------------------------------------------------------
    # 4a. Beat-1 Don anchoring: flip isolated/low-frequency Beat-1 Kas first; preserve coherent Ka-led motifs & Hard 16th clusters
    b1_hits = [m * ticks_per_meas for m in range(num_measures) if m * ticks_per_meas < T and _is_hit(int(out[m * ticks_per_meas]))]
    if b1_hits:
        b1_ka = [t for t in b1_hits if _color_of(int(out[t])) == 1]
        b1_don_ratio = 1.0 - len(b1_ka) / float(len(b1_hits))
        b1_trigger = 0.80 if diff_name in ("Oni", "Edit") else 0.74
        b1_target = 0.82 if diff_name in ("Oni", "Edit") else 0.76
        if b1_don_ratio < b1_trigger:
            hard_cl_map_b1: Dict[int, List[int]] = (
                {ct: cl for cl in _find_16th_clusters(out) for ct in cl} if diff_name == "Hard" else {}
            )

            def _b1_ka_flip_priority(t_b1: int) -> Tuple[int, float]:
                # 0 = isolated Beat-1 Ka (next hit within 12 ticks is Don or absent) -> flip first
                # 1 = Ka-led non-cluster motif (next hit within 12 ticks is also Ka) -> preserve
                # 2 = Beat-1 Ka inside a Hard 16th cluster (e.g. 2220) -> preserve last, flip whole cluster if needed
                if t_b1 in hard_cl_map_b1:
                    tier = 2
                else:
                    nxt_cols = [
                        _color_of(int(out[k]))
                        for k in range(t_b1 + 1, min(T, t_b1 + 13))
                        if _is_hit(int(out[k]))
                    ]
                    tier = 1 if (nxt_cols and nxt_cols[0] == 1) else 0
                return (tier, float(high_t[t_b1] - low_t[t_b1]))

            b1_ka.sort(key=_b1_ka_flip_priority)
            need = int(np.ceil(b1_target * len(b1_hits))) - (len(b1_hits) - len(b1_ka))
            for t in b1_ka[: max(0, need)]:
                if t in hard_cl_map_b1:
                    for ct in hard_cl_map_b1[t]:
                        out[ct] = _with_color(int(out[ct]), 0)
                else:
                    out[t] = _with_color(int(out[t]), 0)

    # 4b. Oni Beat-4 Ka vs Beat-2 Ka backbeat balance (fixes inverted Beat-2 Ka loops & starved Beat-4 Ka)
    if diff_name in ("Oni", "Edit"):
        clusters = _find_16th_clusters(out)
        cluster_ticks = {t for cl in clusters for t in cl}
        b2_hits = [m * ticks_per_meas + 12 for m in range(num_measures) if m * ticks_per_meas + 12 < T and _is_hit(int(out[m * ticks_per_meas + 12]))]
        b4_hits = [m * ticks_per_meas + 36 for m in range(num_measures) if m * ticks_per_meas + 36 < T and _is_hit(int(out[m * ticks_per_meas + 36]))]
        if b2_hits and b4_hits:
            b2_ka = [t for t in b2_hits if _color_of(int(out[t])) == 1]
            b4_ka = [t for t in b4_hits if _color_of(int(out[t])) == 1]
            r2 = len(b2_ka) / float(len(b2_hits))
            r4 = len(b4_ka) / float(len(b4_hits))
            # If Beat-4 Ka is starved (<32%) while below Beat-2 Ka, promote brightest non-cluster Beat-4 Dons to Ka
            if r4 < 0.32 and r4 < r2 + 0.02:
                b4_don_nc = [t for t in b4_hits if _color_of(int(out[t])) == 0 and t not in cluster_ticks]
                b4_don_nc.sort(key=lambda t: float(high_t[t] - low_t[t]), reverse=True)
                target_r4 = min(0.45, max(0.32, r2 + 0.04))
                n_prom = max(0, int(np.ceil(target_r4 * len(b4_hits))) - len(b4_ka))
                for t in b4_don_nc[:n_prom]:
                    out[t] = _with_color(int(out[t]), 1)
                b4_ka = [t for t in b4_hits if _color_of(int(out[t])) == 1]
                r4 = len(b4_ka) / float(len(b4_hits))
            # If Beat-2 Ka is abnormally high (>52%) or still exceeds Beat-4 Ka, rebalance Beat-2 Kas to Don
            if r2 > 0.52 or (r2 > r4 and r4 < 0.48):
                target_r2 = min(0.42, max(0.08, r4 - 0.03))
                n_flip = max(0, len(b2_ka) - int(round(target_r2 * len(b2_hits))))
                non_cl_b2 = [t for t in b2_ka if t not in cluster_ticks]
                non_cl_b2.sort(key=lambda t: float(high_t[t] - low_t[t]))
                cl_b2 = [t for t in b2_ka if t in cluster_ticks]
                cl_b2.sort(key=lambda t: float(high_t[t] - low_t[t]))
                for t in (non_cl_b2 + cl_b2)[:n_flip]:
                    out[t] = _with_color(int(out[t]), 0)

        # 4c. Oni/Edit 8th-note switch-color groove calibration (target 45%-74% so 8ths feel groovy, not jittery)
        clusters = _find_16th_clusters(out)
        cluster_ticks = {t for cl in clusters for t in cl}
        hit_idx_8 = np.where((out >= TOK_DON) & (out <= TOK_BIG_KA))[0]
        t8_pairs: List[Tuple[int, int]] = []
        for k_i in range(1, len(hit_idx_8)):
            tp, tc = int(hit_idx_8[k_i - 1]), int(hit_idx_8[k_i])
            if tc - tp == 6:
                t8_pairs.append((tp, tc))
        if len(t8_pairs) >= 10:
            sw_cnt = sum(1 for tp, tc in t8_pairs if _color_of(int(out[tp])) != _color_of(int(out[tc])))
            sw_ratio = sw_cnt / float(len(t8_pairs))
            if sw_ratio > 0.74:
                # Calm excessive 8th-note ping-pong jitter by pairing lowest-contrast non-cluster, non-Beat-1 8ths
                cands_calm: List[Tuple[float, int, int]] = []
                for tp, tc in t8_pairs:
                    cp, cc = _color_of(int(out[tp])), _color_of(int(out[tc]))
                    if cp == cc:
                        continue
                    if tc in cluster_ticks or (tc % ticks_per_meas) == 0:
                        continue
                    if out[tc] in (TOK_BIG_DON, TOK_BIG_KA):
                        continue
                    # Preserve Beat-4 Ka backbeat unless truly needed
                    b4_pen = 1.5 if (tc % ticks_per_meas) == 36 and cc == 1 else 0.0
                    contrast = abs(float(high_t[tc] - low_t[tc]) - float(high_t[tp] - low_t[tp]))
                    cands_calm.append((contrast + b4_pen, tp, tc))
                cands_calm.sort(key=lambda x: x[0])
                target_sw = int(round(0.68 * len(t8_pairs)))
                flipped_ticks: set[int] = set()
                for _, tp, tc in cands_calm:
                    if sw_cnt <= target_sw:
                        break
                    if tp in flipped_ticks or tc in flipped_ticks:
                        continue
                    cp = _color_of(int(out[tp]))
                    cc = _color_of(int(out[tc]))
                    if cp == cc:
                        continue
                    # Recompute local net switch delta (tp->tc and tc->tnext if 8th)
                    out[tc] = _with_color(int(out[tc]), cp)
                    flipped_ticks.add(tc)
                    sw_cnt = sum(1 for a, b in t8_pairs if _color_of(int(out[a])) != _color_of(int(out[b])))
            elif sw_ratio < 0.44:
                cands_liven: List[Tuple[float, int, int]] = []
                for tp, tc in t8_pairs:
                    cp, cc = _color_of(int(out[tp])), _color_of(int(out[tc]))
                    if cp != cc or tc in cluster_ticks or (tc % ticks_per_meas) == 0:
                        continue
                    if out[tc] in (TOK_BIG_DON, TOK_BIG_KA):
                        continue
                    contrast = abs(float(high_t[tc] - low_t[tc]) - float(high_t[tp] - low_t[tp]))
                    cands_liven.append((contrast, tp, tc))
                cands_liven.sort(key=lambda x: x[0], reverse=True)
                target_sw = int(round(0.50 * len(t8_pairs)))
                flipped_ticks = set()
                for _, tp, tc in cands_liven:
                    if sw_cnt >= target_sw:
                        break
                    if tp in flipped_ticks or tc in flipped_ticks:
                        continue
                    cp = _color_of(int(out[tp]))
                    out[tc] = _with_color(int(out[tc]), 1 - cp)
                    flipped_ticks.add(tc)
                    sw_cnt = sum(1 for a, b in t8_pairs if _color_of(int(out[a])) != _color_of(int(out[b])))

    # ------------------------------------------------------------------
    # Pass 5: Lower-Difficulty & Global Bar-Repetition Relief
    # ------------------------------------------------------------------
    if _relieve_bar_repetition(
        out,
        diff_name,
        num_measures,
        flux,
        low_t,
        high_t,
        big_cap,
        rms_t,
        ticks_per_meas=ticks_per_meas,
        bpm=bpm,
        gogo_ranges=gogo_ranges,
        creativity=c_prof.name,
        allow_mixed_hard=allow_mixed_hard,
        stems=stems,
    ) and diff_name == "Hard":
        _dechain_hard_16th_clusters(out, ticks_per_meas=ticks_per_meas, bpm=bpm)
        _enforce_hard_continuous_chain_cap(
            out, num_measures, gogo_ranges, flux, rms_t, ticks_per_meas=ticks_per_meas, bpm=bpm
        )

    # ------------------------------------------------------------------
    # Pass 5b: Phrase-Aware Monochrome Run Breaker (Eliminates boring 15-60 note Don walls)
    # ------------------------------------------------------------------
    # Flips a bright, non-Beat-1 2-to-3 note answering sub-phrase (or an entire Hard 16th cluster)
    # to the opposite color so call-and-response phrasing feels lively and authentic.
    same_cap = {"Easy": 10, "Normal": 9, "Hard": 8, "Oni": 7, "Edit": 7}.get(diff_name, 8)
    for _pass_iter in range(6):
        clusters_cur = _find_16th_clusters(out) if diff_name in ("Hard", "Oni", "Edit") else []
        cluster_by_tick: Dict[int, List[int]] = {}
        for cl in clusters_cur:
            for ct in cl:
                cluster_by_tick[ct] = cl

        hit_idx = np.where((out >= TOK_DON) & (out <= TOK_BIG_KA))[0]
        if len(hit_idx) <= same_cap:
            break

        # Find contiguous same-color runs (reset across rolls or >= 1 full empty bar)
        runs: List[Tuple[int, int, int]] = []  # (start_hi, end_hi_inclusive, color)
        r_start = 0
        r_col = _color_of(int(out[hit_idx[0]]))
        for k in range(1, len(hit_idx)):
            t_prev = int(hit_idx[k - 1])
            t_cur = int(hit_idx[k])
            c_cur = _color_of(int(out[t_cur]))
            has_roll_between = bool(np.any(roll_mask[t_prev + 1 : t_cur])) if t_cur > t_prev + 1 else False
            if c_cur == r_col and (t_cur - t_prev) <= ticks_per_meas and not has_roll_between:
                continue
            if (k - r_start) > same_cap:
                runs.append((r_start, k - 1, r_col))
            r_start = k
            r_col = c_cur
        if (len(hit_idx) - r_start) > same_cap:
            runs.append((r_start, len(hit_idx) - 1, r_col))

        if not runs:
            break

        changed_any = False
        for r_s, r_e, run_col in runs:
            opp_col = 1 - run_col
            pos = r_s
            while (r_e - pos + 1) > same_cap:
                # Target break window in the second half of the allowed run
                win_lo = pos + max(2, same_cap - 4)
                win_hi = min(r_e, pos + same_cap)

                best_span: Optional[List[int]] = None
                best_score = -1e9

                for cand_i in range(win_lo, win_hi + 1):
                    t0 = int(hit_idx[cand_i])
                    # Prefer whole Hard 16th cluster flip (preserves 100% single-color Hard 16ths!)
                    if diff_name == "Hard" and t0 in cluster_by_tick:
                        cl_ticks = cluster_by_tick[t0]
                        if cl_ticks[0] == t0 and (t0 % ticks_per_meas) != 0:
                            sc = 2.0 + float(np.mean([high_t[ct] - low_t[ct] for ct in cl_ticks]))
                            if sc > best_score:
                                best_score = sc
                                best_span = list(cl_ticks)
                            continue
                        if t0 in cluster_by_tick:
                            continue
                    # Avoid splitting Oni/Edit 16th clusters mid-cluster unless we flip the whole cluster
                    if diff_name in ("Oni", "Edit") and t0 in cluster_by_tick:
                        cl_ticks = cluster_by_tick[t0]
                        if cl_ticks[0] == t0 and len(cl_ticks) <= 3:
                            sc = 1.6 + float(np.mean([high_t[ct] - low_t[ct] for ct in cl_ticks]))
                            if sc > best_score:
                                best_score = sc
                                best_span = list(cl_ticks)
                        continue

                    # Prefer musical 2-note answering sub-phrase (KK instead of lonely single K!)
                    span = [t0]
                    if cand_i + 1 <= r_e:
                        t1 = int(hit_idx[cand_i + 1])
                        if (
                            (t1 - t0) <= 12
                            and (t1 % ticks_per_meas) != 0
                            and t1 not in cluster_by_tick
                            and not np.any(roll_mask[t0 + 1 : t1])
                        ):
                            span.append(t1)
                            # Optional 3-note answer on Normal/Hard when inside a tight 8th phrase
                            if diff_name in ("Normal", "Hard") and cand_i + 2 <= r_e:
                                t2 = int(hit_idx[cand_i + 2])
                                if (
                                    (t2 - t1) == (t1 - t0)
                                    and (t2 - t1) <= 6
                                    and (t2 % ticks_per_meas) != 0
                                    and t2 not in cluster_by_tick
                                    and not np.any(roll_mask[t1 + 1 : t2])
                                ):
                                    span.append(t2)

                    b1_pen = -3.0 if (t0 % ticks_per_meas) == 0 else 0.0
                    # Bonus for Beat 3 / Beat 4 answering positions
                    pos_in_bar = t0 % ticks_per_meas
                    beat_bonus = 0.6 if pos_in_bar in (24, 30, 36, 42) else (0.2 if pos_in_bar in (12, 18) else 0.0)
                    motif_bonus = 0.7 if len(span) >= 2 else 0.0
                    timbre = float(np.mean([high_t[ct] - low_t[ct] for ct in span]))
                    sc = b1_pen + beat_bonus + motif_bonus + timbre
                    if sc > best_score:
                        best_score = sc
                        best_span = span

                if best_span is None:
                    t_fb = int(hit_idx[win_hi])
                    if diff_name == "Hard" and t_fb in cluster_by_tick:
                        best_span = list(cluster_by_tick[t_fb])
                    else:
                        best_span = [t_fb]

                for ct in best_span:
                    out[ct] = _with_color(int(out[ct]), opp_col)
                changed_any = True

                # Advance past the last flipped tick in hit_idx
                last_flipped_t = max(best_span)
                nxt_pos = win_hi + 1
                for k_adv in range(pos, r_e + 1):
                    if int(hit_idx[k_adv]) > last_flipped_t:
                        nxt_pos = k_adv
                        break
                pos = max(pos + 1, nxt_pos)

        if not changed_any:
            break

    # ------------------------------------------------------------------
    # Pass 6: Pattern-Level Groove Grouping for Long Ping-Pong Chains (<= alt_cap)
    # ------------------------------------------------------------------
    _group_ping_pong_chains(out, diff_name, alt_cap, ticks_per_meas, low_t=low_t, high_t=high_t)

    # ------------------------------------------------------------------
    # Pass 7: Musical Finale Resolution (Strong Beat 1/3 Big Note + Closing Cadence)
    # ------------------------------------------------------------------
    if config.big_note_sensitivity > 0.01:
        _apply_musical_finale(
            out, diff_name, num_measures, rms_t, flux, low_t, high_t, big_cap, ticks_per_meas, allow_mixed_hard=allow_mixed_hard
        )

    # Final Hard mixed-16th ratio clamp so downstream passes (enrichment, repetition relief, finale) never drift
    if diff_name == "Hard":
        _clamp_hard_mixed_16th_ratio(
            out,
            gogo_ranges,
            low_t,
            high_t,
            creativity=c_prof.name,
            course_level=course_level,
            ticks_per_meas=ticks_per_meas,
            allow_promote=False,
        )

    return out


def _compute_course_gogo_lift(
    arr: np.ndarray,
    num_measures: int,
    gogo_set: set[int],
    ticks_per_meas: int = 48,
) -> Tuple[float, int, int, int, int]:
    """Compute exact evaluator-aligned Go-Go NPS lift and hit/active-bar counts."""
    T = len(arr)
    gg_hits = ng_hits = gg_bars = ng_bars = 0
    for m in range(num_measures):
        s_t = m * ticks_per_meas
        e_t = min(T, s_t + ticks_per_meas)
        seg = arr[s_t:e_t]
        h_cnt = int(np.sum((seg >= TOK_DON) & (seg <= TOK_BIG_KA)))
        has_roll = bool(np.any((seg >= TOK_ROLL_START) & (seg <= TOK_ROLL_CONT)))
        if m in gogo_set:
            gg_hits += h_cnt
            if h_cnt > 0 and not has_roll:
                gg_bars += 1
        else:
            ng_hits += h_cnt
            if h_cnt > 0 and not has_roll:
                ng_bars += 1
    if gg_bars < 2 or ng_bars < 2 or ng_hits <= 0:
        return 1.0, gg_hits, gg_bars, ng_hits, ng_bars
    lift = (gg_hits / float(gg_bars)) / (ng_hits / float(ng_bars))
    return lift, gg_hits, gg_bars, ng_hits, ng_bars


def _can_insert_clean_hit(
    arr: np.ndarray,
    roll_mask: np.ndarray,
    t: int,
    min_spacing: int,
    min_roll_clear: int,
    max_8th_chain: int = 0,
    ticks_per_meas: int = 48,
) -> bool:
    """Return True if inserting a regular hit at tick `t` preserves spacing, Big-Note, roll, triplet, and 8th-chain safety."""
    T = len(arr)
    if t < 0 or t >= T or arr[t] != TOK_EMPTY or roll_mask[t]:
        return False
    # Never mix 8th/16th off-beat insertions into a measure that already uses 12th-note triplets
    if (t % 12) != 0 and _measure_has_triplets(arr, t // ticks_per_meas, ticks_per_meas):
        return False
    # Check neighboring rolls
    r_lo = max(0, t - min_roll_clear)
    r_hi = min(T, t + 6)
    if np.any(roll_mask[r_lo:r_hi]):
        return False
    # Check spacing to adjacent hits
    h_lo = max(0, t - min_spacing + 1)
    h_hi = min(T, t + min_spacing)
    if np.any((arr[h_lo:h_hi] >= TOK_DON) & (arr[h_lo:h_hi] <= TOK_BIG_KA)):
        return False
    # Respect >=0.5b (6 ticks) post-clearance after any preceding Big Note
    b_lo = max(0, t - 5)
    if np.any((arr[b_lo:t] == TOK_BIG_DON) | (arr[b_lo:t] == TOK_BIG_KA)):
        return False
    # Respect >=0.5b pre-clearance before a finale Big Note
    nz = np.where((arr >= TOK_DON) & (arr <= TOK_BIG_KA))[0]
    if len(nz) > 0:
        last_t = int(nz[-1])
        if arr[last_t] in (TOK_BIG_DON, TOK_BIG_KA) and 0 < (last_t - t) < 6:
            return False
    # Optional consecutive <=0.5-beat (8th/16th) chain cap (prevents re-bridging breath gaps on Normal & Hard)
    if max_8th_chain > 0:
        chain_len = 1
        cur = t
        while True:
            prev_hit = -1
            for d in range(1, 7):
                cand = cur - d
                if cand < 0 or roll_mask[cand]:
                    break
                if _is_hit(int(arr[cand])):
                    prev_hit = cand
                    break
            if prev_hit < 0:
                break
            chain_len += 1
            cur = prev_hit
        cur = t
        while True:
            next_hit = -1
            for d in range(1, 7):
                cand = cur + d
                if cand >= T or roll_mask[cand]:
                    break
                if _is_hit(int(arr[cand])):
                    next_hit = cand
                    break
            if next_hit < 0:
                break
            chain_len += 1
            cur = next_hit
        if chain_len > max_8th_chain:
            return False
    return True


def _enrich_sparse_nongogo_bars(
    arr: np.ndarray,
    num_measures: int,
    gogo_set: set[int],
    bar_rms: np.ndarray,
    med_bar_rms: float,
    flux: np.ndarray,
    low_t: np.ndarray,
    high_t: np.ndarray,
    end_tick: int,
    ticks_per_meas: int = 48,
    trigger_lift: float = 1.44,
    target_lift: float = 1.40,
) -> bool:
    """Enrich sparse active non-Go-Go bars on audio peaks when Oni/Edit Go-Go lift is excessive."""
    lift, _, gg_b, _, ng_b = _compute_course_gogo_lift(arr, num_measures, gogo_set, ticks_per_meas)
    if gg_b < 2 or ng_b < 2 or lift <= trigger_lift:
        return False
    T = len(arr)
    roll_mask = _build_roll_mask(arr)
    cands_ng: List[Tuple[int, float, int]] = []
    med_flux_ng = float(np.median(flux[flux > 1e-4])) if np.any(flux > 1e-4) else 0.0
    for m_i in range(num_measures):
        if m_i in gogo_set:
            continue
        s_t = m_i * ticks_per_meas
        e_t = min(T, end_tick, s_t + ticks_per_meas)
        if s_t >= e_t or np.any(roll_mask[s_t:e_t]):
            continue
        seg = arr[s_t:e_t]
        h_cnt = int(np.sum((seg >= TOK_DON) & (seg <= TOK_BIG_KA)))
        # Only enrich active non-Go-Go bars that are sparse (1..5 hits) and carry real audio energy
        if h_cnt == 0 or h_cnt > 5:
            continue
        if med_bar_rms > 1e-4 and float(bar_rms[m_i]) < 0.28 * med_bar_rms:
            continue
        for ti in range(s_t, e_t, 6):
            if arr[ti] != TOK_EMPTY:
                continue
            if _is_protected_breath_slot(arr, ti, bar_rms, med_bar_rms, flux, med_flux_ng, ticks_per_meas):
                continue
            if med_flux_ng > 1e-4 and (ti % ticks_per_meas) != 0 and float(flux[ti]) < 0.35 * med_flux_ng:
                continue
            if not _can_insert_clean_hit(arr, roll_mask, ti, min_spacing=6, min_roll_clear=6):
                continue
            cands_ng.append((1 if (ti % 12) == 0 else 0, float(flux[ti]), ti))
    cands_ng.sort(reverse=True)
    changed = False
    for _, _, ti in cands_ng:
        lift, _, _, _, _ = _compute_course_gogo_lift(arr, num_measures, gogo_set, ticks_per_meas)
        if lift <= target_lift:
            break
        if not _can_insert_clean_hit(arr, roll_mask, ti, min_spacing=6, min_roll_clear=6):
            continue
        col = 0 if (ti % ticks_per_meas) == 0 else (1 if float(high_t[ti]) > float(low_t[ti]) else 0)
        arr[ti] = TOK_DON if col == 0 else TOK_KA
        changed = True
    return changed


def _run_light_safety_cleanup(
    out: np.ndarray,
    diff_name: str,
    num_measures: int,
    rms_t: np.ndarray,
    low_t: np.ndarray,
    high_t: np.ndarray,
    ticks_per_meas: int = 48,
    gogo_ranges: Optional[List[Tuple[int, int]]] = None,
    flux: Optional[np.ndarray] = None,
    bpm: float = 140.0,
) -> None:
    """Re-verify Normal/Hard chain caps, Beat-1 Don, Big-Note clearance/caps, monochrome runs, and anti-ping-pong."""
    T = len(out)
    big_cap = {"Easy": 0.20, "Normal": 0.14, "Hard": 0.10, "Oni": 0.08, "Edit": 0.06}.get(diff_name, 0.08)
    alt_cap = {"Easy": 5, "Normal": 5, "Hard": 6, "Oni": 7, "Edit": 9}.get(diff_name, 7)
    same_cap = {"Easy": 10, "Normal": 9, "Hard": 8, "Oni": 7, "Edit": 7}.get(diff_name, 8)

    # Hard BPM-aware continuous <=0.5b chain cap, back-to-back 16th de-chaining, & phrase breathing
    if diff_name == "Hard":
        _enforce_hard_continuous_chain_cap(
            out,
            num_measures,
            gogo_ranges or [],
            flux if flux is not None else rms_t,
            rms_t,
            ticks_per_meas=ticks_per_meas,
            bpm=bpm,
        )

    # Normal 8th-note chain safety cap (<= 4 consecutive 8th-note hits)
    if diff_name == "Normal":
        roll_mask_n = _build_roll_mask(out)
        hit_idx_n = np.where((out >= TOK_DON) & (out <= TOK_BIG_KA))[0]
        if len(hit_idx_n) > 4:
            last_h = int(hit_idx_n[-1])
            chain: List[int] = [int(hit_idx_n[0])]
            for k in range(1, len(hit_idx_n)):
                tp, tc = int(hit_idx_n[k - 1]), int(hit_idx_n[k])
                if (tc - tp) == 6 and not np.any(roll_mask_n[tp + 1 : tc]):
                    chain.append(tc)
                else:
                    chain = [tc]
                if len(chain) > 4:
                    drop_cands = [
                        t_c
                        for t_c in reversed(chain[1:])
                        if t_c != last_h
                        and (t_c % ticks_per_meas) != 0
                        and out[t_c] not in (TOK_BIG_DON, TOK_BIG_KA)
                    ]
                    if drop_cands:
                        drop_cands.sort(
                            key=lambda t_c: (
                                0 if (t_c % 12) == 6 else 1,
                                float(rms_t[t_c]) if t_c < len(rms_t) else 0.0,
                            )
                        )
                        drop_t = drop_cands[0]
                        out[drop_t] = TOK_EMPTY
                        idx_d = chain.index(drop_t)
                        chain = chain[idx_d + 1 :]

    _enforce_big_note_clearance_and_budget(out, diff_name, big_cap, rms_t, ticks_per_meas)

    # Beat-1 Don anchor floor (preserving Hard single-color 16th clusters intact)
    b1_hits = [m * ticks_per_meas for m in range(num_measures) if m * ticks_per_meas < T and _is_hit(int(out[m * ticks_per_meas]))]
    if b1_hits:
        b1_ka = [t for t in b1_hits if _color_of(int(out[t])) == 1]
        b1_trig = 0.78 if diff_name in ("Oni", "Edit") else 0.74
        b1_targ = 0.80 if diff_name in ("Oni", "Edit") else 0.76
        if (1.0 - len(b1_ka) / float(len(b1_hits))) < b1_trig:
            hard_cl_b1 = {ct: cl for cl in _find_16th_clusters(out) for ct in cl} if diff_name == "Hard" else {}
            b1_ka.sort(key=lambda t: (1 if t in hard_cl_b1 else 0, float(high_t[t] - low_t[t])))
            need = int(np.ceil(b1_targ * len(b1_hits))) - (len(b1_hits) - len(b1_ka))
            for t in b1_ka[: max(0, need)]:
                if t in hard_cl_b1:
                    for ct in hard_cl_b1[t]:
                        out[ct] = _with_color(int(out[ct]), 0)
                else:
                    out[t] = _with_color(int(out[t]), 0)

    # Anti-monochrome safety
    roll_mask = _build_roll_mask(out)
    clusters_cur = _find_16th_clusters(out) if diff_name in ("Hard", "Oni", "Edit") else []
    cluster_by_tick: Dict[int, List[int]] = {ct: cl for cl in clusters_cur for ct in cl}
    hit_idx = np.where((out >= TOK_DON) & (out <= TOK_BIG_KA))[0]
    run_len = 1
    for k in range(1, len(hit_idx)):
        tp, tc = int(hit_idx[k - 1]), int(hit_idx[k])
        if _color_of(int(out[tc])) == _color_of(int(out[tp])) and (tc - tp) <= ticks_per_meas and not np.any(roll_mask[tp + 1 : tc]):
            run_len += 1
            if run_len > same_cap and (tc % ticks_per_meas) != 0:
                opp = 1 - _color_of(int(out[tc]))
                if diff_name == "Hard" and tc in cluster_by_tick:
                    for ct in cluster_by_tick[tc]:
                        out[ct] = _with_color(int(out[ct]), opp)
                else:
                    out[tc] = _with_color(int(out[tc]), opp)
                run_len = 1
        else:
            run_len = 1

    # Pattern-level groove grouping for long alternating chains
    _group_ping_pong_chains(out, diff_name, alt_cap, ticks_per_meas, low_t=low_t, high_t=high_t)

    # Re-verify Finale Resolution Grammar (last non-empty event must remain 3/4/8 with >=0.5b pre-clearance)
    nonzero = np.where((out != TOK_EMPTY) & (out != TOK_ROLL_CONT))[0]
    if len(nonzero) > 0:
        last_t = int(nonzero[-1])
        if out[last_t] in (TOK_DON, TOK_KA):
            if len(nonzero) >= 2:
                prev_t = int(nonzero[-2])
                if (last_t - prev_t) < 6 and _is_hit(int(out[prev_t])):
                    for k_c in range(max(0, last_t - 5), last_t):
                        if _is_hit(int(out[k_c])):
                            out[k_c] = TOK_EMPTY
            out[last_t] = TOK_BIG_DON if out[last_t] == TOK_DON else TOK_BIG_KA
            _enforce_big_note_clearance_and_budget(out, diff_name, big_cap, rms_t, ticks_per_meas)


def _reconcile_ml_course_suite(
    polished_map: Dict[str, np.ndarray],
    ordered_difficulties: List[str],
    num_measures: int,
    audio_feats_np: np.ndarray,
    gogo_ranges: List[Tuple[int, int]],
    config: ChartConfig,
    ticks_per_meas: int = 48,
    bpm: float = 140.0,
    course_levels: Optional[Dict[str, int]] = None,
) -> Dict[str, np.ndarray]:
    """Reconcile cross-difficulty separation, active quiet-intro phrasing, and Go-Go NPS lift across courses.

    Operates strictly with general audio-flux & structural rules:
      1. Active Quiet-Intro Phrasing: if >=3 consecutive leading bars are completely empty immediately
         before sustained charting despite clear audio/vocal energy, add clean quarter/8th phrasing.
      2. Cross-Difficulty Note Ratios: keeps Easy/Oni in [0.18, 0.34], Normal/Oni in [0.31, 0.52],
         and Hard/Oni in [0.52, 0.74] via audio-flux-ranked additions/thinnings.
      3. Go-Go NPS Lift Balance: ensures positive Go-Go lift (>=1.07x) across all courses and prevents
         extreme Oni verse starvation (>1.45x) by enriching sparse active non-Go-Go bars on audio peaks.
    """
    if not polished_map or num_measures < 12:
        return polished_map

    sample_arr = next(iter(polished_map.values()))
    T = len(sample_arr)
    if T == 0:
        return polished_map

    stems = _extract_stem_signals(audio_feats_np, T)
    flux = stems.mus_flux
    rms_t = stems.rms_t
    ka_bias = stems.ka_bias
    low_t = np.maximum(0.0, -ka_bias).astype(np.float32) if stems.has_stems else stems.low_t
    high_t = np.maximum(0.0, ka_bias).astype(np.float32) if stems.has_stems else stems.high_t
    triplet_beat_mask = detect_triplet_beat_mask(flux, T, ticks_per_meas)

    gogo_set = {m for s_m, e_m in gogo_ranges for m in range(s_m, e_m + 1)}
    bar_rms = np.array(
        [
            float(np.mean(rms_t[m * ticks_per_meas : min(T, (m + 1) * ticks_per_meas)]))
            for m in range(num_measures)
        ],
        dtype=np.float32,
    )
    bar_mel_rms = (
        np.array(
            [
                float(
                    max(
                        np.mean(stems.vocals_rms[m * ticks_per_meas : min(T, (m + 1) * ticks_per_meas)]),
                        np.mean(stems.other_rms[m * ticks_per_meas : min(T, (m + 1) * ticks_per_meas)]),
                    )
                )
                for m in range(num_measures)
            ],
            dtype=np.float32,
        )
        if stems.has_stems
        else np.zeros(num_measures, dtype=np.float32)
    )
    modified: set[str] = set()
    med_bar_rms = float(np.median(bar_rms[bar_rms > 1e-4])) if np.any(bar_rms > 1e-4) else 0.0
    med_flux = float(np.median(flux[flux > 1e-4])) if np.any(flux > 1e-4) else 0.0

    # ------------------------------------------------------------------
    # 1. Per-Course Active Quiet-Intro Phrasing (prevents dead intros on Hard/Oni during active vocals/guitar)
    # ------------------------------------------------------------------
    ref_course = "Oni" if "Oni" in polished_map else ordered_difficulties[-1]
    ref_arr = polished_map[ref_course]
    intro_budgets = {"Easy": 2, "Normal": 3, "Hard": 5, "Oni": 6, "Edit": 6}
    beats_per_meas = max(1, ticks_per_meas // 12)
    for cname in ordered_difficulties:
        arr = polished_map[cname]
        first_ev_c = num_measures
        for m_i in range(num_measures):
            seg = arr[m_i * ticks_per_meas : min(T, (m_i + 1) * ticks_per_meas)]
            if np.any(seg != TOK_EMPTY):
                first_ev_c = m_i
                break
        if not (2 <= first_ev_c < num_measures - 8):
            continue

        active_rms_vals = bar_rms[first_ev_c:]
        med_active_rms = float(np.median(active_rms_vals)) if len(active_rms_vals) > 0 else 0.0
        if med_active_rms <= 1e-4:
            continue

        intro_active_bars: List[int] = []
        for m_i in range(first_ev_c - 1, -1, -1):
            bar_act = max(float(bar_rms[m_i]), float(bar_mel_rms[m_i]))
            if bar_act >= 0.22 * med_active_rms:
                intro_active_bars.append(m_i)
            else:
                break
        intro_active_bars.reverse()
        if len(intro_active_bars) < 2:
            continue

        roll_mask = _build_roll_mask(arr)
        is_en = cname in ("Easy", "Normal")
        min_sp = 12 if cname == "Easy" else 6
        min_rc = 12 if is_en else 6
        max_8th_intro = 3 if cname == "Normal" else (6 if cname == "Hard" else 0)
        base_budget = intro_budgets.get(cname, 3)

        for m_i in intro_active_bars:
            b_start = m_i * ticks_per_meas
            is_trip_bar = (
                len(triplet_beat_mask) >= (m_i + 1) * beats_per_meas
                and bool(np.any(triplet_beat_mask[m_i * beats_per_meas : (m_i + 1) * beats_per_meas]))
            )
            if is_en:
                grid_offs: Tuple[int, ...] = (0, 12, 24, 36) if cname == "Easy" else (0, 6, 12, 18, 24, 30, 36, 42)
            elif is_trip_bar:
                grid_offs = (0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44)
            else:
                grid_offs = (0, 6, 12, 18, 24, 30, 36, 42)

            budget_per_bar = base_budget
            if cname != ref_course and ref_arr is not arr:
                ref_seg = ref_arr[b_start : min(T, b_start + ticks_per_meas)]
                ref_hits = int(np.sum((ref_seg >= TOK_DON) & (ref_seg <= TOK_BIG_KA)))
                if ref_hits > 0:
                    cap_rel = max(1, ref_hits - 1) if cname == "Hard" else (max(1, ref_hits // 2) if cname == "Normal" else 2)
                    budget_per_bar = min(base_budget, cap_rel)

            placed = 0
            b1_act = max(float(rms_t[b_start]), float(stems.vocals_rms[b_start]) if stems.has_stems else 0.0, float(stems.other_rms[b_start]) if stems.has_stems else 0.0)
            if b1_act >= 0.16 * med_active_rms and _can_insert_clean_hit(arr, roll_mask, b_start, min_sp, min_rc, max_8th_chain=max_8th_intro, ticks_per_meas=ticks_per_meas):
                arr[b_start] = TOK_DON
                placed += 1

            rem_offs = sorted(
                [off for off in grid_offs if off != 0],
                key=lambda off: float(flux[b_start + off]) if (b_start + off) < T else 0.0,
                reverse=True,
            )
            for off in rem_offs:
                if placed >= budget_per_bar:
                    break
                t_pos = b_start + off
                if t_pos >= T:
                    continue
                t_act = max(float(rms_t[t_pos]), float(stems.vocals_rms[t_pos]) if stems.has_stems else 0.0, float(stems.other_rms[t_pos]) if stems.has_stems else 0.0)
                min_slot_sp = 4 if (is_trip_bar and (off % 12) in (4, 8)) else min_sp
                if (
                    t_act >= 0.16 * med_active_rms
                    and (med_flux <= 1e-4 or float(flux[t_pos]) >= 0.22 * med_flux)
                    and _can_insert_clean_hit(arr, roll_mask, t_pos, min_slot_sp, min_rc, max_8th_chain=max_8th_intro, ticks_per_meas=ticks_per_meas)
                ):
                    col = 0 if cname == "Easy" else _stem_color_for_tick(stems, t_pos, default=(1 if off in (24, 36) else 0))
                    arr[t_pos] = TOK_KA if col == 1 else TOK_DON
                    placed += 1
            if placed > 0:
                modified.add(cname)

    def _last_event_tick(arr_in: np.ndarray) -> int:
        nz_in = np.where((arr_in != TOK_EMPTY) & (arr_in != TOK_ROLL_CONT))[0]
        return int(nz_in[-1]) if len(nz_in) > 0 else T

    # Track each course's finale tick so suite insertions NEVER append regular hits past the finale!
    finale_ticks: Dict[str, int] = {cn: _last_event_tick(polished_map[cn]) for cn in ordered_difficulties}

    def _enforce_ratio_bounds() -> None:
        oni_a = polished_map.get("Oni")
        if oni_a is None:
            return
        o_cnt = int(np.sum((oni_a >= TOK_DON) & (oni_a <= TOK_BIG_KA)))
        if o_cnt < 60:
            return

        # 2a. Hard/Oni ceiling <= 0.74 and floor >= 0.52 (protecting vocal/melody breath rests!)
        if "Hard" in polished_map:
            h_arr = polished_map["Hard"]
            h_roll = _build_roll_mask(h_arr)
            h_hits = np.where((h_arr >= TOK_DON) & (h_arr <= TOK_BIG_KA))[0]
            h_cnt = len(h_hits)
            min_h = int(np.ceil(0.53 * o_cnt))
            max_h = int(0.73 * o_cnt)
            h_end = finale_ticks.get("Hard", T)
            if h_cnt > int(0.74 * o_cnt):
                h_clusters = {t for cl in _find_16th_clusters(h_arr) for t in cl}
                last_h = int(h_hits[-1])
                removable: List[Tuple[int, int, float, int]] = []
                for t in h_hits:
                    ti = int(t)
                    if ti == last_h or (ti % ticks_per_meas) == 0 or ti in h_clusters:
                        continue
                    if h_arr[ti] in (TOK_BIG_DON, TOK_BIG_KA):
                        continue
                    in_gg = 1 if (ti // ticks_per_meas) in gogo_set else 0
                    is_quarter = 1 if (ti % 12) == 0 else 0
                    removable.append((in_gg, is_quarter, float(flux[ti]), ti))
                removable.sort()
                need_drop = h_cnt - max_h
                for _, _, _, ti in removable[:need_drop]:
                    h_arr[ti] = TOK_EMPTY
                    modified.add("Hard")
            elif h_cnt < int(0.52 * o_cnt):
                cands_h_add: List[Tuple[int, int, float, int]] = []
                for ti in range(0, min(T, h_end), 6):
                    if h_arr[ti] != TOK_EMPTY or not _is_hit(int(oni_a[ti])):
                        continue
                    if _is_protected_breath_slot(h_arr, ti, bar_rms, med_bar_rms, flux, med_flux, ticks_per_meas):
                        continue
                    in_gg = 1 if (ti // ticks_per_meas) in gogo_set else 0
                    h_chain_cap = (12 if in_gg else 8) if bpm >= 180.0 else (14 if in_gg else 10)
                    if not _can_insert_clean_hit(h_arr, h_roll, ti, min_spacing=6, min_roll_clear=6, max_8th_chain=h_chain_cap):
                        continue
                    is_q = 1 if (ti % 12) == 0 else 0
                    cands_h_add.append((in_gg, is_q, float(flux[ti]), ti))
                cands_h_add.sort(reverse=True)
                for in_gg, _, _, ti in cands_h_add:
                    if h_cnt >= min_h:
                        break
                    h_chain_cap = (12 if in_gg else 8) if bpm >= 180.0 else (14 if in_gg else 10)
                    if not _can_insert_clean_hit(h_arr, h_roll, ti, min_spacing=6, min_roll_clear=6, max_8th_chain=h_chain_cap):
                        continue
                    col = 0 if (ti % ticks_per_meas) == 0 else _color_of(int(oni_a[ti]))
                    h_arr[ti] = TOK_DON if col == 0 else TOK_KA
                    h_cnt += 1
                    modified.add("Hard")

        # 2b. Normal/Oni floor >= 0.31 and ceiling <= 0.52 (protecting vocal/melody breath rests!)
        if "Normal" in polished_map:
            n_arr = polished_map["Normal"]
            n_roll = _build_roll_mask(n_arr)
            n_cnt = int(np.sum((n_arr >= TOK_DON) & (n_arr <= TOK_BIG_KA)))
            n_end = finale_ticks.get("Normal", T)
            min_n = int(np.ceil(0.32 * o_cnt))
            max_n = int(0.51 * o_cnt)
            if n_cnt < int(0.31 * o_cnt):
                src_arr = polished_map.get("Hard", oni_a)
                cands_add: List[Tuple[int, int, float, int]] = []
                for ti in range(0, min(T, n_end), 6):
                    if n_arr[ti] != TOK_EMPTY:
                        continue
                    if not (_is_hit(int(src_arr[ti])) or _is_hit(int(oni_a[ti]))):
                        continue
                    if _is_protected_breath_slot(n_arr, ti, bar_rms, med_bar_rms, flux, med_flux, ticks_per_meas):
                        continue
                    in_gg = 1 if (ti // ticks_per_meas) in gogo_set else 0
                    n_8th_cap = 4 if in_gg else 3
                    if not _can_insert_clean_hit(n_arr, n_roll, ti, min_spacing=6, min_roll_clear=12, max_8th_chain=n_8th_cap):
                        continue
                    is_q = 1 if (ti % 12) == 0 else 0
                    cands_add.append((in_gg, is_q, float(flux[ti]), ti))
                cands_add.sort(reverse=True)
                for in_gg, _, _, ti in cands_add:
                    if n_cnt >= min_n:
                        break
                    n_8th_cap = 4 if in_gg else 3
                    if not _can_insert_clean_hit(n_arr, n_roll, ti, min_spacing=6, min_roll_clear=12, max_8th_chain=n_8th_cap):
                        continue
                    src_tk = int(src_arr[ti]) if _is_hit(int(src_arr[ti])) else int(oni_a[ti])
                    col = 0 if (ti % ticks_per_meas) == 0 else _color_of(src_tk)
                    n_arr[ti] = TOK_DON if col == 0 else TOK_KA
                    n_cnt += 1
                    modified.add("Normal")
            elif n_cnt > int(0.52 * o_cnt):
                n_hits = np.where((n_arr >= TOK_DON) & (n_arr <= TOK_BIG_KA))[0]
                last_n = int(n_hits[-1])
                n_bar_cnts = np.array(
                    [int(np.sum((n_arr[m_i * ticks_per_meas : min(T, (m_i + 1) * ticks_per_meas)] >= TOK_DON) & (n_arr[m_i * ticks_per_meas : min(T, (m_i + 1) * ticks_per_meas)] <= TOK_BIG_KA))) for m_i in range(num_measures)],
                    dtype=np.int64,
                )
                removable = []
                for t in n_hits:
                    ti = int(t)
                    if ti == last_n or (ti % ticks_per_meas) == 0 or n_arr[ti] in (TOK_BIG_DON, TOK_BIG_KA):
                        continue
                    m_i = ti // ticks_per_meas
                    in_gg = 1 if m_i in gogo_set else 0
                    is_q = 1 if (ti % 12) == 0 else 0
                    # Prefer thinning 3+ hit bars before stripping 2-hit bars down to bare 1-hit bars
                    lone_pen = 1 if n_bar_cnts[m_i] <= 2 else 0
                    removable.append((in_gg, lone_pen, is_q, float(flux[ti]), ti))
                removable.sort()
                for _, _, _, _, ti in removable[: max(0, n_cnt - max_n)]:
                    n_arr[ti] = TOK_EMPTY
                    modified.add("Normal")

        # 2c. Easy/Oni floor >= 0.18 and ceiling <= 0.34 (protecting vocal/melody breath rests!)
        if "Easy" in polished_map:
            e_arr = polished_map["Easy"]
            e_roll = _build_roll_mask(e_arr)
            e_cnt = int(np.sum((e_arr >= TOK_DON) & (e_arr <= TOK_BIG_KA)))
            e_end = finale_ticks.get("Easy", T)
            min_e = int(np.ceil(0.19 * o_cnt))
            max_e = int(0.33 * o_cnt)
            if e_cnt < int(0.18 * o_cnt):
                src_arr = polished_map.get("Normal", oni_a)
                cands_add = []
                for ti in range(0, min(T, e_end), 12):
                    if e_arr[ti] != TOK_EMPTY:
                        continue
                    if not (_is_hit(int(src_arr[ti])) or _is_hit(int(oni_a[ti]))):
                        continue
                    if _is_protected_breath_slot(e_arr, ti, bar_rms, med_bar_rms, flux, med_flux, ticks_per_meas):
                        continue
                    if not _can_insert_clean_hit(e_arr, e_roll, ti, min_spacing=12, min_roll_clear=12):
                        continue
                    in_gg = 1 if (ti // ticks_per_meas) in gogo_set else 0
                    is_b13 = 1 if (ti % ticks_per_meas) in (0, 24) else 0
                    cands_add.append((in_gg, is_b13, float(flux[ti]), ti))
                cands_add.sort(reverse=True)
                for _, _, _, ti in cands_add:
                    if e_cnt >= min_e:
                        break
                    if not _can_insert_clean_hit(e_arr, e_roll, ti, min_spacing=12, min_roll_clear=12):
                        continue
                    col = 0 if (ti % ticks_per_meas) == 0 else (1 if (ti % ticks_per_meas) == 36 and float(high_t[ti]) > float(low_t[ti]) else 0)
                    e_arr[ti] = TOK_DON if col == 0 else TOK_KA
                    e_cnt += 1
                    modified.add("Easy")
            elif e_cnt > int(0.34 * o_cnt):
                e_hits = np.where((e_arr >= TOK_DON) & (e_arr <= TOK_BIG_KA))[0]
                last_e = int(e_hits[-1])
                e_bar_cnts = np.array(
                    [int(np.sum((e_arr[m_i * ticks_per_meas : min(T, (m_i + 1) * ticks_per_meas)] >= TOK_DON) & (e_arr[m_i * ticks_per_meas : min(T, (m_i + 1) * ticks_per_meas)] <= TOK_BIG_KA))) for m_i in range(num_measures)],
                    dtype=np.int64,
                )
                removable = []
                for t in e_hits:
                    ti = int(t)
                    if ti == last_e or (ti % ticks_per_meas) == 0 or e_arr[ti] in (TOK_BIG_DON, TOK_BIG_KA):
                        continue
                    m_i = ti // ticks_per_meas
                    in_gg = 1 if m_i in gogo_set else 0
                    # Avoid stripping 2-note bars down to bare 1-note bars while 3+ note bars remain
                    lone_pen = 1 if e_bar_cnts[m_i] <= 2 else 0
                    removable.append((in_gg, lone_pen, float(flux[ti]), ti))
                removable.sort()
                for _, _, _, ti in removable[: max(0, e_cnt - max_e)]:
                    e_arr[ti] = TOK_EMPTY
                    modified.add("Easy")

    # Finalize Oni Go-Go lift first so cross-difficulty ratios calibrate against Oni's final note count
    oni_arr = polished_map.get("Oni")
    if gogo_set and num_measures >= 24 and oni_arr is not None:
        if _enrich_sparse_nongogo_bars(
            oni_arr,
            num_measures,
            gogo_set,
            bar_rms,
            med_bar_rms,
            flux,
            low_t,
            high_t,
            finale_ticks.get("Oni", T),
            ticks_per_meas=ticks_per_meas,
        ):
            modified.add("Oni")

    _enforce_ratio_bounds()

    # ------------------------------------------------------------------
    # 3. Go-Go NPS Lift Bounds (>= 1.07x on all courses; <= 1.44x on Oni/Edit)
    # ------------------------------------------------------------------
    if gogo_set and num_measures >= 24:
        for cname in ordered_difficulties:
            arr = polished_map[cname]
            lift, gg_hits, gg_bars, ng_hits, ng_bars = _compute_course_gogo_lift(arr, num_measures, gogo_set, ticks_per_meas)
            if gg_bars < 2 or ng_bars < 2:
                continue
            roll_mask = _build_roll_mask(arr)
            is_en = cname in ("Easy", "Normal")
            min_sp = 12 if cname == "Easy" else 6
            min_rc = 12 if is_en else 6
            max_8th_gg = 4 if cname == "Normal" else ((12 if bpm >= 180.0 else 14) if cname == "Hard" else 0)

            # 3a. Lift too low (< 1.07x): enrich Go-Go bars on high-flux quarter/8th beats (before finale!)
            if lift < 1.07:
                step_stride = 12 if cname == "Easy" else 6
                c_end = finale_ticks.get(cname, T)
                src_next = (
                    polished_map.get("Normal", oni_arr) if cname == "Easy"
                    else (polished_map.get("Hard", oni_arr) if cname == "Normal" else oni_arr)
                )
                cands_gg: List[Tuple[int, float, int]] = []
                for m_i in sorted(gogo_set):
                    s_t = m_i * ticks_per_meas
                    e_t = min(T, c_end, s_t + ticks_per_meas)
                    if s_t >= e_t or np.any(roll_mask[s_t:e_t]):
                        continue
                    for ti in range(s_t, e_t, step_stride):
                        if arr[ti] != TOK_EMPTY:
                            continue
                        if _is_protected_breath_slot(arr, ti, bar_rms, med_bar_rms, flux, med_flux, ticks_per_meas):
                            continue
                        if not _can_insert_clean_hit(arr, roll_mask, ti, min_sp, min_rc, max_8th_chain=max_8th_gg):
                            continue
                        in_src = 1 if (src_next is not None and _is_hit(int(src_next[ti]))) else 0
                        cands_gg.append((in_src, float(flux[ti]), ti))
                cands_gg.sort(reverse=True)
                for _, _, ti in cands_gg:
                    lift, _, _, _, _ = _compute_course_gogo_lift(arr, num_measures, gogo_set, ticks_per_meas)
                    if lift >= 1.09:
                        break
                    if not _can_insert_clean_hit(arr, roll_mask, ti, min_sp, min_rc, max_8th_chain=max_8th_gg):
                        continue
                    if src_next is not None and _is_hit(int(src_next[ti])):
                        col = 0 if (ti % ticks_per_meas) == 0 else _color_of(int(src_next[ti]))
                    else:
                        col = 0 if (ti % ticks_per_meas) == 0 else (1 if float(high_t[ti]) > float(low_t[ti]) else 0)
                    arr[ti] = TOK_DON if col == 0 else TOK_KA
                    modified.add(cname)

            # 3b. Oni/Edit lift too high (> 1.44x): enrich sparse active non-Go-Go bars on audio peaks,
            #     and if still > 1.48x (e.g. genuinely quiet verse), trim lowest-flux off-beat Go-Go filler
            if cname in ("Oni", "Edit") and lift > 1.44:
                if _enrich_sparse_nongogo_bars(
                    arr,
                    num_measures,
                    gogo_set,
                    bar_rms,
                    med_bar_rms,
                    flux,
                    low_t,
                    high_t,
                    finale_ticks.get(cname, T),
                    ticks_per_meas=ticks_per_meas,
                ):
                    modified.add(cname)
                lift, _, _, _, _ = _compute_course_gogo_lift(arr, num_measures, gogo_set, ticks_per_meas)
                if lift > 1.48:
                    gg_cls = {t for cl in _find_16th_clusters(arr) for t in cl}
                    c_end = finale_ticks.get(cname, T)
                    gg_hits_all = np.where((arr >= TOK_DON) & (arr <= TOK_BIG_KA))[0]
                    last_gg_h = int(gg_hits_all[-1]) if len(gg_hits_all) > 0 else -1
                    gg_rem: List[Tuple[int, int, float, int]] = []
                    for t in gg_hits_all:
                        ti = int(t)
                        m_i = ti // ticks_per_meas
                        if m_i not in gogo_set or ti >= c_end or ti == last_gg_h:
                            continue
                        if (ti % ticks_per_meas) == 0 or ti in gg_cls or arr[ti] in (TOK_BIG_DON, TOK_BIG_KA):
                            continue
                        is_q = 1 if (ti % 12) == 0 else 0
                        is_8 = 1 if (ti % 6) == 0 else 0
                        gg_rem.append((is_q, is_8, float(flux[ti]), ti))
                    gg_rem.sort()
                    for _, _, _, ti in gg_rem:
                        lift, _, _, _, _ = _compute_course_gogo_lift(arr, num_measures, gogo_set, ticks_per_meas)
                        if lift <= 1.42:
                            break
                        arr[ti] = TOK_EMPTY
                        modified.add(cname)

    # Cross-course Hard 16th-combo density check against Oni's 16th cluster count
    c_prof_suite = get_creativity_profile(getattr(config, "creativity", "Balanced"))
    hard_level_suite = course_levels.get("Hard") if course_levels is not None else None
    allow_mixed_hard_suite = _hard_mixed_ratio_bounds(c_prof_suite.name, hard_level_suite) is not None
    if "Hard" in polished_map and oni_arr is not None:
        oni_c_cnt = len(_find_16th_clusters(oni_arr))
        if _enrich_hard_16th_combos(
            polished_map["Hard"],
            num_measures,
            gogo_ranges,
            flux,
            low_t,
            high_t,
            ticks_per_meas=ticks_per_meas,
            oni_cluster_count=oni_c_cnt,
            bpm=bpm,
            allow_mixed=allow_mixed_hard_suite,
            stems=stems,
        ) > 0:
            modified.add("Hard")

    # Post-reconcile bare-chain & rhythm-skeleton repetition relief (after thinning & Go-Go edits)
    big_caps = {"Easy": 0.20, "Normal": 0.14, "Hard": 0.10, "Oni": 0.08, "Edit": 0.06}
    for cname in ordered_difficulties:
        if _relieve_bar_repetition(
            polished_map[cname],
            cname,
            num_measures,
            flux,
            low_t,
            high_t,
            big_caps.get(cname, 0.08),
            rms_t,
            ticks_per_meas=ticks_per_meas,
            bpm=bpm,
            end_tick=finale_ticks.get(cname, T),
            gogo_ranges=gogo_ranges,
            creativity=c_prof_suite.name,
            allow_mixed_hard=(cname == "Hard" and allow_mixed_hard_suite),
            stems=stems,
        ):
            modified.add(cname)

    # Cross-course Oni rhythmic variety & 16th-cluster check against Hard (after Hard repetition relief!)
    if oni_arr is not None and num_measures >= 24:
        hard_c_cnt = len(_find_16th_clusters(polished_map["Hard"])) if "Hard" in polished_map else 0
        if _enrich_oni_rhythmic_variety(
            oni_arr,
            num_measures,
            gogo_ranges,
            flux,
            rms_t,
            low_t,
            high_t,
            end_tick=finale_ticks.get("Oni", T),
            ticks_per_meas=ticks_per_meas,
            hard_cluster_count=hard_c_cnt,
            bpm=bpm,
            stems=stems,
        ) > 0:
            modified.add("Oni")

    # Re-check cross-difficulty note ratios after Go-Go lift, enrichment & repetition edits (ensures Hard/Oni <= 0.74 etc.)
    _enforce_ratio_bounds()

    for cname in modified:
        _run_light_safety_cleanup(
            polished_map[cname],
            cname,
            num_measures,
            rms_t,
            low_t,
            high_t,
            ticks_per_meas,
            gogo_ranges=gogo_ranges,
            flux=flux,
            bpm=bpm,
        )

    # Final post-reconcile Hard mixed-16th ratio clamp (prevents enrichment / repetition relief from drifting below floor)
    if "Hard" in polished_map:
        if _clamp_hard_mixed_16th_ratio(
            polished_map["Hard"],
            gogo_ranges,
            low_t,
            high_t,
            creativity=c_prof_suite.name,
            course_level=hard_level_suite,
            ticks_per_meas=ticks_per_meas,
            allow_promote=False,
        ):
            _run_light_safety_cleanup(
                polished_map["Hard"],
                "Hard",
                num_measures,
                rms_t,
                low_t,
                high_t,
                ticks_per_meas,
                gogo_ranges=gogo_ranges,
                flux=flux,
                bpm=bpm,
            )

    return polished_map
