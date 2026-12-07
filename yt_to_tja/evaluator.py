"""Automated Official Namco Taiko Quality Rubric Evaluator (.tja).

Scores any `.tja` file against empirical benchmarks derived from 125 official Namco
Vocaloid charts (535 courses), covering:
  1. Syntax & Structural Hygiene (strict TJA validation + Nijiiro Shin-uchi inverse scoring)
  2. Cross-Difficulty Separation & Go-Go Bar Alignment
  3. Hard 16th-Note Single-Color Discipline
  4. Oni Ergonomics (Odd-length clusters, Dual-Speed 16th/8th Law, 3-note exit-color contrast)
  5. Beat-Position Anchoring (Beat-1 Don, Beat-4 Ka > Beat-2 Ka, Don/Ka progression)
  6. Physical Safety, Musical Cohesion & Finale Grammar (Big-Note & Roll clearance, Balloon HPS, Finale)

CLI usage:
    python -m yt_to_tja.evaluator path/to/chart.tja
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from yt_to_tja.validator import validate_tja


@dataclass
class RubricCheck:
    """Result of a single empirical Namco quality check."""

    name: str
    category: str
    passed: bool
    value: str
    target: str
    detail: str = ""


@dataclass
class CourseEvalMetrics:
    """Quantitative metrics extracted from a single course inside a `.tja` file."""

    course: str
    level: int = 0
    total_notes: int = 0
    avg_nps: float = 0.0
    don_ratio: float = 0.0
    big_note_ratio: float = 0.0
    big_post_clearance_ok_rate: float = 1.0
    big_offbeat_8th_ratio: float = 0.0
    roll_count: int = 0
    balloon_count: int = 0
    roll_post_clearance_1b_rate: float = 1.0
    roll_post_clearance_half_rate: float = 1.0
    max_balloon_hps: float = 0.0
    beat1_don_ratio: float = 0.0
    beat2_ka_ratio: float = 0.0
    beat4_ka_ratio: float = 0.0
    cluster16_total: int = 0
    cluster16_odd_ratio: float = 0.0
    cluster16_single_color_ratio: float = 0.0
    cluster16_len5plus_ratio: float = 0.0
    trans16_same_color_ratio: float = 0.0
    trans16_count: int = 0
    trans8_switch_color_ratio: float = 0.0
    trans8_count: int = 0
    exit_contrast_ratio: float = 0.0
    exit_contrast_samples: int = 0
    measure_repeat_rate: float = 0.0
    gogo_time_share: float = 0.0
    gogo_nps_lift: float = 1.0
    gogo_measures: set[int] = field(default_factory=set)
    finale_char: str = ""
    score_init_normal: int = 0
    score_init_shinuchi: int = 0
    active_measures: int = 0
    max_alt_chain: int = 0
    max_same_color_chain: int = 0
    big_in_running_8ths_ratio: float = 0.0
    max_big_notes_per_bar: int = 0
    max_big_notes_per_4bars: int = 0
    finale_big_pre_clearance_ok: bool = True
    finale_beat_in_meas: float = 0.0
    finale_strong_beat_ok: bool = True
    max_no_breath_streak: int = 0
    max_fast_chain: int = 0
    dominant_bpm: float = 0.0
    leading_blip_gap_bars: int = 0
    max_bare_single_streak: int = 0
    max_flat_quarter_rhythm_streak: int = 0
    max_outro_repeat_run: int = 0
    alternating_anchor_loop_len: int = 0
    unique_bar_ratio_outro: float = 1.0


@dataclass
class NamcoQualityReport:
    """Full rubric evaluation output for a `.tja` document."""

    score: float
    passed: bool
    checks: List[RubricCheck]
    courses: Dict[str, CourseEvalMetrics]

    def summary_markdown(self) -> str:
        status = "PASS" if self.passed else "NEEDS WORK"
        lines = [
            f"## Namco Quality Rubric Report — {self.score:.1f}/100 ({status})",
            "",
            "| Category | Check | Status | Measured | Target |",
            "| :--- | :--- | :---: | :---: | :---: |",
        ]
        for chk in self.checks:
            icon = "PASS" if chk.passed else "FAIL"
            lines.append(
                f"| {chk.category} | {chk.name} | {icon} | `{chk.value}` | `{chk.target}` |"
            )
        return "\n".join(lines)


def _canon_course(name: str) -> str:
    n = name.strip().lower()
    return {
        "0": "Easy",
        "easy": "Easy",
        "1": "Normal",
        "normal": "Normal",
        "2": "Hard",
        "hard": "Hard",
        "3": "Oni",
        "oni": "Oni",
        "4": "Edit",
        "edit": "Edit",
        "ura": "Edit",
    }.get(n, name.strip())


def _parse_tja_courses(tja_content: str) -> Tuple[float, Dict[str, CourseEvalMetrics]]:
    """Parse all courses in a `.tja` string into exact beat/time metrics."""
    base_bpm = 120.0
    courses_raw: List[Tuple[str, Dict[str, str], List[Tuple[str, ...]]]] = []
    cur_meta: Dict[str, str] = {}
    cur_stream: List[Tuple[str, ...]] = []
    cur_course = ""
    in_chart = False
    seen_course = False

    for raw in tja_content.splitlines():
        s = raw.strip()
        if not s or s.startswith("//"):
            continue
        if not s.upper().startswith("#LYRIC"):
            cpos = s.find("//")
            if cpos != -1:
                s = s[:cpos].strip()
        if not s:
            continue

        if not in_chart:
            if s.startswith("#"):
                if s.split(None, 1)[0].upper() == "#START":
                    in_chart = True
                    cur_stream = []
            elif ":" in s:
                k, v = s.split(":", 1)
                ku, vs = k.strip().upper(), v.strip()
                if ku == "BPM" and not seen_course:
                    try:
                        base_bpm = float(vs)
                    except ValueError:
                        pass
                elif ku == "COURSE":
                    seen_course = True
                    cur_course = _canon_course(vs)
                    cur_meta = {"COURSE": cur_course}
                elif seen_course:
                    cur_meta[ku] = vs
        else:
            if s.startswith("#"):
                parts = s.split(None, 1)
                cmd = parts[0].upper()
                arg = parts[1].strip() if len(parts) > 1 else ""
                if cmd == "#END":
                    in_chart = False
                    courses_raw.append((cur_course, dict(cur_meta), list(cur_stream)))
                else:
                    cur_stream.append(("CMD", cmd, arg))
            else:
                parts = s.replace(" ", "").split(",")
                for pi, part in enumerate(parts):
                    if part:
                        cur_stream.append(("DATA", part))
                    if pi < len(parts) - 1:
                        cur_stream.append(("COMMA",))

    results: Dict[str, CourseEvalMetrics] = {}
    for cname, meta, stream in courses_raw:
        m = _evaluate_single_course(cname, meta, stream, base_bpm)
        results[cname] = m
    return base_bpm, results


def _canonical_bar_str(raw_chars: str) -> str:
    """Compress equivalent rhythmic divisors (e.g. '1020' vs '10002000') to a canonical bar string."""
    n = len(raw_chars)
    if n <= 1:
        return raw_chars
    nz = [i for i, c in enumerate(raw_chars) if c != "0"]
    if not nz:
        return "0"
    step = n
    for pos in nz:
        step = math.gcd(step, pos)
        if step == 1:
            return raw_chars
    return raw_chars[::step]


def _evaluate_single_course(
    cname: str,
    meta: Dict[str, str],
    stream: List[Tuple[str, ...]],
    base_bpm: float,
) -> CourseEvalMetrics:
    metrics = CourseEvalMetrics(course=cname)
    lvl_s = meta.get("LEVEL", "0")
    metrics.level = int(lvl_s) if lvl_s.isdigit() else 0

    # Parse SCOREINIT (normal or normal,shinuchi)
    si_raw = meta.get("SCOREINIT", "")
    si_nums = [int(x) for x in re.findall(r"\d+", si_raw)]
    if si_nums:
        metrics.score_init_normal = si_nums[0]
        if len(si_nums) >= 2:
            metrics.score_init_shinuchi = si_nums[1]

    balloon_counts = [int(x) for x in re.findall(r"\d+", meta.get("BALLOON", ""))]

    # Group into measures
    measures: List[List[Tuple[str, ...]]] = []
    cur_m: List[Tuple[str, ...]] = []
    for item in stream:
        if item[0] == "COMMA":
            measures.append(cur_m)
            cur_m = []
        else:
            cur_m.append(item)

    bpm = base_bpm if base_bpm > 0 else 120.0
    num, den = 4.0, 4.0
    gogo = False
    t_sec = 0.0
    t_beat = 0.0

    # Timeline note dicts
    all_events: List[Dict[str, object]] = []
    nonempty_raws: List[str] = []
    bar_hit_sigs: List[Optional[str]] = []
    big_per_bar: List[int] = []
    bar_hit_counts: List[int] = []
    bar_has_any_event: List[bool] = []
    bare_single_flags: List[bool] = []
    flat_quarter_rhy_sigs: List[Optional[Tuple[int, ...]]] = []
    gogo_sec = 0.0
    nongogo_sec = 0.0
    gogo_active_sec = 0.0
    nongogo_active_sec = 0.0
    bpm_bar_counts: Dict[float, int] = {}

    for m_idx, items in enumerate(measures):
        raw_chars = "".join(it[1] for it in items if it[0] == "DATA")
        n_chars = len(raw_chars)

        # Leading #MEASURE & #GOGO before first DATA
        seen_data = False
        gogo_bar = gogo
        for it in items:
            if it[0] == "DATA":
                seen_data = True
                break
            if it[0] == "CMD":
                cmd, arg = it[1], it[2]
                if cmd == "#MEASURE":
                    mm = re.match(r"([0-9.]+)\s*/\s*([0-9.]+)", arg)
                    if mm:
                        num, den = float(mm.group(1)), float(mm.group(2))
                elif cmd == "#GOGOSTART":
                    gogo = True
                    gogo_bar = True
                elif cmd == "#GOGOEND":
                    gogo = False
                    gogo_bar = False
                elif cmd == "#BPMCHANGE":
                    try:
                        bpm = float(arg)
                    except ValueError:
                        pass

        meas_beats = 4.0 * (num / den)
        m_start_sec = t_sec
        bpm_bar_counts[bpm] = bpm_bar_counts.get(bpm, 0) + 1

        if n_chars == 0:
            dt_sec = meas_beats * 60.0 / bpm
            t_beat += meas_beats
            t_sec += dt_sec
        else:
            step_beat = meas_beats / float(n_chars)
            char_pos = 0
            started = False
            for it in items:
                if it[0] == "CMD":
                    if not started:
                        continue  # Already applied leading commands
                    cmd, arg = it[1], it[2]
                    if cmd == "#BPMCHANGE":
                        try:
                            bpm = float(arg)
                        except ValueError:
                            pass
                    elif cmd == "#GOGOSTART":
                        gogo = True
                    elif cmd == "#GOGOEND":
                        gogo = False
                elif it[0] == "DATA":
                    started = True
                    for ch in it[1]:
                        b_in_m = char_pos * step_beat
                        if ch != "0":
                            all_events.append(
                                {
                                    "t_sec": t_sec,
                                    "t_beat": t_beat,
                                    "beat_in_meas": b_in_m,
                                    "meas_beats": meas_beats,
                                    "ch": ch,
                                    "gogo": gogo,
                                }
                            )
                        t_beat += step_beat
                        t_sec += step_beat * 60.0 / bpm
                        char_pos += 1

        has_hits_in_bar = any(c in "1234" for c in raw_chars)
        has_roll_in_bar = any(c in "56789" for c in raw_chars)
        n_hits_bar = sum(1 for c in raw_chars if c in "1234")
        big_per_bar.append(sum(1 for c in raw_chars if c in "34"))
        bar_hit_counts.append(n_hits_bar)
        bar_has_any_event.append(has_hits_in_bar or has_roll_in_bar)
        bare_single_flags.append(n_hits_bar == 1 and not has_roll_in_bar)
        flat_rhy_sig: Optional[Tuple[int, ...]] = None
        if 2 <= n_hits_bar <= 4 and not has_roll_in_bar and n_chars > 0 and (4 % n_chars == 0 or n_chars % 4 == 0):
            hit_q_pos = []
            all_q = True
            for ci, ch in enumerate(raw_chars):
                if ch in "1234":
                    if (ci * 4) % n_chars != 0:
                        all_q = False
                        break
                    hit_q_pos.append((ci * 4) // n_chars)
            if all_q and hit_q_pos:
                flat_rhy_sig = tuple(hit_q_pos)
        flat_quarter_rhy_sigs.append(flat_rhy_sig)
        if has_hits_in_bar:
            nonempty_raws.append(raw_chars)
        bar_hit_sigs.append(_canonical_bar_str(raw_chars) if (has_hits_in_bar and not has_roll_in_bar) else None)
        bar_dur = t_sec - m_start_sec
        if gogo_bar:
            metrics.gogo_measures.add(m_idx)
            gogo_sec += bar_dur
            if has_hits_in_bar and not has_roll_in_bar:
                gogo_active_sec += bar_dur
        else:
            nongogo_sec += bar_dur
            if has_hits_in_bar and not has_roll_in_bar:
                nongogo_active_sec += bar_dur

    if bpm_bar_counts:
        metrics.dominant_bpm = max(bpm_bar_counts.items(), key=lambda kv: kv[1])[0]
    else:
        metrics.dominant_bpm = base_bpm if base_bpm > 0 else 120.0

    if big_per_bar:
        metrics.max_big_notes_per_bar = max(big_per_bar)
        if len(big_per_bar) <= 4:
            metrics.max_big_notes_per_4bars = sum(big_per_bar)
        else:
            metrics.max_big_notes_per_4bars = max(
                sum(big_per_bar[i : i + 4]) for i in range(len(big_per_bar) - 3)
            )

    # Detect isolated leading intro blips separated by >=4 empty bars before sustained charting starts
    if len(bar_has_any_event) >= 16:
        sustained_m: Optional[int] = None
        for m_i in range(len(bar_hit_counts)):
            win_end = min(len(bar_hit_counts), m_i + 4)
            active_hit_bars = sum(1 for k in range(m_i, win_end) if bar_hit_counts[k] > 0)
            total_win_hits = sum(bar_hit_counts[m_i:win_end])
            if bar_hit_counts[m_i] > 0 and (active_hit_bars >= 2 or total_win_hits >= 4):
                sustained_m = m_i
                break
        if sustained_m is not None and sustained_m > 0:
            active_idx = [m_i for m_i, has_ev in enumerate(bar_has_any_event) if has_ev]
            max_lead_gap = 0
            for pos_a, m_a in enumerate(active_idx):
                if m_a >= sustained_m:
                    break
                if pos_a + 1 < len(active_idx):
                    gap_bars = active_idx[pos_a + 1] - m_a - 1
                    if gap_bars > max_lead_gap:
                        max_lead_gap = gap_bars
            metrics.leading_blip_gap_bars = max_lead_gap

    metrics.active_measures = len(nonempty_raws)
    if nonempty_raws:
        from collections import Counter

        mc = Counter(nonempty_raws)
        rep = sum(cnt for cnt in mc.values() if cnt >= 2)
        metrics.measure_repeat_rate = rep / float(len(nonempty_raws))

    cur_bare = 0
    for is_bare in bare_single_flags:
        if is_bare:
            cur_bare += 1
            if cur_bare > metrics.max_bare_single_streak:
                metrics.max_bare_single_streak = cur_bare
        else:
            cur_bare = 0

    cur_fq = 0
    prev_fq: Optional[Tuple[int, ...]] = None
    for fq_sig in flat_quarter_rhy_sigs:
        if fq_sig is not None and fq_sig == prev_fq:
            cur_fq += 1
        elif fq_sig is not None:
            cur_fq = 1
            prev_fq = fq_sig
        else:
            cur_fq = 0
            prev_fq = None
        if cur_fq > metrics.max_flat_quarter_rhythm_streak:
            metrics.max_flat_quarter_rhythm_streak = cur_fq

    # Outro & mid-song loop / monotony metrics
    active_sigs = [s for s in bar_hit_sigs if s is not None]
    if len(active_sigs) >= 4:
        # Exclude the single closing finale bar when scoring outro monotony
        outro_pool = active_sigs[:-1] if len(active_sigs) >= 10 else active_sigs
        outro_len = max(8, int(round(0.30 * len(outro_pool))))
        outro_bars = outro_pool[-min(len(outro_pool), outro_len) :]
        if outro_bars:
            max_orun = cur_orun = 1
            for k_o in range(1, len(outro_bars)):
                if outro_bars[k_o] == outro_bars[k_o - 1]:
                    cur_orun += 1
                    if cur_orun > max_orun:
                        max_orun = cur_orun
                else:
                    cur_orun = 1
            metrics.max_outro_repeat_run = max_orun
            metrics.unique_bar_ratio_outro = len(set(outro_bars)) / float(len(outro_bars))

    # Alternating-anchor loop length (e.g. X, A, X, B, X, C, X -> 4 repeated lag-2 anchor hits)
    if len(bar_hit_sigs) >= 4:
        dp_alt = [0] * len(bar_hit_sigs)
        max_alt_anchor = 0
        for i_b, sig_b in enumerate(bar_hit_sigs):
            if sig_b is None:
                dp_alt[i_b] = 0
            elif i_b >= 2 and bar_hit_sigs[i_b - 2] == sig_b and bar_hit_sigs[i_b - 1] is not None:
                dp_alt[i_b] = (dp_alt[i_b - 2] if dp_alt[i_b - 2] > 0 else 1) + 1
            else:
                dp_alt[i_b] = 1
            if dp_alt[i_b] > max_alt_anchor:
                max_alt_anchor = dp_alt[i_b]
        metrics.alternating_anchor_loop_len = max_alt_anchor if max_alt_anchor >= 2 else 0

    if gogo_sec + nongogo_sec > 0:
        metrics.gogo_time_share = gogo_sec / (gogo_sec + nongogo_sec)

    if not all_events:
        return metrics

    metrics.finale_char = str(all_events[-1]["ch"])
    hits = [ev for ev in all_events if str(ev["ch"]) in ("1", "2", "3", "4")]
    if not hits:
        return metrics
    if metrics.finale_char in ("3", "4"):
        if len(hits) >= 2:
            metrics.finale_big_pre_clearance_ok = (float(hits[-1]["t_beat"]) - float(hits[-2]["t_beat"])) >= 0.48
        if abs(float(all_events[-1]["meas_beats"]) - 4.0) < 0.05:
            bm_fin = float(all_events[-1]["beat_in_meas"])
            metrics.finale_beat_in_meas = bm_fin
            metrics.finale_strong_beat_ok = (abs(bm_fin - 0.0) < 0.03) or (abs(bm_fin - 2.0) < 0.03)

    metrics.total_notes = len(hits)
    dur_play = max(float(hits[-1]["t_sec"]) - float(hits[0]["t_sec"]), 1.0)
    metrics.avg_nps = metrics.total_notes / dur_play

    gogo_hits = sum(1 for h in hits if h["gogo"])
    nongogo_hits = metrics.total_notes - gogo_hits
    if gogo_active_sec > 1.0 and nongogo_active_sec > 1.0 and nongogo_hits > 0:
        metrics.gogo_nps_lift = (gogo_hits / gogo_active_sec) / (nongogo_hits / nongogo_active_sec)
    elif gogo_sec > 1.0 and nongogo_sec > 1.0 and nongogo_hits > 0:
        metrics.gogo_nps_lift = (gogo_hits / gogo_sec) / (nongogo_hits / nongogo_sec)

    don_cnt = sum(1 for h in hits if str(h["ch"]) in ("1", "3"))
    big_cnt = sum(1 for h in hits if str(h["ch"]) in ("3", "4"))
    metrics.don_ratio = don_cnt / float(metrics.total_notes)
    metrics.big_note_ratio = big_cnt / float(metrics.total_notes)

    # Beat-position anchoring on 4/4 measures
    b1_tot = b1_don = b2_tot = b2_ka = b4_tot = b4_ka = 0
    big_off8 = 0
    for h in hits:
        if abs(float(h["meas_beats"]) - 4.0) > 0.05:
            continue
        bm = float(h["beat_in_meas"])
        ch = str(h["ch"])
        is_don = ch in ("1", "3")
        if abs(bm - 0.0) < 0.03:
            b1_tot += 1
            if is_don:
                b1_don += 1
        elif abs(bm - 1.0) < 0.03:
            b2_tot += 1
            if not is_don:
                b2_ka += 1
        elif abs(bm - 3.0) < 0.03:
            b4_tot += 1
            if not is_don:
                b4_ka += 1
        if ch in ("3", "4") and any(abs(bm - x) < 0.03 for x in (0.5, 1.5, 2.5, 3.5)):
            big_off8 += 1

    if b1_tot:
        metrics.beat1_don_ratio = b1_don / float(b1_tot)
    if b2_tot:
        metrics.beat2_ka_ratio = b2_ka / float(b2_tot)
    if b4_tot:
        metrics.beat4_ka_ratio = b4_ka / float(b4_tot)
    if big_cnt:
        metrics.big_offbeat_8th_ratio = big_off8 / float(big_cnt)

    # Big note post-clearance, running-8th intrusion check, max D-K-D-K ping-pong chain, 16th clusters, 8th/16th transitions
    big_checked = 0
    big_ok = 0
    big_in_8th_stream = 0
    t16_same = t16_tot = 0
    t8_sw = t8_tot = 0
    max_alt = cur_alt = 1
    max_same = cur_same = 1
    clusters16: List[List[int]] = []
    cur16: List[int] = [0]

    for i in range(len(hits)):
        ch = str(hits[i]["ch"])
        if ch in ("3", "4") and i + 1 < len(hits):
            big_checked += 1
            dt_next = float(hits[i + 1]["t_beat"]) - float(hits[i]["t_beat"])
            if dt_next >= 0.48:
                big_ok += 1
            # Detect weird Big Notes buried inside an uninterrupted running 8th stream (0.5b before AND 0.5b after),
            # excluding intentional Beat-1 downbeat smashes (e.g. Go-Go entry 30112010!)
            if i > 0 and abs(float(hits[i]["beat_in_meas"]) - 0.0) > 0.03:
                dt_prev = float(hits[i]["t_beat"]) - float(hits[i - 1]["t_beat"])
                if abs(dt_prev - 0.5) < 0.04 and abs(dt_next - 0.5) < 0.04:
                    big_in_8th_stream += 1
        if i == 0:
            continue
        dt = float(hits[i]["t_beat"]) - float(hits[i - 1]["t_beat"])
        c_prev = "D" if str(hits[i - 1]["ch"]) in ("1", "3") else "K"
        c_cur = "D" if ch in ("1", "3") else "K"
        if c_prev != c_cur and dt <= 1.05:
            cur_alt += 1
            if cur_alt > max_alt:
                max_alt = cur_alt
        else:
            cur_alt = 1
        if c_prev == c_cur and dt <= 4.05:
            cur_same += 1
            if cur_same > max_same:
                max_same = cur_same
        else:
            cur_same = 1
        if abs(dt - 0.5) < 0.03:
            t8_tot += 1
            if c_prev != c_cur:
                t8_sw += 1
        if abs(dt - 0.25) < 0.03:
            t16_tot += 1
            if c_prev == c_cur:
                t16_same += 1
            cur16.append(i)
        else:
            if len(cur16) >= 2:
                clusters16.append(cur16)
            cur16 = [i]
    if len(cur16) >= 2:
        clusters16.append(cur16)

    metrics.max_alt_chain = max_alt
    metrics.max_same_color_chain = max_same

    # Longest consecutive hit streak without a >=1.45-beat breathing rest or drumroll/balloon break,
    # and longest continuous <=0.5-beat (8th/16th) stamina chain
    max_nb = cur_nb = 0
    max_fast = cur_fast = 0
    last_hit_beat: Optional[float] = None
    for ev in all_events:
        ev_ch = str(ev["ch"])
        if ev_ch in ("5", "6", "7", "8", "9"):
            cur_nb = 0
            cur_fast = 0
            last_hit_beat = None
        elif ev_ch in ("1", "2", "3", "4"):
            tb = float(ev["t_beat"])
            if last_hit_beat is not None and (tb - last_hit_beat) < 1.45:
                cur_nb += 1
            else:
                cur_nb = 1
            if last_hit_beat is not None and (tb - last_hit_beat) <= 0.52:
                cur_fast += 1
            else:
                cur_fast = 1
            if cur_nb > max_nb:
                max_nb = cur_nb
            if cur_fast > max_fast:
                max_fast = cur_fast
            last_hit_beat = tb
    metrics.max_no_breath_streak = max_nb
    metrics.max_fast_chain = max_fast
    if big_checked:
        metrics.big_post_clearance_ok_rate = big_ok / float(big_checked)
        metrics.big_in_running_8ths_ratio = big_in_8th_stream / float(big_checked)
    metrics.trans16_count = t16_tot
    metrics.trans8_count = t8_tot
    if t16_tot:
        metrics.trans16_same_color_ratio = t16_same / float(t16_tot)
    if t8_tot:
        metrics.trans8_switch_color_ratio = t8_sw / float(t8_tot)

    metrics.cluster16_total = len(clusters16)
    if clusters16:
        odd_c = sum(1 for cl in clusters16 if len(cl) % 2 == 1)
        len5_c = sum(1 for cl in clusters16 if len(cl) >= 5)
        mono_c = 0
        exit_ok = 0
        exit_tot = 0
        for cl in clusters16:
            pat = "".join("D" if str(hits[idx]["ch"]) in ("1", "3") else "K" for idx in cl)
            if len(set(pat)) == 1:
                mono_c += 1
            if len(cl) == 3 and pat in ("DDK", "KKD"):
                nxt_i = cl[-1] + 1
                if nxt_i < len(hits):
                    gap_b = float(hits[nxt_i]["t_beat"]) - float(hits[cl[-1]]["t_beat"])
                    if abs(gap_b - 0.5) < 0.04:
                        nxt_c = "D" if str(hits[nxt_i]["ch"]) in ("1", "3") else "K"
                        exit_tot += 1
                        if nxt_c != pat[-1]:
                            exit_ok += 1
        metrics.cluster16_odd_ratio = odd_c / float(len(clusters16))
        metrics.cluster16_single_color_ratio = mono_c / float(len(clusters16))
        metrics.cluster16_len5plus_ratio = len5_c / float(len(clusters16))
        metrics.exit_contrast_samples = exit_tot
        if exit_tot:
            metrics.exit_contrast_ratio = exit_ok / float(exit_tot)

    # Rolls & Balloons / Kusudama clearance & HPS
    roll_gaps: List[float] = []
    b_idx = 0
    max_hps = 0.0
    for idx_e, ev in enumerate(all_events):
        ch = str(ev["ch"])
        if ch in ("5", "6", "7", "9"):
            if ch in ("5", "6"):
                metrics.roll_count += 1
            else:
                metrics.balloon_count += 1
            end_ev = None
            next_hit = None
            for k in range(idx_e + 1, len(all_events)):
                kch = str(all_events[k]["ch"])
                if kch == "8" and end_ev is None:
                    end_ev = all_events[k]
                elif end_ev is not None and kch in ("1", "2", "3", "4", "5", "6", "7", "9"):
                    next_hit = all_events[k]
                    break
            if end_ev is not None:
                if next_hit is not None:
                    roll_gaps.append(float(next_hit["t_beat"]) - float(end_ev["t_beat"]))
                if ch in ("7", "9") and b_idx < len(balloon_counts):
                    dur_s = float(end_ev["t_sec"]) - float(ev["t_sec"])
                    if dur_s > 0.05:
                        max_hps = max(max_hps, balloon_counts[b_idx] / dur_s)
                    b_idx += 1

    if roll_gaps:
        metrics.roll_post_clearance_1b_rate = sum(1 for g in roll_gaps if g >= 0.96) / float(len(roll_gaps))
        metrics.roll_post_clearance_half_rate = sum(1 for g in roll_gaps if g >= 0.48) / float(len(roll_gaps))
    metrics.max_balloon_hps = max_hps
    return metrics


def evaluate_tja_namco_quality(tja_content: str) -> NamcoQualityReport:
    """Evaluate a `.tja` document against the 125-song official Namco quality rubric."""
    checks: List[RubricCheck] = []
    syntax_errs = validate_tja(tja_content)
    checks.append(
        RubricCheck(
            name="Strict TJA Syntax",
            category="Hygiene",
            passed=len(syntax_errs) == 0,
            value=f"{len(syntax_errs)} errors",
            target="0 errors",
            detail="; ".join(syntax_errs[:3]),
        )
    )

    base_bpm, courses = _parse_tja_courses(tja_content)
    if not courses:
        return NamcoQualityReport(score=0.0, passed=False, checks=checks, courses=courses)

    # 1. Cross-Difficulty Separation & Go-Go Alignment
    oni = courses.get("Oni")
    if oni and oni.total_notes > 0:
        ratio_targets = {
            "Easy": (0.16, 0.36),
            "Normal": (0.28, 0.54),
            "Hard": (0.50, 0.78),
            "Edit": (1.10, 1.75),
        }
        for cname, (lo, hi) in ratio_targets.items():
            cm = courses.get(cname)
            if cm and cm.total_notes > 0:
                ratio = cm.total_notes / float(oni.total_notes)
                checks.append(
                    RubricCheck(
                        name=f"{cname}/Oni Note Ratio",
                        category="Scaling",
                        passed=(lo <= ratio <= hi),
                        value=f"{ratio:.2f}x",
                        target=f"{lo:.2f}x-{hi:.2f}x",
                    )
                )

        # Go-Go cross-difficulty alignment
        if oni.gogo_measures:
            overlaps = []
            for cname in ("Easy", "Normal", "Hard"):
                cm = courses.get(cname)
                if cm and cm.gogo_measures:
                    inter = len(oni.gogo_measures & cm.gogo_measures)
                    union = len(oni.gogo_measures | cm.gogo_measures)
                    if union > 0:
                        overlaps.append(inter / float(union))
            if overlaps:
                min_ov = min(overlaps)
                checks.append(
                    RubricCheck(
                        name="Cross-Course Go-Go Alignment",
                        category="Scaling",
                        passed=min_ov >= 0.90,
                        value=f"{min_ov:.1%}",
                        target=">=90%",
                    )
                )

        # Shin-uchi inverse SCOREINIT scaling (fewer notes -> higher SCOREINIT)
        easy = courses.get("Easy")
        if easy and easy.score_init_normal > 0 and oni.score_init_normal > 0:
            checks.append(
                RubricCheck(
                    name="Inverse Shin-uchi SCOREINIT",
                    category="Hygiene",
                    passed=easy.score_init_normal >= oni.score_init_normal,
                    value=f"Easy {easy.score_init_normal} vs Oni {oni.score_init_normal}",
                    target="Easy >= Oni",
                )
            )

    # 2. Hard Discipline
    hard = courses.get("Hard")
    if hard and hard.cluster16_total > 0:
        single_target = 0.65 if hard.level >= 7 else 0.88
        checks.append(
            RubricCheck(
                name="Hard Single-Color 16th Discipline",
                category="Hard Discipline",
                passed=hard.cluster16_single_color_ratio >= single_target,
                value=f"{hard.cluster16_single_color_ratio:.1%}",
                target=f">={single_target:.0%}",
            )
        )
        checks.append(
            RubricCheck(
                name="Hard Max 16th Cluster Cap (len>=5)",
                category="Hard Discipline",
                passed=hard.cluster16_len5plus_ratio <= 0.05,
                value=f"{hard.cluster16_len5plus_ratio:.1%}",
                target="<=5%",
            )
        )
    if hard and hard.active_measures >= 24 and (hard.level >= 5 or hard.total_notes >= 120):
        c16_per_bar = hard.cluster16_total / float(max(1, hard.active_measures))
        oni_c16_rate = (
            (oni.cluster16_total / float(max(1, oni.active_measures)))
            if (oni is not None and oni.active_measures > 0)
            else 0.0
        )
        high_tier_hard = (
            hard.level >= 7
            or base_bpm >= 165.0
            or oni_c16_rate >= 0.25
        )
        min_density = 0.16 if high_tier_hard else 0.10
        checks.append(
            RubricCheck(
                name="Hard 16th-Combo Density",
                category="Hard Discipline",
                passed=c16_per_bar >= min_density,
                value=f"{hard.cluster16_total} ({c16_per_bar:.1%}/bar)",
                target=f">={min_density:.0%}/bar",
            )
        )
        eff_hard_bpm = hard.dominant_bpm if hard.dominant_bpm > 0 else base_bpm
        fast_cap = 14 if eff_hard_bpm >= 180.0 else 16
        checks.append(
            RubricCheck(
                name="Hard Max Continuous 8th/16th Chain (<=0.5b)",
                category="Hard Discipline",
                passed=hard.max_fast_chain <= fast_cap,
                value=f"{hard.max_fast_chain} notes",
                target=f"<={fast_cap} notes",
            )
        )
        breath_cap = 44 if eff_hard_bpm >= 180.0 else 48
        checks.append(
            RubricCheck(
                name="Hard Phrase Breathing Room (Max <1.5b Streak)",
                category="Hard Discipline",
                passed=hard.max_no_breath_streak <= breath_cap,
                value=f"{hard.max_no_breath_streak} notes",
                target=f"<={breath_cap} notes",
            )
        )

    # 3. Oni Ergonomics
    if oni:
        if oni.active_measures >= 24 and oni.total_notes >= 120 and (
            oni.level >= 6 or base_bpm >= 145.0 or (hard is not None and hard.cluster16_total >= 10)
        ):
            min_oni_c16 = max(8, hard.cluster16_total if (hard is not None and hard.cluster16_total >= 10) else 8)
            checks.append(
                RubricCheck(
                    name="Oni 16th-Combo Phrasing Floor",
                    category="Oni Ergonomics",
                    passed=oni.cluster16_total >= min_oni_c16,
                    value=f"{oni.cluster16_total} clusters",
                    target=f">={min_oni_c16} clusters",
                )
            )
        if oni.cluster16_total >= 4:
            checks.append(
                RubricCheck(
                    name="Oni Odd-Length 16th Clusters",
                    category="Oni Ergonomics",
                    passed=oni.cluster16_odd_ratio >= 0.70,
                    value=f"{oni.cluster16_odd_ratio:.1%}",
                    target=">=70%",
                )
            )
        if oni.trans16_count >= 10:
            checks.append(
                RubricCheck(
                    name="Oni 16th Same-Color Chunking",
                    category="Oni Ergonomics",
                    passed=0.45 <= oni.trans16_same_color_ratio <= 0.78,
                    value=f"{oni.trans16_same_color_ratio:.1%}",
                    target="45%-78%",
                )
            )
        if oni.trans8_count >= 10:
            checks.append(
                RubricCheck(
                    name="Oni 8th Switch-Color Groove",
                    category="Oni Ergonomics",
                    passed=0.42 <= oni.trans8_switch_color_ratio <= 0.78,
                    value=f"{oni.trans8_switch_color_ratio:.1%}",
                    target="42%-78%",
                )
            )
        if oni.exit_contrast_samples >= 4:
            checks.append(
                RubricCheck(
                    name="Oni DDK/KKD Exit-Color Contrast",
                    category="Oni Ergonomics",
                    passed=oni.exit_contrast_ratio >= 0.60,
                    value=f"{oni.exit_contrast_ratio:.1%} (n={oni.exit_contrast_samples})",
                    target=">=60%",
                )
            )

    # 4. Beat Anchoring & Don/Ka Calibration
    for cname, cm in courses.items():
        if cm.total_notes >= 16:
            checks.append(
                RubricCheck(
                    name=f"{cname} Beat-1 Don Anchor",
                    category="Beat Anchoring",
                    passed=cm.beat1_don_ratio >= 0.70,
                    value=f"{cm.beat1_don_ratio:.1%}",
                    target=">=70%",
                )
            )
    if oni and oni.total_notes >= 40:
        checks.append(
            RubricCheck(
                name="Oni Beat-4 Ka Backbeat Bias",
                category="Beat Anchoring",
                passed=(oni.beat4_ka_ratio >= oni.beat2_ka_ratio - 0.03) or (oni.beat4_ka_ratio >= 0.45),
                value=f"B4={oni.beat4_ka_ratio:.1%} vs B2={oni.beat2_ka_ratio:.1%}",
                target="B4 >= B2 (or >=45%)",
            )
        )

    # 5. Physical Safety (Big-Note & Roll Clearance, Big-Note Density/Placement, Ping-Pong Cap, Balloon HPS)
    hps_caps = {"Easy": 6.5, "Normal": 8.5, "Hard": 11.5, "Oni": 14.5, "Edit": 16.0}
    big_density_caps = {"Easy": 0.22, "Normal": 0.16, "Hard": 0.11, "Oni": 0.085, "Edit": 0.065}
    alt_chain_caps = {"Easy": 6, "Normal": 6, "Hard": 7, "Oni": 8, "Edit": 10}
    same_color_caps = {"Easy": 16, "Normal": 14, "Hard": 12, "Oni": 10, "Edit": 10}
    for cname, cm in courses.items():
        if cm.total_notes >= 24:
            alt_cap = alt_chain_caps.get(cname, 8)
            checks.append(
                RubricCheck(
                    name=f"{cname} Anti-Ping-Pong Cap (D-K-D-K)",
                    category="Color Flow",
                    passed=cm.max_alt_chain <= alt_cap,
                    value=f"max {cm.max_alt_chain} notes",
                    target=f"<={alt_cap} notes",
                )
            )
            same_cap = same_color_caps.get(cname, 12)
            checks.append(
                RubricCheck(
                    name=f"{cname} Max Monochrome Run (D-D-D)",
                    category="Color Flow",
                    passed=cm.max_same_color_chain <= same_cap,
                    value=f"max {cm.max_same_color_chain} notes",
                    target=f"<={same_cap} notes",
                )
            )
        if cm.total_notes > 0 and cm.big_note_ratio > 0:
            checks.append(
                RubricCheck(
                    name=f"{cname} Big-Note Post-Clearance (>=0.5b)",
                    category="Physical Safety",
                    passed=cm.big_post_clearance_ok_rate >= 0.99,
                    value=f"{cm.big_post_clearance_ok_rate:.1%}",
                    target=">=99%",
                )
            )
            if cm.total_notes >= 60:
                b_cap = big_density_caps.get(cname, 0.12)
                checks.append(
                    RubricCheck(
                        name=f"{cname} Big-Note Budget Cap",
                        category="Big-Note Placement",
                        passed=cm.big_note_ratio <= b_cap,
                        value=f"{cm.big_note_ratio:.1%}",
                        target=f"<={b_cap:.1%}",
                    )
                )
            if cm.total_notes >= 40:
                checks.append(
                    RubricCheck(
                        name=f"{cname} Big-Note Local Burst Cap",
                        category="Big-Note Placement",
                        passed=(cm.max_big_notes_per_bar <= 2 and cm.max_big_notes_per_4bars <= 4),
                        value=f"max {cm.max_big_notes_per_bar}/bar, {cm.max_big_notes_per_4bars}/4-bars",
                        target="<=2/bar, <=4/4-bars",
                    )
                )
            if cname in ("Hard", "Oni") and cm.total_notes >= 60:
                checks.append(
                    RubricCheck(
                        name=f"{cname} No Big-Notes Buried in 8th Streams",
                        category="Big-Note Placement",
                        passed=cm.big_in_running_8ths_ratio <= 0.20,
                        value=f"{cm.big_in_running_8ths_ratio:.1%}",
                        target="<=20%",
                    )
                )
        if cname in ("Easy", "Normal") and (cm.roll_count + cm.balloon_count) > 0:
            checks.append(
                RubricCheck(
                    name=f"{cname} Roll Post-Clearance (>=1.0b)",
                    category="Physical Safety",
                    passed=cm.roll_post_clearance_1b_rate >= 0.95,
                    value=f"{cm.roll_post_clearance_1b_rate:.1%}",
                    target=">=95%",
                )
            )
        if cm.balloon_count > 0 and cm.max_balloon_hps > 0:
            cap = hps_caps.get(cname, 14.5)
            checks.append(
                RubricCheck(
                    name=f"{cname} Balloon Speed Ceiling",
                    category="Physical Safety",
                    passed=cm.max_balloon_hps <= cap,
                    value=f"{cm.max_balloon_hps:.1f} hps",
                    target=f"<={cap:.1f} hps",
                )
            )

    # 6. Musical Cohesion & Finale Grammar
    for cname, cm in courses.items():
        if cm.total_notes >= 8:
            checks.append(
                RubricCheck(
                    name=f"{cname} Finale Resolution (3/4/8)",
                    category="Finale & Cohesion",
                    passed=cm.finale_char in ("3", "4", "8"),
                    value=f"'{cm.finale_char}'",
                    target="3, 4, or 8",
                )
            )
            if cm.finale_char in ("3", "4"):
                checks.append(
                    RubricCheck(
                        name=f"{cname} Finale Big-Note Pre-Clearance (>=0.5b)",
                        category="Finale & Cohesion",
                        passed=cm.finale_big_pre_clearance_ok,
                        value="OK (>=0.5b)" if cm.finale_big_pre_clearance_ok else "CRAMPED (<0.5b)",
                        target=">=0.5b",
                    )
                )
                checks.append(
                    RubricCheck(
                        name=f"{cname} Finale Strong-Beat Landing (Beat 1/3)",
                        category="Finale & Cohesion",
                        passed=cm.finale_strong_beat_ok,
                        value=f"Beat {cm.finale_beat_in_meas + 1.0:.2f}",
                        target="Beat 1 or Beat 3",
                    )
                )
        if cm.active_measures >= 16:
            checks.append(
                RubricCheck(
                    name=f"{cname} Clean Intro Entry (No Isolated Blip)",
                    category="Finale & Cohesion",
                    passed=cm.leading_blip_gap_bars < 4,
                    value=f"{cm.leading_blip_gap_bars} empty bars" if cm.leading_blip_gap_bars > 0 else "clean",
                    target="<4 empty bars",
                )
            )
        if cname == "Easy" and cm.active_measures >= 16:
            checks.append(
                RubricCheck(
                    name="Easy Max Bare Single-Note Bar Streak",
                    category="Finale & Cohesion",
                    passed=cm.max_bare_single_streak <= 4,
                    value=f"{cm.max_bare_single_streak} bars",
                    target="<=4 bars",
                )
            )
        elif cname == "Normal" and cm.active_measures >= 24:
            checks.append(
                RubricCheck(
                    name="Normal Max Bare Single-Note Bar Streak",
                    category="Finale & Cohesion",
                    passed=cm.max_bare_single_streak <= 3,
                    value=f"{cm.max_bare_single_streak} bars",
                    target="<=3 bars",
                )
            )
        if cname in ("Normal", "Hard", "Oni") and cm.active_measures >= 24 and cm.total_notes >= 120:
            checks.append(
                RubricCheck(
                    name=f"{cname} Max Flat Quarter-Note Bar Streak",
                    category="Finale & Cohesion",
                    passed=cm.max_flat_quarter_rhythm_streak <= 5,
                    value=f"{cm.max_flat_quarter_rhythm_streak} bars",
                    target="<=5 bars",
                )
            )
        if cname in ("Easy", "Normal", "Hard") and cm.active_measures >= 24 and cm.total_notes >= (40 if cname == "Easy" else 80):
            run_cap = 5 if cname == "Easy" else 3
            alt_anchor_cap = 6 if cname == "Easy" else 4
            uniq_floor = 0.20 if cname == "Easy" else (0.35 if cname == "Normal" else 0.40)
            monotony_ok = (
                cm.max_outro_repeat_run <= run_cap
                and cm.alternating_anchor_loop_len <= alt_anchor_cap
                and cm.unique_bar_ratio_outro >= uniq_floor
            )
            checks.append(
                RubricCheck(
                    name=f"{cname} Anti-Monotony & Outro Variety",
                    category="Finale & Cohesion",
                    passed=monotony_ok,
                    value=f"run={cm.max_outro_repeat_run}, alt={cm.alternating_anchor_loop_len}, uniq={cm.unique_bar_ratio_outro:.0%}",
                    target=f"run<={run_cap}, alt<={alt_anchor_cap}, uniq>={uniq_floor:.0%}",
                )
            )
    if oni and oni.active_measures >= 24 and oni.gogo_measures:
        checks.append(
            RubricCheck(
                name="Oni Go-Go Time Share",
                category="Finale & Cohesion",
                passed=0.18 <= oni.gogo_time_share <= 0.58,
                value=f"{oni.gogo_time_share:.1%}",
                target="18%-58%",
            )
        )
        checks.append(
            RubricCheck(
                name="Oni Go-Go NPS Lift",
                category="Finale & Cohesion",
                passed=1.05 <= oni.gogo_nps_lift <= 1.50,
                value=f"{oni.gogo_nps_lift:.2f}x",
                target="1.05x-1.50x",
            )
        )

    passed_cnt = sum(1 for c in checks if c.passed)
    score = (100.0 * passed_cnt / float(len(checks))) if checks else 0.0
    all_passed = all(c.passed for c in checks)
    return NamcoQualityReport(score=score, passed=all_passed, checks=checks, courses=courses)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a .tja chart against the official Namco quality rubric.")
    parser.add_argument("tja_path", type=Path, help="Path to a .tja file to evaluate.")
    args = parser.parse_args(argv)
    text = args.tja_path.read_text(encoding="utf-8", errors="replace")
    report = evaluate_tja_namco_quality(text)
    print(report.summary_markdown())
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
