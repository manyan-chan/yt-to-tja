"""Robust OpenTaiko / TJAPlayer3 (.tja) parser and 12-ticks-per-beat grid quantizer."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from yt_to_tja.ml import (
    COURSE_TO_ID,
    GENRE_TO_ID,
    TICKS_PER_BEAT,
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

# Category folder prefix -> canonical genre name
CATEGORY_TO_GENRE: Dict[str, str] = {
    "01 Pop": "Pop",
    "02 Anime": "Anime",
    "03 Vocaloid": "Vocaloid",
    "04 Children and Folk": "Children and Folk",
    "05 Variety": "Variety",
    "06 Classical": "Classical",
    "07 Game Music": "Game Music",
    "09 Namco Original": "Namco Original",
}

EXCLUDE_CATEGORIES = {
    "08 Live Festival Mode",
    "10 Taiko Towers",
    "11 My Songs",
}

_RAW_COURSE_MAP: Dict[str, str] = {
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
    "5": "Tower",
    "tower": "Tower",
    "6": "Dan",
    "dan": "Dan",
}


@dataclass
class ParsedChart:
    """Single difficulty course quantized onto the 12-ticks-per-beat grid."""

    course: str
    course_id: int
    level: int
    tokens: np.ndarray          # int8 [T], values in 0..9
    gogo: np.ndarray            # uint8 [T], 0 or 1
    tick_times: np.ndarray      # float32 [T], exact audio timestamp in seconds
    tick_bpm: np.ndarray        # float32 [T], local BPM at each tick
    tick_in_beat: np.ndarray    # uint8 [T], 0..11
    beat_in_meas: np.ndarray    # uint8 [T], 0..7 (clipped)
    meas_mod4: np.ndarray       # uint8 [T], 0..3
    meas_len_ticks: np.ndarray  # uint8 [T], measure length in ticks (clipped to 255)
    measure_starts: np.ndarray  # int32 [M], start tick index of each measure
    num_notes: int
    has_branch: bool = False


@dataclass
class ParsedSong:
    """All valid standard courses parsed from a single .tja file."""

    tja_path: Path
    audio_path: Path
    title: str
    subtitle: str
    genre: str
    genre_id: int
    base_bpm: float
    offset: float
    charts: List[ParsedChart] = field(default_factory=list)


def normalize_title_key(title: str) -> str:
    """Normalize song title for deduplicating train/val/test splits across remixes/edits."""
    s = title.lower().strip()
    s = re.sub(r"\(.*?\)|\[.*?\]|（.*?）|【.*?】", "", s)
    s = re.sub(r"[^a-z0-9\u3040-\u30ff\u4e00-\u9fff]+", "", s)
    return s or title.lower().strip()


def _read_text_auto(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp932", "shift_jis"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


def _infer_genre(tja_path: Path, header_genre: str) -> str:
    # Check parent directory category first (OpenTaiko Hub folder convention)
    for part in tja_path.parts:
        if part in CATEGORY_TO_GENRE:
            return CATEGORY_TO_GENRE[part]
    g = header_genre.strip().lower()
    if "pop" in g or "j-pop" in g:
        return "Pop"
    if "anime" in g:
        return "Anime"
    if "vocaloid" in g:
        return "Vocaloid"
    if "child" in g or "folk" in g or "kids" in g:
        return "Children and Folk"
    if "classic" in g:
        return "Classical"
    if "game" in g:
        return "Game Music"
    if "namco" in g:
        return "Namco Original"
    if "variety" in g:
        return "Variety"
    return "Unknown"


def _map_tja_char(ch: str) -> int:
    if ch == "0":
        return TOK_EMPTY
    if ch == "1":
        return TOK_DON
    if ch == "2":
        return TOK_KA
    if ch in ("3", "A", "a"):
        return TOK_BIG_DON
    if ch in ("4", "B", "b"):
        return TOK_BIG_KA
    if ch == "5":
        return TOK_ROLL_START
    if ch == "6":
        return TOK_BIG_ROLL_START
    if ch in ("7", "9"):  # Map Kusudama ('9') to Balloon start
        return TOK_BALLOON_START
    if ch == "8":
        return TOK_ROLL_END
    return TOK_EMPTY


def _parse_single_course(
    course_name: str,
    level: int,
    base_bpm: float,
    offset: float,
    lines: Sequence[str],
) -> Optional[ParsedChart]:
    if course_name not in COURSE_TO_ID:
        return None
    if base_bpm <= 0 or not math.isfinite(base_bpm):
        return None

    # First pass: resolve #BRANCHSTART cleanly (prefer Master #M if present, else #N)
    has_branch = any(ln.upper().startswith("#BRANCHSTART") for ln in lines)
    resolved_lines: List[str] = []
    if has_branch:
        # Collect branch blocks and pick #M (or #E or #N) per block
        idx = 0
        n_ln = len(lines)
        while idx < n_ln:
            up = lines[idx].upper()
            if up.startswith("#BRANCHSTART"):
                idx += 1
                sections: Dict[str, List[str]] = {"N": [], "E": [], "M": []}
                cur_sec = "N"
                while idx < n_ln:
                    u2 = lines[idx].upper()
                    if u2.startswith("#BRANCHEND"):
                        idx += 1
                        break
                    if u2 == "#N" or u2.startswith("#N "):
                        cur_sec = "N"
                    elif u2 == "#E" or u2.startswith("#E "):
                        cur_sec = "E"
                    elif u2 == "#M" or u2.startswith("#M "):
                        cur_sec = "M"
                    else:
                        sections[cur_sec].append(lines[idx])
                    idx += 1
                # Prefer Master for Oni/Edit/Hard, Normal for Easy/Normal
                order = ("M", "E", "N") if course_name in ("Hard", "Oni", "Edit") else ("N", "E", "M")
                chosen_sec = next((sections[k] for k in order if sections[k]), [])
                resolved_lines.extend(chosen_sec)
            else:
                resolved_lines.append(lines[idx])
                idx += 1
    else:
        resolved_lines = list(lines)

    # Second pass: integrate exact timing and quantize each measure to 12 ticks/beat
    t_sec = -offset
    bpm = float(base_bpm)
    meas_num = 4.0
    meas_den = 4.0
    gogo = False
    pending_delay = 0.0

    # Buffer items inside current measure: (raw_char, bpm_at_char, gogo_at_char, delay_before)
    buf: List[Tuple[str, float, bool, float]] = []

    tokens_list: List[int] = []
    gogo_list: List[int] = []
    times_list: List[float] = []
    bpm_list: List[float] = []
    tib_list: List[int] = []
    bim_list: List[int] = []
    mm4_list: List[int] = []
    mlen_list: List[int] = []
    measure_starts: List[int] = []

    meas_idx = 0

    def flush_measure() -> None:
        nonlocal t_sec, pending_delay, meas_idx, buf
        beats_in_meas = 4.0 * (meas_num / max(1e-6, meas_den))
        raw_ticks = beats_in_meas * TICKS_PER_BEAT

        if not buf:
            # Silent empty measure (just ",")
            t_sec += pending_delay
            pending_delay = 0.0
            meas_dur = beats_in_meas * (60.0 / max(1.0, bpm))
            if raw_ticks < 3.0:
                # Skip tiny empty gimmick spacers (< 1/4 beat) while preserving exact t_sec
                t_sec += meas_dur
                return
            ticks_m = max(1, int(round(raw_ticks)))
            if ticks_m > 192:
                # Guard against absurd gimmick measures (e.g. 64/4)
                t_sec += meas_dur
                return
            measure_starts.append(len(tokens_list))
            dt = meas_dur / ticks_m
            clamped_mlen = min(255, ticks_m)
            for ti in range(ticks_m):
                tokens_list.append(TOK_EMPTY)
                gogo_list.append(1 if gogo else 0)
                times_list.append(t_sec + ti * dt)
                bpm_list.append(bpm)
                tib_list.append(ti % TICKS_PER_BEAT)
                bim_list.append(min(7, ti // TICKS_PER_BEAT))
                mm4_list.append(meas_idx % 4)
                mlen_list.append(clamped_mlen)
            t_sec += meas_dur
            meas_idx += 1
            return

        # Compute exact per-slot start times inside this measure
        n_slots = len(buf)
        slot_times = np.empty(n_slots, dtype=np.float64)
        slot_bpms = np.empty(n_slots, dtype=np.float64)
        slot_gogos = np.empty(n_slots, dtype=np.uint8)
        slot_toks = np.empty(n_slots, dtype=np.int8)

        cur_t = t_sec
        beats_per_slot = beats_in_meas / float(n_slots)
        for k, (ch, sbpm, sgogo, sdel) in enumerate(buf):
            cur_t += sdel
            slot_times[k] = cur_t
            slot_bpms[k] = sbpm
            slot_gogos[k] = 1 if sgogo else 0
            slot_toks[k] = _map_tja_char(ch)
            cur_t += beats_per_slot * (60.0 / max(1.0, sbpm))

        # Any trailing pending delay after last char before comma
        cur_t += pending_delay
        pending_delay = 0.0
        meas_end_t = cur_t

        has_any_note = bool(np.any(slot_toks != TOK_EMPTY))
        if (raw_ticks < 3.0 and not has_any_note) or raw_ticks > 192.0:
            t_sec = meas_end_t
            buf = []
            return

        ticks_m = max(1, int(round(raw_ticks)))
        measure_starts.append(len(tokens_list))

        m_toks = np.zeros(ticks_m, dtype=np.int8)
        m_gogos = np.zeros(ticks_m, dtype=np.uint8)
        m_times = np.empty(ticks_m, dtype=np.float64)
        m_bpms = np.empty(ticks_m, dtype=np.float64)

        # Interpolate tick timestamps & local BPM across the measure accurately
        slot_pos = np.arange(n_slots + 1, dtype=np.float64) / float(n_slots)
        slot_t_ext = np.append(slot_times, meas_end_t)
        tick_pos = np.arange(ticks_m, dtype=np.float64) / float(ticks_m)
        m_times = np.interp(tick_pos, slot_pos, slot_t_ext)
        slot_idx_for_tick = np.clip(np.floor(tick_pos * n_slots).astype(np.int32), 0, n_slots - 1)
        m_bpms = slot_bpms[slot_idx_for_tick]
        m_gogos = slot_gogos[slot_idx_for_tick]

        # Quantize non-empty note slots onto ticks_m
        for k in range(n_slots):
            tok = int(slot_toks[k])
            if tok == TOK_EMPTY:
                continue
            ti = int(round(k * ticks_m / float(n_slots)))
            ti = max(0, min(ticks_m - 1, ti))
            if m_toks[ti] == TOK_EMPTY:
                m_toks[ti] = tok
            else:
                # Resolve rare 32nd-note collision onto nearest adjacent free tick if possible
                placed = False
                for delta in (1, -1):
                    cand = ti + delta
                    if 0 <= cand < ticks_m and m_toks[cand] == TOK_EMPTY:
                        m_toks[cand] = tok
                        placed = True
                        break
                if not placed and tok == TOK_ROLL_END:
                    m_toks[ti] = tok

        clamped_mlen = min(255, ticks_m)
        tokens_list.extend(m_toks.tolist())
        gogo_list.extend(m_gogos.tolist())
        times_list.extend(m_times.tolist())
        bpm_list.extend(m_bpms.tolist())
        for ti in range(ticks_m):
            tib_list.append(ti % TICKS_PER_BEAT)
            bim_list.append(min(7, ti // TICKS_PER_BEAT))
            mm4_list.append(meas_idx % 4)
            mlen_list.append(clamped_mlen)

        t_sec = meas_end_t
        meas_idx += 1
        buf = []

    for line in resolved_lines:
        up = line.upper()
        if up.startswith("#BPMCHANGE"):
            parts = line.split(None, 1)
            if len(parts) == 2:
                try:
                    val = float(parts[1].strip())
                    if 10.0 <= val <= 1000.0:
                        bpm = val
                except ValueError:
                    pass
        elif up.startswith("#MEASURE"):
            parts = line.split(None, 1)
            if len(parts) == 2 and "/" in parts[1]:
                try:
                    a, b = parts[1].strip().split("/", 1)
                    na, nb = float(a), float(b)
                    if na > 0 and nb > 0:
                        meas_num, meas_den = na, nb
                except ValueError:
                    pass
        elif up.startswith("#DELAY"):
            parts = line.split(None, 1)
            if len(parts) == 2:
                try:
                    pending_delay += float(parts[1].strip())
                except ValueError:
                    pass
        elif up.startswith("#GOGOSTART"):
            gogo = True
        elif up.startswith("#GOGOEND"):
            gogo = False
        elif up.startswith("#"):
            continue
        else:
            for ch in line:
                if ch == ",":
                    flush_measure()
                elif ch in "0123456789ABCDEFabcdef":
                    buf.append((ch, bpm, gogo, pending_delay))
                    pending_delay = 0.0

    if not tokens_list:
        return None

    # Third pass: enforce strict roll/balloon state machine (5/6/7 -> 9* -> 8)
    tok_arr = np.array(tokens_list, dtype=np.int8)
    in_roll = False
    for i in range(len(tok_arr)):
        t = int(tok_arr[i])
        if not in_roll:
            if t in (TOK_ROLL_START, TOK_BIG_ROLL_START, TOK_BALLOON_START):
                in_roll = True
            elif t == TOK_ROLL_END:
                tok_arr[i] = TOK_EMPTY
        else:
            if t == TOK_EMPTY:
                tok_arr[i] = TOK_ROLL_CONT
            elif t == TOK_ROLL_END:
                in_roll = False
            elif t in (TOK_ROLL_START, TOK_BIG_ROLL_START, TOK_BALLOON_START):
                # Close previous roll cleanly on prior tick if possible
                if i > 0 and tok_arr[i - 1] == TOK_ROLL_CONT:
                    tok_arr[i - 1] = TOK_ROLL_END
                in_roll = True
            else:
                # Hit note inside unclosed roll: close roll on previous tick
                if i > 0 and tok_arr[i - 1] == TOK_ROLL_CONT:
                    tok_arr[i - 1] = TOK_ROLL_END
                elif i > 0 and tok_arr[i - 1] in (TOK_ROLL_START, TOK_BIG_ROLL_START, TOK_BALLOON_START):
                    tok_arr[i - 1] = TOK_EMPTY
                in_roll = False

    if in_roll:
        # Close dangling roll at end of chart
        if tok_arr[-1] == TOK_ROLL_CONT:
            tok_arr[-1] = TOK_ROLL_END
        else:
            tok_arr[-1] = TOK_EMPTY

    num_notes = int(np.sum((tok_arr >= TOK_DON) & (tok_arr <= TOK_BIG_KA)))
    if num_notes < 8:
        return None

    return ParsedChart(
        course=course_name,
        course_id=COURSE_TO_ID[course_name],
        level=max(1, min(10, int(level))),
        tokens=tok_arr,
        gogo=np.array(gogo_list, dtype=np.uint8),
        tick_times=np.array(times_list, dtype=np.float32),
        tick_bpm=np.array(bpm_list, dtype=np.float32),
        tick_in_beat=np.array(tib_list, dtype=np.uint8),
        beat_in_meas=np.array(bim_list, dtype=np.uint8),
        meas_mod4=np.array(mm4_list, dtype=np.uint8),
        meas_len_ticks=np.array(mlen_list, dtype=np.uint8),
        measure_starts=np.array(measure_starts, dtype=np.int32),
        num_notes=num_notes,
        has_branch=has_branch,
    )


def parse_tja_file(tja_path: Path) -> Optional[ParsedSong]:
    """Parse a .tja file into a ParsedSong with all valid standard courses."""
    text = _read_text_auto(tja_path)

    title = tja_path.stem
    subtitle = ""
    header_genre = ""
    wave = None
    base_bpm = 120.0
    offset = 0.0

    # Parse global header lines (before first #START; stop updating globals once COURSE: begins if already set)
    raw_lines = text.splitlines()
    seen_course_hdr = False
    has_global_bpm = False
    has_global_offset = False
    for raw in raw_lines:
        s = raw.split("//", 1)[0].strip()
        if not s:
            continue
        up = s.upper()
        if up.startswith("#START"):
            break
        if up.startswith("COURSE:"):
            seen_course_hdr = True
            continue
        if up.startswith("TITLE:"):
            title = s.split(":", 1)[1].strip() or title
        elif up.startswith("SUBTITLE:"):
            subtitle = s.split(":", 1)[1].strip().lstrip("-").strip()
        elif up.startswith("GENRE:"):
            header_genre = s.split(":", 1)[1].strip()
        elif up.startswith("WAVE:"):
            wave = s.split(":", 1)[1].strip()
        elif up.startswith("BPM:"):
            if not seen_course_hdr or not has_global_bpm:
                try:
                    base_bpm = float(s.split(":", 1)[1].strip())
                    if not seen_course_hdr:
                        has_global_bpm = True
                except ValueError:
                    pass
        elif up.startswith("OFFSET:"):
            if not seen_course_hdr or not has_global_offset:
                try:
                    offset = float(s.split(":", 1)[1].strip())
                    if not seen_course_hdr:
                        has_global_offset = True
                except ValueError:
                    pass

    if not wave:
        return None
    audio_path = tja_path.parent / wave
    if not audio_path.exists():
        return None

    genre = _infer_genre(tja_path, header_genre)
    genre_id = GENRE_TO_ID.get(genre, GENRE_TO_ID["Unknown"])

    # Extract every course block
    cur_course = "Oni"
    cur_level = 7
    cur_bpm = base_bpm
    cur_offset = offset
    in_chart = False
    skip_chart = False
    chart_lines: List[str] = []
    seen_courses: set[str] = set()
    charts: List[ParsedChart] = []

    for raw in raw_lines:
        s = raw.split("//", 1)[0].strip()
        if not s:
            continue
        up = s.upper()
        if not in_chart:
            if up.startswith("COURSE:"):
                v = s.split(":", 1)[1].strip().lower()
                cur_course = _RAW_COURSE_MAP.get(v, v)
                # Reset any course-level overrides back to global defaults
                cur_bpm = base_bpm
                cur_offset = offset
            elif up.startswith("LEVEL:"):
                try:
                    cur_level = int(float(s.split(":", 1)[1].strip()))
                except ValueError:
                    pass
            elif up.startswith("BPM:"):
                try:
                    cur_bpm = float(s.split(":", 1)[1].strip())
                except ValueError:
                    pass
            elif up.startswith("OFFSET:"):
                try:
                    cur_offset = float(s.split(":", 1)[1].strip())
                except ValueError:
                    pass
            elif up.startswith("#START"):
                parts = up.split()
                # Skip P2 duplicate tracks
                skip_chart = (len(parts) > 1 and parts[1] != "P1") or (cur_course not in COURSE_TO_ID)
                in_chart = True
                chart_lines = []
        else:
            if up.startswith("#END"):
                if not skip_chart and cur_course not in seen_courses:
                    parsed = _parse_single_course(
                        course_name=cur_course,
                        level=cur_level,
                        base_bpm=cur_bpm,
                        offset=cur_offset,
                        lines=chart_lines,
                    )
                    if parsed is not None:
                        charts.append(parsed)
                        seen_courses.add(cur_course)
                in_chart = False
                skip_chart = False
                chart_lines = []
                cur_bpm = base_bpm
                cur_offset = offset
            elif not skip_chart:
                chart_lines.append(s)

    if not charts:
        return None

    return ParsedSong(
        tja_path=tja_path,
        audio_path=audio_path,
        title=title,
        subtitle=subtitle,
        genre=genre,
        genre_id=genre_id,
        base_bpm=base_bpm,
        offset=offset,
        charts=charts,
    )


def compress_measure_tokens(measure_tokens: Sequence[int]) -> str:
    """Losslessly compress a 48-tick (or N-tick) measure token sequence into minimal valid TJA text.

    Maps TOK_ROLL_CONT (9) -> '0' and divides by the GCD of all non-zero indices so pure 16th-note
    bars emit crisp 16-char lines, 8th bars emit 8-char lines, triplet bars emit 12/24-char lines,
    and mixed bars emit 48-char lines.
    """
    n = len(measure_tokens)
    if n == 0:
        return ""

    chars = ["0" if (t == TOK_EMPTY or t == TOK_ROLL_CONT) else str(int(t)) for t in measure_tokens]
    nonzero = [i for i, c in enumerate(chars) if c != "0"]
    if not nonzero:
        return "0"

    g = n
    for idx in nonzero:
        g = math.gcd(g, idx)

    # Ensure resulting length is a standard clean TJA divisor when n == 48
    step = g
    if n == 48:
        # Allowed clean compressed lengths for 48-tick 4/4 bars: 1, 2, 4, 8, 12, 16, 24, 48
        allowed_steps = (48, 24, 12, 6, 4, 3, 2, 1)
        for s in allowed_steps:
            if g % s == 0:
                step = s
                break

    return "".join(chars[0:n:step])
