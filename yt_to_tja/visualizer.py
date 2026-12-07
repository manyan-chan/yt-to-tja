"""Visual HTML/SVG Taiko note-lane renderer with measure timestamps, section badges, and audio-synced playhead."""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


CHUNK_MEASURES = 64  # 64 * 240px = 15,360px per <svg>, well under 32,767px browser GPU limit


@dataclass
class TimedMeasure:
    """Single parsed TJA measure with exact audio timestamps and section metadata."""

    index: int  # 0-based
    digits: str
    is_gogo: bool
    is_gogo_start: bool
    start_sec: float
    end_sec: float
    bpm: float
    section: str = ""


def _format_mmss(sec: float) -> str:
    s = max(0.0, float(sec))
    mins = int(s // 60)
    rem = int(s % 60)
    return f"{mins}:{rem:02d}"


def _extract_timed_course_measures(tja_content: str, target_course: str) -> List[TimedMeasure]:
    """Parse BPM, OFFSET, #BPMCHANGE, #MEASURE, and #GOGO directives into timed measures for a course."""
    base_bpm = 120.0
    base_offset = 0.0
    courses_raw: Dict[str, Tuple[float, float, List[Tuple[str, ...]]]] = {}
    current_course = ""
    course_bpm = base_bpm
    course_offset = base_offset
    in_chart = False
    seen_course = False
    cur_stream: List[Tuple[str, ...]] = []

    for raw in tja_content.splitlines():
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        if not line.upper().startswith("#LYRIC"):
            cpos = line.find("//")
            if cpos != -1:
                line = line[:cpos].strip()
        if not line:
            continue

        if not in_chart:
            if line.startswith("#"):
                if line.split(None, 1)[0].upper() == "#START":
                    in_chart = True
                    cur_stream = []
            elif ":" in line:
                k, v = line.split(":", 1)
                ku, vs = k.strip().upper(), v.strip()
                if ku == "BPM":
                    try:
                        val = float(vs)
                        if not seen_course:
                            base_bpm = val
                        else:
                            course_bpm = val
                    except ValueError:
                        pass
                elif ku == "OFFSET":
                    try:
                        val = float(vs)
                        if not seen_course:
                            base_offset = val
                        else:
                            course_offset = val
                    except ValueError:
                        pass
                elif ku == "COURSE":
                    seen_course = True
                    current_course = vs
                    course_bpm = base_bpm
                    course_offset = base_offset
        else:
            if line.startswith("#"):
                parts = line.split(None, 1)
                cmd = parts[0].upper()
                arg = parts[1].strip() if len(parts) > 1 else ""
                if cmd == "#END":
                    in_chart = False
                    courses_raw[current_course] = (course_bpm, course_offset, list(cur_stream))
                else:
                    cur_stream.append(("CMD", cmd, arg))
            else:
                parts = line.replace(" ", "").split(",")
                for pi, part in enumerate(parts):
                    if part:
                        cur_stream.append(("DATA", part))
                    if pi < len(parts) - 1:
                        cur_stream.append(("COMMA",))

    if not courses_raw:
        return []

    if target_course in courses_raw:
        chosen = courses_raw[target_course]
    elif "Oni" in courses_raw:
        chosen = courses_raw["Oni"]
    else:
        chosen = list(courses_raw.values())[-1]

    bpm, offset_sec, stream = chosen
    bpm = bpm if bpm > 0 else 120.0
    # TJA OFFSET convention: chart_start_sec = -OFFSET
    t_sec = -offset_sec
    num, den = 4.0, 4.0
    in_gogo = False

    grouped: List[List[Tuple[str, ...]]] = []
    cur_m: List[Tuple[str, ...]] = []
    for item in stream:
        if item[0] == "COMMA":
            grouped.append(cur_m)
            cur_m = []
        else:
            cur_m.append(item)

    timed: List[TimedMeasure] = []
    for m_idx, items in enumerate(grouped):
        raw_digits = "".join(it[1] for it in items if it[0] == "DATA")
        gogo_bar = in_gogo
        started_gogo_here = False
        for it in items:
            if it[0] == "DATA":
                break
            if it[0] == "CMD":
                cmd, arg = it[1], it[2]
                if cmd == "#MEASURE":
                    mm = re.match(r"([0-9.]+)\s*/\s*([0-9.]+)", arg)
                    if mm and float(mm.group(1)) > 0 and float(mm.group(2)) > 0:
                        num, den = float(mm.group(1)), float(mm.group(2))
                elif cmd == "#GOGOSTART":
                    if not in_gogo:
                        started_gogo_here = True
                    in_gogo = True
                    gogo_bar = True
                elif cmd == "#GOGOEND":
                    in_gogo = False
                    gogo_bar = False
                elif cmd == "#BPMCHANGE":
                    try:
                        nb = float(arg)
                        if nb > 0:
                            bpm = nb
                    except ValueError:
                        pass

        meas_beats = 4.0 * (num / den) if den > 0 else 4.0
        m_start = t_sec
        m_bpm = bpm

        if not raw_digits:
            t_sec += meas_beats * 60.0 / bpm
        else:
            step_beat = meas_beats / float(len(raw_digits))
            seen_data = False
            for it in items:
                if it[0] == "CMD":
                    if not seen_data:
                        continue
                    cmd, arg = it[1], it[2]
                    if cmd == "#BPMCHANGE":
                        try:
                            nb = float(arg)
                            if nb > 0:
                                bpm = nb
                        except ValueError:
                            pass
                    elif cmd == "#GOGOSTART":
                        in_gogo = True
                    elif cmd == "#GOGOEND":
                        in_gogo = False
                elif it[0] == "DATA":
                    seen_data = True
                    t_sec += len(it[1]) * step_beat * 60.0 / bpm

        timed.append(
            TimedMeasure(
                index=m_idx,
                digits=raw_digits,
                is_gogo=gogo_bar,
                is_gogo_start=started_gogo_here,
                start_sec=round(m_start, 4),
                end_sec=round(t_sec, 4),
                bpm=round(m_bpm, 2),
            )
        )

    # Assign clean musical section labels (INTRO / VERSE / GO-GO / BRIDGE / OUTRO)
    gogo_indices = [tm.index for tm in timed if tm.is_gogo]
    first_gg = gogo_indices[0] if gogo_indices else -1
    last_gg = gogo_indices[-1] if gogo_indices else -1
    gogo_num = 0
    for tm in timed:
        if tm.is_gogo_start:
            gogo_num += 1
        if tm.is_gogo:
            tm.section = f"GO-GO {gogo_num}" if gogo_num > 0 else "GO-GO"
        elif first_gg >= 0 and tm.index < first_gg:
            tm.section = "INTRO" if tm.index < min(4, first_gg) else "VERSE"
        elif last_gg >= 0 and tm.index > last_gg:
            tm.section = "OUTRO"
        elif first_gg >= 0:
            tm.section = "BRIDGE"
        else:
            tm.section = "INTRO" if tm.index < 4 else ("OUTRO" if tm.index >= max(4, len(timed) - 8) else "VERSE")

    return timed


def _extract_course_measures(tja_content: str, target_course: str) -> List[Tuple[str, bool]]:
    """Return list of (measure_digits, is_gogo) for the selected course (or first available)."""
    return [(tm.digits, tm.is_gogo) for tm in _extract_timed_course_measures(tja_content, target_course)]


TAIKO_PREVIEW_SYNC_JS = r"""
() => {
  if (window.__taikoPreviewCleanup) {
    try { window.__taikoPreviewCleanup(); } catch (e) {}
  }
  let rafId = null;
  let lastActiveIdx = -1;
  let boundRoot = null;
  let manualJumpUntil = 0;

  function formatTime(sec) {
    const s = Math.max(0, Number(sec) || 0);
    const m = Math.floor(s / 60);
    const r = (s % 60).toFixed(1).padStart(4, "0");
    return `${m}:${r}`;
  }

  function findAudioEl() {
    const wrap = document.getElementById("taiko-audio-preview");
    if (wrap) {
      const a = wrap.querySelector("audio");
      if (a) return a;
      const all = wrap.querySelectorAll("*");
      for (const el of all) {
        if (el.shadowRoot) {
          const sa = el.shadowRoot.querySelector("audio");
          if (sa) return sa;
        }
      }
    }
    return document.querySelector("#taiko-audio-preview audio, audio");
  }

  function bindInteractions(root) {
    if (!root || root === boundRoot) return;
    boundRoot = root;
    const track = root.querySelector(".taiko-lane-track");
    const scrollBox = root.querySelector(".taiko-lane-scroll");
    const raw = root.getAttribute("data-measures");
    if (!raw) return;
    let measures = [];
    try { measures = JSON.parse(raw); } catch (e) { return; }

    // Click anywhere on the chunked SVG lane track to seek the audio player
    if (track && !track.dataset.taikoSeekBound) {
      track.dataset.taikoSeekBound = "1";
      track.style.cursor = "pointer";
      track.addEventListener("click", (ev) => {
        const rect = track.getBoundingClientRect();
        const clickX = ev.clientX - rect.left;
        for (const m of measures) {
          if (clickX >= m.x && clickX <= m.x + m.w) {
            const frac = Math.max(0, Math.min(1, (clickX - m.x) / Math.max(1, m.w)));
            const targetSec = Math.max(0, m.s + frac * (m.e - m.s));
            const audio = findAudioEl();
            if (audio && Number.isFinite(targetSec)) {
              audio.currentTime = targetSec;
            }
            break;
          }
        }
      });
    }

    // Section jump pills (suppress instant snap-scroll briefly so smooth scroll completes cleanly)
    root.querySelectorAll(".taiko-sec-pill").forEach((btn) => {
      if (btn.dataset.taikoJumpBound) return;
      btn.dataset.taikoJumpBound = "1";
      btn.addEventListener("click", () => {
        const t = parseFloat(btn.getAttribute("data-time") || "0");
        const x = parseFloat(btn.getAttribute("data-x") || "0");
        manualJumpUntil = performance.now() + 450;
        if (scrollBox) {
          scrollBox.scrollTo({ left: Math.max(0, x - 48), behavior: "smooth" });
        }
        const audio = findAudioEl();
        if (audio && Number.isFinite(t)) {
          audio.currentTime = Math.max(0, t);
        }
      });
    });
  }

  function tick() {
    const root = document.querySelector("#taiko-lane-preview .taiko-lane-sync-root, .taiko-lane-sync-root");
    if (root) {
      bindInteractions(root);
      const audio = findAudioEl();
      const raw = root.getAttribute("data-measures");
      if (audio && raw) {
        let measures = root.__taikoMeasuresCache;
        if (!measures) {
          try {
            measures = JSON.parse(raw);
            root.__taikoMeasuresCache = measures;
          } catch (e) {
            measures = null;
          }
        }
        if (measures && measures.length > 0) {
          const curT = audio.currentTime || 0;
          let activeIdx = -1;
          for (let i = 0; i < measures.length; i++) {
            const m = measures[i];
            if (curT >= m.s && curT < m.e) {
              activeIdx = i;
              break;
            }
          }
          if (activeIdx === -1 && curT >= measures[measures.length - 1].e) {
            activeIdx = measures.length - 1;
          }
          const playhead = root.querySelector(".taiko-playhead");
          const activeBox = root.querySelector(".taiko-active-bar");
          const statusEl = root.querySelector(".taiko-playhead-status");
          const scrollBox = root.querySelector(".taiko-lane-scroll");
          const autoScrollChk = root.querySelector(".taiko-autoscroll-toggle");

          if (activeIdx >= 0) {
            const m = measures[activeIdx];
            const dur = Math.max(0.001, m.e - m.s);
            const frac = Math.max(0, Math.min(1, (curT - m.s) / dur));
            const px = m.x + frac * m.w;
            if (playhead) {
              playhead.style.left = `${px.toFixed(1)}px`;
              playhead.style.opacity = "1";
            }
            if (activeBox) {
              activeBox.style.left = `${m.x.toFixed(1)}px`;
              activeBox.style.width = `${m.w.toFixed(1)}px`;
              activeBox.style.opacity = "1";
            }
            if (statusEl) {
              const tag = m.gogo ? `★ ${m.sec}` : m.sec;
              statusEl.textContent = `Playhead: ${formatTime(curT)} · M${m.m} · ${tag}`;
            }
            const allowSnap = performance.now() >= manualJumpUntil;
            if (allowSnap && scrollBox && (!autoScrollChk || autoScrollChk.checked) && (!audio.paused || activeIdx !== lastActiveIdx)) {
              const viewW = scrollBox.clientWidth || 600;
              const targetLeft = Math.max(0, px - viewW * 0.35);
              if (!audio.paused || Math.abs(scrollBox.scrollLeft - targetLeft) > 80) {
                scrollBox.scrollLeft = targetLeft;
              }
            }
            lastActiveIdx = activeIdx;
          } else if (playhead && statusEl) {
            const firstM = measures[0];
            playhead.style.left = `${firstM.x.toFixed(1)}px`;
            playhead.style.opacity = curT > 0 ? "0.7" : "0.35";
            if (activeBox) activeBox.style.opacity = "0";
            statusEl.textContent = `Playhead: ${formatTime(curT)} · Lead-in (M1 starts ${formatTime(firstM.s)})`;
          }
        }
      }
    }
    rafId = window.requestAnimationFrame(tick);
  }

  rafId = window.requestAnimationFrame(tick);
  window.__taikoPreviewCleanup = () => {
    if (rafId !== null) window.cancelAnimationFrame(rafId);
  };
}
"""


def render_tja_visual_preview(
    tja_content: str,
    course: str = "Oni",
    max_measures: Optional[int] = None,
) -> str:
    """Render an audio-synced scrolling Taiko note-lane preview with chunked SVGs, timestamps & section badges."""
    timed_measures = _extract_timed_course_measures(tja_content, course)
    if not timed_measures:
        return "<div style='padding:16px;color:#888;'>No chart measures to preview yet.</div>"

    shown = timed_measures[:max_measures] if (max_measures is not None and max_measures > 0) else timed_measures
    measure_width = 240
    lane_height = 84
    header_height = 34
    pad_left = 18
    svg_height = header_height + lane_height + 10
    note_y = header_height + lane_height // 2

    # Build global measure sync metadata & section jump pills
    sync_payload: List[Dict[str, object]] = []
    section_jumps: List[Tuple[str, float, float, bool]] = []
    prev_sec = ""
    for m_pos, tm in enumerate(shown):
        gx0 = pad_left + m_pos * measure_width
        sync_payload.append(
            {
                "m": tm.index + 1,
                "s": round(tm.start_sec, 3),
                "e": round(tm.end_sec, 3),
                "x": gx0,
                "w": measure_width,
                "gogo": tm.is_gogo,
                "sec": tm.section,
            }
        )
        if tm.section != prev_sec:
            section_jumps.append((tm.section, tm.start_sec, float(gx0), tm.is_gogo))
            prev_sec = tm.section

    # Pre-compute global drumroll/balloon spans (in track-local coords starting at 0 for M1)
    roll_spans: List[Tuple[float, float, bool]] = []
    roll_start_lx: Optional[float] = None
    roll_is_balloon = False
    for m_pos, tm in enumerate(shown):
        lx0 = m_pos * measure_width
        digits = tm.digits
        n_div = max(1, len(digits))
        for s_idx, ch in enumerate(digits):
            nx = lx0 + (s_idx / float(n_div)) * measure_width
            if ch in ("5", "6", "7", "9"):
                roll_start_lx = nx
                roll_is_balloon = ch in ("7", "9")
            elif ch == "8" and roll_start_lx is not None:
                roll_spans.append((roll_start_lx, max(roll_start_lx + 8.0, nx), roll_is_balloon))
                roll_start_lx = None
                roll_is_balloon = False
    if roll_start_lx is not None:
        end_lx = float(len(shown) * measure_width)
        roll_spans.append((roll_start_lx, max(roll_start_lx + 8.0, end_lx), roll_is_balloon))

    # Render chunked <svg> blocks (<= 64 measures / 15,360px each) to stay safely under 32,767px GPU limits
    chunk_svgs: List[str] = []
    for chunk_start in range(0, len(shown), CHUNK_MEASURES):
        chunk = shown[chunk_start : chunk_start + CHUNK_MEASURES]
        chunk_w = len(chunk) * measure_width
        chunk_lx0 = float(chunk_start * measure_width)
        chunk_lx1 = chunk_lx0 + float(chunk_w)

        svg_parts: List[str] = [
            f'<svg class="taiko-lane-svg" xmlns="http://www.w3.org/2000/svg" width="{chunk_w}" height="{svg_height}" '
            f'viewBox="0 0 {chunk_w} {svg_height}" style="display:block;flex:0 0 auto;">',
            f'<rect x="0" y="{header_height}" width="{chunk_w}" height="{lane_height}" fill="#1e1e26" />',
            f'<line x1="0" y1="{note_y}" x2="{chunk_w}" y2="{note_y}" stroke="#313244" stroke-width="1" stroke-dasharray="4 4" />',
        ]

        # Pass 1: Go-Go backdrop, barlines, timestamps, section/#GOGOSTART badges, beat ticks
        for local_idx, tm in enumerate(chunk):
            m_pos = chunk_start + local_idx
            x0 = local_idx * measure_width
            if tm.is_gogo:
                svg_parts.append(
                    f'<rect x="{x0}" y="{header_height}" width="{measure_width}" height="{lane_height}" '
                    f'fill="rgba(255, 196, 0, 0.16)" />'
                )
                svg_parts.append(
                    f'<rect x="{x0}" y="{header_height}" width="{measure_width}" height="4" fill="#ffb703" />'
                )

            bar_stroke = "#ffb703" if tm.is_gogo_start else "#585b70"
            bar_w = 3 if tm.is_gogo_start else 2
            svg_parts.append(
                f'<line x1="{x0}" y1="{header_height}" x2="{x0}" y2="{header_height + lane_height}" '
                f'stroke="{bar_stroke}" stroke-width="{bar_w}" />'
            )

            ts_str = _format_mmss(tm.start_sec)
            label = f"M{tm.index + 1} · {ts_str}"
            label_color = "#ffd166" if tm.is_gogo else "#a6adc8"
            svg_parts.append(
                f'<text x="{x0 + 5}" y="13" fill="{label_color}" font-size="10" font-family="monospace">{html.escape(label)}</text>'
            )

            is_sec_start = (m_pos == 0) or (shown[m_pos - 1].section != tm.section)
            if tm.is_gogo_start:
                svg_parts.append(
                    f'<rect x="{x0 + 4}" y="17" width="84" height="14" rx="4" fill="#ffb703" />'
                    f'<text x="{x0 + 9}" y="27" fill="#11111b" font-size="9" font-weight="700" font-family="sans-serif">#GOGOSTART</text>'
                )
            elif is_sec_start and tm.section:
                badge_bg = "#2b3a55" if not tm.is_gogo else "#ffb703"
                badge_fg = "#cdd6f4" if not tm.is_gogo else "#11111b"
                bw = max(44, len(tm.section) * 7 + 12)
                svg_parts.append(
                    f'<rect x="{x0 + 4}" y="17" width="{bw}" height="14" rx="4" fill="{badge_bg}" />'
                    f'<text x="{x0 + 9}" y="27" fill="{badge_fg}" font-size="9" font-weight="700" font-family="sans-serif">{html.escape(tm.section)}</text>'
                )

            for b in (1, 2, 3):
                bx = x0 + b * (measure_width / 4.0)
                svg_parts.append(
                    f'<line x1="{bx:.1f}" y1="{header_height + 6}" x2="{bx:.1f}" y2="{header_height + lane_height - 6}" stroke="#2b2d3c" stroke-width="1" />'
                )

        # Pass 2: Draw drumroll/balloon segments overlapping this chunk
        for r_s, r_e, is_bal in roll_spans:
            if r_e <= chunk_lx0 or r_s >= chunk_lx1:
                continue
            seg_s = max(r_s, chunk_lx0) - chunk_lx0
            seg_e = min(r_e, chunk_lx1) - chunk_lx0
            bar_w = max(8.0, seg_e - seg_s)
            fill_color = "#ff6b35" if is_bal else "#f9c74f"
            svg_parts.append(
                f'<rect x="{seg_s:.1f}" y="{note_y - 12}" width="{bar_w:.1f}" height="24" '
                f'rx="12" fill="{fill_color}" stroke="#ffffff" stroke-width="2.5" />'
            )

        # Pass 3: Draw notes (Don = #f34728 red, Ka = #3ab5e8 blue, Big = larger radius)
        for local_idx, tm in enumerate(chunk):
            x0 = local_idx * measure_width
            digits = tm.digits
            n_div = max(1, len(digits))
            for s_idx, ch in enumerate(digits):
                if ch not in ("1", "2", "3", "4"):
                    continue
                nx = x0 + (s_idx / float(n_div)) * measure_width
                is_don = ch in ("1", "3")
                is_big = ch in ("3", "4")
                r = 16 if is_big else 11
                fill = "#f34728" if is_don else "#3ab5e8"
                svg_parts.append(
                    f'<circle cx="{nx:.1f}" cy="{note_y}" r="{r}" fill="{fill}" stroke="#ffffff" stroke-width="2.5" />'
                )
                if is_big:
                    svg_parts.append(
                        f'<circle cx="{nx:.1f}" cy="{note_y}" r="{r - 5}" fill="none" stroke="rgba(255,255,255,0.55)" stroke-width="1.5" />'
                    )

        svg_parts.append("</svg>")
        chunk_svgs.append("".join(svg_parts))

    # Seamless track wrapper with CSS overlay active-measure highlight & playhead across all SVG chunks
    track_html = (
        f"<div class='taiko-lane-track' style='position:relative;display:inline-flex;flex-direction:row;"
        f"align-items:flex-start;padding-left:{pad_left}px;padding-right:{pad_left}px;background:#1e1e26;border-radius:8px;'>"
        + "".join(chunk_svgs)
        + f"<div class='taiko-active-bar' style='position:absolute;top:{header_height}px;left:{pad_left}px;"
        f"width:{measure_width}px;height:{lane_height}px;background:rgba(137,180,250,0.14);"
        f"border:2px solid #89b4fa;border-radius:4px;box-sizing:border-box;opacity:0;pointer-events:none;'></div>"
        + f"<div class='taiko-playhead' style='position:absolute;top:{header_height - 4}px;left:{pad_left}px;"
        f"width:2.5px;height:{lane_height + 8}px;background:#f5e0dc;box-shadow:0 0 6px rgba(245,224,220,0.75);"
        f"opacity:0.35;pointer-events:none;transform:translateX(-1.25px);'></div>"
        + "</div>"
    )

    truncated_note = (
        f" (showing first {len(shown)} of {len(timed_measures)} measures)"
        if len(shown) < len(timed_measures)
        else f" ({len(timed_measures)} measures)"
    )

    jump_pills_html = "".join(
        f"<button type='button' class='taiko-sec-pill' data-time='{t_sec:.3f}' data-x='{x_pos:.1f}' "
        f"style='border:1px solid {'#ffb703' if is_gg else '#45475a'};background:{'rgba(255,183,3,0.18)' if is_gg else '#1e1e2e'};"
        f"color:{'#ffd166' if is_gg else '#cdd6f4'};border-radius:999px;padding:2px 9px;font-size:11px;cursor:pointer;'>"
        f"{'★ ' if is_gg else ''}{html.escape(sec_name)} ({_format_mmss(t_sec)})</button>"
        for sec_name, t_sec, x_pos, is_gg in section_jumps
    )

    data_measures_attr = html.escape(json.dumps(sync_payload, separators=(",", ":")), quote=True)
    first_ts = _format_mmss(shown[0].start_sec)

    return (
        f"<div class='taiko-lane-sync-root' data-measures='{data_measures_attr}' "
        "style='border:1px solid #313244;border-radius:10px;background:#14141b;padding:12px;'>"
        "<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;font-family:sans-serif;font-size:13px;color:#cdd6f4;'>"
        f"<strong>Taiko Lane Preview — {html.escape(course)}{truncated_note}</strong>"
        "<span style='display:flex;gap:12px;font-size:12px;flex-wrap:wrap;'>"
        "<span><span style='color:#f34728;'>●</span> Don (1)</span>"
        "<span><span style='color:#3ab5e8;'>●</span> Ka (2)</span>"
        "<span><span style='color:#f34728;font-weight:bold;'>⬤</span> Big Don/Ka (3/4)</span>"
        "<span><span style='color:#f9c74f;'>▬</span> Drumroll (5–8)</span>"
        "<span><span style='color:#ffd166;'>★</span> Go-Go Time</span>"
        "</span></div>"
        "<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;font-family:monospace;font-size:12px;color:#bac2de;'>"
        f"<span class='taiko-playhead-status'>Playhead: {first_ts} · M1 · {html.escape(shown[0].section or 'INTRO')} (play audio.ogg or click lane to seek)</span>"
        "<label style='display:flex;align-items:center;gap:5px;font-family:sans-serif;font-size:12px;cursor:pointer;'>"
        "<input type='checkbox' class='taiko-autoscroll-toggle' checked /> Auto-scroll playhead</label>"
        "</div>"
        f"<div style='display:flex;flex-wrap:wrap;gap:6px;margin-bottom:8px;'>{jump_pills_html}</div>"
        f"<div class='taiko-lane-scroll' style='overflow-x:auto;padding-bottom:6px;'>{track_html}</div>"
        "</div>"
    )


# Alias matching plan & external helper naming
render_tja_preview_html = render_tja_visual_preview
