"""Visual HTML/SVG Taiko note-lane renderer for previewing generated .tja charts in the Web UI."""

from __future__ import annotations

import html
from typing import List, Tuple


def _extract_course_measures(tja_content: str, target_course: str) -> List[Tuple[str, bool]]:
    """Return list of (measure_digits, is_gogo) for the selected course (or first available)."""
    courses: dict[str, List[Tuple[str, bool]]] = {}
    current_course = ""
    in_chart = False
    in_gogo = False

    for raw in tja_content.splitlines():
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        if not in_chart:
            if line.startswith("COURSE:"):
                current_course = line.split(":", 1)[1].strip()
            elif line == "#START":
                in_chart = True
                in_gogo = False
                courses.setdefault(current_course, [])
        else:
            if line == "#END":
                in_chart = False
                in_gogo = False
            elif line == "#GOGOSTART":
                in_gogo = True
            elif line == "#GOGOEND":
                in_gogo = False
            elif line.startswith("#"):
                continue
            elif line.endswith(","):
                courses[current_course].append((line[:-1], in_gogo))

    if target_course in courses:
        return courses[target_course]
    if courses:
        # Prefer Oni if available, otherwise last (highest) course
        if "Oni" in courses:
            return courses["Oni"]
        return list(courses.values())[-1]
    return []


def render_tja_visual_preview(
    tja_content: str,
    course: str = "Oni",
    max_measures: int = 24,
) -> str:
    """Render an authentic scrolling Taiko no Tatsujin note-lane preview as self-contained HTML/SVG."""
    measures = _extract_course_measures(tja_content, course)
    if not measures:
        return "<div style='padding:16px;color:#888;'>No chart measures to preview yet.</div>"

    shown = measures[:max_measures]
    measure_width = 240
    lane_height = 84
    pad_left = 18
    total_width = pad_left * 2 + len(shown) * measure_width
    cy = lane_height // 2 + 4

    svg_parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_width}" height="{lane_height + 24}" '
        f'viewBox="0 0 {total_width} {lane_height + 24}" style="display:block;">',
        # Lane dark background
        f'<rect x="0" y="18" width="{total_width}" height="{lane_height}" rx="8" fill="#1e1e26" />',
        # Center guide line
        f'<line x1="0" y1="{cy + 14}" x2="{total_width}" y2="{cy + 14}" stroke="#313244" stroke-width="1" stroke-dasharray="4 4" />',
    ]

    # Pass 1: Go-Go Time golden backdrop, measure lines, and beat ticks
    for m_idx, (digits, is_gogo) in enumerate(shown):
        x0 = pad_left + m_idx * measure_width
        if is_gogo:
            svg_parts.append(
                f'<rect x="{x0}" y="18" width="{measure_width}" height="{lane_height}" '
                f'fill="rgba(255, 196, 0, 0.16)" />'
            )
            svg_parts.append(
                f'<rect x="{x0}" y="18" width="{measure_width}" height="4" fill="#ffb703" />'
            )
        # Measure barline
        svg_parts.append(
            f'<line x1="{x0}" y1="18" x2="{x0}" y2="{18 + lane_height}" stroke="#585b70" stroke-width="2" />'
        )
        # Measure number label
        label = f"M{m_idx + 1}" + (" ★GO-GO" if is_gogo else "")
        label_color = "#ffd166" if is_gogo else "#a6adc8"
        svg_parts.append(
            f'<text x="{x0 + 5}" y="13" fill="{label_color}" font-size="10" font-family="monospace">{html.escape(label)}</text>'
        )
        # Subtle quarter-note beat lines
        for b in (1, 2, 3):
            bx = x0 + b * (measure_width / 4.0)
            svg_parts.append(
                f'<line x1="{bx:.1f}" y1="24" x2="{bx:.1f}" y2="{12 + lane_height}" stroke="#2b2d3c" stroke-width="1" />'
            )

    # Pass 2: Draw drumroll yellow bars and balloon orange bars underneath notes
    roll_start_x = None
    roll_is_balloon = False
    note_y = cy + 14
    for m_idx, (digits, _) in enumerate(shown):
        x0 = pad_left + m_idx * measure_width
        n_div = max(1, len(digits))
        for s_idx, ch in enumerate(digits):
            nx = x0 + (s_idx / float(n_div)) * measure_width
            if ch in ("5", "6", "7", "9"):
                roll_start_x = nx
                roll_is_balloon = ch in ("7", "9")
            elif ch == "8" and roll_start_x is not None:
                bar_w = max(8.0, nx - roll_start_x)
                fill_color = "#ff6b35" if roll_is_balloon else "#f9c74f"
                svg_parts.append(
                    f'<rect x="{roll_start_x:.1f}" y="{note_y - 12}" width="{bar_w:.1f}" height="24" '
                    f'rx="12" fill="{fill_color}" stroke="#ffffff" stroke-width="2.5" />'
                )
                roll_start_x = None
                roll_is_balloon = False
    if roll_start_x is not None:
        end_x = pad_left + len(shown) * measure_width
        svg_parts.append(
            f'<rect x="{roll_start_x:.1f}" y="{note_y - 12}" width="{max(8.0, end_x - roll_start_x):.1f}" height="24" '
            f'rx="12" fill="#f9c74f" stroke="#ffffff" stroke-width="2.5" />'
        )

    # Pass 3: Draw notes (Don = #f34728 red, Ka = #3ab5e8 blue, Big = larger radius)
    for m_idx, (digits, _) in enumerate(shown):
        x0 = pad_left + m_idx * measure_width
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
    svg_html = "".join(svg_parts)

    truncated_note = (
        f" (showing first {max_measures} of {len(measures)} measures)"
        if len(measures) > max_measures
        else f" ({len(measures)} measures)"
    )

    return (
        "<div style='border:1px solid #313244;border-radius:10px;background:#14141b;padding:12px;'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;font-family:sans-serif;font-size:13px;color:#cdd6f4;'>"
        f"<strong>Taiko Lane Preview — {html.escape(course)}{truncated_note}</strong>"
        "<span style='display:flex;gap:12px;font-size:12px;'>"
        "<span><span style='color:#f34728;'>●</span> Don (1)</span>"
        "<span><span style='color:#3ab5e8;'>●</span> Ka (2)</span>"
        "<span><span style='color:#f34728;font-weight:bold;'>⬤</span> Big Don/Ka (3/4)</span>"
        "<span><span style='color:#f9c74f;'>▬</span> Drumroll (5–8)</span>"
        "<span><span style='color:#ffd166;'>★</span> Go-Go Time</span>"
        "</span></div>"
        f"<div style='overflow-x:auto;padding-bottom:6px;'>{svg_html}</div>"
        "</div>"
    )
