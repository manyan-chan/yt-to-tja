"""Strict OpenTaiko / TJAPlayer3 (.tja) syntax validator."""

from __future__ import annotations

import re
from typing import Dict, List, Optional

VALID_NOTE_CHARS = set("0123456789")
VALID_MEASURE_DIVISORS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)


def validate_tja(tja_content: str) -> List[str]:
    """Validate a .tja document against OpenTaiko / TJAPlayer3 syntax rules."""
    errors: List[str] = []
    lines = tja_content.splitlines()

    required_headers = ("TITLE", "SUBTITLE", "BPM", "WAVE", "OFFSET", "DEMOSTART")
    seen_headers: Dict[str, str] = {}

    in_chart = False
    current_course: Optional[str] = None
    current_balloon_header: Optional[str] = None
    in_roll = False
    in_gogo = False
    courses_found = 0
    course_measure_count = 0
    course_balloon_notes = 0

    header_pattern = re.compile(r"^([A-Z0-9_]+):(.*)$")

    for line_no, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line or line.startswith("//"):
            continue

        if not in_chart:
            if line == "#START":
                if current_course is None:
                    errors.append(f"Line {line_no}: '#START' appeared without a preceding 'COURSE:' header.")
                in_chart = True
                in_roll = False
                in_gogo = False
                course_measure_count = 0
                course_balloon_notes = 0
                courses_found += 1
                continue
            if line == "#END":
                errors.append(f"Line {line_no}: Unexpected '#END' outside of a '#START' block.")
                continue

            match = header_pattern.match(line)
            if match:
                key, val = match.group(1), match.group(2).strip()
                seen_headers[key] = val
                if key == "COURSE":
                    current_course = val
                    current_balloon_header = None
                elif key == "BALLOON":
                    current_balloon_header = val
            else:
                errors.append(f"Line {line_no}: Unrecognized metadata line outside chart: {line!r}")
        else:
            if line == "#END":
                if in_roll:
                    errors.append(
                        f"Line {line_no}: Course '{current_course}' reached '#END' with an unclosed drumroll ('5'/'6' without '8')."
                    )
                if in_gogo:
                    errors.append(
                        f"Line {line_no}: Course '{current_course}' reached '#END' with an unclosed '#GOGOSTART'."
                    )
                if course_measure_count == 0:
                    errors.append(f"Line {line_no}: Course '{current_course}' contains zero measures.")
                # Verify BALLOON: header entry count matches exact number of '7' balloon notes in this course
                balloon_entries: List[int] = []
                if current_balloon_header:
                    for tok in current_balloon_header.split(","):
                        tok = tok.strip()
                        if not tok:
                            continue
                        try:
                            val_int = int(tok)
                            if val_int <= 0:
                                errors.append(
                                    f"Line {line_no}: Course '{current_course}' has non-positive BALLOON count {tok!r}."
                                )
                            balloon_entries.append(val_int)
                        except ValueError:
                            errors.append(
                                f"Line {line_no}: Course '{current_course}' has non-integer BALLOON entry {tok!r}."
                            )
                if len(balloon_entries) != course_balloon_notes:
                    errors.append(
                        f"Line {line_no}: Course '{current_course}' BALLOON header lists {len(balloon_entries)} "
                        f"count(s) but chart contains {course_balloon_notes} balloon/kusudama note(s) ('7'/'9')."
                    )
                in_chart = False
                in_roll = False
                in_gogo = False
                continue

            if line == "#GOGOSTART":
                if in_gogo:
                    errors.append(f"Line {line_no}: Nested '#GOGOSTART' without closing '#GOGOEND'.")
                in_gogo = True
                continue
            if line == "#GOGOEND":
                if not in_gogo:
                    errors.append(f"Line {line_no}: Unexpected '#GOGOEND' without preceding '#GOGOSTART'.")
                in_gogo = False
                continue

            if line.startswith("#BPMCHANGE"):
                parts = line.split(None, 1)
                if len(parts) != 2:
                    errors.append(f"Line {line_no}: '#BPMCHANGE' missing numeric BPM value: {line!r}")
                else:
                    try:
                        if float(parts[1]) <= 0:
                            errors.append(f"Line {line_no}: '#BPMCHANGE' must be > 0: {line!r}")
                    except ValueError:
                        errors.append(f"Line {line_no}: Non-numeric '#BPMCHANGE' value: {line!r}")
                continue

            if line.startswith("#SCROLL"):
                parts = line.split(None, 1)
                if len(parts) != 2:
                    errors.append(f"Line {line_no}: '#SCROLL' missing numeric multiplier: {line!r}")
                else:
                    try:
                        if float(parts[1].split()[0]) <= 0:
                            errors.append(f"Line {line_no}: '#SCROLL' must be > 0: {line!r}")
                    except ValueError:
                        errors.append(f"Line {line_no}: Non-numeric '#SCROLL' value: {line!r}")
                continue

            if line.startswith("#"):
                continue

            if not line.endswith(","):
                errors.append(f"Line {line_no}: Measure line does not end with a comma ',': {line!r}")
                continue

            body = line[:-1]
            if len(body) > 0 and len(body) not in VALID_MEASURE_DIVISORS:
                errors.append(
                    f"Line {line_no}: Measure length {len(body)} is not a clean musical subdivision "
                    f"({VALID_MEASURE_DIVISORS}): {line!r}"
                )

            for ch in body:
                if ch not in VALID_NOTE_CHARS:
                    errors.append(f"Line {line_no}: Invalid note character {ch!r} in measure {line!r}")
                    continue
                if ch in ("5", "6", "7", "9"):
                    if in_roll:
                        errors.append(f"Line {line_no}: Nested roll/balloon start {ch!r} before previous '8'.")
                    in_roll = True
                    if ch in ("7", "9"):
                        course_balloon_notes += 1
                elif ch == "8":
                    if not in_roll:
                        errors.append(f"Line {line_no}: Stray roll terminator '8' without an active roll.")
                    in_roll = False
                elif ch != "0" and in_roll:
                    errors.append(
                        f"Line {line_no}: Note character {ch!r} appeared inside an active drumroll before '8'."
                    )

            course_measure_count += 1

    if in_chart:
        errors.append(f"Chart block for course '{current_course}' was never closed with '#END'.")

    for req in required_headers:
        if req not in seen_headers:
            errors.append(f"Missing required metadata header: '{req}:'")

    if "BPM" in seen_headers:
        try:
            bpm_val = float(seen_headers["BPM"])
            if bpm_val <= 0:
                errors.append(f"Invalid BPM value (must be > 0): {seen_headers['BPM']!r}")
        except ValueError:
            errors.append(f"Non-numeric BPM value: {seen_headers['BPM']!r}")

    if "OFFSET" in seen_headers:
        try:
            float(seen_headers["OFFSET"])
        except ValueError:
            errors.append(f"Non-numeric OFFSET value: {seen_headers['OFFSET']!r}")

    if courses_found == 0:
        errors.append("No '#START' ... '#END' chart blocks were found.")

    return errors
