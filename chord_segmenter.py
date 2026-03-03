from _future_ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Optional

log = logging.getLogger(_name_)

# ── music21 import ─────────────────────────────────────────────────────────
try:
    import music21 as m21
    from music21 import converter, roman, key as m21key, chord as m21chord, meter
    HAS_MUSIC21 = True
except ImportError:
    HAS_MUSIC21 = False
    log.warning("music21 not installed — chord_segmenter will not function")

from token_schema import (
    HarmonicToken,
    write_sequence,
    VALID_ROMAN_NUMERALS,
    VALID_DURATIONS,
    VALID_METERS,
)

# ── Constants ───────────────────────────────────────────────────────────────
QUANTIZE_GRID = 0.5
MIN_CHORD_DUR = 0.5
MOD_MIN_BEATS = 8.0
PHRASE_LEN_MIN = 6.0
PHRASE_LEN_MAX = 20.0
CAD64_LOOKAHEAD = 4

_CAD64_V_FORMS = {
    "V", "V6", "V7", "V64", "V65", "V43", "V42",
    "V/ii", "V/iii", "V/IV", "V/V", "V/vi", "V/VII",
    "V7/ii", "V7/iii", "V7/IV", "V7/V", "V7/vi", "V7/VII",
}

_CAD64_ESCAPE_FORMS = {
    "I", "i", "I6", "I7",
    "IV", "iv", "IV6", "IV7",
    "II", "ii", "ii6", "ii7",
    "VI", "vi", "VI6", "vi6",
    "N", "N6",
}

_SUSPENSION_INTERVALS = {
    1: "7-6",
    2: "9-8",
    5: "4-3",
    7: "2-3",
    9: "6-5",
}

_CADENCE_PATTERNS: dict[tuple[str, str], str] = {
    ("V",    "I")  : "AUTH_PERF",
    ("V7",   "I")  : "AUTH_PERF",
    ("V",    "i")  : "AUTH_PERF",
    ("V7",   "i")  : "AUTH_PERF",
    ("V",    "I6") : "AUTH_IMP",
    ("V7",   "I6") : "AUTH_IMP",
    ("IV",   "I")  : "PLAGAL",
    ("iv",   "i")  : "PLAGAL",
    ("IV",   "i")  : "PLAGAL",
    ("ii6",  "V")  : "HALF",
    ("ii",   "V")  : "HALF",
    ("IV",   "V")  : "HALF",
    ("I",    "V")  : "HALF",
    ("I64",  "V")  : "HALF",
    ("Cad64","V")  : "HALF",
    ("V",    "VI") : "DECEPTIVE",
    ("V",    "vi") : "DECEPTIVE",
    ("V7",   "vi") : "DECEPTIVE",
    ("iv6",  "V")  : "PHRYGIAN",
}

# ── Helper functions ────────────────────────────────────────────────────────

def _m21_key_to_str(k) -> str:
    tonic = k.tonic.name.replace("-", "b")
    return tonic if k.mode == "major" else tonic.lower()

def _build_key_map(score) -> list[tuple[float, object]]:
    try:
        return [(0.0, score.analyze("key"))]
    except Exception:
        return [(0.0, m21key.Key("C"))]

def _key_at_offset(key_map, offset: float):
    result = key_map[0][1]
    for off, k in key_map:
        if off <= offset:
            result = k
        else:
            break
    return result

def _quantize_duration(beats: float) -> float:
    snapped = max(QUANTIZE_GRID, round(beats / QUANTIZE_GRID) * QUANTIZE_GRID)
    if snapped in VALID_DURATIONS:
        return snapped
    return min(VALID_DURATIONS, key=lambda d: abs(d - snapped))

def _fix_mojibake(figure: str) -> str:
    if "Ã" in figure:
        try:
            return figure.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return figure

def _to_roman(chord_obj, local_key) -> Optional[str]:
    try:
        rn = roman.romanNumeralFromChord(chord_obj, local_key)
        figure = _fix_mojibake(rn.figure.replace("-", "b"))
        if figure in VALID_ROMAN_NUMERALS:
            return figure
        base = figure.split("add")[0].split("sus")[0]
        if base in VALID_ROMAN_NUMERALS:
            return base
        log.debug("Unmapped RN '%s'", figure)
        return None
    except Exception as exc:
        log.debug("RN assignment failed: %s", exc)
        return None

def _chordify_and_merge(score) -> list[dict]:
    flat = score.chordify().flatten()
    events = []
    for c in flat.getElementsByClass(m21chord.Chord):
        dur = float(c.duration.quarterLength)
        if dur < MIN_CHORD_DUR:
            continue
        ev = {
            "chord": c,
            "offset": float(c.getOffsetBySite(flat)),
            "dur": _quantize_duration(dur),
            "measure": c.measureNumber or 0,
            "beat": float(getattr(c, "beat", 0)),
            "pcs": frozenset(p.pitchClass for p in c.pitches),
        }
        if events and events[-1]["pcs"] == ev["pcs"] and abs(events[-1]["offset"] + events[-1]["dur"] - ev["offset"]) < 0.01:
            events[-1]["dur"] = _quantize_duration(events[-1]["dur"] + ev["dur"])
        else:
            events.append(ev)
    return events

def _detect_phrase_boundaries(events: list[dict]) -> set[int]:
    boundaries = set()
    cumulative = 0.0
    for i, ev in enumerate(events):
        cumulative += ev["dur"]
        if PHRASE_LEN_MIN <= cumulative <= PHRASE_LEN_MAX:
            next_beat = events[i + 1]["beat"] if i + 1 < len(events) else 2.0
            if next_beat <= 1.5:
                boundaries.add(i)
                cumulative = 0.0
        elif cumulative > PHRASE_LEN_MAX:
            boundaries.add(i)
            cumulative = 0.0
    if events:
        boundaries.add(len(events) - 1)
    return boundaries

def _detect_suspension(prev_ev, curr_ev, next_ev) -> str:
    if not prev_ev or not next_ev:
        return "NONE"
    held = prev_ev["pcs"] & curr_ev["pcs"]
    if not held:
        return "NONE"
    for pc in held:
        if (pc - 1) % 12 in next_ev["pcs"]:
            interval = (pc - min(curr_ev["pcs"])) % 12
            return _SUSPENSION_INTERVALS.get(interval, "7-6")
    return "NONE"

def _detect_cadence(prev_rn: Optional[str], curr_rn: str, is_phrase_boundary: bool) -> str:
    if not is_phrase_boundary or not prev_rn:
        return "NONE"
    return _CADENCE_PATTERNS.get((prev_rn, curr_rn), "NONE")

def _detect_modulation(prev_key, curr_key, beats_since_last: float) -> str:
    if not prev_key or not curr_key or beats_since_last < MOD_MIN_BEATS:
        return "NONE"
    if prev_key.tonic.name == curr_key.tonic.name and prev_key.mode != curr_key.mode:
        return "PARALLEL"
    try:
        if curr_key.tonic.name == prev_key.relative.tonic.name and curr_key.mode != prev_key.mode:
            return "RELATIVE"
    except Exception:
        pass
    try:
        semitones = m21.interval.Interval(prev_key.tonic, curr_key.tonic).semitones % 12
        return {7: "DOMINANT", 5: "SUBDOMINANT", 3: "MEDIANT", 4: "MEDIANT", 8: "SUBMEDIANT", 9: "SUBMEDIANT"}.get(semitones, "CHROMATIC")
    except Exception:
        return "CHROMATIC"

def _relabel_cadential_64(tokens: list[HarmonicToken]) -> list[HarmonicToken]:
    result = list(tokens)
    n = len(result)
    for i in range(n - 1):
        if result[i].roman_numeral != "I64":
            continue
        found_v = any(
            result[j].roman_numeral in _CAD64_V_FORMS for j in range(i + 1, min(i + 1 + CAD64_LOOKAHEAD, n))
        )
        if found_v:
            result[i] = replace(result[i], roman_numeral="Cad64")
    return result

# ── Core segmentation ───────────────────────────────────────────────────────

def segment_file(path: Path, function_tag="UNSPECIFIED") -> list[HarmonicToken]:
    if not HAS_MUSIC21:
        raise RuntimeError("music21 is required")
    score = converter.parse(str(path))
    key_map = _build_key_map(score)
    events = _chordify_and_merge(score)
    if not events:
        raise ValueError(f"No chord events extracted from {path.name}")
    phrase_ends = _detect_phrase_boundaries(events)

    tokens = []
    prev_rn, prev_key = None, None
    beats_in_key = 0.0
    phrase_started = False

    for i, ev in enumerate(events):
        local_key = _key_at_offset(key_map, ev["offset"])
        rn_str = _to_roman(ev["chord"], local_key) or "I"
        is_phrase_end = i in phrase_ends
        is_phrase_start = not phrase_started or (i > 0 and (i - 1) in phrase_ends)
        phrase_mark = "NONE"
        if is_phrase_start and is_phrase_end:
            phrase_mark = "END"
        elif is_phrase_start:
            phrase_mark = "START"
            phrase_started = True
        elif is_phrase_end:
            phrase_mark = "END"

        cadence = _detect_cadence(prev_rn, rn_str, is_phrase_end)
        suspension = _detect_suspension(
            events[i - 1] if i > 0 else None,
            ev,
            events[i + 1] if i + 1 < len(events) else None,
        )

        mod_target = "NONE"
        if prev_key and local_key.tonic.name != prev_key.tonic.name:
            mod_target = _detect_modulation(prev_key, local_key, beats_in_key)
            beats_in_key = 0.0

        tok = HarmonicToken(
            roman_numeral=rn_str,
            duration=ev["dur"],
            key=_m21_key_to_str(local_key),
            meter="4/4",
            phrase_mark=phrase_mark,
            suspension=suspension,
            cadence=cadence,
            function_tag=function_tag,
            mod_target=mod_target,
            struct_mark="NONE",
            measure_num=ev["measure"],
            beat=ev["beat"],
        )
        errs = tok.validate()
        if errs:
            log.warning("Token validation failed m%s: %s", ev["measure"], errs)
        tokens.append(tok)
        prev_rn, prev_key = rn_str, local_key
        beats_in_key += ev["dur"]

    return _relabel_cadential_64(tokens)

# ── Corpus processing ───────────────────────────────────────────────────────

_EXTENSIONS = {".mxl", ".xml", ".musicxml", ".krn", ".mid", ".midi"}

def process_corpus(input_dir: Path, output_dir: Path, function_tag="UNSPECIFIED") -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    files = [f for f in sorted(input_dir.rglob("*")) if f.suffix.lower() in _EXTENSIONS]
    stats = {"total": len(files), "success": 0, "failed": 0, "errors": []}

    for path in files:
        out_path = output_dir / f"{path.stem}.seq"
        try:
            tokens = segment_file(path, function_tag=function_tag)
            write_sequence(tokens, out_path)
            stats["success"] += 1
            log.info("  OK %s (%d tokens)", path.name, len(tokens))
        except Exception as exc:
            stats["failed"] += 1
            stats["errors"].append({"file": str(path), "error": str(exc)})
            log.error("  FAIL %s %s", path.name, exc)

    return stats

# ── Entry point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Segment scores into HarmonicToken .seq files")
    parser.add_argument("--input", required=True, help="Input directory")
    parser.add_argument("--output", default="output/sequences", help="Output directory")
    parser.add_argument("--function", default="UNSPECIFIED", choices=[
        "PRELUDE", "OFFERTORY", "COMMUNION", "POSTLUDE", "FUNERAL", "GENERAL", "UNSPECIFIED"])
    parser.add_argument("--log", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log), format="%(levelname)-5s | %(message)s", stream=sys.stdout)
    stats = process_corpus(Path(args.input), Path(args.output), args.function)

    width = 50
    print(f"\n{'=' * width}")
    print(f"  Processed : {stats['total']}")
    print(f"  Success   : {stats['success']}")
    print(f"  Failed    : {stats['failed']}")
    if stats["errors"]:
        print("\n  Failed files:")
        for e in stats["errors"]:
            print(f"    {e['file']}: {e['error']}")
    print(f"{'=' * width}\n")
    sys.exit(0 if stats["failed"] == 0 else 1)

if _name_ == "_main_":
    main()