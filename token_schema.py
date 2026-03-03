from _future_ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

# ── Constants ───────────────────────────────────────────────────────────────
VALID_ROMAN_NUMERALS = {
    "I","I6","I64","ii","ii6","iii","IV","IV6","V","V6","V64","V65","V7",
    "vi","vi6","vii","Cad64"
}

VALID_DURATIONS = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]

VALID_METERS = {"2/4","3/4","4/4","6/8"}

# ── HarmonicToken ───────────────────────────────────────────────────────────
@dataclass
class HarmonicToken:
    roman_numeral: str
    duration: float
    key: str
    meter: str
    phrase_mark: str = "NONE"
    suspension: str = "NONE"
    cadence: str = "NONE"
    function_tag: str = "UNSPECIFIED"
    mod_target: str = "NONE"
    struct_mark: str = "NONE"
    measure_num: int = 0
    beat: Optional[float] = None

    def validate(self) -> List[str]:
        """Return a list of errors for invalid token fields."""
        errs = []
        if self.roman_numeral not in VALID_ROMAN_NUMERALS:
            errs.append(f"Invalid RN: {self.roman_numeral}")
        if self.duration not in VALID_DURATIONS:
            errs.append(f"Invalid duration: {self.duration}")
        if self.meter not in VALID_METERS:
            errs.append(f"Invalid meter: {self.meter}")
        return errs

# ── Sequence I/O ────────────────────────────────────────────────────────────
def write_sequence(tokens: List[HarmonicToken], path: Path) -> None:
    """
    Save a list of HarmonicTokens to a .seq file.
    Format: one token per line, fields tab-separated
    """
    lines = []
    for t in tokens:
        fields = [
            t.roman_numeral,
            str(t.duration),
            t.key,
            t.meter,
            t.phrase_mark,
            t.suspension,
            t.cadence,
            t.function_tag,
            t.mod_target,
            t.struct_mark,
            str(t.measure_num),
            str(t.beat if t.beat is not None else 0),
        ]
        lines.append("\t".join(fields))
    path.write_text("\n".join(lines), encoding="utf-8")

def read_sequence(path: Path) -> List[HarmonicToken]:
    """Load a .seq file into a list of HarmonicTokens."""
    tokens = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) != 12:
            continue
        tok = HarmonicToken(
            roman_numeral = parts[0],
            duration      = float(parts[1]),
            key           = parts[2],
            meter         = parts[3],
            phrase_mark   = parts[4],
            suspension    = parts[5],
            cadence       = parts[6],
            function_tag  = parts[7],
            mod_target    = parts[8],
            struct_mark   = parts[9],
            measure_num   = int(parts[10]),
            beat          = float(parts[11]),
        )
        tokens.append(tok)
    return tokens