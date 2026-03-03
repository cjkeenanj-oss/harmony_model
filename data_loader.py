from pathlib import Path
from token_schema import read_sequence, HarmonicToken
import json

def seq_to_token_str(token: HarmonicToken) -> str:
    """
    Convert HarmonicToken to a string representation for modeling.
    Here we use RN + optional duration and phrase marks.
    Example: 'I_1.0_START', 'V7_0.5_NONE'
    """
    return f"{token.roman_numeral}{token.duration}{token.phrase_mark}"

def load_corpus(seq_dir: Path) -> list[list[str]]:
    """
    Load all .seq files in seq_dir into a list of token sequences.
    Each file becomes one sequence (list of strings).
    """
    sequences = []
    for seq_file in sorted(seq_dir.glob("*.seq")):
        tokens = read_sequence(seq_file)
        token_seq = [seq_to_token_str(t) for t in tokens]
        sequences.append(token_seq)
    return sequences

def save_sequences(sequences: list[list[str]], out_path: Path):
    """Save sequences to JSON for easy loading during training."""
    out_path.write_text(json.dumps(sequences, indent=2), encoding="utf-8")

if _name_ == "_main_":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare seq files for training")
    parser.add_argument("--input", required=True, help="Directory of .seq files")
    parser.add_argument("--output", default="sequences.json", help="Output JSON file")
    args = parser.parse_args()

    seq_dir = Path(args.input)
    sequences = load_corpus(seq_dir)
    save_sequences(sequences, Path(args.output))

    print(f"Loaded {len(sequences)} sequences from {seq_dir}")
    print(f"Saved to {args.output}")