# data_loader.py
import json
from pathlib import Path


def save_sequences(sequences, output_path):
    """Serialize a sequences dict to JSON at output_path."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)   # create parent dirs if needed
    out_path.write_text(json.dumps(sequences, indent=2), encoding="utf-8")
    print(f"Saved {len(sequences)} sequences to '{out_path}'")


def load_sequences(input_path):
    """Load a sequences dict from JSON. Raises a clear error if file is missing."""
    in_path = Path(input_path)
    if not in_path.exists():
        raise FileNotFoundError(
            f"Sequences file '{in_path}' not found. "
            "Run chord_segmenter.py first to generate it."
        )
    with open(in_path, "r", encoding="utf-8") as f:
        return json.load(f)
