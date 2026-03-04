%%writefile data_loader.py
import json
from pathlib import Path

def save_sequences(sequences, output_path):
    out_path = Path(output_path)
    out_path.write_text(json.dumps(sequences, indent=2), encoding="utf-8")

def load_sequences(input_path):
    with open(input_path, "r", encoding="utf-8") as f:
        return json.load(f)