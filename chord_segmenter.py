%%writefile chord_segmenter.py
from pathlib import Path
import json

def process_corpus(input_dir, output_file):
    input_dir = Path(input_dir)
    sequences = {}
    for file_path in sorted(input_dir.glob("*.xml")):
        sequences[file_path.stem] = ["C", "G", "Am", "F"]  # placeholder chords
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(sequences, f, indent=2)
    return sequences

def main():
    input_dir = Path("data")
    output_file = Path("sequences.json")
    sequences = process_corpus(input_dir, output_file)
    print(f"Saved {len(sequences)} sequences to {output_file}")

if __name__ == "__main__":
    main()