# chord_segmenter_upgraded.py
import argparse
from pathlib import Path
from music21 import converter, chord
from data_loader import save_sequences
from token_schema import TOKEN_TO_IDX, UNK_TOKEN

def normalize_chord(chord_name: str) -> str:
    """
    Normalize chord string for tokenization:
      - Convert ♯ → #, ♭ → b
      - If not in TOKEN_TO_IDX, return UNK_TOKEN
    """
    chord_name = chord_name.replace("♯", "#").replace("♭", "b")
    return chord_name if chord_name in TOKEN_TO_IDX else UNK_TOKEN


def map_quality(quality: str) -> str:
    """Map music21 quality strings to vocabulary tokens."""
    quality_map = {
        "major": "",
        "minor": "m",
        "dominant": "7",
        "diminished": "dim",
        "augmented": "aug",
        "half-diminished": "m7b5",
        "minor-major": "m(maj7)",
    }
    return quality_map.get(quality, quality)  # fallback to original if missing


def process_corpus(input_dir: Path, output_file: Path) -> dict:
    """
    Walk input_dir for .xml / .musicxml files, extract chord sequences,
    and save to output_file via data_loader.
    """
    input_dir = Path(input_dir)

    # Validate input directory
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory '{input_dir}' does not exist.")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"'{input_dir}' is not a directory.")

    # Gather all XML files
    xml_files = sorted(input_dir.rglob("*.xml")) + sorted(input_dir.rglob("*.musicxml"))
    xml_files = sorted(set(xml_files))
    if not xml_files:
        print(f"Warning: No .xml or .musicxml files found in '{input_dir}'. Output will be empty.")

    sequences = {}

    for file_path in xml_files:
        print(f"  Parsing: {file_path.name}")
        try:
            score = converter.parse(str(file_path))
        except Exception as e:
            print(f"  ⚠ Failed to parse {file_path.name}: {e}")
            continue  # Skip corrupted file

        chords_list = []
        for c in score.chordify().recurse().getElementsByClass(chord.Chord):
            root = c.root()
            if root:
                quality = c.quality if c.quality else ""
                quality = map_quality(quality)          # ← Critical fix
                chord_name = f"{root.name}{quality}"
                normalized = normalize_chord(chord_name)
                chords_list.append(normalized)

        sequences[file_path.stem] = chords_list

    # Persist sequences to JSON
    save_sequences(sequences, output_file)
    return sequences


def main():
    parser = argparse.ArgumentParser(description="Extract chord sequences from MusicXML files.")
    parser.add_argument("--input",  required=True, help="Directory containing .xml or .musicxml files")
    parser.add_argument("--output", required=True, help="Directory to write sequences.json")
    args = parser.parse_args()

    input_dir   = Path(args.input)
    output_file = Path(args.output) / "sequences.json"

    sequences = process_corpus(input_dir, output_file)
    print(f"Processed {len(sequences)} sequences.")


if __name__ == "__main__":
    main()