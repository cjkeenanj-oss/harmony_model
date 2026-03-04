# chord_segmenter.py
# Generates chord sequences from MusicXML/MIDI corpus

from pathlib import Path
from token_schema import HarmonicToken, write_sequence
import music21
import argparse

def parse_score(file_path: Path) -> list[HarmonicToken]:
    """Parse a single MusicXML or MIDI file into HarmonicTokens"""
    tokens = []
    score = music21.converter.parse(str(file_path))
    for part in score.parts:
        for measure in part.getElementsByClass(music21.stream.Measure):
            for chord in measure.getElementsByClass(music21.chord.Chord):
                rn = music21.analysis.harmony.chordSymbolFigureFromChord(chord)
                duration = chord.quarterLength
                key = score.analyze("key").tonic.name
                meter = f"{measure.timeSignature.numerator}/{measure.timeSignature.denominator}"
                token = HarmonicToken(
                    roman_numeral=rn,
                    duration=duration,
                    key=key,
                    meter=meter,
                    measure_num=measure.number,
                    beat=chord.beat
                )
                tokens.append(token)
    return tokens

def process_corpus(input_dir: Path, output_dir: Path, output_name="sequences.json"):
    output_path = output_dir / output_name
    output_dir.mkdir(parents=True, exist_ok=True)
    all_tokens = []
    for file_path in sorted(input_dir.glob(".")):
        if file_path.suffix.lower() not in [".xml",".mxl",".mid",".midi"]:
            continue
        tokens = parse_score(file_path)
        all_tokens.append(tokens)
        out_file = output_dir / f"{file_path.stem}.seq"
        write_sequence(tokens, out_file)
    # Save a combined JSON for training
    from data_loader import seq_to_token_str, save_sequences
    sequences = [[seq_to_token_str(t) for t in seq_list] for seq_list in all_tokens]
    save_sequences(sequences, output_path)
    return sequences

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input directory of MIDI/XML files")
    parser.add_argument("--output", default="data", help="Output directory for sequences")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    sequences = process_corpus(input_dir, output_dir)
    print(f"Processed {len(sequences)} files. Sequences saved to {output_dir}")

if __name__ == "__main__":
    main()