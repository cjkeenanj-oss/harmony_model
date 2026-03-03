import json
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import torch

class HarmonyDataset(Dataset):
    def _init_(self, json_path: Path, token2idx: dict = None):
        """
        json_path: path to sequences.json produced by seq preprocessing
        token2idx: optional dict mapping token strings to integer IDs
        """
        self.sequences = json.loads(json_path.read_text(encoding="utf-8"))

        # Build vocabulary if not provided
        if token2idx is None:
            unique_tokens = sorted({t for seq in self.sequences for t in seq})
            self.token2idx = {t: i+1 for i, t in enumerate(unique_tokens)}  # +1 to reserve 0 for PAD
        else:
            self.token2idx = token2idx

        self.idx2token = {i: t for t, i in self.token2idx.items()}

        # Convert sequences to integer tensors
        self.int_sequences = [
            torch.tensor([self.token2idx[t] for t in seq], dtype=torch.long)
            for seq in self.sequences
        ]

    def _len_(self):
        return len(self.int_sequences)

    def _getitem_(self, idx):
        return self.int_sequences[idx]

def collate_fn(batch, pad_token=0):
    """
    Pads batch of sequences to max length in batch
    Returns tensor of shape (batch_size, seq_len)
    """
    max_len = max(seq.size(0) for seq in batch)
    padded = torch.full((len(batch), max_len), pad_token, dtype=torch.long)
    for i, seq in enumerate(batch):
        padded[i, :seq.size(0)] = seq
    return padded

# Example usage
if _name_ == "_main_":
    import argparse

    parser = argparse.ArgumentParser(description="PyTorch Dataset for Harmonic Tokens")
    parser.add_argument("--input", required=True, help="Path to sequences.json")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    args = parser.parse_args()

    dataset = HarmonyDataset(Path(args.input))
    dataloader = DataLoader(dataset, batch_size=args.batch, shuffle=True, collate_fn=collate_fn)

    print(f"Vocabulary size: {len(dataset.token2idx)}")
    for batch in dataloader:
        print(batch.shape)  # (batch_size, max_seq_len)
        break