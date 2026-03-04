# harmony_dataset.py

import json
from pathlib import Path
from torch.utils.data import Dataset
import torch

class HarmonyDataset(Dataset):
    def __init__(self, json_path: Path, token2idx: dict = None):
        self.sequences = json.loads(json_path.read_text(encoding="utf-8"))

        if token2idx is None:
            unique_tokens = sorted({t for seq in self.sequences for t in seq})
            self.token2idx = {t: i+1 for i, t in enumerate(unique_tokens)}  # reserve 0 for PAD
        else:
            self.token2idx = token2idx

        self.idx2token = {i: t for t, i in self.token2idx.items()}
        self.int_sequences = [
            torch.tensor([self.token2idx[t] for t in seq], dtype=torch.long)
            for seq in self.sequences
        ]

    def __len__(self):
        return len(self.int_sequences)

    def __getitem__(self, idx):
        return self.int_sequences[idx]

def collate_fn(batch, pad_token=0):
    max_len = max(seq.size(0) for seq in batch)
    padded = torch.full((len(batch), max_len), pad_token, dtype=torch.long)
    for i, seq in enumerate(batch):
        padded[i, :seq.size(0)] = seq
    return padded