import torch
from torch.utils.data import Dataset

class HarmonyDataset(Dataset):
    def _init_(self, seq_files):
        self.data = []
        for f in seq_files:
            with open(f, "r") as fp:
                lines = fp.readlines()
                self.data.append([line.strip() for line in lines])

    def _len_(self):
        return sum(len(seq) for seq in self.data)

    def _getitem_(self, idx):
        # Simplified: return a token as string
        for seq in self.data:
            if idx < len(seq):
                return seq[idx]
            idx -= len(seq)