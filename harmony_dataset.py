%%writefile harmony_dataset.py
import json
from torch.utils.data import Dataset

class HarmonyDataset(Dataset):
    """
    PyTorch Dataset to load sequences.json
    Each item is a list of chord strings for a piece.
    """
    def __init__(self, json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            self.data = list(json.load(f).values())

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def collate_fn(batch):
    return batch