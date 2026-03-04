%%writefile pytorch_harmony_dataset.py
# Optional PyTorch variant
from torch.utils.data import Dataset
import json

class PyTorchHarmonyDataset(Dataset):
    def __init__(self, json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            self.data = list(json.load(f).values())
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        return self.data[idx]