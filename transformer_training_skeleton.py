%%writefile transformer_training_skeleton.py
import torch
from torch import nn
from harmony_dataset import HarmonyDataset, collate_fn
from torch.utils.data import DataLoader

dataset = HarmonyDataset("sequences.json")
loader = DataLoader(dataset, batch_size=2, collate_fn=collate_fn)

class SimpleTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=32, nhead=2), num_layers=1
        )
    def forward(self, x):
        return x

model = SimpleTransformer()

for batch in loader:
    output = model(torch.randn(2, 10, 32))
    break
print("Transformer skeleton ready")