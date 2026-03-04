%%writefile train_model.py
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from harmony_dataset import HarmonyDataset, collate_fn

BATCH_SIZE = 4
EPOCHS = 1
LEARNING_RATE = 0.001

dataset = HarmonyDataset("sequences.json")
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 10)
    def forward(self, x):
        return x

model = DummyModel()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
loss_fn = nn.MSELoss()

for epoch in range(EPOCHS):
    print(f"Epoch {epoch+1}")
    for batch in loader:
        optimizer.zero_grad()
        output = model(torch.randn(BATCH_SIZE, 10))
        loss = loss_fn(output, torch.randn(BATCH_SIZE, 10))
        loss.backward()
        optimizer.step()
    print("Finished epoch", epoch+1)

print("Training finished")