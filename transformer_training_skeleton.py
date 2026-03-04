# transformer_training_skeleton.py
# Minimal skeleton for training Transformer on harmony sequences

from train_model import HarmonyTransformer
from harmony_dataset import HarmonyDataset, collate_fn
from torch.utils.data import DataLoader
import torch
from pathlib import Path

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset = HarmonyDataset(Path("data/sequences.json"))
dataloader = DataLoader(dataset, batch_size=16, shuffle=True, collate_fn=collate_fn)

vocab_size = len(dataset.token2idx)
model = HarmonyTransformer(vocab_size).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = torch.nn.CrossEntropyLoss(ignore_index=0)

# Training loop skeleton
for epoch in range(10):
    total_loss = 0
    for batch in dataloader:
        batch = batch.to(device)
        src = batch[:, :-1]
        tgt = batch[:, 1:]
        optimizer.zero_grad()
        output = model(src, src)
        loss = criterion(output.view(-1, output.size(-1)), tgt.contiguous().view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}, Loss: {total_loss/len(dataloader):.4f}")