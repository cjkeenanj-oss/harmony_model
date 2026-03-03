import torch
from torch import nn, optim
from harmony_dataset import HarmonyDataset

# Dummy model
class HarmonyModel(nn.Module):
    def _init_(self, vocab_size=100, hidden=128):
        super()._init_()
        self.embed = nn.Embedding(vocab_size, hidden)
        self.rnn = nn.LSTM(hidden, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, vocab_size)

    def forward(self, x):
        x = self.embed(x)
        out, _ = self.rnn(x)
        return self.fc(out)

# Load dataset
dataset = HarmonyDataset(["../sequences.json"])  # replace with actual .seq files
loader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=True)

model = HarmonyModel()
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

for epoch in range(2):
    for batch in loader:
        # convert tokens to dummy indices
        batch_idx = torch.randint(0, 100, (len(batch), 10))
        optimizer.zero_grad()
        output = model(batch_idx)
        loss = criterion(output.view(-1, 100), batch_idx.view(-1))
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch} done, loss {loss.item():.4f}")