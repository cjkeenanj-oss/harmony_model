# train_model.py

import torch
from torch import nn
from torch.utils.data import DataLoader
from harmony_dataset import HarmonyDataset, collate_fn
from pathlib import Path

class HarmonyTransformer(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, nhead=8, num_layers=4, dim_feedforward=512, dropout=0.1, pad_token=0):
        super()._init_()
        self.embedding = nn.Embedding(vocab_size + 1, embed_dim, padding_idx=pad_token)
        self.pos_encoder = nn.Embedding(1000, embed_dim)
        self.transformer = nn.Transformer(
            d_model=embed_dim,
            nhead=nhead,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.fc_out = nn.Linear(embed_dim, vocab_size + 1)
        self.pad_token = pad_token

    def forward(self, src, tgt):
        src_embed = self.embedding(src) + self.pos_encoder(torch.arange(src.size(1), device=src.device))
        tgt_embed = self.embedding(tgt) + self.pos_encoder(torch.arange(tgt.size(1), device=tgt.device))
        src_mask = (src != self.pad_token)
        tgt_mask = (tgt != self.pad_token)
        out = self.transformer(src_embed, tgt_embed,
                               src_key_padding_mask=~src_mask,
                               tgt_key_padding_mask=~tgt_mask)
        return self.fc_out(out)

def train(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for batch in dataloader:
        batch = batch.to(device)
        src = batch[:, :-1]
        tgt = batch[:, 1:]
        optimizer.zero_grad()
        output = model(src, src)
        output = output.view(-1, output.size(-1))
        tgt = tgt.contiguous().view(-1)
        loss = criterion(output, tgt)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to sequences.json")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = HarmonyDataset(Path(args.input))
    dataloader = DataLoader(dataset, batch_size=args.batch, shuffle=True, collate_fn=collate_fn)

    vocab_size = len(dataset.token2idx)
    model = HarmonyTransformer(vocab_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    for epoch in range(args.epochs):
        loss = train(model, dataloader, optimizer, criterion, device)
        print(f"Epoch {epoch+1}/{args.epochs}, Loss: {loss:.4f}")

    print("Training complete.")