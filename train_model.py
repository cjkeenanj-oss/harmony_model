# train_transformer_upgraded.py
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from harmony_dataset import HarmonyDataset, collate_fn
from token_schema import VOCAB_SIZE, PAD_IDX, BOS_IDX, EOS_IDX

# ── Hyperparameters ──────────────────────────────────────────────
D_MODEL       = 64      # increase for more model capacity
NHEAD         = 4
NUM_LAYERS    = 2
BATCH_SIZE    = 8
EPOCHS        = 5
LEARNING_RATE = 0.001


class TransformerChordModel(nn.Module):
    """
    Embedding → TransformerEncoder → Linear next-token predictor.
    Input  : (batch, seq_len)          integer chord indices
    Output : (batch, seq_len, vocab)   logits over vocabulary
    """

    def __init__(self, vocab_size: int, d_model: int, nhead: int, num_layers: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD_IDX)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            batch_first=True,
            dim_feedforward=d_model * 4,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc_out  = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor, src_key_padding_mask: torch.Tensor | None = None, mask: torch.Tensor | None = None):
        embedded = self.embedding(x)       # (B, S, D)
        encoded  = self.encoder(embedded, mask=mask, src_key_padding_mask=src_key_padding_mask)
        return self.fc_out(encoded)        # (B, S, vocab)


def make_padding_mask(x: torch.Tensor, pad_idx: int) -> torch.Tensor:
    """Boolean mask where True = PAD token."""
    return x == pad_idx


def make_causal_mask(seq_len: int, device) -> torch.Tensor:
    """
    Upper-triangular causal mask for autoregressive prediction.
    Returns shape (seq_len, seq_len) with -inf in positions to mask.
    """
    return torch.triu(torch.ones(seq_len, seq_len, device=device) * float('-inf'), diagonal=1)


def train(model, loader, optimizer, loss_fn, epochs, device):
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch in loader:
            batch = batch.to(device)
            if batch.size(1) < 2:
                continue

            inputs  = batch[:, :-1]  # remove EOS for input
            targets = batch[:, 1:]   # remove BOS for target
            pad_mask = make_padding_mask(inputs, PAD_IDX).to(device)
            causal_mask = make_causal_mask(inputs.size(1), device)

            optimizer.zero_grad()
            logits = model(inputs, src_key_padding_mask=pad_mask, mask=causal_mask)
            loss = loss_fn(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1)
            )
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / max(len(loader), 1)
        print(f"Epoch {epoch+1}/{epochs}  |  avg loss: {avg_loss:.4f}")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load dataset
    dataset = HarmonyDataset("sequences.json")
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

    # Initialize model
    model = TransformerChordModel(
        vocab_size=VOCAB_SIZE,
        d_model=D_MODEL,
        nhead=NHEAD,
        num_layers=NUM_LAYERS
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn   = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    print(f"Dataset: {len(dataset)} sequences  |  Batches/epoch: {len(loader)}")
    train(model, loader, optimizer, loss_fn, EPOCHS, device)

    torch.save(model.state_dict(), "transformer_chords.pt")
    print("Model saved to transformer_chords.pt")
