# harmony_dataset.py
import json
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from token_schema import TOKEN_TO_IDX, PAD_IDX, BOS_IDX, EOS_IDX, UNK_IDX


class HarmonyDataset(Dataset):
    """
    Loads sequences.json and converts each chord sequence into a
    padded integer tensor ready for model input.

    Each item is a 1-D LongTensor:  [BOS, chord_1, chord_2, ..., EOS]
    Unknown chords are mapped to UNK_IDX.
    """

    def __init__(self, json_path):
        from data_loader import load_sequences          # ✅ uses data_loader
        raw = load_sequences(json_path)
        self.data = list(raw.values())

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        chord_seq = self.data[idx]
        token_ids = (
            [BOS_IDX]
            + [TOKEN_TO_IDX.get(chord, UNK_IDX) for chord in chord_seq]
            + [EOS_IDX]
        )
        return torch.tensor(token_ids, dtype=torch.long)


def collate_fn(batch):
    """
    Pads a list of variable-length LongTensors to the same length
    and stacks them into a single (batch_size, max_seq_len) tensor.
    """
    return pad_sequence(batch, batch_first=True, padding_value=PAD_IDX)
