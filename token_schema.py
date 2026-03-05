# token_schema.py

# ── Special tokens ──────────────────────────────────────────────────────────
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"

SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]

# ── Chord vocabulary ─────────────────────────────────────────────────────────
CHORD_TOKENS = [
    # Major triads
    "C", "C#", "Db", "D", "D#", "Eb", "E", "F",
    "F#", "Gb", "G", "G#", "Ab", "A", "A#", "Bb", "B",
    # Minor triads
    "Cm", "C#m", "Dm", "D#m", "Ebm", "Em", "Fm",
    "F#m", "Gm", "G#m", "Abm", "Am", "A#m", "Bbm", "Bm",
    # 7th chords
    "Cmaj7", "Dm7", "Em7", "Fmaj7", "G7", "Am7", "Bm7b5",
    "Dmaj7", "Emaj7", "Amaj7", "Bmaj7",
    "C7", "D7", "E7", "F7", "A7", "B7",
    # Diminished / Augmented / Suspended
    "Cdim", "Ddim", "Edim", "Fdim", "Gdim", "Adim", "Bdim",
    "Caug", "Daug", "Eaug", "Faug", "Gaug", "Aaug", "Baug",
    "Csus2", "Csus4", "Dsus2", "Dsus4", "Esus4", "Fsus2",
    "Gsus2", "Gsus4", "Asus2", "Asus4",
]

TOKENS = SPECIAL_TOKENS + CHORD_TOKENS

# ── Index lookups ─────────────────────────────────────────────────────────────
TOKEN_TO_IDX = {token: idx for idx, token in enumerate(TOKENS)}
IDX_TO_TOKEN = {idx: token for idx, token in enumerate(TOKENS)}

# ── Convenience index constants ───────────────────────────────────────────────
PAD_IDX = TOKEN_TO_IDX[PAD_TOKEN]   # 0
UNK_IDX = TOKEN_TO_IDX[UNK_TOKEN]   # 1
BOS_IDX = TOKEN_TO_IDX[BOS_TOKEN]   # 2
EOS_IDX = TOKEN_TO_IDX[EOS_TOKEN]   # 3

VOCAB_SIZE = len(TOKENS)
