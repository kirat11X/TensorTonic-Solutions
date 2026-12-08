
import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    if not seqs:
        return np.empty((0, 0), dtype=np.int32)

    if max_len is None:
        max_len = max(len(seq) for seq in seqs)

    padded_seqs = np.full((len(seqs), max_len), pad_value, dtype=np.int32)

    for i, seq in enumerate(seqs):
        length = min(len(seq), max_len)
        padded_seqs[i, :length] = seq[:length]

    return padded_seqs
