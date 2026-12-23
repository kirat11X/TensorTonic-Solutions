import numpy as np


def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Create sinusoidal position values with shape (seq_len, d_model).

    Even columns use sine and odd columns use cosine. Each pair of columns
    uses a frequency that gets slower as the column index increases.
    """
    if seq_len < 0:
        raise ValueError("seq_len must be non-negative")
    if d_model <= 0:
        raise ValueError("d_model must be positive")
    if base <= 0:
        raise ValueError("base must be positive")

    encoding = np.zeros((seq_len, d_model))

    for pos in range(seq_len):
        for column in range(d_model):
            # The column pair (0, 1) uses i=0, (2, 3) uses i=1, and so on.
            i = column // 2
            angle = pos / (base ** (2 * i / d_model))

            if column % 2 == 0:
                encoding[pos, column] = np.sin(angle)
            else:
                encoding[pos, column] = np.cos(angle)

    return encoding