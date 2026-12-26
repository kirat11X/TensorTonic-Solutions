import numpy as np

def adam_step(
    param,
    grad,
    m,
    v,
    t: int,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (param_new, m_new, v_new) as NumPy arrays.
    """
    p = np.asarray(param, dtype=np.float64)
    g = np.asarray(grad, dtype=np.float64)
    m_arr = np.asarray(m, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)

    one_minus_b1 = 1.0 - beta1
    one_minus_b2 = 1.0 - beta2

    # Step 1 & 2: Update moments with minimal temporary allocations
    m_new = m_arr * beta1
    m_new += one_minus_b1 * g

    g_sq = g * g
    v_new = v_arr * beta2
    v_new += one_minus_b2 * g_sq

    # Step 3 & 4: Fold bias correction into effective step size
    bias_corr1 = 1.0 - beta1 ** t
    bias_corr2 = 1.0 - beta2 ** t
    step_size = lr * np.sqrt(bias_corr2) / bias_corr1

    denom = np.sqrt(v_new)
    denom += eps * np.sqrt(bias_corr2)

    param_new = p - step_size * (m_new / denom)
    return param_new, m_new, v_new