import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    T = np.asarray(T, dtype=float)
    points = np.asarray(points, dtype=float)
    is_single = points.ndim == 1

    if is_single:
        points = points.reshape(1, 3)

    # Convert to homogeneous coordinates (N, 4) and transform
    homog = np.hstack([points, np.ones((points.shape[0], 1))])
    transformed = (homog @ T.T)[:, :3]

    return transformed[0] if is_single else transformed