import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def loss(y_true: np.ndarray, y_predicted: np.ndarray) -> float:
    """
    Returns the binary cross-entropy loss.
    """
    n_samples = y_true.shape[0]
    return - (1 / n_samples) * np.sum(y_true * np.log(y_predicted + 1e-15) + (1 - y_true) * np.log(1 - y_predicted + 1e-15))    

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:

    
    n_samples, n_features = X.shape
    weights = np.zeros(n_features)
    bias = 0.0

    for _ in range(steps):
        linear_model = np.dot(X, weights) + bias
        y_predicted = _sigmoid(linear_model)

        # Compute gradients
        dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
        db = (1 / n_samples) * np.sum(y_predicted - y)

        # Update weights and bias
        weights -= lr * dw
        bias -= lr * db

    return weights, bias