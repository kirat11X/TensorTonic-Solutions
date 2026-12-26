def gradient_descent_quadratic(a: float, b: float, c: float, x0: float, lr: float, steps: int) -> float:
    """
    Returns the final scalar x after the requested iterations.
    """
    x=x0
    y=a*x**2 + b*x + c

    for _ in range(steps):
        # Compute the gradient of the quadratic function
        gradient = 2 * a * x + b
        # Update x using the gradient and learning rate
        x -= lr * gradient

    return x