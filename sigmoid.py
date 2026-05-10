import numpy as np

def squeezed_logistic(n: int, k: int) -> np.ndarray:
    """Sigmoid function [0, 1] -> [0, 1]"""
    x_0 = 0.5
    y = np.linspace(0, 1, n)
    y[1:-1] = 1/(1 + ((1-y[1:-1])*x_0 / (y[1:-1]*(1-x_0)))**k)
    return y