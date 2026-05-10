import pandas as pd
import numpy as np
from sigmoid import squeezed_logistic
import matplotlib.pyplot as plt

def integrate(x: np.ndarray, y: np.ndarray) -> float:
    I = 0
    for i in range(len(x) - 1):
        I += ((y[i] + y[i+1])/2)*(x[i] - x[i+1])
    return I

def prauc(model, data: pd.DataFrame):
    X = data.loc[:, data.columns != "y"]
    y = data["y"]

    threshold = squeezed_logistic(100000, 2)
    P_1 = model.predict_proba(X)[:, 1]
    y_hat = (P_1[:, None] > threshold).astype("int")
    TP = np.sum(y_hat[y == 1], axis=0)
    FP = np.sum(y_hat[y == 0], axis=0)
    FN = -np.sum(y_hat[y == 1] - 1, axis=0)
    precision = TP/np.clip((TP + FP), 1, None)
    recall = TP/np.clip((TP + FN), 1, None)
    sorted_index = recall.argsort()
    recall = recall[sorted_index[::-1]]
    precision = precision[sorted_index[::-1]]
    if max(recall[1:] - recall[:-1]) > 100/(X.shape[0]):
        print(f"Recorded gap of {max(recall[1:] - recall[:-1])} when calculating recall")

    return integrate(recall, precision)