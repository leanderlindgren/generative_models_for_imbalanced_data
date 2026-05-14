import numpy as np
import scipy.stats as stats
import pandas as pd
from qda_estimators import estimate_correlation
from types import NoneType
from sigmoid import squeezed_logistic
from split import split

class QDA:
    def __init__(self,
            rng: np.random.Generator = np.random.default_rng()
        ):
        self._rng = rng
        self.pi_Y = -1

    def copy(self):
        model_copy = QDA()
        model_copy.mu_0 = self.mu_0.copy()
        model_copy.mu_1 = self.mu_1.copy()
        model_copy.sd_0 = self.sd_0.copy()
        model_copy.sd_1 = self.sd_1.copy()
        model_copy.R_0 = self.R_0.copy()
        model_copy.R_1 = self.R_1.copy()
        model_copy.pi_Y = self.pi_Y

        return model_copy

    def transform(self, X: pd.DataFrame, mu, sd):
        U = stats.norm.cdf(X, loc=mu, scale=sd)
        U = np.clip(U, a_min=1e-12, a_max=1-1e-12)
        Z = stats.norm.ppf(U, loc=0, scale=1)
        return Z

    def fit(self, data: pd.DataFrame):
        X_0, X_1, _ = split(data)

        y = data["y"]
        self.pi_Y = np.sum(y)/len(y)

        self.mu_0 = X_0.mean(axis=0)
        self.mu_1 = X_1.mean(axis=0)
        self.sd_0 = X_0.var(axis=0)**(0.5)
        self.sd_1 = X_1.var(axis=0)**(0.5)

        Z_0 = self.transform(X_0, self.mu_0, self.sd_0)
        Z_1 = self.transform(X_1, self.mu_1, self.sd_1)

        self.R_0 = estimate_correlation(Z_0)
        self.R_1 = estimate_correlation(Z_1)

    def _p_0(self, X: pd.DataFrame):
        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()
        Z = (X - self.mu_0.to_numpy()).T
        d = Z.shape[0]
        S = self.R_0*np.outer(self.sd_0, self.sd_0)
        M = np.linalg.inv(S)
        return np.exp(-(1/2)*np.sum((Z)*(M@Z), axis=0) - (1/2)*np.log(np.linalg.det(S)) - (d/2)*np.log(2*np.pi))

    def _p_1(self, X: pd.DataFrame):
        if isinstance(X, pd.DataFrame):
            X = X.to_numpy()
        Z = (X - self.mu_1.to_numpy()).T
        d = Z.shape[0]
        S = self.R_1*np.outer(self.sd_1, self.sd_1)
        M = np.linalg.inv(S)
        return np.exp(-(1/2)*np.sum((Z)*(M@Z), axis=0) - (1/2)*np.log(np.linalg.det(S)) - (d/2)*np.log(2*np.pi))

    def classify(self, X: pd.DataFrame, threshold: float):
        f_0 = self._p_0(X)
        f_1 = self._p_1(X)
        P_y = self.pi_Y
        if isinstance(threshold, NoneType):
            threshold = self.pi_Y
        elif isinstance(threshold, np.ndarray):
            threshold = threshold.T
        else:
            threshold = threshold

        prediction = (((P_y*f_1) / (((1 - P_y)*f_0) + P_y*f_1))[:, None] > threshold).astype("int")
        if len(prediction.shape) > 1 and prediction.shape[1] == 1:
            prediction = prediction[:, 0]
        return prediction

    def P(self, X: pd.DataFrame) -> np.ndarray:
        f_0 = self._p_0(X)
        f_1 = self._p_1(X)
        P_y = self.pi_Y
        return (P_y*f_1) / (((1 - P_y)*f_0) + P_y*f_1)

    def prauc(self, data: pd.DataFrame) -> float:
        X = data.loc[:, data.columns != "y"]
        y = data["y"]

        threshold = squeezed_logistic(100000, 2)
        y_hat = self.classify(X, threshold)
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

    def pr(self, data: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X = data.loc[:, data.columns != "y"]
        y = data["y"]

        threshold = squeezed_logistic(100000, 2)
        y_hat = self.classify(X, threshold)
        TP = np.sum(y_hat[y == 1], axis=0)
        FP = np.sum(y_hat[y == 0], axis=0)
        FN = -np.sum(y_hat[y == 1] - 1, axis=0)
        precision = TP/np.clip((TP + FP), 1, None)
        recall = TP/np.clip((TP + FN), 1, None)
        sorted_index = recall.argsort()
        recall = recall[sorted_index[::-1]]
        precision = precision[sorted_index[::-1]]
        return recall, precision

    def balanced_accuracy(self, data: pd.DataFrame) -> float:
        X = data.loc[:, data.columns != "y"]
        y = data["y"]

        y_hat = self.classify(X, self.pi_Y)
        TPR = np.sum(y_hat[y == 1], axis=0)/sum(y)
        TNR = np.sum(abs(y_hat[y == 0] - 1), axis=0)/(len(y) - sum(y))

        return (TPR + TNR)/2

def integrate(x: np.ndarray, y: np.ndarray) -> float:
    I = 0
    for i in range(len(x) - 1):
        I += ((y[i] + y[i+1])/2)*(x[i] - x[i+1])
    return I