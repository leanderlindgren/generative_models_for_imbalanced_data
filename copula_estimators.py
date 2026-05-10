import scipy.stats as stats
from scipy.optimize import minimize
import gauss_copula
import pymanopt
from pymanopt.manifolds import Product, Sphere
from autograd.tracer import getval
import autograd.numpy as anp
import numpy as np
import pandas as pd
from cv import kfold
from split import split
from sigmoid import squeezed_logistic
import logging

def symmetric_from_vector(v: np.ndarray, d: int) -> np.ndarray:
    L = np.zeros([d, d])

    j = 0
    for i in range(d):
        L[i, i:] = v[j:j+d-i]
        L[i] /= np.linalg.norm(L[i])
        j += d - i - 1

    return L@(L.T)

def l(u: np.ndarray, R: np.ndarray) -> float:
    u = u.T
    y = stats.norm.ppf(u)
    M = anp.identity(R.shape[0]) - anp.linalg.inv(R)
    return ((1/2)*anp.sum(y*(M@y), axis=0)) - (1/2)*anp.log(anp.linalg.det(R))

def integrate(x: np.ndarray, y: np.ndarray) -> float:
    I = 0
    for i in range(len(x) - 1):
        I += ((y[i] + y[i+1])/2)*(x[i] - x[i+1])
    return I

def estimate_mean(x: np.ndarray) -> np.ndarray:
    return stats.tmean(x, axis=0)

def estimate_sd(x: np.ndarray) -> np.ndarray:
    return stats.tvar(x, axis=0)**(1/2)

def estimate_correlation(x: np.ndarray) -> np.ndarray:
    """Estimates the dxd correlation matrix of sample distribution using MLE"""
    d = x.shape[1]

    anp.random.seed(42)
    manifold = Product([Sphere(d - i) for i in range(d)])

    matrix = anp.random.normal(size=(d, d))
    matrix = 0.5 * (matrix + matrix.T)

    @pymanopt.function.autograd(manifold)
    def loglikelihood_correlation(
            *r_i
        ) -> float:

        L_rows = []

        for i, col in enumerate(r_i):
            zeros = anp.zeros(i)
            row = anp.concatenate([zeros, col])
            L_rows.append(row)

        L = anp.stack(L_rows)

        R = L@(L.T)
        if np.sum(np.isnan(getval(R))) > 0 or np.sum(np.isinf(getval(R))) > 0 or anp.linalg.det(R) <= 0:
            return np.inf
        loglikelihood = l(x, R)
        return -anp.sum(loglikelihood)

    problem = pymanopt.Problem(manifold, loglikelihood_correlation)
    optimizer = pymanopt.optimizers.SteepestDescent(verbosity=0)
    result = optimizer.run(problem)

    L_rows = []

    point = result.point
    for i, col in enumerate(point):
        zeros = np.zeros(i)
        row = np.concatenate([zeros, col])
        L_rows.append(row)

    L = np.stack(L_rows)

    R = L@(L.T)

    return R

def estimate_threshold(
        x_training: np.ndarray,
        y_training: np.ndarray,
        model: "gauss_copula.CopulaClassifier"
    ) -> float:

    threshold = np.array([0.5])

    def inv_accuracy(
            threshold: np.ndarray
        ) -> float:

        threshold = threshold[0]

        y_hat = model.classify(x_training)
        correct = (y_hat == y_training)
        return -np.sum(correct)/len(y_training)

    bounds = [
        (0, 1)
    ]

    results = minimize(inv_accuracy, threshold, bounds=bounds, method="Powell")
    return results.x[0]

def regularize_correlation(
        x_training: np.ndarray,
        y_training: np.ndarray,
        C_0: "gauss_copula.GaussianCopula",
        C_1: "gauss_copula.GaussianCopula",
        C: "gauss_copula.GaussianCopula"
    ) -> tuple[float, float]:
    """Estimates the alpha and gamma parameters
    for regularization of correlation matrix"""
    d = x_training.shape[1]

    alpha_gamma = np.ones(2)*0.5
    I = np.identity(d)

    pi_Y = np.sum(y_training)/len(y_training)

    R_1 = C_1.correlation
    R = C.correlation

    def predict(
            x: np.ndarray,
            C_0: gauss_copula.GaussianCopula,
            C_1: gauss_copula.GaussianCopula,
            threshold: np.ndarray = None
        ) -> np.ndarray:
        f_0 = C_0.p(x)
        f_1 = C_1.p(x)
        if not threshold is None:
            P = np.outer(pi_Y*f_1/((1 - pi_Y)*f_0 + pi_Y*f_1), np.ones(len(threshold)))
            return P > threshold
        else:
            return pi_Y*f_1/((1 - pi_Y)*f_0 + pi_Y*f_1) > 0.5

    def inv_prauc(alpha_gamma: np.ndarray) -> float:
        alpha = alpha_gamma[0]
        gamma = alpha_gamma[1]

        R_1_star = alpha*R_1 + (1-alpha)*(gamma*R + (1-gamma)*I)

        C_1_star = C_1.copy()
        C_1_star.correlation = R_1_star

        threshold = squeezed_logistic(10000, 2)
        y_hat = predict(x_training, C_0, C_1_star, threshold)
        TP = np.sum(y_hat[y_training == 1], axis=0)
        FP = np.sum(y_hat[y_training == 0], axis=0)
        FN = -np.sum(y_hat[y_training == 1] - 1, axis=0)
        precision = TP/np.clip((TP + FP), 1, None)
        recall = TP/np.clip((TP + FN), 1, None)
        sorted_index = recall.argsort()
        recall = recall[sorted_index[::-1]]
        precision = precision[sorted_index[::-1]]
        return -integrate(recall, precision)

    bounds = [
        (0, 1),
        (0, 1)
    ]

    alpha_gamma = minimize(inv_prauc, alpha_gamma, bounds=bounds, method="Powell")
    # alpha_gamma = minimize(inv_prauc, alpha_gamma.x, bounds=bounds, method="L-BFGS-B")
    alpha = alpha_gamma.x[0]
    gamma = alpha_gamma.x[1]

    return alpha, gamma

def CV_regularize_correlation(
        data: pd.DataFrame,
        folds: int
    ) -> tuple[float, float]:
    """Estimates the alpha and gamma parameters
    for regularization of correlation matrix
    using K-fold CV"""
    CV_training, CV_validation = kfold(data, folds)

    n, d = data.shape
    d -= 1

    alpha_gamma = np.ones(2)*0.5
    I = np.identity(d)

    pi_Y = np.sum(data["y"])/len(data["y"])

    # Train three models for each fold
    models = [
        [
            gauss_copula.GaussianCopula(),
            gauss_copula.GaussianCopula(),
            gauss_copula.GaussianCopula()
        ] for _ in range(folds)
    ]

    for i in range(folds):
        X_0, X_1, X = split(CV_training[i])

        models[i][0].fit(X_0, simple=False)
        models[i][1].fit(X_1)
        models[i][2].fit(X)

    def predict(
            x: np.ndarray,
            C_0: gauss_copula.GaussianCopula,
            C_1: gauss_copula.GaussianCopula,
            threshold: np.ndarray = None
        ) -> np.ndarray:
        f_0 = C_0.p(x)
        f_1 = C_1.p(x)
        if not threshold is None:
            P = np.outer(pi_Y*f_1/((1 - pi_Y)*f_0 + pi_Y*f_1), np.ones(len(threshold)))
            return P > threshold
        else:
            return pi_Y*f_1/((1 - pi_Y)*f_0 + pi_Y*f_1) > 0.5

    def inv_prauc(alpha_gamma: np.ndarray) -> float:
        alpha = alpha_gamma[0]
        gamma = alpha_gamma[1]

        score = 0
        for i in range(folds):
            C_0 = models[i][0]
            C_1 = models[i][1]
            C = models[i][2]

            R_1 = C_1.correlation
            R = C.correlation

            R_1_star = alpha*R_1 + (1-alpha)*(gamma*R + (1-gamma)*I)

            C_1_star = C_1.copy()
            C_1_star.correlation = R_1_star

            _, _, X = split(CV_validation[i])
            y = CV_validation[i]["y"]
            threshold = squeezed_logistic(10000, 2)
            y_hat = predict(X, C_0, C_1_star, threshold)
            TP = np.sum(y_hat[y == 1], axis=0)
            FP = np.sum(y_hat[y == 0], axis=0)
            FN = -np.sum(y_hat[y == 1] - 1, axis=0)
            precision = TP/np.clip((TP + FP), 1, None)
            recall = TP/np.clip((TP + FN), 1, None)
            sorted_index = recall.argsort()
            recall = recall[sorted_index[::-1]]
            precision = precision[sorted_index[::-1]]
            if max(recall[1:] - recall[:-1]) > 100/n:
                print(f"Recorded gap of {max(recall[1:] - recall[:-1])} when calculating recall")
            score -= integrate(recall, precision)

        return score

    bounds = [
        (0, 1),
        (0, 1)
    ]

    alpha_gamma = minimize(inv_prauc, alpha_gamma, bounds=bounds, method="Powell")
    # alpha_gamma = minimize(inv_prauc, alpha_gamma.x, bounds=bounds, method="L-BFGS-B")
    alpha = alpha_gamma.x[0]
    gamma = alpha_gamma.x[1]

    return alpha, gamma