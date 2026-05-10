from scipy.optimize import minimize
import numpy as np
from scipy.optimize import minimize
import numpy as np
import pandas as pd
from cv import kfold
from split import split
from sigmoid import squeezed_logistic
from qda import QDA
from lda import LDA

def integrate(x: np.ndarray, y: np.ndarray) -> float:
    I = 0
    for i in range(len(x) - 1):
        I += ((y[i] + y[i+1])/2)*(x[i] - x[i+1])
    return I

def CV_regularize_covariance(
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

    # Train three models for each fold
    models = [
        [
            QDA(),
            LDA()
        ] for _ in range(folds)
    ]

    for i in range(folds):
        models[i][0].fit(CV_training[i])
        models[i][1].fit(CV_training[i])

    def inv_prauc(alpha_gamma: np.ndarray) -> float:
        alpha = alpha_gamma[0]
        gamma = alpha_gamma[1]

        score = 0
        for i in range(folds):
            qda = models[i][0]
            lda = models[i][1]

            rda = QDA()
            rda.mu_0 = qda.mu_0
            rda.mu_1 = qda.mu_1
            rda.sd_0 = qda.sd_0
            rda.sd_1 = alpha*qda.sd_1 + (1-alpha)*lda.sd

            rda.R_0 = qda.R_0
            rda.R_1 = alpha*qda.R_1 + (1-alpha)*(gamma*lda.R + (1-gamma)*I)

            _, _, X = split(CV_validation[i])
            y = CV_validation[i]["y"]
            threshold = squeezed_logistic(10000, 2)
            y_hat = rda.classify(X, threshold)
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