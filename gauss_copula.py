import numpy as np
import scipy.stats as stats
import pandas as pd
from copula_estimators import estimate_correlation, regularize_correlation, integrate, CV_regularize_correlation
from types import NoneType
from sigmoid import squeezed_logistic
from split import split

class GaussianCopula:
    def __init__(
            self,
            correlation: pd.DataFrame = None,
            distributions: list = None,
            parameters: list = None
        ):
        if isinstance(correlation, np.ndarray):
            d = correlation.shape[0]
            cols = [f"x_{i}" for i in range(d)]
            correlation = pd.DataFrame(correlation, columns=cols)
        self._R = correlation
        self._dists = distributions
        self._params = parameters

    @property
    def correlation(self):
        return self._R

    @correlation.setter
    def correlation(self, R: pd.DataFrame):
        self._R = R

    @property
    def sd(self):
        return self._sd

    @sd.setter
    def sd(self, sd):
        self._sd = sd

    def copy(self):
        C_copy = GaussianCopula(self.correlation)
        C_copy._dists = self._dists
        C_copy._params = self._params

        return C_copy

    def _f(self, x, i):
        dists = self._dists
        params = self._params

        for i in range(len(dists)):
            x_i = x.copy()
            dist = dists[i]
            if dist == stats.norm:
                loc = params[i]["loc"]
                scale = params[i]["scale"]
                margin = stats.norm.pdf(x_i, loc=loc, scale=scale)
            elif dist == stats.gamma:
                c = params[i]["constant"]
                x_i = np.clip(x_i - c, a_min = 1e-12, a_max = None)
                a = params[i]["a"]
                scale = params[i]["scale"]
                margin = stats.gamma.pdf(x_i, a=a, scale=scale)
            elif dist == stats.lognorm:
                c = params[i]["constant"]
                x_i = np.clip(x_i - c, a_min = 1e-12, a_max = None)
                s = params[i]["s"]
                scale = params[i]["scale"]
                margin = stats.lognorm.pdf(x_i, s=s, scale=scale)
            else:
                raise ValueError(f"Distribution {dist} is not supported.")

        if isinstance(x, pd.DataFrame):
            if np.sum(np.isnan(margin.to_numpy())) > 0:
                raise ValueError("The transformed data has nan values")
            if np.sum(abs(np.isinf(margin.to_numpy()))) > 0:
                raise ValueError("The transformed data has +- inf values")
        elif isinstance(x, np.ndarray):
            if np.sum(np.isnan(margin)) > 0:
                raise ValueError("The transformed data has nan values")
            if np.sum(abs(np.isinf(margin))) > 0:
                raise ValueError("The transformed data has +- inf values")

        return margin

    def transform_uniform(self, X: pd.DataFrame) -> pd.DataFrame:
        dists = self._dists
        params = self._params

        U = X.copy()

        for i in range(len(dists)):
            dist = dists[i]
            X_i = (X[f"x_{i}"]).copy()
            if dist == stats.norm:
                loc = params[i]["loc"]
                scale = params[i]["scale"]
                U[f"x_{i}"] = dist.cdf(X[f"x_{i}"], loc=loc, scale=scale)
            elif dist == stats.gamma:
                c = params[i]["constant"]
                X_i = np.clip(X_i - c, a_min = 1e-12, a_max = None)
                a = params[i]["a"]
                scale = params[i]["scale"]
                U[f"x_{i}"] = dist.cdf(X[f"x_{i}"], a=a, scale=scale)
            elif dist == stats.lognorm:
                c = params[i]["constant"]
                X_i = np.clip(X_i - c, a_min = 1e-12, a_max = None)
                s = params[i]["s"]
                scale = params[i]["scale"]
                U[f"x_{i}"] = dist.cdf(X[f"x_{i}"], s=s, scale=scale)
            else:
                raise ValueError(f"Distribution {dist} is not supported.")

        if np.sum(np.isnan(U.to_numpy())) > 0:
            raise ValueError("The transformed data has nan values")
        if np.sum(abs(np.isinf(U.to_numpy()))) > 0:
            raise ValueError("The transformed data has +- inf values")

        return np.clip(U, a_min = 1e-12, a_max = 1-1e-12)

    def _estimate_distributions(self, X: pd.DataFrame, simple: bool = True):
        d = X.shape[1]
        dists = [stats.norm, stats.gamma, stats.lognorm]

        estimated_dists = []
        params = []
        for i in range(d):
            scores = [0, 0, 0]
            X_i = (X[f"x_{i}"]).copy()
            c = min(X_i)
            mu = X_i.mean()
            sd = X_i.std()

            # Estimate MLE score for normal distribution
            scores[0] += sum(np.log(np.clip(stats.norm.pdf(X_i, loc=mu, scale=sd), 1e-12, None)))

            if not simple:
                # Make all data positive for remaining distributions
                X_i += 1e-12 - c

                # Estimate MLE score for gamma distribution
                a, _, theta = stats.gamma.fit(X_i, floc=0)
                scores[1] += sum(np.log(np.clip(stats.gamma.pdf(X_i, a=a, scale=theta), 1e-12, None)))

                # Estimate MLE score for lognormal distribution
                s = (np.log(X_i)).std()
                exp_mu = np.exp((np.log(X_i)).mean())
                scores[2] += sum(np.log(np.clip(stats.lognorm.pdf(X_i, s=s, scale=exp_mu), 1e-12, None)))

                best_dist = dists[scores.index(max(scores))]
                estimated_dists.append(best_dist)
                if best_dist == stats.norm:
                    params.append({"loc": mu, "scale": sd})
                elif best_dist == stats.gamma:
                    params.append({"a": a, "scale": theta, "constant": c})
                elif best_dist == stats.lognorm:
                    params.append({"s": s, "scale": exp_mu, "constant": c})
            else:
                estimated_dists.append(stats.norm)
                params.append({"loc": mu, "scale": sd})

        self._dists = estimated_dists
        self._params = params

    def fit(self, X: pd.DataFrame, simple: bool = True) -> None:
        self._estimate_distributions(X, simple)
        U = self.transform_uniform(X)
        R = estimate_correlation(U)
        cols = X.columns
        self._R = pd.DataFrame(R, columns=cols, index=cols)

    def _estimate_correlation(self, X: pd.DataFrame) -> None:
        """For fitting if distribution and parameters are already set"""
        U = self.transform_uniform(X)
        R = estimate_correlation(U)
        cols = X.columns
        self._R = pd.DataFrame(R, columns=cols, index=cols)

    def p(self, x: np.ndarray) -> float:
        # Data sets are typically structured with a column for
        # each parameter, so to accomodate this, we transpose
        # the matrix to have a row for each parameter
        u = self.transform_uniform(x).T
        d = x.shape[1]
        R = self._R
        y = stats.norm.ppf(u)
        M = np.identity(R.shape[0]) - np.linalg.inv(R)
        logmargins_sum = 0
        for i in range(d):
            # Logarithms to avoid rounding errors for small f_i
            f_i = np.log(np.clip(self._f(x.to_numpy()[:, i], i), a_min=1e-12, a_max=None))
            logmargins_sum += f_i
        return np.exp((1/2)*np.sum(y*(M@y), axis=0) - (1/2)*np.log(np.linalg.det(R)) + logmargins_sum)

    def sample(
            self,
            n: int,
            rng: np.random.Generator = np.random.default_rng()
        ) -> pd.DataFrame:
        """
        Arguments:
            n: Number of observations
        Returns:
            pandas.DataFrame: Sample
        """
        corr = self.correlation
        if isinstance(self._dists, NoneType) or isinstance(self._params, NoneType) or isinstance(corr, NoneType):
            raise ValueError("Model has not yet been fitted")
        Y = stats.multivariate_normal.rvs(cov=corr, size=n, random_state=rng)
        # Ensure no zeros or ones
        U = np.clip(stats.norm.cdf(Y), a_min = 1e-12, a_max = 1 - 1e-12)
        d = U.shape[1]
        columns = [f"x_{i}" for i in range(d)]
        X = pd.DataFrame(U, columns=columns)
        for i in range(d):
            dist = self._dists[i]
            params = self._params[i]
            if dist == stats.norm:
                loc = params["loc"]
                scale = params["scale"]
                X[f"x_{i}"] = stats.norm.ppf(U[:, i], loc=loc, scale=scale)
            if dist == stats.gamma:
                a = params["a"]
                scale = params["scale"]
                X[f"x_{i}"] = stats.gamma.ppf(U[:, i], a=a, scale=scale)
            if dist == stats.lognorm:
                s = params["s"]
                scale = params["scale"]
                X[f"x_{i}"] = stats.lognorm.ppf(U[:, i], s=s, scale=scale)

        return X

class CopulaClassifier:
    def __init__(self,
            rng: np.random.Generator = np.random.default_rng()
        ):
        self._rng = rng
        self.C_0 = GaussianCopula()
        self.C_1 = GaussianCopula()
        self.pi_Y = -1

    def copy(self):
        model_copy = CopulaClassifier()
        model_copy.C_0 = self.C_0.copy()
        model_copy.C_1 = self.C_1.copy()
        model_copy.pi_Y = self.pi_Y

        return model_copy

    def fit(self, data: pd.DataFrame, regularization: bool = True, folds: int = 1, LDA = False):
        X_0, X_1, X = split(data)
        if LDA:
            C_0 = self.C_0
            C_1 = self.C_1

            C_0._estimate_distributions(X_0)
            C_1._estimate_distributions(X_1, simple=True)

            U_0 = C_0.transform_uniform(X_0)
            U_1 = C_1.transform_uniform(X_1)

            U = np.vstack((U_0, U_1))

            C_0._R = estimate_correlation(U)
            C_1._R = C_0._R.copy()

        else:
            C_0 = self.C_0
            C_1 = self.C_1

            C_0.fit(X_0, simple=False)
            C_1.fit(X_1)

            if regularization:
                d = C_0.correlation.shape[0]
                I = np.identity(d)

                y = (data["y"]).to_numpy()
                C = GaussianCopula()
                C._dists = C_1._dists
                C._params = C_1._params
                C._estimate_correlation(X)

                if folds == 1:
                    alpha, gamma = regularize_correlation(X, y, C_0, C_1, C)
                elif folds > 1:
                    alpha, gamma = CV_regularize_correlation(data, folds)
                self.alpha_gamma = np.array([alpha, gamma])

                R_1 = C_1.correlation
                R = C.correlation

                R_1_star = alpha*R_1 + (1-alpha)*(gamma*R + (1-gamma)*I)
                C_1.correlation = R_1_star

        self.pi_Y = sum(data["y"])/len(data["y"])

    def _regularize(self, data: pd.DataFrame, folds: int = 1, R = None):
        _, _, X = split(data)
        C_0 = self.C_0
        C_1 = self.C_1
        d = C_0.correlation.shape[0]
        I = np.identity(d)

        y = (data["y"]).to_numpy()
        C = GaussianCopula()
        C._dists = C_1._dists
        C._params = C_1._params
        if isinstance(R, NoneType):
            C._estimate_correlation(X)
        else:
            C._R = R.copy()

        if folds == 1:
            alpha, gamma = regularize_correlation(X, y, C_0, C_1, C)
        elif folds > 1:
            alpha, gamma = CV_regularize_correlation(data, folds)
        self.alpha_gamma = np.array([alpha, gamma])

        R_1 = C_1.correlation
        R = C.correlation

        R_1_star = alpha*R_1 + (1-alpha)*(gamma*R + (1-gamma)*I)
        C_1.correlation = R_1_star

    def classify(self, X: pd.DataFrame, threshold = None):
        if isinstance(threshold, NoneType):
            threshold = self.pi_Y
        elif isinstance(threshold, np.ndarray):
            threshold = threshold.T
        else:
            threshold = threshold

        prediction = ((self.P(X))[:, None] > threshold).astype("int")
        if len(prediction.shape) > 1 and prediction.shape[1] == 1:
            prediction = prediction[:, 0]
        return prediction

    def P(self, X: pd.DataFrame) -> np.ndarray:
        f_0 = self.C_0.p(X)
        f_1 = self.C_1.p(X)
        P_y = self.pi_Y
        return (P_y*f_1) / (((1 - P_y)*f_0) + P_y*f_1)

    def sample(self, n_0: int, n_1: int):
        X_0 = self.C_0.sample(n_0, self._rng)
        X_1 = self.C_1.sample(n_1, self._rng)
        y = np.zeros(n_0 + n_1)
        y[n_0:] = 1
        y = pd.DataFrame(y, columns=["y"])
        X = pd.concat([X_0, X_1])
        data = pd.concat([y, X])

        return data

    def prauc(self, data: pd.DataFrame):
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