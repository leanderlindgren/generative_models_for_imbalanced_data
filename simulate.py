import numpy as np
import pandas as pd
import scipy.stats as stats
from gauss_copula import CopulaClassifier
from qda import QDA
from lda import LDA
from rda import RDA
from types import NoneType
from split import split
from sklearn.linear_model import LogisticRegression
from prauc import prauc
import time
import logging

logging.basicConfig(filename=f"log\\{time.strftime("%Y%m%d-%H%M%S")}.log", level=logging.INFO)
logging.captureWarnings(True)
np.set_printoptions(suppress=True)

def simulate(
        n: int,
        d: int,
        trials: int,
        imb: float,
        corr_0: np.ndarray,
        shrinkage_covariance: float,
        distributions: tuple[stats.rv_continuous],
        rng: np.random.Generator = np.random.default_rng(),
        reseeds: int = 0
    ):
    """Simulates data, trains models, then returns results dictionary
    Parameters:
        n: Number of samples
        d: Number of random variables
        trials: Number of trials to average
        imb: Data imbalance, i.e. share of data belonging to class 1
        corr_0: True correlation for class 0
        shrinkage_mu: How much to shrink the mean of class 1 toward that of class 0
        shrinkage_covariance: How much to shrink the covariance of class 1 toward that of class 0
        distributions: Currently accepts norm, lognorm and gamma
        rng: The random number generator for the simulation
        reseeds: Number of times to reseed generator after generating parameters
    Returns:
        dict
    """
    mu_0 = np.ones(d)
    loc_0 = np.zeros(d)
    sd_0 = np.ones(d)

    eigs_0 = rng.random(d)
    eigs_0 *= d/sum(eigs_0)
    corr_0 = stats.random_correlation.rvs(eigs_0, random_state=rng)
    cov_0 = corr_0*(np.outer(sd_0, sd_0))

    mu_1 = stats.norm.rvs(size=d, random_state=rng)
    loc_1 = stats.norm.rvs(size=d, random_state=rng)

    s = np.sqrt(np.log(2))
    m = -np.log(2)/2

    for i in range(len(loc_1)):
        if distributions[i] in [stats.gamma, stats.lognorm]:
            mu_1[i] = stats.lognorm.rvs(s=s, scale=np.exp(m), random_state=rng)
    sd_1 = stats.lognorm.rvs(s=s, scale=np.exp(m), size=d, random_state=rng)
    sd_0 = np.ones(d)

    eigs_1 = rng.random(d)
    eigs_1 *= d/sum(eigs_1)
    corr_1 = stats.random_correlation.rvs(eigs_1, random_state=rng)
    cov_1: np.ndarray = corr_1*(np.outer(sd_1, sd_1))

    # Applying shrinkage
    sd_1 = (1-shrinkage_covariance)*sd_1 + shrinkage_covariance*sd_0
    cov_1 = (1-shrinkage_covariance)*cov_1 + shrinkage_covariance*cov_0
    shrinkage_mu = estimate_shrinkage(
        n,
        mu_0,
        mu_1,
        sd_0,
        sd_1,
        cov_0,
        cov_1,
        loc_0,
        loc_1,
        distributions,
        rng
    )
    loc_1 = (1-shrinkage_mu)*loc_1 + shrinkage_mu*loc_0
    mu_1 = (1-shrinkage_mu)*mu_1 + shrinkage_mu*mu_0

    results = {
        "PRAUC": {
            "CopulaRDA": [],
            "CopulaQDA": [],
            "CopulaLDA": [],
            "LDA": [],
            "QDA": [],
            "RDA": []
        },
        "BACC": {
            "CopulaRDA": [],
            "CopulaQDA": [],
            "CopulaLDA": [],
            "LDA": [],
            "QDA": [],
            "RDA": []
        },
        "Bias": {
            "CopulaRDA": [],
            "CopulaQDA": [],
            "CopulaLDA": [],
            "LDA": [],
            "QDA": [],
            "RDA": []
        },
        "RMSE": {
            "CopulaRDA": [],
            "CopulaQDA": [],
            "CopulaLDA": [],
            "LDA": [],
            "QDA": [],
            "RDA": []
        },
        "Params": {
            "shrinkage": shrinkage_mu,
            "mu_1": mu_1.tolist(),
            "loc_1": loc_1.tolist(),
            "sd_1": sd_1.tolist(),
            "cov_0": cov_0,
            "cov_1": cov_1,
            "Alpha Copula": [],
            "Gamma Copula": [],
            "Alpha RDA": [],
            "Gamma RDA": []
        }
    }

    for i in range(reseeds):
        seed = rng.integers(2**31)
        rng = np.random.default_rng(seed)

    time_start = time.time_ns()
    for i in range(trials):
        if i > 0:
            time_taken = time.time_ns() - time_start
            ETA = (time_taken/i)*(trials - i)/(1_000_000_000)
            timestr = ""
            if ETA >= 3600:
                timestr += f"{ETA//3600} h, "
            if ETA >= 3600 or (ETA%3600) >= 60:
                timestr += f"{(ETA%3600)//60} m, "
            timestr += f"{(ETA%60)} s"

            logging.info(f"{i}/{trials}, ETA: {timestr}")

        # We keep the data with normal margins for estimating bias and RMSE
        data_train, _ = sample_gen(round(n*.75), imb, mu_0, mu_1, sd_0, sd_1, cov_0, cov_1, loc_0, loc_1, distributions, rng)
        data_test, data_test_gaussian = sample_gen(n - round(n*.75), imb, mu_0, mu_1, sd_0, sd_1, cov_0, cov_1, loc_0, loc_1, distributions, rng)

        model_copula_rda = CopulaClassifier(rng)
        model_copula_rda.fit(data_train, regularization=True, folds=5)

        model_copula_qda = CopulaClassifier(rng)
        model_copula_qda.fit(data_train, regularization=False)

        model_copula_lda = CopulaClassifier(rng)
        model_copula_lda.fit(data_train, regularization=False, LDA = True)

        model_lda = LDA(rng)
        model_lda.fit(data_train)

        model_qda = QDA(rng)
        model_qda.fit(data_train)

        model_rda = RDA(rng)
        model_rda.fit(data_train, folds=5)

        # PRAUC
        results["PRAUC"]["CopulaRDA"].append(float(model_copula_rda.prauc(data_test)))
        results["PRAUC"]["CopulaQDA"].append(float(model_copula_qda.prauc(data_test)))
        results["PRAUC"]["CopulaLDA"].append(float(model_copula_lda.prauc(data_test)))
        results["PRAUC"]["LDA"].append(float(model_lda.prauc(data_test)))
        results["PRAUC"]["QDA"].append(float(model_qda.prauc(data_test)))
        results["PRAUC"]["RDA"].append(float(model_rda.prauc(data_test)))

        # Balanced accuracy
        results["BACC"]["CopulaRDA"].append(float(model_copula_rda.balanced_accuracy(data_test)))
        results["BACC"]["CopulaQDA"].append(float(model_copula_qda.balanced_accuracy(data_test)))
        results["BACC"]["CopulaLDA"].append(float(model_copula_lda.balanced_accuracy(data_test)))
        results["BACC"]["LDA"].append(float(model_lda.balanced_accuracy(data_test)))
        results["BACC"]["QDA"].append(float(model_qda.balanced_accuracy(data_test)))
        results["BACC"]["RDA"].append(float(model_rda.balanced_accuracy(data_test)))

        # Bias and root mean square error
        _, _, X = split(data_test_gaussian)
        _, _, Z = split(data_test)
        f_0 = stats.multivariate_normal.pdf(X, mu_0, cov_0)
        f_1 = stats.multivariate_normal.pdf(X, mu_1, cov_1)
        p = (imb*f_1) / (((1 - imb)*f_0) + imb*f_1)

        p_hat = model_copula_rda.P(Z)
        results["Bias"]["CopulaRDA"].append(float(np.mean(p_hat - p)))
        results["RMSE"]["CopulaRDA"].append(float(np.sqrt(np.mean((p_hat - p)**2))))

        p_hat = model_copula_qda.P(Z)
        results["Bias"]["CopulaQDA"].append(float(np.mean(p_hat - p)))
        results["RMSE"]["CopulaQDA"].append(float(np.sqrt(np.mean((p_hat - p)**2))))

        p_hat = model_copula_lda.P(Z)
        results["Bias"]["CopulaLDA"].append(float(np.mean(p_hat - p)))
        results["RMSE"]["CopulaLDA"].append(float(np.sqrt(np.mean((p_hat - p)**2))))

        p_hat = model_lda.P(Z)
        results["Bias"]["LDA"].append(float(np.mean(p_hat - p)))
        results["RMSE"]["LDA"].append(float(np.sqrt(np.mean((p_hat - p)**2))))

        p_hat = model_qda.P(Z)
        results["Bias"]["QDA"].append(float(np.mean(p_hat - p)))
        results["RMSE"]["QDA"].append(float(np.sqrt(np.mean((p_hat - p)**2))))

        p_hat = model_rda.P(Z)
        results["Bias"]["RDA"].append(float(np.mean(p_hat - p)))
        results["RMSE"]["RDA"].append(float(np.sqrt(np.mean((p_hat - p)**2))))

        # Alpha and gamma values
        results["Params"]["Alpha Copula"].append(float(model_copula_rda.alpha_gamma[0]))
        results["Params"]["Gamma Copula"].append(float(model_copula_rda.alpha_gamma[1]))
        results["Params"]["Alpha RDA"].append(float(model_rda.alpha_gamma[0]))
        results["Params"]["Gamma RDA"].append(float(model_rda.alpha_gamma[1]))

    return results

# Generator using the true multivariate normal distribution
def sample_gen(
        n: int,
        imb: float,
        mu_0: np.ndarray,
        mu_1: np.ndarray,
        sd_0: np.ndarray,
        sd_1: np.ndarray,
        cov_0: np.ndarray,
        cov_1: np.ndarray,
        loc_0: np.ndarray,
        loc_1: np.ndarray,
        distributions: tuple[stats.rv_continuous],
        rng: np.random.Generator = np.random.default_rng()
    ) -> pd.DataFrame:
    d = len(mu_0)
    cols = ["y"] + [f"x_{i}" for i in (range(d))]
    n_1 = round(n*imb)
    n_0 = n - n_1

    data_0 = stats.multivariate_normal.rvs(mu_0, cov_0, n_0, rng)
    data_1 = stats.multivariate_normal.rvs(mu_1, cov_1, n_1, rng)

    y = np.append(np.zeros(n_0), np.ones(n_1))

    data = np.vstack([data_0, data_1])
    data = np.column_stack([y, data])

    df_preserved = pd.DataFrame(data, columns=cols)
    df_preserved["y"] = df_preserved["y"].astype("int")

    data_0 = transform_data(data_0, distributions, mu_0, sd_0, loc_0)
    data_1 = transform_data(data_1, distributions, mu_1, sd_1, loc_1)

    data = np.vstack([data_0, data_1])
    data = np.column_stack([y, data])

    df_transformed = pd.DataFrame(data, columns=cols)
    df_transformed["y"] = df_transformed["y"].astype("int")

    return df_transformed, df_preserved

def transform_data(
        data: np.ndarray,
        distributions: tuple[stats.rv_continuous],
        mu: np.ndarray,
        sd: np.ndarray,
        loc: np.ndarray = None
    ) -> np.ndarray:
    """Transforms the margins from normal to specified distributions
    with specified locs, preserving means and standard deviations."""
    d = len(mu)
    if isinstance(loc, NoneType):
        loc = np.zeros(d)

    transformed_data = data.copy()

    for i in range(d):
        distribution = distributions[i]
        if distribution == stats.norm:
            continue
        elif distribution == stats.gamma:
            if data.ndim > 1:
                X_i = data[:, i]
                U_i = np.clip(stats.norm.cdf(X_i, loc=mu[i], scale=sd[i]), a_min=1e-12, a_max=1-1e-12)
                a = (mu[i]**2)/(sd[i]**2)
                theta = (sd[i]**2)/mu[i]
                transformed_data[:, i] = stats.gamma.ppf(U_i, a, scale=theta) + loc[i]
            else:
                X_i = data[i]
                U_i = np.clip(stats.norm.cdf(X_i, loc=mu[i], scale=sd[i]), a_min=1e-12, a_max=1-1e-12)
                a = (mu[i]**2)/(sd[i]**2)
                theta = (sd[i]**2)/mu[i]
                transformed_data[i] = stats.gamma.ppf(U_i, a, scale=theta) + loc[i]
        elif distribution == stats.lognorm:
            if data.ndim > 1:
                X_i = data[:, i]
                U_i = np.clip(stats.norm.cdf(X_i, loc=mu[i], scale=sd[i]), a_min=1e-12, a_max=1-1e-12)
                s = np.sqrt(np.log((sd[i]**2)/(mu[i]**2) + 1))
                m = np.log(mu[i]) - (s**2)/2
                transformed_data[:, i] = stats.lognorm.ppf(U_i, s, scale=np.exp(m)) + loc[i]
            else:
                X_i = data[i]
                U_i = np.clip(stats.norm.cdf(X_i, loc=mu[i], scale=sd[i]), a_min=1e-12, a_max=1-1e-12)
                s = np.sqrt(np.log((sd[i]**2)/(mu[i]**2) + 1))
                m = np.log(mu[i]) - (s**2)/2
                transformed_data[i] = stats.lognorm.ppf(U_i, s, scale=np.exp(m)) + loc[i]

    if np.sum(np.isnan(transformed_data)) > 0:
        raise ValueError("The transformed data has nan values")
    if np.sum(abs(np.isinf(transformed_data))) > 0:
        raise ValueError("The transformed data has +- inf values")
    return transformed_data

def estimate_shrinkage(
        n: int,
        mu_0: np.ndarray,
        mu_1: np.ndarray,
        sd_0: np.ndarray,
        sd_1: np.ndarray,
        cov_0: np.ndarray,
        cov_1: np.ndarray,
        loc_0: np.ndarray,
        loc_1: np.ndarray,
        distributions: tuple[stats.rv_continuous],
        rng: np.random.Generator = np.random.default_rng()
    ):
    log = LogisticRegression()
    H = 1
    L = 0
    shrinkage = 0.5
    loc_1_star = (1-shrinkage)*loc_1 + shrinkage*loc_0
    mu_1_star = (1-shrinkage)*mu_1 + shrinkage*mu_0
    data_train, _ = sample_gen(round(n*.75), 0.5, mu_0, mu_1_star, sd_0, sd_1, cov_0, cov_1, loc_0, loc_1_star, distributions, rng)
    data_test, _ = sample_gen(n - round(n*.75), 0.5, mu_0, mu_1_star, sd_0, sd_1, cov_0, cov_1, loc_0, loc_1_star, distributions, rng)
    X_train = data_train.loc[:, data_train.columns != "y"]
    y_train = data_train["y"]
    log.fit(X_train, y_train)
    score = prauc(log, data_test)
    while shrinkage > 0.01 and shrinkage < 0.99 and (score < 0.7 or score > 0.8):
        if score < 0.7:
            H = shrinkage
            shrinkage = (shrinkage + L)/2
        if score > 0.8:
            L = shrinkage
            shrinkage = (shrinkage + H)/2
        loc_1_star = (1-shrinkage)*loc_1 + shrinkage*loc_0
        mu_1_star = (1-shrinkage)*mu_1 + shrinkage*mu_0
        data_train, _ = sample_gen(round(n*.75), 0.5, mu_0, mu_1_star, sd_0, sd_1, cov_0, cov_1, loc_0, loc_1_star, distributions, rng)
        data_test, _ = sample_gen(n - round(n*.75), 0.5, mu_0, mu_1_star, sd_0, sd_1, cov_0, cov_1, loc_0, loc_1_star, distributions, rng)
        log.fit(X_train, y_train)
        score = prauc(log, data_test)

    return shrinkage

def get_percentiles(measure):
    percentiles = {}
    for key in measure.keys():
        percentiles[key] = []

        data = measure[key]
        for q in [0, 25, 50, 75, 100]:
            percentiles[key].append(float(np.percentile(data, q)))

    return percentiles

def write_results(results, n, m, pi_Y, u, distributions, seed, tag: str=""):
    timestr = time.strftime("%Y%m%d-%H%M%S") + tag
    distcount = [0, 0, 0]
    for dist in distributions:
        if dist == stats.norm:
            distcount[0] += 1
        if dist == stats.gamma:
            distcount[1] += 1
        if dist == stats.lognorm:
            distcount[2] += 1
    with open(f"results\\{timestr}.txt", "w") as outfile:
        f = results["Params"]["shrinkage"]
        outfile.write(f"n = {n}, m = {m}, pi_Y = {pi_Y}, f = {f}, u = {u}, seed = {seed}\n")
        outfile.write(f"Distributions: Normal = {distcount[0]}, Gamma = {distcount[1]}, Lognormal = {distcount[2]}\n\n")
        for measure in results.keys():
            outfile.write(f"{measure}:\n\n")
            for model in (results[measure]).keys():
                if model in ["cov_0", "cov_1"]:
                    outfile.write(f"{model}:")
                    for row in results[measure][model]:
                        outfile.write(f"\n{row.tolist()}")
                    outfile.write(f"\n\n")
                    continue
                if model == "shrinkage":
                    continue
                outfile.write(f"{model}: {results[measure][model]}\n")
            outfile.write("\n")

if __name__ == "__main__":
    # For reproducibility
    seed = 2759535406
    rng = np.random.default_rng(seed)

    d = 20

    eigs_0 = rng.random(d)
    eigs_0 *= d/sum(eigs_0)
    corr_0 = stats.random_correlation.rvs(eigs_0, random_state=rng)

    distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]

    # results = simulate(1000, d, 1, .2, corr_0, 0.85, distributions, rng)
    # write_results(results, 1000, 1, .2, 0.85, distributions, seed, tag="tagtest1")
    # exit()

    m = 50

    # We will run experiments with the following parameters:
    # pi_Y = [0.2, 0.1, 0.05]
    # shrinkage = [0.85, 0.95, 0.99]
    # distributions = norm norm, norm gamma, norm lognorm
    # n = 100 1000 10000

    # # Experiment 1: n = 10000, normal margins, 0.2 imbalance, 0.85 shrinkage
    # # Errors on simulation 51: invalid value in log (3), output seems independent of input (1), invalid value in det (very many)
    # # Errors on simulation 84: invalid value in log (1), output seems independent of input (1), invalid value in det (1)
    # logging.info("Experiment 1")
    # seed = 2759535406+1
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.85
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp1")

    # # Experiment 2: n = 10000, normal margins, 0.1 imbalance, 0.85 shrinkage
    # # Errors on simulation 87: invalid value in log (1), output seems independent of input (1), invalid value in det (1)
    # seed = 2759535406+2
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.85
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp2")

    # # Experiment 3: n = 10000, normal margins, 0.05 imbalance, 0.85 shrinkage
    # # No errors
    # seed = 2759535406+3
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.05
    # shrinkage = 0.85
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp3")

    # # Experiment 4: n = 10000, normal margins, 0.2 imbalance, 0.95 shrinkage
    # # No errors
    # seed = 2759535406+4
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.95
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp4")

    # # Experiment 5: n = 10000, normal margins, 0.1 imbalance, 0.95 shrinkage
    # # No errors
    # seed = 2759535406+5
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.95
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp5")

    # # Experiment 6: n = 10000, normal margins, 0.05 imbalance, 0.95 shrinkage
    # # No errors
    # seed = 2759535406+6
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.05
    # shrinkage = 0.95
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp6")

    # # Experiment 7: n = 10000, normal margins, 0.2 imbalance, 0.99 shrinkage
    # # No errors
    # seed = 2759535406+7
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.99
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp7")

    # # Experiment 8: n = 10000, normal margins, 0.1 imbalance, 0.99 shrinkage
    # # Errors on simulation 16: invalid value in log (1), output seems independent of input (1), invalid value in det (1)
    # # Errors on simulation 81: invalid value in log (1), output seems independent of input (1), invalid value in det (1)
    # # Errors on simulation 88: invalid value in log (1), output seems independent of input (1), invalid value in det (6)
    # seed = 2759535406+8
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.99
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp8")

    # # Experiment 9: n = 10000, normal margins, 0.05 imbalance, 0.99 shrinkage
    # # Errors on simulation 24: invalid value in log (1), output seems independent of input (1), invalid value in det (1)
    # seed = 2759535406+9
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.05
    # shrinkage = 0.99
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp9")

    # # Experiment 10: n = 1000, normal margins, 0.2 imbalance, 0.85 shrinkage
    # # Froze with the seed provided first, so using different seed
    # # No errors
    # logging.info(f"Experiment 10")
    # seed = 2759535406+10+81
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.85
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp10")

    # # Experiment 11: n = 1000, normal margins, 0.1 imbalance, 0.85 shrinkage
    # # Errors on simulation 36: invalid value in log (1), output seems independent of input (1), invalid value in det (3)
    # logging.info("Experiment 11")
    # seed = 2759535406+11
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.85
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp11")

    # # Experiment 12: n = 1000, normal margins, 0.05 imbalance, 0.85 shrinkage
    # # Errors on simulation 1: invalid value in log (1), output seems independent of input (1), invalid value in det (1)
    # logging.info("Experiment 12")
    # seed = 2759535406+12
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.05
    # shrinkage = 0.85
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp12")

    # # Experiment 13: n = 1000, normal margins, 0.2 imbalance, 0.95 shrinkage
    # # No errors
    # logging.info("Experiment 13")
    # seed = 2759535406+13
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.95
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp13")

    # # Experiment 14: n = 1000, normal margins, 0.1 imbalance, 0.95 shrinkage
    # # No errors
    # logging.info("Experiment 14")
    # seed = 2759535406+14
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.95
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp14")

    # # Experiment 15: n = 1000, normal margins, 0.05 imbalance, 0.95 shrinkage
    # # Errors on simulation 9: invalid value in log (1), output seems independent of input (1), invalid value in det (1)
    # # Errors on simulation 17: invalid value in log (3), output seems independent of input (1), invalid value in det (many)
    # # Errors on simulation 34: invalid value in log (6), output seems independent of input (2), invalid value in det (9)
    # # Errors on simulation 42: invalid value in log (3), output seems independent of input (1), invalid value in det (many)
    # logging.info("Experiment 15")
    # seed = 2759535406+15
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.05
    # shrinkage = 0.95
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp15")

    # # Experiment 16: n = 1000, normal margins, 0.2 imbalance, 0.99 shrinkage
    # # No errors
    # logging.info("Experiment 16")
    # seed = 2759535406+16
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.99
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp16")

    # # Experiment 17: n = 1000, normal margins, 0.1 imbalance, 0.99 shrinkage
    # # Errors on simulation 44: invalid value in log (3), output seems independent of input (1), invalid value in det (many)
    # logging.info("Experiment 17")
    # seed = 2759535406+17
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.99
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp17")

    # # Experiment 18: n = 1000, normal margins, 0.05 imbalance, 0.99 shrinkage
    # # Errors on simulation 24: invalid value in log (3), output seems independent of input (1), invalid value in det (many)
    # # Errors on simulation 38: invalid value in log (1), output seems independent of input (1), invalid value in det (1)
    # logging.info("Experiment 18")
    # seed = 2759535406+18
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.05
    # shrinkage = 0.99
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp18")

    # # Experiment 19: n = 100, normal margins, 0.2 imbalance, 0.85 shrinkage
    # # Errors on simulation 5: invalid value in log (3), output seems independent of input (1), invalid value in det (many)
    # # Errors on simulation 6: invalid value in log (1), output seems independent of input (1), invalid value in det (1)
    # # Errors on simulation 19: invalid value in log (3), output seems independent of input (1), invalid value in det (many)
    # # Errors on simulation 43: invalid value in log (3), output seems independent of input (1), invalid value in det (many)
    # # Errors on simulation 44: invalid value in log (1), output seems independent of input (1), invalid value in det (1)
    # logging.info("Experiment 19")
    # seed = 2759535406+19
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.85
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp19")

    # # Experiment 20: n = 100, normal margins, 0.1 imbalance, 0.85 shrinkage
    # # Errors on simulation 21: invalid value in log (6), output seems independent of input (2), invalid value in det (6)
    # # Errors on simulation 24
    # # Errors on simulation 25
    # # Errors on simulation 26
    # # Errors on simulation 30
    # # Errors on simulation 40
    # # Errors on simulation 46
    # logging.info("Experiment 20")
    # seed = 2759535406+20
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.85
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp20")

    # # Experiment 21: n = 100, normal margins, 0.05 imbalance, 0.85 shrinkage
    # # Skipped because infeasible
    # logging.info("Experiment 21")
    # seed = 2759535406+21
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.05
    # shrinkage = 0.85
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp21")

    # # Experiment 22: n = 100, normal margins, 0.2 imbalance, 0.95 shrinkage
    # # Errors on simulation 29
    # # Errors on simulation 33
    # # Errors on simulation 38
    # # Errors on simulation 49
    # logging.info("Experiment 22")
    # seed = 2759535406+22
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.95
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp22")

    # # Experiment 23: n = 100, normal margins, 0.1 imbalance, 0.95 shrinkage
    # # Errors on simulation 1
    # # Errors on simulation 4
    # # Errors on simulation 6
    # # Errors on simulation 20
    # # Errors on simulation 21
    # # Errors on simulation 49
    # logging.info("Experiment 23")
    # seed = 2759535406+23
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.95
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp23")

    # # Experiment 24: n = 100, normal margins, 0.05 imbalance, 0.95 shrinkage
    # # Skipped because infeasible
    # logging.info("Experiment 24")
    # seed = 2759535406+24
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.05
    # shrinkage = 0.95
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp24")

    # # Experiment 25: n = 100, normal margins, 0.2 imbalance, 0.99 shrinkage
    # # Errors on simulation 17
    # # Errors on simulation 29
    # # Errors on simulation 30
    # # Errors on simulation 36
    # # Errors on simulation 40
    # # Errors on simulation 42
    # # Errors on simulation 48
    # logging.info("Experiment 25")
    # seed = 2759535406+25
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.99
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp25")

    # # Experiment 26: n = 100, normal margins, 0.1 imbalance, 0.99 shrinkage
    # logging.info("Experiment 26")
    # seed = 2759535406+26
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.99
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp26")

    # # Experiment 27: n = 100, normal margins, 0.05 imbalance, 0.99 shrinkage
    # # Skipped because infeasible
    # logging.info("Experiment 27")
    # seed = 2759535406+27
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.05
    # shrinkage = 0.99
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp27")

    # # Experiment 28: n = 10000, gamma margins, 0.2 imbalance, 0.85 shrinkage
    # # Changing seed because it's taking too long
    # logging.info("Experiment 28")
    # seed = 2759535406+28+81
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.85
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp28")

    # # Experiment 29: n = 10000, gamma margins, 0.1 imbalance, 0.85 shrinkage
    # logging.info("Experiment 29")
    # seed = 2759535406+29
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.85
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp29")

    # # Experiment 30: n = 10000, gamma margins, 0.05 imbalance, 0.85 shrinkage
    # logging.info("Experiment 30")
    # seed = 2759535406+30
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # pi_Y = 0.05
    # shrinkage = 0.85
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp30")

    # # Experiment 31: n = 10000, gamma margins, 0.2 imbalance, 0.95 shrinkage
    # logging.info("Experiment 31")
    # seed = 2759535406+31
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.95
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp31")

    # # Experiment 32: n = 10000, gamma margins, 0.1 imbalance, 0.95 shrinkage
    # logging.info("Experiment 32")
    # seed = 2759535406+32
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.95
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp32")

    # # Experiment 33: n = 10000, gamma margins, 0.05 imbalance, 0.95 shrinkage
    # logging.info("Experiment 33")
    # seed = 2759535406+33
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # pi_Y = 0.05
    # shrinkage = 0.95
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp33")

    # # Experiment 34: n = 10000, gamma margins, 0.2 imbalance, 0.99 shrinkage
    # logging.info("Experiment 34")
    # seed = 2759535406+34
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.99
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp34")

    # # Experiment 35: n = 10000, gamma margins, 0.1 imbalance, 0.99 shrinkage
    # logging.info("Experiment 35")
    # seed = 2759535406+35
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.99
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp35")

    # # Experiment 36: n = 10000, gamma margins, 0.05 imbalance, 0.99 shrinkage
    # logging.info("Experiment 36")
    # seed = 2759535406+36
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # pi_Y = 0.05
    # shrinkage = 0.99
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp36")

    # # Experiment 37: n = 1000, gamma margins, 0.2 imbalance, 0.85 shrinkage
    # logging.info("Experiment 37")
    # seed = 2759535406+37
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.85
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp37")

    # # Experiment 38: n = 1000, gamma margins, 0.1 imbalance, 0.85 shrinkage
    # logging.info("Experiment 38")
    # seed = 2759535406+38
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.85
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp38")

    # # Experiment 39: n = 1000, gamma margins, 0.05 imbalance, 0.85 shrinkage
    # logging.info("Experiment 39")
    # seed = 2759535406+39
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # pi_Y = 0.05
    # shrinkage = 0.85
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp39")

    # # Experiment 40: n = 1000, gamma margins, 0.2 imbalance, 0.95 shrinkage
    # logging.info("Experiment 40")
    # seed = 2759535406+40
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.95
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp40")

    # # Experiment 41: n = 1000, gamma margins, 0.1 imbalance, 0.95 shrinkage
    # logging.info("Experiment 41")
    # seed = 2759535406+41
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.95
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp41")

    # # Experiment 42: n = 1000, gamma margins, 0.05 imbalance, 0.95 shrinkage
    # logging.info("Experiment 42")
    # seed = 2759535406+42
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # pi_Y = 0.05
    # shrinkage = 0.95
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp42")

    # # Experiment 43: n = 1000, gamma margins, 0.2 imbalance, 0.99 shrinkage
    # logging.info("Experiment 43")
    # seed = 2759535406+43
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.99
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp43")

    # # Experiment 44: n = 1000, gamma margins, 0.1 imbalance, 0.99 shrinkage
    # logging.info("Experiment 44")
    # seed = 2759535406+44
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.99
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp44")

    # # Experiment 45: n = 1000, gamma margins, 0.05 imbalance, 0.99 shrinkage
    # logging.info("Experiment 45")
    # seed = 2759535406+45
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # pi_Y = 0.05
    # shrinkage = 0.99
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp45")

    # # Experiment 46: n = 100, gamma margins, 0.2 imbalance, 0.85 shrinkage
    # # Errors on simulation 28: Invalid value encountered in divide
    # # Errors on simulation 30: Invalid value encountered in divide
    # logging.info("Experiment 46")
    # seed = 2759535406+46
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.85
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp46")

    # # Experiment 47: n = 100, gamma margins, 0.1 imbalance, 0.85 shrinkage
    # logging.info("Experiment 47")
    # seed = 2759535406+47
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.85
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp47")

    # # # Experiment 48: n = 100, gamma margins, 0.05 imbalance, 0.85 shrinkage
    # # logging.info("Experiment 48")
    # # seed = 2759535406+48
    # # rng = np.random.default_rng(seed)
    # # n = 100
    # # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # # pi_Y = 0.05
    # # shrinkage = 0.85
    # # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp48")

    # # Experiment 49: n = 100, gamma margins, 0.2 imbalance, 0.95 shrinkage
    # logging.info("Experiment 49")
    # seed = 2759535406+49
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.95
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp49")

    # # Experiment 50: n = 100, gamma margins, 0.1 imbalance, 0.95 shrinkage
    # logging.info("Experiment 50")
    # seed = 2759535406+50
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.95
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp50")

    # # # Experiment 51: n = 100, gamma margins, 0.05 imbalance, 0.95 shrinkage
    # # logging.info("Experiment 51")
    # # seed = 2759535406+51
    # # rng = np.random.default_rng(seed)
    # # n = 100
    # # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # # pi_Y = 0.05
    # # shrinkage = 0.95
    # # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp51")

    # # Experiment 52: n = 100, gamma margins, 0.2 imbalance, 0.99 shrinkage
    # # Errors on simulation 7: Invalid value encountered in divide
    # # Errors on simulation 25: Invalid value encountered in divide
    # logging.info("Experiment 52")
    # seed = 2759535406+52
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.99
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp52")

    # # Experiment 53: n = 100, gamma margins, 0.1 imbalance, 0.99 shrinkage
    # logging.info("Experiment 53")
    # seed = 2759535406+53
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.99
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp53")

    # # # Experiment 54: n = 100, gamma margins, 0.05 imbalance, 0.99 shrinkage
    # # logging.info("Experiment 54")
    # # seed = 2759535406+54
    # # rng = np.random.default_rng(seed)
    # # n = 100
    # # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # # pi_Y = 0.05
    # # shrinkage = 0.99
    # # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp54")

    # # Experiment 55: n = 10000, lognormal margins, 0.2 imbalance, 0.85 shrinkage
    # seed = 2759535406+55
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.85
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp55")

    # # Experiment 56: n = 10000, lognormal margins, 0.1 imbalance, 0.85 shrinkage
    # seed = 2759535406+56
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.85
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp56")

    # # Experiment 57: n = 10000, lognormal margins, 0.05 imbalance, 0.85 shrinkage
    # seed = 2759535406+57
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # pi_Y = 0.05
    # shrinkage = 0.85
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp57")

    # # Experiment 58: n = 10000, lognormal margins, 0.2 imbalance, 0.95 shrinkage
    # logging.info("Experiment 58")
    # seed = 2759535406+58
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.95
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp58")

    # # Experiment 59: n = 10000, lognormal margins, 0.1 imbalance, 0.95 shrinkage
    # logging.info("Experiment 59")
    # seed = 2759535406+59
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.95
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp59")

    # # Experiment 60: n = 10000, lognormal margins, 0.05 imbalance, 0.95 shrinkage
    # logging.info("Experiment 60")
    # seed = 2759535406+60
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # pi_Y = 0.05
    # shrinkage = 0.95
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp60")

    # # Experiment 61: n = 10000, lognormal margins, 0.2 imbalance, 0.99 shrinkage
    # logging.info("Experiment 61")
    # seed = 2759535406+61
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.99
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp61")

    # # Experiment 62: n = 10000, lognormal margins, 0.1 imbalance, 0.99 shrinkage
    # logging.info("Experiment 62")
    # seed = 2759535406+62
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.99
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp62")

    # # Experiment 63: n = 10000, lognormal margins, 0.05 imbalance, 0.99 shrinkage
    # logging.info("Experiment 63")
    # seed = 2759535406+63
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # pi_Y = 0.05
    # shrinkage = 0.99
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp63")

    # # Experiment 64: n = 1000, lognormal margins, 0.2 imbalance, 0.85 shrinkage
    # logging.info("Experiment 64")
    # seed = 2759535406+64
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.85
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp64")

    # # Experiment 65: n = 1000, lognormal margins, 0.1 imbalance, 0.85 shrinkage
    # logging.info("Experiment 65")
    # seed = 2759535406+65
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.85
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp65")

    # # Experiment 66: n = 1000, lognormal margins, 0.05 imbalance, 0.85 shrinkage
    # logging.info("Experiment 66")
    # seed = 2759535406+66
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # pi_Y = 0.05
    # shrinkage = 0.85
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp66")

    # # Experiment 67: n = 1000, lognormal margins, 0.2 imbalance, 0.95 shrinkage
    # logging.info("Experiment 67")
    # seed = 2759535406+67
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.95
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp67")

    # # Experiment 68: n = 1000, lognormal margins, 0.1 imbalance, 0.95 shrinkage
    # logging.info("Experiment 68")
    # seed = 2759535406+68
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.95
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp68")

    # # Experiment 69: n = 1000, lognormal margins, 0.05 imbalance, 0.95 shrinkage
    # logging.info("Experiment 69")
    # seed = 2759535406+69
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # pi_Y = 0.05
    # shrinkage = 0.95
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp69")

    # # Experiment 70: n = 1000, lognormal margins, 0.2 imbalance, 0.99 shrinkage
    # logging.info("Experiment 70")
    # seed = 2759535406+70
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.99
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp70")

    # # Experiment 71: n = 1000, lognormal margins, 0.1 imbalance, 0.99 shrinkage
    # logging.info("Experiment 71")
    # seed = 2759535406+71
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.99
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp71")

    # # Experiment 72: n = 1000, lognormal margins, 0.05 imbalance, 0.99 shrinkage
    # logging.info("Experiment 72")
    # seed = 2759535406+72
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # pi_Y = 0.05
    # shrinkage = 0.99
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp72")

    # # Experiment 73: n = 100, lognormal margins, 0.2 imbalance, 0.85 shrinkage
    # logging.info("Experiment 73")
    # seed = 2759535406+73
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.85
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp73")

    # # Experiment 74: n = 100, lognormal margins, 0.1 imbalance, 0.85 shrinkage
    # logging.info("Experiment 74")
    # seed = 2759535406+74
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.85
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp74")

    # # # Experiment 75: n = 100, lognormal margins, 0.05 imbalance, 0.85 shrinkage
    # # logging.info("Experiment 75")
    # # seed = 2759535406+75
    # # rng = np.random.default_rng(seed)
    # # n = 100
    # # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # # pi_Y = 0.05
    # # shrinkage = 0.85
    # # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp75")

    # # Experiment 76: n = 100, lognormal margins, 0.2 imbalance, 0.95 shrinkage
    # logging.info("Experiment 76")
    # seed = 2759535406+76
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.95
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp76")

    # # Experiment 77: n = 100, lognormal margins, 0.1 imbalance, 0.95 shrinkage
    # logging.info("Experiment 77")
    # seed = 2759535406+77
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.95
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp77")

    # # # Experiment 78: n = 100, lognormal margins, 0.05 imbalance, 0.95 shrinkage
    # # logging.info("Experiment 78")
    # # seed = 2759535406+78
    # # rng = np.random.default_rng(seed)
    # # n = 100
    # # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # # pi_Y = 0.05
    # # shrinkage = 0.95
    # # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp78")

    # # Experiment 79: n = 100, lognormal margins, 0.2 imbalance, 0.99 shrinkage
    # logging.info("Experiment 79")
    # seed = 2759535406+79
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.99
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp79")

    # # Experiment 80: n = 100, lognormal margins, 0.1 imbalance, 0.99 shrinkage
    # # Error on simulation 18
    # logging.info("Experiment 80")
    # seed = 2759535406+80
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.99
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp80")

    # # Experiment 81: n = 100, lognormal margins, 0.05 imbalance, 0.99 shrinkage
    # logging.info("Experiment 81")
    # seed = 2759535406+81
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # pi_Y = 0.05
    # shrinkage = 0.99
    # results = simulate(n, d, m, pi_Y, corr_0, shrinkage, distributions, rng)
    # write_results(results, n, m, pi_Y, shrinkage, distributions, seed, tag="exp81")

    ### Since some simulations caused errors, to have 50 successful
    ### simulations per situation, we run extra simulations

    # # Experiment 1: n = 10000, normal margins, 0.2 imbalance, 0.85 shrinkage
    # logging.info("Experiment 1")
    # seed = 2759535406+1
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.85
    # results = simulate(n, d, 2, pi_Y, corr_0, shrinkage, distributions, rng, reseeds=1)
    # write_results(results, n, 2, pi_Y, shrinkage, distributions, seed, tag="exp1")

    # # Experiment 2: n = 10000, normal margins, 0.1 imbalance, 0.85 shrinkage
    # logging.info("Experiment 2")
    # seed = 2759535406+2
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.85
    # results = simulate(n, d, 1, pi_Y, corr_0, shrinkage, distributions, rng, reseeds=1)
    # write_results(results, n, 1, pi_Y, shrinkage, distributions, seed, tag="exp2")

    # # Experiment 8: n = 10000, normal margins, 0.1 imbalance, 0.99 shrinkage
    # logging.info("Experiment 8")
    # seed = 2759535406+8
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.99
    # results = simulate(n, d, 3, pi_Y, corr_0, shrinkage, distributions, rng, reseeds=1)
    # write_results(results, n, 3, pi_Y, shrinkage, distributions, seed, tag="exp8")

    # # Experiment 9: n = 10000, normal margins, 0.05 imbalance, 0.99 shrinkage
    # logging.info("Experiment 9")
    # seed = 2759535406+9
    # rng = np.random.default_rng(seed)
    # n = 10000
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.05
    # shrinkage = 0.99
    # results = simulate(n, d, 1, pi_Y, corr_0, shrinkage, distributions, rng, reseeds=1)
    # write_results(results, n, 1, pi_Y, shrinkage, distributions, seed, tag="exp9")

    # # Experiment 11: n = 1000, normal margins, 0.1 imbalance, 0.85 shrinkage
    # logging.info("Experiment 11")
    # seed = 2759535406+11
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.85
    # results = simulate(n, d, 1, pi_Y, corr_0, shrinkage, distributions, rng, reseeds=1)
    # write_results(results, n, 1, pi_Y, shrinkage, distributions, seed, tag="exp11")

    # # Experiment 12: n = 1000, normal margins, 0.05 imbalance, 0.85 shrinkage
    # logging.info("Experiment 12")
    # seed = 2759535406+12
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.05
    # shrinkage = 0.85
    # results = simulate(n, d, 1, pi_Y, corr_0, shrinkage, distributions, rng, reseeds=1)
    # write_results(results, n, 1, pi_Y, shrinkage, distributions, seed, tag="exp12")

    # # Experiment 15: n = 1000, normal margins, 0.05 imbalance, 0.95 shrinkage
    # logging.info("Experiment 15")
    # seed = 2759535406+15
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.05
    # shrinkage = 0.95
    # results = simulate(n, d, 4, pi_Y, corr_0, shrinkage, distributions, rng, reseeds=1)
    # write_results(results, n, 4, pi_Y, shrinkage, distributions, seed, tag="exp15")

    # # Experiment 17: n = 1000, normal margins, 0.1 imbalance, 0.99 shrinkage
    # logging.info("Experiment 17")
    # seed = 2759535406+17
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.99
    # results = simulate(n, d, 1, pi_Y, corr_0, shrinkage, distributions, rng, reseeds=1)
    # write_results(results, n, 1, pi_Y, shrinkage, distributions, seed, tag="exp17")

    # # Experiment 18: n = 1000, normal margins, 0.05 imbalance, 0.99 shrinkage
    # logging.info("Experiment 18")
    # seed = 2759535406+18
    # rng = np.random.default_rng(seed)
    # n = 1000
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.05
    # shrinkage = 0.99
    # results = simulate(n, d, 2, pi_Y, corr_0, shrinkage, distributions, rng, reseeds=1)
    # write_results(results, n, 2, pi_Y, shrinkage, distributions, seed, tag="exp18")

    # # Experiment 19: n = 100, normal margins, 0.2 imbalance, 0.85 shrinkage
    # logging.info("Experiment 19")
    # seed = 2759535406+19
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.85
    # results = simulate(n, d, 5, pi_Y, corr_0, shrinkage, distributions, rng, reseeds=1)
    # write_results(results, n, 5, pi_Y, shrinkage, distributions, seed, tag="exp19")

    # # Experiment 20: n = 100, normal margins, 0.1 imbalance, 0.85 shrinkage
    # logging.info("Experiment 20")
    # seed = 2759535406+20
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.85
    # results = simulate(n, d, 7, pi_Y, corr_0, shrinkage, distributions, rng, reseeds=1)
    # write_results(results, n, 7, pi_Y, shrinkage, distributions, seed, tag="exp20")

    # # Experiment 22: n = 100, normal margins, 0.2 imbalance, 0.95 shrinkage
    # logging.info("Experiment 22")
    # seed = 2759535406+22
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.95
    # results = simulate(n, d, 4, pi_Y, corr_0, shrinkage, distributions, rng, reseeds=1)
    # write_results(results, n, 4, pi_Y, shrinkage, distributions, seed, tag="exp22")

    # # Experiment 23: n = 100, normal margins, 0.1 imbalance, 0.95 shrinkage
    # logging.info("Experiment 23")
    # seed = 2759535406+23
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.95
    # results = simulate(n, d, 6, pi_Y, corr_0, shrinkage, distributions, rng, reseeds=1)
    # write_results(results, n, 6, pi_Y, shrinkage, distributions, seed, tag="exp23")

    # # Experiment 25: n = 100, normal margins, 0.2 imbalance, 0.99 shrinkage
    # logging.info("Experiment 25")
    # seed = 2759535406+25
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.norm for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.99
    # results = simulate(n, d, 7, pi_Y, corr_0, shrinkage, distributions, rng, reseeds=1)
    # write_results(results, n, 7, pi_Y, shrinkage, distributions, seed, tag="exp25")

    # # Experiment 46: n = 100, gamma margins, 0.2 imbalance, 0.85 shrinkage
    # logging.info("Experiment 46")
    # seed = 2759535406+46
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.85
    # results = simulate(n, d, 2, pi_Y, corr_0, shrinkage, distributions, rng, reseeds=1)
    # write_results(results, n, 2, pi_Y, shrinkage, distributions, seed, tag="exp46")

    # # Experiment 52: n = 100, gamma margins, 0.2 imbalance, 0.99 shrinkage
    # logging.info("Experiment 52")
    # seed = 2759535406+52
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.gamma for _ in range(10)]
    # pi_Y = 0.2
    # shrinkage = 0.99
    # results = simulate(n, d, 2, pi_Y, corr_0, shrinkage, distributions, rng, reseeds=1)
    # write_results(results, n, 2, pi_Y, shrinkage, distributions, seed, tag="exp52")

    # # Experiment 80: n = 100, lognormal margins, 0.1 imbalance, 0.99 shrinkage
    # logging.info("Experiment 80")
    # seed = 2759535406+80
    # rng = np.random.default_rng(seed)
    # n = 100
    # distributions = [stats.norm for _ in range(10)] + [stats.lognorm for _ in range(10)]
    # pi_Y = 0.1
    # shrinkage = 0.99
    # results = simulate(n, d, 1, pi_Y, corr_0, shrinkage, distributions, rng, reseeds=1)
    # write_results(results, n, 1, pi_Y, shrinkage, distributions, seed, tag="exp80")