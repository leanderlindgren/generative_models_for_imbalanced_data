import pymanopt
from pymanopt.manifolds import Product, Sphere
from autograd.tracer import getval
import autograd.numpy as anp
import numpy as np
import logging

loglikelihood_constant = np.log(2*np.pi)

def l(X: np.ndarray, R: np.ndarray) -> float:
    X = X.T
    M = anp.linalg.inv(R)
    return -anp.sum((X)*(M@X), axis=0) - anp.log(anp.linalg.det(R))

def estimate_correlation(x: np.ndarray) -> np.ndarray:
    """Estimates the dxd covariance matrix of sample distribution using MLE"""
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