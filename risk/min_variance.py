"""
Min-Variance Portfolio Optimizer using CVXPY.

Solves:
    min  b^T Σ b
    s.t. Σ b_i = 1
         b_i >= 0  (long-only)
"""

import numpy as np
import cvxpy as cp
from typing import Optional


def solve_min_variance(
    cov_matrix: np.ndarray,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> Optional[np.ndarray]:
    """
    Solve the minimum-variance portfolio.

    cov_matrix : [N, N] return covariance matrix
    min_weight : lower bound on each asset weight
    max_weight : upper bound on each asset weight
    Returns    : [N] portfolio weights, or uniform if infeasible
    """
    N = cov_matrix.shape[0]
    b = cp.Variable(N)

    objective   = cp.Minimize(cp.quad_form(b, cov_matrix))
    constraints = [
        cp.sum(b) == 1,
        b >= min_weight,
        b <= max_weight,
    ]
    problem = cp.Problem(objective, constraints)

    try:
        problem.solve(solver=cp.OSQP, warm_start=True, verbose=False)
        if b.value is not None and problem.status in ("optimal", "optimal_inaccurate"):
            weights = np.array(b.value).flatten()
            weights = np.clip(weights, 0, 1)
            weights /= weights.sum()
            return weights
    except Exception:
        pass

    # fallback: equal weight
    return np.ones(N) / N


def portfolio_risk(weights: np.ndarray, cov_matrix: np.ndarray) -> float:
    """σ² = b^T Σ b"""
    return float(weights @ cov_matrix @ weights)


def portfolio_return(weights: np.ndarray, mean_returns: np.ndarray) -> float:
    """Expected return: b^T μ"""
    return float(weights @ mean_returns)
