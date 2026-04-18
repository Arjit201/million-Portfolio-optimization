"""
Risk control via Portfolio Interpolation and Portfolio Improvement.

Interpolation  (Proposition 3.1 & 3.2):
    b_a = (1 - γ) b  +  γ b_m
    Given target risk σ_g, solve quadratic for γ.

Improvement  (Section 3.2.2 & Eq. 14-15):
    Freeze model weights; gradient-minimise Σγ_t subject to
    matching σ_g.  Optionally adds a predicted-return term.
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Optional, Tuple


# ── Interpolation ─────────────────────────────────────────────────────────────

def compute_gamma(
    b: np.ndarray,
    b_m: np.ndarray,
    cov: np.ndarray,
    sigma_g: float,
) -> Tuple[float, float]:
    """
    Solve the quadratic equation (Eq. 10) for γ given target risk σ_g.

    σ_a² = A γ² + B γ + C  where
        A = b^T Σ b - 2 b^T Σ b_m + b_m^T Σ b_m
        B = 2 (b^T Σ b_m - b^T Σ b)
        C = b^T Σ b  (= σ_b²)

    Returns γ clamped to [0,1].  Also returns achieved risk σ_a.
    """
    C = float(b @ cov @ b)         # σ_b²
    bm_cov_bm = float(b_m @ cov @ b_m)  # σ_m²
    b_cov_bm  = float(b @ cov @ b_m)

    A = C - 2 * b_cov_bm + bm_cov_bm
    B = 2 * (b_cov_bm - C)

    sigma_g_sq = sigma_g ** 2

    # If risk already ≤ target, no interpolation needed (γ=0)
    if C <= sigma_g_sq + 1e-10:
        return 0.0, float(np.sqrt(C))

    # If min-variance risk > target, clamp to γ=1 (full min-var)
    sigma_m_sq = bm_cov_bm
    if sigma_m_sq > sigma_g_sq:
        b_a = b_m.copy()
        risk_a = float(np.sqrt(b_a @ cov @ b_a))
        return 1.0, risk_a

    if abs(A) < 1e-12:
        # degenerate linear case
        if abs(B) < 1e-12:
            gamma = 0.0
        else:
            gamma = (sigma_g_sq - C) / B
    else:
        discriminant = B ** 2 - 4 * A * (C - sigma_g_sq)
        discriminant = max(discriminant, 0.0)
        # We want the smaller positive root (Proposition 3.1: decreasing)
        g1 = (-B - np.sqrt(discriminant)) / (2 * A)
        g2 = (-B + np.sqrt(discriminant)) / (2 * A)
        # pick the root in [0,1] closest to 0 (minimise interpolation)
        candidates = [g for g in [g1, g2] if 0 <= g <= 1]
        if candidates:
            gamma = min(candidates)
        else:
            gamma = float(np.clip(g1, 0, 1))

    gamma = float(np.clip(gamma, 0.0, 1.0))
    b_a   = (1 - gamma) * b + gamma * b_m
    risk_a = float(np.sqrt(b_a @ cov @ b_a))
    return gamma, risk_a


def interpolate_portfolio(
    b: np.ndarray,
    b_m: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """b_a = (1 - γ) b  +  γ b_m"""
    b_a = (1 - gamma) * b + gamma * b_m
    b_a = np.clip(b_a, 0, 1)
    b_a /= b_a.sum()
    return b_a


# ── Portfolio Improvement ─────────────────────────────────────────────────────

def portfolio_improvement(
    v_init: torch.Tensor,          # [N]  pre-Softmax logits (from model)
    b_m: torch.Tensor,             # [N]  min-variance portfolio
    cov: torch.Tensor,             # [N, N]
    sigma_g: float,
    r_hat: Optional[torch.Tensor] = None,  # [N] predicted returns
    epochs: int = 30,
    lr: float = 0.01,
    zeta: float = 1.0,
) -> Tuple[np.ndarray, float]:
    """
    Gradient-based improvement.
    Minimises Σγ_t  (Eq. 14), optionally with return term (Eq. 15).
    Model weights are frozen; only v (logits) is optimised.

    Returns (improved_weights [N], final_gamma).
    """
    v = v_init.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([v], lr=lr)

    sigma_g_sq = sigma_g ** 2

    for _ in range(epochs):
        optimizer.zero_grad()
        b = F.softmax(v, dim=0)  # [N]

        # compute γ differentiably (use torch)
        b_np  = b.detach().cpu().numpy()
        bm_np = b_m.cpu().numpy()
        cov_np = cov.cpu().numpy()
        gamma, _ = compute_gamma(b_np, bm_np, cov_np, sigma_g)
        gamma_t = torch.tensor(gamma, dtype=torch.float32, requires_grad=False)

        loss = gamma_t  # Eq. 14: minimise γ

        if r_hat is not None:
            # Eq. 15: also maximise expected return
            cum_return = (b * r_hat).sum()
            loss = loss - zeta * cum_return

        loss.backward()
        optimizer.step()

    # final portfolio after improvement + interpolation
    with torch.no_grad():
        b_final = F.softmax(v, dim=0).cpu().numpy()
        gamma_final, risk_final = compute_gamma(b_final, bm_np, cov_np, sigma_g)
        b_adjusted = interpolate_portfolio(b_final, bm_np, gamma_final)

    return b_adjusted, gamma_final


# ── Efficient Frontier (for plotting) ────────────────────────────────────────

def compute_efficient_frontier(
    b_model: np.ndarray,
    b_min: np.ndarray,
    cov: np.ndarray,
    mean_returns: np.ndarray,
    n_points: int = 30,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate the interpolation frontier between b_min and b_model.
    Returns (risks[], returns[]).
    """
    gammas = np.linspace(0, 1, n_points)
    risks, rets = [], []
    for g in gammas:
        b_a = (1 - g) * b_model + g * b_min
        b_a /= b_a.sum()
        risks.append(float(np.sqrt(b_a @ cov @ b_a)))
        rets.append(float(b_a @ mean_returns))
    return np.array(risks), np.array(rets)
