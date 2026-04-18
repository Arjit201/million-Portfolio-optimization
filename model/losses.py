"""
MILLION Loss — stable version.

Changes from previous:
- Removed sqrt(252) annualisation from Sharpe (caused 16x gradient explosion)
- Removed Kendall adaptive weighting (zeta → 0 makes loss → -inf, unstable)
  Replaced with fixed, hand-tuned weights that are robust
- Entropy and concentration weights kept but recalibrated
- All loss terms normalised to similar magnitude (~0.01–1.0 range)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Portfolio objectives ──────────────────────────────────────────────────────

def loss_sharpe(r_p: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Negative daily Sharpe (no annualisation — keeps gradients stable).
    r_p : [T]  daily portfolio returns
    """
    if r_p.shape[0] < 2:
        return -r_p.mean()
    mean = r_p.mean()
    std  = r_p.std(unbiased=True).clamp(min=eps)
    return -(mean / std)


def loss_cum_return(r_p: torch.Tensor) -> torch.Tensor:
    """Negative mean log return (numerically stable cumulative proxy)."""
    return -torch.log1p(r_p.clamp(min=-0.99)).mean()


def loss_min_down(r_p: torch.Tensor, delta: float = 0.0) -> torch.Tensor:
    """Penalise returns below threshold delta."""
    return torch.clamp(delta - r_p, min=0.0).mean()


# ── Auxiliary objectives ──────────────────────────────────────────────────────

def loss_prediction(r_hat: torch.Tensor, r_true: torch.Tensor) -> torch.Tensor:
    """Normalised L2 prediction loss."""
    return F.mse_loss(r_hat, r_true)


def loss_ranking(r_hat: torch.Tensor, r_true: torch.Tensor) -> torch.Tensor:
    """
    Pairwise ranking loss — only upper triangle to avoid double-counting.
    r_hat, r_true : [T, N]
    """
    # [T, N, N]
    dh = r_hat.unsqueeze(2) - r_hat.unsqueeze(1)
    dt = r_true.unsqueeze(2) - r_true.unsqueeze(1)
    loss = torch.clamp(-(dh * dt), min=0.0)
    # upper triangle mask to avoid counting each pair twice
    N = r_hat.shape[1]
    mask = torch.triu(torch.ones(N, N, device=r_hat.device), diagonal=1).bool()
    return loss[:, mask].mean()


# ── Regularisation ────────────────────────────────────────────────────────────

def loss_entropy(b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Negative portfolio entropy (minimising encourages diversification).
    Normalised by log(N) so it's always in [-1, 0].
    b : [T, N]
    """
    N = b.shape[1]
    H = -(b * torch.log(b.clamp(min=eps))).sum(dim=1)   # [T]
    return -H.mean() / (torch.log(torch.tensor(float(N))) + eps)


def loss_concentration(b: torch.Tensor, max_w: float = 0.30) -> torch.Tensor:
    """Quadratic penalty for weights exceeding max_w."""
    return torch.clamp(b - max_w, min=0.0).pow(2).mean()


# ── Combined loss ─────────────────────────────────────────────────────────────

class MILLIONLoss(nn.Module):
    """
    Fixed-weight multi-objective loss. All weights are calibrated so each
    term contributes roughly equally at initialisation.

    No Kendall adaptive weighting — it was numerically unstable here because
    zeta parameters converge to near-zero, making -L/zeta² diverge.
    """
    def __init__(
        self,
        objective:       str   = "sharpe",
        delta:           float = 0.0,
        w_pred:          float = 0.3,    # prediction loss weight
        w_rank:          float = 0.1,    # ranking loss weight
        w_entropy:       float = 0.1,    # diversification encouragement
        w_conc:          float = 0.5,    # concentration penalty
        max_weight:      float = 0.30,   # soft per-asset cap
        w_turnover:      float = 0.005,  # turnover penalty
    ):
        super().__init__()
        assert objective in ("sharpe", "cum", "mindown")
        self.objective  = objective
        self.delta      = delta
        self.w_pred     = w_pred
        self.w_rank     = w_rank
        self.w_entropy  = w_entropy
        self.w_conc     = w_conc
        self.max_weight = max_weight
        self.w_turnover = w_turnover

    def forward(
        self,
        b:      torch.Tensor,        # [T, N] portfolio weights
        r_hat:  torch.Tensor,        # [T, N] predicted returns
        r_true: torch.Tensor,        # [T, N] actual returns
        tc:     float = 0.001,
        b_prev: torch.Tensor = None, # [T, N] previous-step weights (within window)
    ):
        # ── Portfolio returns ─────────────────────────────────────────────────
        r_p = (b * r_true).sum(dim=1)   # [T]
        if tc > 0 and b_prev is not None:
            r_p = r_p - tc * (b - b_prev).abs().sum(dim=1)

        # ── Primary objective ─────────────────────────────────────────────────
        if self.objective == "sharpe":
            L_main = loss_sharpe(r_p)
        elif self.objective == "cum":
            L_main = loss_cum_return(r_p)
        else:
            L_main = loss_min_down(r_p, self.delta)

        # ── Auxiliary ─────────────────────────────────────────────────────────
        L_pred = loss_prediction(r_hat, r_true)
        L_rank = loss_ranking(r_hat, r_true)

        # ── Regularisation ────────────────────────────────────────────────────
        L_ent  = loss_entropy(b)
        L_conc = loss_concentration(b, self.max_weight)
        L_turn = (
            (b[1:] - b[:-1]).abs().sum(dim=1).mean()
            if b.shape[0] > 1 else torch.tensor(0.0, device=b.device)
        )

        total = (
            L_main
            + self.w_pred    * L_pred
            + self.w_rank    * L_rank
            + self.w_entropy * L_ent
            + self.w_conc    * L_conc
            + self.w_turnover * L_turn
        )

        return total, {
            "L_main": L_main.item(),
            "L_pred": L_pred.item(),
            "L_rank": L_rank.item(),
            "L_ent":  L_ent.item(),
            "L_conc": L_conc.item(),
            "L_turn": L_turn.item(),
        }
