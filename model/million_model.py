"""
MILLION Model — fixed version.

Root causes of uniform weights that are addressed here:
1. SpatialAttention broadcast bug: attn_out was [B,1,D] expanded to [B,N,D],
   meaning every asset got the *same* global context vector — kills differentiation.
   Fixed: proper per-asset attention via Q/K/V dot-product attention.
2. Covariance fed raw (huge values ~1e-4) into softmax → all weights collapse
   to uniform after softmax of near-zero inputs. Fixed: standardise cov per sample.
3. Portfolio head final layer weight init was default (too small), making all v_i
   near-equal → softmax collapses to 1/N. Fixed: kaiming init + larger last layer.
4. LSTM hidden state was only using final hidden, not the full sequence.
   Fixed: use mean-pool over all hidden states for richer representation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class TemporalEncoder(nn.Module):
    """
    Per-asset LSTM temporal encoder.
    Uses mean-pool of all hidden states (not just final) for richer representation.
    """
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim,
            num_layers=1, batch_first=True, dropout=0.0
        )
        self.norm    = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : [B, N, window, D]
        returns h : [B, N, hidden_dim]
        """
        B, N, W, D = x.shape
        x_flat = x.view(B * N, W, D)                   # [B*N, W, D]
        out, (h_n, _) = self.lstm(x_flat)               # out: [B*N, W, H]
        # Mean-pool over time for richer representation than just final state
        h_mean = out.mean(dim=1)                        # [B*N, H]
        h_last = h_n.squeeze(0)                         # [B*N, H]
        h = h_mean + h_last                             # combine both
        h = self.norm(h)
        h = self.dropout(h)
        return h.view(B, N, -1)                         # [B, N, H]


class SpatialAttention(nn.Module):
    """
    Per-asset Q/K/V dot-product attention + covariance weighting.

    Bug fixed: the original code computed a single global context vector
    and broadcast it to all assets — every asset got identical h_hat,
    so the portfolio head had no signal to differentiate weights.

    Now: each asset i attends to all other assets via Q_i · K_j,
    producing a unique h_hat_i for each asset.
    """
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.W_q   = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_k   = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_v   = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_out = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.beta  = nn.Parameter(torch.tensor(0.5))
        self.scale = hidden_dim ** -0.5
        self.norm  = nn.LayerNorm(hidden_dim)

    def forward(self, h: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
        """
        h   : [B, N, H]
        cov : [B, N, N]  raw covariance matrix
        returns h_hat : [B, N, H]
        """
        B, N, H = h.shape

        Q = self.W_q(h)   # [B, N, H]
        K = self.W_k(h)
        V = self.W_v(h)

        # Scaled dot-product attention: each asset attends to all others
        attn_scores = torch.bmm(Q, K.transpose(1, 2)) * self.scale  # [B, N, N]
        attn_w      = F.softmax(attn_scores, dim=-1)                 # [B, N, N]
        attn_out    = torch.bmm(attn_w, V)                           # [B, N, H]
        attn_out    = self.W_out(attn_out)

        # Covariance branch — normalise per sample so softmax is meaningful
        # Raw cov values are ~1e-4, which collapse to uniform after softmax.
        # Standardise: zero-mean + unit-std across the N×N matrix per sample.
        cov_flat = cov.view(B, -1)
        cov_mu   = cov_flat.mean(dim=1, keepdim=True).view(B, 1, 1)
        cov_std  = cov_flat.std(dim=1, keepdim=True).view(B, 1, 1).clamp(min=1e-6)
        cov_norm = (cov - cov_mu) / cov_std                           # [B, N, N]
        cov_w    = F.softmax(cov_norm, dim=-1)                        # [B, N, N]
        cov_out  = torch.bmm(cov_w, h)                                # [B, N, H]

        beta  = torch.sigmoid(self.beta)
        h_hat = (1.0 - beta) * attn_out + beta * cov_out
        return self.norm(h + h_hat)   # residual connection


class MILLIONModel(nn.Module):
    """
    Full MILLION model with all uniform-weight bugs fixed.
    """
    def __init__(
        self,
        num_assets: int,
        input_dim:  int   = 8,
        hidden_dim: int   = 64,
        window:     int   = 20,
        dropout:    float = 0.1,
    ):
        super().__init__()
        self.num_assets = num_assets
        self.window     = window

        self.temporal_encoder  = TemporalEncoder(input_dim, hidden_dim, dropout)
        self.spatial_attention = SpatialAttention(hidden_dim)

        # Portfolio weight head — wider to give more expressive power
        self.portfolio_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        # Return prediction head (separate params from portfolio head)
        self.return_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        self._init_weights()

    def _init_weights(self):
        """
        Proper weight initialisation is critical.
        Default PyTorch init makes last-layer outputs near-zero and near-equal,
        which causes softmax to collapse to 1/N (uniform).
        We use kaiming_normal for hidden layers and a larger std for output layers.
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        # Output layers: use larger init so logits are spread out from the start
        for head in [self.portfolio_head, self.return_head]:
            last_linear = [m for m in head.modules() if isinstance(m, nn.Linear)][-1]
            nn.init.normal_(last_linear.weight, mean=0.0, std=0.1)

    def forward(self, x: torch.Tensor, cov: torch.Tensor = None):
        """
        x   : [B, N, window, D]
        cov : [B, N, N]
        returns:
            b    : [B, N]  portfolio weights (sum=1, all>0)
            r_hat: [B, N]  predicted return rates
            v    : [B, N]  pre-softmax logits (for portfolio improvement)
        """
        B, N, W, D = x.shape

        if cov is None:
            cov = torch.eye(N, device=x.device).unsqueeze(0).expand(B, -1, -1)

        h     = self.temporal_encoder(x)          # [B, N, H]
        h_hat = self.spatial_attention(h, cov)     # [B, N, H]

        v     = self.portfolio_head(h_hat).squeeze(-1)   # [B, N]
        b     = F.softmax(v, dim=-1)                     # [B, N]
        r_hat = self.return_head(h_hat).squeeze(-1)      # [B, N]

        return b, r_hat, v


# ── Covariance utilities ──────────────────────────────────────────────────────

def returns_to_covariance_batch(returns_history: np.ndarray, window: int = 20) -> np.ndarray:
    """
    Rolling covariance matrix for each timestep.
    returns_history : [T, N]
    output          : [T, N, N]
    """
    T, N = returns_history.shape
    covs = []
    for t in range(T):
        start  = max(0, t - window)
        slice_ = returns_history[start: t + 1]
        if len(slice_) < 2:
            covs.append(np.eye(N, dtype=np.float32))
        else:
            c = np.cov(slice_.T).astype(np.float32)
            if c.ndim == 0:
                c = np.array([[float(c)]], dtype=np.float32)
            covs.append(c)
    return np.stack(covs, axis=0)   # [T, N, N]
