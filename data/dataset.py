"""
PyTorch Dataset for MILLION portfolio model.
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class PortfolioDataset(Dataset):
    """
    Each sample: (X, r_t, idx)
        X   : [N, window, D]  - feature windows for all assets
        r_t : [N]             - actual return rates (label)
        idx : int             - original timestep index

    Alignment
    ---------
    build_feature_tensor(indicators, window=W) produces T_feat windows.
    Window i spans indicator rows [i, i+W). The label return is the
    day *after* the window ends, i.e. prices row (i + W), which is
    return_rates[i + W - 1]  (return_rates = pct_change().dropna(),
    so its index 0 = prices row 1).

    Aligned slice: return_rates[W-1 : W-1 + T_feat]
    Both arrays clamped to min(T_feat, available) to be safe.
    """

    def __init__(
        self,
        features: np.ndarray,       # [T_feat, N, window, D]
        return_rates: np.ndarray,   # [T_ret, N]
        window: int = 20,
    ):
        T_feat = features.shape[0]
        r_start   = window - 1
        available = len(return_rates) - r_start

        if available <= 0:
            raise ValueError(
                f"return_rates too short ({len(return_rates)}) for window={window}."
            )

        usable   = min(T_feat, available)
        features = features[:usable]
        r_slice  = return_rates[r_start: r_start + usable]

        assert len(features) == len(r_slice), (
            f"Alignment failed: features={len(features)}, r_slice={len(r_slice)}"
        )

        self.X      = torch.tensor(features, dtype=torch.float32)
        self.r      = torch.tensor(r_slice,  dtype=torch.float32)
        self.offset = r_start   # cov index = offset + sample_idx

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.r[idx], idx
