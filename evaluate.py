"""
evaluate.py  -  Backtest a trained MILLION model on test data.

Usage:
    python evaluate.py --checkpoint checkpoints/dow30_sharpe.pt
                       --start 2022-01-01 --end 2023-06-01
                       --risk_method interp --sigma_g 0.12
"""

import argparse
import os
import numpy as np
import torch

from data.fetcher      import fetch_price_data, get_return_rates
from data.indicators   import compute_all_indicators, zscore_normalize, build_feature_tensor
from model.million_model import MILLIONModel, returns_to_covariance_batch
from risk.min_variance   import solve_min_variance
from risk.interpolation  import (
    compute_gamma, interpolate_portfolio,
    portfolio_improvement, compute_efficient_frontier,
)


# ── Metrics ──────────────────────────────────────────────────────────────────

def compute_metrics(portfolio_returns: np.ndarray, ann_factor: int = 252) -> dict:
    r   = np.array(portfolio_returns, dtype=np.float64)
    cum = np.cumprod(1 + r)
    APR  = float((cum[-1] ** (ann_factor / max(len(r), 1)) - 1) * 100)
    AVOL = float(r.std() * np.sqrt(ann_factor) * 100)
    ASR  = float((r.mean() / (r.std() + 1e-9)) * np.sqrt(ann_factor))
    peak = np.maximum.accumulate(cum)
    dd   = (cum - peak) / (peak + 1e-9)
    MDD  = float(dd.min() * 100)
    ACR  = float(APR / (abs(MDD) + 1e-9))
    return {"APR": APR, "AVOL": AVOL, "ASR": ASR, "MDD": MDD, "ACR": ACR}


# ── Backtest ──────────────────────────────────────────────────────────────────

def backtest(
    model:       MILLIONModel,
    features:    np.ndarray,    # [T_feat, N, window, 8]
    returns:     np.ndarray,    # [T_ret,  N]  raw from get_return_rates()
    tickers:     list,
    sigma_g:     float,
    risk_method: str   = "interp",
    tc:          float = 0.001,
    min_weight:  float = 0.0,
    epochs_improve: int = 30,
    device:      str   = "cpu",
    window:      int   = 20,
):
    """
    One-step-ahead backtest.  Aligns features/returns identically to
    PortfolioDataset so indices always match.
    """
    model.eval()
    dev = torch.device(device)

    # ── Alignment (same as PortfolioDataset) ─────────────────────────────────
    T_feat    = features.shape[0]
    r_start   = window - 1
    usable    = min(T_feat, len(returns) - r_start)
    features  = features[:usable]
    ret_aligned = returns[r_start: r_start + usable]   # [usable, N]
    T = usable
    N = len(tickers)

    # Precompute per-step covariance from the aligned returns
    print(f"[Backtest] Computing rolling covariances for {T} test steps...")
    covs = returns_to_covariance_batch(ret_aligned, window=window)   # [T, N, N]

    all_weights  = []
    all_returns  = []
    all_gammas   = []
    b_prev = np.ones(N) / N

    with torch.no_grad():
        for t in range(T):
            X     = torch.tensor(features[t:t+1], dtype=torch.float32).to(dev)
            cov_t = torch.tensor(covs[t:t+1],     dtype=torch.float32).to(dev)

            b_t, r_hat_t, v_t = model(X, cov_t)
            b_np  = b_t.squeeze(0).cpu().numpy().astype(np.float64)
            r_hat = r_hat_t.squeeze(0).cpu()
            v_np  = v_t.squeeze(0).cpu()
            cov_np = covs[t]

            # min-weight floor
            if min_weight > 0:
                b_np = np.clip(b_np, min_weight, 1.0)
                b_np /= b_np.sum()

            # min-variance baseline for this step
            b_mv = solve_min_variance(cov_np, min_weight=min_weight)

            gamma = 0.0
            if risk_method == "interp":
                gamma, _ = compute_gamma(b_np, b_mv, cov_np, sigma_g)
                b_np = interpolate_portfolio(b_np, b_mv, gamma)

            elif risk_method == "improve":
                b_mv_t = torch.tensor(b_mv, dtype=torch.float32)
                cov_tt = torch.tensor(cov_np, dtype=torch.float32)
                b_np, gamma = portfolio_improvement(
                    v_np, b_mv_t, cov_tt,
                    sigma_g, r_hat=r_hat, epochs=epochs_improve
                )

            # portfolio return with transaction cost
            r_p = float(b_np @ ret_aligned[t])
            if tc > 0:
                r_p -= tc * float(np.abs(b_np - b_prev).sum())

            all_weights.append(b_np.copy())
            all_returns.append(r_p)
            all_gammas.append(gamma)
            b_prev = b_np.copy()

    weights_arr = np.array(all_weights)
    returns_arr = np.array(all_returns)
    gammas_arr  = np.array(all_gammas)

    metrics     = compute_metrics(returns_arr)
    mkt_returns = ret_aligned.mean(axis=1)
    mkt_metrics = compute_metrics(mkt_returns)

    cov_full  = np.cov(ret_aligned.T) if T > 1 else np.eye(N)
    b_mv_full = solve_min_variance(cov_full)
    mv_returns = ret_aligned @ b_mv_full
    mv_metrics  = compute_metrics(mv_returns)

    cum_model = np.cumprod(1 + returns_arr).tolist()
    cum_mkt   = np.cumprod(1 + mkt_returns).tolist()
    cum_mv    = np.cumprod(1 + mv_returns).tolist()

    mean_ret = ret_aligned.mean(axis=0)
    f_risks, f_rets = compute_efficient_frontier(
        weights_arr.mean(axis=0), b_mv_full, cov_full, mean_ret
    )

    # Final allocation — last-day weights, sorted descending
    final_w = weights_arr[-1]
    allocation = dict(
        sorted(zip(tickers, final_w.tolist()), key=lambda x: -x[1])
    )

    return {
        "allocation":      allocation,
        "metrics":         metrics,
        "mkt_metrics":     mkt_metrics,
        "mv_metrics":      mv_metrics,
        "cum_model":       cum_model,
        "cum_mkt":         cum_mkt,
        "cum_mv":          cum_mv,
        "gamma_series":    gammas_arr.tolist(),
        "frontier_risk":   f_risks.tolist(),
        "frontier_ret":    f_rets.tolist(),
        "weights_history": weights_arr.tolist(),
        "tickers":         tickers,
    }


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",     required=True)
    parser.add_argument("--start",          default="2022-01-01")
    parser.add_argument("--end",            default="2023-06-01")
    parser.add_argument("--risk_method",    default="interp", choices=["none","interp","improve"])
    parser.add_argument("--sigma_g",        default=0.12,  type=float)
    parser.add_argument("--tc",             default=0.001, type=float)
    parser.add_argument("--min_weight",     default=0.0,   type=float)
    parser.add_argument("--epochs_improve", default=30,    type=int)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Evaluate] Device: {device}")

    ckpt    = torch.load(args.checkpoint, map_location=device)
    cfg     = ckpt["args"]
    tickers = ckpt["tickers"]
    N       = len(tickers)

    model = MILLIONModel(N, input_dim=8, hidden_dim=cfg["hidden"], window=cfg["window"], dropout=cfg.get("dropout", 0.2)).to(device)
    model.load_state_dict(ckpt["model"])

    prices, volumes = fetch_price_data(tickers, args.start, args.end)
    tickers  = prices.columns.tolist()
    returns  = get_return_rates(prices).values.astype(np.float32)

    indicators  = compute_all_indicators(prices, volumes)
    indicators  = zscore_normalize(indicators)
    features, _ = build_feature_tensor(indicators, window=cfg["window"])

    result = backtest(
        model, features, returns, tickers,
        sigma_g=args.sigma_g, risk_method=args.risk_method,
        tc=args.tc, min_weight=args.min_weight,
        epochs_improve=args.epochs_improve,
        device=str(device), window=cfg["window"],
    )

    print("\n=== MILLION Backtest Results ===")
    for k, v in result["metrics"].items():
        print(f"  {k:6s}: {v:.3f}")
    print("\n=== Final Allocation (top 10) ===")
    for ticker, w in list(result["allocation"].items())[:10]:
        print(f"  {ticker:12s}: {w*100:.2f}%")
