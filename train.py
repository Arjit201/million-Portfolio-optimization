"""
train.py — MILLION portfolio model training.

Usage:
    python train.py --market dow30 --start 2015-01-01 --end 2022-01-01

Key design:
- Sequential rolling windows as batches (avoids Sharpe gaming)
- b_prev passed correctly as the shifted-by-1 weights within each window
- Gradient clipping + loss clamping to prevent explosion
- Simple cosine LR with warmup
"""

import argparse, os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Subset

from data.fetcher      import fetch_price_data, get_return_rates, MARKET_TICKERS
from data.indicators   import compute_all_indicators, zscore_normalize, build_feature_tensor
from data.dataset      import PortfolioDataset
from model.million_model import MILLIONModel, returns_to_covariance_batch
from model.losses        import MILLIONLoss


def get_device():
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        p   = torch.cuda.get_device_properties(0)
        print(f"[Train] GPU: {p.name} ({p.total_memory/1024**3:.1f} GB)")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark        = True
    else:
        dev = torch.device("cpu")
        print("[Train] CPU mode.")
    return dev


def get_windows(n: int, win: int, stride: int):
    """Return list of (start, end) index pairs for rolling windows."""
    return [(s, s + win) for s in range(0, n - win + 1, stride)]


def make_batch(dataset, covs_all, indices, device):
    """
    Build a contiguous window batch.
    indices : list of consecutive dataset sample indices
    Returns X [W,N,win,D], r_true [W,N], cov [W,N,N]
    """
    Xs, Rs = [], []
    for i in indices:
        x, r, _ = dataset[i]
        Xs.append(x); Rs.append(r)
    X    = torch.stack(Xs).to(device)
    R    = torch.stack(Rs).to(device)
    cidx = [i + dataset.offset for i in indices]
    C    = torch.tensor(covs_all[cidx], dtype=torch.float32).to(device)
    return X, R, C


def train(args):
    os.makedirs("checkpoints", exist_ok=True)
    device = get_device()

    # ── Data ──────────────────────────────────────────────────────────────────
    tickers = MARKET_TICKERS.get(args.market, MARKET_TICKERS["dow30"])
    if args.tickers:
        tickers = [t.strip() for t in args.tickers.split(",") if t.strip()]

    prices, volumes = fetch_price_data(tickers, args.start, args.end)
    tickers    = prices.columns.tolist()
    N          = len(tickers)
    returns_np = get_return_rates(prices).values.astype(np.float32)

    indicators  = compute_all_indicators(prices, volumes)
    indicators  = zscore_normalize(indicators)
    features, _ = build_feature_tensor(indicators, window=args.window)

    dataset  = PortfolioDataset(features, returns_np, window=args.window)
    T        = len(dataset)

    print(f"[Train] {T} steps | {N} assets | window={args.window}")

    # Sequential split — NO random_split (time series, no look-ahead)
    val_len   = max(args.roll_win * 2, int(T * args.val_split))
    train_len = T - val_len
    print(f"[Train] Train: {train_len} | Val: {val_len}")

    # Covariance matrices
    print("[Train] Computing covariance matrices...")
    covs_all = returns_to_covariance_batch(returns_np, window=args.window)

    # Rolling window indices
    train_wins = get_windows(train_len,          args.roll_win, stride=args.stride)
    val_wins   = get_windows(val_len,             args.roll_win, stride=args.roll_win)
    val_wins   = [(s + train_len, e + train_len) for s, e in val_wins]
    print(f"[Train] Train windows: {len(train_wins)} | Val windows: {len(val_wins)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = MILLIONModel(
        N, input_dim=8, hidden_dim=args.hidden,
        window=args.window, dropout=args.dropout
    ).to(device)

    criterion = MILLIONLoss(
        objective  = args.objective,
        delta      = args.delta,
        w_pred     = args.w_pred,
        w_rank     = args.w_rank,
        w_entropy  = args.w_entropy,
        w_conc     = args.w_conc,
        max_weight = args.max_weight,
        w_turnover = args.w_turnover,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Train] Params: {n_params:,}")

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(criterion.parameters()),
        lr=args.lr, weight_decay=1e-4
    )

    def lr_lambda(ep):
        if ep < 5: return (ep + 1) / 5          # linear warmup
        t = (ep - 5) / max(1, args.epochs - 5)
        return max(0.05, 0.5 * (1 + np.cos(np.pi * t)))   # cosine decay

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp   = device.type == "cuda"
    scaler    = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val, no_improve = float("inf"), 0

    for epoch in range(1, args.epochs + 1):

        # ── Train ──────────────────────────────────────────────────────────────
        model.train(); criterion.train()
        tr_losses = []
        perm = np.random.permutation(len(train_wins))   # shuffle window ORDER

        for wi in perm:
            s, e = train_wins[wi]
            idxs = list(range(s, e))
            X, R, C = make_batch(dataset, covs_all, idxs, device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                b, r_hat, _ = model(X, C)          # b: [W, N]

                # b_prev: shift b by 1 within the window (first step has no prev)
                b_prev = torch.cat([b[:1].detach(), b[:-1].detach()], dim=0)

                loss, info = criterion(b, r_hat, R, tc=args.tc, b_prev=b_prev)

            # Clamp loss to prevent explosion — if it's NaN/Inf, skip step
            if not torch.isfinite(loss):
                print(f"  [warn] non-finite loss at epoch {epoch}, skipping batch")
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(criterion.parameters()),
                max_norm=0.5      # tighter clipping than before
            )
            scaler.step(optimizer)
            scaler.update()
            tr_losses.append(loss.item())

        # ── Val ────────────────────────────────────────────────────────────────
        model.eval(); criterion.eval()
        val_losses = []
        with torch.no_grad():
            for s, e in val_wins:
                idxs = list(range(s, e))
                X, R, C = make_batch(dataset, covs_all, idxs, device)
                b, r_hat, _ = model(X, C)
                b_prev = torch.cat([b[:1], b[:-1]], dim=0)
                loss, _ = criterion(b, r_hat, R, tc=args.tc, b_prev=b_prev)
                if torch.isfinite(loss):
                    val_losses.append(loss.item())

        avg_tr  = float(np.mean(tr_losses))  if tr_losses  else float("nan")
        avg_val = float(np.mean(val_losses)) if val_losses else float("nan")
        scheduler.step()

        # Weight distribution diagnostic
        with torch.no_grad():
            s0, e0 = val_wins[0]
            Xd, Rd, Cd = make_batch(dataset, covs_all, list(range(s0, e0)), device)
            bd, _, _ = model(Xd, Cd)
            w_max  = bd.max(dim=1).values.mean().item()
            w_std  = bd.std(dim=1).mean().item()
            top3   = bd.topk(3, dim=1).values.sum(dim=1).mean().item()

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"  Ep {epoch:3d}/{args.epochs} "
                f"| tr={avg_tr:.4f} val={avg_val:.4f} "
                f"| w_max={w_max:.3f} w_std={w_std:.3f} top3={top3:.2f} "
                f"| Lm={info['L_main']:.3f} Lent={info['L_ent']:.3f} "
                f"Lconc={info['L_conc']:.4f} lr={scheduler.get_last_lr()[0]:.2e}"
            )

        if np.isfinite(avg_val) and avg_val < best_val:
            best_val   = avg_val
            no_improve = 0
            ckpt = f"checkpoints/{args.market}_{args.objective}.pt"
            torch.save({
                "epoch": epoch, "model": model.state_dict(),
                "tickers": tickers, "args": vars(args),
            }, ckpt)
            print(f"  ✓ Saved  ep={epoch}  val={avg_val:.4f}  "
                  f"w_max={w_max:.3f}  top3={top3:.2f}")
        else:
            no_improve += 1
            if args.patience > 0 and no_improve >= args.patience:
                print(f"  Early stop — no improvement for {args.patience} epochs")
                break

    print(f"\n[Train] Done. Best val={best_val:.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--market",      default="dow30",  choices=["dow30","nas100","crypto10"])
    p.add_argument("--tickers",     default="")
    p.add_argument("--start",       default="2015-01-01")
    p.add_argument("--end",         default="2022-01-01")
    p.add_argument("--objective",   default="sharpe",  choices=["sharpe","cum","mindown"])
    p.add_argument("--epochs",      default=100,   type=int)
    p.add_argument("--hidden",      default=64,    type=int)
    p.add_argument("--window",      default=20,    type=int)
    p.add_argument("--roll_win",    default=63,    type=int,
                   help="Trading days per rolling window (63=quarter)")
    p.add_argument("--stride",      default=5,     type=int,
                   help="Window stride in days (5=weekly overlap)")
    p.add_argument("--lr",          default=5e-5,  type=float)
    p.add_argument("--tc",          default=0.001, type=float)
    p.add_argument("--delta",       default=0.0,   type=float)
    p.add_argument("--val_split",   default=0.15,  type=float)
    p.add_argument("--dropout",     default=0.2,   type=float)
    p.add_argument("--patience",    default=30,    type=int)
    # Loss weights
    p.add_argument("--w_pred",      default=0.3,   type=float)
    p.add_argument("--w_rank",      default=0.1,   type=float)
    p.add_argument("--w_entropy",   default=0.1,   type=float)
    p.add_argument("--w_conc",      default=0.5,   type=float)
    p.add_argument("--max_weight",  default=0.30,  type=float)
    p.add_argument("--w_turnover",  default=0.005, type=float)
    args = p.parse_args()
    train(args)
