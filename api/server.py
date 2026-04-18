"""
FastAPI backend for MILLION portfolio optimizer.

Run with:
    uvicorn api.server:app --reload --port 8000
"""

import os, sys, time
import numpy as np
import torch
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from data.fetcher      import fetch_price_data, get_return_rates, MARKET_TICKERS
from data.indicators   import compute_all_indicators, zscore_normalize, build_feature_tensor
from data.dataset      import PortfolioDataset
from model.million_model import MILLIONModel, returns_to_covariance_batch
from model.losses        import MILLIONLoss
from risk.min_variance   import solve_min_variance
from evaluate import backtest, compute_metrics

app = FastAPI(title="MILLION Portfolio Optimizer", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class OptimizeRequest(BaseModel):
    market:         str   = Field("dow30")
    tickers:        Optional[List[str]] = None
    train_start:    str   = Field("2015-01-01")
    train_end:      str   = Field("2022-01-01")
    test_start:     str   = Field("2022-01-01")
    test_end:       str   = Field("2023-06-01")
    budget:         float = Field(100_000.0)
    objective:      str   = Field("sharpe")
    risk_method:    str   = Field("interp")
    sigma_g:        float = Field(0.15)
    tc:             float = Field(0.001)
    min_weight:     float = Field(0.0)
    epochs:         int   = Field(60)
    hidden_dim:     int   = Field(64)
    window:         int   = Field(20)
    epochs_improve: int   = Field(30)
    w_pred:         float = Field(0.3)
    w_rank:         float = Field(0.1)
    w_entropy:      float = Field(0.1)
    w_conc:         float = Field(0.5)
    max_weight:     float = Field(0.30)


class AllocationItem(BaseModel):
    ticker: str; weight: float; amount_usd: float; rank: int


class OptimizeResponse(BaseModel):
    status: str; elapsed_sec: float; tickers: List[str]
    allocation: List[AllocationItem]
    metrics: dict; mkt_metrics: dict; mv_metrics: dict
    cum_model: List[float]; cum_mkt: List[float]; cum_mv: List[float]
    gamma_series: List[float]; frontier_risk: List[float]; frontier_ret: List[float]


def quick_train(req: OptimizeRequest, tickers: list, device: torch.device):
    prices, volumes = fetch_price_data(tickers, req.train_start, req.train_end)
    tickers  = prices.columns.tolist()
    N        = len(tickers)
    returns_np = get_return_rates(prices).values.astype(np.float32)

    indicators  = compute_all_indicators(prices, volumes)
    indicators  = zscore_normalize(indicators)
    features, _ = build_feature_tensor(indicators, window=req.window)

    dataset = PortfolioDataset(features, returns_np, window=req.window)
    covs_full = returns_to_covariance_batch(returns_np, window=req.window)

    use_amp = (device.type == "cuda")
    if use_amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    def collate_fn(batch):
        Xs, rs, idxs = zip(*batch)
        X_t  = torch.stack(Xs).to(device)
        r_t  = torch.stack(rs).to(device)
        cov_idx = [int(i) + dataset.offset for i in idxs]
        cov_t = torch.tensor(covs_full[cov_idx], dtype=torch.float32).to(device)
        return X_t, r_t, cov_t

    loader = torch.utils.data.DataLoader(
        dataset, batch_size=64, shuffle=False, collate_fn=collate_fn
    )

    model     = MILLIONModel(N, input_dim=8, hidden_dim=req.hidden_dim, window=req.window, dropout=0.1).to(device)
    criterion = MILLIONLoss(
        objective  = req.objective,
        w_pred     = req.w_pred,
        w_rank     = req.w_rank,
        w_entropy  = req.w_entropy,
        w_conc     = req.w_conc,
        max_weight = req.max_weight,
    ).to(device)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(criterion.parameters()), lr=1e-4, weight_decay=1e-4
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    model.train()
    for _ in range(req.epochs):
        for X, r_true, cov_batch in loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                b, r_hat, _ = model(X, cov_batch)
                loss, _     = criterion(b, r_hat, r_true, tc=req.tc)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(criterion.parameters()), 1.0
            )
            scaler.step(optimizer)
            scaler.update()

    return model, tickers


@app.get("/api/health")
def health():
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    return {"status": "ok", "torch": torch.__version__, "gpu": gpu}


@app.get("/api/markets")
def markets():
    return {k: v for k, v in MARKET_TICKERS.items()}


@app.post("/api/optimize", response_model=OptimizeResponse)
def optimize(req: OptimizeRequest):
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tickers = req.tickers if (req.tickers and len(req.tickers) >= 3) \
              else MARKET_TICKERS.get(req.market, MARKET_TICKERS["dow30"])

    try:
        model, tickers = quick_train(req, tickers, device)

        prices_test, vols_test = fetch_price_data(tickers, req.test_start, req.test_end)
        tickers      = prices_test.columns.tolist()
        returns_test = get_return_rates(prices_test).values.astype(np.float32)
        ind_test     = zscore_normalize(compute_all_indicators(prices_test, vols_test))
        feats_test, _ = build_feature_tensor(ind_test, window=req.window)

        result = backtest(
            model, feats_test, returns_test, tickers,
            sigma_g=req.sigma_g, risk_method=req.risk_method,
            tc=req.tc, min_weight=req.min_weight,
            epochs_improve=req.epochs_improve,
            device=str(device), window=req.window,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    alloc_list = [
        AllocationItem(ticker=t, weight=round(w, 6),
                       amount_usd=round(w * req.budget, 2), rank=i+1)
        for i, (t, w) in enumerate(result["allocation"].items())
    ]

    return OptimizeResponse(
        status="success", elapsed_sec=round(time.time() - t0, 2),
        tickers=result["tickers"], allocation=alloc_list,
        metrics=result["metrics"], mkt_metrics=result["mkt_metrics"],
        mv_metrics=result["mv_metrics"],
        cum_model=result["cum_model"], cum_mkt=result["cum_mkt"],
        cum_mv=result["cum_mv"], gamma_series=result["gamma_series"],
        frontier_risk=result["frontier_risk"], frontier_ret=result["frontier_ret"],
    )
