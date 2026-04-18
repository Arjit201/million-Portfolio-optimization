# MILLION Portfolio Optimizer

Implementation of **MILLION: A General Multi-Objective Framework with Controllable Risk for Portfolio Management** (Deng et al., PVLDB 2024).

---

## Project Structure

```
million_portfolio/
├── data/
│   ├── fetcher.py        # yfinance data download
│   ├── indicators.py     # 8 technical indicators + feature tensor
│   └── dataset.py        # PyTorch Dataset
├── model/
│   ├── million_model.py  # LSTM + Spatial Attention + Portfolio/Return heads
│   └── losses.py         # MaxSharpe, MaxCum, MinDown, Prediction, Ranking + Kendall weighting
├── risk/
│   ├── min_variance.py   # CVXPY min-variance solver
│   └── interpolation.py  # Portfolio Interpolation & Improvement
├── api/
│   └── server.py         # FastAPI backend
├── train.py              # CLI training script
├── evaluate.py           # CLI backtesting script
├── app.py                # Streamlit frontend
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train a model
```bash
# Train on DOW30, maximise Sharpe ratio, 50 epochs
python train.py --market dow30 --start 2015-01-01 --end 2022-01-01 \
                --objective sharpe --epochs 50 --hidden 64

# Train on NASDAQ 100
python train.py --market nas100 --start 2009-01-01 --end 2020-02-01 \
                --objective sharpe --hidden 128 --epochs 80

# Custom tickers
python train.py --tickers AAPL,MSFT,GOOGL,AMZN,NVDA,META \
                --start 2018-01-01 --end 2023-01-01 --objective cum
```

### 3. Backtest
```bash
python evaluate.py --checkpoint checkpoints/dow30_sharpe.pt \
                   --start 2022-01-01 --end 2023-06-01 \
                   --risk_method interp --sigma_g 0.12
```

### 4. Launch full UI (API + Streamlit)
```bash
# Terminal 1: start API backend
uvicorn api.server:app --reload --port 8000

# Terminal 2: start Streamlit frontend
streamlit run app.py
```
Open http://localhost:8501 in your browser.

---

## Key Parameters

| Parameter | Description | Paper default |
|---|---|---|
| `--objective` | `sharpe` / `cum` / `mindown` | sharpe |
| `--window` | LSTM input window size | 20 |
| `--hidden` | LSTM hidden dimension | 64 (DOW30/Crypto), 128 (NAS100) |
| `--tc` | Transaction cost rate | 0.0 |
| `--delta` | MinDown threshold (δ) | 0.005 |
| `--sigma_g` | Target annualised volatility | varies |
| `--risk_method` | `none` / `interp` / `improve` | interp |

---

## Indicators Computed

| Indicator | Window | Description |
|---|---|---|
| MACD histogram | 12/26/9 EMA | Momentum |
| Bollinger Band upper | 20-day | Volatility upper |
| Bollinger Band lower | 20-day | Volatility lower |
| RSI | 14-day | Relative Strength Index |
| CCI | 20-day | Commodity Channel Index |
| DMI (ADX) | 14-day | Directional Movement |
| SMA-30 | 30-day | Simple Moving Average |
| SMA-60 | 60-day | Simple Moving Average |

---

## Risk Control

### Portfolio Interpolation
```
b_a = (1 - γ) · b_model  +  γ · b_minvar
```
γ is solved analytically from the quadratic equation (Proposition 3.1).
This guarantees σ(b_a) = σ_g as long as σ_g ∈ [σ_minvar, σ_model].

### Portfolio Improvement
Freeze model weights; gradient-minimise Σγ_t subject to σ(b_a) = σ_g.
Optionally adds return maximisation term (Eq. 15).

---

## Citation

```bibtex
@article{deng2024million,
  title   = {MILLION: A General Multi-Objective Framework with Controllable Risk for Portfolio Management},
  author  = {Deng, Liwei and Wang, Tianfu and Zhao, Yan and Zheng, Kai},
  journal = {Proceedings of the VLDB Endowment},
  volume  = {18},
  number  = {2},
  pages   = {466--474},
  year    = {2024},
}
```
