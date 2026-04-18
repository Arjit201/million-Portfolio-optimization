"""
Data fetcher: downloads OHLCV data from Yahoo Finance (stocks) or CCXT (crypto).
"""

import yfinance as yf
import pandas as pd
import numpy as np
from typing import List, Tuple
from datetime import datetime

MARKET_TICKERS = {
    "dow30": [
        "AAPL","MSFT","JPM","JNJ","PG","UNH","V","HD","MRK","CVX",
        "AMGN","CAT","GS","BA","MMM","IBM","NKE","MCD","DIS","WMT",
        "AXP","CRM","HON","TRV","VZ","KO","DOW","INTC","WBA","CSCO"
    ],
    "nas100": [
        "AAPL","MSFT","AMZN","GOOGL","META","NVDA","TSLA","AVGO","COST",
        "ASML","AMD","NFLX","ADBE","QCOM","TXN","AMAT","LRCX","KLAC",
        "MRVL","PANW","MU","SNPS","CDNS","REGN","GILD","PYPL","MDLZ",
        "ISRG","VRTX","ADP","MELI","ABNB","DXCM","IDXX","MNST","CSGP",
        "FTNT","TEAM","WDAY","ODFL"
    ],
    "crypto10": [
        "BTC-USD","ETH-USD","BNB-USD","SOL-USD","ADA-USD",
        "XRP-USD","DOT-USD","AVAX-USD","MATIC-USD","LINK-USD"
    ],
}


def fetch_price_data(
    tickers: List[str],
    start: str,
    end: str,
    interval: str = "1d",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Download adjusted close prices and volumes for a list of tickers.
    Returns (prices_df, volumes_df) with shape [T, N].
    Drops tickers with > 20% missing data.
    """
    print(f"[Fetcher] Downloading {len(tickers)} tickers from {start} to {end}...")
    raw = yf.download(
        tickers, start=start, end=end,
        interval=interval, auto_adjust=True,
        progress=False, threads=True
    )

    if len(tickers) == 1:
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})
        volumes = raw[["Volume"]].rename(columns={"Volume": tickers[0]})
    else:
        prices = raw["Close"]
        volumes = raw["Volume"]

    # Drop columns with > 20% NaN
    threshold = 0.20
    prices = prices.dropna(axis=1, thresh=int(len(prices) * (1 - threshold)))
    volumes = volumes[prices.columns]

    # Forward-fill then back-fill remaining gaps
    prices = prices.ffill().bfill()
    volumes = volumes.ffill().bfill()

    print(f"[Fetcher] Kept {prices.shape[1]} tickers, {prices.shape[0]} trading days.")
    return prices, volumes


def get_return_rates(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily return rates: r_t = p_{t+1}/p_t - 1"""
    return prices.pct_change().dropna()
