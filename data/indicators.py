"""
Compute the 8 technical indicators used in MILLION:
MACD, BOLL_upper, BOLL_lower, RSI, CCI, DMI, SMA30, SMA60
Returns a dict of DataFrames {indicator_name: DataFrame[T, N]}.
"""

import numpy as np
import pandas as pd
from typing import Dict


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window).mean()


def compute_macd(close: pd.Series, fast=12, slow=26, signal=9) -> pd.Series:
    ema_fast = _ema(close, fast)
    ema_slow = _ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = _ema(macd_line, signal)
    return macd_line - signal_line  # MACD histogram


def compute_boll(close: pd.Series, window=20, num_std=2):
    sma = _sma(close, window)
    std = close.rolling(window).std()
    upper = sma + num_std * std
    lower = sma - num_std * std
    return upper, lower


def compute_rsi(close: pd.Series, window=14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/window, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    return 100 - (100 / (1 + rs))


def compute_cci(high: pd.Series, low: pd.Series, close: pd.Series, window=20) -> pd.Series:
    tp = (high + low + close) / 3
    sma_tp = _sma(tp, window)
    mad = tp.rolling(window).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
    return (tp - sma_tp) / (0.015 * mad + 1e-9)


def compute_dmi(high: pd.Series, low: pd.Series, close: pd.Series, window=14) -> pd.Series:
    """Returns ADX (trend strength component of DMI)."""
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low  - close.shift(1)).abs()
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/window, adjust=False).mean()
    up_move   = high - high.shift(1)
    down_move = low.shift(1) - low
    plus_dm   = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm  = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_di  = 100 * pd.Series(plus_dm,  index=close.index).ewm(alpha=1/window, adjust=False).mean() / (atr + 1e-9)
    minus_di = 100 * pd.Series(minus_dm, index=close.index).ewm(alpha=1/window, adjust=False).mean() / (atr + 1e-9)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-9)
    adx = dx.ewm(alpha=1/window, adjust=False).mean()
    return adx


def compute_all_indicators(
    prices: pd.DataFrame,
    volumes: pd.DataFrame,
) -> Dict[str, pd.DataFrame]:
    """
    Compute all 8 indicators for every ticker.
    Returns dict with keys:
        macd, boll_upper, boll_lower, rsi, cci, dmi, sma30, sma60
    Each value is a DataFrame of shape [T, N].
    """
    tickers = prices.columns.tolist()
    results = {k: {} for k in ["macd","boll_upper","boll_lower","rsi","cci","dmi","sma30","sma60"]}

    for ticker in tickers:
        close  = prices[ticker]
        # approximate high/low from close (needed when only OHLCV close is available)
        # in production, pass actual high/low frames
        high = close * 1.005
        low  = close * 0.995

        results["macd"][ticker]       = compute_macd(close)
        boll_u, boll_l               = compute_boll(close)
        results["boll_upper"][ticker] = boll_u
        results["boll_lower"][ticker] = boll_l
        results["rsi"][ticker]        = compute_rsi(close)
        results["cci"][ticker]        = compute_cci(high, low, close)
        results["dmi"][ticker]        = compute_dmi(high, low, close)
        results["sma30"][ticker]      = _sma(close, 30)
        results["sma60"][ticker]      = _sma(close, 60)

    return {k: pd.DataFrame(v, index=prices.index) for k, v in results.items()}


def zscore_normalize(indicators: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Z-score normalize each indicator across the time axis."""
    normalized = {}
    for name, df in indicators.items():
        mu  = df.mean(axis=0)
        std = df.std(axis=0) + 1e-9
        normalized[name] = (df - mu) / std
    return normalized


def build_feature_tensor(
    indicators: Dict[str, pd.DataFrame],
    window: int = 20
) -> np.ndarray:
    """
    Stack indicators into a 4-D numpy array:
        shape [T - window, N, window, num_indicators]
    where the last dim is the 8 indicators.
    """
    ind_names = ["macd","boll_upper","boll_lower","rsi","cci","dmi","sma30","sma60"]
    tickers = indicators[ind_names[0]].columns.tolist()
    T = len(indicators[ind_names[0]])
    N = len(tickers)
    D = len(ind_names)

    # shape [T, N, D]
    stacked = np.stack(
        [indicators[n].values for n in ind_names], axis=-1
    )
    stacked = np.nan_to_num(stacked, 0.0)

    # rolling windows → shape [T-window, N, window, D]
    samples = []
    for t in range(window, T):
        samples.append(stacked[t - window: t])   # [window, N, D]
    # samples: list of [window, N, D] → stack → [T-window, window, N, D] → transpose
    arr = np.stack(samples, axis=0)              # [T-window, window, N, D]
    arr = arr.transpose(0, 2, 1, 3)             # [T-window, N, window, D]
    return arr, tickers
