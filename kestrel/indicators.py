"""Technical indicators. Every value at bar t uses only bars up to and including t."""

from __future__ import annotations

import pandas as pd


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def _wilder(series: pd.Series, period: int) -> pd.Series:
    """Wilder's smoothing, seeded with the simple average of the first `period` values (as in RSI and ATR)."""
    values = series.to_numpy(dtype=float)
    out = [float("nan")] * len(values)
    start = next((i for i, v in enumerate(values) if v == v), None)  # first non-NaN
    if start is None or len(values) - start < period:
        return pd.Series(out, index=series.index)
    seed_end = start + period
    avg = sum(values[start:seed_end]) / period
    out[seed_end - 1] = avg
    for i in range(seed_end, len(values)):
        avg = (avg * (period - 1) + values[i]) / period
        out[i] = avg
    return pd.Series(out, index=series.index)


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    change = close.diff()
    gain = _wilder(change.clip(lower=0), period)
    loss = _wilder((-change).clip(lower=0), period)
    rs = gain / loss
    out = 100 - 100 / (1 + rs)
    out[(loss == 0) & gain.notna()] = 100.0
    out[(loss == 0) & (gain == 0)] = 50.0
    return out


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    ranges = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()], axis=1
    )
    tr = ranges.max(axis=1)
    tr.iloc[0] = df["high"].iloc[0] - df["low"].iloc[0]
    return tr


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    return _wilder(true_range(df), period)


def donchian(df: pd.DataFrame, period: int) -> tuple[pd.Series, pd.Series]:
    """Highest high and lowest low of the previous `period` bars (the current bar is excluded)."""
    upper = df["high"].rolling(period, min_periods=period).max().shift(1)
    lower = df["low"].rolling(period, min_periods=period).min().shift(1)
    return upper, lower
