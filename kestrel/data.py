"""Market data: load and check OHLCV candles, and download them from Binance's public market data API (no API key)."""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

COLUMNS = ["time", "open", "high", "low", "close", "volume"]
PUBLIC_API = "https://data-api.binance.vision/api/v3/klines"
INTERVALS = {"15m": 900, "1h": 3600, "4h": 14_400, "1d": 86_400}


class DataError(ValueError):
    """Candles are missing, out of order or impossible (for example high below low)."""


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean copy sorted by time, or raise DataError explaining what is wrong."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise DataError(f"missing columns: {', '.join(missing)}")
    df = df[COLUMNS].copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    for col in COLUMNS[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[COLUMNS[1:]].isna().any().any():
        raise DataError("prices and volume must be numbers")
    if df.empty:
        raise DataError("no candles")
    if df["time"].duplicated().any():
        raise DataError(f"duplicate candle at {df.loc[df['time'].duplicated(), 'time'].iloc[0]}")
    df = df.sort_values("time").reset_index(drop=True)
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise DataError("prices must be positive")
    body_high = df[["open", "close"]].max(axis=1)
    body_low = df[["open", "close"]].min(axis=1)
    bad = (df["high"] < body_high) | (df["low"] > body_low)
    if bad.any():
        raise DataError(f"impossible candle at {df.loc[bad, 'time'].iloc[0]}: high/low do not contain open/close")
    return df


def load_csv(path: str | Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except FileNotFoundError as e:
        raise DataError(f"file not found: {path}") from e
    return validate(df)


def save_csv(df: pd.DataFrame, path: str | Path) -> None:
    out = df.copy()
    out["time"] = out["time"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)


def _http_get_json(url: str) -> list:
    req = urllib.request.Request(url, headers={"User-Agent": "kestrel-backtester"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read())


def fetch_klines(
    symbol: str,
    interval: str,
    start: datetime,
    end: datetime | None = None,
    *,
    get_json: Callable[[str], list] = _http_get_json,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    pause: float = 0.2,
) -> pd.DataFrame:
    """Download closed candles between start and end (UTC). The candle that is still open is dropped."""
    if interval not in INTERVALS:
        raise DataError(f"interval must be one of {', '.join(INTERVALS)}")
    end = end or now()
    cutoff_ms = int(min(end, now()).timestamp() * 1000)
    cursor = int(start.timestamp() * 1000)
    rows: list[list] = []
    while cursor < cutoff_ms:
        query = urllib.parse.urlencode(
            {"symbol": symbol.upper(), "interval": interval, "startTime": cursor, "limit": 1000}
        )
        batch = get_json(f"{PUBLIC_API}?{query}")
        if not batch:
            break
        for k in batch:
            open_ms, close_ms = int(k[0]), int(k[6])
            if close_ms >= cutoff_ms:  # still forming, or after the requested end
                continue
            rows.append([open_ms, k[1], k[2], k[3], k[4], k[5]])
        next_cursor = int(batch[-1][0]) + INTERVALS[interval] * 1000
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        if pause:
            time.sleep(pause)
    if not rows:
        raise DataError(f"no closed candles returned for {symbol} {interval}")
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    return validate(df.drop_duplicates("time"))


def bars_per_year(df: pd.DataFrame) -> float:
    """Crypto trades 24/7, so a year of 1h candles is 8,760 bars."""
    if len(df) < 2:
        return 365.0
    step = df["time"].diff().dropna().median().total_seconds()
    return 365 * 86_400 / step
