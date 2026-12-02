from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from kestrel.data import load_csv
from kestrel.strategies import Strategy

DATA = __import__("pathlib").Path(__file__).resolve().parent.parent / "data"


def candles(rows: list[tuple[float, float, float, float]], start: str = "2026-01-01", freq: str = "1h") -> pd.DataFrame:
    """rows of (open, high, low, close)."""
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    df.insert(0, "time", pd.date_range(start, periods=len(rows), freq=freq, tz="UTC"))
    df["volume"] = 1.0
    return df


def flat(n: int, price: float = 100.0, spread: float = 1.0) -> list[tuple[float, float, float, float]]:
    return [(price, price + spread, price - spread, price)] * n


def btc() -> pd.DataFrame:
    return load_csv(DATA / "BTCUSDT-4h.csv")


@dataclass
class Scripted(Strategy):
    """Returns a fixed list of signals, to test the engine on exact scenarios."""

    script: list[int] = field(default_factory=list)
    name = "scripted"

    def signals(self, df: pd.DataFrame) -> pd.Series:
        values = (self.script + [self.script[-1]] * len(df))[: len(df)]
        return pd.Series(values, index=df.index, dtype=int)
