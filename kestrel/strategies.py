"""Strategies turn candles into a target position for each bar: 1 = hold the coin, 0 = hold cash.

A signal at bar t may only use candles up to t. The engine acts on it at the next bar's open,
so no strategy can trade on a price it has not seen yet (tests check this for every strategy).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from .indicators import donchian, rsi, sma


class Strategy:
    name = "strategy"

    def signals(self, df: pd.DataFrame) -> pd.Series:
        raise NotImplementedError

    def params(self) -> dict:
        return asdict(self) if hasattr(self, "__dataclass_fields__") else {}

    def label(self) -> str:
        args = ", ".join(f"{k}={v}" for k, v in self.params().items())
        return f"{self.name}({args})"


@dataclass
class SmaCross(Strategy):
    """Trend following: hold while the fast moving average is above the slow one."""

    fast: int = 20
    slow: int = 50
    name = "sma"

    def __post_init__(self) -> None:
        if not 1 < self.fast < self.slow:
            raise ValueError("need 1 < fast < slow")

    def signals(self, df: pd.DataFrame) -> pd.Series:
        fast, slow = sma(df["close"], self.fast), sma(df["close"], self.slow)
        return ((fast > slow) & slow.notna()).astype(int)


@dataclass
class RsiReversion(Strategy):
    """Mean reversion: buy when RSI is oversold, sell when it recovers."""

    period: int = 14
    buy_below: float = 30
    sell_above: float = 55
    name = "rsi"

    def __post_init__(self) -> None:
        if not 0 < self.buy_below < self.sell_above < 100:
            raise ValueError("need 0 < buy_below < sell_above < 100")

    def signals(self, df: pd.DataFrame) -> pd.Series:
        values = rsi(df["close"], self.period).to_numpy()
        out, holding = [], 0
        for v in values:
            if v == v:  # not NaN
                if not holding and v < self.buy_below:
                    holding = 1
                elif holding and v > self.sell_above:
                    holding = 0
            out.append(holding)
        return pd.Series(out, index=df.index, dtype=int)


@dataclass
class DonchianBreakout(Strategy):
    """Breakout: buy a close above the `entry`-bar high, sell a close below the `exit`-bar low."""

    entry: int = 20
    exit: int = 10
    name = "breakout"

    def __post_init__(self) -> None:
        if self.entry < 2 or self.exit < 2:
            raise ValueError("entry and exit must be at least 2")

    def signals(self, df: pd.DataFrame) -> pd.Series:
        upper, _ = donchian(df, self.entry)
        _, lower = donchian(df, self.exit)
        close = df["close"].to_numpy()
        out, holding = [], 0
        for c, up, low in zip(close, upper.to_numpy(), lower.to_numpy(), strict=True):
            if not holding and up == up and c > up:
                holding = 1
            elif holding and low == low and c < low:
                holding = 0
            out.append(holding)
        return pd.Series(out, index=df.index, dtype=int)


STRATEGIES: dict[str, type[Strategy]] = {"sma": SmaCross, "rsi": RsiReversion, "breakout": DonchianBreakout}


def make_strategy(name: str, **params) -> Strategy:
    try:
        cls = STRATEGIES[name]
    except KeyError as e:
        raise ValueError(f"unknown strategy {name!r}; choose from {', '.join(STRATEGIES)}") from e
    return cls(**params)
