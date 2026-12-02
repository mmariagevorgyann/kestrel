"""Backtests, a buy-and-hold benchmark, and parameter search with an out-of-sample check."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import pandas as pd

from .data import bars_per_year
from .engine import Engine, EngineState
from .metrics import summarize
from .risk import RiskConfig
from .strategies import Strategy, make_strategy


@dataclass
class BacktestResult:
    strategy: str
    equity: pd.Series
    trades: list[dict]
    metrics: dict
    benchmark: pd.Series
    benchmark_metrics: dict


def buy_and_hold(df: pd.DataFrame, cash: float, risk: RiskConfig, start: int = 1) -> pd.Series:
    """Buy at the open of bar `start` (with the same fee and slippage) and hold to the end."""
    entry = df["open"].iloc[start] * (1 + risk.slippage)
    qty = cash / (entry * (1 + risk.fee_rate))
    closes = df["close"].iloc[start:]
    return pd.Series(qty * closes.to_numpy(), index=df["time"].iloc[start:].to_numpy(), name="buy_and_hold")


def run_backtest(
    df: pd.DataFrame, strategy: Strategy, risk: RiskConfig | None = None, cash: float = 10_000, start: int = 1
) -> BacktestResult:
    """Trade from bar `start`. Earlier bars only warm up the indicators, so a test period can use real history."""
    risk = risk or RiskConfig()
    if not 1 <= start < len(df):
        raise ValueError("start must be inside the data")
    engine = Engine(strategy, risk, EngineState(cash=cash))
    engine.run(df, start=start)
    last = df.iloc[-1]
    engine.close_position(float(last["close"]), last["time"].isoformat(), "end")
    times = pd.to_datetime([t for t, _ in engine.state.equity], utc=True)
    equity = pd.Series([v for _, v in engine.state.equity], index=times, name="equity")
    in_market = _exposure(engine.state.trades, df, start)
    bpy = bars_per_year(df)
    bench = buy_and_hold(df, cash, risk, start)
    bench.index = equity.index
    return BacktestResult(
        strategy=strategy.label(),
        equity=equity,
        trades=engine.state.trades,
        metrics=summarize(equity, engine.state.trades, bpy, in_market),
        benchmark=bench,
        benchmark_metrics=summarize(bench, [], bpy, 1.0),
    )


def _exposure(trades: list[dict], df: pd.DataFrame, start: int) -> float:
    total = (df["time"].iloc[-1] - df["time"].iloc[start]).total_seconds()
    if total <= 0:
        return 0.0
    held = sum((pd.Timestamp(t["exit_time"]) - pd.Timestamp(t["entry_time"])).total_seconds() for t in trades)
    return min(1.0, held / total)


GRIDS: dict[str, dict[str, list]] = {
    "sma": {"fast": [10, 20, 30, 50], "slow": [50, 100, 150, 200]},
    "rsi": {"period": [7, 14, 21], "buy_below": [20, 25, 30, 35], "sell_above": [50, 55, 60, 70]},
    "breakout": {"entry": [20, 40, 55, 80], "exit": [10, 20, 30]},
}


def optimize(
    df: pd.DataFrame,
    name: str,
    risk: RiskConfig | None = None,
    train_share: float = 0.7,
    min_trades: int = 5,
    top: int = 5,
) -> list[dict]:
    """Pick parameters on the first `train_share` of the data, then report how the best ones did on the rest.

    A strategy that only looks good in the training period is overfitted; the test column shows that.
    """
    risk = risk or RiskConfig()
    split = int(len(df) * train_share)
    if split < 50 or len(df) - split < 20:
        raise ValueError("not enough data for a train/test split")
    train = df.iloc[:split].reset_index(drop=True)
    grid = GRIDS[name]
    rows = []
    for combo in itertools.product(*grid.values()):
        params = dict(zip(grid.keys(), combo, strict=True))
        try:
            strategy = make_strategy(name, **params)
        except ValueError:
            continue  # e.g. fast >= slow
        result = run_backtest(train, strategy, risk)
        if result.metrics["trades"] >= min_trades:
            rows.append((result.metrics["sharpe"], params, result.metrics))
    rows.sort(key=lambda r: r[0], reverse=True)
    out = []
    for _, params, train_metrics in rows[:top]:
        test = run_backtest(df, make_strategy(name, **params), risk, start=split)
        out.append({"params": params, "train": train_metrics, "test": test.metrics})
    return out
