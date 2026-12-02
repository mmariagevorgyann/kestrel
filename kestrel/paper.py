"""Paper trading: run a strategy on live market data with simulated money.

No orders are sent anywhere and no API key is used. Each run downloads the latest closed candles, feeds the
new ones through the same engine as the backtester, and saves the bot's state to a JSON file, so it can be
stopped and restarted (for example from cron) without losing or repeating trades.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from .data import INTERVALS, fetch_klines
from .engine import Engine, EngineState
from .risk import RiskConfig
from .strategies import Strategy

HISTORY_BARS = 400  # enough candles to warm up the slowest built-in indicators


@dataclass
class PaperReport:
    new_bars: int
    new_trades: list[dict]
    equity: float
    position_qty: float
    halted: bool
    last_time: str | None


def load_state(path: Path, cash: float) -> tuple[EngineState, bool]:
    if path.exists():
        return EngineState.from_dict(json.loads(path.read_text())), False
    return EngineState(cash=cash), True


def save_state(path: Path, state: EngineState) -> None:
    """Write to a temporary file first, so a crash can never leave a half-written state file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".state-")
    with os.fdopen(fd, "w") as f:
        json.dump(state.to_dict(), f, indent=2)
    os.replace(tmp, path)


def paper_step(
    symbol: str,
    interval: str,
    strategy: Strategy,
    risk: RiskConfig,
    state_path: Path,
    cash: float = 10_000,
    *,
    fetch: Callable[..., pd.DataFrame] = fetch_klines,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> PaperReport:
    state, is_new = load_state(state_path, cash)
    start = now() - timedelta(seconds=INTERVALS[interval] * HISTORY_BARS)
    df = fetch(symbol, interval, start, now=now)
    engine = Engine(strategy, risk, state)
    if is_new:
        # Start from now: history only warms up the indicators, it is never traded.
        state.last_time = df["time"].iloc[-1].isoformat()
        processed_before = 0
    else:
        processed_before = len(state.equity)
    new_trades = engine.run(df)
    save_state(state_path, state)
    last_close = float(df["close"].iloc[-1])
    return PaperReport(
        new_bars=len(state.equity) - processed_before,
        new_trades=new_trades,
        equity=engine.equity_at(last_close),
        position_qty=state.qty,
        halted=state.halted,
        last_time=state.last_time,
    )


def seconds_until_next_close(interval: str, now: datetime, buffer: float = 5.0) -> float:
    step = INTERVALS[interval]
    elapsed = now.timestamp() % step
    return step - elapsed + buffer
