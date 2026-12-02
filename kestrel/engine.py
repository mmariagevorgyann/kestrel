"""The trading engine. Backtests and paper trading both run through `Engine.step`, so what you backtest is what runs.

Order of events in each bar:
1. At the open: act on the previous bar's signal (sell, or buy on a fresh signal).
2. During the bar: the stop loss (and optional take profit) can trigger. If both are inside the bar's range,
   the stop is assumed to come first, which is the cautious choice.
3. At the close: mark equity to market; if it is `max_drawdown` below its peak, sell and stop trading.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import pandas as pd

from .indicators import atr
from .risk import RiskConfig, position_size
from .strategies import Strategy


@dataclass
class EngineState:
    cash: float
    qty: float = 0.0
    entry_price: float = 0.0
    entry_time: str | None = None
    entry_fee: float = 0.0
    stop: float = 0.0
    take_profit: float | None = None
    peak_equity: float = 0.0
    halted: bool = False
    last_time: str | None = None
    trades: list[dict] = field(default_factory=list)
    equity: list[tuple[str, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.peak_equity == 0.0:
            self.peak_equity = self.cash

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> EngineState:
        data = dict(data)
        data["equity"] = [tuple(p) for p in data.get("equity", [])]
        return cls(**data)


class Engine:
    def __init__(self, strategy: Strategy, risk: RiskConfig, state: EngineState) -> None:
        self.strategy = strategy
        self.risk = risk
        self.state = state

    # -- public -------------------------------------------------------------------------------------------------

    def run(self, df: pd.DataFrame, start: int = 1) -> list[dict]:
        """Process bars from `start` (default: the second bar), skipping any already processed. Returns new trades."""
        if len(df) < 2:
            return []
        signals = self.strategy.signals(df).to_numpy()
        atr_values = atr(df, self.risk.atr_period).to_numpy()
        times = df["time"]
        first = max(1, start)
        if self.state.last_time is not None:
            seen = pd.Timestamp(self.state.last_time)
            first = max(first, int(times.searchsorted(seen, side="right")))
        before = len(self.state.trades)
        o, h, lo, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
        for i in range(first, len(df)):
            self._step(i, times.iloc[i].isoformat(), o[i], h[i], lo[i], c[i], signals, atr_values)
        return self.state.trades[before:]

    def close_position(self, price: float, time: str, reason: str) -> None:
        """Sell everything at `price` minus slippage (used at the end of a backtest)."""
        if self.state.qty > 0:
            self._exit(price * (1 - self.risk.slippage), time, reason)
            if self.state.equity and self.state.equity[-1][0] == time:
                self.state.equity[-1] = (time, self.state.cash)

    def equity_at(self, price: float) -> float:
        return self.state.cash + self.state.qty * price

    # -- internals ----------------------------------------------------------------------------------------------

    def _step(self, i, time, open_, high, low, close, signals, atr_values) -> None:
        s, r = self.state, self.risk
        prev_signal = signals[i - 1]
        fresh = prev_signal == 1 and (i < 2 or signals[i - 2] == 0)

        # 1. At the open
        if s.qty > 0 and prev_signal == 0:
            self._exit(open_ * (1 - r.slippage), time, "signal")
        elif s.qty == 0 and not s.halted and fresh and atr_values[i - 1] == atr_values[i - 1]:
            self._enter(open_ * (1 + r.slippage), atr_values[i - 1], time)

        # 2. During the bar
        if s.qty > 0 and low <= s.stop:
            self._exit(min(open_, s.stop) * (1 - r.slippage), time, "stop")
        elif s.qty > 0 and s.take_profit is not None and high >= s.take_profit:
            self._exit(max(open_, s.take_profit), time, "take_profit")  # a limit order: no slippage

        # 3. At the close
        equity = self.equity_at(close)
        s.peak_equity = max(s.peak_equity, equity)
        if not s.halted and equity <= s.peak_equity * (1 - r.max_drawdown):
            if s.qty > 0:
                self._exit(close * (1 - r.slippage), time, "kill_switch")
            s.halted = True
            equity = s.cash
        s.equity.append((time, float(equity)))
        s.last_time = time

    def _enter(self, price: float, atr_value: float, time: str) -> None:
        s, r = self.state, self.risk
        stop = price - r.stop_atr * atr_value
        if stop <= 0:
            return
        qty = position_size(s.cash, price, stop, r)
        if qty <= 0:
            return
        cost = qty * price
        fee = cost * r.fee_rate
        s.cash -= cost + fee
        s.qty, s.entry_price, s.entry_time, s.entry_fee, s.stop = qty, price, time, fee, stop
        s.take_profit = price + r.take_profit_atr * atr_value if r.take_profit_atr else None

    def _exit(self, price: float, time: str, reason: str) -> None:
        s, r = self.state, self.risk
        proceeds = s.qty * price
        fee = proceeds * r.fee_rate
        s.cash += proceeds - fee
        cost = s.qty * s.entry_price + s.entry_fee
        pnl = proceeds - fee - cost
        s.trades.append(
            {
                "entry_time": s.entry_time,
                "exit_time": time,
                "entry_price": round(float(s.entry_price), 8),
                "exit_price": round(float(price), 8),
                "qty": round(float(s.qty), 10),
                "fees": round(float(s.entry_fee + fee), 6),
                "pnl": round(float(pnl), 6),
                "return_pct": round(float(pnl / cost * 100), 4),
                "reason": reason,
            }
        )
        s.qty, s.entry_price, s.entry_time, s.entry_fee, s.stop, s.take_profit = 0.0, 0.0, None, 0.0, 0.0, None
