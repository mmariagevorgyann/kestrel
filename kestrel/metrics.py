"""Performance numbers for an equity curve and its trades."""

from __future__ import annotations

import math

import pandas as pd


def max_drawdown(equity: pd.Series) -> float:
    """Largest fall from a peak, as a positive fraction (0.2 = -20%)."""
    if equity.empty:
        return 0.0
    return float((1 - equity / equity.cummax()).max())


def sharpe(equity: pd.Series, bars_per_year: float) -> float:
    """Annualised Sharpe ratio of per-bar returns, with a zero risk-free rate."""
    returns = equity.pct_change().dropna()
    if len(returns) < 2 or returns.std() == 0:
        return 0.0
    return float(returns.mean() / returns.std() * math.sqrt(bars_per_year))


def summarize(equity: pd.Series, trades: list[dict], bars_per_year: float, exposure: float | None = None) -> dict:
    start, end = float(equity.iloc[0]), float(equity.iloc[-1])
    years = len(equity) / bars_per_year
    wins = [t["pnl"] for t in trades if t["pnl"] > 0]
    losses = [t["pnl"] for t in trades if t["pnl"] <= 0]
    gross_loss = -sum(losses)
    return {
        "total_return": end / start - 1,
        "cagr": (end / start) ** (1 / years) - 1 if years > 0 and end > 0 else 0.0,
        "sharpe": sharpe(equity, bars_per_year),
        "max_drawdown": max_drawdown(equity),
        "trades": len(trades),
        "win_rate": len(wins) / len(trades) if trades else 0.0,
        "profit_factor": (sum(wins) / gross_loss) if gross_loss > 0 else (math.inf if wins else 0.0),
        "avg_trade_pct": sum(t["return_pct"] for t in trades) / len(trades) if trades else 0.0,
        "fees": sum(t["fees"] for t in trades),
        "exposure": exposure,
        "final_equity": end,
    }
