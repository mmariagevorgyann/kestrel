"""Risk rules: how much to buy, where the stop goes, and when the bot stops trading."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class RiskConfig:
    risk_per_trade: float = 0.01  # lose at most 1% of equity if the stop is hit (before slippage and gaps)
    stop_atr: float = 2.0  # stop loss distance in ATRs below the entry price
    take_profit_atr: float | None = None  # optional take profit distance in ATRs
    atr_period: int = 14
    max_position: float = 1.0  # position value as a share of equity; 1.0 = no leverage
    max_drawdown: float = 0.25  # stop trading for good after equity falls 25% from its peak
    fee_rate: float = 0.001  # 0.10% per fill, a typical spot taker fee
    slippage_bps: float = 5  # fills are 0.05% worse than the quoted price

    def __post_init__(self) -> None:
        checks = {
            "risk_per_trade": 0 < self.risk_per_trade <= 0.1,
            "stop_atr": self.stop_atr > 0,
            "take_profit_atr": self.take_profit_atr is None or self.take_profit_atr > 0,
            "atr_period": self.atr_period >= 2,
            "max_position": 0 < self.max_position <= 1,
            "max_drawdown": 0 < self.max_drawdown < 1,
            "fee_rate": 0 <= self.fee_rate < 0.05,
            "slippage_bps": 0 <= self.slippage_bps < 500,
        }
        bad = [k for k, ok in checks.items() if not ok]
        if bad:
            raise ValueError(f"invalid risk settings: {', '.join(bad)}")

    @property
    def slippage(self) -> float:
        return self.slippage_bps / 10_000

    def to_dict(self) -> dict:
        return asdict(self)


def position_size(equity: float, entry: float, stop: float, cfg: RiskConfig) -> float:
    """Quantity so that a stop-out loses `risk_per_trade` of equity, capped so the position (plus fee) fits in cash."""
    if equity <= 0 or entry <= 0 or stop >= entry:
        return 0.0
    by_risk = equity * cfg.risk_per_trade / (entry - stop)
    by_cash = equity * cfg.max_position / (entry * (1 + cfg.fee_rate))
    return max(0.0, min(by_risk, by_cash))
