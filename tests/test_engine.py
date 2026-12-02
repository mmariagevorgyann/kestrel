import pytest
from helpers import Scripted, btc, candles, flat

from kestrel.backtest import run_backtest
from kestrel.engine import Engine, EngineState
from kestrel.risk import RiskConfig, position_size
from kestrel.strategies import SmaCross

NO_COSTS = RiskConfig(fee_rate=0, slippage_bps=0, risk_per_trade=0.1, stop_atr=2, atr_period=2)


def run(rows, script, risk=NO_COSTS, cash=1000.0):
    engine = Engine(Scripted(script=script), risk, EngineState(cash=cash))
    engine.run(candles(rows))
    return engine


def test_position_size_risks_the_set_share_and_never_exceeds_cash():
    cfg = RiskConfig(risk_per_trade=0.01, fee_rate=0)
    assert position_size(10_000, 100, 95, cfg) == pytest.approx(20)  # lose $100 if the stop at 95 is hit
    assert position_size(10_000, 100, 99.9, cfg) == pytest.approx(100)  # capped: 100 coins cost all the cash
    assert position_size(10_000, 100, 101, cfg) == 0


def test_invalid_risk_settings():
    with pytest.raises(ValueError, match="max_drawdown"):
        RiskConfig(max_drawdown=1.5)


def test_buys_at_the_next_open_not_the_signal_bar():
    rows = flat(3) + [(105, 106, 104, 105), (107, 108, 106, 107)]
    engine = run(rows, [0, 0, 0, 1, 1])
    assert engine.state.qty > 0
    assert engine.state.entry_price == 107  # signal on bar 3, filled at bar 4's open
    assert engine.state.entry_time.startswith("2026-01-01T04:00")


def test_fees_and_slippage_are_charged_on_both_sides():
    risk = RiskConfig(fee_rate=0.001, slippage_bps=10, risk_per_trade=0.1, stop_atr=2, atr_period=2)
    rows = flat(3) + [(100, 101, 99, 100)] * 3
    engine = run(rows, [0, 0, 1, 1, 0, 0], risk=risk)
    (trade,) = engine.state.trades
    assert trade["entry_price"] == pytest.approx(100.1)
    assert trade["exit_price"] == pytest.approx(99.9)
    qty = trade["qty"]
    expected = qty * 99.9 * 0.999 - qty * 100.1 * 1.001
    assert trade["pnl"] == pytest.approx(expected)
    assert engine.state.cash == pytest.approx(1000 + expected)


def test_stop_loss_fills_at_the_stop():
    risk = RiskConfig(fee_rate=0, slippage_bps=0, risk_per_trade=0.02, stop_atr=2, atr_period=2)
    rows = flat(3) + [(100, 101, 99, 100), (100, 100, 90, 92)]  # ATR(2) = 2, stop = 100 - 2*2 = 96
    (trade,) = run(rows, [0, 0, 1, 1, 1], risk=risk).state.trades
    assert trade["reason"] == "stop"
    assert trade["exit_price"] == pytest.approx(96)
    assert trade["qty"] == pytest.approx(5)  # $20 risk / $4 stop distance
    assert trade["pnl"] == pytest.approx(-0.02 * 1000)  # exactly the 2% risk budget


def test_gap_below_the_stop_fills_at_the_open():
    rows = flat(3) + [(100, 101, 99, 100), (80, 81, 79, 80)]
    (trade,) = run(rows, [0, 0, 1, 1, 1]).state.trades
    assert trade["exit_price"] == 80


def test_take_profit_and_stop_in_the_same_bar_assumes_the_stop():
    risk = RiskConfig(fee_rate=0, slippage_bps=0, risk_per_trade=0.1, stop_atr=2, take_profit_atr=2, atr_period=2)
    rows = flat(3) + [(100, 101, 99, 100), (100, 110, 90, 100)]
    (trade,) = run(rows, [0, 0, 1, 1, 1], risk=risk).state.trades
    assert trade["reason"] == "stop"


def test_take_profit():
    risk = RiskConfig(fee_rate=0, slippage_bps=0, risk_per_trade=0.1, stop_atr=2, take_profit_atr=3, atr_period=2)
    rows = flat(3) + [(100, 101, 99, 100), (101, 108, 100, 107)]
    (trade,) = run(rows, [0, 0, 1, 1, 1], risk=risk).state.trades
    assert trade["reason"] == "take_profit"
    assert trade["exit_price"] == pytest.approx(106)


def test_no_reentry_after_a_stop_until_a_fresh_signal():
    rows = flat(3) + [(100, 101, 99, 100), (100, 100, 90, 92)] + flat(3, 92)
    engine = run(rows, [0, 0, 1, 1, 1, 1, 1, 1])
    assert len(engine.state.trades) == 1
    assert engine.state.qty == 0


def test_kill_switch_sells_and_stops_trading():
    risk = RiskConfig(fee_rate=0, slippage_bps=0, risk_per_trade=0.1, stop_atr=40, atr_period=2, max_drawdown=0.05)
    rows = flat(3) + [(100, 101, 99, 100), (100, 100, 60, 60)] + flat(3, 60) + [(60, 61, 59, 60)] * 3
    engine = run(rows, [0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1], risk=risk)
    assert engine.state.trades[0]["reason"] == "kill_switch"
    assert engine.state.halted
    assert len(engine.state.trades) == 1  # the fresh signal later is ignored


def test_resuming_from_saved_state_gives_the_same_result_as_one_run():
    df = btc().iloc[:2000]
    strategy, risk = SmaCross(10, 40), RiskConfig()
    one = Engine(strategy, risk, EngineState(cash=10_000))
    one.run(df)

    state = EngineState(cash=10_000)
    for cut in (700, 701, 1400, 2000):
        restored = EngineState.from_dict(state.to_dict())  # as if saved to disk and loaded again
        Engine(strategy, risk, restored).run(df.iloc[:cut])
        state = restored
    assert state.trades == one.state.trades
    assert state.cash == pytest.approx(one.state.cash)
    assert len(state.equity) == len(one.state.equity)


def test_backtest_on_real_data_is_deterministic_and_consistent():
    df = btc()
    a = run_backtest(df, SmaCross(20, 100))
    b = run_backtest(df, SmaCross(20, 100))
    assert a.trades == b.trades
    assert a.trades, "expected trades on 3 years of data"
    assert sum(t["pnl"] for t in a.trades) == pytest.approx(a.equity.iloc[-1] - 10_000)
    assert all(t["entry_time"] < t["exit_time"] for t in a.trades)
