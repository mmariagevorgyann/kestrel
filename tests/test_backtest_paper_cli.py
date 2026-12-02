import json
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
from helpers import DATA, btc, candles, flat

from kestrel.backtest import buy_and_hold, optimize, run_backtest
from kestrel.cli import main
from kestrel.metrics import max_drawdown, sharpe, summarize
from kestrel.paper import paper_step, seconds_until_next_close
from kestrel.risk import RiskConfig
from kestrel.strategies import SmaCross

# -- metrics and backtests ----------------------------------------------------------------------------------------


def test_max_drawdown_and_sharpe():
    eq = pd.Series([100.0, 120, 90, 130, 117])
    assert max_drawdown(eq) == pytest.approx(0.25)
    assert sharpe(pd.Series([100.0] * 10), 365) == 0


def test_summary_counts_wins_and_profit_factor():
    trades = [{"pnl": 30, "return_pct": 3, "fees": 1}, {"pnl": -10, "return_pct": -1, "fees": 1}]
    m = summarize(pd.Series([100.0, 120.0]), trades, bars_per_year=2)
    assert m["win_rate"] == 0.5 and m["profit_factor"] == 3 and m["total_return"] == pytest.approx(0.2)


def test_buy_and_hold_pays_one_fee_and_slippage():
    df = candles(flat(2) + [(100, 121, 100, 120)])
    risk = RiskConfig(fee_rate=0.001, slippage_bps=10)
    bench = buy_and_hold(df, 1000, risk)
    assert bench.iloc[-1] == pytest.approx(1000 / (100.1 * 1.001) * 120)


def test_test_period_only_starts_trading_at_the_split():
    df = btc()
    result = run_backtest(df, SmaCross(20, 100), start=4000)
    assert len(result.equity) == len(df) - 4000
    assert all(pd.Timestamp(t["entry_time"]) >= df["time"].iloc[4000] for t in result.trades)


def test_optimize_chooses_parameters_without_seeing_the_test_period():
    df = btc()
    split = int(len(df) * 0.7)
    changed = df.copy()
    changed.loc[split:, ["open", "high", "low", "close"]] *= 0.5  # crash the test period
    a, b = optimize(df, "sma", top=3), optimize(changed, "sma", top=3)
    assert [r["params"] for r in a] == [r["params"] for r in b]
    assert a[0]["test"] != b[0]["test"]


# -- paper trading ------------------------------------------------------------------------------------------------


class FakeMarket:
    """Serves the real BTC candles as if time were `now`."""

    def __init__(self):
        self.df = btc()
        self.calls = 0

    def fetch(self, symbol, interval, start, *, now):
        self.calls += 1
        t = now()
        return self.df[(self.df["time"] >= start) & (self.df["time"] + pd.Timedelta("4h") <= t)].reset_index(drop=True)


def test_paper_trading_starts_flat_then_processes_only_new_candles(tmp_path):
    market, state_file = FakeMarket(), tmp_path / "state.json"
    clock = [datetime(2025, 6, 1, tzinfo=UTC)]
    args = dict(symbol="BTCUSDT", interval="4h", strategy=SmaCross(5, 20), risk=RiskConfig(), state_path=state_file)

    first = paper_step(**args, fetch=market.fetch, now=lambda: clock[0])
    assert first.new_bars == 0 and first.new_trades == [] and first.equity == 10_000
    assert json.loads(state_file.read_text())["cash"] == 10_000

    clock[0] += timedelta(hours=4)
    second = paper_step(**args, fetch=market.fetch, now=lambda: clock[0])
    assert second.new_bars == 1

    again = paper_step(**args, fetch=market.fetch, now=lambda: clock[0])
    assert again.new_bars == 0  # the same candle is never processed twice

    clock[0] += timedelta(days=60)
    later = paper_step(**args, fetch=market.fetch, now=lambda: clock[0])
    assert later.new_bars == 360
    saved = json.loads(state_file.read_text())
    assert len(saved["trades"]) >= 1
    assert not list(tmp_path.glob(".state-*")), "temporary files are cleaned up"


def test_seconds_until_next_close():
    now = datetime(2026, 1, 1, 3, 59, 0, tzinfo=UTC)
    assert seconds_until_next_close("4h", now, buffer=0) == 60
    assert seconds_until_next_close("1h", now, buffer=5) == 65


# -- command line -------------------------------------------------------------------------------------------------


def test_cli_backtest(capsys):
    assert (
        main(["backtest", "--data", str(DATA / "BTCUSDT-4h.csv"), "--strategy", "breakout", "--param", "entry=30"]) == 0
    )
    out = capsys.readouterr().out
    assert "breakout(entry=30, exit=20)" in out and "buy and hold" in out


def test_cli_reports_bad_input_without_a_traceback(capsys, tmp_path):
    assert main(["backtest", "--data", str(tmp_path / "missing.csv")]) == 2
    assert "error: file not found" in capsys.readouterr().err


def test_cli_report_writes_html(tmp_path, capsys):
    out = tmp_path / "site" / "index.html"
    assert main(["report", "--data", str(DATA / "BTCUSDT-4h.csv"), "--out", str(out)]) == 0
    page = out.read_text()
    assert "<svg" in page and "Buy and hold" in page and "never places real orders" in page
