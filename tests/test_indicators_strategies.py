import math

import pandas as pd
import pytest
from helpers import btc, candles

from kestrel.indicators import atr, donchian, rsi, sma
from kestrel.strategies import STRATEGIES, DonchianBreakout, RsiReversion, SmaCross, make_strategy


def test_sma():
    out = sma(pd.Series([1.0, 2, 3, 4, 5]), 3)
    assert out.isna().tolist() == [True, True, False, False, False]
    assert out.iloc[2:].tolist() == [2, 3, 4]


def test_rsi_extremes_and_wilder_smoothing():
    up = pd.Series(range(1, 30), dtype=float)
    assert rsi(up, 14).dropna().eq(100).all()
    flat_line = pd.Series([5.0] * 30)
    assert rsi(flat_line, 14).dropna().eq(50).all()
    # 14 changes of +1 then one of -2: avg gain 13/14, avg loss 2/14 after smoothing
    prices = pd.Series([float(i) for i in range(15)] + [12.0])
    value = rsi(prices, 14).iloc[-1]
    gain, loss = 1 * 13 / 14, 2 / 14
    assert value == pytest.approx(100 - 100 / (1 + gain / loss))


def test_atr_uses_gaps_from_the_previous_close():
    df = candles([(100, 101, 99, 100), (110, 111, 109, 110), (110, 111, 109, 110)])
    out = atr(df, 2)
    assert math.isnan(out.iloc[0])
    assert out.iloc[1] == pytest.approx((2 + 11) / 2)  # second bar gapped up: true range 111 - 100
    assert out.iloc[2] == pytest.approx((6.5 * 1 + 2) / 2)


def test_donchian_excludes_the_current_bar():
    df = candles([(1, 2, 1, 1), (1, 3, 1, 1), (1, 9, 1, 1)])
    upper, _ = donchian(df, 2)
    assert upper.iloc[2] == 3


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_no_strategy_looks_into_the_future(name):
    """A signal computed with only the candles up to bar t must equal the one computed with all candles."""
    df = btc().iloc[:1500]
    strategy = make_strategy(name)
    full = strategy.signals(df)
    for cut in (300, 700, 1100, 1499):
        partial = strategy.signals(df.iloc[:cut])
        assert partial.tolist() == full.iloc[:cut].tolist(), f"{name} changed past signals at cut {cut}"


def test_sma_cross_holds_while_fast_is_above_slow():
    closes = [10.0] * 5 + [20.0] * 5 + [5.0] * 6
    df = candles([(c, c, c, c) for c in closes])
    sig = SmaCross(fast=2, slow=4).signals(df).tolist()
    assert sig[:5] == [0] * 5
    assert sig[5] == 1  # fast average jumps above slow
    assert sig[-1] == 0


def test_rsi_reversion_buys_oversold_and_sells_recovery():
    closes = [100 - i for i in range(20)] + [80 + 2 * i for i in range(20)]
    df = candles([(c, c, c, c) for c in closes])
    sig = RsiReversion(period=5, buy_below=30, sell_above=60).signals(df).tolist()
    first_buy, first_sell = sig.index(1), sig.index(0, sig.index(1))
    assert 5 <= first_buy < 20 < first_sell


def test_breakout_enters_above_the_channel_and_exits_below():
    closes = [100.0] * 10 + [110.0] * 3 + [90.0] * 3
    df = candles([(c, c + 0.5, c - 0.5, c) for c in closes])
    sig = DonchianBreakout(entry=5, exit=3).signals(df).tolist()
    assert sig[10] == 1 and sig[9] == 0
    assert sig[-1] == 0


@pytest.mark.parametrize(
    ("name", "params"),
    [("sma", {"fast": 50, "slow": 20}), ("rsi", {"buy_below": 60, "sell_above": 40}), ("breakout", {"entry": 1})],
)
def test_invalid_parameters_are_rejected(name, params):
    with pytest.raises(ValueError):
        make_strategy(name, **params)


def test_unknown_strategy():
    with pytest.raises(ValueError, match="unknown strategy"):
        make_strategy("magic")
