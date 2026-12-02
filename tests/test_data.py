from datetime import UTC, datetime

import pandas as pd
import pytest
from helpers import btc, candles, flat

from kestrel.data import DataError, bars_per_year, fetch_klines, load_csv, save_csv, validate


def test_validate_sorts_by_time():
    df = candles(flat(3)).iloc[::-1]
    assert validate(df)["time"].is_monotonic_increasing


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda df: df.drop(columns="close"), "missing columns: close"),
        (lambda df: pd.concat([df, df.iloc[[0]]]), "duplicate candle"),
        (lambda df: df.assign(high=df["low"] - 1), "impossible candle"),
        (lambda df: df.assign(low=-1.0), "prices must be positive"),
        (lambda df: df.assign(close="abc"), "must be numbers"),
    ],
)
def test_validate_rejects_bad_candles(change, message):
    with pytest.raises(DataError, match=message):
        validate(change(candles(flat(3))))


def test_csv_round_trip(tmp_path):
    df = candles(flat(5))
    save_csv(df, tmp_path / "x.csv")
    pd.testing.assert_frame_equal(load_csv(tmp_path / "x.csv"), validate(df))


def test_missing_file_is_a_clear_error(tmp_path):
    with pytest.raises(DataError, match="file not found"):
        load_csv(tmp_path / "nope.csv")


def kline(open_ms: int, step_ms: int, price: float = 100.0) -> list:
    return [open_ms, str(price), str(price + 1), str(price - 1), str(price), "5", open_ms + step_ms - 1]


def test_fetch_pages_through_results_and_drops_the_open_candle():
    hour = 3_600_000
    t0 = int(datetime(2026, 1, 1, tzinfo=UTC).timestamp() * 1000)
    now = datetime(2026, 1, 1, 5, 30, tzinfo=UTC)  # candle 05:00 is still open
    pages = [[kline(t0 + i * hour, hour) for i in range(3)], [kline(t0 + i * hour, hour) for i in range(3, 6)], []]
    urls = []

    def fake_get(url):
        urls.append(url)
        return pages[len(urls) - 1]

    df = fetch_klines("btcusdt", "1h", datetime(2026, 1, 1, tzinfo=UTC), get_json=fake_get, now=lambda: now, pause=0)
    assert len(df) == 5
    assert df["time"].iloc[-1] == pd.Timestamp("2026-01-01 04:00", tz="UTC")
    assert "symbol=BTCUSDT" in urls[0]
    assert f"startTime={t0 + 3 * hour}" in urls[1]


def test_fetch_rejects_unknown_interval():
    with pytest.raises(DataError, match="interval"):
        fetch_klines("BTCUSDT", "7m", datetime(2026, 1, 1, tzinfo=UTC), get_json=lambda u: [])


def test_bars_per_year():
    assert bars_per_year(candles(flat(10), freq="1h")) == pytest.approx(8760)
    assert bars_per_year(candles(flat(10), freq="4h")) == pytest.approx(2190)


def test_bundled_data_is_clean():
    df = btc()
    assert len(df) > 6000
    assert df["time"].diff().dropna().eq(pd.Timedelta("4h")).mean() > 0.99
