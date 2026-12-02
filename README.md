# Kestrel

A **Python trading bot** for crypto: backtest strategies on real market data, check them on data they were not tuned
on, and paper trade them on live candles. It includes position sizing, stop losses, fees, slippage and a drawdown
kill switch.

**Live backtest report:** https://mmariagevorgyann.github.io/kestrel/ (rebuilt by CI on every push)

[![CI](https://github.com/mmariagevorgyann/kestrel/actions/workflows/ci.yml/badge.svg)](https://github.com/mmariagevorgyann/kestrel/actions/workflows/ci.yml)

![Backtest report: equity of three strategies vs buy and hold on BTCUSDT](docs/report.png)

**Research and paper trading only.** Kestrel never places real orders and holds no exchange API keys. Market data comes
from Binance's public data API. Past results do not predict future returns, and nothing here is financial advice.

## What it does

- **Three strategies:** moving-average crossover (trend), RSI mean reversion, and Donchian channel breakout.
  Adding one means writing a single `signals()` method.
- **Realistic backtests:** orders fill at the *next* bar's open, every fill pays a fee and slippage, a stop loss that
  the price gaps through fills at the open (not at the stop), and if a stop and a take profit are both inside one
  candle, the stop is assumed to come first.
- **Risk management:** each trade risks a fixed share of equity (1% by default) with an ATR-based stop, positions never
  exceed the cash available, and a kill switch stops all trading after a 25% fall from the equity peak.
- **Parameter search that checks for overfitting:** parameters are picked on the first 70% of the data and then run
  once on the last 30%, so the report shows which "best" settings held up on data they never saw.
- **Paper trading:** runs the same engine on live candles with simulated money. State is saved to a JSON file after
  every run (written atomically), so the bot can be stopped, restarted or run from cron without losing or repeating
  a trade.
- **Report:** a self-contained HTML page with equity and drawdown charts, metrics against buy and hold, and the trade
  list. CI builds it from the bundled data and publishes it to GitHub Pages.

## Results on the bundled data

BTCUSDT and ETHUSDT, 4-hour candles, Dec 2023 to Nov 2026, $10,000 start, 1% risk per trade, 0.10% fee and 0.05%
slippage per fill:

| Strategy | BTC return | BTC max drawdown | ETH return |
|---|---:|---:|---:|
| SMA crossover (20/100) | +40.4% | −11.9% | +19.5% |
| RSI reversion (14, 30/55) | −8.6% | −11.0% | −14.0% |
| Breakout (55/20) | +20.6% | −14.7% | +27.0% |
| Buy and hold | +55.9% | −54.8% | −20.5% |

On BTC the trend strategies made less than holding, with a fraction of the drawdown; on ETH, where holding lost
money, both made a profit. RSI mean reversion lost money after costs on both. The report has the full numbers, including the out-of-sample check.

## How it's built

```
kestrel/
├── data.py        load and validate candles; download them from Binance public market data (no key)
├── indicators.py  SMA, EMA, RSI and ATR (Wilder smoothing), Donchian channels
├── strategies.py  SmaCross, RsiReversion, DonchianBreakout
├── risk.py        RiskConfig and position sizing
├── engine.py      the bar-by-bar engine shared by backtests and paper trading
├── backtest.py    backtests, buy-and-hold benchmark, train/test parameter search
├── metrics.py     return, CAGR, Sharpe, max drawdown, win rate, profit factor
├── paper.py       paper trading with saved state
├── report.py      HTML report with inline SVG charts
└── cli.py         command line
tests/             48 pytest tests
data/              3 years of BTCUSDT and ETHUSDT 4h candles
```

**One engine for backtests and paper trading.** Both feed candles through `Engine.step`, so the paper bot behaves
exactly as tested. A test runs a backtest in one go, and again in pieces with the state saved and reloaded between
them, and checks that the trades are identical.

**No look-ahead.** A test computes each strategy's signals on the first *n* candles and on all candles and checks that
the first *n* signals are the same, so no strategy can use a price it has not seen yet.

Python 3.12, pandas and numpy. Linted and formatted with ruff.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest

# Backtest one strategy (add --trades to list them, --param to change settings)
python -m kestrel backtest --data data/BTCUSDT-4h.csv --strategy breakout --param entry=40

# Search parameters on 70% of the data and check them on the rest
python -m kestrel optimize --data data/ETHUSDT-4h.csv --strategy sma

# Download fresh candles
python -m kestrel download --symbol SOLUSDT --interval 1h --start 2025-01-01 --out data/SOLUSDT-1h.csv

# Paper trade on live candles (simulated money). --once processes new candles and exits, for cron
python -m kestrel paper --symbol BTCUSDT --interval 1h --strategy sma --state paper-state.json

# Build the HTML report
python -m kestrel report --data data/BTCUSDT-4h.csv data/ETHUSDT-4h.csv --out site/index.html
```

Risk settings are flags on every command: `--risk 0.01 --stop-atr 2 --take-profit-atr 4 --max-drawdown 0.25
--fee 0.001 --slippage-bps 5`.

## License

MIT
