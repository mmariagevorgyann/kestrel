"""Command line: python -m kestrel <command> --help"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from .backtest import optimize, run_backtest
from .data import INTERVALS, DataError, fetch_klines, load_csv, save_csv
from .paper import paper_step, seconds_until_next_close
from .report import MarketSection, render
from .risk import RiskConfig
from .strategies import STRATEGIES, make_strategy

DEFAULT_STRATEGIES = {
    "sma": {"fast": 20, "slow": 100},
    "rsi": {"period": 14, "buy_below": 30, "sell_above": 55},
    "breakout": {"entry": 55, "exit": 20},
}


def _risk(args) -> RiskConfig:
    return RiskConfig(
        risk_per_trade=args.risk,
        stop_atr=args.stop_atr,
        take_profit_atr=args.take_profit_atr,
        max_drawdown=args.max_drawdown,
        fee_rate=args.fee,
        slippage_bps=args.slippage_bps,
    )


def _strategy(args):
    params = dict(DEFAULT_STRATEGIES[args.strategy])
    for item in args.param or []:
        key, _, value = item.partition("=")
        params[key] = float(value) if "." in value else int(value)
    return make_strategy(args.strategy, **params)


def _print_metrics(title: str, m: dict) -> None:
    print(f"\n{title}")
    print(f"  return        {m['total_return'] * 100:+8.2f}%   per year {m['cagr'] * 100:+.2f}%")
    print(f"  sharpe        {m['sharpe']:8.2f}    max drawdown {-m['max_drawdown'] * 100:.2f}%")
    if m["trades"]:
        print(f"  trades        {m['trades']:8d}    win rate {m['win_rate'] * 100:.0f}%", end="")
        print(f"   profit factor {m['profit_factor']:.2f}")
        print(f"  fees paid     {m['fees']:8.2f}    time in market {m['exposure'] * 100:.0f}%")
    print(f"  final equity  {m['final_equity']:,.2f}")


def cmd_download(args) -> None:
    start = datetime.fromisoformat(args.start).replace(tzinfo=UTC)
    end = datetime.fromisoformat(args.end).replace(tzinfo=UTC) if args.end else None
    df = fetch_klines(args.symbol, args.interval, start, end)
    save_csv(df, args.out)
    print(f"saved {len(df):,} candles to {args.out} ({df['time'].iloc[0]:%Y-%m-%d} to {df['time'].iloc[-1]:%Y-%m-%d})")


def cmd_backtest(args) -> None:
    df = load_csv(args.data)
    strategy = _strategy(args)
    result = run_backtest(df, strategy, _risk(args), cash=args.cash)
    _print_metrics(result.strategy, result.metrics)
    _print_metrics("buy and hold", result.benchmark_metrics)
    if args.trades:
        print()
        for t in result.trades:
            print(f"  {t['entry_time'][:16]} -> {t['exit_time'][:16]}  {t['return_pct']:+7.2f}%  {t['reason']}")


def cmd_optimize(args) -> None:
    df = load_csv(args.data)
    rows = optimize(df, args.strategy, _risk(args), train_share=args.train)
    if not rows:
        print("no parameter set made enough trades")
        return
    print(f"{'params':<40} {'train ret':>10} {'train sh':>9} {'test ret':>10} {'test sh':>8}")
    for r in rows:
        params = ", ".join(f"{k}={v}" for k, v in r["params"].items())
        tr, te = r["train"], r["test"]
        print(
            f"{params:<40} {tr['total_return'] * 100:+9.1f}% {tr['sharpe']:9.2f} "
            f"{te['total_return'] * 100:+9.1f}% {te['sharpe']:8.2f}"
        )


def cmd_paper(args) -> None:
    strategy, risk, state = _strategy(args), _risk(args), Path(args.state)
    print(f"paper trading {args.symbol} {args.interval} with {strategy.label()} (simulated money, no real orders)")
    while True:
        report = paper_step(args.symbol, args.interval, strategy, risk, state, cash=args.cash)
        for t in report.new_trades:
            print(f"  trade closed: {t['return_pct']:+.2f}% ({t['reason']})")
        status = f"holding {report.position_qty:.6f}" if report.position_qty else "in cash"
        print(f"[{report.last_time}] {report.new_bars} new bar(s), equity {report.equity:,.2f}, {status}")
        if report.halted:
            print("kill switch is on: the drawdown limit was reached, so the bot no longer opens trades")
        if args.once:
            return
        time.sleep(seconds_until_next_close(args.interval, datetime.now(UTC)))


def cmd_report(args) -> None:
    risk = _risk(args)
    sections = []
    for path in args.data:
        df = load_csv(path)
        symbol, _, interval = Path(path).stem.partition("-")
        results = [run_backtest(df, make_strategy(n, **p), risk, cash=args.cash) for n, p in DEFAULT_STRATEGIES.items()]
        opt = {n: optimize(df, n, risk, top=1) for n in DEFAULT_STRATEGIES}
        sections.append(MarketSection(symbol, interval or "?", results, opt))
    generated = datetime.now(UTC).strftime("%d %b %Y %H:%M UTC")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(sections, risk, generated, args.repo_url))
    summary = {s.symbol: {r.strategy: round(r.metrics["total_return"] * 100, 2) for r in s.results} for s in sections}
    print(f"wrote {out}")
    print(json.dumps(summary, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kestrel", description="Backtest and paper trade crypto strategies.")
    sub = p.add_subparsers(dest="command", required=True)

    def risk_args(sp):
        sp.add_argument("--cash", type=float, default=10_000)
        sp.add_argument("--risk", type=float, default=0.01, help="share of equity risked per trade")
        sp.add_argument("--stop-atr", type=float, default=2.0)
        sp.add_argument("--take-profit-atr", type=float, default=None)
        sp.add_argument("--max-drawdown", type=float, default=0.25)
        sp.add_argument("--fee", type=float, default=0.001)
        sp.add_argument("--slippage-bps", type=float, default=5)

    def strategy_args(sp):
        sp.add_argument("--strategy", choices=STRATEGIES, default="sma")
        sp.add_argument("--param", action="append", metavar="KEY=VALUE", help="override a strategy parameter")

    d = sub.add_parser("download", help="download candles from Binance public market data")
    d.add_argument("--symbol", default="BTCUSDT")
    d.add_argument("--interval", choices=INTERVALS, default="4h")
    d.add_argument("--start", required=True, help="YYYY-MM-DD")
    d.add_argument("--end")
    d.add_argument("--out", required=True)
    d.set_defaults(func=cmd_download)

    b = sub.add_parser("backtest", help="backtest one strategy on a CSV of candles")
    b.add_argument("--data", required=True)
    b.add_argument("--trades", action="store_true", help="list every trade")
    strategy_args(b)
    risk_args(b)
    b.set_defaults(func=cmd_backtest)

    o = sub.add_parser("optimize", help="search parameters on training data and check them on unseen data")
    o.add_argument("--data", required=True)
    o.add_argument("--train", type=float, default=0.7)
    o.add_argument("--strategy", choices=STRATEGIES, default="sma")
    risk_args(o)
    o.set_defaults(func=cmd_optimize)

    pp = sub.add_parser("paper", help="paper trade on live candles (simulated money)")
    pp.add_argument("--symbol", default="BTCUSDT")
    pp.add_argument("--interval", choices=INTERVALS, default="1h")
    pp.add_argument("--state", default="paper-state.json")
    pp.add_argument("--once", action="store_true", help="process new candles once and exit (for cron)")
    strategy_args(pp)
    risk_args(pp)
    pp.set_defaults(func=cmd_paper)

    r = sub.add_parser("report", help="write the HTML report for one or more CSV files")
    r.add_argument("--data", nargs="+", required=True)
    r.add_argument("--out", default="site/index.html")
    r.add_argument("--repo-url", default="")
    risk_args(r)
    r.set_defaults(func=cmd_report)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except (DataError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    return 0
