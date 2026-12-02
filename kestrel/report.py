"""A self-contained HTML report (inline SVG charts, no JavaScript or CDN), used for the GitHub Pages demo."""

from __future__ import annotations

import html
import math
from dataclasses import dataclass

import pandas as pd

from .backtest import BacktestResult
from .risk import RiskConfig

COLORS = ["#2f7de1", "#e0712c", "#1f9e6e", "#8a5cd6"]
BENCH_COLOR = "#8b93a1"


@dataclass
class MarketSection:
    symbol: str
    interval: str
    results: list[BacktestResult]
    optimization: dict[str, list[dict]]


def pct(x: float | None, digits: int = 1) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x * 100:+.{digits}f}%"


def num(x: float, digits: int = 2) -> str:
    if math.isinf(x):
        return "∞"
    return f"{x:.{digits}f}"


def money(x: float) -> str:
    return f"${x:,.0f}"


def _downsample(series: pd.Series, points: int = 400) -> pd.Series:
    if len(series) <= points:
        return series
    step = math.ceil(len(series) / points)
    picked = series.iloc[::step]
    if picked.index[-1] != series.index[-1]:
        picked = pd.concat([picked, series.iloc[-1:]])
    return picked


def line_chart(lines: list[tuple[str, pd.Series, str]], width: int = 760, height: int = 260, fmt=money) -> str:
    """Lines share one x axis (time) and one y axis. Returns an SVG string."""
    pad_l, pad_r, pad_t, pad_b = 64, 12, 12, 28
    lines = [(name, _downsample(s), color) for name, s, color in lines]
    t0 = min(s.index[0] for _, s, _ in lines).timestamp()
    t1 = max(s.index[-1] for _, s, _ in lines).timestamp()
    lo = min(float(s.min()) for _, s, _ in lines)
    hi = max(float(s.max()) for _, s, _ in lines)
    if hi == lo:
        hi, lo = hi + 1, lo - 1
    span_t = max(t1 - t0, 1)

    def x(t) -> float:
        return pad_l + (t.timestamp() - t0) / span_t * (width - pad_l - pad_r)

    def y(v) -> float:
        return pad_t + (hi - v) / (hi - lo) * (height - pad_t - pad_b)

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" class="chart">']
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        yy = y(v)
        parts.append(f'<line x1="{pad_l}" x2="{width - pad_r}" y1="{yy:.1f}" y2="{yy:.1f}" class="grid"/>')
        parts.append(
            f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" class="axis">{html.escape(fmt(v))}</text>'
        )
    for k in range(5):
        t = pd.Timestamp(t0 + span_t * k / 4, unit="s", tz="UTC")
        anchor = "start" if k == 0 else "end" if k == 4 else "middle"
        parts.append(f'<text x="{x(t):.1f}" y="{height - 8}" text-anchor="{anchor}" class="axis">{t:%b %Y}</text>')
    for name, s, color in lines:
        pts = " ".join(f"{x(t):.1f},{y(v):.1f}" for t, v in s.items())
        dash = ' stroke-dasharray="5 4"' if color == BENCH_COLOR else ""
        parts.append(
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.8"{dash}>'
            f"<title>{html.escape(name)}</title></polyline>"
        )
    parts.append("</svg>")
    return "".join(parts)


def _legend(items: list[tuple[str, str]]) -> str:
    spans = "".join(
        f'<span><i style="background:{c}{";opacity:.8" if c == BENCH_COLOR else ""}"></i>{html.escape(n)}</span>'
        for n, c in items
    )
    return f'<div class="legend">{spans}</div>'


def _metrics_table(section: MarketSection) -> str:
    rows = []
    best = max(section.results, key=lambda r: r.metrics["sharpe"])
    for r, color in zip(section.results, COLORS, strict=False):
        m = r.metrics
        cls = ' class="best"' if r is best else ""
        rows.append(
            f'<tr{cls}><th><i style="background:{color}"></i>{html.escape(r.strategy)}</th>'
            f"<td>{pct(m['total_return'])}</td><td>{pct(m['cagr'])}</td><td>{num(m['sharpe'])}</td>"
            f"<td>{pct(-m['max_drawdown'])}</td><td>{m['trades']}</td><td>{pct(m['win_rate'], 0).lstrip('+')}</td>"
            f"<td>{num(m['profit_factor'])}</td><td>{pct(m['exposure'], 0).lstrip('+')}</td><td>{money(m['fees'])}</td></tr>"
        )
    b = section.results[0].benchmark_metrics
    rows.append(
        f'<tr class="bench"><th><i style="background:{BENCH_COLOR}"></i>Buy and hold</th>'
        f"<td>{pct(b['total_return'])}</td><td>{pct(b['cagr'])}</td><td>{num(b['sharpe'])}</td>"
        f"<td>{pct(-b['max_drawdown'])}</td><td>1</td><td>–</td><td>–</td><td>100%</td><td>–</td></tr>"
    )
    head = (
        "<tr><th>Strategy</th><th>Return</th><th>Per year</th><th>Sharpe</th><th>Max drawdown</th>"
        "<th>Trades</th><th>Win rate</th><th>Profit factor</th><th>Time in market</th><th>Fees</th></tr>"
    )
    return (
        f'<div class="scroll"><table class="metrics"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table></div>'
    )


def _trades_table(result: BacktestResult, limit: int = 12) -> str:
    rows = []
    for t in result.trades[-limit:][::-1]:
        cls = "win" if t["pnl"] > 0 else "loss"
        rows.append(
            f"<tr><td>{pd.Timestamp(t['entry_time']):%d %b %Y %H:%M}</td><td>{pd.Timestamp(t['exit_time']):%d %b %Y %H:%M}</td>"
            f"<td>{t['entry_price']:,.2f}</td><td>{t['exit_price']:,.2f}</td>"
            f'<td class="{cls}">{t["return_pct"]:+.2f}%</td><td class="{cls}">{t["pnl"]:+,.2f}</td>'
            f"<td>{html.escape(t['reason'].replace('_', ' '))}</td></tr>"
        )
    head = "<tr><th>Bought</th><th>Sold</th><th>Buy price</th><th>Sell price</th><th>Return</th><th>P&amp;L ($)</th><th>Exit</th></tr>"
    return (
        f'<div class="scroll"><table class="trades"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table></div>'
    )


def _optimization_table(optimization: dict[str, list[dict]]) -> str:
    rows = []
    for name, results in optimization.items():
        if not results:
            continue
        r = results[0]
        params = ", ".join(f"{k}={v}" for k, v in r["params"].items())
        tr, te = r["train"], r["test"]
        verdict = "held up" if te["sharpe"] > 0.5 and te["total_return"] > 0 else "did not hold up"
        cls = "win" if verdict == "held up" else "loss"
        rows.append(
            f"<tr><th>{html.escape(name)}({html.escape(params)})</th>"
            f"<td>{pct(tr['total_return'])}</td><td>{num(tr['sharpe'])}</td>"
            f"<td>{pct(te['total_return'])}</td><td>{num(te['sharpe'])}</td><td>{te['trades']}</td>"
            f'<td class="{cls}">{verdict}</td></tr>'
        )
    head = (
        "<tr><th>Best on training data</th><th>Train return</th><th>Train Sharpe</th>"
        "<th>Test return</th><th>Test Sharpe</th><th>Test trades</th><th>Out of sample</th></tr>"
    )
    return (
        f'<div class="scroll"><table class="metrics"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table></div>'
    )


def _section(section: MarketSection) -> str:
    first = section.results[0]
    start, end = first.equity.index[0], first.equity.index[-1]
    lines = [(r.strategy, r.equity, c) for r, c in zip(section.results, COLORS, strict=False)]
    lines.append(("Buy and hold", first.benchmark, BENCH_COLOR))
    best = max(section.results, key=lambda r: r.metrics["sharpe"])
    drawdown = best.equity / best.equity.cummax() - 1
    bench_dd = first.benchmark / first.benchmark.cummax() - 1
    return f"""
<section>
  <h2>{html.escape(section.symbol)} · {html.escape(section.interval)} candles</h2>
  <p class="sub">{start:%d %b %Y} to {end:%d %b %Y} · {len(first.equity):,} bars · starting balance {money(first.equity.iloc[0])}</p>
  <h3>Equity</h3>
  {_legend([(n, c) for n, _, c in lines])}
  {line_chart(lines)}
  {_metrics_table(section)}
  <h3>Drawdown: {html.escape(best.strategy)} vs buy and hold</h3>
  {_legend([(best.strategy, COLORS[section.results.index(best)]), ("Buy and hold", BENCH_COLOR)])}
  {line_chart([(best.strategy, drawdown, COLORS[section.results.index(best)]), ("Buy and hold", bench_dd, BENCH_COLOR)], height=180, fmt=lambda v: f"{v * 100:.0f}%")}
  <h3>Parameter search, checked on unseen data</h3>
  <p class="note">Parameters were chosen on the first 70% of the candles only, then run once on the last 30%.
  A strategy that looks great in training but fails in the test period is overfitted.</p>
  {_optimization_table(section.optimization)}
  <h3>Latest trades: {html.escape(best.strategy)}</h3>
  {_trades_table(best)}
</section>"""


CSS = """
:root{--bg:#f6f7f9;--card:#fff;--ink:#16191f;--muted:#5d6573;--line:#e3e6eb;--win:#14834f;--loss:#c23b3b}
@media (prefers-color-scheme:dark){:root{--bg:#0f1216;--card:#171b21;--ink:#e8ebf0;--muted:#9aa3b0;--line:#2a3039;--win:#3cc488;--loss:#f07272}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:860px;margin:0 auto;padding:40px 20px 64px}
header h1{font-size:30px;margin:0 0 6px;letter-spacing:-.02em}header p{margin:0;color:var(--muted);max-width:640px}
.badges{display:flex;flex-wrap:wrap;gap:8px;margin:16px 0 0}.badges span{border:1px solid var(--line);border-radius:999px;padding:3px 10px;font-size:13px;color:var(--muted);background:var(--card)}
.warn{margin:22px 0 0;padding:12px 14px;border-radius:10px;border:1px solid var(--line);background:var(--card);font-size:14px;color:var(--muted)}
section{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:22px;margin:24px 0}
h2{margin:0;font-size:21px}h3{font-size:15px;margin:26px 0 8px}.sub,.note{color:var(--muted);margin:4px 0 0;font-size:14px}.note{margin:0 0 10px}
.chart{width:100%;height:auto;display:block}.chart .grid{stroke:var(--line);stroke-width:1}.chart .axis{fill:var(--muted);font-size:11px}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:13px;color:var(--muted);margin:0 0 4px}
i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:0}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px;margin-top:10px;font-variant-numeric:tabular-nums}
th,td{padding:7px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}th:first-child,thead th:first-child{text-align:left}
thead th{color:var(--muted);font-weight:600}tbody th{font-weight:500}tr.best{background:color-mix(in srgb,#2f7de1 8%,transparent)}tr.bench{color:var(--muted)}
.trades td:first-child,.trades td:nth-child(2),.trades th:nth-child(2){text-align:left}.win{color:var(--win)}.loss{color:var(--loss)}
.settings{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:8px 18px;font-size:14px;margin:10px 0 0}
.settings div{display:flex;justify-content:space-between;border-bottom:1px solid var(--line);padding:4px 0}.settings span{color:var(--muted)}
footer{color:var(--muted);font-size:13px;text-align:center}a{color:#2f7de1}
"""


def render(sections: list[MarketSection], risk: RiskConfig, generated: str, repo_url: str = "") -> str:
    settings = {
        "Risk per trade": f"{risk.risk_per_trade:.1%}",
        "Stop loss": f"{risk.stop_atr:g} × ATR({risk.atr_period})",
        "Take profit": f"{risk.take_profit_atr:g} × ATR" if risk.take_profit_atr else "none (exit on signal)",
        "Max position": f"{risk.max_position:.0%} of equity",
        "Kill switch": f"stop at −{risk.max_drawdown:.0%} from peak",
        "Fees": f"{risk.fee_rate:.2%} per fill",
        "Slippage": f"{risk.slippage_bps:g} bps per fill",
        "Orders": "next bar's open",
    }
    grid = "".join(f"<div><span>{html.escape(k)}</span><b>{html.escape(v)}</b></div>" for k, v in settings.items())
    link = f' · <a href="{html.escape(repo_url)}">Source code</a>' if repo_url else ""
    body = "".join(_section(s) for s in sections)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kestrel: trading bot backtest report</title>
<meta name="description" content="Backtest report for Kestrel, a Python trading bot with risk management and paper trading.">
<style>{CSS}</style></head><body><main>
<header>
  <h1>Kestrel backtest report</h1>
  <p>A Python trading bot: three strategies tested on real Binance spot candles with fees, slippage, stop losses,
  position sizing and a drawdown kill switch. Every number on this page is produced by the bot's own code in CI.</p>
  <div class="badges"><span>Python</span><span>pandas</span><span>Backtesting</span><span>Paper trading</span><span>pytest</span></div>
  <p class="warn">Research and paper trading only. The bot never places real orders and holds no exchange keys.
  Past results do not predict future returns, and nothing here is financial advice.</p>
</header>
<section><h2>Risk settings</h2><div class="settings">{grid}</div></section>
{body}
<footer>Generated {html.escape(generated)}{link}</footer>
</main></body></html>"""
