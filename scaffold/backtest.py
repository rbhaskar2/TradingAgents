"""Deterministic, read-only backtesting framework — Phase 3.

Two modes are supported:

  * **Event-study** — given a list of historical signals
    ``[{"date": "...", "ticker": "...", "direction": "buy" | "sell"}, ...]``
    and a price series ``{date: close}``, compute the average
    forward return at horizons 1/5/20 trading rows after each
    signal. We use *trading rows*, not calendar days, so the test is
    deterministic against whatever closes were supplied (we don't
    fabricate weekends).

  * **Strategy stub** — given a price series and a rule callable
    ``rule(prices_so_far) -> +1 | -1 | 0``, run a single-asset,
    no-leverage, no-cost simulation that turns ``rule`` outputs into a
    held position and report a simple equity curve and summary stats.
    Transaction-cost adjustment is applied per-fill if a TCAConfig is
    supplied.

We never invent historical signals. If the caller doesn't pass
historical signals or a price series, the report is returned with
``status="not_applicable"`` (or ``"insufficient_data"``) and zero
fabricated stats.

All output dicts include:
  * ``schema_version``   — frozen at ``BACKTEST_SCHEMA_VERSION``
  * ``assumptions``      — list of explicit modeling assumptions
  * ``benchmark``        — string label for any benchmark used
  * ``start_date`` / ``end_date``
  * ``data_provider``    — short label of the price source

Education / research only — not financial advice.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from typing import Any, Callable, Sequence

BACKTEST_SCHEMA_VERSION = "backtest/v1"

STATUS_OK = "ok"
STATUS_NOT_RUN = "not_run"
STATUS_NOT_APPLICABLE = "not_applicable"
STATUS_INSUFFICIENT_DATA = "insufficient_data"

DEFAULT_HORIZONS = (1, 5, 20)

DEFAULT_ASSUMPTIONS = [
    "Forward returns measured in trading rows of the supplied price "
    "series, not calendar days.",
    "No transaction costs are applied to event-study returns.",
    "No survivorship-bias correction; results assume the supplied "
    "tickers were investable at the supplied dates.",
    "Missing or non-positive prices are dropped before computing "
    "returns; affected signals are reported under skipped_signals.",
]


@dataclass
class EventStudyResult:
    """Average forward returns at multiple horizons after a set of signals."""

    schema_version: str = BACKTEST_SCHEMA_VERSION
    status: str = STATUS_NOT_RUN
    horizons: tuple[int, ...] = DEFAULT_HORIZONS
    n_signals: int = 0
    n_used: int = 0
    skipped_signals: int = 0
    mean_returns: dict[int, float | None] = field(default_factory=dict)
    median_returns: dict[int, float | None] = field(default_factory=dict)
    hit_rates: dict[int, float | None] = field(default_factory=dict)
    benchmark: str | None = None
    benchmark_mean_returns: dict[int, float | None] = field(default_factory=dict)
    start_date: str | None = None
    end_date: str | None = None
    data_provider: str = "unknown"
    assumptions: list[str] = field(default_factory=lambda: list(DEFAULT_ASSUMPTIONS))
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["horizons"] = list(self.horizons)
        d["mean_returns"] = {str(k): v for k, v in self.mean_returns.items()}
        d["median_returns"] = {str(k): v for k, v in self.median_returns.items()}
        d["hit_rates"] = {str(k): v for k, v in self.hit_rates.items()}
        d["benchmark_mean_returns"] = {
            str(k): v for k, v in self.benchmark_mean_returns.items()
        }
        d["notes"] = list(self.notes)
        d["assumptions"] = list(self.assumptions)
        return d


@dataclass
class StrategyBacktestResult:
    """Single-asset rule-based backtest summary."""

    schema_version: str = BACKTEST_SCHEMA_VERSION
    status: str = STATUS_NOT_RUN
    n_periods: int = 0
    total_return: float | None = None
    max_drawdown: float | None = None
    sharpe_proxy: float | None = None             # mean / stdev of returns
    n_trades: int = 0
    cost_bps_round_trip: float = 0.0
    benchmark: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    data_provider: str = "unknown"
    assumptions: list[str] = field(default_factory=lambda: list(DEFAULT_ASSUMPTIONS))
    notes: list[str] = field(default_factory=list)
    equity_curve: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["assumptions"] = list(self.assumptions)
        d["notes"] = list(self.notes)
        return d


def not_run_event_study(reason: str = "no historical signals supplied") -> EventStudyResult:
    """Convenience: return a structurally-complete not-run result.

    Used by the trading-decision plan when no historical signals are
    available. We do not fabricate stats.
    """
    return EventStudyResult(
        status=STATUS_NOT_APPLICABLE,
        notes=[reason],
    )


def not_run_strategy() -> StrategyBacktestResult:
    return StrategyBacktestResult(
        status=STATUS_NOT_APPLICABLE,
        notes=["no rule callable or price series supplied"],
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _normalize_date(d: Any) -> str | None:
    """Return an ISO yyyy-mm-dd date string for ``d`` or None."""
    if d is None:
        return None
    if isinstance(d, datetime):
        return d.date().isoformat()
    if isinstance(d, date):
        return d.isoformat()
    s = str(d).strip()
    if not s:
        return None
    # Accept full ISO datetimes; trim to date.
    s = s.replace("T", " ").split(" ")[0]
    try:
        return date.fromisoformat(s).isoformat()
    except ValueError:
        return None


def _sorted_price_series(
    prices: dict[str, float] | dict[date, float] | Sequence[tuple[Any, float]]
) -> list[tuple[str, float]]:
    """Normalize an arbitrary price input into a sorted [(date_str, price)] list.

    Drops non-positive / non-finite prices.
    """
    rows: list[tuple[str, float]] = []
    if isinstance(prices, dict):
        items: Sequence[tuple[Any, float]] = list(prices.items())
    else:
        items = list(prices or [])
    for k, v in items:
        ds = _normalize_date(k)
        if ds is None:
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(f) or f <= 0:
            continue
        rows.append((ds, f))
    rows.sort(key=lambda r: r[0])
    return rows


# ---------------------------------------------------------------------------
# Event-study backtest
# ---------------------------------------------------------------------------


def event_study(
    *,
    signals: list[dict[str, Any]] | None,
    prices: dict[str, float] | None,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    benchmark_label: str | None = None,
    benchmark_prices: dict[str, float] | None = None,
    data_provider: str = "unknown",
) -> EventStudyResult:
    """Average forward returns across ``signals`` at each horizon.

    For ``signal``s:
      * ``date`` (required) — trading date of the signal.
      * ``direction`` — ``"buy"`` (default) or ``"sell"``. Sell signals
        flip the sign of the forward return.

    Returns at horizon ``h`` are computed as ``(P[i+h] - P[i]) / P[i]``
    using the sorted price series (i = position of the signal date).

    We refuse to fabricate. If ``signals`` is empty or ``prices`` has
    fewer than 2 rows we return ``status="not_applicable"`` /
    ``"insufficient_data"`` accordingly.
    """
    if not signals:
        r = not_run_event_study("no historical signals supplied")
        r.data_provider = data_provider
        r.benchmark = benchmark_label
        return r
    series = _sorted_price_series(prices or {})
    if len(series) < 2:
        return EventStudyResult(
            status=STATUS_INSUFFICIENT_DATA,
            n_signals=len(signals),
            n_used=0,
            skipped_signals=len(signals),
            data_provider=data_provider,
            benchmark=benchmark_label,
            notes=["price series has < 2 valid rows"],
        )

    by_date = {d: i for i, (d, _) in enumerate(series)}
    px = [p for _, p in series]
    horizons_t = tuple(int(h) for h in horizons if int(h) > 0)
    if not horizons_t:
        horizons_t = DEFAULT_HORIZONS

    bench_series = _sorted_price_series(benchmark_prices or {})
    bench_by_date = {d: i for i, (d, _) in enumerate(bench_series)}
    bench_px = [p for _, p in bench_series]

    forwards: dict[int, list[float]] = {h: [] for h in horizons_t}
    bench_forwards: dict[int, list[float]] = {h: [] for h in horizons_t}
    used = 0
    skipped = 0
    for sig in signals:
        ds = _normalize_date(sig.get("date"))
        if ds is None or ds not in by_date:
            skipped += 1
            continue
        idx = by_date[ds]
        direction = str(sig.get("direction") or "buy").strip().lower()
        sign = -1.0 if direction in ("sell", "short") else 1.0
        any_used = False
        for h in horizons_t:
            j = idx + h
            if j >= len(px):
                continue
            ret = (px[j] - px[idx]) / px[idx]
            forwards[h].append(sign * ret)
            any_used = True
            # Benchmark — same date alignment, no sign flip (we report
            # raw benchmark return so the caller can compare).
            if ds in bench_by_date:
                b_idx = bench_by_date[ds]
                if b_idx + h < len(bench_px) and bench_px[b_idx] > 0:
                    bench_forwards[h].append(
                        (bench_px[b_idx + h] - bench_px[b_idx]) / bench_px[b_idx]
                    )
        if any_used:
            used += 1
        else:
            skipped += 1

    def _avg(xs: list[float]) -> float | None:
        return float(statistics.fmean(xs)) if xs else None

    def _med(xs: list[float]) -> float | None:
        return float(statistics.median(xs)) if xs else None

    def _hit(xs: list[float]) -> float | None:
        if not xs:
            return None
        return float(sum(1 for r in xs if r > 0) / len(xs))

    return EventStudyResult(
        status=STATUS_OK if used else STATUS_INSUFFICIENT_DATA,
        horizons=horizons_t,
        n_signals=len(signals),
        n_used=used,
        skipped_signals=skipped,
        mean_returns={h: _avg(forwards[h]) for h in horizons_t},
        median_returns={h: _med(forwards[h]) for h in horizons_t},
        hit_rates={h: _hit(forwards[h]) for h in horizons_t},
        benchmark=benchmark_label,
        benchmark_mean_returns={
            h: _avg(bench_forwards[h]) for h in horizons_t
        },
        start_date=series[0][0],
        end_date=series[-1][0],
        data_provider=data_provider,
        notes=[] if used else ["no signals matched the price series"],
    )


# ---------------------------------------------------------------------------
# Strategy-stub backtest (rule callable → equity curve)
# ---------------------------------------------------------------------------


def _max_drawdown(equity: list[float]) -> float | None:
    if not equity:
        return None
    peak = equity[0]
    mdd = 0.0
    for v in equity:
        peak = max(peak, v)
        if peak > 0:
            dd = (v - peak) / peak
            mdd = min(mdd, dd)
    return mdd


def strategy_backtest(
    *,
    rule: Callable[[list[float]], int] | None,
    prices: dict[str, float] | None,
    cost_config: Any | None = None,
    benchmark_label: str | None = None,
    data_provider: str = "unknown",
) -> StrategyBacktestResult:
    """Single-asset rule backtest.

    ``rule`` takes the prices seen so far (inclusive of the current
    bar) and returns a target position in {-1, 0, +1}. The position is
    realized at the *next* bar's price, i.e. signals are not
    look-ahead. Per-fill costs are applied as ``cost_bps_one_side`` on
    each position change, derived from ``cost_config`` (a ``TCAConfig``
    or a dict that exposes the same fields).

    Returns a structurally-complete result; no fabricated stats when
    inputs are missing.
    """
    if rule is None or not prices:
        return not_run_strategy()
    series = _sorted_price_series(prices)
    if len(series) < 3:
        return StrategyBacktestResult(
            status=STATUS_INSUFFICIENT_DATA,
            data_provider=data_provider,
            notes=["price series has < 3 valid rows; cannot simulate"],
            benchmark=benchmark_label,
        )

    one_side_bps = 0.0
    if cost_config is not None:
        try:
            commission = float(getattr(cost_config, "commission_bps", 0.0)
                               or (cost_config or {}).get("commission_bps", 0.0))
            spread = float(getattr(cost_config, "spread_bps", 0.0)
                           or (cost_config or {}).get("spread_bps", 0.0))
            slippage = float(getattr(cost_config, "slippage_bps", 0.0)
                             or (cost_config or {}).get("slippage_bps", 0.0))
        except (TypeError, ValueError):
            commission = spread = slippage = 0.0
        one_side_bps = commission + spread + slippage
    cost_per_turn = one_side_bps / 10000.0  # fraction per change

    px = [p for _, p in series]
    pos = 0
    equity = [1.0]
    n_trades = 0
    rets: list[float] = []
    for i in range(1, len(px)):
        # Rule sees prices[:i] (signals based on closes through bar i-1)
        signal = rule(px[:i])
        if signal not in (-1, 0, 1):
            signal = 0
        # Bar i's return realized at the position decided BEFORE bar i.
        bar_ret = (px[i] - px[i - 1]) / px[i - 1]
        period_ret = pos * bar_ret
        # Apply costs on position change between previous and new signal.
        if signal != pos:
            period_ret -= cost_per_turn * abs(signal - pos)
            n_trades += 1
        rets.append(period_ret)
        equity.append(equity[-1] * (1.0 + period_ret))
        pos = signal

    total_ret = equity[-1] - 1.0
    sharpe = None
    if len(rets) > 1:
        std = statistics.pstdev(rets)
        if std > 0:
            sharpe = float(statistics.fmean(rets) / std)
    return StrategyBacktestResult(
        status=STATUS_OK,
        n_periods=len(rets),
        total_return=float(total_ret),
        max_drawdown=_max_drawdown(equity),
        sharpe_proxy=sharpe,
        n_trades=n_trades,
        cost_bps_round_trip=2 * one_side_bps,
        benchmark=benchmark_label,
        start_date=series[0][0],
        end_date=series[-1][0],
        data_provider=data_provider,
        equity_curve=[float(x) for x in equity],
    )


__all__ = [
    "BACKTEST_SCHEMA_VERSION",
    "STATUS_OK",
    "STATUS_NOT_RUN",
    "STATUS_NOT_APPLICABLE",
    "STATUS_INSUFFICIENT_DATA",
    "DEFAULT_HORIZONS",
    "DEFAULT_ASSUMPTIONS",
    "EventStudyResult",
    "StrategyBacktestResult",
    "not_run_event_study",
    "not_run_strategy",
    "event_study",
    "strategy_backtest",
]
