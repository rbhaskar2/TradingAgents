"""Deterministic, read-only Options Analyzer.

A pure-Python, no-LLM analyzer that snapshots an options chain for a
single underlying ticker and produces a Markdown + JSON report suitable
for research / education. It intentionally does NOT:

* Place orders or interact with any broker.
* Call an LLM or any paid data feed.
* Fabricate prices, Greeks, implied-vol, or historical figures when the
  upstream feed returns nothing — sections render as
  ``data unavailable``.

Data provider
-------------
A minimal provider protocol (``OptionsProvider``) keeps future Alpaca /
Polygon integrations easy. The default provider is ``YFinanceProvider``,
which wraps ``yfinance.Ticker`` via the same pattern used in
``scaffold/custom_agents.py``. All network calls are guarded — if
``yfinance`` is missing or the feed is empty, the analyzer returns a
clearly-labelled ``data unavailable`` result instead of crashing.

Strategies supported
--------------------
* ``chain_summary``      — always on; underlying price, expirations, ATM.
* ``expected_move``      — ATM straddle-implied one-standard-deviation.
* ``covered_call``       — OTM call candidates for long-stock holders.
* ``cash_secured_put``   — OTM put candidates to acquire shares below.
* ``unusual_activity``   — volume > open-interest flags + OI leaders.

Entry points
------------
* ``analyze(ticker, ...)``               — top-level orchestrator.
* ``render_markdown(result)``            — human-readable report.
* ``render_json(result)``                — structured JSON document.
* ``run_cli(ticker, output_dir, ...)``   — CLI helper used by
  ``run_one_go.py options`` and the web UI.

Education / research only — not financial advice.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field, asdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Protocol


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


# Matches the same conservative pattern used across the scaffold
# (see web_app.validate_ticker / dataflows.utils).
_TICKER_RE = re.compile(r"^[A-Za-z0-9._^-]{1,32}$")
_BAD_TICKERS = {"", ".", "..", "...", "...."}

_EXPIRATION_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

ALLOWED_STRATEGIES: tuple[str, ...] = (
    "chain_summary",
    "expected_move",
    "covered_call",
    "cash_secured_put",
    "unusual_activity",
)


def validate_ticker(raw: Any) -> str:
    """Normalize a ticker; reject whitespace, nulls, path separators."""
    if not isinstance(raw, str):
        raise ValueError("ticker must be a string")
    if any(ch.isspace() for ch in raw) or "\x00" in raw:
        raise ValueError(f"invalid ticker: {raw!r}")
    s = raw.upper()
    if s in _BAD_TICKERS:
        raise ValueError(f"invalid ticker: {raw!r}")
    if not _TICKER_RE.match(s):
        raise ValueError(f"invalid ticker: {raw!r}")
    if "/" in s or "\\" in s:
        raise ValueError(f"invalid ticker: {raw!r}")
    return s


def validate_expiration(raw: Any) -> str:
    """Accepts ``nearest`` or a strict ``YYYY-MM-DD`` date string."""
    if not isinstance(raw, str):
        raise ValueError("expiration must be a string")
    s = raw.strip()
    if s.lower() == "nearest":
        return "nearest"
    if not _EXPIRATION_RE.match(s):
        raise ValueError(f"invalid expiration: {raw!r}")
    # Tolerant date parse (rejects 2026-02-30 etc.)
    try:
        datetime.strptime(s, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"invalid expiration: {raw!r}") from exc
    return s


def validate_strategies(raw: Any) -> list[str]:
    """Accepts a list or a comma-separated string. Empty -> defaults."""
    if raw is None:
        return list(ALLOWED_STRATEGIES)
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
    elif isinstance(raw, (list, tuple)):
        parts = [str(p).strip() for p in raw if str(p).strip()]
    else:
        raise ValueError("strategies must be list or comma-separated string")
    if not parts:
        return list(ALLOWED_STRATEGIES)
    out: list[str] = []
    seen: set[str] = set()
    for p in parts:
        key = p.lower().replace("-", "_")
        if key not in ALLOWED_STRATEGIES:
            raise ValueError(
                f"unknown strategy: {p!r}; allowed: "
                f"{', '.join(ALLOWED_STRATEGIES)}"
            )
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class OptionQuote:
    """One side of a chain row (either a call or a put)."""

    strike: float
    last_price: float | None
    bid: float | None
    ask: float | None
    mid: float | None
    implied_vol: float | None
    volume: int | None
    open_interest: int | None
    in_the_money: bool | None = None
    contract_symbol: str | None = None


@dataclass
class OptionsChain:
    """Chain snapshot for a single ticker / expiration."""

    ticker: str
    expiration: str
    calls: list[OptionQuote]
    puts: list[OptionQuote]


@dataclass
class CandidateLine:
    """A covered-call / cash-secured-put candidate, fully scored."""

    strike: float
    mid: float
    bid: float | None
    ask: float | None
    volume: int | None
    open_interest: int | None
    implied_vol: float | None
    premium_yield_pct: float  # premium / underlying (or strike) * 100
    annualized_yield_pct: float
    breakeven: float
    distance_otm_pct: float
    days_to_expiration: int
    liquidity_score: int  # 0..100
    warnings: list[str] = field(default_factory=list)


@dataclass
class UnusualFlag:
    side: str  # "call" or "put"
    strike: float
    volume: int
    open_interest: int
    vol_oi_ratio: float
    implied_vol: float | None
    note: str


@dataclass
class AnalysisResult:
    ticker: str
    as_of: str
    underlying_price: float | None
    expirations: list[str]
    selected_expiration: str | None
    chain_row_counts: dict[str, int]  # {"calls": 12, "puts": 12}
    atm_strike: float | None
    atm_call: OptionQuote | None
    atm_put: OptionQuote | None
    expected_move: dict[str, Any] | None
    totals: dict[str, Any]
    covered_calls: list[CandidateLine]
    cash_secured_puts: list[CandidateLine]
    unusual: list[UnusualFlag]
    liquidity: dict[str, Any]
    warnings: list[str]
    notes: list[str]
    strategies_run: list[str]
    data_ok: bool


# ---------------------------------------------------------------------------
# Provider abstraction
# ---------------------------------------------------------------------------


class OptionsProvider(Protocol):
    """Minimal protocol for a read-only options-data provider.

    Implementations:
      - ``YFinanceProvider``   — default; wraps yfinance.Ticker.
      - future:  ``AlpacaProvider`` / ``PolygonProvider``.
    """

    name: str

    def list_expirations(self, ticker: str) -> list[str]: ...
    def get_underlying_price(self, ticker: str) -> float | None: ...
    def get_chain(self, ticker: str, expiration: str) -> OptionsChain: ...


class _NullProvider:
    """Fallback when no provider is available. Always returns empty data."""

    name = "null"

    def list_expirations(self, ticker: str) -> list[str]:
        return []

    def get_underlying_price(self, ticker: str) -> float | None:
        return None

    def get_chain(self, ticker: str, expiration: str) -> OptionsChain:
        return OptionsChain(
            ticker=ticker, expiration=expiration, calls=[], puts=[],
        )


class YFinanceProvider:
    """Default provider — wraps ``yfinance.Ticker``.

    All network calls are guarded; on any error the provider returns
    empty / None values so callers can render ``data unavailable``
    instead of crashing.
    """

    name = "yfinance"

    def __init__(self) -> None:
        try:
            import yfinance  # noqa: F401
            self._available = True
        except Exception:
            self._available = False

    def _ticker(self, ticker: str) -> Any:
        if not self._available:
            return None
        try:
            import yfinance
            return yfinance.Ticker(ticker)
        except Exception:
            return None

    def list_expirations(self, ticker: str) -> list[str]:
        t = self._ticker(ticker)
        if t is None:
            return []
        try:
            raw = list(getattr(t, "options", []) or [])
        except Exception:
            return []
        out: list[str] = []
        for e in raw:
            s = str(e)
            if _EXPIRATION_RE.match(s):
                out.append(s)
        return out

    def get_underlying_price(self, ticker: str) -> float | None:
        t = self._ticker(ticker)
        if t is None:
            return None
        # Try fast_info first (cheap); fall back to history.
        for attr in ("fast_info",):
            try:
                fi = getattr(t, attr, None)
                if fi is None:
                    continue
                for key in ("last_price", "lastPrice", "regular_market_price",
                            "regularMarketPrice"):
                    try:
                        v = fi[key] if isinstance(fi, dict) else getattr(fi, key, None)
                    except Exception:
                        v = None
                    if isinstance(v, (int, float)) and not math.isnan(float(v)):
                        return float(v)
            except Exception:
                pass
        try:
            hist = t.history(period="1d")
            if hist is None or getattr(hist, "empty", True):
                return None
            close = hist["Close"].iloc[-1]
            return float(close) if close is not None else None
        except Exception:
            return None

    def get_chain(self, ticker: str, expiration: str) -> OptionsChain:
        empty = OptionsChain(ticker=ticker, expiration=expiration,
                             calls=[], puts=[])
        t = self._ticker(ticker)
        if t is None:
            return empty
        try:
            chain = t.option_chain(expiration)
        except Exception:
            return empty
        calls = _dataframe_to_quotes(getattr(chain, "calls", None))
        puts = _dataframe_to_quotes(getattr(chain, "puts", None))
        return OptionsChain(
            ticker=ticker, expiration=expiration, calls=calls, puts=puts,
        )


def _safe_float(v: Any) -> float | None:
    try:
        if v is None:
            return None
        f = float(v)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except (TypeError, ValueError):
        return None


def _safe_int(v: Any) -> int | None:
    try:
        if v is None:
            return None
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return None
        return int(v)
    except (TypeError, ValueError):
        return None


def _safe_bool(v: Any) -> bool | None:
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    try:
        return bool(v)
    except Exception:
        return None


def _dataframe_to_quotes(df: Any) -> list[OptionQuote]:
    """Convert a yfinance options-chain dataframe to OptionQuote objects."""
    if df is None or getattr(df, "empty", True):
        return []
    records: list[dict]
    try:
        records = df.to_dict(orient="records")
    except Exception:
        return []
    return [_record_to_quote(r) for r in records if _record_to_quote(r) is not None]  # type: ignore[misc]


def _record_to_quote(rec: dict) -> OptionQuote | None:
    strike = _safe_float(rec.get("strike"))
    if strike is None:
        return None
    bid = _safe_float(rec.get("bid"))
    ask = _safe_float(rec.get("ask"))
    last = _safe_float(rec.get("lastPrice") or rec.get("last_price"))
    mid = None
    if bid is not None and ask is not None and ask > 0 and bid >= 0:
        mid = round((bid + ask) / 2.0, 4)
    elif last is not None:
        mid = last
    return OptionQuote(
        strike=strike,
        last_price=last,
        bid=bid,
        ask=ask,
        mid=mid,
        implied_vol=_safe_float(
            rec.get("impliedVolatility") or rec.get("implied_volatility")
        ),
        volume=_safe_int(rec.get("volume")),
        open_interest=_safe_int(
            rec.get("openInterest") or rec.get("open_interest")
        ),
        in_the_money=_safe_bool(
            rec.get("inTheMoney") if "inTheMoney" in rec else rec.get("in_the_money")
        ),
        contract_symbol=(
            str(rec["contractSymbol"]) if rec.get("contractSymbol") else None
        ),
    )


def default_provider() -> OptionsProvider:
    """Return the default provider — YFinance if available, else a null stub."""
    try:
        return YFinanceProvider()
    except Exception:
        return _NullProvider()


# ---------------------------------------------------------------------------
# Calculations
# ---------------------------------------------------------------------------


def _days_between(as_of: str, expiration: str) -> int:
    try:
        d1 = datetime.strptime(as_of, "%Y-%m-%d").date()
        d2 = datetime.strptime(expiration, "%Y-%m-%d").date()
        return max(0, (d2 - d1).days)
    except ValueError:
        return 0


def pick_expiration(expirations: list[str], wanted: str,
                    as_of: str) -> str | None:
    """Choose one expiration from a list.

    ``nearest`` returns the earliest expiration on or after ``as_of``.
    An explicit YYYY-MM-DD returns that date if it is in the list, else
    the closest expiration by absolute day difference. Returns None on
    empty input.
    """
    if not expirations:
        return None
    valid = [e for e in expirations if _EXPIRATION_RE.match(e)]
    if not valid:
        return None
    if wanted == "nearest":
        future = [e for e in valid if e >= as_of]
        return future[0] if future else sorted(valid)[0]
    if wanted in valid:
        return wanted
    # Closest by absolute day diff
    try:
        wanted_d = datetime.strptime(wanted, "%Y-%m-%d").date()
    except ValueError:
        return None
    return min(
        valid,
        key=lambda e: abs(
            (datetime.strptime(e, "%Y-%m-%d").date() - wanted_d).days
        ),
    )


def atm_index(strikes: list[float], underlying: float) -> int | None:
    """Index of the strike closest to ``underlying``. None if empty."""
    if not strikes or underlying is None:
        return None
    return min(range(len(strikes)), key=lambda i: abs(strikes[i] - underlying))


def find_atm(chain: OptionsChain,
             underlying: float | None) -> tuple[float | None,
                                                OptionQuote | None,
                                                OptionQuote | None]:
    """Find the at-the-money strike + the matching call/put quotes."""
    if underlying is None:
        return None, None, None
    # Only consider strikes that appear in BOTH calls and puts so the
    # ATM pair is well-defined (required for expected-move calc).
    call_by_strike = {c.strike: c for c in chain.calls}
    put_by_strike = {p.strike: p for p in chain.puts}
    common = sorted(set(call_by_strike) & set(put_by_strike))
    if not common:
        # Fall back to the nearest call strike alone.
        if chain.calls:
            c_strikes = [c.strike for c in chain.calls]
            i = atm_index(c_strikes, underlying)
            if i is None:
                return None, None, None
            return c_strikes[i], chain.calls[i], None
        return None, None, None
    idx = atm_index(common, underlying)
    if idx is None:
        return None, None, None
    k = common[idx]
    return k, call_by_strike[k], put_by_strike[k]


def expected_move_from_straddle(
    underlying: float | None,
    atm_call: OptionQuote | None,
    atm_put: OptionQuote | None,
    days_to_expiration: int,
) -> dict[str, Any] | None:
    """One-sigma expected move from the ATM straddle mid.

    Formula (industry rule-of-thumb): ``move ≈ 0.85 * (call_mid + put_mid)``.
    The 0.85 factor approximates the ~1-sigma bound of a Black-Scholes
    straddle for near-the-money, short-dated options. Returns None when
    any input is missing so the caller can render "data unavailable".
    """
    if (underlying is None or underlying <= 0
            or atm_call is None or atm_put is None
            or atm_call.mid is None or atm_put.mid is None):
        return None
    straddle = float(atm_call.mid) + float(atm_put.mid)
    move = 0.85 * straddle
    pct = (move / underlying) * 100.0 if underlying else None
    return {
        "straddle_mid": round(straddle, 4),
        "expected_move_abs": round(move, 4),
        "expected_move_pct": round(pct, 3) if pct is not None else None,
        "lower": round(underlying - move, 4),
        "upper": round(underlying + move, 4),
        "days_to_expiration": days_to_expiration,
        "method": "0.85 * (ATM call mid + ATM put mid) — industry approximation",
    }


def liquidity_score(q: OptionQuote, days_to_expiration: int) -> int:
    """0..100 score blending volume, OI, and bid/ask spread width."""
    score = 0
    vol = q.volume or 0
    oi = q.open_interest or 0
    if oi >= 1000:
        score += 30
    elif oi >= 250:
        score += 20
    elif oi >= 50:
        score += 10
    if vol >= 500:
        score += 30
    elif vol >= 100:
        score += 20
    elif vol >= 25:
        score += 10
    if q.bid is not None and q.ask is not None and q.mid is not None and q.mid > 0:
        width = max(0.0, q.ask - q.bid)
        pct = (width / q.mid) * 100.0
        if pct <= 5:
            score += 30
        elif pct <= 10:
            score += 20
        elif pct <= 20:
            score += 10
    # Short-dated contracts typically have tighter liquidity; mild bonus.
    if 0 < days_to_expiration <= 45:
        score += 10
    return max(0, min(100, score))


def spread_warnings(q: OptionQuote) -> list[str]:
    """Human-readable bid/ask / liquidity warnings for a single leg."""
    warns: list[str] = []
    if q.bid is None or q.ask is None:
        warns.append("missing bid/ask — mark-to-market may be stale")
    elif q.mid and q.mid > 0:
        pct = ((q.ask - q.bid) / q.mid) * 100.0
        if pct >= 25:
            warns.append(
                f"very wide bid/ask spread (~{pct:.0f}% of mid)"
            )
        elif pct >= 10:
            warns.append(f"wide bid/ask spread (~{pct:.0f}% of mid)")
    if (q.open_interest or 0) < 50:
        warns.append("low open interest (<50) — may be hard to exit")
    if (q.volume or 0) == 0:
        warns.append("zero daily volume — illiquid today")
    return warns


def covered_call_candidates(
    chain: OptionsChain,
    underlying: float,
    days_to_expiration: int,
    *,
    top_n: int = 5,
    min_otm_pct: float = 0.0,
) -> list[CandidateLine]:
    """Score OTM calls for a standard 1-lot covered-call (long 100 shares).

    Candidates are strikes strictly above ``underlying`` with a valid
    mid. We compute:
      - premium_yield = mid / underlying * 100
      - annualized    = premium_yield * (365 / dte)
      - breakeven     = underlying - mid  (cost basis, if assigned)
      - liquidity     = composite score, 0..100
    """
    out: list[CandidateLine] = []
    if underlying is None or underlying <= 0 or days_to_expiration <= 0:
        return out
    for c in chain.calls:
        if c.mid is None or c.mid <= 0:
            continue
        if c.strike <= underlying:
            continue  # ITM or ATM — not an OTM call
        otm_pct = (c.strike - underlying) / underlying * 100.0
        if otm_pct < min_otm_pct:
            continue
        premium_yield = (c.mid / underlying) * 100.0
        annualized = premium_yield * (365.0 / days_to_expiration)
        warnings = spread_warnings(c)
        # Opportunity-cost warning: upside is capped at strike. Flag
        # when the weekly/annualized yield is high but strike is < 3% OTM.
        if otm_pct < 3.0:
            warnings.append(
                "strike <3% OTM — high assignment probability, "
                "caps most upside if stock rallies",
            )
        candidate = CandidateLine(
            strike=c.strike,
            mid=c.mid,
            bid=c.bid,
            ask=c.ask,
            volume=c.volume,
            open_interest=c.open_interest,
            implied_vol=c.implied_vol,
            premium_yield_pct=round(premium_yield, 3),
            annualized_yield_pct=round(annualized, 2),
            breakeven=round(underlying - c.mid, 4),
            distance_otm_pct=round(otm_pct, 3),
            days_to_expiration=days_to_expiration,
            liquidity_score=liquidity_score(c, days_to_expiration),
            warnings=warnings,
        )
        out.append(candidate)
    # Rank by (annualized yield, liquidity). Higher is better; ties broken
    # by lower distance_otm_pct so the most "attainable" strike leads.
    out.sort(key=lambda x: (
        -x.annualized_yield_pct, -x.liquidity_score, x.distance_otm_pct,
    ))
    return out[:top_n]


def cash_secured_put_candidates(
    chain: OptionsChain,
    underlying: float,
    days_to_expiration: int,
    *,
    top_n: int = 5,
    min_otm_pct: float = 0.0,
) -> list[CandidateLine]:
    """Score OTM puts for a standard 1-lot cash-secured-put.

    Candidates are strikes strictly below ``underlying`` with a valid
    mid. Premium yield is computed against the STRIKE (cash tied up),
    not the underlying, to reflect the actual collateral commitment.
    """
    out: list[CandidateLine] = []
    if underlying is None or underlying <= 0 or days_to_expiration <= 0:
        return out
    for p in chain.puts:
        if p.mid is None or p.mid <= 0:
            continue
        if p.strike >= underlying:
            continue  # ITM / ATM put — not an OTM put
        otm_pct = (underlying - p.strike) / underlying * 100.0
        if otm_pct < min_otm_pct:
            continue
        premium_yield = (p.mid / p.strike) * 100.0  # vs. cash collateral
        annualized = premium_yield * (365.0 / days_to_expiration)
        warnings = spread_warnings(p)
        # Assignment-risk warning: deep OTM looks safe but short-dated
        # ATM-ish puts can flip quickly.
        if otm_pct < 3.0:
            warnings.append(
                "strike <3% below spot — elevated assignment risk, be "
                "willing to own shares at this level",
            )
        out.append(CandidateLine(
            strike=p.strike,
            mid=p.mid,
            bid=p.bid,
            ask=p.ask,
            volume=p.volume,
            open_interest=p.open_interest,
            implied_vol=p.implied_vol,
            premium_yield_pct=round(premium_yield, 3),
            annualized_yield_pct=round(annualized, 2),
            breakeven=round(p.strike - p.mid, 4),
            distance_otm_pct=round(otm_pct, 3),
            days_to_expiration=days_to_expiration,
            liquidity_score=liquidity_score(p, days_to_expiration),
            warnings=warnings,
        ))
    out.sort(key=lambda x: (
        -x.annualized_yield_pct, -x.liquidity_score, x.distance_otm_pct,
    ))
    return out[:top_n]


def _totals_for_side(quotes: Iterable[OptionQuote]) -> dict[str, Any]:
    vol = 0
    oi = 0
    count = 0
    for q in quotes:
        count += 1
        if q.volume is not None:
            vol += q.volume
        if q.open_interest is not None:
            oi += q.open_interest
    return {"count": count, "volume": vol, "open_interest": oi}


def compute_totals(chain: OptionsChain) -> dict[str, Any]:
    calls = _totals_for_side(chain.calls)
    puts = _totals_for_side(chain.puts)
    call_vol = calls["volume"]
    put_vol = puts["volume"]
    put_call_vol_ratio: float | None = None
    put_call_oi_ratio: float | None = None
    if call_vol > 0:
        put_call_vol_ratio = round(put_vol / call_vol, 4)
    if calls["open_interest"] > 0:
        put_call_oi_ratio = round(
            puts["open_interest"] / calls["open_interest"], 4
        )
    return {
        "calls": calls,
        "puts": puts,
        "put_call_volume_ratio": put_call_vol_ratio,
        "put_call_oi_ratio": put_call_oi_ratio,
    }


def unusual_activity_flags(
    chain: OptionsChain, *, vol_oi_threshold: float = 2.0,
    min_volume: int = 500,
) -> list[UnusualFlag]:
    """Flag strikes where daily volume materially exceeds open interest."""
    out: list[UnusualFlag] = []
    for side_label, side_list in (("call", chain.calls), ("put", chain.puts)):
        for q in side_list:
            vol = q.volume or 0
            oi = q.open_interest or 0
            if vol < min_volume:
                continue
            if oi == 0:
                ratio = float("inf")
                note = (
                    f"{vol} contracts traded vs. 0 open interest — "
                    "likely fresh opening flow"
                )
            else:
                ratio = vol / oi
                if ratio < vol_oi_threshold:
                    continue
                note = (
                    f"volume/OI {ratio:.2f} — above "
                    f"{vol_oi_threshold:.1f}x threshold"
                )
            out.append(UnusualFlag(
                side=side_label,
                strike=q.strike,
                volume=vol,
                open_interest=oi,
                vol_oi_ratio=round(ratio, 2) if ratio != float("inf") else -1.0,
                implied_vol=q.implied_vol,
                note=note,
            ))
    out.sort(key=lambda f: (-(f.vol_oi_ratio if f.vol_oi_ratio > 0 else 1e9),
                            -f.volume))
    return out[:20]


def liquidity_summary(chain: OptionsChain) -> dict[str, Any]:
    """Chain-level liquidity snapshot."""
    def _iter(side: list[OptionQuote]) -> tuple[int, int, int, int]:
        # (tight, wide, zero_vol, zero_oi)
        tight = wide = zero_vol = zero_oi = 0
        for q in side:
            if (q.volume or 0) == 0:
                zero_vol += 1
            if (q.open_interest or 0) == 0:
                zero_oi += 1
            if q.bid is not None and q.ask is not None and q.mid and q.mid > 0:
                pct = (q.ask - q.bid) / q.mid * 100.0
                if pct <= 10:
                    tight += 1
                elif pct >= 25:
                    wide += 1
        return tight, wide, zero_vol, zero_oi

    c_tight, c_wide, c_zv, c_zoi = _iter(chain.calls)
    p_tight, p_wide, p_zv, p_zoi = _iter(chain.puts)
    return {
        "calls": {
            "rows": len(chain.calls), "tight_spreads": c_tight,
            "wide_spreads": c_wide, "zero_volume": c_zv, "zero_oi": c_zoi,
        },
        "puts": {
            "rows": len(chain.puts), "tight_spreads": p_tight,
            "wide_spreads": p_wide, "zero_volume": p_zv, "zero_oi": p_zoi,
        },
    }


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def analyze(
    ticker: str,
    *,
    expiration: str = "nearest",
    strategies: list[str] | None = None,
    as_of: str | None = None,
    provider: OptionsProvider | None = None,
    top_n: int = 5,
) -> AnalysisResult:
    """Top-level orchestrator. Validates inputs, pulls chain, scores.

    Never raises on upstream data failure — returns a result with
    ``data_ok=False`` and a ``warnings`` list so the caller can render
    "data unavailable" instead of crashing.
    """
    t = validate_ticker(ticker)
    exp_in = validate_expiration(expiration)
    strats = validate_strategies(strategies)
    as_of = (as_of or date.today().isoformat()).strip()
    prov = provider or default_provider()

    warnings: list[str] = []
    notes: list[str] = [
        "Deterministic snapshot — no LLM calls, no order placement.",
        f"Data provider: {getattr(prov, 'name', 'unknown')}.",
        "Expected-move approximation uses the ATM straddle rule-of-thumb; "
        "real IV surface / Greeks are not computed.",
    ]

    expirations = prov.list_expirations(t)
    if not expirations:
        warnings.append(
            "No option expirations returned by the data provider. The "
            "ticker may not have listed options, or the feed is offline."
        )

    selected = pick_expiration(expirations, exp_in, as_of) if expirations else None
    if exp_in not in ("nearest",) and expirations and selected != exp_in:
        warnings.append(
            f"Requested expiration {exp_in} not listed; falling back to "
            f"nearest available: {selected}."
        )

    underlying = prov.get_underlying_price(t)
    if underlying is None:
        warnings.append(
            "Underlying spot price unavailable from the provider. "
            "ATM / expected-move / candidate yields cannot be computed."
        )

    chain = OptionsChain(
        ticker=t, expiration=selected or "", calls=[], puts=[],
    )
    if selected:
        chain = prov.get_chain(t, selected)
        if not chain.calls and not chain.puts:
            warnings.append(
                f"Option chain for {selected} returned empty — treating "
                "as data unavailable for strategy scoring."
            )

    atm_strike, atm_call, atm_put = find_atm(chain, underlying)
    dte = _days_between(as_of, selected) if selected else 0

    totals = compute_totals(chain)
    liquidity = liquidity_summary(chain)

    exp_move: dict[str, Any] | None = None
    if "expected_move" in strats:
        exp_move = expected_move_from_straddle(
            underlying, atm_call, atm_put, dte,
        )

    cc: list[CandidateLine] = []
    if "covered_call" in strats and underlying is not None and dte > 0:
        cc = covered_call_candidates(chain, underlying, dte, top_n=top_n)

    csp: list[CandidateLine] = []
    if "cash_secured_put" in strats and underlying is not None and dte > 0:
        csp = cash_secured_put_candidates(chain, underlying, dte, top_n=top_n)

    unusual: list[UnusualFlag] = []
    if "unusual_activity" in strats:
        unusual = unusual_activity_flags(chain)

    data_ok = bool(selected) and (bool(chain.calls) or bool(chain.puts))

    return AnalysisResult(
        ticker=t,
        as_of=as_of,
        underlying_price=underlying,
        expirations=list(expirations),
        selected_expiration=selected,
        chain_row_counts={"calls": len(chain.calls), "puts": len(chain.puts)},
        atm_strike=atm_strike,
        atm_call=atm_call,
        atm_put=atm_put,
        expected_move=exp_move,
        totals=totals,
        covered_calls=cc,
        cash_secured_puts=csp,
        unusual=unusual,
        liquidity=liquidity,
        warnings=warnings,
        notes=notes,
        strategies_run=strats,
        data_ok=data_ok,
    )


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _fmt_money(v: float | None) -> str:
    if v is None:
        return "—"
    return f"${v:,.2f}"


def _fmt_pct(v: float | None, digits: int = 2) -> str:
    if v is None:
        return "—"
    return f"{v:+.{digits}f}%" if v < 0 else f"{v:.{digits}f}%"


def _fmt_int(v: int | None) -> str:
    if v is None:
        return "—"
    return f"{v:,}"


def _fmt_iv(v: float | None) -> str:
    if v is None:
        return "—"
    return f"{v * 100:.1f}%"


def _quote_row(q: OptionQuote | None) -> str:
    if q is None:
        return "—"
    return (
        f"strike {_fmt_money(q.strike)} · bid {_fmt_money(q.bid)} / "
        f"ask {_fmt_money(q.ask)} (mid {_fmt_money(q.mid)}) · "
        f"IV {_fmt_iv(q.implied_vol)} · vol {_fmt_int(q.volume)} · "
        f"OI {_fmt_int(q.open_interest)}"
    )


def render_markdown(
    result: AnalysisResult,
    *,
    title: str | None = None,
    beginner: bool = True,
) -> str:
    """Render the analysis as Markdown.

    ``beginner`` (default True) prepends the plain-English options
    tutorial, sprinkles per-metric hints next to each major number, and
    appends a Beginner Decision Checklist at the end. Action items
    appear in every relevant section regardless of ``beginner`` so the
    educational guardrails are never dropped.
    """
    try:
        # Imported lazily so the rest of the module still works if
        # someone is using options_analyzer as a library outside the
        # scaffold package.
        from options_tutorial import (  # type: ignore[import-not-found]
            action_items_for, metric_hint, render_checklist_markdown,
            render_tutorial_markdown,
        )
    except Exception:  # pragma: no cover - defensive
        action_items_for = lambda _s: []  # type: ignore[assignment]
        metric_hint = lambda _n: None  # type: ignore[assignment]
        render_checklist_markdown = lambda: ""  # type: ignore[assignment]
        render_tutorial_markdown = lambda: ""  # type: ignore[assignment]

    out: list[str] = []
    title = title or f"Options Analyzer — {result.ticker}"
    out.append(f"# {title}")
    out.append("")
    out.append(
        "_Education / research only — not financial advice. Deterministic "
        "snapshot from a read-only data feed; no LLM calls, no order "
        "placement._"
    )
    out.append("")
    if beginner:
        out.append("> **Beginner mode is ON.** Plain-English explanations, "
                   "action items, and a decision checklist are included.")
        out.append("")
        # Standalone tutorial section first so a brand-new reader is
        # not staring at a chain table they cannot interpret.
        out.append(render_tutorial_markdown())
        out.append("")
        out.append("---")
        out.append("")

    # --- Summary ---
    out.append("## Summary")
    out.append("")
    out.append(f"- Ticker: **{result.ticker}**")
    out.append(f"- As-of date: `{result.as_of}`")
    out.append(f"- Underlying price: {_fmt_money(result.underlying_price)}")
    out.append(f"- Expirations listed: **{len(result.expirations)}**")
    out.append(
        f"- Selected expiration: "
        f"`{result.selected_expiration or 'data unavailable'}`"
    )
    if result.selected_expiration:
        out.append(
            f"- Days to expiration: "
            f"**{_days_between(result.as_of, result.selected_expiration)}**"
        )
    out.append(f"- Chain rows: calls={result.chain_row_counts['calls']}, "
               f"puts={result.chain_row_counts['puts']}")
    out.append(f"- Strategies run: {', '.join(result.strategies_run)}")
    out.append("")

    if not result.data_ok:
        out.append("> **data unavailable** — the options chain could not be "
                   "retrieved. All downstream sections are suppressed.")
        out.append("")
        for w in result.warnings:
            out.append(f"- {w}")
        out.append("")
        for ai in action_items_for("data_unavailable"):
            out.append(f"> {ai}")
        if beginner:
            out.append("")
            out.append(render_checklist_markdown())
        return "\n".join(out)

    # --- Expirations ---
    if result.expirations:
        nearest_block = result.expirations[:10]
        out.append("## Expirations")
        out.append("")
        out.append(
            "First 10 listed expirations (nearest first if the feed is "
            "sorted):"
        )
        out.append("")
        out.append(", ".join(f"`{e}`" for e in nearest_block))
        if len(result.expirations) > 10:
            out.append(f"\n… and {len(result.expirations) - 10} more.")
        out.append("")

    # --- ATM ---
    out.append("## At-the-Money Snapshot")
    out.append("")
    if result.atm_strike is None:
        out.append(
            "_ATM strike could not be located — missing underlying spot "
            "or empty chain._"
        )
    else:
        out.append(f"- ATM strike: **{_fmt_money(result.atm_strike)}**")
        out.append(f"- ATM call: {_quote_row(result.atm_call)}")
        out.append(f"- ATM put:  {_quote_row(result.atm_put)}")
    out.append("")

    # --- Expected move ---
    if "expected_move" in result.strategies_run:
        out.append("## Expected Move (Straddle)")
        out.append("")
        hint = metric_hint("expected_move")
        if hint:
            out.append(f"> _What this means:_ {hint}")
            out.append("")
        if result.expected_move is None:
            out.append(
                "_data unavailable — ATM straddle mid could not be "
                "computed from this chain._"
            )
        else:
            em = result.expected_move
            out.append(f"- Straddle mid: {_fmt_money(em['straddle_mid'])}")
            out.append(
                f"- One-sigma expected move: "
                f"±{_fmt_money(em['expected_move_abs'])} "
                f"(≈ {_fmt_pct(em['expected_move_pct'])})"
            )
            out.append(
                f"- Projected range by expiration: "
                f"{_fmt_money(em['lower'])} – {_fmt_money(em['upper'])}"
            )
            out.append(f"- Method: {em['method']}")
        for ai in action_items_for("expected_move"):
            out.append(f"> {ai}")
        out.append("")

    # --- Totals / Put-Call ratio ---
    out.append("## Chain Totals & Put/Call Ratio")
    out.append("")
    hint = metric_hint("put_call_ratio")
    if hint:
        out.append(f"> _What this means:_ {hint}")
        out.append("")
    t = result.totals
    out.append(f"- Calls: {t['calls']['count']} strikes · volume "
               f"{_fmt_int(t['calls']['volume'])} · OI "
               f"{_fmt_int(t['calls']['open_interest'])}")
    out.append(f"- Puts:  {t['puts']['count']} strikes · volume "
               f"{_fmt_int(t['puts']['volume'])} · OI "
               f"{_fmt_int(t['puts']['open_interest'])}")
    pcv = t.get("put_call_volume_ratio")
    pco = t.get("put_call_oi_ratio")
    out.append(
        "- Put/Call ratio (volume): "
        + (f"**{pcv:.2f}**" if pcv is not None else "—")
    )
    out.append(
        "- Put/Call ratio (OI): "
        + (f"**{pco:.2f}**" if pco is not None else "—")
    )
    out.append("")

    # --- Liquidity ---
    out.append("## Liquidity")
    out.append("")
    hint_score = metric_hint("liquidity_score")
    hint_spread = metric_hint("bid_ask_spread")
    if hint_score:
        out.append(f"> _What this means:_ {hint_score}")
    if hint_spread:
        out.append(f"> _Bid/ask spread:_ {hint_spread}")
    if hint_score or hint_spread:
        out.append("")
    lq = result.liquidity
    out.append("| Side | Rows | Tight spreads (≤10%) | Wide spreads (≥25%) "
               "| Zero-vol rows | Zero-OI rows |")
    out.append("|---|---:|---:|---:|---:|---:|")
    for label in ("calls", "puts"):
        row = lq[label]
        out.append(
            f"| {label} | {row['rows']} | {row['tight_spreads']} | "
            f"{row['wide_spreads']} | {row['zero_volume']} | {row['zero_oi']} |"
        )
    out.append("")
    for ai in action_items_for("liquidity"):
        out.append(f"> {ai}")
    out.append("")

    # --- Covered calls ---
    if "covered_call" in result.strategies_run:
        out.append("## Covered-Call Candidates")
        out.append("")
        out.append(
            "Requires long **100 shares** per contract as collateral. "
            "Premium yield is premium / underlying; annualized assumes the "
            "same yield repeats across the year. Opportunity-cost warning: "
            "if the stock rallies past the strike, upside is capped."
        )
        out.append("")
        out.append(
            "_The rows below are **candidates to review**, not buy "
            "recommendations. Sorting reflects yield × liquidity, not "
            "your personal risk tolerance._"
        )
        out.append("")
        for hint_name in ("premium_yield", "breakeven", "annualized_yield",
                          "iv", "open_interest", "volume"):
            h = metric_hint(hint_name)
            if h:
                out.append(f"> _{hint_name.replace('_', ' ').title()}:_ {h}")
        out.append("")
        if not result.covered_calls:
            out.append("_No candidates — chain empty, no OTM calls with mid, "
                       "or strategy disabled._")
        else:
            out.append(
                "| Strike | Mid | OTM% | Prem-Yield | Annualized | "
                "Breakeven | IV | Vol | OI | Liq | Notes |"
            )
            out.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
            for c in result.covered_calls:
                notes = "; ".join(c.warnings) if c.warnings else "—"
                out.append(
                    f"| {_fmt_money(c.strike)} | {_fmt_money(c.mid)} | "
                    f"{_fmt_pct(c.distance_otm_pct)} | "
                    f"{_fmt_pct(c.premium_yield_pct)} | "
                    f"{_fmt_pct(c.annualized_yield_pct)} | "
                    f"{_fmt_money(c.breakeven)} | "
                    f"{_fmt_iv(c.implied_vol)} | "
                    f"{_fmt_int(c.volume)} | {_fmt_int(c.open_interest)} | "
                    f"{c.liquidity_score}/100 | {notes} |"
                )
        for ai in action_items_for("covered_call"):
            out.append(f"> {ai}")
        out.append("")

    # --- Cash-secured puts ---
    if "cash_secured_put" in result.strategies_run:
        out.append("## Cash-Secured-Put Candidates")
        out.append("")
        out.append(
            "Requires **strike × 100** in cash collateral per contract. "
            "Premium yield is premium / strike (vs. the cash tied up). "
            "If assigned, breakeven = strike − premium; be willing to "
            "own shares at that cost basis."
        )
        out.append("")
        out.append(
            "_The rows below are **candidates to review**, not buy "
            "recommendations. Be willing to OWN the stock at the strike "
            "before treating any row as actionable._"
        )
        out.append("")
        for hint_name in ("premium_yield", "breakeven", "annualized_yield",
                          "iv", "open_interest", "volume"):
            h = metric_hint(hint_name)
            if h:
                out.append(f"> _{hint_name.replace('_', ' ').title()}:_ {h}")
        out.append("")
        if not result.cash_secured_puts:
            out.append("_No candidates — chain empty, no OTM puts with mid, "
                       "or strategy disabled._")
        else:
            out.append(
                "| Strike | Mid | OTM% | Prem-Yield | Annualized | "
                "Breakeven | IV | Vol | OI | Liq | Notes |"
            )
            out.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
            for c in result.cash_secured_puts:
                notes = "; ".join(c.warnings) if c.warnings else "—"
                out.append(
                    f"| {_fmt_money(c.strike)} | {_fmt_money(c.mid)} | "
                    f"{_fmt_pct(c.distance_otm_pct)} | "
                    f"{_fmt_pct(c.premium_yield_pct)} | "
                    f"{_fmt_pct(c.annualized_yield_pct)} | "
                    f"{_fmt_money(c.breakeven)} | "
                    f"{_fmt_iv(c.implied_vol)} | "
                    f"{_fmt_int(c.volume)} | {_fmt_int(c.open_interest)} | "
                    f"{c.liquidity_score}/100 | {notes} |"
                )
        for ai in action_items_for("cash_secured_put"):
            out.append(f"> {ai}")
        out.append("")

    # --- Unusual activity ---
    if "unusual_activity" in result.strategies_run:
        out.append("## Unusual-Activity Flags")
        out.append("")
        out.append(
            "Flags strikes where daily volume materially exceeds open "
            "interest (default threshold 2.0x, minimum 500 contracts). "
            "Not a predictive signal — treat as a research hint only."
        )
        out.append("")
        h = metric_hint("vol_oi_ratio")
        if h:
            out.append(f"> _What this means:_ {h}")
            out.append("")
        if not result.unusual:
            out.append("_No strikes met the unusual-activity threshold._")
        else:
            out.append("| Side | Strike | Volume | OI | Vol/OI | IV | Note |")
            out.append("|---|---:|---:|---:|---:|---:|---|")
            for f in result.unusual:
                ratio = "∞" if f.vol_oi_ratio < 0 else f"{f.vol_oi_ratio:.2f}"
                out.append(
                    f"| {f.side} | {_fmt_money(f.strike)} | "
                    f"{_fmt_int(f.volume)} | {_fmt_int(f.open_interest)} | "
                    f"{ratio} | {_fmt_iv(f.implied_vol)} | {f.note} |"
                )
        for ai in action_items_for("unusual_activity"):
            out.append(f"> {ai}")
        out.append("")

    # --- Warnings / notes ---
    if result.warnings:
        out.append("## Warnings")
        out.append("")
        for w in result.warnings:
            out.append(f"- {w}")
        out.append("")

    out.append("## Notes")
    out.append("")
    for n in result.notes:
        out.append(f"- {n}")
    out.append("")

    # Always include the general action items — even when beginner mode
    # is off — so the educational guardrail never disappears.
    out.append("## Action items (research-only)")
    out.append("")
    for ai in action_items_for("general"):
        out.append(f"- {ai}")
    out.append("")

    if beginner:
        out.append(render_checklist_markdown())

    out.append("---")
    out.append(
        "_No trades placed. No Greeks / factor loadings / dark-pool signals "
        "fabricated. Local-only deterministic analysis._"
    )
    return "\n".join(out)


def render_json(result: AnalysisResult, *, beginner: bool = True) -> str:
    """Render the analysis as JSON.

    When ``beginner`` is True (default) the payload also contains a
    ``beginner`` block with metric hints, action items, and the decision
    checklist. The schema is unchanged for downstream consumers — the
    block is purely additive and namespaced under one key.
    """
    try:
        from options_tutorial import (  # type: ignore[import-not-found]
            ACTION_ITEMS, BEGINNER_CHECKLIST, BEFORE_YOU_RUN,
            HOW_TO_READ_THE_REPORT, METRIC_HINTS, TUTORIAL_INTRO,
            TUTORIAL_SECTIONS, WHAT_NOT_TO_DO,
        )
    except Exception:  # pragma: no cover - defensive
        ACTION_ITEMS = {}
        BEGINNER_CHECKLIST = []
        BEFORE_YOU_RUN = []
        HOW_TO_READ_THE_REPORT = []
        METRIC_HINTS = {}
        TUTORIAL_INTRO = ""
        TUTORIAL_SECTIONS = []
        WHAT_NOT_TO_DO = []

    payload: dict[str, Any] = {
        "schema": "options-analyzer/v1",
        "generated_at": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "ticker": result.ticker,
        "as_of": result.as_of,
        "underlying_price": result.underlying_price,
        "expirations": list(result.expirations),
        "selected_expiration": result.selected_expiration,
        "chain_row_counts": dict(result.chain_row_counts),
        "atm": {
            "strike": result.atm_strike,
            "call": asdict(result.atm_call) if result.atm_call else None,
            "put": asdict(result.atm_put) if result.atm_put else None,
        },
        "expected_move": result.expected_move,
        "totals": result.totals,
        "liquidity": result.liquidity,
        "covered_calls": [asdict(c) for c in result.covered_calls],
        "cash_secured_puts": [asdict(c) for c in result.cash_secured_puts],
        "unusual_activity": [asdict(f) for f in result.unusual],
        "strategies_run": list(result.strategies_run),
        "warnings": list(result.warnings),
        "notes": list(result.notes),
        "data_ok": result.data_ok,
    }
    if beginner:
        payload["beginner"] = {
            "intro": TUTORIAL_INTRO,
            "sections": list(TUTORIAL_SECTIONS),
            "before_you_run": list(BEFORE_YOU_RUN),
            "how_to_read_the_report": list(HOW_TO_READ_THE_REPORT),
            "what_not_to_do": list(WHAT_NOT_TO_DO),
            "metric_hints": dict(METRIC_HINTS),
            "action_items": {k: list(v) for k, v in ACTION_ITEMS.items()},
            "decision_checklist": list(BEGINNER_CHECKLIST),
        }
    return json.dumps(_scrub(payload), indent=2, sort_keys=True,
                      default=_json_default, allow_nan=False)


def _scrub(o: Any) -> Any:
    if isinstance(o, float):
        if math.isnan(o) or math.isinf(o):
            return None
        return o
    if isinstance(o, dict):
        return {k: _scrub(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_scrub(v) for v in o]
    return o


def _json_default(o: Any) -> Any:
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    raise TypeError(f"not JSON-serializable: {type(o).__name__}")


# ---------------------------------------------------------------------------
# CLI helper
# ---------------------------------------------------------------------------


def _safe_stem(name: str) -> str:
    base = os.path.basename(name)
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._-") or "options"
    return cleaned[:64]


def run_cli(
    ticker: str,
    output_dir: Path,
    *,
    expiration: str = "nearest",
    strategies: list[str] | None = None,
    as_of: str | None = None,
    provider: OptionsProvider | None = None,
    top_n: int = 5,
    title: str | None = None,
    beginner: bool = True,
) -> dict:
    """Run ``analyze`` and write Markdown + JSON reports under output_dir.

    Returns a dict {ok, md_path, json_path, summary, warnings, ticker}.
    """
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    result = analyze(
        ticker,
        expiration=expiration,
        strategies=strategies,
        as_of=as_of,
        provider=provider,
        top_n=top_n,
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stem = _safe_stem(result.ticker)
    md_path = out_dir / f"options_analyzer_{stem}_{stamp}.md"
    json_path = out_dir / f"options_analyzer_{stem}_{stamp}.json"

    md_text = render_markdown(result, title=title, beginner=beginner)
    json_text = render_json(result, beginner=beginner)

    # Apply the language guard — the analyzer itself is fully English and
    # deterministic but user-facing tickers / feeds might inject CJK.
    try:
        from language_guard import GuardConfig, apply_guard  # type: ignore

        guard_cfg = GuardConfig.from_env_and_yaml({})
        md_text, _ = apply_guard(md_text, guard_cfg, label=md_path.name)
        json_text, _ = apply_guard(json_text, guard_cfg, label=json_path.name)
    except Exception:
        pass

    md_path.write_text(md_text, encoding="utf-8")
    json_path.write_text(json_text, encoding="utf-8")

    summary = {
        "ticker": result.ticker,
        "as_of": result.as_of,
        "underlying_price": result.underlying_price,
        "selected_expiration": result.selected_expiration,
        "expirations_listed": len(result.expirations),
        "covered_call_count": len(result.covered_calls),
        "cash_secured_put_count": len(result.cash_secured_puts),
        "unusual_flag_count": len(result.unusual),
        "data_ok": result.data_ok,
    }
    return {
        "ok": True,
        "ticker": result.ticker,
        "md_path": str(md_path),
        "json_path": str(json_path),
        "summary": summary,
        "warnings": list(result.warnings),
    }


def main(argv: list[str] | None = None) -> int:
    """Standalone CLI — ``python scaffold/options_analyzer.py --ticker NVDA``."""
    import argparse

    p = argparse.ArgumentParser(
        prog="options_analyzer",
        description="Deterministic read-only options-chain analyzer "
                    "(no LLM, no orders).",
    )
    p.add_argument("--ticker", required=True, help="Ticker, e.g. NVDA.")
    p.add_argument("--expiration", default="nearest",
                   help="'nearest' (default) or YYYY-MM-DD.")
    p.add_argument("--strategies", default=None,
                   help="Comma-separated subset of "
                        f"{','.join(ALLOWED_STRATEGIES)}. "
                        "Default: all.")
    p.add_argument("--output-dir", default=None,
                   help="Where to write reports. Default: scaffold/runs/.")
    p.add_argument("--top-n", type=int, default=5,
                   help="Max candidates per strategy. Default: 5.")
    p.add_argument("--title", default=None,
                   help="Override the Markdown report title.")
    p.add_argument("--no-beginner", action="store_true",
                   help="Skip the beginner tutorial / checklist content "
                        "in the Markdown / JSON output. Default is ON.")
    args = p.parse_args(argv)

    out_dir = (Path(args.output_dir).expanduser().resolve()
               if args.output_dir
               else Path(__file__).resolve().parent / "runs")
    try:
        result = run_cli(
            args.ticker, out_dir,
            expiration=args.expiration,
            strategies=validate_strategies(args.strategies),
            top_n=args.top_n,
            title=args.title,
            beginner=not args.no_beginner,
        )
    except ValueError as exc:
        print(f"[options_analyzer] {exc}")
        return 2
    print(f"[options_analyzer] markdown: {result['md_path']}")
    print(f"[options_analyzer] json:     {result['json_path']}")
    print(f"[options_analyzer] summary:  {result['summary']}")
    for w in result.get("warnings", []):
        print(f"[options_analyzer] warn:     {w}")
    return 0


if __name__ == "__main__":
    import sys as _sys
    _sys.exit(main())
