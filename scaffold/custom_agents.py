"""Custom post-processing agents for the TradingAgents scaffold.

The upstream LangGraph in `tradingagents.graph.setup` hard-codes the four
analyst nodes (market / social / news / fundamentals); adding new graph
nodes requires invasive library changes. Instead, we run extra roles as
*post-processing AI report sections* after `TradingAgentsGraph.propagate()`
finishes. They consume:

    * the same LLM client the graph used (config-driven, no extra keys);
    * lightweight context gathered from a per-role *data provider*
      (default providers use yfinance or a safe stub — no extra API keys);
    * the in-graph reports already produced (market / fundamentals / etc.).

If a provider raises or returns empty for a role, we still produce a
report — clearly labelled with a "Data unavailable" caveat — so the
overall run never fails because of an extra role. We never fabricate
trades, holdings, or activity: when no data is available the section
explains the structural concept only and says so explicitly.

Education / research only — not financial advice.
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics
from dataclasses import dataclass
from typing import Any, Callable

# yfinance is already a hard dependency of the upstream library, so
# importing it here does not add to the install surface. We still guard
# the import so a stripped-down environment doesn't crash the scaffold.
try:
    import yfinance as _yf  # type: ignore
except Exception:  # pragma: no cover — only triggers on broken installs
    _yf = None


# Public mapping: role name -> (report-key in JSON/MD, section title).
# The role name is what the user puts in `custom_agents.enabled` in YAML.
CUSTOM_ROLE_REGISTRY: dict[str, tuple[str, str]] = {
    "options": ("options_report", "Options analyst report"),
    "macro": ("macro_report", "Macro analyst report"),
    "valuation": ("valuation_report", "Valuation analyst report"),
    "congress_trading": (
        "congress_trading_report",
        "Congressional trading-flow report",
    ),
    "whale_activity": (
        "whale_activity_report",
        "Whale / large-holder activity report",
    ),
    "insider_trading": (
        "insider_trading_report",
        "Insider (officer/director) transactions report",
    ),
    "simulation": ("simulation_report", "Simulation / scenario report"),
}


# Per-role default provider name. A provider is just the name of the
# data source the role should call (e.g. "yfinance", "quiverquant",
# "stub"). Resolution is handled in `_gather_for`. "stub" always
# returns the structural "data unavailable" path — useful when the
# user wants the section header to appear without configuring a feed.
DEFAULT_PROVIDERS: dict[str, str] = {
    "options": "yfinance",
    "macro": "yfinance",
    "valuation": "yfinance",
    "congress_trading": "stub",
    "whale_activity": "yfinance",
    "insider_trading": "yfinance",
    "simulation": "yfinance",
}


# Per-role environment variable that, if present, lets a future
# implementation swap in a paid provider. We only *check* the variable
# today (so the report can say "no key configured"); we do not call
# the network. Anyone can wire a real client by swapping the gather
# function for the role.
PROVIDER_ENV_VARS: dict[str, tuple[str, ...]] = {
    "congress_trading": ("QUIVER_API_KEY", "CAPITOLTRADES_API_KEY"),
    "whale_activity": ("WHALE_WISDOM_API_KEY", "UNUSUAL_WHALES_API_KEY"),
    "insider_trading": ("FINNHUB_API_KEY", "SEC_API_KEY"),
}


# Default simulation knobs. Overridable per-run via
# `custom_agents.simulation.*` in YAML.
#
# Phase-0 hardening: ``random_seed`` defaults to ``None`` (meaning "draw
# fresh entropy on each run") so two consecutive simulations of the
# same ticker are NOT identical — that previously created a false
# illusion of stability across reports. For deterministic reproducibility
# you can either:
#   * set ``random_seed`` to an explicit integer in YAML, OR
#   * set ``random_seed: "ticker_date"`` to derive one deterministically
#     from (ticker, trade_date) without picking a magic number.
SIMULATION_DEFAULTS: dict[str, Any] = {
    "horizons": ["1_week", "1_month", "3_months"],
    "monte_carlo_paths": 2000,
    # "yfinance" → close-to-close vol from the last ~6 months of history.
    # "heuristic" → fixed sector-agnostic 30% annualized vol with a caveat.
    "volatility_source": "yfinance",
    "include_factor_impacts": True,
    # None ⇒ random per-run; "ticker_date" ⇒ derived from inputs;
    # int ⇒ fixed (use sparingly — masks Monte Carlo variability).
    "random_seed": None,
}


def _resolve_simulation_seed(raw: Any, *, ticker: str, trade_date: str) -> tuple[int, str]:
    """Normalize the ``random_seed`` knob to (seed_int, source_label).

    * ``None`` / missing → fresh entropy. Source = ``"random"``.
    * ``"ticker_date"`` (case-insensitive) → deterministic hash of the
      (ticker, trade_date) tuple. Source = ``"ticker_date"``.
    * ``int`` → that integer. Source = ``"explicit"``.
    """
    if raw is None:
        return random.SystemRandom().randint(0, 2**31 - 1), "random"
    if isinstance(raw, str) and raw.strip().lower() in ("ticker_date", "ticker-date"):
        # Stable hash across processes — sha256 of the canonical tuple.
        import hashlib

        h = hashlib.sha256(f"{ticker.upper()}|{trade_date}".encode("utf-8")).digest()
        return int.from_bytes(h[:4], "big"), "ticker_date"
    try:
        return int(raw), "explicit"
    except (TypeError, ValueError):
        return random.SystemRandom().randint(0, 2**31 - 1), "random"


# Trading-day counts per supported horizon (US equities, ~252/year).
_HORIZON_TRADING_DAYS: dict[str, int] = {
    "1_week": 5,
    "1_month": 21,
    "3_months": 63,
}


# Heuristic fallback annualized volatility when yfinance history isn't
# available. Intentionally chosen on the high side so the resulting
# bands are wide and clearly conservative — the report flags the
# fallback so users know not to trust the numbers as precise.
_HEURISTIC_ANNUAL_VOL = 0.30


_EDUCATIONAL_DISCLAIMER = (
    "This is an educational research artifact, not investment advice. "
    "Do not place trades on the basis of this section. Treat any numbers "
    "or qualitative views as illustrative."
)


@dataclass
class CustomAgentResult:
    role: str
    report_key: str
    title: str
    text: str
    data_available: bool
    provider: str = ""
    # Optional structured payload (used by the simulation role to emit a
    # JSON sidecar alongside the Markdown narrative). None for roles that
    # only produce free text.
    structured: dict[str, Any] | None = None


# --- Data gathering helpers -------------------------------------------------


def _safe_yf_ticker(ticker: str) -> Any | None:
    """Return a yfinance Ticker, or None if yfinance can't load it."""
    if _yf is None:
        return None
    try:
        return _yf.Ticker(ticker)
    except Exception:
        return None


def _gather_options_context(ticker: str) -> tuple[str, bool]:
    """Pull a *small* snapshot of the options chain for `ticker`.

    Returns (context_text, data_available). Never raises — on any error
    we return a clear "data unavailable" message and let the LLM produce
    a caveat-led report instead of failing the whole run.
    """
    yt = _safe_yf_ticker(ticker)
    if yt is None:
        return ("yfinance is not available in this environment.", False)
    try:
        expiries = list(getattr(yt, "options", []) or [])
    except Exception as exc:  # noqa: BLE001 — degrade gracefully
        return (f"yfinance failed to list option expiries: {exc!r}", False)
    if not expiries:
        return (
            "yfinance returned no option expiries for this ticker. "
            "It may not have listed options, or the data feed is empty.",
            False,
        )

    # Use the nearest expiry only — keeps the LLM context tight.
    nearest = expiries[0]
    try:
        chain = yt.option_chain(nearest)
    except Exception as exc:  # noqa: BLE001
        return (
            f"yfinance failed to fetch option chain for {nearest}: {exc!r}",
            False,
        )

    def _summarize(side_df: Any, label: str) -> str:
        if side_df is None or getattr(side_df, "empty", True):
            return f"- {label}: (empty)"
        cols = [
            c for c in ("strike", "lastPrice", "impliedVolatility", "volume", "openInterest")
            if c in side_df.columns
        ]
        head = side_df[cols].head(5).to_dict(orient="records") if cols else []
        return f"- {label} (first 5 by strike): {head}"

    lines = [
        f"Nearest expiry: {nearest}",
        f"Total expiries available: {len(expiries)}",
        _summarize(getattr(chain, "calls", None), "calls"),
        _summarize(getattr(chain, "puts", None), "puts"),
    ]
    return ("\n".join(lines), True)


def _gather_macro_context(ticker: str) -> tuple[str, bool]:
    """Light macro context derived from the ticker's own metadata.

    We do not call any macro data feed (FRED, etc.) because that would
    require a new API key. The macro analyst is therefore prompted to
    reason from publicly known macro themes plus the sector/country
    context from yfinance — and to be explicit when it is speculating.
    """
    yt = _safe_yf_ticker(ticker)
    if yt is None:
        return ("yfinance is not available in this environment.", False)
    try:
        info = yt.info or {}
    except Exception as exc:  # noqa: BLE001
        return (f"yfinance failed to fetch ticker info: {exc!r}", False)

    fields = ("sector", "industry", "country", "currency", "exchange", "marketCap")
    snapshot = {k: info.get(k) for k in fields if info.get(k) is not None}
    if not snapshot:
        return (
            "yfinance returned no usable sector/industry/country fields.",
            False,
        )
    return ("Ticker metadata: " + ", ".join(f"{k}={v}" for k, v in snapshot.items()), True)


def _gather_valuation_context(ticker: str) -> tuple[str, bool]:
    """Pull a few classic valuation multiples from yfinance `info`."""
    yt = _safe_yf_ticker(ticker)
    if yt is None:
        return ("yfinance is not available in this environment.", False)
    try:
        info = yt.info or {}
    except Exception as exc:  # noqa: BLE001
        return (f"yfinance failed to fetch ticker info: {exc!r}", False)

    fields = (
        "trailingPE", "forwardPE", "priceToBook", "priceToSalesTrailing12Months",
        "enterpriseToEbitda", "enterpriseToRevenue", "pegRatio",
        "profitMargins", "returnOnEquity", "marketCap", "enterpriseValue",
    )
    snapshot = {k: info.get(k) for k in fields if info.get(k) is not None}
    if not snapshot:
        return (
            "yfinance returned no usable valuation fields for this ticker.",
            False,
        )
    return ("Valuation snapshot: " + ", ".join(f"{k}={v}" for k, v in snapshot.items()), True)


def _gather_congress_trading_context(ticker: str) -> tuple[str, bool]:
    """Congressional trading flow context.

    There is no zero-key public feed for STOCK Act disclosures that we
    can rely on without registering for a third-party service (Quiver
    Quantitative, Capitol Trades, etc.). We do NOT scrape, and we do
    NOT make up filings. Instead, we report which provider environment
    variables were detected and surface that to the prompt so the LLM
    writes the structural-only "data unavailable" path.
    """
    detected = [name for name in PROVIDER_ENV_VARS["congress_trading"] if os.environ.get(name)]
    if not detected:
        return (
            "No congressional-trading provider configured. None of "
            f"{list(PROVIDER_ENV_VARS['congress_trading'])} is set in the "
            "environment, and no built-in zero-key source is wired in. "
            "We will not fabricate filings.",
            False,
        )
    return (
        "A congressional-trading provider env var was detected "
        f"({detected[0]}), but the default scaffold does not ship a "
        "client for it. Treat this run as data-unavailable until a "
        "real provider client is wired in.",
        False,
    )


def _gather_whale_activity_context(ticker: str) -> tuple[str, bool]:
    """Large-holder / institutional / unusual-volume context."""
    yt = _safe_yf_ticker(ticker)
    if yt is None:
        return ("yfinance is not available in this environment.", False)
    parts: list[str] = []
    data_ok = False
    try:
        inst = yt.institutional_holders
        if inst is not None and getattr(inst, "empty", True) is False:
            cols = [c for c in ("Holder", "Shares", "Date Reported", "% Out", "Value") if c in inst.columns]
            head = inst[cols].head(5).to_dict(orient="records") if cols else []
            parts.append(f"Top institutional holders (yfinance, top 5): {head}")
            data_ok = True
    except Exception as exc:  # noqa: BLE001
        parts.append(f"institutional_holders unavailable: {exc!r}")
    try:
        info = yt.info or {}
        held_pct = info.get("heldPercentInstitutions")
        avg_vol = info.get("averageVolume")
        last_vol = info.get("regularMarketVolume") or info.get("volume")
        if held_pct is not None or avg_vol is not None:
            parts.append(
                "Volume / ownership snapshot: "
                f"heldPercentInstitutions={held_pct}, averageVolume={avg_vol}, "
                f"lastVolume={last_vol}"
            )
            data_ok = data_ok or held_pct is not None or avg_vol is not None
    except Exception as exc:  # noqa: BLE001
        parts.append(f"yfinance info unavailable: {exc!r}")

    detected = [name for name in PROVIDER_ENV_VARS["whale_activity"] if os.environ.get(name)]
    if detected:
        parts.append(
            f"Premium whale-flow provider env var detected ({detected[0]}); "
            "default scaffold does not ship a client for it — treat any "
            "options-whale or dark-pool inferences as not present in this run."
        )
    if not parts:
        return ("No whale / institutional data could be gathered.", False)
    return ("\n".join(parts), data_ok)


def _gather_insider_trading_context(ticker: str) -> tuple[str, bool]:
    """Insider (officer/director) Form 4 transaction context."""
    yt = _safe_yf_ticker(ticker)
    if yt is None:
        return ("yfinance is not available in this environment.", False)
    parts: list[str] = []
    data_ok = False
    for attr, label in (
        ("insider_transactions", "Recent insider transactions"),
        ("insider_purchases", "Insider purchases summary"),
        ("insider_roster_holders", "Insider roster holders"),
    ):
        try:
            df = getattr(yt, attr, None)
        except Exception as exc:  # noqa: BLE001
            parts.append(f"{attr} unavailable: {exc!r}")
            continue
        if df is None or getattr(df, "empty", True):
            continue
        cols = list(getattr(df, "columns", []))[:8]
        try:
            head = df[cols].head(5).to_dict(orient="records") if cols else []
        except Exception as exc:  # noqa: BLE001
            parts.append(f"{attr} could not be summarized: {exc!r}")
            continue
        parts.append(f"{label} (top 5, yfinance columns: {cols}): {head}")
        data_ok = True

    detected = [name for name in PROVIDER_ENV_VARS["insider_trading"] if os.environ.get(name)]
    if detected:
        parts.append(
            f"Premium insider provider env var detected ({detected[0]}); "
            "default scaffold does not ship a client for it — only "
            "yfinance Form 4 mirroring (above) is in scope for this run."
        )
    if not parts:
        return (
            "yfinance returned no insider-transaction data for this "
            "ticker. Yahoo's mirror of Form 4 filings is sparse and may "
            "lag the EDGAR feed by days.",
            False,
        )
    return ("\n".join(parts), data_ok)


# --- Simulation helpers -----------------------------------------------------


def _gather_simulation_context(ticker: str) -> tuple[dict[str, Any], bool]:
    """Pull the numerical inputs the simulation needs from yfinance."""
    ctx: dict[str, Any] = {
        "last_price": None,
        "annual_vol": None,
        "history_days": 0,
        "vol_source": "unavailable",
        "notes": [],
    }
    yt = _safe_yf_ticker(ticker)
    if yt is None:
        ctx["notes"].append("yfinance is not available in this environment.")
        return ctx, False

    try:
        hist = yt.history(period="6mo", interval="1d")
    except Exception as exc:  # noqa: BLE001
        ctx["notes"].append(f"yfinance history fetch failed: {exc!r}")
        return ctx, False

    if hist is None or getattr(hist, "empty", True):
        ctx["notes"].append("yfinance returned an empty 6-month history.")
        return ctx, False

    try:
        closes = [float(x) for x in hist["Close"].tolist() if x and not math.isnan(x)]
    except Exception as exc:  # noqa: BLE001
        ctx["notes"].append(f"yfinance Close column unreadable: {exc!r}")
        return ctx, False

    if len(closes) < 20:
        ctx["notes"].append(
            f"only {len(closes)} usable closes returned — not enough history "
            "for a stable volatility estimate."
        )
        return ctx, False

    log_returns = [
        math.log(closes[i] / closes[i - 1])
        for i in range(1, len(closes))
        if closes[i - 1] > 0 and closes[i] > 0
    ]
    if len(log_returns) < 10:
        ctx["notes"].append("Too few valid log returns to estimate volatility.")
        return ctx, False

    daily_vol = statistics.pstdev(log_returns)
    annual_vol = daily_vol * math.sqrt(252)
    ctx["last_price"] = closes[-1]
    ctx["annual_vol"] = annual_vol
    ctx["history_days"] = len(closes)
    ctx["vol_source"] = "yfinance_close_to_close_6mo"
    return ctx, True


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return float("nan")
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return sorted_values[lo]
    frac = rank - lo
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac


def _monte_carlo_terminal_prices(
    *,
    last_price: float,
    annual_vol: float,
    annual_drift: float,
    trading_days: int,
    paths: int,
    rng: random.Random,
) -> list[float]:
    if last_price <= 0 or trading_days <= 0 or paths <= 0:
        return []
    dt = 1.0 / 252.0
    sigma = max(annual_vol, 1e-6)
    mu = annual_drift
    drift_step = (mu - 0.5 * sigma * sigma) * dt
    diffusion_step = sigma * math.sqrt(dt)
    terminals: list[float] = []
    for _ in range(paths):
        log_price = math.log(last_price)
        for _ in range(trading_days):
            z = rng.gauss(0.0, 1.0)
            log_price += drift_step + diffusion_step * z
        terminals.append(math.exp(log_price))
    terminals.sort()
    return terminals


def _factor_impact_breakdown(
    base_reports: dict[str, Any],
    *,
    macro_ctx_text: str = "",
    valuation_ctx_text: str = "",
) -> dict[str, dict[str, Any]]:
    def _has(key: str) -> bool:
        v = base_reports.get(key)
        return isinstance(v, str) and bool(v.strip())

    factors: dict[str, dict[str, Any]] = {
        "news_items": {
            "available": _has("news_report"),
            "source": "news_report",
            "drift_bps_per_year": 0,
            "note": (
                "Drawn from the news analyst report; impact is qualitative — "
                "no event-study calibration."
            ),
        },
        "macro_economics": {
            "available": _has("macro_report") or bool(macro_ctx_text),
            "source": "macro_report / yfinance sector metadata",
            "drift_bps_per_year": 0,
            "note": (
                "Macro themes (rates, FX, sector cycle). No live macro "
                "feed; views inherited from macro analyst when present."
            ),
        },
        "socio_economic": {
            "available": _has("sentiment_report"),
            "source": "sentiment_report (social analyst)",
            "drift_bps_per_year": 0,
            "note": (
                "Sentiment / social signals from the social analyst; "
                "treat as a coincident, not leading, indicator."
            ),
        },
        "technicals": {
            "available": _has("market_report"),
            "source": "market_report",
            "drift_bps_per_year": 0,
            "note": "Trend / momentum read from the market analyst.",
        },
        "fundamentals": {
            "available": _has("fundamentals_report"),
            "source": "fundamentals_report",
            "drift_bps_per_year": 0,
            "note": "Earnings, growth, balance-sheet view from fundamentals analyst.",
        },
        "sentiment": {
            "available": _has("sentiment_report"),
            "source": "sentiment_report",
            "drift_bps_per_year": 0,
            "note": "Same upstream artifact as socio_economic, surfaced separately.",
        },
        "idiosyncratic_company_risk": {
            "available": _has("fundamentals_report") or _has("valuation_report"),
            "source": "fundamentals_report / valuation_report",
            "drift_bps_per_year": 0,
            "note": (
                "Company-specific risk (litigation, key-person, "
                "single-product). Inferred only from upstream reports."
            ),
        },
    }
    return factors


def _scenario_label(prices: list[float]) -> dict[str, float]:
    if not prices:
        return {"bear": float("nan"), "base": float("nan"), "bull": float("nan")}
    return {
        "bear": _percentile(prices, 10),
        "base": _percentile(prices, 50),
        "bull": _percentile(prices, 90),
    }


def _percentile_bundle(prices: list[float]) -> dict[str, float]:
    if not prices:
        return {"p5": float("nan"), "p25": float("nan"), "p50": float("nan"),
                "p75": float("nan"), "p95": float("nan")}
    return {
        "p5": _percentile(prices, 5),
        "p25": _percentile(prices, 25),
        "p50": _percentile(prices, 50),
        "p75": _percentile(prices, 75),
        "p95": _percentile(prices, 95),
    }


def _round_price(x: float) -> float | None:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return None
    return round(float(x), 2)


def _round_dict(d: dict[str, float]) -> dict[str, float | None]:
    return {k: _round_price(v) for k, v in d.items()}


def run_simulation(
    *,
    ticker: str,
    trade_date: str,
    base_reports: dict[str, Any],
    config: dict[str, Any] | None = None,
    gather_override: Callable[[str], tuple[dict[str, Any], bool]] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Run the price-path simulation and return ``(structured, data_ok)``."""
    cfg = {**SIMULATION_DEFAULTS, **(config or {})}
    horizons = list(cfg.get("horizons") or SIMULATION_DEFAULTS["horizons"])
    paths = int(cfg.get("monte_carlo_paths") or SIMULATION_DEFAULTS["monte_carlo_paths"])
    seed, seed_source = _resolve_simulation_seed(
        cfg.get("random_seed", SIMULATION_DEFAULTS["random_seed"]),
        ticker=ticker,
        trade_date=trade_date,
    )
    include_factors = bool(cfg.get("include_factor_impacts", True))
    vol_pref = str(cfg.get("volatility_source") or "yfinance").lower()

    if gather_override is not None:
        ctx, ctx_ok = gather_override(ticker)
    else:
        ctx, ctx_ok = _gather_simulation_context(ticker)

    caveats: list[str] = [
        "This simulation is illustrative research output, not a forecast or trade signal.",
        "Geometric-Brownian-motion paths assume log-normal returns and constant volatility — real markets violate both. Annual drift is fixed at 0.0 (no risk-premium assumed); annual vol is taken from yfinance history when available, else a heuristic 30%.",
        "No options-implied vol, no live macro feed, no event-driven jumps.",
        f"Random seed source: {seed_source} (seed={seed}). With "
        "seed_source='random', running again will produce different "
        "percentile bands — that variability is the point. Heuristic "
        "bands MUST NOT be fed into stop/target as if calibrated.",
    ]
    method = "monte_carlo_gbm"
    use_heuristic = (vol_pref == "heuristic") or (not ctx_ok) or (ctx.get("annual_vol") is None)

    last_price = ctx.get("last_price")
    if last_price is None:
        method = "unavailable"
        return (
            {
                "method": method,
                "inputs": ctx,
                "horizons": {h: {"data_available": False} for h in horizons},
                "factor_impacts": (
                    _factor_impact_breakdown(base_reports) if include_factors else {}
                ),
                "caveats": caveats
                + [
                    "No last price was available — both Monte Carlo and "
                    "heuristic bands were skipped."
                ],
                "config": {
                    "horizons": horizons,
                    "monte_carlo_paths": paths,
                    "volatility_source": vol_pref,
                    "include_factor_impacts": include_factors,
                    "random_seed": seed,
                    "random_seed_source": seed_source,
                },
            },
            False,
        )

    if use_heuristic:
        annual_vol = _HEURISTIC_ANNUAL_VOL
        method = "heuristic_band"
        caveats.append(
            "Volatility input fell back to a fixed heuristic "
            f"({_HEURISTIC_ANNUAL_VOL:.0%} annualized) because yfinance "
            "history was unavailable or `volatility_source: heuristic` was set."
        )
    else:
        annual_vol = float(ctx["annual_vol"])

    rng = random.Random(seed)
    annual_drift = 0.0

    horizon_block: dict[str, Any] = {}
    for h in horizons:
        days = _HORIZON_TRADING_DAYS.get(h)
        if days is None:
            horizon_block[h] = {
                "data_available": False,
                "note": f"Unknown horizon {h!r}; supported: {list(_HORIZON_TRADING_DAYS)}.",
            }
            continue
        terminals = _monte_carlo_terminal_prices(
            last_price=float(last_price),
            annual_vol=annual_vol,
            annual_drift=annual_drift,
            trading_days=days,
            paths=paths,
            rng=rng,
        )
        if not terminals:
            horizon_block[h] = {"data_available": False, "trading_days": days}
            continue
        horizon_block[h] = {
            "data_available": True,
            "trading_days": days,
            "scenarios": _round_dict(_scenario_label(terminals)),
            "percentiles": _round_dict(_percentile_bundle(terminals)),
        }

    structured: dict[str, Any] = {
        "method": method,
        "inputs": {
            "last_price": _round_price(last_price),
            "annual_vol": (
                round(annual_vol, 4) if annual_vol is not None else None
            ),
            "vol_source": ctx.get("vol_source")
            if not use_heuristic
            else "heuristic_constant_30pct",
            "history_days": ctx.get("history_days"),
            "annual_drift": annual_drift,
            "trade_date": trade_date,
            "ticker": ticker,
        },
        "horizons": horizon_block,
        "factor_impacts": (
            _factor_impact_breakdown(base_reports) if include_factors else {}
        ),
        "caveats": caveats,
        "config": {
            "horizons": horizons,
            "monte_carlo_paths": paths,
            "volatility_source": vol_pref,
            "include_factor_impacts": include_factors,
            "random_seed": seed,
            "random_seed_source": seed_source,
        },
    }
    return structured, (method == "monte_carlo_gbm")


# --- Prompt builders --------------------------------------------------------


def _shared_system_prompt(role_label: str) -> str:
    return (
        f"You are the {role_label} on a research desk. You write a concise, "
        "well-structured Markdown report (3-6 short paragraphs or bullet "
        "blocks). You are explicit when data is missing or stale and you "
        "label any forward-looking statements as views, not predictions. "
        "You never give a buy/sell/hold recommendation; that decision sits "
        "with the trader and risk team. End with a one-line educational "
        "caveat.\n\n"
        "LANGUAGE POLICY: All analysis, headings, recommendations, "
        "reasoning, and final proposals MUST be written in English only. "
        "Do not include any Chinese, Japanese, Korean, or other non-English "
        "characters in the report. If you would like to cite a non-English "
        "source, translate the relevant passage to English in-line and "
        "keep only the English translation in the final output."
    )


def _options_user_prompt(ticker: str, trade_date: str, context: str, data_ok: bool) -> str:
    base = (
        f"Ticker: {ticker}\nAs-of date: {trade_date}\n\n"
        f"Options context (from yfinance):\n{context}\n\n"
    )
    if not data_ok:
        return base + (
            "Options data is UNAVAILABLE for this run. Produce a short "
            "report that (a) clearly notes the data gap up front in a "
            "'Data unavailable' section, (b) describes what an options "
            "analyst would normally look at (IV term structure, skew, "
            "open-interest concentration, upcoming-event-driven flow), "
            "and (c) ends with the educational caveat."
        )
    return base + (
        "Write an options-analyst section with: (1) what the nearest-"
        "expiry chain implies about positioning and implied volatility, "
        "(2) any obvious skew or OI concentration you can see in the "
        "snapshot, (3) caveats about the depth and freshness of this "
        "snapshot. End with the educational caveat."
    )


def _macro_user_prompt(
    ticker: str, trade_date: str, context: str, data_ok: bool, market_report: str
) -> str:
    market_excerpt = market_report[:2000] if isinstance(market_report, str) else ""
    base = (
        f"Ticker: {ticker}\nAs-of date: {trade_date}\n\n"
        f"Sector/country context (from yfinance):\n{context}\n\n"
        f"Existing market analyst report (excerpt):\n{market_excerpt}\n\n"
    )
    if not data_ok:
        return base + (
            "No structured macro data is available in this run. Write a "
            "macro section that opens with a 'Data unavailable' note, "
            "then sketches macro themes a human analyst would *normally* "
            "consider for this kind of name (rates, FX, sector cycle, "
            "regulation), explicitly flagging each as speculative. End "
            "with the educational caveat."
        )
    return base + (
        "Write a macro-analyst section that links the ticker's sector/"
        "country context to broad macro themes (rates, FX, growth, "
        "regulation). Be explicit about what you DON'T have data for "
        "(e.g. live rate prints, CPI). End with the educational caveat."
    )


def _valuation_user_prompt(
    ticker: str,
    trade_date: str,
    context: str,
    data_ok: bool,
    fundamentals_report: str,
) -> str:
    fundamentals_excerpt = (
        fundamentals_report[:2000] if isinstance(fundamentals_report, str) else ""
    )
    base = (
        f"Ticker: {ticker}\nAs-of date: {trade_date}\n\n"
        f"Valuation snapshot (from yfinance):\n{context}\n\n"
        f"Existing fundamentals analyst report (excerpt):\n{fundamentals_excerpt}\n\n"
    )
    if not data_ok:
        return base + (
            "Valuation multiples are UNAVAILABLE for this run. Write a "
            "section that opens with a 'Data unavailable' note, explains "
            "what an analyst would normally compare (PE / EV-EBITDA / "
            "PEG vs. sector peers and history), and ends with the "
            "educational caveat."
        )
    return base + (
        "Write a valuation-analyst section that interprets the multiples "
        "(P/E, P/B, P/S, EV/EBITDA, PEG) qualitatively and flags any "
        "that look stretched or depressed vs. typical ranges. Note that "
        "this is a single-vendor snapshot and may be stale. End with "
        "the educational caveat."
    )


def _congress_trading_user_prompt(
    ticker: str, trade_date: str, context: str, data_ok: bool
) -> str:
    base = (
        f"Ticker: {ticker}\nAs-of date: {trade_date}\n\n"
        f"Congressional-trading provider context:\n{context}\n\n"
    )
    if not data_ok:
        return base + (
            "Congressional STOCK Act filings are UNAVAILABLE for this "
            "run. Produce a structural-only section that:\n"
            " 1. Opens with a 'Data unavailable' note explaining no "
            "    provider is wired in (do NOT invent filings, names, or "
            "    transaction sizes — name no politicians).\n"
            " 2. Describes what a congressional-flow analyst NORMALLY "
            "    looks at: recent buys/sells filed via Periodic "
            "    Transaction Reports (PTRs), net buy/sell pressure on "
            "    the ticker, notable filers, recency of filings, and "
            "    party/committee composition.\n"
            " 3. Lists the caveats every reader must hold: PTRs may be "
            "    filed up to 45 days after the trade (often late), "
            "    transactions are reported in $1k-$50k size buckets "
            "    only, spousal/dependent trades are aggregated, and "
            "    third-party aggregators (Quiver, Capitol Trades) "
            "    differ in coverage.\n"
            " 4. Ends with the educational caveat."
        )
    return base + (
        "Write a congressional-trading-flow section that summarises "
        "(1) recent buys/sells by members of Congress in this ticker, "
        "(2) net buy/sell pressure and notable filers, (3) recency of "
        "the filings, and (4) all of the source caveats: 45-day filing "
        "delay, $1k-$50k size buckets, spousal aggregation, vendor "
        "coverage gaps. Do not infer political motivation. Do not "
        "fabricate names or trades. End with the educational caveat."
    )


def _whale_activity_user_prompt(
    ticker: str, trade_date: str, context: str, data_ok: bool
) -> str:
    base = (
        f"Ticker: {ticker}\nAs-of date: {trade_date}\n\n"
        f"Large-holder / volume context:\n{context}\n\n"
    )
    if not data_ok:
        return base + (
            "Whale / institutional / unusual-flow data is UNAVAILABLE "
            "for this run. Produce a structural-only section that:\n"
            " 1. Opens with a 'Data unavailable' note (do NOT invent "
            "    holders, block trades, or options whales).\n"
            " 2. Describes what a whale/flow analyst normally watches: "
            "    institutional ownership concentration and changes, "
            "    13F/13D/13G filings, dark-pool prints, unusual options "
            "    activity, and abnormal volume relative to ADV.\n"
            " 3. Lists the limitations: 13F discloses only long US "
            "    equity positions and lags ~45 days; dark-pool and "
            "    options-whale signals require paid feeds; volume "
            "    spikes can be benign (rebalances, ETF flows).\n"
            " 4. Ends with the educational caveat."
        )
    return base + (
        "Write a whale / large-holder / unusual-volume section that:\n"
        " - summarises the institutional-holder concentration we DO "
        "   have (yfinance top 5),\n"
        " - notes any volume anomaly (last vs. average) that the "
        "   provided snapshot makes visible,\n"
        " - explicitly labels what is NOT in scope here (no dark-pool "
        "   prints, no options whales, no real-time block trades, "
        "   only the public 13F-style aggregate)\n"
        " - flags 13F filings lag ~45 days and only cover long US "
        "   equity, so this is a stale, partial picture.\n"
        "Do not invent holders or block sizes. End with the educational "
        "caveat."
    )


def _insider_trading_user_prompt(
    ticker: str, trade_date: str, context: str, data_ok: bool
) -> str:
    base = (
        f"Ticker: {ticker}\nAs-of date: {trade_date}\n\n"
        f"Insider-transaction context:\n{context}\n\n"
    )
    if not data_ok:
        return base + (
            "Insider (officer/director Form 4) transactions are "
            "UNAVAILABLE for this run. Produce a structural-only "
            "section that:\n"
            " 1. Opens with a 'Data unavailable' note (do NOT invent "
            "    insiders, transaction sizes, or dates).\n"
            " 2. Describes what an insider-trading analyst normally "
            "    looks at: recent officer/director buys vs. sells, "
            "    transaction type (open-market vs. derivative grant "
            "    exercise), size relative to insider's holdings, and "
            "    recency.\n"
            " 3. Lists the caveats: 10b5-1 plans pre-schedule sells "
            "    and so reduce signal value of routine sales; "
            "    open-market BUYS by insiders carry more signal than "
            "    sells; Form 4 has a 2-business-day filing window so "
            "    feeds can lag; option exercises are not voluntary "
            "    purchases.\n"
            " 4. Ends with the educational caveat."
        )
    return base + (
        "Write an insider-trading section covering: (1) recent "
        "officer/director buys vs. sells using only the rows in the "
        "provided context, (2) transaction type (open-market, "
        "derivative exercise, etc. when present), (3) size and "
        "recency, (4) the 10b5-1 caveat for routine sales and the "
        "stronger signal of open-market buys, (5) the lag/coverage "
        "caveats of yfinance's Form 4 mirror. Do not invent rows. "
        "End with the educational caveat."
    )


def _simulation_user_prompt(
    ticker: str,
    trade_date: str,
    structured: dict[str, Any],
    data_ok: bool,
    base_reports: dict[str, Any],
) -> str:
    """Prompt the LLM to write a narrative around the structured numbers."""
    structured_json = json.dumps(structured, indent=2, default=str)
    excerpts: list[str] = []
    for key in (
        "market_report",
        "sentiment_report",
        "news_report",
        "fundamentals_report",
        "macro_report",
        "valuation_report",
    ):
        v = base_reports.get(key)
        if isinstance(v, str) and v.strip():
            excerpts.append(f"### {key} (excerpt)\n{v[:1200]}")
    excerpt_block = "\n\n".join(excerpts) if excerpts else "(no upstream reports were provided)"

    base = (
        f"Ticker: {ticker}\nAs-of date: {trade_date}\n\n"
        "Numerical simulation output (already computed — DO NOT change "
        "the numbers, only describe them):\n```json\n"
        f"{structured_json}\n```\n\n"
        "Upstream report excerpts you may reference:\n"
        f"{excerpt_block}\n\n"
    )
    if not data_ok:
        return base + (
            "The simulation ran in DEGRADED mode (heuristic volatility "
            "or missing inputs). Write a short report that:\n"
            "1. Opens with a 'Simulation degraded' note and lists the "
            "specific data gaps from the `caveats` array.\n"
            "2. Re-states the bear / base / bull and percentile bands "
            "*verbatim* from the JSON for each horizon present.\n"
            "3. Walks through which factors (news / macro / socio-economic / "
            "technicals / fundamentals / sentiment / idiosyncratic) "
            "the simulation could and could NOT incorporate, citing the "
            "`factor_impacts` block.\n"
            "4. Avoids any directional recommendation. End with a clear "
            "educational caveat."
        )
    return base + (
        "Write a scenario-research report (NOT a forecast and NOT a "
        "trade recommendation). It must:\n"
        "1. Restate the per-horizon bear / base / bull prices and the "
        "p5 / p25 / p50 / p75 / p95 percentiles verbatim from the JSON, "
        "horizon by horizon. Do not change any numbers.\n"
        "2. Translate each band into a plain-English range with explicit "
        "uncertainty language ('a roughly 50% range', 'a 90% range', etc.).\n"
        "3. For each factor in `factor_impacts`, write one sentence on "
        "what the simulation could draw from the upstream reports. Be "
        "honest when a factor was UNAVAILABLE.\n"
        "4. Note the modeling caveats from the `caveats` array (GBM "
        "assumptions, no jumps, no implied vol).\n"
        "5. Avoid any direct buy/sell/hold recommendation; this is "
        "research, not a trade signal. End with the educational caveat."
    )


# --- Runner -----------------------------------------------------------------


def _invoke_llm(llm: Any, system: str, user: str) -> str:
    """Invoke a langchain-style chat model and return a plain string."""
    try:
        msg = llm.invoke(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
        )
    except Exception as exc:  # noqa: BLE001
        return f"_(LLM call failed: {exc!r}. No report generated.)_"
    content = getattr(msg, "content", msg)
    if isinstance(content, list):
        content = "\n".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    text = str(content or "").strip()
    if not text:
        return "_(LLM returned an empty response.)_"
    if "educational" not in text.lower():
        text = text + "\n\n_" + _EDUCATIONAL_DISCLAIMER + "_"
    return text


def _gather_for(role: str, ticker: str) -> tuple[str, bool]:
    if role == "options":
        return _gather_options_context(ticker)
    if role == "macro":
        return _gather_macro_context(ticker)
    if role == "valuation":
        return _gather_valuation_context(ticker)
    if role == "congress_trading":
        return _gather_congress_trading_context(ticker)
    if role == "whale_activity":
        return _gather_whale_activity_context(ticker)
    if role == "insider_trading":
        return _gather_insider_trading_context(ticker)
    if role == "simulation":
        ctx, ok = _gather_simulation_context(ticker)
        text = (
            f"last_price={ctx.get('last_price')}, "
            f"annual_vol={ctx.get('annual_vol')}, "
            f"history_days={ctx.get('history_days')}, "
            f"vol_source={ctx.get('vol_source')}"
        )
        return (text, ok)
    return ("Unknown role.", False)


def _build_prompt(
    role: str,
    ticker: str,
    trade_date: str,
    context: str,
    data_ok: bool,
    base_reports: dict[str, Any],
) -> tuple[str, str]:
    if role == "options":
        return (
            _shared_system_prompt("derivatives / options analyst"),
            _options_user_prompt(ticker, trade_date, context, data_ok),
        )
    if role == "macro":
        return (
            _shared_system_prompt("macro analyst"),
            _macro_user_prompt(
                ticker,
                trade_date,
                context,
                data_ok,
                str(base_reports.get("market_report", "")),
            ),
        )
    if role == "valuation":
        return (
            _shared_system_prompt("valuation / equity-research analyst"),
            _valuation_user_prompt(
                ticker,
                trade_date,
                context,
                data_ok,
                str(base_reports.get("fundamentals_report", "")),
            ),
        )
    if role == "congress_trading":
        return (
            _shared_system_prompt("congressional-trading-flow analyst"),
            _congress_trading_user_prompt(ticker, trade_date, context, data_ok),
        )
    if role == "whale_activity":
        return (
            _shared_system_prompt("whale / large-holder flow analyst"),
            _whale_activity_user_prompt(ticker, trade_date, context, data_ok),
        )
    if role == "insider_trading":
        return (
            _shared_system_prompt("insider (Form 4) transactions analyst"),
            _insider_trading_user_prompt(ticker, trade_date, context, data_ok),
        )
    raise ValueError(f"Unknown custom role: {role}")


def resolve_provider(role: str, providers_cfg: dict[str, Any] | None) -> str:
    """Return the provider name configured for `role`."""
    if providers_cfg and role in providers_cfg:
        val = providers_cfg.get(role)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, dict):
            name = val.get("name")
            if isinstance(name, str) and name.strip():
                return name.strip()
    return DEFAULT_PROVIDERS.get(role, "")


def run_custom_agents(
    enabled_roles: list[str],
    ticker: str,
    trade_date: str,
    llm: Any,
    base_reports: dict[str, Any],
    *,
    gather_override: Callable[[str, str], tuple[str, bool]] | None = None,
    providers_cfg: dict[str, Any] | None = None,
    simulation_config: dict[str, Any] | None = None,
    simulation_gather_override: Callable[[str], tuple[dict[str, Any], bool]] | None = None,
) -> list[CustomAgentResult]:
    """Run each enabled custom role and return their reports."""
    results: list[CustomAgentResult] = []
    for role in enabled_roles:
        if role not in CUSTOM_ROLE_REGISTRY:
            continue
        report_key, title = CUSTOM_ROLE_REGISTRY[role]
        provider = resolve_provider(role, providers_cfg)

        if role == "simulation":
            structured, data_ok = run_simulation(
                ticker=ticker,
                trade_date=trade_date,
                base_reports=base_reports,
                config=simulation_config,
                gather_override=simulation_gather_override,
            )
            system = _shared_system_prompt("scenario simulation analyst")
            user = _simulation_user_prompt(
                ticker, trade_date, structured, data_ok, base_reports
            )
            text = _invoke_llm(llm, system, user)
            if not data_ok and "degraded" not in text.lower() and "data unavailable" not in text.lower():
                text = (
                    "> **Simulation degraded** — the volatility input fell "
                    "back to a heuristic or upstream price data was missing; "
                    "the bands below are conservative placeholders, not "
                    "calibrated estimates.\n\n" + text
                )
            results.append(
                CustomAgentResult(
                    role=role,
                    report_key=report_key,
                    title=title,
                    text=text,
                    data_available=data_ok,
                    provider=provider,
                    structured=structured,
                )
            )
            continue

        if gather_override is not None:
            context, data_ok = gather_override(role, ticker)
        else:
            context, data_ok = _gather_for(role, ticker)
        system, user = _build_prompt(
            role, ticker, trade_date, context, data_ok, base_reports
        )
        text = _invoke_llm(llm, system, user)
        if not data_ok and "data unavailable" not in text.lower():
            text = (
                "> **Data unavailable** — the upstream feed returned no "
                "data for this role; the section below is a structural "
                "placeholder, not analysis of live data.\n\n" + text
            )
        results.append(
            CustomAgentResult(
                role=role,
                report_key=report_key,
                title=title,
                text=text,
                data_available=data_ok,
                provider=provider,
            )
        )
    return results
