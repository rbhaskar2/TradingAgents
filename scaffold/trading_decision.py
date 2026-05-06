"""Trading Decision Layer — read-only research planner.

Consumes per-ticker run outputs (final_state, agent reports, structured
decision payloads, optional simulation/Alpaca blocks) and produces a
structured trade plan as both JSON and a compact Markdown card.

This module never places trades, never talks to a broker, and never
fabricates historical performance. It runs after the agent graph is
done and only reads what is already in memory or on disk.

Education / research only — not financial advice.

Conceptual flow
---------------

    run.py / run_one_go.py / web_app.py
        │
        ▼
    final_state, decision, reports, simulation, alpaca   (already in memory)
        │
        ▼
    build_trade_plan(...)        ← deterministic scoring + risk gates
        │
        ├─ render_markdown_card(plan)      → compact card embedded in report
        └─ json.dumps(plan)                → sidecar JSON for downstream tools

Public API
----------

    DecisionConfig                  knob bag for thresholds / sizing caps
    TradePlan                       dict-like result (see ``build_trade_plan``)
    build_trade_plan(...)           main entry point
    render_markdown_card(plan)      → Markdown
    write_trade_plan(plan, path)    → JSON sidecar
    decision_from_run_payload(...)  convenience wrapper for run.py payloads

Backtest support is intentionally a *placeholder* — the plan carries
``backtest.status = "not_run"`` and an interface stub. We do not invent
historical performance.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

# Phase 1 — pull in the shared provenance schema and holdings / event
# helpers. The imports try the in-package path first, then the bare
# ``scaffold.<module>`` path so we work from both ``cd scaffold``
# layouts and full-package usage.
try:
    from provenance import (  # type: ignore[import-not-found]
        DataProvenance,
        PROVENANCE_SCHEMA_VERSION,
        make_provenance,
        unknown_provenance,
    )
    from holdings import (  # type: ignore[import-not-found]
        DEFAULT_SECTOR_WEIGHT_CAP_PCT,
        DEFAULT_TICKER_WEIGHT_CAP_PCT,
        FIT_UNKNOWN,
        Portfolio,
        assess_portfolio_fit,
        load_holdings_csv,
    )
    from event_calendar import (  # type: ignore[import-not-found]
        EventCalendar,
        build_calendar_from_dict,
        unavailable_calendar,
    )
    # Phase 3 — institutional research controls. All read-only.
    from tca import (  # type: ignore[import-not-found]
        TCAConfig,
        estimate_tca,
    )
    from liquidity import (  # type: ignore[import-not-found]
        LiquidityConfig,
        assess_liquidity,
    )
    from risk_model import (  # type: ignore[import-not-found]
        build_risk_report,
    )
    from backtest import (  # type: ignore[import-not-found]
        not_run_event_study,
    )
    from walk_forward import (  # type: ignore[import-not-found]
        not_applicable_walk_forward,
    )
    from audit_trail import (  # type: ignore[import-not-found]
        build_audit_block,
    )
    from institutional_readiness import (  # type: ignore[import-not-found]
        evaluate_readiness,
    )
except ImportError:  # pragma: no cover — non-flat import path
    from scaffold.provenance import (  # type: ignore[no-redef]
        DataProvenance,
        PROVENANCE_SCHEMA_VERSION,
        make_provenance,
        unknown_provenance,
    )
    from scaffold.holdings import (  # type: ignore[no-redef]
        DEFAULT_SECTOR_WEIGHT_CAP_PCT,
        DEFAULT_TICKER_WEIGHT_CAP_PCT,
        FIT_UNKNOWN,
        Portfolio,
        assess_portfolio_fit,
        load_holdings_csv,
    )
    from scaffold.event_calendar import (  # type: ignore[no-redef]
        EventCalendar,
        build_calendar_from_dict,
        unavailable_calendar,
    )
    from scaffold.tca import (  # type: ignore[no-redef]
        TCAConfig,
        estimate_tca,
    )
    from scaffold.liquidity import (  # type: ignore[no-redef]
        LiquidityConfig,
        assess_liquidity,
    )
    from scaffold.risk_model import (  # type: ignore[no-redef]
        build_risk_report,
    )
    from scaffold.backtest import (  # type: ignore[no-redef]
        not_run_event_study,
    )
    from scaffold.walk_forward import (  # type: ignore[no-redef]
        not_applicable_walk_forward,
    )
    from scaffold.audit_trail import (  # type: ignore[no-redef]
        build_audit_block,
    )
    from scaffold.institutional_readiness import (  # type: ignore[no-redef]
        evaluate_readiness,
    )

# Bumped for Phase 1: confidence components are now structured records,
# portfolio_fit / event_calendar / provenance fields are added, and
# render_markdown_card emits a Confidence breakdown table.
TRADE_PLAN_SCHEMA_VERSION = "trading-decision/v2"


# ---------------------------------------------------------------------------
# Public labels — exposed so tests and external consumers can import them.
# ---------------------------------------------------------------------------

SIGNAL_STRONG_BUY = "Strong Buy"
SIGNAL_BUY = "Buy"
SIGNAL_WATCHLIST = "Watchlist"
SIGNAL_HOLD = "Hold"
SIGNAL_TRIM = "Trim"
SIGNAL_AVOID = "Avoid"

VALID_SIGNALS = (
    SIGNAL_STRONG_BUY,
    SIGNAL_BUY,
    SIGNAL_WATCHLIST,
    SIGNAL_HOLD,
    SIGNAL_TRIM,
    SIGNAL_AVOID,
)

STATUS_TRADE = "Trade candidate"
STATUS_WATCHLIST = "Watchlist"
STATUS_DO_NOT_TRADE = "Do not trade"
STATUS_NEEDS_DATA = "Needs data"

# We never place orders. This banner is embedded everywhere so a casual
# reader of either the JSON or the Markdown can't miss it.
DISCLAIMER = (
    "Research only — not financial advice. The Trading Decision Layer "
    "produces a read-only research plan. No orders are placed; no broker "
    "is contacted. Validate every input before acting on it."
)


@dataclass
class DecisionConfig:
    """Tunable thresholds for the decision layer.

    All defaults bias toward conservative position sizing so a casual
    user who runs the scaffold without configuring this module gets a
    safe baseline. Override via YAML ``trading_decision:`` block or the
    CLI / UI knobs.
    """

    max_position_pct: float = 3.0           # cap on portfolio %
    max_risk_per_trade_pct: float = 0.5     # cap on risk per trade %
    min_reward_risk: float = 1.5            # required R:R for Trade candidate
    confidence_strong_buy: int = 75
    confidence_buy: int = 60
    confidence_watchlist: int = 45
    follow_up_days: int = 7
    # Penalty (in confidence points) when bull/bear or risk debate disagree.
    disagreement_penalty: int = 15
    # Penalty when data is stale or unavailable.
    stale_data_penalty: int = 10
    # Minimum fraction below current price to default the stop level when
    # the agents didn't specify one. 0.06 = 6% protective stop.
    default_stop_pct: float = 0.06
    # Default target = 2x risk → ratio 2.0 unless agents say otherwise.
    default_target_multiple: float = 2.0
    # Phase-0 hardening: when stop / target are derived from the
    # heuristic bracket (no structured agent input), the plan gets
    # ``risk_reward_status="heuristic"`` and is demoted to Watchlist
    # unless this flag is True. Default: require structured R:R.
    allow_heuristic_rr_for_trade: bool = False
    # ----- Phase 1 knobs -----
    # Path to a holdings CSV. Empty = no holdings → portfolio_fit
    # is reported as ``unknown`` (never silently zero).
    portfolio_holdings_csv: str = ""
    # Concentration thresholds (percent of portfolio).
    ticker_weight_cap_pct: float = DEFAULT_TICKER_WEIGHT_CAP_PCT
    sector_weight_cap_pct: float = DEFAULT_SECTOR_WEIGHT_CAP_PCT
    # Days within ``as_of`` an event must fall to count as near-dated.
    event_window_days: int = 7
    # Penalty (in confidence points) when a near-date confirmed catalyst
    # event is detected. Smaller penalty when only the calendar is
    # unavailable (we don't know either way).
    catalyst_near_event_penalty: int = 10
    catalyst_unavailable_penalty: int = 3
    # Penalty when portfolio_fit reports concentration_risk.
    concentration_risk_penalty: int = 8
    # Confidence component weights — exposed so tests / docs can verify
    # the math. Each weight is the maximum (positive) magnitude that
    # component can move confidence by. Weights are *advisory* — the
    # actual scoring engine uses the per-component logic in
    # ``_score_confidence_components``.
    confidence_weight_signal_strength: int = 75
    confidence_weight_data_freshness: int = 8
    confidence_weight_agent_agreement: int = 7
    confidence_weight_risk_reward: int = 10
    confidence_weight_price_availability: int = 13
    confidence_weight_catalyst_uncertainty: int = 10
    confidence_weight_portfolio_fit: int = 8

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_yaml_block(cls, block: dict[str, Any] | None) -> "DecisionConfig":
        """Construct from a YAML ``trading_decision:`` block.

        Unknown keys are silently ignored — the caller is responsible for
        validation; we never want a typo in YAML to crash a real run.
        """
        if not block:
            return cls()
        kwargs: dict[str, Any] = {}
        for f in cls.__dataclass_fields__:
            if f in block and block[f] is not None:
                kwargs[f] = block[f]
        return cls(**kwargs)


# ---------------------------------------------------------------------------
# Helpers — text mining the agent reports
# ---------------------------------------------------------------------------

_BUY_RE = re.compile(r"\bbuy\b", re.IGNORECASE)
_SELL_RE = re.compile(r"\b(sell|short)\b", re.IGNORECASE)
_HOLD_RE = re.compile(r"\bhold\b", re.IGNORECASE)


def _coerce_price(value: Any) -> float | None:
    """Coerce a value to a positive float. Returns None on failure."""
    if value is None or value == "":
        return None
    try:
        f = float(str(value).replace(",", "").replace("$", "").strip())
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or f <= 0:
        return None
    return f


# Phase-0 hardening: regex-extracted free-text "current price" is no
# longer a sizing input. We still keep a structured-price coercion for
# numeric fields produced by the simulation/Alpaca payloads, but the
# planner refuses to invent an entry/stop/target when the only possible
# price source is "the first dollar number that appears in agent prose".


def _normalize_signal_string(s: Any) -> str:
    """Map free-form trader/risk-judge language to a canonical signal."""
    if not isinstance(s, str):
        return ""
    text = s.strip().upper()
    # Direct hits — many agent prompts already emit these labels.
    direct = {
        "STRONG BUY": SIGNAL_STRONG_BUY,
        "BUY": SIGNAL_BUY,
        "WATCHLIST": SIGNAL_WATCHLIST,
        "HOLD": SIGNAL_HOLD,
        "TRIM": SIGNAL_TRIM,
        "REDUCE": SIGNAL_TRIM,
        "AVOID": SIGNAL_AVOID,
        "SELL": SIGNAL_TRIM,
        "DO NOT TRADE": SIGNAL_AVOID,
    }
    for k, v in direct.items():
        if text == k or text.startswith(k + " ") or text.endswith(" " + k):
            return v
    # Free-form: search for the first canonical label inside the text.
    for k, v in direct.items():
        if k in text:
            return v
    return ""


def _extract_decision_signal(decision: Any) -> str:
    """Pull a canonical signal out of whatever shape `decision` has."""
    if isinstance(decision, dict):
        for key in ("signal", "rating", "recommendation", "decision"):
            v = decision.get(key)
            sig = _normalize_signal_string(v if isinstance(v, str) else "")
            if sig:
                return sig
        # The structured Trader output sometimes nests under "trade_decision".
        nested = decision.get("trade_decision") or decision.get("final_trade_decision")
        if isinstance(nested, str):
            return _normalize_signal_string(nested)
    if isinstance(decision, str):
        return _normalize_signal_string(decision)
    return ""


def _bullets_from_text(text: str, limit: int = 5) -> list[str]:
    """Pull leading bullets / bolded sentences from a report.

    Markdown-style ``- `` and ``* `` lines and bolded one-liners are the
    most common rationale shapes in the upstream prompts. We extract up
    to `limit` of them, trimmed.
    """
    if not text:
        return []
    out: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(("- ", "* ", "• ")):
            out.append(line[2:].strip(" *_`"))
        elif line.startswith("**") and line.endswith("**") and len(line) > 4:
            out.append(line.strip("*").strip())
        if len(out) >= limit:
            break
    return out


def _agent_agreement(reports: dict[str, Any]) -> tuple[str, list[str]]:
    """Score bull/bear and risk-team agreement.

    Returns a tuple ``(label, notes)`` where label ∈
    ``{"agree", "mixed", "disagree", "unknown"}``. Notes is a list of
    human-readable bullets describing what the debate states said.
    """
    notes: list[str] = []
    agreement_score = 0  # +1 each clearly bullish, -1 each clearly bearish
    seen = 0

    for state_key in ("investment_debate_state", "risk_debate_state"):
        state = reports.get(state_key)
        if not isinstance(state, dict):
            continue
        for sub_key, sub_val in state.items():
            if not isinstance(sub_val, str) or not sub_val.strip():
                continue
            seen += 1
            # Tally directional language at coarse granularity. We only
            # care whether the section reads net-bullish / net-bearish /
            # mixed — not the precise sentiment score.
            buys = len(_BUY_RE.findall(sub_val))
            sells = len(_SELL_RE.findall(sub_val))
            if buys > sells:
                agreement_score += 1
                notes.append(f"`{state_key}.{sub_key}` reads net-bullish")
            elif sells > buys:
                agreement_score -= 1
                notes.append(f"`{state_key}.{sub_key}` reads net-bearish")
            else:
                notes.append(f"`{state_key}.{sub_key}` is mixed/neutral")

    if seen == 0:
        return "unknown", notes
    if agreement_score == seen:
        return "agree", notes
    if agreement_score == -seen:
        return "agree", notes  # unanimous bearish is also "agreement"
    if abs(agreement_score) <= 1 and seen >= 3:
        return "disagree", notes
    return "mixed", notes


def _data_freshness(trade_date: str, run_date: date | None = None) -> dict[str, Any]:
    """Best-effort age check on the trade_date we reasoned over."""
    today = run_date or date.today()
    out: dict[str, Any] = {"trade_date": trade_date, "checked_at": today.isoformat()}
    try:
        td = date.fromisoformat(trade_date)
    except (TypeError, ValueError):
        out["age_days"] = None
        out["status"] = "unknown"
        return out
    age = (today - td).days
    out["age_days"] = age
    if age < 0:
        out["status"] = "future"  # forward-looking dry-run / smoke test
    elif age <= 2:
        out["status"] = "fresh"
    elif age <= 14:
        out["status"] = "recent"
    else:
        out["status"] = "stale"
    return out


# ---------------------------------------------------------------------------
# Risk manager — the heart of the layer
# ---------------------------------------------------------------------------


@dataclass
class _RiskInputs:
    signal: str
    confidence: int
    current_price: float | None
    entry_zone: tuple[float, float] | None
    stop_level: float | None
    target_zone: tuple[float, float] | None
    agreement: str
    freshness: dict[str, Any]
    catalysts: list[str]
    risk_flags: list[str]


def _bracket_around(price: float, *, low_pct: float, high_pct: float) -> tuple[float, float]:
    """Return a low/high bracket around price using fractional pcts.

    e.g. ``_bracket_around(100, low_pct=0.02, high_pct=0.04)`` → ``(98.0, 104.0)``.
    """
    return (round(price * (1 - low_pct), 2), round(price * (1 + high_pct), 2))


def _reward_risk_ratio(
    current: float | None,
    stop: float | None,
    target: float | None,
) -> float | None:
    """Standard R:R as ``(target - entry) / (entry - stop)`` (long bias).

    Returns None when any leg is missing or the math degenerates (zero
    risk = infinite ratio = nonsense).
    """
    if current is None or stop is None or target is None:
        return None
    if stop >= current or target <= current:
        return 0.0
    risk = current - stop
    reward = target - current
    if risk <= 0:
        return None
    return round(reward / risk, 2)


def _apply_risk_gates(
    cfg: DecisionConfig,
    inp: _RiskInputs,
    *,
    rr_structured: bool = False,
) -> tuple[str, str, list[str], int, float, float, float | None]:
    """Apply the risk-manager rule set.

    Returns ``(signal, status, gate_notes, confidence_after_penalties,
    max_position_pct, max_risk_per_trade_pct, reward_risk_ratio)``.

    The rules are intentionally simple, deterministic, and conservative:

    1. Missing current price → ``Needs data`` (never recommend a trade).
    2. Stale data → confidence penalty.
    3. Disagreement → confidence penalty.
    4. R:R below threshold → demote to Watchlist regardless of signal.
    5. Cap position size and per-trade risk to configured maxima.
    """
    notes: list[str] = []
    sig = inp.signal or SIGNAL_HOLD
    conf = max(0, min(100, int(inp.confidence)))

    # --- Rule 1: missing current price → cannot size a trade ---
    if inp.current_price is None:
        notes.append("No current/reference price found — gating to Needs data.")
        return (
            sig,
            STATUS_NEEDS_DATA,
            notes,
            conf,
            0.0,                       # cannot recommend any size
            0.0,                       # cannot recommend any risk
            None,
        )

    # --- Rule 2: stale data penalty ---
    if inp.freshness.get("status") == "stale":
        conf = max(0, conf - cfg.stale_data_penalty)
        notes.append(
            f"Data is stale (age={inp.freshness.get('age_days')}d) — "
            f"confidence -{cfg.stale_data_penalty}."
        )

    # --- Rule 3: disagreement penalty ---
    if inp.agreement == "disagree":
        conf = max(0, conf - cfg.disagreement_penalty)
        notes.append(
            f"Agent debates disagree — confidence -{cfg.disagreement_penalty}."
        )
    elif inp.agreement == "mixed":
        conf = max(0, conf - cfg.disagreement_penalty // 2)
        notes.append(
            f"Agent debates mixed — confidence -{cfg.disagreement_penalty // 2}."
        )

    # --- Compute a reward/risk ratio from whatever zones we have ---
    entry_mid = inp.current_price
    if inp.entry_zone:
        entry_mid = sum(inp.entry_zone) / 2

    target_mid: float | None = None
    if inp.target_zone:
        target_mid = sum(inp.target_zone) / 2
    rr = _reward_risk_ratio(entry_mid, inp.stop_level, target_mid)

    # --- Rule 4: insufficient R:R demotes to Watchlist ---
    rr_below = rr is not None and rr < cfg.min_reward_risk
    if rr_below and sig in (SIGNAL_STRONG_BUY, SIGNAL_BUY):
        notes.append(
            f"Reward/risk {rr} < min {cfg.min_reward_risk} — "
            f"demoted from {sig} to Watchlist."
        )
        sig = SIGNAL_WATCHLIST

    # --- Rule 5: position / risk caps ---
    cap_pos = float(cfg.max_position_pct)
    cap_risk = float(cfg.max_risk_per_trade_pct)
    # Lower-confidence ideas get a smaller cap. Linear taper.
    confidence_factor = max(0.25, conf / 100.0)
    sized_pos = round(cap_pos * confidence_factor, 2)
    sized_risk = round(cap_risk * confidence_factor, 3)
    if sized_pos < cap_pos:
        notes.append(
            f"Position cap scaled by confidence: {sized_pos}% (max {cap_pos}%)."
        )
    if sized_risk < cap_risk:
        notes.append(
            f"Risk cap scaled by confidence: {sized_risk}% (max {cap_risk}%)."
        )

    # --- Final status ---
    if sig == SIGNAL_AVOID:
        status = STATUS_DO_NOT_TRADE
    elif sig in (SIGNAL_TRIM, SIGNAL_HOLD):
        # Trim/Hold are advisory only — not buy candidates.
        status = STATUS_DO_NOT_TRADE if sig == SIGNAL_TRIM else STATUS_WATCHLIST
    elif sig == SIGNAL_WATCHLIST:
        status = STATUS_WATCHLIST
    elif sig in (SIGNAL_BUY, SIGNAL_STRONG_BUY):
        # A trade candidate must clear the R:R bar AND have a positive
        # ratio (i.e. we actually computed one).
        if rr is None:
            notes.append(
                "Could not compute reward/risk — keeping on watchlist."
            )
            status = STATUS_WATCHLIST
        elif rr < cfg.min_reward_risk:
            status = STATUS_WATCHLIST
        else:
            status = STATUS_TRADE
    else:
        status = STATUS_WATCHLIST

    return sig, status, notes, conf, sized_pos, sized_risk, rr


# ---------------------------------------------------------------------------
# Catalysts / risk flag extraction (cheap + deterministic)
# ---------------------------------------------------------------------------

_CATALYST_PATTERNS = (
    ("earnings", r"\bearnings\b|\bEPS\b|\bguidance\b"),
    ("dividend", r"\bdividend\b|\bex-?date\b"),
    ("buyback", r"\bbuyback\b|\brepurchase\b"),
    ("product", r"\bproduct (launch|release)\b|\blaunch\b"),
    ("regulatory", r"\bSEC\b|\bFDA\b|\bregulatory\b|\bantitrust\b"),
    ("macro", r"\bFOMC\b|\bCPI\b|\bGDP\b|\binflation\b|\brates?\b"),
)

_RISK_FLAG_PATTERNS = (
    ("earnings_uncertainty", r"\bearnings (this|next) week|earnings on\b"),
    ("guidance_cut", r"\bcut guidance|lower(ed)? guidance|missed (estimates|expectations)\b"),
    ("downgrade", r"\bdowngrade|downgraded\b"),
    ("litigation", r"\blawsuit|litigation|investigation\b"),
    ("dilution", r"\bdilution|secondary offering|share offering\b"),
    ("liquidity", r"\bthin volume|illiquid|low (daily )?volume\b"),
)


def _scan_patterns(
    text: str, patterns: tuple[tuple[str, str], ...]
) -> list[str]:
    if not text:
        return []
    out: list[str] = []
    for label, pat in patterns:
        if re.search(pat, text, flags=re.IGNORECASE):
            out.append(label)
    return out


def _aggregate_text(reports: dict[str, Any]) -> str:
    """Concatenate the textual report bodies into one search blob."""
    parts: list[str] = []
    for k in (
        "market_report", "sentiment_report", "news_report",
        "fundamentals_report", "macro_report", "options_report",
        "valuation_report", "investment_plan", "trader_investment_plan",
        "final_trade_decision",
    ):
        v = reports.get(k)
        if isinstance(v, str) and v.strip():
            parts.append(v)
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Confidence scoring
# ---------------------------------------------------------------------------


@dataclass
class ConfidenceComponent:
    """One contributor to the final confidence score.

    Phase 1 surfaces every component as a *structured* record (rather
    than a free-form ``"+5: structured price"`` string) so reports can
    render a Confidence Breakdown table and tests can assert the
    arithmetic component-by-component.

    * ``name`` — short identifier (e.g. ``signal_strength``).
    * ``label`` — human-readable label.
    * ``contribution`` — points added (or subtracted) to the running
      score. Sum of these (clamped to [0,100]) yields the final score.
    * ``max_weight`` — the maximum positive contribution this component
      can make per ``DecisionConfig``. Helpful for normalising to a
      "% of headroom" view in the UI.
    * ``status`` — one of ``ok|partial|missing|penalty|unknown``.
    * ``reason`` — short explanation. Never a function of text length.
    """

    name: str
    label: str
    contribution: int
    max_weight: int
    status: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _component(
    name: str, label: str, contribution: int, max_weight: int,
    status: str, reason: str,
) -> ConfidenceComponent:
    return ConfidenceComponent(
        name=name, label=label, contribution=int(contribution),
        max_weight=int(max_weight), status=status, reason=reason,
    )


def _score_confidence_components(
    cfg: DecisionConfig,
    signal: str,
    decision: Any,
    *,
    structured_price: bool,
    structured_rr: bool,
    agreement: str,
    freshness_status: str,
    catalyst_status: str,
    portfolio_fit_status: str,
) -> tuple[int, list[ConfidenceComponent]]:
    """Build a list of structured confidence components and a final 0-100 score.

    ``catalyst_status`` ∈ ``{"ok_no_event", "near_event", "text_only", "unavailable"}``.
    ``portfolio_fit_status`` ∈ ``{"ok", "concentration_risk", "new_position", "unknown"}``.
    """
    components: list[ConfidenceComponent] = []

    # 1. Signal strength — base score per canonical label.
    if signal == SIGNAL_AVOID:
        components.append(_component(
            "signal_strength", "Signal strength", 30,
            cfg.confidence_weight_signal_strength,
            "ok", "Signal=Avoid → confidence pinned at 30 (the label is the signal).",
        ))
        return 30, components
    if signal in (SIGNAL_HOLD, SIGNAL_TRIM):
        components.append(_component(
            "signal_strength", "Signal strength", 40,
            cfg.confidence_weight_signal_strength,
            "ok", f"Signal={signal} → confidence pinned at 40 (advisory only).",
        ))
        return 40, components

    base = {
        SIGNAL_STRONG_BUY: cfg.confidence_strong_buy + 5,
        SIGNAL_BUY: cfg.confidence_buy + 5,
        SIGNAL_WATCHLIST: cfg.confidence_watchlist,
    }.get(signal, 50)
    components.append(_component(
        "signal_strength", "Signal strength", base,
        cfg.confidence_weight_signal_strength,
        "ok", f"Base confidence for signal={signal}: {base}.",
    ))

    # 2. Structured decision payload (counts toward signal_strength
    #    too, but tracked separately so the UI can show the bonus).
    if isinstance(decision, dict) and decision.get("signal"):
        components.append(_component(
            "structured_decision", "Structured decision payload", 5, 5,
            "ok", "+5: decision.signal field present.",
        ))
    else:
        components.append(_component(
            "structured_decision", "Structured decision payload", -3, 5,
            "missing", "-3: signal extracted from text — no structured payload.",
        ))

    # 3. Price availability.
    if structured_price:
        components.append(_component(
            "price_availability", "Price availability",
            cfg.confidence_weight_price_availability // 2,
            cfg.confidence_weight_price_availability,
            "ok", "Reference price available from a structured source.",
        ))
    else:
        components.append(_component(
            "price_availability", "Price availability",
            -cfg.confidence_weight_price_availability,
            cfg.confidence_weight_price_availability,
            "missing", "No structured reference price — sizing cannot be trusted.",
        ))

    # 4. Risk-reward validity.
    if structured_rr:
        components.append(_component(
            "risk_reward_validity", "Risk/reward validity",
            cfg.confidence_weight_risk_reward // 2,
            cfg.confidence_weight_risk_reward,
            "ok", "Entry/stop/target are structured (e.g. simulation bands).",
        ))
    else:
        components.append(_component(
            "risk_reward_validity", "Risk/reward validity",
            -(cfg.confidence_weight_risk_reward // 2),
            cfg.confidence_weight_risk_reward,
            "partial", "Entry/stop/target derived from heuristic bracket.",
        ))

    # 5. Agent agreement.
    if agreement == "agree":
        components.append(_component(
            "agent_agreement", "Agent agreement",
            cfg.confidence_weight_agent_agreement,
            cfg.confidence_weight_agent_agreement,
            "ok", "Bull/bear and risk debates agree.",
        ))
    elif agreement == "disagree":
        components.append(_component(
            "agent_agreement", "Agent agreement", 0,
            cfg.confidence_weight_agent_agreement,
            "penalty", "Disagreement penalty applied later in risk gates.",
        ))
    elif agreement == "mixed":
        components.append(_component(
            "agent_agreement", "Agent agreement", 0,
            cfg.confidence_weight_agent_agreement,
            "partial", "Mixed-debate penalty applied later in risk gates.",
        ))
    else:
        components.append(_component(
            "agent_agreement", "Agent agreement", -2,
            cfg.confidence_weight_agent_agreement,
            "missing", "No debate states present to corroborate the call.",
        ))

    # 6. Data freshness.
    if freshness_status == "fresh":
        components.append(_component(
            "data_freshness", "Data freshness",
            cfg.confidence_weight_data_freshness // 2,
            cfg.confidence_weight_data_freshness,
            "ok", "Data is fresh (≤2 days).",
        ))
    elif freshness_status == "stale":
        components.append(_component(
            "data_freshness", "Data freshness", 0,
            cfg.confidence_weight_data_freshness,
            "penalty", "Stale-data penalty applied later in risk gates.",
        ))
    elif freshness_status == "unknown":
        components.append(_component(
            "data_freshness", "Data freshness", -3,
            cfg.confidence_weight_data_freshness,
            "unknown", "trade_date could not be parsed — freshness unknown.",
        ))
    else:
        components.append(_component(
            "data_freshness", "Data freshness", 0,
            cfg.confidence_weight_data_freshness,
            "ok", f"Freshness status: {freshness_status}.",
        ))

    # 7. Catalyst uncertainty — Phase 1 expands the buckets:
    #    * confirmed near event → full penalty
    #    * text-only mention (Phase-0 behaviour) → smaller penalty
    #    * calendar unavailable → small "we don't know" penalty
    #    * calendar present, no near event → no penalty
    if catalyst_status == "near_event":
        components.append(_component(
            "catalyst_uncertainty", "Catalyst uncertainty",
            -cfg.catalyst_near_event_penalty,
            cfg.confidence_weight_catalyst_uncertainty,
            "penalty", "Near-date confirmed catalyst event — outcome uncertain.",
        ))
    elif catalyst_status == "text_only":
        components.append(_component(
            "catalyst_uncertainty", "Catalyst uncertainty", -5,
            cfg.confidence_weight_catalyst_uncertainty,
            "partial", "Text-only catalyst mention (no confirmed date).",
        ))
    elif catalyst_status == "unavailable":
        components.append(_component(
            "catalyst_uncertainty", "Catalyst uncertainty",
            -cfg.catalyst_unavailable_penalty,
            cfg.confidence_weight_catalyst_uncertainty,
            "unknown", "Event calendar unavailable — uncertainty cannot be ruled out.",
        ))
    else:  # ok_no_event
        components.append(_component(
            "catalyst_uncertainty", "Catalyst uncertainty", 0,
            cfg.confidence_weight_catalyst_uncertainty,
            "ok", "No near-date catalyst events on the calendar.",
        ))

    # 8. Portfolio fit.
    if portfolio_fit_status == "concentration_risk":
        components.append(_component(
            "portfolio_fit", "Portfolio fit",
            -cfg.concentration_risk_penalty,
            cfg.confidence_weight_portfolio_fit,
            "penalty", "Holding/sector concentration above configured cap.",
        ))
    elif portfolio_fit_status == "ok":
        components.append(_component(
            "portfolio_fit", "Portfolio fit", 2,
            cfg.confidence_weight_portfolio_fit,
            "ok", "Existing position is within concentration caps.",
        ))
    elif portfolio_fit_status == "new_position":
        components.append(_component(
            "portfolio_fit", "Portfolio fit", 0,
            cfg.confidence_weight_portfolio_fit,
            "ok", "Ticker not currently held — adds diversification.",
        ))
    else:  # unknown
        components.append(_component(
            "portfolio_fit", "Portfolio fit", 0,
            cfg.confidence_weight_portfolio_fit,
            "unknown", "No holdings provided — portfolio fit unknown.",
        ))

    score = sum(c.contribution for c in components)
    final = max(0, min(100, score))
    return final, components


def _score_confidence(
    cfg: DecisionConfig,
    signal: str,
    reports: dict[str, Any],
    decision: Any,
    *,
    structured_price: bool,
    structured_rr: bool,
    agreement: str,
    freshness_status: str,
    catalyst_uncertainty: bool,
) -> tuple[int, list[str]]:
    """Build confidence (0–100) from STRUCTURED components only.

    Phase-0 hardening: we no longer reward verbose agent prose. A
    long ``market_report`` field tells us nothing about the quality of
    the signal — the LLM just kept talking. Confidence is now a sum of
    deterministic, structured signals plus a per-component reason
    string so a reader can see exactly why a plan got 67 instead of 72.

    Components contributing to confidence:
      * Final signal strength (base score per canonical label).
      * Structured decision payload (`decision.signal` is a real field).
      * Structured price availability (we have a real reference price,
        not a regex-extracted one).
      * Structured R:R (entry / stop / target are real, not the
        defaulted bracket around current price).
      * Agent agreement (bull/bear, risk team).
      * Data freshness.
      * Catalyst uncertainty (open earnings / regulatory event).
    """
    notes: list[str] = []
    if signal == SIGNAL_AVOID:
        notes.append("Signal=Avoid → confidence pinned at 30 (the label is the signal).")
        return 30, notes
    if signal in (SIGNAL_HOLD, SIGNAL_TRIM):
        notes.append("Signal=Hold/Trim → confidence pinned at 40 (advisory only).")
        return 40, notes

    base = {
        SIGNAL_STRONG_BUY: cfg.confidence_strong_buy + 5,
        SIGNAL_BUY: cfg.confidence_buy + 5,
        SIGNAL_WATCHLIST: cfg.confidence_watchlist,
    }.get(signal, 50)
    notes.append(f"Base confidence for signal={signal}: {base}.")

    score = int(base)

    # Structured decision payload (vs. free text blob).
    if isinstance(decision, dict) and decision.get("signal"):
        score += 5
        notes.append("+5: structured decision payload present (decision.signal).")
    else:
        score -= 3
        notes.append("-3: no structured decision payload — signal extracted from text.")

    # Structured price.
    if structured_price:
        score += 5
        notes.append("+5: structured reference price available.")
    else:
        score -= 8
        notes.append(
            "-8: no structured reference price — sizing cannot be trusted."
        )

    # Structured R:R.
    if structured_rr:
        score += 5
        notes.append("+5: entry/stop/target are structured (not heuristic bracket).")
    else:
        score -= 5
        notes.append(
            "-5: entry/stop/target are heuristic — derived from a default bracket."
        )

    # Agent agreement signal — this is structural, not text length.
    if agreement == "agree":
        score += 5
        notes.append("+5: bull/bear and risk debates agree.")
    elif agreement == "disagree":
        notes.append("0 here (penalty applied later in risk gates).")
    elif agreement == "mixed":
        notes.append("0 here (small mixed-debate penalty applied later).")
    else:
        score -= 2
        notes.append("-2: no debate states present to corroborate the call.")

    # Data freshness.
    if freshness_status == "fresh":
        score += 3
        notes.append("+3: data is fresh (≤2 days).")
    elif freshness_status == "stale":
        notes.append("0 here (stale-data penalty applied later in risk gates).")
    elif freshness_status == "unknown":
        score -= 3
        notes.append("-3: trade_date could not be parsed → freshness unknown.")

    # Catalyst uncertainty.
    if catalyst_uncertainty:
        score -= 5
        notes.append(
            "-5: open catalyst window (earnings/regulatory) — outcome uncertain."
        )

    final = max(0, min(100, score))
    if final != score:
        notes.append(f"Clamped to [0, 100]: {final}.")
    return final, notes


# ---------------------------------------------------------------------------
# Backtest stub — placeholder, never fabricated
# ---------------------------------------------------------------------------


def _backtest_stub() -> dict[str, Any]:
    return {
        "status": "not_run",
        "interface": "scaffold.trading_decision.run_backtest",
        "note": (
            "Backtest support is a placeholder. No historical performance "
            "is fabricated. Implement run_backtest(plan, history) to wire "
            "in a real engine."
        ),
    }


def run_backtest(_plan: dict[str, Any], _history: Any = None) -> dict[str, Any]:
    """Reserved interface stub — explicitly returns a not-run result.

    Kept here so external callers can ``from scaffold.trading_decision
    import run_backtest`` and have a stable target to monkeypatch / wire
    a real engine into without touching the planner. We refuse to invent
    historical numbers.
    """
    return _backtest_stub()


# ---------------------------------------------------------------------------
# Public: build_trade_plan
# ---------------------------------------------------------------------------


def _redact_config(d: dict[str, Any]) -> dict[str, Any]:
    """Redact private filesystem paths from a config dict before output.

    Phase-1 invariant: ``portfolio_holdings_csv`` is a user filesystem
    path. Even though we already refuse to load holdings from inside
    the repo, the *path itself* should never be embedded in JSON or
    Markdown that lands in the report library — a future user might
    publish a report and accidentally leak the location of their
    private holdings file.
    """
    out = dict(d)
    if out.get("portfolio_holdings_csv"):
        out["portfolio_holdings_csv"] = "<redacted>"
    return out


def build_trade_plan(
    *,
    ticker: str,
    trade_date: str,
    reports: dict[str, Any] | None = None,
    decision: Any = None,
    final_state: Any = None,
    simulation: dict[str, Any] | None = None,
    alpaca: dict[str, Any] | None = None,
    current_price: float | None = None,
    config: DecisionConfig | None = None,
    run_date: date | None = None,
    portfolio: Portfolio | None = None,
    events: dict[str, Any] | EventCalendar | None = None,
    provenance: dict[str, dict[str, Any]] | None = None,
    # ----- Phase 3 inputs (all optional; default to placeholder outputs) -----
    tca_config: TCAConfig | None = None,
    liquidity_config: LiquidityConfig | None = None,
    historical_signals: list[dict[str, Any]] | None = None,
    historical_prices: dict[str, float] | None = None,
    benchmark_prices: dict[str, float] | None = None,
    benchmark_label: str | None = None,
    factor_loadings: dict[str, float] | None = None,
    factor_returns: dict[str, float] | None = None,
    stress_scenarios: list[dict[str, Any]] | None = None,
    adv: float | None = None,
    spread_bps: float | None = None,
    contracts: float | None = None,
    open_interest: float | None = None,
    session_volume: float | None = None,
    is_options: bool = False,
    notional: float | None = None,
    shares: float | None = None,
    key_assumptions: list[str] | None = None,
    data_provider_order: list[str] | None = None,
) -> dict[str, Any]:
    """Construct a structured trade plan dict from agent run outputs.

    All inputs are *optional* except ticker and trade_date. Missing
    inputs degrade gracefully:

      * No ``current_price`` and no price recoverable from reports →
        plan goes to ``Needs data`` and recommends 0% size.
      * No ``decision`` and no ``final_trade_decision`` text → signal
        defaults to ``Watchlist``.
      * No ``simulation`` block → entry/target zones are derived from a
        conservative default bracket around the current price.
    """
    cfg = config or DecisionConfig()
    reports = reports or {}
    text_blob = _aggregate_text(reports)

    # --- Resolve current/reference price from STRUCTURED sources only ---
    #
    # Phase-0 hardening: regex free-text price extraction is gone. The
    # planner refuses to size a trade off "the first $123.45 in agent
    # prose". Acceptable structured sources, in order of preference:
    #   1. caller-supplied current_price (from run_one_go / web UI).
    #   2. alpaca quote snapshot (live broker feed).
    #   3. simulation inputs.last_price (yfinance close).
    cur = _coerce_price(current_price)
    price_source = "caller" if cur is not None else "none"
    if cur is None and alpaca:
        # Be tolerant of multiple shapes for the alpaca payload.
        for k in ("last_price", "current_price", "price"):
            cur = cur or _coerce_price(alpaca.get(k))
        snap = alpaca.get("account_snapshot") if isinstance(alpaca, dict) else None
        if cur is None and isinstance(snap, dict):
            cur = _coerce_price(snap.get("last_price"))
        if cur is not None:
            price_source = "alpaca"
    if cur is None and simulation:
        sim_price = _coerce_price((simulation.get("inputs") or {}).get("last_price"))
        if sim_price is not None:
            cur = sim_price
            price_source = "simulation"

    # --- Resolve a signal ---
    sig = _extract_decision_signal(decision)
    if not sig and isinstance(reports.get("final_trade_decision"), str):
        sig = _normalize_signal_string(reports["final_trade_decision"])
    if not sig:
        sig = SIGNAL_WATCHLIST

    # --- Rationale bullets ---
    rationale: list[str] = []
    for src_key in (
        "final_trade_decision", "trader_investment_plan",
        "investment_plan", "fundamentals_report", "market_report",
    ):
        v = reports.get(src_key)
        if isinstance(v, str):
            rationale.extend(_bullets_from_text(v, limit=3))
        if len(rationale) >= 5:
            break
    rationale = rationale[:5]
    if not rationale:
        rationale = ["No structured rationale recovered from agent reports."]

    # --- Catalysts / risk flags ---
    catalysts = _scan_patterns(text_blob, _CATALYST_PATTERNS)
    risk_flags = _scan_patterns(text_blob, _RISK_FLAG_PATTERNS)

    # --- Agent agreement / freshness ---
    agreement, agreement_notes = _agent_agreement(reports)
    freshness = _data_freshness(trade_date, run_date=run_date)

    # --- Entry / stop / target zones ---
    #
    # We track whether stop/target came from a STRUCTURED source (e.g.
    # the simulation percentile bands or a caller-supplied dict) vs. a
    # default heuristic bracket. Heuristic R:R is later marked
    # ``risk_reward_status="heuristic"`` and demoted to Watchlist
    # unless the config explicitly opts in.
    entry_zone: tuple[float, float] | None = None
    stop: float | None = None
    target: tuple[float, float] | None = None
    rr_components_structured = False
    if cur is not None:
        # Default entry around current price ± 1% — heuristic bracket.
        entry_zone = _bracket_around(cur, low_pct=0.01, high_pct=0.01)
        # Stop = current * (1 - default_stop_pct).
        stop = round(cur * (1 - cfg.default_stop_pct), 2)
        # Target = current + default_target_multiple * (current - stop).
        risk_dist = cur - stop
        target_low = round(cur + risk_dist * cfg.default_target_multiple * 0.9, 2)
        target_high = round(cur + risk_dist * cfg.default_target_multiple * 1.1, 2)
        target = (target_low, target_high)
        # Prefer simulation percentiles if we have a 30-day horizon —
        # those ARE structured data (Monte Carlo terminal percentiles).
        if simulation:
            horizons = (simulation.get("horizons") or {})
            for hkey in ("1m", "30d", "1mo", "21d", "1_month"):
                hb = horizons.get(hkey)
                if isinstance(hb, dict) and hb.get("data_available"):
                    pct = hb.get("percentiles") or {}
                    p25 = _coerce_price(pct.get("p25"))
                    p75 = _coerce_price(pct.get("p75"))
                    if p25 and p75 and p25 < p75:
                        target = (p25 if p25 > cur else target[0], max(p75, target[1]))
                        if p25 < cur:
                            stop = min(stop, round(p25, 2))
                        rr_components_structured = True
                    break

    # --- Phase 1: portfolio holdings + portfolio_fit assessment ---
    #
    # ``portfolio`` is the loaded Portfolio (from a holdings CSV); when
    # not passed in we attempt to load from the configured CSV path.
    # If neither is available we get back a Portfolio with no holdings
    # and assess_portfolio_fit returns ``status="unknown"`` — never a
    # silent zero.
    pf_loaded = portfolio
    if pf_loaded is None and cfg.portfolio_holdings_csv:
        pf_loaded = load_holdings_csv(cfg.portfolio_holdings_csv)
    portfolio_fit = assess_portfolio_fit(
        ticker, pf_loaded,
        ticker_weight_cap_pct=cfg.ticker_weight_cap_pct,
        sector_weight_cap_pct=cfg.sector_weight_cap_pct,
    )

    # --- Phase 1: event calendar awareness ---
    if isinstance(events, EventCalendar):
        cal = events
    elif isinstance(events, dict):
        cal = build_calendar_from_dict(
            ticker, trade_date, events, window_days=cfg.event_window_days,
        )
    else:
        cal = unavailable_calendar(
            ticker, trade_date, window_days=cfg.event_window_days,
        )

    # Translate calendar + text catalysts into a discrete catalyst status.
    if cal.has_open_event_window:
        catalyst_status = "near_event"
    elif cal.status == "ok":
        catalyst_status = "ok_no_event"
    elif catalysts or risk_flags:
        catalyst_status = "text_only"
    else:
        catalyst_status = "unavailable"

    # --- Confidence built from STRUCTURED components only ---
    initial_conf, conf_components = _score_confidence_components(
        cfg, sig, decision,
        structured_price=(cur is not None and price_source != "none"),
        structured_rr=rr_components_structured,
        agreement=agreement,
        freshness_status=str(freshness.get("status", "unknown")),
        catalyst_status=catalyst_status,
        portfolio_fit_status=portfolio_fit["status"],
    )
    # Backward-compat: keep the legacy text-bullet rendering of
    # confidence reasons, derived from the structured components.
    conf_notes = [f"{c.label}: {c.contribution:+d} ({c.reason})" for c in conf_components]

    inp = _RiskInputs(
        signal=sig,
        confidence=initial_conf,
        current_price=cur,
        entry_zone=entry_zone,
        stop_level=stop,
        target_zone=target,
        agreement=agreement,
        freshness=freshness,
        catalysts=catalysts,
        risk_flags=risk_flags,
    )
    sig, status, gate_notes, conf, pos_pct, risk_pct, rr = _apply_risk_gates(
        cfg, inp, rr_structured=rr_components_structured,
    )

    # If R:R came from the heuristic bracket, mark accordingly and (by
    # default) demote any would-be Trade candidate to Watchlist.
    risk_reward_status = (
        "structured" if rr_components_structured else
        ("heuristic" if cur is not None else "unavailable")
    )
    if (
        risk_reward_status == "heuristic"
        and not cfg.allow_heuristic_rr_for_trade
        and status == STATUS_TRADE
    ):
        gate_notes.append(
            "Reward/risk uses default heuristic bracket "
            f"(±1% entry, -{int(cfg.default_stop_pct * 100)}% stop, "
            f"{cfg.default_target_multiple}× risk target). Demoting to "
            "Watchlist; set `allow_heuristic_rr_for_trade=True` to opt in."
        )
        status = STATUS_WATCHLIST

    # --- Follow-up date ---
    try:
        td = date.fromisoformat(trade_date)
    except (TypeError, ValueError):
        td = run_date or date.today()
    follow_up = (td + timedelta(days=cfg.follow_up_days)).isoformat()

    # ----- Phase 1: provenance pre-existing input feeds -----
    # We never fabricate a provider timestamp. ``provenance`` may be
    # supplied by the caller per logical input; for any feed that we
    # *implicitly* used (alpaca, simulation, etc.) without explicit
    # provenance, we record an "unknown" entry so the consumer can see
    # that the feed was *touched* but not *attested*.
    prov_table: dict[str, dict[str, Any]] = {}
    explicit = provenance or {}
    for key, val in explicit.items():
        if isinstance(val, DataProvenance):
            prov_table[key] = val.to_dict()
        elif isinstance(val, dict):
            prov_table[key] = dict(val)
    if "price" not in prov_table:
        if price_source == "alpaca":
            prov_table["price"] = unknown_provenance(
                "alpaca",
                requested_symbol=ticker,
                notes=["price echoed from alpaca payload; no vendor timestamp surfaced"],
            ).to_dict()
        elif price_source == "simulation":
            prov_table["price"] = unknown_provenance(
                "simulation",
                requested_symbol=ticker,
                notes=["price echoed from simulation inputs.last_price"],
            ).to_dict()
        elif price_source == "caller":
            prov_table["price"] = unknown_provenance(
                "caller",
                requested_symbol=ticker,
                notes=["price supplied by caller; vendor timestamp unknown"],
            ).to_dict()
        else:
            prov_table["price"] = unknown_provenance(
                "none",
                requested_symbol=ticker,
                error="no structured price source available",
            ).to_dict()

    # ------------------------------------------------------------------
    # Phase 3 — institutional research controls
    # ------------------------------------------------------------------
    # All Phase 3 outputs are computed regardless of input availability.
    # Missing inputs → status="not_applicable" / "insufficient_inputs"
    # / etc. We never fabricate stats.
    tca_cfg = tca_config or TCAConfig()
    liq_cfg = liquidity_config or LiquidityConfig()

    # TCA — derive shares/notional from the supplied size or, lacking
    # that, from the planner's max_position_pct over an assumed
    # 100k portfolio so the report still surfaces the cost band.
    inferred_shares = shares
    inferred_notional = notional
    if inferred_notional is None and inferred_shares is None and cur:
        # We deliberately do NOT assume a portfolio size beyond the
        # planner's own pos_pct. When neither shares nor notional is
        # supplied, TCA falls into ``insufficient_inputs``.
        pass
    tca_result = estimate_tca(
        notional=inferred_notional,
        shares=inferred_shares,
        price=cur,
        adv=adv,
        config=tca_cfg,
    )

    # Liquidity — only consider options capacity when is_options=True.
    liquidity_result = assess_liquidity(
        shares=inferred_shares,
        adv=adv,
        spread_bps=spread_bps,
        contracts=contracts,
        open_interest=open_interest,
        session_volume=session_volume,
        is_options=is_options,
        config=liq_cfg,
    )

    # Risk — uses portfolio for simple exposure, or factor data for
    # full model. Stress scenarios passed through as placeholders.
    risk_result = build_risk_report(
        portfolio=pf_loaded if pf_loaded is not None else portfolio,
        factor_loadings=factor_loadings,
        factor_returns=factor_returns,
        stress_scenarios=stress_scenarios,
    )

    # Backtest — event study only when historical signals are
    # supplied with a price series. Otherwise: not_applicable.
    if historical_signals and historical_prices:
        from backtest import event_study  # local import keeps top tidy
        backtest_result = event_study(
            signals=historical_signals,
            prices=historical_prices,
            benchmark_label=benchmark_label,
            benchmark_prices=benchmark_prices,
            data_provider=(prov_table.get("price") or {}).get("provider", "unknown"),
        )
    else:
        backtest_result = not_run_event_study(
            "no historical signals supplied — event study not run"
        )

    # Walk-forward — by default not_applicable in this scaffold.
    wf_result = not_applicable_walk_forward()

    # Schema versions for the audit block.
    schema_versions = {
        "trade_plan": TRADE_PLAN_SCHEMA_VERSION,
        "data_provenance": PROVENANCE_SCHEMA_VERSION,
        "tca": tca_result.schema_version,
        "liquidity": liquidity_result.schema_version,
        "risk_model": risk_result.schema_version,
        "backtest": backtest_result.schema_version,
        "walk_forward": wf_result.schema_version,
    }
    if pf_loaded is not None and pf_loaded.holdings:
        schema_versions["holdings"] = pf_loaded.schema_version
    if hasattr(cal, "schema_version"):
        schema_versions["event_calendar"] = getattr(cal, "schema_version", None)

    # Audit — hashes the redacted configs together.
    audit_block = build_audit_block(
        configs={
            "decision": _redact_config(cfg.as_dict()),
            "tca": tca_cfg.as_dict(),
            "liquidity": liq_cfg.as_dict(),
        },
        schema_versions={k: v for k, v in schema_versions.items() if v},
        data_provider_order=list(data_provider_order or []),
        provenance=prov_table,
        key_assumptions=list(key_assumptions or []),
        execution_disabled=True,
    )

    # Build a partial plan dict so readiness can see no_orders_placed.
    partial_plan = {"no_orders_placed": True}
    readiness_result = evaluate_readiness(
        backtest=backtest_result.to_dict(),
        walk_forward=wf_result.to_dict(),
        tca=tca_result.to_dict(),
        liquidity=liquidity_result.to_dict(),
        risk=risk_result.to_dict(),
        audit=audit_block.to_dict(),
        provenance=prov_table,
        plan=partial_plan,
    )

    plan: dict[str, Any] = {
        "schema_version": TRADE_PLAN_SCHEMA_VERSION,
        "ticker": ticker,
        "trade_date": trade_date,
        "as_of": (run_date or date.today()).isoformat(),
        "current_price": cur,
        "reference_price_source": price_source,
        "signal": sig,
        "confidence": conf,
        "confidence_components": [c.to_dict() for c in conf_components],
        "confidence_components_legacy_notes": conf_notes,
        "rationale": rationale,
        "catalyst_summary": catalysts,
        "catalyst_status": catalyst_status,
        "risk_flags": risk_flags,
        "data_freshness": freshness,
        "agent_agreement": {"label": agreement, "notes": agreement_notes},
        "portfolio_fit": portfolio_fit,
        "event_calendar": cal.to_dict(),
        "entry_zone": list(entry_zone) if entry_zone else None,
        "stop_level": stop,
        "target_zone": list(target) if target else None,
        "reward_risk_ratio": rr,
        "risk_reward_status": risk_reward_status,
        "max_position_pct": pos_pct,
        "max_risk_per_trade_pct": risk_pct,
        "follow_up_date": follow_up,
        "status": status,
        "risk_manager_notes": gate_notes,
        "config": _redact_config(cfg.as_dict()),
        "data_provenance": prov_table,
        "holdings_summary": (
            {
                "schema_version": pf_loaded.schema_version,
                "source_label": pf_loaded.source_label,
                "row_count": len(pf_loaded.holdings),
                "total_value": pf_loaded.total_value,
                # Sector weights only — we never echo individual ticker
                # holdings into the trade-plan JSON to avoid leaking the
                # user's portfolio composition into the report library.
                "sector_weights": pf_loaded.sector_weights,
            }
            if pf_loaded is not None and pf_loaded.holdings
            else {"source_label": "no holdings provided", "row_count": 0}
        ),
        "backtest": backtest_result.to_dict(),
        # Phase 3 — full institutional payload.
        "tca": tca_result.to_dict(),
        "liquidity": liquidity_result.to_dict(),
        "risk_model": risk_result.to_dict(),
        "walk_forward": wf_result.to_dict(),
        "audit": audit_block.to_dict(),
        "institutional_readiness": readiness_result.to_dict(),
        "disclaimer": DISCLAIMER,
        # Intentionally last so jq-style consumers see the warning even
        # if they just `.[-1]` the keys.
        "no_orders_placed": True,
    }
    return plan


# ---------------------------------------------------------------------------
# Convenience wrapper for run.py-style payloads
# ---------------------------------------------------------------------------


def decision_from_run_payload(
    payload: dict[str, Any],
    *,
    config: DecisionConfig | None = None,
    current_price: float | None = None,
    run_date: date | None = None,
    portfolio: Portfolio | None = None,
    events: dict[str, Any] | EventCalendar | None = None,
    provenance: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a trade plan from a ``scaffold/run.py`` JSON payload.

    Accepts either the dict that ``run.py`` writes to disk or the same
    dict held in memory. Missing keys are tolerated.
    """
    return build_trade_plan(
        ticker=str(payload.get("ticker", "?")),
        trade_date=str(payload.get("trade_date", "")),
        reports=payload.get("reports") or {},
        decision=payload.get("decision"),
        final_state=payload.get("final_state"),
        simulation=payload.get("simulation"),
        alpaca=payload.get("alpaca"),
        current_price=current_price,
        config=config,
        run_date=run_date,
        portfolio=portfolio,
        events=events if events is not None else payload.get("events"),
        provenance=provenance if provenance is not None else payload.get("provenance"),
    )


# ---------------------------------------------------------------------------
# Renderers
# ---------------------------------------------------------------------------


def render_markdown_card(plan: dict[str, Any]) -> str:
    """Compact Markdown card. Designed to embed inside the larger report."""
    sig = plan.get("signal", "?")
    status = plan.get("status", "?")
    conf = plan.get("confidence", 0)
    cur = plan.get("current_price")
    ez = plan.get("entry_zone")
    sl = plan.get("stop_level")
    tz = plan.get("target_zone")
    rr = plan.get("reward_risk_ratio")
    pos = plan.get("max_position_pct")
    risk_pct = plan.get("max_risk_per_trade_pct")

    lines: list[str] = []
    lines.append(f"## Trade Plan — {plan.get('ticker', '?')} @ {plan.get('trade_date', '?')}")
    lines.append("")
    lines.append(f"> **{DISCLAIMER}**")
    lines.append("")
    lines.append(f"**Signal:** `{sig}` &nbsp; "
                 f"**Confidence:** `{conf}/100` &nbsp; "
                 f"**Status:** `{status}`")
    lines.append("")
    lines.append("| Field | Value |")
    lines.append("|---|---|")
    lines.append(f"| Current / reference price | `{cur if cur is not None else 'n/a'}` "
                 f"(source: {plan.get('reference_price_source')}) |")
    if ez:
        lines.append(f"| Entry zone | `{ez[0]} – {ez[1]}` |")
    else:
        lines.append("| Entry zone | _n/a_ |")
    lines.append(f"| Stop level | `{sl if sl is not None else 'n/a'}` |")
    if tz:
        lines.append(f"| Target zone | `{tz[0]} – {tz[1]}` |")
    else:
        lines.append("| Target zone | _n/a_ |")
    rr_status = plan.get("risk_reward_status", "unknown")
    lines.append(
        f"| Reward / risk | `{rr if rr is not None else 'n/a'}` "
        f"(source: `{rr_status}`) |"
    )
    lines.append(f"| Max position size | `{pos}%` |")
    lines.append(f"| Max risk per trade | `{risk_pct}%` |")
    lines.append(f"| Data freshness | "
                 f"`{plan.get('data_freshness', {}).get('status', 'n/a')}` "
                 f"(age={plan.get('data_freshness', {}).get('age_days', '?')}d) |")
    lines.append(f"| Agent agreement | "
                 f"`{plan.get('agent_agreement', {}).get('label', 'n/a')}` |")
    lines.append(f"| Follow-up date | `{plan.get('follow_up_date')}` |")
    lines.append("")

    rationale = plan.get("rationale") or []
    if rationale:
        lines.append("**Rationale:**")
        for r in rationale:
            lines.append(f"- {r}")
        lines.append("")

    catalysts = plan.get("catalyst_summary") or []
    if catalysts:
        lines.append("**Catalysts:** " + ", ".join(f"`{c}`" for c in catalysts))
        lines.append("")

    risks = plan.get("risk_flags") or []
    if risks:
        lines.append("**Risk flags:** " + ", ".join(f"`{r}`" for r in risks))
        lines.append("")

    notes = plan.get("risk_manager_notes") or []
    if notes:
        lines.append("**Risk manager notes:**")
        for n in notes:
            lines.append(f"- {n}")
        lines.append("")

    # ----- Phase 1: confidence breakdown -----
    components = plan.get("confidence_components") or []
    if components and isinstance(components[0], dict):
        lines.append("**Confidence breakdown:**")
        lines.append("")
        lines.append("| Component | Contribution | Status | Reason |")
        lines.append("|---|---:|---|---|")
        for c in components:
            lines.append(
                f"| {c.get('label', c.get('name', '?'))} "
                f"| `{int(c.get('contribution', 0)):+d}` "
                f"| `{c.get('status', '?')}` "
                f"| {c.get('reason', '')} |"
            )
        lines.append("")

    # ----- Phase 1: portfolio fit -----
    pfit = plan.get("portfolio_fit") or {}
    if isinstance(pfit, dict) and pfit.get("status"):
        lines.append("**Portfolio fit:**")
        lines.append("")
        lines.append(
            f"- Status: `{pfit.get('status')}` "
            f"&nbsp; Sector: `{pfit.get('sector', 'unknown')}` "
            f"&nbsp; Current weight: "
            f"`{pfit.get('current_weight_pct') if pfit.get('current_weight_pct') is not None else 'n/a'}%` "
            f"&nbsp; Sector weight: "
            f"`{pfit.get('sector_weight_pct') if pfit.get('sector_weight_pct') is not None else 'n/a'}%` "
        )
        for f in pfit.get("flags") or []:
            lines.append(f"- ⚠ {f}")
        for n in pfit.get("notes") or []:
            lines.append(f"- _{n}_")
        lines.append("")

    # ----- Phase 1: event calendar -----
    cal = plan.get("event_calendar") or {}
    if isinstance(cal, dict) and cal.get("status"):
        lines.append("**Event calendar:**")
        lines.append("")
        lines.append(
            f"- Status: `{cal.get('status')}` "
            f"&nbsp; Window: `{cal.get('window_days')}d` "
            f"&nbsp; Open event window: `{cal.get('has_open_event_window')}`"
        )
        for e in cal.get("near_dated") or []:
            lines.append(
                f"- Near-date: `{e.get('kind')}` on `{e.get('event_date', 'unknown')}` "
                f"({e.get('date_status', 'unknown')}) — {e.get('note', '')}"
            )
        for n in cal.get("notes") or []:
            lines.append(f"- _{n}_")
        lines.append("")

    # ----- Phase 1: data provenance -----
    prov = plan.get("data_provenance") or {}
    if isinstance(prov, dict) and prov:
        lines.append("**Data provenance:**")
        lines.append("")
        lines.append("| Feed | Provider | Symbol | As-of | Status | Notes |")
        lines.append("|---|---|---|---|---|---|")
        for feed, p in prov.items():
            if not isinstance(p, dict):
                continue
            lines.append(
                f"| `{feed}` "
                f"| `{p.get('provider', '?')}` "
                f"| `{p.get('actual_symbol') or p.get('requested_symbol') or '?'}` "
                f"| `{p.get('timestamp') or 'unknown'}` "
                f"| `{p.get('timestamp_status', 'unknown')}` "
                f"| {p.get('error') or p.get('fallback_reason') or ''} |"
            )
        lines.append("")

    bt = plan.get("backtest") or {}
    if bt:
        bt_summary = (
            f"`{bt.get('status', 'unknown')}` n_used="
            f"{bt.get('n_used', 0)} horizons={bt.get('horizons', [])} "
            f"benchmark=`{bt.get('benchmark') or 'none'}`"
        )
        lines.append(f"_Backtest:_ {bt_summary}")
        notes = bt.get("notes") or []
        if notes:
            lines.append(f"_Notes:_ {'; '.join(notes)}")
        lines.append("")

    # ----- Phase 3: TCA + liquidity + risk + readiness -----
    tca = plan.get("tca") or {}
    if tca:
        lines.append("**TCA estimate:**")
        lines.append("")
        lines.append(
            f"- status=`{tca.get('status', '?')}` "
            f"round_trip_bps=`{tca.get('total_bps_round_trip', 0):.2f}` "
            f"total_cost=`{tca.get('total_cost', 0):.2f}` "
            f"over_cap=`{tca.get('over_cap', False)}` "
            f"participation=`{tca.get('participation') if tca.get('participation') is not None else 'n/a'}`"
        )
        for n in tca.get("notes") or []:
            lines.append(f"- _{n}_")
        lines.append("")

    liq = plan.get("liquidity") or {}
    if liq:
        lines.append(f"**Liquidity:** overall=`{liq.get('overall', 'unknown')}` "
                     f"blocks_institutional=`{liq.get('blocks_institutional', True)}`")
        for chk in liq.get("checks") or []:
            lines.append(
                f"- `{chk.get('name')}` → `{chk.get('status')}` "
                f"({chk.get('note', '')})"
            )
        lines.append("")

    risk = plan.get("risk_model") or {}
    if risk:
        lines.append(
            f"**Risk model:** status=`{risk.get('model_status', 'placeholder')}` "
            f"factor_data=`{risk.get('has_factor_data', False)}` "
            f"concentration_index=`{risk.get('concentration_index')}`"
        )
        for n in risk.get("notes") or []:
            lines.append(f"- _{n}_")
        lines.append("")

    wf = plan.get("walk_forward") or {}
    if wf:
        lines.append(
            f"_Walk-forward:_ `{wf.get('status', 'not_applicable')}` "
            f"n_windows=`{wf.get('n_windows', 0)}`"
        )
        lines.append("")

    readiness = plan.get("institutional_readiness") or {}
    if readiness:
        lines.append(
            f"**Institutional readiness:** `{readiness.get('label', 'research_only')}`"
        )
        for g in readiness.get("gates") or []:
            mark = "✅" if g.get("passed") else "⛔"
            lines.append(
                f"- {mark} `{g.get('name')}` — {g.get('reason', '')}"
            )
        lines.append("")

    audit = plan.get("audit") or {}
    if audit:
        lines.append("**Audit:** "
                     f"branch=`{audit.get('code_branch', '?')}` "
                     f"commit=`{audit.get('code_commit', '?')}` "
                     f"config_hash=`{(audit.get('config_hash') or '')[:12]}` "
                     f"execution_disabled=`{audit.get('execution_disabled', True)}` "
                     f"run_at=`{audit.get('run_timestamp', '')}`")
        lines.append("")

    lines.append("_No orders are placed. This card is read-only research output._")
    return "\n".join(lines).rstrip() + "\n"


def write_trade_plan(plan: dict[str, Any], json_path: Path) -> Path:
    """Write the plan to disk as JSON. Returns the path."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    # Run the English-only language guard over the plan dict before
    # writing. The trading-decision layer is mostly numeric, but the
    # ``rationale``, ``inputs.notes``, and ``narrative`` fields can pick
    # up Chinese fragments from upstream agents (notably Ollama / Qwen)
    # — the guard either translates or appends a clearly-labelled
    # warning.
    try:
        from language_guard import GuardConfig, apply_guard

        guard_cfg = GuardConfig.from_env_and_yaml({})
        plan, _ = apply_guard(plan, guard_cfg, label=json_path.name)
    except Exception:
        pass
    json_path.write_text(json.dumps(plan, indent=2, default=str), encoding="utf-8")
    # Best-effort: append the new signal to the local signal store so
    # downstream backtests can find it. Disabled with
    # ``$TRADINGAGENTS_SIGNAL_STORE_DISABLED=1``. Failures (read-only
    # filesystem, sqlite unavailable, etc.) never tank the run.
    if os.environ.get("TRADINGAGENTS_SIGNAL_STORE_DISABLED", "").strip() not in (
        "1", "true", "yes", "on",
    ):
        try:
            from signal_store import (  # type: ignore[import-not-found]
                open_db,
                record_signal,
                signal_record_from_trade_plan,
            )

            rec = signal_record_from_trade_plan(
                plan,
                report_primary_path=str(json_path.name),
                report_trade_plan_path=str(json_path.name),
            )
            conn = open_db()
            try:
                record_signal(conn, rec)
            finally:
                conn.close()
        except Exception:
            pass
    return json_path
