"""Institutional readiness gate — Phase 3.

Aggregates the Phase-3 structured outputs into a single readiness
label that consumers (reports, Excel, UI) can hang their final
recommendation off of.

The gate is intentionally **conservative**: by default it should
almost never label a plan ``institutional_ready_candidate``. That
label requires *all* of:

  * a real backtest with ``status="ok"`` (not_run / not_applicable
    / insufficient_data all fail).
  * a TCA estimate with ``status="ok"`` and ``over_cap=False``.
  * a liquidity report with ``overall in {ok, warn}`` AND
    ``blocks_institutional=False``.
  * a risk model with ``model_status="full"``
    (``has_factor_data=True``).
  * an audit block with ``execution_disabled=True`` (a soft check —
    we are research-only).
  * Phase-1 data freshness: no critical feeds in ``stale``.

Failure modes map to specific labels:

  * ``research_only``                 — default starting state.
  * ``needs_backtest``                — backtest missing or not_run.
  * ``needs_data``                    — liquidity/TCA inputs missing.
  * ``risk_review_required``          — risk model is placeholder.
  * ``paper_trade_only``              — passes liquidity + risk but
                                        no real backtest.
  * ``institutional_ready_candidate`` — only when ALL gates pass.

Education / research only — not financial advice.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

READINESS_SCHEMA_VERSION = "institutional-readiness/v1"

LABEL_RESEARCH_ONLY = "research_only"
LABEL_NEEDS_BACKTEST = "needs_backtest"
LABEL_NEEDS_DATA = "needs_data"
LABEL_RISK_REVIEW = "risk_review_required"
LABEL_PAPER_TRADE = "paper_trade_only"
LABEL_INSTITUTIONAL_READY = "institutional_ready_candidate"

ALL_LABELS = (
    LABEL_RESEARCH_ONLY,
    LABEL_NEEDS_BACKTEST,
    LABEL_NEEDS_DATA,
    LABEL_RISK_REVIEW,
    LABEL_PAPER_TRADE,
    LABEL_INSTITUTIONAL_READY,
)


@dataclass
class ReadinessGate:
    """Single named gate result. ``passed=False`` blocks promotion."""

    name: str
    passed: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ReadinessReport:
    """Readiness payload attached to the trade plan."""

    schema_version: str = READINESS_SCHEMA_VERSION
    label: str = LABEL_RESEARCH_ONLY
    gates: list[ReadinessGate] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    disclaimer: str = (
        "Even ``institutional_ready_candidate`` is a research label, "
        "not a green-light to trade. No orders are placed by this "
        "scaffold."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "label": self.label,
            "gates": [g.to_dict() for g in self.gates],
            "notes": list(self.notes),
            "disclaimer": self.disclaimer,
        }


def _gate_backtest(backtest: dict[str, Any] | None) -> ReadinessGate:
    if not backtest:
        return ReadinessGate(
            name="backtest",
            passed=False,
            reason="no backtest payload",
        )
    status = str(backtest.get("status") or "")
    if status != "ok":
        return ReadinessGate(
            name="backtest",
            passed=False,
            reason=f"backtest status={status or 'missing'}",
        )
    # Require at least one used signal or one period.
    n_used = int(backtest.get("n_used") or 0)
    n_periods = int(backtest.get("n_periods") or 0)
    if n_used <= 0 and n_periods <= 0:
        return ReadinessGate(
            name="backtest",
            passed=False,
            reason="backtest produced zero used signals/periods",
        )
    return ReadinessGate(name="backtest", passed=True, reason="ok")


def _gate_tca(tca: dict[str, Any] | None) -> ReadinessGate:
    if not tca:
        return ReadinessGate(
            name="tca", passed=False,
            reason="no TCA payload",
        )
    status = str(tca.get("status") or "")
    if status != "ok":
        return ReadinessGate(
            name="tca", passed=False,
            reason=f"tca status={status or 'missing'}",
        )
    if bool(tca.get("over_cap")):
        return ReadinessGate(
            name="tca", passed=False,
            reason="participation over cap",
        )
    return ReadinessGate(name="tca", passed=True, reason="ok")


def _gate_liquidity(liq: dict[str, Any] | None) -> ReadinessGate:
    if not liq:
        return ReadinessGate(
            name="liquidity", passed=False,
            reason="no liquidity payload",
        )
    if bool(liq.get("blocks_institutional", True)):
        overall = liq.get("overall") or "unknown"
        return ReadinessGate(
            name="liquidity", passed=False,
            reason=f"liquidity blocks (overall={overall})",
        )
    overall = str(liq.get("overall") or "")
    if overall not in ("ok", "warn"):
        return ReadinessGate(
            name="liquidity", passed=False,
            reason=f"liquidity overall={overall}",
        )
    return ReadinessGate(name="liquidity", passed=True, reason=f"overall={overall}")


def _gate_risk(risk: dict[str, Any] | None) -> ReadinessGate:
    if not risk:
        return ReadinessGate(
            name="risk_model", passed=False,
            reason="no risk payload",
        )
    model_status = str(risk.get("model_status") or "")
    if model_status != "full":
        return ReadinessGate(
            name="risk_model", passed=False,
            reason=f"risk model status={model_status or 'missing'}",
        )
    return ReadinessGate(name="risk_model", passed=True, reason="full factor model")


def _gate_data_freshness(provenance: dict[str, dict[str, Any]] | None) -> ReadinessGate:
    if not provenance:
        return ReadinessGate(
            name="data_freshness", passed=False,
            reason="no provenance payload",
        )
    stale = []
    for feed, p in provenance.items():
        if isinstance(p, dict) and p.get("timestamp_status") == "stale":
            stale.append(feed)
    if stale:
        return ReadinessGate(
            name="data_freshness", passed=False,
            reason=f"stale feeds: {','.join(sorted(stale))}",
        )
    return ReadinessGate(name="data_freshness", passed=True, reason="no stale feeds")


def _gate_no_orders(audit: dict[str, Any] | None,
                    plan: dict[str, Any] | None) -> ReadinessGate:
    """Belt-and-suspenders: confirm the no-orders-placed contract."""
    if plan is not None and plan.get("no_orders_placed") is False:
        return ReadinessGate(
            name="no_orders", passed=False,
            reason="plan.no_orders_placed is False",
        )
    if audit is None:
        return ReadinessGate(
            name="no_orders", passed=True,
            reason="no audit block — assumed disabled",
        )
    if audit.get("execution_disabled") is False:
        return ReadinessGate(
            name="no_orders", passed=False,
            reason="audit reports execution_disabled=False",
        )
    return ReadinessGate(name="no_orders", passed=True, reason="execution disabled")


def evaluate_readiness(
    *,
    backtest: dict[str, Any] | None = None,
    walk_forward: dict[str, Any] | None = None,
    tca: dict[str, Any] | None = None,
    liquidity: dict[str, Any] | None = None,
    risk: dict[str, Any] | None = None,
    audit: dict[str, Any] | None = None,
    provenance: dict[str, dict[str, Any]] | None = None,
    plan: dict[str, Any] | None = None,
) -> ReadinessReport:
    """Run all readiness gates and pick a label.

    The label is derived deterministically from the gate results:

      * If backtest gate fails → ``needs_backtest``
        (unless other gates fail with higher-priority reasons).
      * If liquidity reports unknown/missing or TCA is
        ``insufficient_inputs`` → ``needs_data``.
      * If risk is placeholder → ``risk_review_required``.
      * If everything except backtest passes → ``paper_trade_only``.
      * If every gate passes → ``institutional_ready_candidate``.
      * Default → ``research_only``.
    """
    gates: list[ReadinessGate] = []
    g_bt = _gate_backtest(backtest)
    g_tca = _gate_tca(tca)
    g_liq = _gate_liquidity(liquidity)
    g_risk = _gate_risk(risk)
    g_fresh = _gate_data_freshness(provenance)
    g_orders = _gate_no_orders(audit, plan)
    gates = [g_bt, g_tca, g_liq, g_risk, g_fresh, g_orders]

    # Decide the label.
    label = LABEL_RESEARCH_ONLY
    notes: list[str] = []

    # Hard fail first: if the no-orders contract is broken, that's a
    # hard research_only block — we surface it explicitly.
    if not g_orders.passed:
        notes.append(g_orders.reason)
        return ReadinessReport(
            label=LABEL_RESEARCH_ONLY,
            gates=gates,
            notes=notes,
        )

    # Data-missing class: TCA insufficient_inputs OR liquidity unknown.
    tca_status = (tca or {}).get("status")
    liq_unknown = bool((liquidity or {}).get("blocks_institutional", True)) and \
        ((liquidity or {}).get("overall") in (None, "unknown"))
    if tca_status == "insufficient_inputs" or liq_unknown:
        label = LABEL_NEEDS_DATA
        notes.append("TCA or liquidity inputs missing")

    # Risk placeholder.
    if not g_risk.passed and label == LABEL_RESEARCH_ONLY:
        label = LABEL_RISK_REVIEW
        notes.append(g_risk.reason)

    # Backtest missing.
    if not g_bt.passed and label in (LABEL_RESEARCH_ONLY,):
        label = LABEL_NEEDS_BACKTEST
        notes.append(g_bt.reason)

    # If backtest is the only failure but everything else passes,
    # demote to paper_trade_only.
    if (not g_bt.passed and g_tca.passed and g_liq.passed
            and g_risk.passed and g_fresh.passed):
        label = LABEL_PAPER_TRADE
        notes.append("paper trade only — backtest gate failed but "
                     "TCA, liquidity, risk, freshness all pass")

    # Institutional ready: all six gates must pass.
    if all(g.passed for g in gates):
        label = LABEL_INSTITUTIONAL_READY
        notes.append("all gates passed — research-grade candidate")

    return ReadinessReport(label=label, gates=gates, notes=notes)


__all__ = [
    "READINESS_SCHEMA_VERSION",
    "LABEL_RESEARCH_ONLY",
    "LABEL_NEEDS_BACKTEST",
    "LABEL_NEEDS_DATA",
    "LABEL_RISK_REVIEW",
    "LABEL_PAPER_TRADE",
    "LABEL_INSTITUTIONAL_READY",
    "ALL_LABELS",
    "ReadinessGate",
    "ReadinessReport",
    "evaluate_readiness",
]
