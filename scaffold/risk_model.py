"""Risk-model scaffolding — Phase 3.

This module is **explicitly a placeholder for a real factor model**.
It does two things:

  1. Provides a stable schema for factor exposures and a portfolio
     VaR/stress payload, so downstream consumers (reports, Excel)
     can wire columns now and a real engine can fill them later.
  2. Performs deterministic *simple exposure aggregation* when a
     holdings CSV is available with sector/value columns. We aggregate
     value into sectors and report a "concentration variance" measure
     so the report has *some* signal — but we do NOT claim this is a
     full factor model.

We never claim ``model_status="full"`` unless ``factor_returns`` and
``factor_loadings`` are both supplied. By default the module reports
``model_status="placeholder"`` and the institutional readiness gate
treats this as ``risk_review_required``.

Education / research only — not financial advice.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

RISK_MODEL_SCHEMA_VERSION = "risk-model/v1"

MODEL_PLACEHOLDER = "placeholder"
MODEL_SIMPLE = "simple_exposure"
MODEL_FULL = "full"


@dataclass
class FactorExposure:
    """A single named factor exposure.

    For a real factor model this is e.g. (factor="MSCI:Momentum",
    exposure=0.42, contribution_pct=0.18). We expose ``source`` so
    consumers can tell which engine emitted this row.
    """

    factor: str
    exposure: float = 0.0
    contribution_pct: float | None = None
    source: str = "placeholder"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StressScenario:
    """A single stress-test result.

    ``pnl_pct`` is the modeled P&L as a fraction of portfolio value
    (e.g. -0.12 for -12%). ``status="placeholder"`` when no real model
    has run.
    """

    name: str
    pnl_pct: float | None = None
    notes: str = ""
    status: str = "placeholder"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RiskReport:
    """Top-level risk payload attached to the trade plan."""

    schema_version: str = RISK_MODEL_SCHEMA_VERSION
    model_status: str = MODEL_PLACEHOLDER
    has_factor_data: bool = False
    factor_exposures: list[FactorExposure] = field(default_factory=list)
    sector_exposures: dict[str, float] = field(default_factory=dict)
    portfolio_value: float = 0.0
    concentration_index: float | None = None      # Herfindahl on sector weights
    var_95: float | None = None                   # placeholder
    var_99: float | None = None                   # placeholder
    stress_scenarios: list[StressScenario] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    blocks_institutional: bool = True
    disclaimer: str = (
        "Risk model is a placeholder unless factor data is supplied. "
        "Concentration aggregation is a coarse proxy and is NOT a "
        "substitute for a full risk system."
    )

    def to_dict(self) -> dict[str, Any]:
        d = {
            "schema_version": self.schema_version,
            "model_status": self.model_status,
            "has_factor_data": self.has_factor_data,
            "factor_exposures": [f.to_dict() for f in self.factor_exposures],
            "sector_exposures": dict(self.sector_exposures),
            "portfolio_value": self.portfolio_value,
            "concentration_index": self.concentration_index,
            "var_95": self.var_95,
            "var_99": self.var_99,
            "stress_scenarios": [s.to_dict() for s in self.stress_scenarios],
            "notes": list(self.notes),
            "blocks_institutional": self.blocks_institutional,
            "disclaimer": self.disclaimer,
        }
        return d


def _herfindahl(weights: dict[str, float]) -> float | None:
    """Return Σ w_i² over the weight dict, normalized to 0..1.

    Treats weights as already normalized. Returns ``None`` when empty.
    """
    if not weights:
        return None
    total = sum(weights.values())
    if total <= 0:
        return None
    norm = [w / total for w in weights.values()]
    return float(sum(w * w for w in norm))


def aggregate_sector_exposures(
    holdings: list[dict[str, Any]] | None,
) -> tuple[dict[str, float], float]:
    """Aggregate ``value`` by ``sector`` from a list of holding dicts.

    Returns ``(sector_to_value, total_value)``. Missing sectors are
    grouped under ``"Unknown"``. Non-numeric values are skipped.
    """
    sector_value: dict[str, float] = {}
    total = 0.0
    for row in holdings or []:
        try:
            v = float(row.get("value") or 0.0)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(v) or v < 0:
            continue
        sector = (row.get("sector") or "Unknown") or "Unknown"
        sector_value[sector] = sector_value.get(sector, 0.0) + v
        total += v
    return sector_value, total


def build_risk_report(
    *,
    portfolio: Any | None = None,
    factor_loadings: dict[str, float] | None = None,
    factor_returns: dict[str, float] | None = None,
    stress_scenarios: list[dict[str, Any]] | None = None,
) -> RiskReport:
    """Construct a RiskReport from whatever inputs are available.

    * If ``portfolio`` is a Phase-1 ``Portfolio`` instance with
      sector_weights, we aggregate exposures and compute a Herfindahl
      concentration index (model_status = simple_exposure).
    * If ``factor_loadings`` and ``factor_returns`` are both supplied,
      we promote ``model_status = full`` and emit FactorExposure rows
      with a contribution column. We deliberately keep the math
      deterministic: contribution = loading * return; total normalized
      to 100% if non-zero.
    * Otherwise we fall back to MODEL_PLACEHOLDER.

    ``blocks_institutional`` is True unless ``model_status == "full"``.
    """
    notes: list[str] = []
    sector_exposures: dict[str, float] = {}
    portfolio_value = 0.0
    concentration: float | None = None
    model_status = MODEL_PLACEHOLDER
    has_factor_data = False

    holdings_iter: list[dict[str, Any]] = []
    if portfolio is not None:
        # Accept a Phase-1 Portfolio dataclass or a dict-like with
        # ``holdings`` (each row dict). Other types are tolerated but
        # produce no exposures.
        sector_weights = getattr(portfolio, "sector_weights", None)
        if isinstance(sector_weights, dict) and sector_weights:
            sector_exposures = {k: float(v) for k, v in sector_weights.items()}
            portfolio_value = float(getattr(portfolio, "total_value", 0.0) or 0.0)
            concentration = _herfindahl(sector_exposures)
            model_status = MODEL_SIMPLE
        else:
            holdings_attr = getattr(portfolio, "holdings", None)
            if isinstance(holdings_attr, list) and holdings_attr:
                holdings_iter = [
                    h.to_dict() if hasattr(h, "to_dict") else dict(h)
                    for h in holdings_attr
                ]
            elif isinstance(portfolio, dict):
                holdings_iter = list(portfolio.get("holdings") or [])
            if holdings_iter:
                sector_value, total = aggregate_sector_exposures(holdings_iter)
                portfolio_value = total
                if total > 0:
                    sector_exposures = {
                        k: v / total for k, v in sector_value.items()
                    }
                    concentration = _herfindahl(sector_exposures)
                    model_status = MODEL_SIMPLE

    factor_rows: list[FactorExposure] = []
    if factor_loadings and factor_returns:
        has_factor_data = True
        # contribution[i] = loading[i] * factor_return[i]; report
        # per-factor contribution as % of total |contributions|.
        raw: list[tuple[str, float, float]] = []
        for name, loading in factor_loadings.items():
            try:
                ld = float(loading)
                rt = float(factor_returns.get(name, 0.0))
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(ld) and math.isfinite(rt)):
                continue
            raw.append((name, ld, ld * rt))
        denom = sum(abs(c) for _, _, c in raw)
        for name, ld, contrib in raw:
            pct = (contrib / denom) if denom > 0 else None
            factor_rows.append(FactorExposure(
                factor=name, exposure=ld,
                contribution_pct=pct, source="user_supplied",
            ))
        model_status = MODEL_FULL

    stress_rows: list[StressScenario] = []
    for s in stress_scenarios or []:
        if not isinstance(s, dict):
            continue
        try:
            pnl = s.get("pnl_pct")
            pnl_v = float(pnl) if pnl is not None else None
        except (TypeError, ValueError):
            pnl_v = None
        stress_rows.append(StressScenario(
            name=str(s.get("name") or "scenario"),
            pnl_pct=pnl_v,
            notes=str(s.get("notes") or ""),
            status=str(s.get("status") or "placeholder"),
        ))

    if model_status == MODEL_PLACEHOLDER:
        notes.append(
            "No portfolio sector data and no factor loadings supplied — "
            "risk report is a placeholder."
        )
    elif model_status == MODEL_SIMPLE:
        notes.append(
            "Simple sector-exposure aggregation only — not a full "
            "factor model. Concentration_index is a Herfindahl index "
            "on sector weights."
        )

    return RiskReport(
        model_status=model_status,
        has_factor_data=has_factor_data,
        factor_exposures=factor_rows,
        sector_exposures=sector_exposures,
        portfolio_value=portfolio_value,
        concentration_index=concentration,
        var_95=None, var_99=None,
        stress_scenarios=stress_rows,
        notes=notes,
        blocks_institutional=(model_status != MODEL_FULL),
    )


__all__ = [
    "RISK_MODEL_SCHEMA_VERSION",
    "MODEL_PLACEHOLDER",
    "MODEL_SIMPLE",
    "MODEL_FULL",
    "FactorExposure",
    "StressScenario",
    "RiskReport",
    "aggregate_sector_exposures",
    "build_risk_report",
]
