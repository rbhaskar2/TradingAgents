"""Liquidity / capacity checks — Phase 3.

Deterministic checks that flag whether a hypothetical trade is likely
to be feasible at the modeled size. Inputs are read-only metrics
(ADV, spread, options open interest / volume); we never call a broker.

Three checks compose into a single ``LiquidityReport``:

  * ``adv_participation``   — share of average daily volume the trade
                              would consume; flag if above
                              ``participation_cap``.
  * ``spread_penalty``      — flag when the modeled spread (bps)
                              exceeds ``spread_bps_warn`` or
                              ``spread_bps_block``.
  * ``options_capacity``    — for options, flag when contracts > a
                              fraction of open interest or > a fraction
                              of session volume.

When required inputs are missing the corresponding check is reported
``status="unknown"`` — it does NOT silently pass. The institutional
readiness gate treats unknown liquidity as a blocker.

Education / research only — not financial advice.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

LIQUIDITY_SCHEMA_VERSION = "liquidity/v1"

# Status labels.
STATUS_OK = "ok"
STATUS_WARN = "warn"
STATUS_BLOCK = "block"
STATUS_UNKNOWN = "unknown"

DEFAULT_PARTICIPATION_CAP = 0.10            # 10% of ADV
DEFAULT_PARTICIPATION_BLOCK = 0.25          # 25% of ADV → block
DEFAULT_SPREAD_BPS_WARN = 25.0              # 25 bps spread → warn
DEFAULT_SPREAD_BPS_BLOCK = 75.0             # 75 bps spread → block
DEFAULT_OPTIONS_OI_CAP = 0.05               # 5% of open interest
DEFAULT_OPTIONS_VOL_CAP = 0.20              # 20% of session volume


@dataclass
class LiquidityConfig:
    """Tunable thresholds for the three liquidity checks."""

    participation_cap: float = DEFAULT_PARTICIPATION_CAP
    participation_block: float = DEFAULT_PARTICIPATION_BLOCK
    spread_bps_warn: float = DEFAULT_SPREAD_BPS_WARN
    spread_bps_block: float = DEFAULT_SPREAD_BPS_BLOCK
    options_oi_cap: float = DEFAULT_OPTIONS_OI_CAP
    options_vol_cap: float = DEFAULT_OPTIONS_VOL_CAP

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_yaml_block(cls, block: dict[str, Any] | None) -> "LiquidityConfig":
        if not block:
            return cls()
        kwargs: dict[str, Any] = {}
        for f in cls.__dataclass_fields__:
            if f in block and block[f] is not None:
                kwargs[f] = block[f]
        return cls(**kwargs)


@dataclass
class LiquidityCheck:
    """Single named check: status + numeric value + the threshold used."""

    name: str
    status: str = STATUS_UNKNOWN
    value: float | None = None
    threshold: float | None = None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LiquidityReport:
    """Aggregate report. ``overall`` is the worst of the components."""

    schema_version: str = LIQUIDITY_SCHEMA_VERSION
    overall: str = STATUS_UNKNOWN
    blocks_institutional: bool = True
    checks: list[LiquidityCheck] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "overall": self.overall,
            "blocks_institutional": self.blocks_institutional,
            "checks": [c.to_dict() for c in self.checks],
            "notes": list(self.notes),
        }


def _coerce_pos(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or f <= 0:
        return None
    return f


def _coerce_nonneg(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or f < 0:
        return None
    return f


def _worst(statuses: list[str]) -> str:
    """block > warn > unknown > ok."""
    rank = {STATUS_OK: 0, STATUS_UNKNOWN: 1, STATUS_WARN: 2, STATUS_BLOCK: 3}
    if not statuses:
        return STATUS_UNKNOWN
    return max(statuses, key=lambda s: rank.get(s, 1))


def check_adv_participation(
    *, shares: float | None, adv: float | None,
    config: LiquidityConfig | None = None,
) -> LiquidityCheck:
    cfg = config or LiquidityConfig()
    sh = _coerce_nonneg(shares)
    a = _coerce_pos(adv)
    if sh is None or a is None:
        return LiquidityCheck(
            name="adv_participation",
            status=STATUS_UNKNOWN,
            value=None,
            threshold=cfg.participation_cap,
            note="ADV or share count missing — participation cannot be computed.",
        )
    p = sh / a if a > 0 else None
    if p is None:
        status = STATUS_UNKNOWN
    elif p >= cfg.participation_block:
        status = STATUS_BLOCK
    elif p > cfg.participation_cap:
        status = STATUS_WARN
    else:
        status = STATUS_OK
    return LiquidityCheck(
        name="adv_participation",
        status=status,
        value=p,
        threshold=cfg.participation_cap,
        note=(
            f"participation={p:.2%} cap={cfg.participation_cap:.2%} "
            f"block={cfg.participation_block:.2%}"
            if p is not None else "n/a"
        ),
    )


def check_spread_penalty(
    *, spread_bps: float | None,
    config: LiquidityConfig | None = None,
) -> LiquidityCheck:
    cfg = config or LiquidityConfig()
    s = _coerce_nonneg(spread_bps)
    if s is None:
        return LiquidityCheck(
            name="spread_penalty",
            status=STATUS_UNKNOWN,
            value=None,
            threshold=cfg.spread_bps_warn,
            note="spread bps missing.",
        )
    if s >= cfg.spread_bps_block:
        status = STATUS_BLOCK
    elif s >= cfg.spread_bps_warn:
        status = STATUS_WARN
    else:
        status = STATUS_OK
    return LiquidityCheck(
        name="spread_penalty",
        status=status,
        value=s,
        threshold=cfg.spread_bps_warn,
        note=f"spread={s:.1f}bps warn>={cfg.spread_bps_warn} block>={cfg.spread_bps_block}",
    )


def check_options_capacity(
    *, contracts: float | None,
    open_interest: float | None,
    session_volume: float | None,
    config: LiquidityConfig | None = None,
) -> LiquidityCheck:
    cfg = config or LiquidityConfig()
    c = _coerce_nonneg(contracts)
    oi = _coerce_pos(open_interest)
    vol = _coerce_pos(session_volume)
    if c is None or (oi is None and vol is None):
        return LiquidityCheck(
            name="options_capacity",
            status=STATUS_UNKNOWN,
            value=None,
            threshold=cfg.options_oi_cap,
            note="missing contracts or both OI and session volume.",
        )
    statuses: list[str] = []
    notes: list[str] = []
    worst_value: float | None = None
    if oi is not None and oi > 0:
        ratio = c / oi
        worst_value = ratio if worst_value is None else max(worst_value, ratio)
        if ratio > cfg.options_oi_cap:
            statuses.append(STATUS_WARN)
        else:
            statuses.append(STATUS_OK)
        notes.append(f"oi_share={ratio:.2%} cap={cfg.options_oi_cap:.2%}")
    if vol is not None and vol > 0:
        ratio = c / vol
        worst_value = ratio if worst_value is None else max(worst_value, ratio)
        if ratio > cfg.options_vol_cap:
            statuses.append(STATUS_WARN)
        else:
            statuses.append(STATUS_OK)
        notes.append(f"vol_share={ratio:.2%} cap={cfg.options_vol_cap:.2%}")
    return LiquidityCheck(
        name="options_capacity",
        status=_worst(statuses) if statuses else STATUS_UNKNOWN,
        value=worst_value,
        threshold=cfg.options_oi_cap,
        note="; ".join(notes) if notes else "n/a",
    )


def assess_liquidity(
    *,
    shares: float | None = None,
    adv: float | None = None,
    spread_bps: float | None = None,
    contracts: float | None = None,
    open_interest: float | None = None,
    session_volume: float | None = None,
    is_options: bool = False,
    config: LiquidityConfig | None = None,
) -> LiquidityReport:
    """Compose ADV / spread / options checks into a single report.

    ``blocks_institutional`` is True when:
      * any check is ``block``, or
      * the relevant check is ``unknown`` (we cannot certify capacity
        without data — Phase 3 explicitly refuses to pass institutional
        gates with missing inputs).
    """
    cfg = config or LiquidityConfig()
    checks: list[LiquidityCheck] = []
    checks.append(check_adv_participation(shares=shares, adv=adv, config=cfg))
    checks.append(check_spread_penalty(spread_bps=spread_bps, config=cfg))
    if is_options:
        checks.append(check_options_capacity(
            contracts=contracts,
            open_interest=open_interest,
            session_volume=session_volume,
            config=cfg,
        ))

    statuses = [c.status for c in checks]
    overall = _worst(statuses)
    blocks_institutional = (
        STATUS_BLOCK in statuses
        or STATUS_UNKNOWN in statuses
    )
    notes: list[str] = []
    if STATUS_UNKNOWN in statuses:
        notes.append(
            "One or more liquidity inputs are missing — institutional "
            "status cannot be certified without complete data."
        )
    return LiquidityReport(
        overall=overall,
        blocks_institutional=blocks_institutional,
        checks=checks,
        notes=notes,
    )


__all__ = [
    "LIQUIDITY_SCHEMA_VERSION",
    "STATUS_OK",
    "STATUS_WARN",
    "STATUS_BLOCK",
    "STATUS_UNKNOWN",
    "DEFAULT_PARTICIPATION_CAP",
    "DEFAULT_PARTICIPATION_BLOCK",
    "DEFAULT_SPREAD_BPS_WARN",
    "DEFAULT_SPREAD_BPS_BLOCK",
    "DEFAULT_OPTIONS_OI_CAP",
    "DEFAULT_OPTIONS_VOL_CAP",
    "LiquidityConfig",
    "LiquidityCheck",
    "LiquidityReport",
    "check_adv_participation",
    "check_spread_penalty",
    "check_options_capacity",
    "assess_liquidity",
]
