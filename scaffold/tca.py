"""Transaction-cost analysis (TCA) and slippage model — Phase 3.

Deterministic, configurable estimator for the round-trip cost of a
hypothetical trade. The output is an *estimate* used to inform research
decisions; we never place orders and never claim the cost was actually
realized.

Inputs (all deterministic, all numeric):
  * commission_bps    — broker commission in basis points of notional
  * spread_bps        — half-spread modeled as a per-fill cost (bps)
  * slippage_bps      — base slippage on top of spread (bps)
  * liquidity_participation_cap  — max share of ADV the trade may
                                   consume; participation above the cap
                                   incurs a *penalty* slippage term
  * adv               — average daily volume in shares (or contracts
                        for options); ``None`` = unknown
  * notional          — trade notional in account currency
  * shares            — share / contract count; if both ``shares`` and
                        ``notional`` are supplied we use the larger
                        implied size for participation math
  * price             — reference price for converting between shares
                        and notional

Output: a ``TCAEstimate`` dataclass (also dict-serializable).

This module is deliberately simple. We do NOT model:
  * Market-impact decay over multi-day VWAP scheduling.
  * Latency / queue position.
  * Options theta / greeks slippage during the fill window.
  * Borrow / financing for shorts.

Education / research only — not financial advice.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

TCA_SCHEMA_VERSION = "tca/v1"

# Default cost knobs. These are deliberately conservative: real retail
# fills on US equities will usually be cheaper than this, but the
# planner should never under-promise execution quality.
DEFAULT_COMMISSION_BPS = 1.0          # 1 bps
DEFAULT_SPREAD_BPS = 5.0              # 5 bps half-spread
DEFAULT_SLIPPAGE_BPS = 3.0            # 3 bps
DEFAULT_PARTICIPATION_CAP = 0.10      # 10% of ADV
# When participation exceeds the cap we add this many bps of slippage
# per *additional* unit of cap consumed. e.g. cap=10%, actual=15%,
# overage=0.05 cap-units → 0.05 * SLIPPAGE_PER_OVERAGE = penalty bps.
DEFAULT_OVERAGE_BPS_PER_CAP_UNIT = 50.0


@dataclass
class TCAConfig:
    """Tunable cost parameters. All inputs are deterministic."""

    commission_bps: float = DEFAULT_COMMISSION_BPS
    spread_bps: float = DEFAULT_SPREAD_BPS
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS
    participation_cap: float = DEFAULT_PARTICIPATION_CAP
    overage_bps_per_cap_unit: float = DEFAULT_OVERAGE_BPS_PER_CAP_UNIT
    # Round-trip means the cost is applied to both entry and exit. Set
    # False for one-sided estimates (e.g. when modeling a one-leg
    # options exit only).
    round_trip: bool = True

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_yaml_block(cls, block: dict[str, Any] | None) -> "TCAConfig":
        if not block:
            return cls()
        kwargs: dict[str, Any] = {}
        for f in cls.__dataclass_fields__:
            if f in block and block[f] is not None:
                kwargs[f] = block[f]
        return cls(**kwargs)


@dataclass
class TCAEstimate:
    """Result of a TCA / slippage calculation.

    Cost components are reported as *bps of notional* and as absolute
    dollars on the supplied notional. ``status`` is one of:

      * ``ok``                    — estimate produced
      * ``insufficient_inputs``   — missing notional/price; we refuse to fabricate
    """

    status: str = "ok"
    schema_version: str = TCA_SCHEMA_VERSION
    notional: float = 0.0
    shares: float = 0.0
    price: float | None = None
    adv: float | None = None
    participation: float | None = None       # 0..1 share of ADV (or None)
    participation_cap: float = DEFAULT_PARTICIPATION_CAP
    over_cap: bool = False
    commission_bps: float = 0.0
    spread_bps: float = 0.0
    slippage_bps: float = 0.0
    overage_bps: float = 0.0                 # penalty for participation above cap
    total_bps_one_side: float = 0.0
    total_bps_round_trip: float = 0.0
    total_cost: float = 0.0                  # absolute, account currency
    round_trip: bool = True
    notes: list[str] = field(default_factory=list)
    disclaimer: str = (
        "Research estimate only. Real fill costs depend on time of day, "
        "venue, order type, and liquidity that this model does not see. "
        "No orders are placed by this scaffold."
    )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["notes"] = list(self.notes)
        return d


def _coerce_pos(value: Any) -> float | None:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or f <= 0:
        return None
    return f


def _coerce_nonneg(value: Any) -> float | None:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or f < 0:
        return None
    return f


def estimate_tca(
    *,
    notional: float | None = None,
    shares: float | None = None,
    price: float | None = None,
    adv: float | None = None,
    config: TCAConfig | None = None,
) -> TCAEstimate:
    """Compute a deterministic TCA / slippage estimate.

    Either ``notional`` or (``shares`` AND ``price``) must be supplied.
    When both are supplied, we trust ``notional`` as the cost base but
    use ``shares`` for participation math.
    """
    cfg = config or TCAConfig()
    px = _coerce_pos(price)
    sh = _coerce_nonneg(shares)
    notl = _coerce_nonneg(notional)
    adv_v = _coerce_pos(adv)

    if notl is None and sh is not None and px is not None:
        notl = sh * px
    if sh is None and notl is not None and px is not None:
        sh = notl / px

    if notl is None or notl <= 0:
        est = TCAEstimate(
            status="insufficient_inputs",
            participation_cap=cfg.participation_cap,
            round_trip=cfg.round_trip,
            notes=["TCA requires notional or (shares and price)."],
        )
        return est

    participation = None
    overage_bps = 0.0
    over_cap = False
    if adv_v is not None and sh is not None and adv_v > 0:
        participation = sh / adv_v
        if participation > cfg.participation_cap:
            over_cap = True
            overage_units = participation - cfg.participation_cap
            overage_bps = overage_units * cfg.overage_bps_per_cap_unit

    one_side_bps = (
        cfg.commission_bps
        + cfg.spread_bps
        + cfg.slippage_bps
        + overage_bps
    )
    sides = 2.0 if cfg.round_trip else 1.0
    total_bps_rt = one_side_bps * sides
    total_cost = notl * (total_bps_rt / 10000.0)

    notes: list[str] = []
    if adv_v is None:
        notes.append("ADV not supplied — participation/overage not modeled.")
    if over_cap:
        notes.append(
            f"Participation {participation:.2%} exceeds cap "
            f"{cfg.participation_cap:.2%}; overage penalty applied."
        )
    return TCAEstimate(
        status="ok",
        notional=float(notl),
        shares=float(sh or 0.0),
        price=px,
        adv=adv_v,
        participation=participation,
        participation_cap=cfg.participation_cap,
        over_cap=over_cap,
        commission_bps=cfg.commission_bps,
        spread_bps=cfg.spread_bps,
        slippage_bps=cfg.slippage_bps,
        overage_bps=overage_bps,
        total_bps_one_side=one_side_bps,
        total_bps_round_trip=total_bps_rt,
        total_cost=total_cost,
        round_trip=cfg.round_trip,
        notes=notes,
    )


__all__ = [
    "DEFAULT_COMMISSION_BPS",
    "DEFAULT_SPREAD_BPS",
    "DEFAULT_SLIPPAGE_BPS",
    "DEFAULT_PARTICIPATION_CAP",
    "DEFAULT_OVERAGE_BPS_PER_CAP_UNIT",
    "TCA_SCHEMA_VERSION",
    "TCAConfig",
    "TCAEstimate",
    "estimate_tca",
]
