"""Portfolio holdings ingestion + concentration analysis (Phase 1).

The trading-decision layer in Phase 0 left ``portfolio_fit`` as
hardcoded ``None`` placeholders. Phase 1 wires in optional holdings
input so the planner can:

  * Flag concentration risk when a candidate ticker would push the
    holding above a configurable per-ticker weight cap.
  * Flag sector concentration when a sector's weight exceeds a cap.
  * Surface ``portfolio_fit`` with a status of ``unknown`` (no
    holdings provided), ``ok``, or ``concentration_risk``.

The holdings file is **never** committed to the repo. It is loaded at
runtime from a path the user supplies via ``--holdings-csv`` or via
the ``portfolio_holdings_csv`` field of ``settings.json``. We do
*not* bundle a sample holdings CSV (and the loader rejects loading
from inside the repo's ``scaffold/`` tree to avoid accidental leaks).

CSV schema (header row is required, case-insensitive):

    ticker,quantity,price,value,sector
    AAPL,10,180,1800,Technology
    XOM,20,110,2200,Energy
    CASH,,,5000,Cash

Only ``ticker`` is mandatory. ``value`` is computed from
``quantity * price`` if missing; ``sector`` defaults to ``Unknown``;
``CASH`` rows are accepted and contribute to total portfolio value
but never count toward sector concentration in equities.

Education / research only — not financial advice.
"""

from __future__ import annotations

import csv
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

HOLDINGS_SCHEMA_VERSION = "portfolio-holdings/v1"

# Status labels for the portfolio_fit assessment. Importable so tests
# can match on a constant.
FIT_UNKNOWN = "unknown"
FIT_OK = "ok"
FIT_CONCENTRATION_RISK = "concentration_risk"
FIT_NEW_POSITION = "new_position"

# Default thresholds — conservative; configurable via DecisionConfig.
DEFAULT_TICKER_WEIGHT_CAP_PCT = 5.0       # any single ticker > 5% triggers a flag
DEFAULT_SECTOR_WEIGHT_CAP_PCT = 25.0      # any single sector > 25% triggers a flag

# Required+optional column names. We accept both common header
# variants (case- and whitespace-insensitive).
_TICKER_KEYS = ("ticker", "symbol")
_QUANTITY_KEYS = ("quantity", "qty", "shares")
_PRICE_KEYS = ("price", "last_price", "cost", "avg_price", "average_price")
_VALUE_KEYS = ("value", "market_value", "amount")
_SECTOR_KEYS = ("sector", "category", "industry")


@dataclass
class Holding:
    """One row in the user's holdings file."""

    ticker: str
    quantity: float | None = None
    price: float | None = None
    value: float | None = None
    sector: str = "Unknown"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Portfolio:
    """Loaded holdings + computed totals.

    ``holdings`` is the raw row-by-row view; ``total_value`` is the
    sum of ``value`` across non-NaN rows; ``ticker_weights`` and
    ``sector_weights`` are pre-computed so the decision layer doesn't
    need to recompute them per call.

    ``schema_version`` is fixed at ``HOLDINGS_SCHEMA_VERSION``.

    The portfolio carries the source ``path`` so the decision layer
    can attach provenance, but the path is **never** echoed into JSON
    written to disk (we don't want a private filename leaking via the
    report library).
    """

    holdings: list[Holding] = field(default_factory=list)
    total_value: float = 0.0
    ticker_weights: dict[str, float] = field(default_factory=dict)
    sector_weights: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    schema_version: str = HOLDINGS_SCHEMA_VERSION
    # ``source_label`` is a *redacted* identifier (e.g. "user-supplied
    # CSV (12 rows)") — never the path. Analyzers can echo this safely.
    source_label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "holdings": [h.to_dict() for h in self.holdings],
            "total_value": self.total_value,
            "ticker_weights": dict(self.ticker_weights),
            "sector_weights": dict(self.sector_weights),
            "warnings": list(self.warnings),
            "source_label": self.source_label,
        }


def _norm_key(s: str) -> str:
    return (s or "").strip().lower().replace(" ", "_")


def _coerce_float(v: Any) -> float | None:
    if v is None or v == "":
        return None
    try:
        f = float(str(v).replace(",", "").replace("$", "").strip())
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return f


def _pick(row: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for k in keys:
        if k in row:
            return row[k]
    return None


def parse_holdings_rows(rows: list[dict[str, Any]]) -> Portfolio:
    """Pure helper — parse already-decoded CSV rows into a ``Portfolio``.

    Rejects rows missing a ticker. Computes value from qty*price when
    only those are present.
    """
    holdings: list[Holding] = []
    warnings: list[str] = []
    for raw in rows:
        norm = {_norm_key(k): v for k, v in raw.items() if k}
        ticker_raw = _pick(norm, _TICKER_KEYS)
        if not ticker_raw or not str(ticker_raw).strip():
            warnings.append("Row missing ticker — skipped.")
            continue
        ticker = str(ticker_raw).strip().upper()
        qty = _coerce_float(_pick(norm, _QUANTITY_KEYS))
        price = _coerce_float(_pick(norm, _PRICE_KEYS))
        value = _coerce_float(_pick(norm, _VALUE_KEYS))
        if value is None and qty is not None and price is not None:
            value = round(qty * price, 4)
        sector_raw = _pick(norm, _SECTOR_KEYS)
        sector = str(sector_raw).strip() if isinstance(sector_raw, str) and sector_raw.strip() else "Unknown"
        if ticker == "CASH" and sector == "Unknown":
            sector = "Cash"
        holdings.append(Holding(
            ticker=ticker, quantity=qty, price=price, value=value, sector=sector,
        ))

    total = sum((h.value or 0.0) for h in holdings)
    weights: dict[str, float] = {}
    sector_weights: dict[str, float] = {}
    if total > 0:
        for h in holdings:
            v = h.value or 0.0
            w = round((v / total) * 100.0, 4)
            # If the same ticker appears multiple times (e.g. lots),
            # sum the weights.
            weights[h.ticker] = round(weights.get(h.ticker, 0.0) + w, 4)
            sector_weights[h.sector] = round(sector_weights.get(h.sector, 0.0) + w, 4)
    elif holdings:
        warnings.append(
            "Holdings rows present but total value is zero — weights "
            "cannot be computed. Provide value or quantity*price."
        )

    label = f"user-supplied holdings ({len(holdings)} rows)" if holdings else "empty holdings"
    return Portfolio(
        holdings=holdings,
        total_value=round(total, 4),
        ticker_weights=weights,
        sector_weights=sector_weights,
        warnings=warnings,
        source_label=label,
    )


def _is_inside_repo_scaffold(path: Path) -> bool:
    """Refuse to load holdings CSVs from inside the repo.

    Holdings files are private. We don't want a user accidentally
    pointing at ``scaffold/uploads/something.csv`` and having that
    path echoed back into a report. The check is best-effort — it
    looks for the ``scaffold/`` directory that contains *this*
    module on the resolved holdings path.
    """
    try:
        rp = path.resolve()
        # The scaffold/ dir holding this module:
        my_scaffold = Path(__file__).resolve().parent
        # Refuse if holdings are inside scaffold/ (uploads, runs, etc).
        try:
            rp.relative_to(my_scaffold)
            return True
        except ValueError:
            return False
    except OSError:
        return False


def load_holdings_csv(
    path: str | os.PathLike[str] | None,
    *,
    allow_inside_repo: bool = False,
) -> Portfolio:
    """Load a holdings CSV from disk.

    Returns an empty ``Portfolio`` when ``path`` is None / blank or the
    file is missing. Never raises on parse error — surfaces issues via
    ``Portfolio.warnings`` so the decision layer can report
    ``portfolio_fit=unknown`` cleanly.

    By default we refuse paths inside the repo's ``scaffold/`` tree
    (see ``_is_inside_repo_scaffold``). Tests can opt in via
    ``allow_inside_repo=True``.
    """
    if not path:
        return Portfolio(source_label="no holdings provided")
    p = Path(str(path)).expanduser()
    if not p.exists() or not p.is_file():
        pf = Portfolio(source_label="holdings file not found")
        pf.warnings.append(f"Holdings file not found: {p.name}")
        return pf
    if not allow_inside_repo and _is_inside_repo_scaffold(p):
        pf = Portfolio(source_label="rejected: holdings path inside repo scaffold/")
        pf.warnings.append(
            "Refusing to load holdings from inside scaffold/ — keep "
            "private holdings files outside the repo to avoid leaks."
        )
        return pf
    try:
        with p.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            rows = [dict(r) for r in reader]
    except (OSError, csv.Error) as exc:
        pf = Portfolio(source_label="holdings parse error")
        pf.warnings.append(f"Could not read holdings CSV: {exc}")
        return pf
    return parse_holdings_rows(rows)


def assess_portfolio_fit(
    ticker: str,
    portfolio: Portfolio | None,
    *,
    ticker_weight_cap_pct: float = DEFAULT_TICKER_WEIGHT_CAP_PCT,
    sector_weight_cap_pct: float = DEFAULT_SECTOR_WEIGHT_CAP_PCT,
    sector_hint: str | None = None,
) -> dict[str, Any]:
    """Evaluate the portfolio_fit for a single candidate ticker.

    Returns a dict with the shape:

        {
          "status": "unknown" | "ok" | "concentration_risk" | "new_position",
          "current_weight_pct": float | None,
          "sector": str | "unknown",
          "sector_weight_pct": float | None,
          "ticker_weight_cap_pct": float,
          "sector_weight_cap_pct": float,
          "flags": [...],
          "notes": [...]
        }

    When ``portfolio`` is None or has no holdings, status is
    ``unknown`` and weights are None — we never silently return zero
    (that would imply we *checked* and the ticker is absent).
    """
    notes: list[str] = []
    flags: list[str] = []
    if portfolio is None or not portfolio.holdings or portfolio.total_value <= 0:
        return {
            "status": FIT_UNKNOWN,
            "current_weight_pct": None,
            "sector": "unknown",
            "sector_weight_pct": None,
            "ticker_weight_cap_pct": ticker_weight_cap_pct,
            "sector_weight_cap_pct": sector_weight_cap_pct,
            "flags": [],
            "notes": ["No holdings provided — portfolio fit unknown."],
        }

    t = (ticker or "").strip().upper()
    cur_weight = portfolio.ticker_weights.get(t)
    sector = "unknown"
    # Find sector by looking up the first matching holding.
    for h in portfolio.holdings:
        if h.ticker == t:
            sector = h.sector or "Unknown"
            break
    if sector == "unknown" and sector_hint:
        sector = sector_hint
        notes.append(
            f"Ticker {t} not in current holdings; using sector hint "
            f"'{sector_hint}' for sector concentration check only."
        )

    sector_weight = portfolio.sector_weights.get(sector) if sector != "unknown" else None

    if cur_weight is None:
        status = FIT_NEW_POSITION
        notes.append(f"{t} is not currently in the portfolio.")
    elif cur_weight > ticker_weight_cap_pct:
        status = FIT_CONCENTRATION_RISK
        flags.append(
            f"Ticker {t} weight {cur_weight:.2f}% exceeds cap "
            f"{ticker_weight_cap_pct:.2f}%."
        )
    else:
        status = FIT_OK

    if sector_weight is not None and sector_weight > sector_weight_cap_pct:
        flags.append(
            f"Sector '{sector}' weight {sector_weight:.2f}% exceeds cap "
            f"{sector_weight_cap_pct:.2f}%."
        )
        # Sector concentration overrides "ok" / "new_position" with the
        # explicit risk label. We never *down*grade an existing risk.
        if status in (FIT_OK, FIT_NEW_POSITION):
            status = FIT_CONCENTRATION_RISK

    if sector == "unknown":
        notes.append(
            "Sector unavailable — sector concentration check skipped."
        )

    return {
        "status": status,
        "current_weight_pct": cur_weight,
        "sector": sector,
        "sector_weight_pct": sector_weight,
        "ticker_weight_cap_pct": ticker_weight_cap_pct,
        "sector_weight_cap_pct": sector_weight_cap_pct,
        "flags": flags,
        "notes": notes,
    }
