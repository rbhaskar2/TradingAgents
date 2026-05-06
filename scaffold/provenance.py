"""Shared data-provenance schema (Phase 1 research-grade hardening).

Every read-only data path in the scaffold (options chain, quote
snapshot, fund roster, report library row, ...) eventually hands a
blob of numbers up to either a renderer or another scoring layer.
Phase 0 hardened the *math*; Phase 1 hardens the *book-keeping* so a
reader can answer "where did this number come from, is it stale, was
the symbol actually what I asked for?" without having to dig through
upstream code.

This module is intentionally tiny and dependency-free. It defines a
single ``DataProvenance`` dataclass and a couple of helpers. Every
analyzer that consumes data from a vendor / library / CSV is expected
to attach one of these. We never fabricate timestamps — when a vendor
does not surface an ``as_of`` we record ``timestamp=None`` and set
``timestamp_status="unknown"`` so the reader knows the freshness
cannot be verified.

Education / research only — not financial advice.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

# Schema version of the provenance payload itself. Bumped whenever the
# wire shape changes in a backward-incompatible way.
PROVENANCE_SCHEMA_VERSION = "data-provenance/v1"

# Canonical labels for ``timestamp_status``. Kept as constants so tests
# and downstream consumers can import them rather than re-typing magic
# strings.
TS_FRESH = "fresh"            # within `fresh_within_seconds`
TS_RECENT = "recent"          # older than fresh, newer than stale
TS_STALE = "stale"            # older than `stale_after_seconds`
TS_UNKNOWN = "unknown"        # provider did not surface a timestamp
TS_FUTURE = "future"          # timestamp is in the future (clock skew / smoke test)

# Default freshness thresholds (seconds). Conservative — most vendor
# feeds we touch are end-of-day, so anything > 1 day is "stale" by
# default. Per-call overrides are accepted by ``classify_freshness``.
DEFAULT_FRESH_WITHIN_SECONDS = 60 * 60 * 6        # 6 hours
DEFAULT_STALE_AFTER_SECONDS = 60 * 60 * 24 * 2    # 2 days


@dataclass
class DataProvenance:
    """Where this data came from, when, and whether to trust it.

    Fields:

    * ``provider`` — short string identifying the vendor / source.
      Examples: ``"yfinance"``, ``"alpaca"``, ``"local_csv"``,
      ``"unknown"``. Free-form by design — we surface it verbatim.
    * ``requested_symbol`` — the symbol/ticker/path the caller asked
      for. Can be ``None`` for analyzers that don't keyed by symbol
      (e.g. retirement-fund roster).
    * ``actual_symbol`` — the symbol the provider returned data for,
      after any normalization. We flag a mismatch in
      ``symbol_mismatch`` so the consumer can downgrade confidence.
    * ``timestamp`` — best-effort "as-of" of the data, ISO 8601 UTC
      string. ``None`` when the provider doesn't surface one. We do
      NOT fabricate a timestamp from ``datetime.now()`` — see the
      module docstring.
    * ``timestamp_status`` — one of ``fresh|recent|stale|unknown|future``.
    * ``fetched_at`` — wall-clock when *we* fetched / loaded the data.
      Always populated; ISO 8601 UTC.
    * ``stale`` — convenience boolean: True iff status == "stale".
    * ``error`` — short error string when the fetch failed; ``None``
      on success.
    * ``fallback_reason`` — human-readable reason if a fallback path
      was taken (e.g. "primary alpaca feed unavailable, used yahoo").
    * ``notes`` — free-form list of additional notes the analyzer may
      attach.
    * ``schema_version`` — frozen at ``PROVENANCE_SCHEMA_VERSION``.

    The dataclass is intentionally JSON-serializable via
    :func:`dataclasses.asdict`.
    """

    provider: str = "unknown"
    requested_symbol: str | None = None
    actual_symbol: str | None = None
    timestamp: str | None = None
    timestamp_status: str = TS_UNKNOWN
    fetched_at: str = ""
    stale: bool = False
    error: str | None = None
    fallback_reason: str | None = None
    notes: list[str] = field(default_factory=list)
    schema_version: str = PROVENANCE_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["notes"] = list(self.notes)
        d["symbol_mismatch"] = self.symbol_mismatch
        return d

    @property
    def symbol_mismatch(self) -> bool:
        """True iff requested and actual symbol disagree (case-insensitive)."""
        if not self.requested_symbol or not self.actual_symbol:
            return False
        return self.requested_symbol.strip().upper() != self.actual_symbol.strip().upper()


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso(ts: str) -> datetime | None:
    """Parse a permissive subset of ISO-8601 timestamps to UTC datetime.

    Returns ``None`` on failure. Accepts trailing ``Z`` and naive
    timestamps (assumed UTC).
    """
    if not isinstance(ts, str) or not ts.strip():
        return None
    s = ts.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        # Try common date-only / second-precision forms.
        for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
            try:
                dt = datetime.strptime(s, fmt)
                break
            except ValueError:
                continue
        else:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def classify_freshness(
    timestamp: str | None,
    *,
    now: datetime | None = None,
    fresh_within_seconds: int = DEFAULT_FRESH_WITHIN_SECONDS,
    stale_after_seconds: int = DEFAULT_STALE_AFTER_SECONDS,
) -> str:
    """Return one of the ``TS_*`` labels for a given vendor timestamp.

    A ``None`` / unparseable timestamp is ``TS_UNKNOWN`` — we do not
    fabricate a timestamp.
    """
    dt = _parse_iso(timestamp) if timestamp else None
    if dt is None:
        return TS_UNKNOWN
    now_dt = now or datetime.now(timezone.utc)
    delta = (now_dt - dt).total_seconds()
    if delta < 0:
        return TS_FUTURE
    if delta <= fresh_within_seconds:
        return TS_FRESH
    if delta >= stale_after_seconds:
        return TS_STALE
    return TS_RECENT


def make_provenance(
    *,
    provider: str,
    requested_symbol: str | None = None,
    actual_symbol: str | None = None,
    timestamp: str | None = None,
    error: str | None = None,
    fallback_reason: str | None = None,
    notes: list[str] | None = None,
    fresh_within_seconds: int = DEFAULT_FRESH_WITHIN_SECONDS,
    stale_after_seconds: int = DEFAULT_STALE_AFTER_SECONDS,
) -> DataProvenance:
    """Construct a ``DataProvenance`` with auto-classified freshness.

    Use this constructor everywhere instead of building the dataclass
    directly so freshness classification stays consistent across the
    scaffold. ``fetched_at`` is populated to "now" automatically.
    """
    status = classify_freshness(
        timestamp,
        fresh_within_seconds=fresh_within_seconds,
        stale_after_seconds=stale_after_seconds,
    )
    return DataProvenance(
        provider=provider or "unknown",
        requested_symbol=(requested_symbol.strip() if isinstance(requested_symbol, str) else requested_symbol),
        actual_symbol=(actual_symbol.strip() if isinstance(actual_symbol, str) else actual_symbol),
        timestamp=timestamp,
        timestamp_status=status,
        fetched_at=_now_iso(),
        stale=(status == TS_STALE),
        error=error,
        fallback_reason=fallback_reason,
        notes=list(notes or []),
    )


def unknown_provenance(
    provider: str = "unknown",
    *,
    requested_symbol: str | None = None,
    error: str | None = None,
    notes: list[str] | None = None,
) -> DataProvenance:
    """Convenience: a provenance record for "we have no data here".

    Used when a fetch failed entirely or no provider is configured.
    """
    return make_provenance(
        provider=provider,
        requested_symbol=requested_symbol,
        actual_symbol=None,
        timestamp=None,
        error=error,
        fallback_reason=None,
        notes=notes,
    )


@dataclass
class ProviderResult:
    """Generic envelope for a single read-only provider call.

    Many analyzers want to return both the data they fetched and the
    provenance of that fetch. ``ProviderResult.data`` is intentionally
    untyped at this layer — analyzers wrap their own typed payload.
    """

    data: Any
    provenance: DataProvenance

    def to_dict(self) -> dict[str, Any]:
        # ``data`` may already be a dataclass / dict / list. Best-effort
        # serialize it; analyzers that need precise control should
        # serialize it themselves before constructing the envelope.
        if hasattr(self.data, "to_dict") and callable(self.data.to_dict):
            d = self.data.to_dict()
        else:
            try:
                d = asdict(self.data)
            except TypeError:
                d = self.data
        return {"data": d, "provenance": self.provenance.to_dict()}
