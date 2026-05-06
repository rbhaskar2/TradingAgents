"""Event / catalyst calendar awareness (Phase 1).

Phase 0 added a ``catalyst_uncertainty`` knob to the trading-decision
layer that fired whenever any catalyst keyword (earnings, FDA, ...)
appeared in agent prose. That heuristic is brittle — text mining
catches nothing about *when* the event is.

Phase 1 adds a structured calendar layer. Three modes:

  1. **No data**: no calendar provider configured. Returns
     ``EventCalendar(status="unavailable")`` with a documentation note.
     The decision layer treats this as a *fallback* catalyst
     uncertainty (smaller penalty than a confirmed near-date event).

  2. **User-supplied JSON / dict**: an analyzer can pass a hand-built
     events dict (e.g. earnings_date, ex_dividend_date, fomc, ...).
     We compute "near-date" by comparing each event date to ``as_of``.

  3. **Provider hook**: a future provider can implement
     ``EventProvider.get_events(ticker, as_of)`` and inject the result.
     We do **not** invent events. If the provider raises or returns
     nothing, we record ``status="unavailable"``.

Education / research only — not financial advice.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from typing import Any

EVENT_CALENDAR_SCHEMA_VERSION = "event-calendar/v1"

STATUS_OK = "ok"
STATUS_UNAVAILABLE = "unavailable"
STATUS_NO_EVENTS = "no_events"

# Default near-date window — events within this many days are flagged
# as creating elevated catalyst uncertainty. 7 days matches the
# follow-up date in DecisionConfig.
DEFAULT_NEAR_WINDOW_DAYS = 7


@dataclass
class EventEntry:
    """One scheduled catalyst event for a ticker.

    Fields:

    * ``kind`` — short label (e.g. ``earnings``, ``ex_dividend``,
      ``product_launch``, ``fda``, ``fomc``).
    * ``event_date`` — ISO date string (YYYY-MM-DD). ``None`` if the
      event is "expected" but undated (we record ``date_status="estimated"``).
    * ``date_status`` — ``confirmed | estimated | unknown``.
    * ``note`` — free-form short description.
    * ``source`` — provider that supplied the entry.
    """

    kind: str
    event_date: str | None = None
    date_status: str = "unknown"
    note: str = ""
    source: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EventCalendar:
    """A scoped event calendar for one ticker, as of one date.

    ``status``:
      * ``ok``           — provider returned events.
      * ``no_events``    — provider returned, nothing scheduled.
      * ``unavailable``  — no provider, or provider failed.

    ``near_dated`` lists every event within ``window_days`` of
    ``as_of``. ``has_open_event_window`` is the fast boolean the
    decision layer reads.
    """

    ticker: str = ""
    as_of: str = ""
    status: str = STATUS_UNAVAILABLE
    events: list[EventEntry] = field(default_factory=list)
    near_dated: list[EventEntry] = field(default_factory=list)
    window_days: int = DEFAULT_NEAR_WINDOW_DAYS
    schema_version: str = EVENT_CALENDAR_SCHEMA_VERSION
    notes: list[str] = field(default_factory=list)

    @property
    def has_open_event_window(self) -> bool:
        return bool(self.near_dated)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "ticker": self.ticker,
            "as_of": self.as_of,
            "status": self.status,
            "window_days": self.window_days,
            "events": [e.to_dict() for e in self.events],
            "near_dated": [e.to_dict() for e in self.near_dated],
            "has_open_event_window": self.has_open_event_window,
            "notes": list(self.notes),
        }


def _parse_event_date(s: str | None) -> date | None:
    if not s or not isinstance(s, str):
        return None
    try:
        return date.fromisoformat(s.strip())
    except ValueError:
        return None


def build_calendar_from_dict(
    ticker: str,
    as_of: str,
    payload: dict[str, Any] | None,
    *,
    window_days: int = DEFAULT_NEAR_WINDOW_DAYS,
) -> EventCalendar:
    """Build a calendar from a hand-built events dict.

    ``payload`` shape (all keys optional):

        {
          "earnings_date": "2026-05-12",
          "ex_dividend_date": "2026-05-08",
          "events": [
              {"kind": "fda", "event_date": "2026-05-20", "note": "PDUFA"}
          ]
        }

    Unknown keys are ignored. We never invent dates — a missing /
    unparseable date sets ``date_status="unknown"``.
    """
    cal = EventCalendar(ticker=ticker, as_of=as_of, window_days=window_days)
    if not payload:
        cal.status = STATUS_UNAVAILABLE
        cal.notes.append("No event payload supplied — status unavailable.")
        return cal

    entries: list[EventEntry] = []
    # Sugar fields → entries.
    for sugar_key, kind in (
        ("earnings_date", "earnings"),
        ("ex_dividend_date", "ex_dividend"),
        ("dividend_date", "ex_dividend"),
        ("fomc_date", "fomc"),
        ("fda_pdufa_date", "fda"),
    ):
        v = payload.get(sugar_key)
        if isinstance(v, str) and v.strip():
            d = _parse_event_date(v)
            entries.append(EventEntry(
                kind=kind,
                event_date=v.strip() if d else None,
                date_status="confirmed" if d else "unknown",
                note=f"From '{sugar_key}'.",
                source=str(payload.get("source", "user-supplied")),
            ))

    # Long-form ``events`` list.
    raw = payload.get("events") or []
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            kind = str(item.get("kind") or "event").strip().lower()
            ed = item.get("event_date") or item.get("date")
            d = _parse_event_date(ed) if isinstance(ed, str) else None
            entries.append(EventEntry(
                kind=kind,
                event_date=ed if d else None,
                date_status=("confirmed" if d else str(item.get("date_status") or "unknown")),
                note=str(item.get("note") or ""),
                source=str(item.get("source") or payload.get("source") or "user-supplied"),
            ))

    if not entries:
        cal.status = STATUS_NO_EVENTS
        cal.notes.append("Event payload provided but no parseable entries.")
        return cal

    as_of_d = _parse_event_date(as_of) or date.today()
    near: list[EventEntry] = []
    for e in entries:
        ed = _parse_event_date(e.event_date)
        if ed is None:
            # Undated → conservatively treat as near-dated only when
            # date_status == "estimated"/"unknown" but caller flagged it.
            if e.date_status in ("estimated",):
                near.append(e)
            continue
        days = abs((ed - as_of_d).days)
        if days <= window_days:
            near.append(e)

    cal.events = entries
    cal.near_dated = near
    cal.status = STATUS_OK
    return cal


def unavailable_calendar(
    ticker: str,
    as_of: str,
    *,
    window_days: int = DEFAULT_NEAR_WINDOW_DAYS,
    note: str = "No event-calendar provider configured.",
) -> EventCalendar:
    cal = EventCalendar(
        ticker=ticker, as_of=as_of, window_days=window_days,
        status=STATUS_UNAVAILABLE,
    )
    cal.notes.append(note)
    return cal
