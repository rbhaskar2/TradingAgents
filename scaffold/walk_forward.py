"""Walk-forward validation scaffolding — Phase 3.

Provides a stable schema and helpers for train/test period splits and
out-of-sample (OOS) flags. The trading-decision layer here is a
*read-only* planner — it does not train a model. So in practice the
walk-forward report we attach to a trade plan is almost always
``status="not_applicable"``. We still expose:

  * ``WalkForwardWindow``    — single (train_start, train_end,
                               test_start, test_end, is_oos) record.
  * ``WalkForwardReport``    — list of windows + assumptions + status.
  * ``rolling_windows(...)`` — deterministic window generator over a
                               sorted list of dates.
  * ``not_applicable_walk_forward(...)`` — the typical placeholder a
                                          trade plan attaches.

Education / research only — not financial advice.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from typing import Any, Sequence

WALK_FORWARD_SCHEMA_VERSION = "walk-forward/v1"

STATUS_OK = "ok"
STATUS_NOT_APPLICABLE = "not_applicable"
STATUS_INSUFFICIENT_DATA = "insufficient_data"


@dataclass
class WalkForwardWindow:
    """One train/test window.

    ``is_oos`` indicates that the test window is strictly after the
    train window — the standard walk-forward invariant. We expose it
    explicitly so consumers can assert it without re-deriving from
    dates.
    """

    train_start: str
    train_end: str
    test_start: str
    test_end: str
    is_oos: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WalkForwardReport:
    """Aggregate walk-forward output. Schema-stable for future use."""

    schema_version: str = WALK_FORWARD_SCHEMA_VERSION
    status: str = STATUS_NOT_APPLICABLE
    windows: list[WalkForwardWindow] = field(default_factory=list)
    n_windows: int = 0
    train_size: int = 0
    test_size: int = 0
    step: int = 0
    notes: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=lambda: [
        "Walk-forward is a research scaffolding; this scaffold does "
        "not train models, so by default status=not_applicable.",
        "When windows ARE generated they are strictly out-of-sample "
        "(test starts strictly after train_end).",
    ])

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "status": self.status,
            "windows": [w.to_dict() for w in self.windows],
            "n_windows": self.n_windows,
            "train_size": self.train_size,
            "test_size": self.test_size,
            "step": self.step,
            "notes": list(self.notes),
            "assumptions": list(self.assumptions),
        }


def not_applicable_walk_forward(
    note: str = "no model training in this scaffold",
) -> WalkForwardReport:
    """The default placeholder a trade plan attaches."""
    return WalkForwardReport(
        status=STATUS_NOT_APPLICABLE,
        notes=[note],
    )


def _to_iso(d: Any) -> str | None:
    if d is None:
        return None
    if isinstance(d, datetime):
        return d.date().isoformat()
    if isinstance(d, date):
        return d.isoformat()
    s = str(d).strip().replace("T", " ").split(" ")[0]
    try:
        return date.fromisoformat(s).isoformat()
    except ValueError:
        return None


def rolling_windows(
    dates: Sequence[Any],
    *,
    train_size: int,
    test_size: int,
    step: int | None = None,
) -> WalkForwardReport:
    """Generate deterministic walk-forward windows over a list of dates.

    Each window is a ``(train_size)`` contiguous slice followed by a
    strictly-later ``(test_size)`` slice; we advance by ``step``
    (default = ``test_size``) until we run out of dates.

    The function operates on whatever date series is supplied — it
    does not synthesize calendar days. Bad inputs degrade to status =
    ``insufficient_data`` rather than fabricating windows.
    """
    train_size = int(train_size)
    test_size = int(test_size)
    if step is None:
        step = test_size
    step = int(step)
    if train_size <= 0 or test_size <= 0 or step <= 0:
        return WalkForwardReport(
            status=STATUS_INSUFFICIENT_DATA,
            train_size=max(0, train_size),
            test_size=max(0, test_size),
            step=max(0, step),
            notes=["train_size, test_size, step must all be positive"],
        )
    iso = [d for d in (_to_iso(x) for x in dates or []) if d is not None]
    iso = sorted(set(iso))
    if len(iso) < train_size + test_size:
        return WalkForwardReport(
            status=STATUS_INSUFFICIENT_DATA,
            train_size=train_size,
            test_size=test_size,
            step=step,
            notes=[
                f"need at least {train_size + test_size} dates, got {len(iso)}"
            ],
        )
    windows: list[WalkForwardWindow] = []
    i = 0
    while i + train_size + test_size <= len(iso):
        train = iso[i:i + train_size]
        test = iso[i + train_size:i + train_size + test_size]
        is_oos = test[0] > train[-1]
        windows.append(WalkForwardWindow(
            train_start=train[0],
            train_end=train[-1],
            test_start=test[0],
            test_end=test[-1],
            is_oos=is_oos,
        ))
        i += step
    return WalkForwardReport(
        status=STATUS_OK if windows else STATUS_INSUFFICIENT_DATA,
        windows=windows,
        n_windows=len(windows),
        train_size=train_size,
        test_size=test_size,
        step=step,
        notes=[] if windows else ["no windows fit the supplied date range"],
    )


__all__ = [
    "WALK_FORWARD_SCHEMA_VERSION",
    "STATUS_OK",
    "STATUS_NOT_APPLICABLE",
    "STATUS_INSUFFICIENT_DATA",
    "WalkForwardWindow",
    "WalkForwardReport",
    "not_applicable_walk_forward",
    "rolling_windows",
]
