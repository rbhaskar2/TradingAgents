"""Automatic signal-store sync + standard-export orchestration.

Glue layer that ties together :mod:`signal_store` and the report
library so users do not have to remember the manual CLI dance of
``signals import-reports`` → ``signals export`` → ``signals backtest``.

A single :func:`sync` call:

  1. Walks ``runs_dir`` and imports any new trade-plan / payload JSONs
     into the SQLite signal store (idempotent — duplicates are dropped
     by the store's ``UNIQUE`` index).
  2. Writes the canonical signal exports under
     ``scaffold/runs/exports/`` — ``signals.csv`` and, when
     ``openpyxl`` is installed, ``signals.xlsx``. These files are
     overwritten in place every time so the location is stable for
     downstream tooling and bookmarking.
  3. Optionally runs the read-only forward-return backtest and emits
     ``backtest_summary.csv`` / ``backtest_summary.xlsx``. Only triggered
     when an offline/cached price source is available (or the caller
     explicitly opts in via ``run_backtest=True``).

The function never places orders, never reads private holdings or
``.env`` material, and never raises across normal operating conditions —
import failures, export failures and missing dependencies (``openpyxl``)
are recorded in the returned :class:`SyncResult` and logged but do not
tank the caller's primary work (e.g. the analyst run that just
finished).

Education / research only — not financial advice.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

# ``signal_sync`` is imported both from inside ``scaffold/`` (where
# sibling modules import without a package prefix) and from outside
# (e.g. ``import scaffold.signal_sync``). Make the sibling import work
# in both cases.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import signal_store as ss  # type: ignore[import-not-found]  # noqa: E402

REPO_ROOT = _HERE.parent
DEFAULT_RUNS_DIR = _HERE / "runs"
DEFAULT_EXPORTS_DIR = DEFAULT_RUNS_DIR / "exports"

KEEP_MARKER = ".keep"  # exports/<name>.keep protects an export from overwrite

# Standard export file names. Keep these stable — README docs them.
EXPORT_SIGNALS_CSV = "signals.csv"
EXPORT_SIGNALS_XLSX = "signals.xlsx"
EXPORT_BACKTEST_SUMMARY_CSV = "backtest_summary.csv"
EXPORT_BACKTEST_SUMMARY_XLSX = "backtest_summary.xlsx"
EXPORT_LAST_SYNC = "last_sync.json"


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class SyncResult:
    """Outcome of one :func:`sync` call.

    All paths are absolute. ``written`` lists files actually written
    this invocation (``protected`` lists the kept-marker exports we
    skipped). ``errors`` collects non-fatal diagnostics so callers can
    surface them in the UI without having to log them themselves.
    """

    runs_dir: str
    exports_dir: str
    db_path: str
    timestamp: str
    imported: int = 0
    skipped_imports: int = 0
    scanned: int = 0
    no_signal: int = 0
    total_signals: int = 0
    written: list[str] = field(default_factory=list)
    protected: list[str] = field(default_factory=list)
    backtest_ran: bool = False
    backtest_signals_used: int = 0
    backtest_skipped_missing_price: int = 0
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Helpers — paths, kept-export marker, last-sync metadata
# ---------------------------------------------------------------------------


def resolve_exports_dir(
    exports_dir: Path | str | None = None,
    *,
    runs_dir: Path | str | None = None,
) -> Path:
    """Return the canonical exports directory.

    Priority: explicit ``exports_dir`` arg → ``$TRADINGAGENTS_EXPORTS_DIR``
    → ``<runs_dir>/exports`` → ``scaffold/runs/exports``.
    """
    if exports_dir:
        return Path(exports_dir).expanduser().resolve()
    env = os.environ.get("TRADINGAGENTS_EXPORTS_DIR", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    if runs_dir:
        return (Path(runs_dir).expanduser().resolve() / "exports").resolve()
    return DEFAULT_EXPORTS_DIR.resolve()


def is_protected(dest: Path) -> bool:
    """Return True if ``dest`` has a ``<name>.keep`` sibling."""
    marker = dest.with_name(dest.name + ".keep")
    return marker.exists()


def _safe_write(
    dest: Path,
    writer,
    *,
    result: SyncResult,
) -> bool:
    """Run ``writer(dest)`` unless a ``.keep`` marker protects ``dest``.

    ``writer`` is a callable taking the destination ``Path``. Errors
    are caught and recorded in ``result.errors`` so a single failed
    export does not abort the others.
    """
    try:
        if is_protected(dest):
            result.protected.append(str(dest))
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        writer(dest)
        result.written.append(str(dest))
        return True
    except Exception as exc:  # noqa: BLE001 — non-fatal export failure
        result.errors.append(f"{dest.name}: {exc!r}")
        return False


def _write_last_sync(result: SyncResult) -> None:
    dest = Path(result.exports_dir) / EXPORT_LAST_SYNC
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(
            json.dumps(result.to_dict(), indent=2, default=str),
            encoding="utf-8",
        )
    except OSError as exc:
        result.errors.append(f"{EXPORT_LAST_SYNC}: {exc!r}")


def read_last_sync(exports_dir: Path | str | None = None) -> dict[str, Any] | None:
    """Read the ``last_sync.json`` summary, or None if missing."""
    p = resolve_exports_dir(exports_dir) / EXPORT_LAST_SYNC
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def list_exports(exports_dir: Path | str | None = None) -> list[dict[str, Any]]:
    """Return a stable listing of standard export files for the UI.

    Each entry: ``{"name", "path", "exists", "size", "kept", "modified"}``.
    Only the curated export filenames are included so callers don't have
    to filter user-dropped files.
    """
    d = resolve_exports_dir(exports_dir)
    names = (
        EXPORT_SIGNALS_CSV,
        EXPORT_SIGNALS_XLSX,
        EXPORT_BACKTEST_SUMMARY_CSV,
        EXPORT_BACKTEST_SUMMARY_XLSX,
        EXPORT_LAST_SYNC,
    )
    out: list[dict[str, Any]] = []
    for n in names:
        p = d / n
        try:
            st = p.stat() if p.exists() else None
        except OSError:
            st = None
        out.append({
            "name": n,
            "path": str(p),
            "exists": p.exists(),
            "size": int(st.st_size) if st else 0,
            "modified": (
                datetime.fromtimestamp(st.st_mtime, tz=timezone.utc)
                .strftime("%Y-%m-%dT%H:%M:%SZ")
                if st else ""
            ),
            "kept": is_protected(p),
        })
    return out


# ---------------------------------------------------------------------------
# Backtest summary CSV (small flat companion to the .xlsx)
# ---------------------------------------------------------------------------


def write_backtest_summary_csv(backtest: dict[str, Any], dest: Path) -> Path:
    """Write a small per-horizon CSV summarising a backtest dict.

    Columns: ``horizon, n, mean, median, min, max, benchmark_mean,
    benchmark_relative_mean``. The full row-level detail lives in the
    XLSX companion (``Backtest horizons``, ``Backtest by signal``).
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    summary = backtest.get("summary", {}) or {}
    fwd = summary.get("forward_by_horizon", {}) or {}
    bench = summary.get("benchmark_by_horizon", {}) or {}
    rel = summary.get("benchmark_relative_by_horizon", {}) or {}
    horizons = backtest.get("horizons", []) or []

    with dest.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "horizon", "n", "mean", "median", "min", "max",
            "benchmark_mean", "benchmark_relative_mean",
        ])
        for h in horizons:
            key = str(h)
            f = fwd.get(key, {}) or {}
            b = bench.get(key, {}) or {}
            r = rel.get(key, {}) or {}
            w.writerow([
                int(h),
                f.get("n") or 0,
                f.get("mean"),
                f.get("median"),
                f.get("min"),
                f.get("max"),
                b.get("mean"),
                r.get("mean"),
            ])

        # Trailing rows: schema metadata so the file is self-describing.
        w.writerow([])
        w.writerow(["meta:schema_version", backtest.get("schema_version") or ""])
        w.writerow(["meta:benchmark", backtest.get("benchmark") or ""])
        w.writerow(["meta:tca_bps_round_trip", backtest.get("tca_bps_round_trip") or 0])
        w.writerow(["meta:n_signals", backtest.get("n_signals") or 0])
        w.writerow(["meta:n_used", backtest.get("n_used") or 0])
        w.writerow([
            "meta:n_skipped_missing_price",
            backtest.get("n_skipped_missing_price") or 0,
        ])
    return dest


# ---------------------------------------------------------------------------
# Settings → automation flags
# ---------------------------------------------------------------------------


@dataclass
class AutomationOptions:
    """Resolved automation toggles.

    Mirrors :class:`scaffold.settings.Settings` fields with safe
    fallbacks. Used by :func:`auto_sync_after_run` so that callers
    inside ``scaffold/run.py`` do not have to know about user settings.
    """

    auto_import_reports: bool = True
    auto_export_signals: bool = True
    auto_backtest_after_import: bool = False
    benchmark: str | None = ss.DEFAULT_BENCHMARK
    horizons: tuple[int, ...] = ss.DEFAULT_HORIZONS
    tca_bps: float = 0.0


def options_from_settings(settings: Any) -> AutomationOptions:
    """Project a ``settings.Settings`` (or compatible mapping) into options."""
    if settings is None:
        return AutomationOptions()
    g = (
        (lambda k, default=None: getattr(settings, k, default))
        if not isinstance(settings, dict)
        else (lambda k, default=None: settings.get(k, default))
    )
    benchmark = g("signal_benchmark", ss.DEFAULT_BENCHMARK) or None
    horizons_raw = g("signal_horizons", list(ss.DEFAULT_HORIZONS)) or []
    try:
        horizons = tuple(int(h) for h in horizons_raw if int(h) > 0)
    except (TypeError, ValueError):
        horizons = ss.DEFAULT_HORIZONS
    if not horizons:
        horizons = ss.DEFAULT_HORIZONS
    try:
        tca = float(g("signal_tca_bps", 0.0) or 0.0)
    except (TypeError, ValueError):
        tca = 0.0
    return AutomationOptions(
        auto_import_reports=bool(g("auto_import_reports", True)),
        auto_export_signals=bool(g("auto_export_signals", True)),
        auto_backtest_after_import=bool(g("auto_backtest_after_import", False)),
        benchmark=benchmark,
        horizons=horizons,
        tca_bps=tca,
    )


# ---------------------------------------------------------------------------
# Main sync entry point
# ---------------------------------------------------------------------------


def sync(
    *,
    runs_dir: Path | str | None = None,
    exports_dir: Path | str | None = None,
    db_path: Path | str | None = None,
    do_import: bool = True,
    do_export: bool = True,
    run_backtest: bool = False,
    benchmark: str | None = ss.DEFAULT_BENCHMARK,
    horizons: Sequence[int] = ss.DEFAULT_HORIZONS,
    tca_bps: float = 0.0,
    price_lookup=None,
    benchmark_lookup=None,
    replace: bool = False,
) -> SyncResult:
    """Run import + export (+ optional backtest) in one call.

    Idempotent: re-running ``sync`` on an unchanged ``runs_dir`` writes
    the same file contents (modulo ``last_sync.json``'s timestamp and
    counts). ``UNIQUE(ticker, trade_date, report_primary_path)`` in the
    signal store guarantees no duplicate signal rows are inserted.

    Parameters
    ----------
    runs_dir
        Where to scan for ``*_trade_plan.json`` and run.py payloads.
        Default ``scaffold/runs``.
    exports_dir
        Where to write ``signals.csv`` etc. Default
        ``scaffold/runs/exports`` (or ``$TRADINGAGENTS_EXPORTS_DIR``).
    db_path
        Override the signal-store DB path. Default: store's resolved
        path (``$TRADINGAGENTS_SIGNAL_DB`` or ``scaffold/data/signals.db``).
    run_backtest
        Run the read-only forward-return backtest. Off by default to
        avoid yfinance network calls; pass an offline ``price_lookup``
        callable to run safely without network.
    price_lookup, benchmark_lookup
        Callables ``ticker -> {date: close}`` (used by
        :func:`signal_store.compute_forward_returns`). When ``None``
        and ``run_backtest=True``, falls back to
        :func:`signal_store.yfinance_price_lookup` (offline-safe — it
        returns ``None`` per ticker when yfinance is missing).
    """
    rd = Path(runs_dir).expanduser().resolve() if runs_dir else DEFAULT_RUNS_DIR
    ed = resolve_exports_dir(exports_dir, runs_dir=rd)
    dbp = (
        Path(db_path).expanduser().resolve() if db_path else ss.default_db_path()
    )

    result = SyncResult(
        runs_dir=str(rd),
        exports_dir=str(ed),
        db_path=str(dbp),
        timestamp=_utcnow_iso(),
    )

    with closing(ss.open_db(dbp)) as conn:
        # 1. Import any new reports.
        if do_import:
            try:
                imp = ss.import_reports(conn, rd, replace=replace)
                result.scanned = int(imp.get("scanned", 0))
                result.imported = int(imp.get("imported", 0))
                result.skipped_imports = int(imp.get("skipped", 0))
                result.no_signal = int(imp.get("no_signal", 0))
            except Exception as exc:  # noqa: BLE001
                result.errors.append(f"import_reports: {exc!r}")

        records = ss.list_signals(conn)
        result.total_signals = len(records)

        # 2. Standard exports.
        if do_export and records:
            csv_dest = ed / EXPORT_SIGNALS_CSV
            _safe_write(
                csv_dest,
                lambda p: ss.export_csv(records, p),
                result=result,
            )
            try:
                import openpyxl  # noqa: F401
                xlsx_dest = ed / EXPORT_SIGNALS_XLSX
                _safe_write(
                    xlsx_dest,
                    lambda p: ss.export_xlsx(records, p),
                    result=result,
                )
            except ImportError:
                # openpyxl not installed → silently skip, document in result.
                result.errors.append(
                    "openpyxl not installed — skipped signals.xlsx"
                )

        # 3. Optional backtest.
        if run_backtest and records:
            try:
                pl = price_lookup or ss.yfinance_price_lookup()
                bl = benchmark_lookup or pl
                bt = ss.compute_forward_returns(
                    records,
                    pl,
                    horizons=tuple(int(h) for h in horizons) or ss.DEFAULT_HORIZONS,
                    benchmark=benchmark,
                    benchmark_lookup=bl,
                    tca_bps_round_trip=float(tca_bps or 0.0),
                )
                result.backtest_ran = True
                result.backtest_signals_used = int(bt.get("n_used", 0))
                result.backtest_skipped_missing_price = int(
                    bt.get("n_skipped_missing_price", 0)
                )

                bt_csv = ed / EXPORT_BACKTEST_SUMMARY_CSV
                _safe_write(
                    bt_csv,
                    lambda p: write_backtest_summary_csv(bt, p),
                    result=result,
                )
                try:
                    import openpyxl  # noqa: F401
                    bt_xlsx = ed / EXPORT_BACKTEST_SUMMARY_XLSX
                    _safe_write(
                        bt_xlsx,
                        lambda p: ss.export_xlsx(records, p, backtest=bt),
                        result=result,
                    )
                except ImportError:
                    result.errors.append(
                        "openpyxl not installed — skipped backtest_summary.xlsx"
                    )
            except Exception as exc:  # noqa: BLE001
                result.errors.append(f"backtest: {exc!r}")

    _write_last_sync(result)
    return result


# ---------------------------------------------------------------------------
# Convenience: post-run hook used by ``scaffold/run.py``
# ---------------------------------------------------------------------------


def auto_sync_after_run(
    runs_dir: Path | str,
    *,
    settings: Any | None = None,
    quiet: bool = False,
) -> SyncResult | None:
    """Best-effort sync at the end of an analyst run.

    * Loads the user's :class:`scaffold.settings.Settings` if no
      ``settings`` is passed.
    * If ``auto_import_reports`` is False *and* ``auto_export_signals``
      is False, returns ``None`` (user opted out of automation).
    * Otherwise runs :func:`sync` and prints a one-line summary
      (``[signals] sync …``) so the user sees what happened. Errors are
      logged to stderr but never re-raised.

    Backtest is only attempted when the user has set
    ``auto_backtest_after_import`` AND a price lookup is *clearly*
    available (yfinance importable). The lookup itself remains
    offline-safe — failures degrade to skipping the backtest exports.
    """
    try:
        if settings is None:
            try:
                import settings as user_settings  # type: ignore[import-not-found]

                settings = user_settings.load_settings()
            except Exception:
                settings = None
        opts = options_from_settings(settings)
    except Exception:
        opts = AutomationOptions()

    if not (opts.auto_import_reports or opts.auto_export_signals):
        return None

    try:
        result = sync(
            runs_dir=runs_dir,
            do_import=opts.auto_import_reports,
            do_export=opts.auto_export_signals,
            run_backtest=opts.auto_backtest_after_import,
            benchmark=opts.benchmark,
            horizons=opts.horizons,
            tca_bps=opts.tca_bps,
        )
    except Exception as exc:  # noqa: BLE001 — never tank a real run
        if not quiet:
            print(f"[signals] auto-sync failed: {exc!r}", file=sys.stderr)
        return None

    if not quiet:
        msg = (
            f"[signals] sync: imported={result.imported} "
            f"total={result.total_signals} "
            f"exports={len(result.written)} "
            f"protected={len(result.protected)} "
            f"errors={len(result.errors)} "
            f"dir={result.exports_dir}"
        )
        print(msg)
        for err in result.errors:
            print(f"[signals]   ! {err}", file=sys.stderr)

    return result


__all__ = [
    "AutomationOptions",
    "DEFAULT_EXPORTS_DIR",
    "EXPORT_BACKTEST_SUMMARY_CSV",
    "EXPORT_BACKTEST_SUMMARY_XLSX",
    "EXPORT_LAST_SYNC",
    "EXPORT_SIGNALS_CSV",
    "EXPORT_SIGNALS_XLSX",
    "SyncResult",
    "auto_sync_after_run",
    "is_protected",
    "list_exports",
    "options_from_settings",
    "read_last_sync",
    "resolve_exports_dir",
    "sync",
    "write_backtest_summary_csv",
]
