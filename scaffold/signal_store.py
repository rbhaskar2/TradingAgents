"""Persistent local signal store + backtest layer (read-only research).

The signal store is a small SQLite database that records every signal
emitted by the trading-decision layer (or imported from existing JSON
report sidecars). It is **never used to place orders** — it exists so
that future runs can compute realized forward returns against the same
universe of signals, run event-study backtests, and export
caveat-led summaries.

Default location:
  * Repo-local fallback at ``scaffold/data/signals.db`` (gitignored).
  * Override with ``$TRADINGAGENTS_SIGNAL_DB`` to e.g.
    ``~/.tradingagents/signals.db`` (also gitignored as the whole
    ``~/.tradingagents/`` tree is excluded).

Schema (``signal/v1``)::

    signals (
        id INTEGER PK,
        ticker TEXT NOT NULL,
        trade_date TEXT NOT NULL,           -- yyyy-mm-dd
        created_at TEXT NOT NULL,           -- ISO8601 UTC
        signal TEXT NOT NULL,               -- BUY/HOLD/SELL/...
        confidence REAL,                    -- 0-100
        final_status TEXT,                  -- "fresh" / "stale" / ...
        current_price REAL,
        reference_price_source TEXT,
        provider TEXT,                      -- yfinance / alpaca / ...
        deep_model TEXT,
        quick_model TEXT,
        config_hash TEXT,
        schema_version TEXT,                -- e.g. trade-plan/v3
        risk_flags TEXT,                    -- JSON list
        strategy TEXT,                      -- mode label (single/multi/...)
        mode TEXT,                          -- depth label (simple/deep)
        report_primary_path TEXT,
        report_json_path TEXT,
        report_md_path TEXT,
        report_trade_plan_path TEXT,
        notes TEXT,                         -- free-form
        UNIQUE(ticker, trade_date, report_primary_path)
    )

The unique index makes ``record_signal`` idempotent on
``(ticker, trade_date, report_primary_path)`` — re-running the same
report cannot duplicate a row.

Education / research only — not financial advice. No order placement.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import statistics
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence


SIGNAL_STORE_SCHEMA_VERSION = "signal-store/v1"
DEFAULT_HORIZONS: tuple[int, ...] = (1, 5, 20, 60)
DEFAULT_BENCHMARK = "SPY"

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent
_DEFAULT_DB_RELATIVE = _HERE / "data" / "signals.db"


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------


def default_db_path() -> Path:
    """Resolve the signal-store DB path.

    Priority: ``$TRADINGAGENTS_SIGNAL_DB`` env var → ``scaffold/data/signals.db``.
    The directory is created lazily on first write.
    """
    raw = os.environ.get("TRADINGAGENTS_SIGNAL_DB", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return _DEFAULT_DB_RELATIVE


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# DB open / migrate
# ---------------------------------------------------------------------------


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    created_at TEXT NOT NULL,
    signal TEXT NOT NULL,
    confidence REAL,
    final_status TEXT,
    current_price REAL,
    reference_price_source TEXT,
    provider TEXT,
    deep_model TEXT,
    quick_model TEXT,
    config_hash TEXT,
    schema_version TEXT,
    risk_flags TEXT,
    strategy TEXT,
    mode TEXT,
    report_primary_path TEXT,
    report_json_path TEXT,
    report_md_path TEXT,
    report_trade_plan_path TEXT,
    notes TEXT,
    UNIQUE(ticker, trade_date, report_primary_path)
);

CREATE INDEX IF NOT EXISTS idx_signals_ticker_date
    ON signals(ticker, trade_date);
CREATE INDEX IF NOT EXISTS idx_signals_signal
    ON signals(signal);
"""


def open_db(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Open / create the signal-store DB and apply the schema.

    Caller is responsible for closing the connection (use ``with
    closing(open_db(...))`` or the ``connect`` context manager below).
    """
    p = Path(db_path) if db_path else default_db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p))
    conn.row_factory = sqlite3.Row
    with closing(conn.cursor()) as cur:
        cur.executescript(_SCHEMA_SQL)
        cur.execute(
            "INSERT OR IGNORE INTO schema_meta(key, value) VALUES (?, ?)",
            ("schema_version", SIGNAL_STORE_SCHEMA_VERSION),
        )
        cur.execute(
            "INSERT OR IGNORE INTO schema_meta(key, value) VALUES (?, ?)",
            ("created_at", _utcnow_iso()),
        )
    conn.commit()
    return conn


def schema_version(conn: sqlite3.Connection) -> str | None:
    row = conn.execute(
        "SELECT value FROM schema_meta WHERE key = ?",
        ("schema_version",),
    ).fetchone()
    return row["value"] if row else None


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


_FIELDS: tuple[str, ...] = (
    "ticker", "trade_date", "created_at", "signal", "confidence",
    "final_status", "current_price", "reference_price_source",
    "provider", "deep_model", "quick_model", "config_hash",
    "schema_version", "risk_flags", "strategy", "mode",
    "report_primary_path", "report_json_path", "report_md_path",
    "report_trade_plan_path", "notes",
)


@dataclass
class SignalRecord:
    """One signal emitted by the trading-decision layer."""

    ticker: str
    trade_date: str
    signal: str
    created_at: str = field(default_factory=_utcnow_iso)
    confidence: float | None = None
    final_status: str | None = None
    current_price: float | None = None
    reference_price_source: str | None = None
    provider: str | None = None
    deep_model: str | None = None
    quick_model: str | None = None
    config_hash: str | None = None
    schema_version: str | None = None
    risk_flags: list[str] = field(default_factory=list)
    strategy: str | None = None
    mode: str | None = None
    report_primary_path: str | None = None
    report_json_path: str | None = None
    report_md_path: str | None = None
    report_trade_plan_path: str | None = None
    notes: str | None = None
    id: int | None = None

    def to_row(self) -> dict[str, Any]:
        d = asdict(self)
        d["risk_flags"] = json.dumps(list(self.risk_flags or []))
        d.pop("id", None)
        return {k: d[k] for k in _FIELDS}

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["risk_flags"] = list(self.risk_flags or [])
        return d


def _row_to_record(row: sqlite3.Row | dict[str, Any]) -> SignalRecord:
    d = dict(row)
    raw_flags = d.get("risk_flags")
    flags: list[str] = []
    if isinstance(raw_flags, str) and raw_flags.strip():
        try:
            parsed = json.loads(raw_flags)
            if isinstance(parsed, list):
                flags = [str(x) for x in parsed]
        except json.JSONDecodeError:
            flags = [raw_flags]
    elif isinstance(raw_flags, list):
        flags = [str(x) for x in raw_flags]
    d["risk_flags"] = flags
    # Coerce numeric NULL → None already by sqlite3.
    return SignalRecord(**{k: d.get(k) for k in (*_FIELDS, "id")})


# ---------------------------------------------------------------------------
# Insert / upsert
# ---------------------------------------------------------------------------


def record_signal(
    conn: sqlite3.Connection,
    record: SignalRecord,
    *,
    replace: bool = False,
) -> tuple[int, bool]:
    """Insert ``record`` into the store.

    Returns ``(rowid, inserted)`` where ``inserted`` is True if a new
    row was created and False if the unique
    ``(ticker, trade_date, report_primary_path)`` already existed.

    With ``replace=True`` an existing row is updated in-place; otherwise
    we leave the existing row alone (idempotency).
    """
    if not record.ticker or not record.trade_date or not record.signal:
        raise ValueError("ticker, trade_date and signal are required")

    row = record.to_row()
    cols = ", ".join(_FIELDS)
    placeholders = ", ".join(f":{f}" for f in _FIELDS)
    sql_insert = (
        f"INSERT OR IGNORE INTO signals ({cols}) VALUES ({placeholders})"
    )
    cur = conn.execute(sql_insert, row)
    inserted = cur.rowcount > 0
    if inserted:
        rowid = cur.lastrowid
        conn.commit()
        return int(rowid), True

    # Existing row — find it by the unique key.
    existing = conn.execute(
        "SELECT id FROM signals "
        "WHERE ticker = ? AND trade_date = ? "
        "  AND IFNULL(report_primary_path, '') = IFNULL(?, '')",
        (record.ticker, record.trade_date, record.report_primary_path),
    ).fetchone()
    rowid = int(existing["id"]) if existing else 0

    if replace and rowid:
        set_clause = ", ".join(f"{f} = :{f}" for f in _FIELDS)
        conn.execute(
            f"UPDATE signals SET {set_clause} WHERE id = :id",
            {**row, "id": rowid},
        )
        conn.commit()

    return rowid, False


# ---------------------------------------------------------------------------
# Query
# ---------------------------------------------------------------------------


def list_signals(
    conn: sqlite3.Connection,
    *,
    ticker: str | None = None,
    signal: str | None = None,
    since: str | None = None,
    until: str | None = None,
    limit: int | None = None,
) -> list[SignalRecord]:
    """List signals, newest trade_date first."""
    q = "SELECT * FROM signals WHERE 1=1"
    params: list[Any] = []
    if ticker:
        q += " AND ticker = ?"
        params.append(ticker)
    if signal:
        q += " AND signal = ?"
        params.append(signal)
    if since:
        q += " AND trade_date >= ?"
        params.append(since)
    if until:
        q += " AND trade_date <= ?"
        params.append(until)
    q += " ORDER BY trade_date DESC, id DESC"
    if limit is not None and limit > 0:
        q += " LIMIT ?"
        params.append(int(limit))
    rows = conn.execute(q, params).fetchall()
    return [_row_to_record(r) for r in rows]


def count_signals(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT COUNT(*) AS n FROM signals").fetchone()
    return int(row["n"]) if row else 0


# ---------------------------------------------------------------------------
# Trade-plan / payload → SignalRecord extraction
# ---------------------------------------------------------------------------


def _short_hash(payload: dict[str, Any]) -> str:
    """Best-effort short hash of the config block.

    Used as ``config_hash`` so two runs with the same TradingAgents
    config / model / mode produce the same hash. We hash the JSON of the
    config block (sorted keys) and keep the leading 12 hex chars. If
    config is missing, return empty string.
    """
    cfg = payload.get("config")
    if not isinstance(cfg, dict) or not cfg:
        return ""
    try:
        import hashlib

        blob = json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:12]
    except Exception:
        return ""


def signal_record_from_trade_plan(
    plan: dict[str, Any],
    *,
    payload: dict[str, Any] | None = None,
    report_primary_path: str | None = None,
    report_json_path: str | None = None,
    report_md_path: str | None = None,
    report_trade_plan_path: str | None = None,
    strategy: str | None = None,
    mode: str | None = None,
    provider: str | None = None,
    deep_model: str | None = None,
    quick_model: str | None = None,
) -> SignalRecord:
    """Project a trade-plan dict (and optional run.py payload) into a row.

    No private holdings / portfolio data is read. Only fields already
    intended for distribution into the report library are copied.
    """
    plan = plan or {}
    payload = payload or {}

    ticker = str(plan.get("ticker") or payload.get("ticker") or "").upper()
    trade_date = str(plan.get("trade_date") or payload.get("trade_date") or "")
    sig = str(plan.get("signal") or "").upper() or "UNKNOWN"

    conf_raw = plan.get("confidence")
    conf = float(conf_raw) if isinstance(conf_raw, (int, float)) else None

    cur_raw = plan.get("current_price")
    cur = float(cur_raw) if isinstance(cur_raw, (int, float)) else None

    flags_raw = plan.get("risk_flags")
    risk_flags = [str(x) for x in flags_raw] if isinstance(flags_raw, list) else []

    return SignalRecord(
        ticker=ticker,
        trade_date=trade_date,
        signal=sig,
        confidence=conf,
        final_status=plan.get("status") or None,
        current_price=cur,
        reference_price_source=plan.get("reference_price_source") or None,
        provider=provider or payload.get("provider") or None,
        deep_model=deep_model or payload.get("deep_think_llm") or None,
        quick_model=quick_model or payload.get("quick_think_llm") or None,
        config_hash=_short_hash(plan),
        schema_version=plan.get("schema_version") or None,
        risk_flags=risk_flags,
        strategy=strategy or payload.get("mode") or None,
        mode=mode or None,
        report_primary_path=report_primary_path or None,
        report_json_path=report_json_path or None,
        report_md_path=report_md_path or None,
        report_trade_plan_path=report_trade_plan_path or None,
    )


def _strategy_from_payload(payload: dict[str, Any]) -> str | None:
    sa = payload.get("selected_analysts")
    if isinstance(sa, list) and sa:
        return ",".join(str(x) for x in sa)
    return None


def record_from_payload_file(
    payload_path: Path,
) -> SignalRecord | None:
    """Load a JSON payload from ``run.py`` (or trade-plan sidecar) and
    return a SignalRecord, or None if no trading_decision is present.
    """
    try:
        data = json.loads(payload_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None

    plan = data.get("trading_decision") if isinstance(
        data.get("trading_decision"), dict
    ) else None

    # If the file *is* a trade-plan sidecar, treat the whole document as
    # the plan.
    if plan is None and "schema_version" in data and "signal" in data:
        plan = data
        payload = {}
    else:
        payload = data

    if not plan:
        return None

    rec = signal_record_from_trade_plan(
        plan,
        payload=payload,
        report_primary_path=str(payload_path.name),
        report_json_path=str(payload_path.name),
        provider=payload.get("provider") or plan.get("provider"),
        deep_model=payload.get("deep_think_llm") or plan.get("deep_think_llm"),
        quick_model=payload.get("quick_think_llm") or plan.get("quick_think_llm"),
        strategy=_strategy_from_payload(payload),
    )
    return rec


def import_reports(
    conn: sqlite3.Connection,
    runs_dir: Path,
    *,
    replace: bool = False,
) -> dict[str, int]:
    """Walk ``runs_dir`` for ``*_trade_plan.json`` and run.py JSON
    payloads and append them to the store.

    Returns ``{"scanned": N, "imported": K, "skipped": S, "no_signal": M}``.
    """
    runs_dir = Path(runs_dir)
    scanned = 0
    imported = 0
    skipped = 0
    no_signal = 0
    if not runs_dir.exists():
        return {"scanned": 0, "imported": 0, "skipped": 0, "no_signal": 0}

    for path in sorted(runs_dir.rglob("*.json")):
        scanned += 1
        rec = record_from_payload_file(path)
        if rec is None:
            no_signal += 1
            continue
        # Idempotency key: use the file's relative path (under runs_dir)
        # so two re-imports of the same report don't duplicate.
        try:
            rec.report_primary_path = str(path.resolve().relative_to(
                runs_dir.resolve())).replace(os.sep, "/")
        except ValueError:
            rec.report_primary_path = path.name
        rec.report_json_path = rec.report_primary_path
        try:
            _, inserted = record_signal(conn, rec, replace=replace)
        except (sqlite3.IntegrityError, ValueError):
            skipped += 1
            continue
        if inserted:
            imported += 1
        else:
            skipped += 1
    return {
        "scanned": scanned,
        "imported": imported,
        "skipped": skipped,
        "no_signal": no_signal,
    }


# ---------------------------------------------------------------------------
# Forward returns / backtest
# ---------------------------------------------------------------------------


def _is_finite_positive(v: Any) -> bool:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f) and f > 0


def _normalize_prices(
    prices: dict[Any, float] | Sequence[tuple[Any, float]] | None,
) -> list[tuple[str, float]]:
    """Sorted [(yyyy-mm-dd, price)] with non-positive / non-finite dropped."""
    if not prices:
        return []
    items = (
        list(prices.items()) if isinstance(prices, dict) else list(prices)
    )
    rows: list[tuple[str, float]] = []
    for k, v in items:
        if isinstance(k, datetime):
            ds = k.date().isoformat()
        elif hasattr(k, "isoformat"):
            try:
                ds = k.isoformat()
            except Exception:
                ds = str(k)
        else:
            ds = str(k)
        ds = ds.replace("T", " ").split(" ")[0]
        try:
            datetime.strptime(ds, "%Y-%m-%d")
        except ValueError:
            continue
        if not _is_finite_positive(v):
            continue
        rows.append((ds, float(v)))
    rows.sort(key=lambda r: r[0])
    return rows


def _signed_return(
    sig: str,
    px_at: float,
    px_fwd: float,
) -> float:
    direction = (sig or "").upper()
    base = (px_fwd - px_at) / px_at
    if direction in ("SELL", "STRONG SELL", "STRONG_SELL", "SHORT"):
        return -base
    return base


def _direction_for_hit(sig: str) -> int:
    """Direction to use for the hit-rate sign convention.

    BUY / WATCH-BUY / unknown → +1; SELL / SHORT → -1; HOLD / AVOID → 0
    (excluded from hit-rate by returning 0).
    """
    s = (sig or "").upper()
    if "SELL" in s or "SHORT" in s:
        return -1
    if "HOLD" in s or "AVOID" in s:
        return 0
    return 1


def _bps_to_fraction(bps: float | None) -> float:
    if not bps:
        return 0.0
    try:
        return float(bps) / 10_000.0
    except (TypeError, ValueError):
        return 0.0


def compute_forward_returns(
    signals: Iterable[SignalRecord],
    price_lookup,  # callable: ticker -> dict[date_str, close] | None
    *,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    benchmark: str | None = DEFAULT_BENCHMARK,
    benchmark_lookup=None,  # callable: ticker -> {date_str: close}; defaults to price_lookup
    tca_bps_round_trip: float = 0.0,
) -> dict[str, Any]:
    """Compute forward returns for every (signal, horizon) pair.

    Returns a dict with per-signal rows + an aggregate summary. Missing
    prices are reported, never fabricated.
    """
    horizons_t = tuple(int(h) for h in horizons if int(h) > 0) or DEFAULT_HORIZONS
    benchmark_lookup = benchmark_lookup or price_lookup
    cost_fraction = _bps_to_fraction(tca_bps_round_trip)

    bench_cache: dict[str, list[tuple[str, float]]] = {}
    if benchmark:
        try:
            bench_prices = benchmark_lookup(benchmark)
            bench_cache[benchmark] = _normalize_prices(bench_prices)
        except Exception:
            bench_cache[benchmark] = []

    rows: list[dict[str, Any]] = []
    by_signal: dict[str, list[float]] = {}
    by_signal_horizon: dict[tuple[str, int], list[float]] = {}
    benchrel_by_horizon: dict[int, list[float]] = {h: [] for h in horizons_t}
    bench_by_horizon: dict[int, list[float]] = {h: [] for h in horizons_t}
    fwd_by_horizon: dict[int, list[float]] = {h: [] for h in horizons_t}
    by_confidence_bucket: dict[str, list[float]] = {
        "low": [], "medium": [], "high": []
    }
    by_mode: dict[str, list[float]] = {}

    used = 0
    skipped_missing_price = 0
    skipped_no_horizon = 0

    for sig in signals:
        ticker = (sig.ticker or "").upper()
        try:
            tprices = price_lookup(ticker)
        except Exception:
            tprices = None
        series = _normalize_prices(tprices)
        by_date = {d: i for i, (d, _) in enumerate(series)}
        px = [p for _, p in series]
        bench_series = bench_cache.get(benchmark or "", [])
        bench_by_date = {d: i for i, (d, _) in enumerate(bench_series)}
        bpx = [p for _, p in bench_series]

        ds = sig.trade_date
        if ds not in by_date:
            skipped_missing_price += 1
            rows.append({
                "id": sig.id,
                "ticker": ticker,
                "trade_date": ds,
                "signal": sig.signal,
                "horizon_returns": {h: None for h in horizons_t},
                "benchmark_returns": {h: None for h in horizons_t},
                "benchmark_relative": {h: None for h in horizons_t},
                "note": "no price for trade_date",
            })
            continue

        idx = sig.signal
        i = by_date[ds]
        used_any = False
        per_h: dict[int, float | None] = {}
        per_h_bench: dict[int, float | None] = {}
        per_h_relative: dict[int, float | None] = {}
        for h in horizons_t:
            j = i + h
            if j >= len(px):
                per_h[h] = None
                per_h_bench[h] = None
                per_h_relative[h] = None
                continue
            r = _signed_return(idx, px[i], px[j]) - cost_fraction
            per_h[h] = float(r)
            fwd_by_horizon[h].append(r)
            used_any = True

            # Benchmark over same calendar window (no sign flip).
            if benchmark and ds in bench_by_date:
                bi = bench_by_date[ds]
                if bi + h < len(bpx) and bpx[bi] > 0:
                    br = (bpx[bi + h] - bpx[bi]) / bpx[bi]
                    per_h_bench[h] = float(br)
                    bench_by_horizon[h].append(br)
                    rel = r - br
                    per_h_relative[h] = float(rel)
                    benchrel_by_horizon[h].append(rel)
                else:
                    per_h_bench[h] = None
                    per_h_relative[h] = None
            else:
                per_h_bench[h] = None
                per_h_relative[h] = None

        if not used_any:
            skipped_no_horizon += 1

        used += 1 if used_any else 0
        rows.append({
            "id": sig.id,
            "ticker": ticker,
            "trade_date": ds,
            "signal": sig.signal,
            "confidence": sig.confidence,
            "horizon_returns": per_h,
            "benchmark_returns": per_h_bench,
            "benchmark_relative": per_h_relative,
            "current_price_at_signal": sig.current_price,
            "current_price_at_signal_in_series": px[i],
        })

        # Aggregations using a representative horizon (the largest
        # available). We expose buckets keyed by signal label.
        rep_h = next(
            (h for h in reversed(horizons_t) if per_h.get(h) is not None),
            None,
        )
        if rep_h is not None:
            v = per_h[rep_h]
            by_signal.setdefault(sig.signal, []).append(v)
            for h in horizons_t:
                if per_h.get(h) is not None:
                    by_signal_horizon.setdefault(
                        (sig.signal, h), []
                    ).append(per_h[h])
            if sig.confidence is not None:
                bucket = (
                    "high" if sig.confidence >= 70
                    else "medium" if sig.confidence >= 50
                    else "low"
                )
                by_confidence_bucket[bucket].append(v)
            if sig.mode:
                by_mode.setdefault(sig.mode, []).append(v)

    def _stats(xs: list[float]) -> dict[str, Any]:
        if not xs:
            return {
                "n": 0, "mean": None, "median": None,
                "min": None, "max": None,
            }
        return {
            "n": len(xs),
            "mean": float(statistics.fmean(xs)),
            "median": float(statistics.median(xs)),
            "min": float(min(xs)),
            "max": float(max(xs)),
        }

    def _hit_rate(xs: list[float], direction: int) -> float | None:
        """Hit rate: fraction of returns whose *signed* return is > 0.
        Since ``_signed_return`` already flips the sign for sell/short,
        hit-rate is simply (# positive) / N regardless of direction.
        """
        if not xs or direction == 0:
            return None
        return float(sum(1 for r in xs if r > 0) / len(xs))

    by_signal_summary = {
        s: {
            **_stats(xs),
            "hit_rate": _hit_rate(xs, _direction_for_hit(s)),
        }
        for s, xs in by_signal.items()
    }
    by_signal_horizon_summary = {
        f"{s}@{h}": _stats(xs) for (s, h), xs in by_signal_horizon.items()
    }
    by_confidence_summary = {
        b: _stats(xs) for b, xs in by_confidence_bucket.items()
    }
    by_mode_summary = {m: _stats(xs) for m, xs in by_mode.items()}

    fwd_horizon_summary = {h: _stats(xs) for h, xs in fwd_by_horizon.items()}
    bench_horizon_summary = {h: _stats(xs) for h, xs in bench_by_horizon.items()}
    relative_summary = {h: _stats(xs) for h, xs in benchrel_by_horizon.items()}

    return {
        "schema_version": SIGNAL_STORE_SCHEMA_VERSION,
        "horizons": list(horizons_t),
        "benchmark": benchmark,
        "tca_bps_round_trip": float(tca_bps_round_trip or 0.0),
        "n_signals": len(rows),
        "n_used": used,
        "n_skipped_missing_price": skipped_missing_price,
        "n_skipped_no_horizon": skipped_no_horizon,
        "rows": rows,
        "summary": {
            "forward_by_horizon": {
                str(k): v for k, v in fwd_horizon_summary.items()
            },
            "benchmark_by_horizon": {
                str(k): v for k, v in bench_horizon_summary.items()
            },
            "benchmark_relative_by_horizon": {
                str(k): v for k, v in relative_summary.items()
            },
            "by_signal": by_signal_summary,
            "by_signal_horizon": by_signal_horizon_summary,
            "by_confidence_bucket": by_confidence_summary,
            "by_mode": by_mode_summary,
        },
        "caveats": [
            "Historical, not predictive. Past returns do not imply "
            "future performance.",
            "Forward returns measured in trading rows of the supplied "
            "price series (no calendar interpolation, no fabricated "
            "weekend bars).",
            "Survivorship and selection biases in the signal universe "
            "are not corrected.",
            "TCA, when applied, is a flat round-trip bps haircut and "
            "does not model market impact.",
        ],
    }


# ---------------------------------------------------------------------------
# Default price provider (yfinance-backed)
# ---------------------------------------------------------------------------


def yfinance_price_lookup(
    *, period: str = "5y"
):
    """Return a callable ``ticker -> {yyyy-mm-dd: close}`` backed by yfinance.

    Falls back to a callable that returns ``None`` if yfinance isn't
    available or the network is offline. Never raises.
    """
    try:
        import yfinance as yf  # type: ignore
    except ImportError:
        def _missing(_t: str):
            return None
        return _missing

    def _lookup(ticker: str):
        try:
            t = yf.Ticker(ticker)
            hist = t.history(period=period, interval="1d", auto_adjust=False)
        except Exception:
            return None
        try:
            closes = hist.get("Close")
            if closes is None or closes.empty:
                return None
            out: dict[str, float] = {}
            for ts, value in closes.items():
                if value is None:
                    continue
                try:
                    f = float(value)
                except (TypeError, ValueError):
                    continue
                if not (math.isfinite(f) and f > 0):
                    continue
                ds = ts.strftime("%Y-%m-%d") if hasattr(ts, "strftime") else str(ts)
                out[ds.split(" ")[0]] = f
            return out or None
        except Exception:
            return None

    return _lookup


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------


_CSV_HEADERS: tuple[str, ...] = (
    "id", "ticker", "trade_date", "created_at", "signal", "confidence",
    "final_status", "current_price", "reference_price_source",
    "provider", "deep_model", "quick_model", "config_hash",
    "schema_version", "risk_flags", "strategy", "mode",
    "report_primary_path", "report_json_path", "report_md_path",
    "report_trade_plan_path", "notes",
)


def export_csv(records: Sequence[SignalRecord], dest: Path) -> Path:
    """Write a CSV of ``records``."""
    import csv

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(_CSV_HEADERS)
        for r in records:
            d = r.to_dict()
            d["risk_flags"] = "|".join(d.get("risk_flags") or [])
            w.writerow([d.get(h, "") for h in _CSV_HEADERS])
    return dest


def export_xlsx(
    records: Sequence[SignalRecord],
    dest: Path,
    *,
    backtest: dict[str, Any] | None = None,
) -> Path:
    """Write an XLSX with Signals and (optionally) Backtest sheets."""
    try:
        import openpyxl
        from openpyxl.styles import Font, PatternFill, Alignment
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "openpyxl is required for XLSX export — install with "
            "`pip install openpyxl`"
        ) from exc

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    header_fill = PatternFill(
        start_color="FF1F2937", end_color="FF1F2937", fill_type="solid"
    )
    header_font = Font(color="FFFFFFFF", bold=True)
    wrap = Alignment(wrap_text=True, vertical="top")

    ws = wb.active
    ws.title = "Signals"
    ws.append(list(_CSV_HEADERS))
    for col_idx in range(1, len(_CSV_HEADERS) + 1):
        c = ws.cell(row=1, column=col_idx)
        c.fill = header_fill
        c.font = header_font
    for r in records:
        d = r.to_dict()
        d["risk_flags"] = "|".join(d.get("risk_flags") or [])
        ws.append([d.get(h, "") for h in _CSV_HEADERS])
    for col_idx in range(1, len(_CSV_HEADERS) + 1):
        for row_idx in range(2, ws.max_row + 1):
            ws.cell(row=row_idx, column=col_idx).alignment = wrap
    ws.freeze_panes = "A2"

    if backtest:
        bs = wb.create_sheet("Backtest summary")
        bs.append(["Field", "Value"])
        bs["A1"].fill = header_fill
        bs["A1"].font = header_font
        bs["B1"].fill = header_fill
        bs["B1"].font = header_font
        for k in (
            "schema_version", "horizons", "benchmark",
            "tca_bps_round_trip", "n_signals", "n_used",
            "n_skipped_missing_price", "n_skipped_no_horizon",
        ):
            bs.append([k, json.dumps(backtest.get(k), default=str)])
        bs.append(["caveats", "\n".join(backtest.get("caveats", []))])

        # Per-horizon table
        h_sheet = wb.create_sheet("Backtest horizons")
        h_sheet.append([
            "Horizon", "n", "mean", "median", "min", "max",
            "benchmark_mean", "rel_mean",
        ])
        for col_idx in range(1, 9):
            c = h_sheet.cell(row=1, column=col_idx)
            c.fill = header_fill
            c.font = header_font
        fwd = backtest.get("summary", {}).get("forward_by_horizon", {})
        bench = backtest.get("summary", {}).get("benchmark_by_horizon", {})
        rel = backtest.get("summary", {}).get(
            "benchmark_relative_by_horizon", {}
        )
        for h in backtest.get("horizons", []):
            key = str(h)
            row_fwd = fwd.get(key, {})
            row_bench = bench.get(key, {})
            row_rel = rel.get(key, {})
            h_sheet.append([
                int(h),
                row_fwd.get("n"),
                row_fwd.get("mean"),
                row_fwd.get("median"),
                row_fwd.get("min"),
                row_fwd.get("max"),
                row_bench.get("mean"),
                row_rel.get("mean"),
            ])
        h_sheet.freeze_panes = "A2"

        # By-signal sheet
        sig_sheet = wb.create_sheet("Backtest by signal")
        sig_sheet.append([
            "Signal", "n", "mean", "median", "hit_rate"
        ])
        for col_idx in range(1, 6):
            c = sig_sheet.cell(row=1, column=col_idx)
            c.fill = header_fill
            c.font = header_font
        for s, st in backtest.get("summary", {}).get("by_signal", {}).items():
            sig_sheet.append([
                s, st.get("n"), st.get("mean"),
                st.get("median"), st.get("hit_rate"),
            ])
        sig_sheet.freeze_panes = "A2"

    wb.save(dest)
    return dest


def render_summary_text(backtest: dict[str, Any]) -> str:
    """Return a short, plain-text summary of a backtest dict — for CLI."""
    lines: list[str] = []
    lines.append("[signal-store] Backtest summary")
    lines.append(
        f"  schema     : {backtest.get('schema_version')}"
    )
    lines.append(
        f"  benchmark  : {backtest.get('benchmark')}"
    )
    lines.append(
        f"  tca (bps)  : {backtest.get('tca_bps_round_trip')}"
    )
    lines.append(
        f"  signals    : {backtest.get('n_signals')} "
        f"(used={backtest.get('n_used')}, "
        f"missing_px={backtest.get('n_skipped_missing_price')})"
    )
    summary = backtest.get("summary", {})
    fwd = summary.get("forward_by_horizon", {})
    rel = summary.get("benchmark_relative_by_horizon", {})
    lines.append("  forward returns (mean, median):")
    for h in backtest.get("horizons", []):
        s = fwd.get(str(h), {})
        r = rel.get(str(h), {})
        if s.get("n", 0) == 0:
            lines.append(
                f"    {h:>3}d : (no data)"
            )
            continue
        rel_s = (
            f", bench_rel_mean={r.get('mean'):.4f}"
            if r.get("mean") is not None
            else ""
        )
        lines.append(
            f"    {h:>3}d : n={s['n']:<4d} mean={s['mean']:.4f} "
            f"median={s['median']:.4f}{rel_s}"
        )
    by_sig = summary.get("by_signal", {})
    if by_sig:
        lines.append("  by signal (representative horizon):")
        for s, stat in by_sig.items():
            hit = stat.get("hit_rate")
            hit_s = f", hit={hit:.2f}" if hit is not None else ""
            lines.append(
                f"    {s:<10s} n={stat['n']:<4d} mean={stat['mean']:.4f}"
                f"{hit_s}"
            )
    lines.append("")
    lines.append("  Caveats:")
    for c in backtest.get("caveats", []):
        lines.append(f"   - {c}")
    return "\n".join(lines)


__all__ = [
    "DEFAULT_HORIZONS",
    "DEFAULT_BENCHMARK",
    "SIGNAL_STORE_SCHEMA_VERSION",
    "SignalRecord",
    "default_db_path",
    "open_db",
    "schema_version",
    "record_signal",
    "list_signals",
    "count_signals",
    "signal_record_from_trade_plan",
    "record_from_payload_file",
    "import_reports",
    "compute_forward_returns",
    "yfinance_price_lookup",
    "export_csv",
    "export_xlsx",
    "render_summary_text",
]
