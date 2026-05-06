"""Report Library — discovery, metadata, runtime, keep/delete, and Excel export.

This module gives the CLI and the web UI a single, deterministic view of
the artifacts produced by ``scaffold/run.py`` (and the other scaffold
sub-tools — ``options``, ``retirement-funds``, ``portfolio``).

Public surface:

    discover_runs(runs_dir)               -> list[RunRecord]
    load_keep_state(runs_dir)             -> dict[rel, bool]
    save_keep_state(runs_dir, state)
    mark_kept(runs_dir, rels, kept=True)
    cleanable_files(runs_dir, *, include_logs, include_uploads, ...)
    delete_paths(paths, *, base_dirs)     -> list[str]   # safe rm
    export_xlsx(records, dest_path, *, runs_dir)         -> Path
    safe_resolve(rel, base)               -> Path        # path-traversal guard

Design constraints:

  * Reads only from ``scaffold/runs`` and ``scaffold/uploads`` (and the
    web app's ``scaffold/runs/_web_logs`` log dir). Anything else is
    refused.
  * Never invokes a shell. ``Path.unlink``/``Path.rmdir`` only.
  * Never deletes ``.env``, source files, settings, or files marked
    "kept" in ``.report_keep.json``.
  * Stdlib + ``openpyxl`` only — no pandas dependency, ``openpyxl`` is
    already available transitively through pyproject.

Education / research only — not financial advice.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

# ----- constants -------------------------------------------------------------

REPORT_EXTS = {".md", ".json", ".docx", ".csv", ".txt", ".xlsx"}
PRIMARY_REPORT_EXTS = {".md", ".json", ".docx"}

# Subdirs we own, relative to scaffold/. ``runs`` is the report root,
# ``uploads`` is where the web UI parks user-uploaded CSVs, and
# ``_web_logs`` lives inside runs/ for per-job stdout/stderr captures.
WEB_LOGS_SUBDIR = "_web_logs"
KEEP_STATE_FILENAME = ".report_keep.json"

# Regex for the canonical run filename:
#   <ticker>_<YYYY-MM-DD>_<YYYYmmddHHMMSS>.{md,json,raw.md}
# scaffold/run.py emits this; other tools produce variants we still
# discover but do not always pull metadata from.
_RUN_FILENAME_RE = re.compile(
    r"^(?P<ticker>[A-Za-z0-9._^-]{1,32})_"
    r"(?P<date>\d{4}-\d{2}-\d{2})_"
    r"(?P<stamp>\d{14})"
    r"(?:\.raw)?\.(?P<ext>md|json|docx)$"
)

# Some scaffold tools (options analyzer, retirement-fund analyzer,
# portfolio_to_docx) emit timestamped filenames in different shapes.
# We treat them as belonging to a "run id" derived from the filename
# stem so the library can group them.
_OPTIONS_FILENAME_RE = re.compile(
    r"^options_(?P<ticker>[A-Za-z0-9._^-]{1,32})_"
    r"(?P<exp>nearest|\d{4}-\d{2}-\d{2})_"
    r"(?P<stamp>\d{14})\.(?P<ext>md|json)$"
)

_RETIREMENT_FILENAME_RE = re.compile(
    r"^retirement_fund_analyzer_(?P<stamp>\d{14})\.(?P<ext>md|json|docx)$"
)

# Hard-floor against ever touching these even if asked.
PROTECTED_BASENAMES = frozenset({
    ".env", ".env.local", ".env.example", "settings.json",
    KEEP_STATE_FILENAME,
})


# ----- data classes ----------------------------------------------------------


@dataclass
class RunRecord:
    """A single logical run — one or more files that share a stem."""

    run_id: str                                 # canonical id (rel path of primary)
    kind: str                                   # "agent" / "options" / "retirement_funds" / "other"
    ticker: str | None = None
    fund_name: str | None = None
    mode: str | None = None                     # single / multi / portfolio / options / ...
    trade_date: str | None = None               # YYYY-MM-DD
    created_at: str | None = None               # ISO8601 UTC
    started_at: str | None = None               # ISO8601 UTC if known
    ended_at: str | None = None                 # ISO8601 UTC if known
    duration_seconds: float | None = None
    status: str | None = None                   # succeeded / failed / unknown
    signal: str | None = None
    confidence: float | None = None
    trade_status: str | None = None             # "fresh" / "stale" / ...
    provider: str | None = None
    deep_model: str | None = None
    quick_model: str | None = None
    depth: str | None = None
    csv_filename: str | None = None
    files: list[dict] = field(default_factory=list)
    bullish: list[str] = field(default_factory=list)
    bearish: list[str] = field(default_factory=list)
    rationale: list[str] = field(default_factory=list)
    primary_path: str | None = None             # rel path of primary md/json
    json_path: str | None = None
    md_path: str | None = None
    docx_path: str | None = None
    trade_plan_path: str | None = None
    total_size: int = 0                         # bytes
    kept: bool = False                          # user-marked
    notes: list[str] = field(default_factory=list)
    # Phase 1: schema version of the JSON payload that produced this
    # record (e.g. "trading-decision/v2", "options-analyzer/v1") and
    # a short provenance string for the primary feed (e.g. "yfinance",
    # "alpaca/unknown_ts"). Both are best-effort strings — the report
    # library is downstream of the analyzers and only echoes what the
    # JSON sidecar declared.
    schema_version: str | None = None
    provenance_summary: str | None = None
    # Phase 3: institutional readiness summary fields. All best-effort
    # strings/numbers extracted from the trade plan sidecar; never
    # fabricated.
    readiness_label: str | None = None
    backtest_status: str | None = None
    tca_round_trip_bps: float | None = None
    liquidity_overall: str | None = None
    risk_model_status: str | None = None
    audit_summary: str | None = None
    config_hash: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


# ----- safe path helpers -----------------------------------------------------


def _resolve_strict(rel: str, base: Path) -> Path:
    """Resolve ``rel`` under ``base`` and reject path-traversal attempts.

    The ``rel`` argument must be a forward-slash POSIX-style relative
    path. NUL bytes, backslashes, absolute paths, and any path that
    escapes ``base`` are rejected. The returned path may or may not
    exist; callers that require existence must check separately.
    """
    if not isinstance(rel, str) or rel == "":
        raise ValueError("missing path")
    if "\x00" in rel or "\\" in rel or rel.startswith("/"):
        raise ValueError("invalid path")
    # ``..`` segments can be legitimate inside subdir names (rare) but
    # we conservatively reject any ``..`` on its own.
    parts = [p for p in rel.split("/") if p not in ("", ".")]
    for part in parts:
        if part == "..":
            raise ValueError("path traversal rejected")
        if part in PROTECTED_BASENAMES:
            raise ValueError(f"protected file: {part}")
    base_resolved = base.resolve()
    candidate = (base_resolved / Path(*parts)).resolve()
    if candidate != base_resolved and base_resolved not in candidate.parents:
        raise ValueError("path escapes base")
    return candidate


def safe_resolve(rel: str, base: Path) -> Path:
    """Public wrapper around the strict resolver — used by the web UI."""
    return _resolve_strict(rel, base)


def _rel_to(base: Path, p: Path) -> str:
    return str(p.resolve().relative_to(base.resolve())).replace(os.sep, "/")


# ----- runtime / metadata extraction -----------------------------------------


def _parse_stamp(stamp: str) -> datetime | None:
    try:
        return datetime.strptime(stamp, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    except (ValueError, TypeError):
        return None


def _parse_iso(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _isoformat_utc(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _classify(name: str) -> tuple[str, dict]:
    """Return (kind, parsed) for a scaffold output filename."""
    m = _RUN_FILENAME_RE.match(name)
    if m:
        return "agent", m.groupdict()
    m = _OPTIONS_FILENAME_RE.match(name)
    if m:
        return "options", m.groupdict()
    m = _RETIREMENT_FILENAME_RE.match(name)
    if m:
        return "retirement_funds", m.groupdict()
    return "other", {}


def _extract_signal(payload: dict) -> tuple[str | None, str | None, float | None]:
    """Pull (signal, trade_status, confidence) from a JSON payload."""
    td = payload.get("trading_decision")
    if isinstance(td, dict):
        sig = td.get("signal")
        st = td.get("status")
        conf = td.get("confidence")
        if isinstance(conf, (int, float)):
            return sig, st, float(conf)
        return sig, st, None
    # Fallback: scaffold/run.py decision_summary
    decision = payload.get("decision")
    if isinstance(decision, str) and decision.strip():
        return decision.strip(), None, None
    if isinstance(decision, dict):
        for key in ("signal", "decision", "rating", "recommendation"):
            v = decision.get(key)
            if isinstance(v, str) and v.strip():
                return v.strip(), None, None
    return None, None, None


def _extract_bullets(payload: dict) -> tuple[list[str], list[str], list[str]]:
    td = payload.get("trading_decision")
    if isinstance(td, dict):
        rationale = list(td.get("rationale") or [])
        bullish = list(td.get("catalyst_summary") or [])
        bearish = list(td.get("risk_flags") or [])
        return rationale[:8], bullish[:8], bearish[:8]
    return [], [], []


def _read_json(path: Path, *, max_bytes: int = 5 * 1024 * 1024) -> dict | None:
    try:
        if path.stat().st_size > max_bytes:
            return None
        text = path.read_text(encoding="utf-8", errors="replace")
        data = json.loads(text)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _scan_md_for_runtime(md_path: Path) -> tuple[datetime | None, datetime | None]:
    """Best-effort: Markdown reports often carry a ``Generated`` line."""
    try:
        if md_path.stat().st_size > 1_000_000:
            return None, None
        head = md_path.read_text(encoding="utf-8", errors="replace")[:8000]
    except OSError:
        return None, None
    started = ended = None
    m = re.search(r"started[: ]+([0-9T:\-Z+]+)", head, re.IGNORECASE)
    if m:
        started = _parse_iso(m.group(1))
    m = re.search(r"(?:ended|finished)[: ]+([0-9T:\-Z+]+)", head, re.IGNORECASE)
    if m:
        ended = _parse_iso(m.group(1))
    return started, ended


def _build_record_from_files(
    run_id: str,
    kind: str,
    files: list[Path],
    runs_dir: Path,
    keep_state: dict[str, bool],
    web_jobs_index: dict[str, dict] | None = None,
) -> RunRecord:
    rec = RunRecord(run_id=run_id, kind=kind)
    rec.files = []
    primary: Path | None = None
    json_path: Path | None = None
    md_path: Path | None = None
    docx_path: Path | None = None
    trade_plan_path: Path | None = None

    for p in files:
        try:
            stat = p.stat()
        except OSError:
            continue
        rel = _rel_to(runs_dir, p)
        rec.files.append({
            "name": p.name,
            "rel": rel,
            "size": stat.st_size,
            "ext": p.suffix.lower().lstrip("."),
            "mtime": _isoformat_utc(
                datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)),
            "raw": p.name.endswith(".raw.md"),
        })
        rec.total_size += stat.st_size
        ext = p.suffix.lower()
        if ext == ".json" and p.name.endswith("_trade_plan.json"):
            trade_plan_path = p
        elif ext == ".json" and json_path is None:
            json_path = p
        elif ext == ".md" and not p.name.endswith(".raw.md") and md_path is None:
            md_path = p
        elif ext == ".docx" and docx_path is None:
            docx_path = p

    primary = json_path or md_path or docx_path
    if primary is None and files:
        primary = files[0]
    if primary is None:
        # Empty record. Caller should drop this.
        return rec

    rec.primary_path = _rel_to(runs_dir, primary)
    if json_path is not None:
        rec.json_path = _rel_to(runs_dir, json_path)
    if md_path is not None:
        rec.md_path = _rel_to(runs_dir, md_path)
    if docx_path is not None:
        rec.docx_path = _rel_to(runs_dir, docx_path)
    if trade_plan_path is not None:
        rec.trade_plan_path = _rel_to(runs_dir, trade_plan_path)
    rec.kept = bool(keep_state.get(rec.primary_path, False))

    # Pull metadata out of the JSON payload (preferred) — that's where
    # scaffold/run.py wrote ticker/provider/models. Fall back to
    # parsing the filename if the JSON is missing or unreadable.
    payload = _read_json(json_path) if json_path is not None else None
    parsed = _classify(primary.name)[1]
    rec.ticker = (
        (payload.get("ticker") if payload else None)
        or parsed.get("ticker")
    )
    rec.trade_date = (
        (payload.get("trade_date") if payload else None)
        or parsed.get("date")
    )
    if payload:
        rec.provider = payload.get("provider")
        rec.deep_model = payload.get("deep_think_llm")
        rec.quick_model = payload.get("quick_think_llm")
        sig, st, conf = _extract_signal(payload)
        rec.signal = sig
        rec.trade_status = st
        rec.confidence = conf
        rationale, bullish, bearish = _extract_bullets(payload)
        rec.rationale = rationale
        rec.bullish = bullish
        rec.bearish = bearish
        # Retirement-fund analyzer reports include a fund name field.
        if rec.kind == "retirement_funds":
            summary = payload.get("summary") or {}
            if isinstance(summary, dict):
                rec.fund_name = summary.get("plan_name") or summary.get("title")
        # Phase 1: schema_version + provenance summary.
        sv = payload.get("schema") or payload.get("schema_version")
        if isinstance(sv, str):
            rec.schema_version = sv
        td_block = payload.get("trading_decision")
        if isinstance(td_block, dict):
            rec.schema_version = rec.schema_version or td_block.get("schema_version")
            prov = td_block.get("data_provenance") or {}
            price_prov = prov.get("price") if isinstance(prov, dict) else None
            if isinstance(price_prov, dict):
                rec.provenance_summary = (
                    f"{price_prov.get('provider', 'unknown')}/"
                    f"{price_prov.get('timestamp_status', 'unknown')}"
                )

    # Trade plan sidecar: when present, prefer its richer fields.
    if trade_plan_path is not None:
        tp = _read_json(trade_plan_path)
        if isinstance(tp, dict):
            if not rec.signal and tp.get("signal"):
                rec.signal = tp.get("signal")
            if not rec.trade_status and tp.get("status"):
                rec.trade_status = tp.get("status")
            if rec.confidence is None and isinstance(
                tp.get("confidence"), (int, float)
            ):
                rec.confidence = float(tp["confidence"])
            if not rec.bullish:
                rec.bullish = list(tp.get("catalyst_summary") or [])[:8]
            if not rec.bearish:
                rec.bearish = list(tp.get("risk_flags") or [])[:8]
            if not rec.rationale:
                rec.rationale = list(tp.get("rationale") or [])[:8]
            # Phase 1: prefer the trade plan's schema_version + provenance.
            if isinstance(tp.get("schema_version"), str):
                rec.schema_version = tp["schema_version"]
            prov = tp.get("data_provenance")
            if isinstance(prov, dict):
                price_prov = prov.get("price")
                if isinstance(price_prov, dict):
                    rec.provenance_summary = (
                        f"{price_prov.get('provider', 'unknown')}/"
                        f"{price_prov.get('timestamp_status', 'unknown')}"
                    )
            # Phase 3: institutional readiness fields, all best-effort.
            ready = tp.get("institutional_readiness")
            if isinstance(ready, dict):
                rec.readiness_label = ready.get("label")
            bt_p = tp.get("backtest")
            if isinstance(bt_p, dict):
                rec.backtest_status = bt_p.get("status")
            tca_p = tp.get("tca")
            if isinstance(tca_p, dict):
                rt = tca_p.get("total_bps_round_trip")
                if isinstance(rt, (int, float)):
                    rec.tca_round_trip_bps = float(rt)
            liq_p = tp.get("liquidity")
            if isinstance(liq_p, dict):
                rec.liquidity_overall = liq_p.get("overall")
            risk_p = tp.get("risk_model")
            if isinstance(risk_p, dict):
                rec.risk_model_status = risk_p.get("model_status")
            audit_p = tp.get("audit")
            if isinstance(audit_p, dict):
                rec.config_hash = audit_p.get("config_hash")
                rec.audit_summary = (
                    f"branch={audit_p.get('code_branch', '?')}/"
                    f"commit={audit_p.get('code_commit', '?')}/"
                    f"exec_disabled={audit_p.get('execution_disabled', True)}"
                )

    # Runtime: prefer web-job metadata if this run was launched by the
    # web UI; otherwise infer from filename stamp + mtime range.
    web_meta = (web_jobs_index or {}).get(rec.run_id) if web_jobs_index else None
    if web_meta is None and rec.json_path:
        # Filename-stem index too — web jobs may register run_ids
        # by primary md path while the trader-style id is the json.
        web_meta = (web_jobs_index or {}).get(rec.json_path)

    if web_meta:
        rec.created_at = web_meta.get("created_at") or rec.created_at
        rec.started_at = web_meta.get("started_at") or rec.started_at
        rec.ended_at = web_meta.get("ended_at") or rec.ended_at
        rec.status = web_meta.get("status") or rec.status
        rec.mode = web_meta.get("mode") or rec.mode
        rec.csv_filename = web_meta.get("csv_filename") or rec.csv_filename
        rec.deep_model = rec.deep_model or web_meta.get("deep_model")
        rec.quick_model = rec.quick_model or web_meta.get("quick_model")
    inferred_started = False
    inferred_ended = False
    if not rec.created_at:
        # Filename stamp is the run start time emitted by scaffold/run.py.
        if "stamp" in parsed:
            dt = _parse_stamp(parsed["stamp"])
            if dt is not None:
                rec.created_at = _isoformat_utc(dt)
                if not rec.started_at:
                    rec.started_at = rec.created_at
                    inferred_started = True
        if not rec.created_at and primary is not None:
            try:
                rec.created_at = _isoformat_utc(
                    datetime.fromtimestamp(
                        primary.stat().st_mtime, tz=timezone.utc))
            except OSError:
                pass
    if not rec.ended_at and primary is not None:
        try:
            rec.ended_at = _isoformat_utc(
                datetime.fromtimestamp(
                    primary.stat().st_mtime, tz=timezone.utc))
            inferred_ended = True
        except OSError:
            pass
    if md_path is not None:
        s, e = _scan_md_for_runtime(md_path)
        if s:
            rec.started_at = _isoformat_utc(s)
            inferred_started = False
        if e:
            rec.ended_at = _isoformat_utc(e)
            inferred_ended = False

    # Only compute a duration when we have *real* timestamps, or when
    # inferred timestamps are at least plausibly close (< 24 h). A
    # filename stamp + much-later mtime usually means we don't really
    # know the runtime — leave it blank rather than print nonsense.
    rec.duration_seconds = _duration(rec.started_at, rec.ended_at)
    if rec.duration_seconds is not None and (inferred_started or inferred_ended):
        if rec.duration_seconds > 6 * 3600:
            rec.duration_seconds = None
            rec.notes.append(
                "runtime omitted — inferred from filename + mtime "
                "(spread > 6 h)"
            )
    if rec.status is None:
        rec.status = "succeeded" if rec.primary_path else "unknown"

    if rec.mode is None:
        rec.mode = {
            "agent": "single",
            "options": "options",
            "retirement_funds": "retirement-funds",
        }.get(rec.kind, rec.kind)

    return rec


def _duration(started: str | None, ended: str | None) -> float | None:
    s, e = _parse_iso(started), _parse_iso(ended)
    if s is None or e is None:
        return None
    delta = (e - s).total_seconds()
    if delta < 0:
        return None
    return round(delta, 2)


# ----- discovery -------------------------------------------------------------


def _group_files(runs_dir: Path) -> dict[str, tuple[str, list[Path]]]:
    """Walk runs_dir and group artifacts into logical runs.

    Returns a dict ``run_id -> (kind, [Path, ...])`` where ``run_id`` is
    a stable identifier derived from the filename stem so files belonging
    to the same run land in the same record.
    """
    groups: dict[str, tuple[str, list[Path]]] = {}
    if not runs_dir.exists():
        return groups
    base = runs_dir.resolve()
    for p in runs_dir.rglob("*"):
        if not p.is_file():
            continue
        try:
            rel = p.resolve().relative_to(base)
        except ValueError:
            continue
        if rel.parts and rel.parts[0] == WEB_LOGS_SUBDIR:
            continue
        if p.name == KEEP_STATE_FILENAME:
            continue
        if p.suffix.lower() not in REPORT_EXTS:
            continue
        kind, parsed = _classify(p.name)
        if kind == "agent":
            stem = f"{parsed['ticker']}_{parsed['date']}_{parsed['stamp']}"
        elif kind == "options":
            stem = f"options_{parsed['ticker']}_{parsed['exp']}_{parsed['stamp']}"
        elif kind == "retirement_funds":
            stem = f"retirement_fund_analyzer_{parsed['stamp']}"
        else:
            # Use the path-without-extension as the run id so siblings
            # (e.g. ``foo.md`` + ``foo.json``) cluster correctly.
            stem = str(rel.with_suffix("")).replace(os.sep, "/")
        # Trade-plan JSONs and ``.raw.md`` debug sidecars are *part of*
        # an agent run; align their stems by stripping the suffix.
        if kind == "other" and p.name.endswith("_trade_plan.json"):
            base_name = p.name[: -len("_trade_plan.json")]
            am = _RUN_FILENAME_RE.match(base_name + ".json")
            if am:
                ag = am.groupdict()
                stem = f"{ag['ticker']}_{ag['date']}_{ag['stamp']}"
                kind = "agent"
        # Stems are scoped to their parent dir so sub-folders don't collide.
        parent_rel = str(rel.parent).replace(os.sep, "/")
        if parent_rel and parent_rel != ".":
            stem = f"{parent_rel}/{stem}"
        prev_kind, lst = groups.setdefault(stem, (kind, []))
        if kind == "agent":
            # Promote group kind if a stronger classification arrives later.
            groups[stem] = ("agent", lst)
        lst.append(p)
    return groups


def discover_runs(
    runs_dir: Path,
    *,
    web_jobs_index: dict[str, dict] | None = None,
    limit: int | None = None,
) -> list[RunRecord]:
    """Return logical runs found under ``runs_dir`` newest-first."""
    keep_state = load_keep_state(runs_dir)
    groups = _group_files(runs_dir)
    records: list[RunRecord] = []
    for run_id, (kind, files) in groups.items():
        files.sort(key=lambda p: (p.suffix.lower(), p.name))
        rec = _build_record_from_files(
            run_id, kind, files, runs_dir, keep_state,
            web_jobs_index=web_jobs_index,
        )
        if rec.primary_path:
            records.append(rec)
    records.sort(
        key=lambda r: (r.created_at or "", r.run_id), reverse=True,
    )
    if limit is not None:
        records = records[:limit]
    return records


# ----- keep-state persistence -----------------------------------------------


def keep_state_path(runs_dir: Path) -> Path:
    return runs_dir / KEEP_STATE_FILENAME


def load_keep_state(runs_dir: Path) -> dict[str, bool]:
    p = keep_state_path(runs_dir)
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict[str, bool] = {}
    for k, v in data.items():
        if isinstance(k, str) and isinstance(v, bool):
            out[k] = v
    return out


def save_keep_state(runs_dir: Path, state: dict[str, bool]) -> None:
    runs_dir.mkdir(parents=True, exist_ok=True)
    payload = {k: bool(v) for k, v in state.items() if isinstance(k, str)}
    keep_state_path(runs_dir).write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8",
    )


def mark_kept(
    runs_dir: Path, rels: Iterable[str], *, kept: bool = True,
) -> dict[str, bool]:
    """Mark one or more reports as kept/unkept and persist."""
    state = load_keep_state(runs_dir)
    for rel in rels:
        # Validate path so a malicious caller can't poison the state file.
        _ = _resolve_strict(rel, runs_dir)
        if kept:
            state[rel] = True
        else:
            state.pop(rel, None)
    save_keep_state(runs_dir, state)
    return state


# ----- delete / clean --------------------------------------------------------


def _expand_run_files(rel: str, runs_dir: Path) -> list[Path]:
    """All files belonging to the same logical run as ``rel``."""
    target = _resolve_strict(rel, runs_dir)
    groups = _group_files(runs_dir)
    for _run_id, (_kind, files) in groups.items():
        if any(p.resolve() == target.resolve() for p in files):
            return [p for p in files if p.exists()]
    return [target] if target.exists() else []


def delete_runs(rels: Iterable[str], runs_dir: Path) -> dict:
    """Delete every file belonging to the listed runs.

    Refuses to touch runs whose primary path is in the keep-state. The
    web log per-job ``.log`` file (``scaffold/runs/_web_logs/``) is
    *not* deleted by this entry point — use ``clean_web_logs``.
    """
    keep_state = load_keep_state(runs_dir)
    deleted: list[str] = []
    skipped_kept: list[str] = []
    errors: list[dict] = []
    seen: set[str] = set()
    for rel in rels:
        try:
            target = _resolve_strict(rel, runs_dir)
        except ValueError as exc:
            errors.append({"rel": rel, "error": str(exc)})
            continue
        # Find the run's primary path so we can check the keep flag.
        # A user might pass any of the files; resolve to the run record.
        rec = _record_for(rel, runs_dir)
        if rec is None:
            errors.append({"rel": rel, "error": "no such run"})
            continue
        if keep_state.get(rec.primary_path, False):
            skipped_kept.append(rec.primary_path)
            continue
        for p in _expand_run_files(rec.primary_path or rel, runs_dir):
            key = str(p.resolve())
            if key in seen:
                continue
            seen.add(key)
            try:
                p.unlink()
                deleted.append(_rel_to(runs_dir, p))
            except OSError as exc:
                errors.append({"rel": _rel_to(runs_dir, p), "error": str(exc)})
        # Drop entry from keep state if present (no-op if not).
        if rec.primary_path:
            keep_state.pop(rec.primary_path, None)
    save_keep_state(runs_dir, keep_state)
    _prune_empty_dirs(runs_dir)
    return {"deleted": deleted, "skipped_kept": skipped_kept, "errors": errors}


def clean_unkept(runs_dir: Path) -> dict:
    """Delete all runs that are NOT marked kept. Confirmation is the
    caller's responsibility (CLI surfaces ``--yes``, web UI confirms)."""
    runs = discover_runs(runs_dir)
    rels = [r.primary_path for r in runs if r.primary_path and not r.kept]
    return delete_runs(rels, runs_dir)


def clean_uploads(uploads_dir: Path, *, older_than_days: int = 0) -> dict:
    """Delete user-uploaded CSVs.

    ``older_than_days=0`` deletes everything; pass a positive value to
    skip recent uploads. ``.gitkeep`` and dotfiles are preserved.
    """
    deleted: list[str] = []
    errors: list[dict] = []
    if not uploads_dir.exists():
        return {"deleted": [], "errors": []}
    base = uploads_dir.resolve()
    cutoff = datetime.now(tz=timezone.utc).timestamp() - (
        older_than_days * 86400)
    for p in uploads_dir.iterdir():
        if not p.is_file():
            continue
        try:
            p.resolve().relative_to(base)
        except ValueError:
            continue
        if p.name in PROTECTED_BASENAMES or p.name.startswith("."):
            continue
        try:
            if older_than_days > 0 and p.stat().st_mtime > cutoff:
                continue
            p.unlink()
            deleted.append(p.name)
        except OSError as exc:
            errors.append({"name": p.name, "error": str(exc)})
    return {"deleted": deleted, "errors": errors}


def clean_web_logs(runs_dir: Path, *, older_than_days: int = 0) -> dict:
    log_dir = runs_dir / WEB_LOGS_SUBDIR
    if not log_dir.exists():
        return {"deleted": [], "errors": []}
    deleted: list[str] = []
    errors: list[dict] = []
    cutoff = datetime.now(tz=timezone.utc).timestamp() - (
        older_than_days * 86400)
    for p in log_dir.iterdir():
        if not p.is_file():
            continue
        try:
            if older_than_days > 0 and p.stat().st_mtime > cutoff:
                continue
            p.unlink()
            deleted.append(p.name)
        except OSError as exc:
            errors.append({"name": p.name, "error": str(exc)})
    return {"deleted": deleted, "errors": errors}


def _record_for(rel: str, runs_dir: Path) -> RunRecord | None:
    target = _resolve_strict(rel, runs_dir).resolve()
    for rec in discover_runs(runs_dir):
        if rec.primary_path:
            try:
                if (runs_dir / rec.primary_path).resolve() == target:
                    return rec
            except (OSError, ValueError):
                pass
        for entry in rec.files:
            try:
                if (runs_dir / entry["rel"]).resolve() == target:
                    return rec
            except (OSError, ValueError):
                pass
    return None


def _prune_empty_dirs(runs_dir: Path) -> None:
    if not runs_dir.exists():
        return
    base = runs_dir.resolve()
    for p in sorted(runs_dir.rglob("*"), key=lambda q: -len(q.parts)):
        try:
            if not p.is_dir():
                continue
            if p.resolve() == base:
                continue
            if p.name == WEB_LOGS_SUBDIR:
                continue
            if any(p.iterdir()):
                continue
            p.rmdir()
        except OSError:
            pass


# ----- Excel export ----------------------------------------------------------


def _human_size(n: int) -> str:
    units = ["B", "KB", "MB", "GB"]
    f = float(n)
    for u in units:
        if f < 1024 or u == units[-1]:
            return f"{f:.1f} {u}" if u != "B" else f"{int(f)} B"
        f /= 1024
    return f"{n} B"


def _join_lines(items: list[str], limit: int = 5) -> str:
    cleaned = [s.strip() for s in items if isinstance(s, str) and s.strip()]
    if not cleaned:
        return ""
    return "\n".join(f"• {s}" for s in cleaned[:limit])


SUMMARY_HEADERS = [
    "Run ID", "Kind", "Ticker / Fund", "Mode", "Trade date",
    "Created (UTC)", "Started (UTC)", "Ended (UTC)", "Duration (s)",
    "Status", "Signal", "Confidence", "Trade status",
    "Provider", "Deep model", "Quick model", "Depth",
    "Source CSV", "Primary report", "Total size (bytes)", "Kept",
    # Phase 1 — typed schema/provenance columns.
    "Schema version", "Data provenance",
    # Phase 3 — institutional readiness columns.
    "Readiness", "Backtest status", "TCA round-trip (bps)",
    "Liquidity overall", "Risk model status", "Config hash",
]

RISK_HEADERS = [
    "Run ID", "Ticker / Fund", "Bullish factors", "Bearish / risk factors",
    "Rationale (top)",
]

FILES_HEADERS = [
    "Run ID", "Ticker / Fund", "File", "Kind", "Size", "Modified (UTC)",
    "Relative path",
]

RUNS_HEADERS = [
    "Run ID", "Created", "Started", "Ended", "Duration (s)",
    "Status", "Mode", "Provider", "Deep model", "Quick model",
]

# Phase 3 — dedicated sheets for backtest / TCA / audit.
BACKTEST_HEADERS = [
    "Run ID", "Ticker / Fund", "Backtest status", "Schema version",
    "Benchmark", "Start", "End",
]

TCA_HEADERS = [
    "Run ID", "Ticker / Fund", "TCA status", "Round-trip bps",
    "Total cost", "Over cap", "Participation", "Liquidity overall",
    "Blocks institutional",
]

AUDIT_HEADERS = [
    "Run ID", "Ticker / Fund", "Readiness", "Code branch", "Code commit",
    "Config hash", "Execution disabled", "Run timestamp",
]

# Signal-store / backtest sheets — optional, only included when the
# caller passes a signal store + (optional) backtest dict to
# ``export_xlsx``.
SIGNAL_STORE_HEADERS = [
    "ID", "Ticker", "Trade date", "Created at", "Signal", "Confidence",
    "Final status", "Current price", "Provider", "Mode", "Strategy",
    "Schema version", "Risk flags", "Report",
]

BACKTEST_HORIZON_HEADERS = [
    "Horizon (rows)", "n", "Mean return", "Median return",
    "Min", "Max", "Benchmark mean", "Benchmark-relative mean",
]

BACKTEST_BY_SIGNAL_HEADERS = [
    "Signal", "n", "Mean", "Median", "Hit rate",
]


def _excel_date(value: Any) -> Any:
    """Coerce a value to a ``datetime.date`` for Excel.

    Phase 1 typed-export hardening: dates were previously written as
    raw ISO strings, so workbook consumers had to re-parse them. We
    now emit a real ``date`` object for ``YYYY-MM-DD`` strings and
    ``None`` for anything we can't parse. Mixed text/date columns
    confuse spreadsheet sorts — we never write a half-typed column.
    """
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date() if value.time() == datetime.min.time() else value
    if not isinstance(value, str):
        return None
    s = value.strip()
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError:
        return None


def _excel_datetime(value: Any) -> Any:
    """Coerce an ISO 8601 UTC string to a naive ``datetime``.

    Excel stores datetimes without explicit tz info; we strip it so
    cell-level type stays ``datetime`` rather than text. ``None`` for
    unparseable input — the cell will be blank with no type drift.
    """
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.replace(tzinfo=None)
    if not isinstance(value, str):
        return None
    dt = _parse_iso(value)
    if dt is None:
        return None
    return dt.replace(tzinfo=None)


def _excel_number(value: Any) -> Any:
    """Coerce a value to ``float`` for Excel; ``None`` if not numeric."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            f = float(value)
        except (TypeError, ValueError):
            return None
        # Reject NaN / inf — Excel can store these but Python readers
        # often choke. We prefer a blank cell.
        if f != f or f in (float("inf"), float("-inf")):
            return None
        return f
    try:
        return float(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return None


def export_xlsx(
    records: list[RunRecord],
    dest_path: Path,
    *,
    runs_dir: Path | None = None,
    signal_store: list[Any] | None = None,
    backtest: dict[str, Any] | None = None,
) -> Path:
    """Write a multi-sheet Excel workbook combining ``records``.

    Sheets:
      * Summary — one row per run, key insight columns. Phase 1: dates
        are real ``date``/``datetime`` cells; numerics (duration,
        confidence, total size) are real numbers; paths are strings.
      * Risks — bullish / bearish / rationale bullets per run.
      * Files — every artifact the run produced.
      * Runs — created/started/ended/duration for runtime auditing.
      * Provenance — schema_version + data-provenance summary per run.
    """
    try:
        import openpyxl
        from openpyxl.styles import Font, PatternFill, Alignment
    except ImportError as exc:  # pragma: no cover — declared in pyproject
        raise RuntimeError(
            "openpyxl is required for Excel export — install with "
            "`pip install openpyxl`"
        ) from exc

    wb = openpyxl.Workbook()
    header_fill = PatternFill(
        start_color="FF1F2937", end_color="FF1F2937", fill_type="solid")
    header_font = Font(color="FFFFFFFF", bold=True)
    wrap = Alignment(wrap_text=True, vertical="top")

    # Mapping of header → number_format string for typed columns. Dates
    # render as ISO; durations/sizes get integer format; confidence
    # is a one-decimal float so the spreadsheet displays "62.0" rather
    # than "62" (clarity that this is a 0-100 score, not a count).
    DATE_FMT = "yyyy-mm-dd"
    DATETIME_FMT = "yyyy-mm-dd hh:mm:ss"
    NUMBER_FMT_INT = "#,##0"
    NUMBER_FMT_DEC = "0.0"
    NUMBER_FMT_BYTES = "#,##0"

    def _apply_format(cell: Any, fmt: str | None) -> None:
        if fmt:
            cell.number_format = fmt

    def _write_sheet(
        title: str, headers: list[str], rows: list[list[Any]],
        formats: dict[int, str] | None = None,
    ) -> None:
        formats = formats or {}
        if title in wb.sheetnames:
            ws = wb[title]
        elif title == "Summary":
            ws = wb.active
            ws.title = title
        else:
            ws = wb.create_sheet(title=title)
        ws.append(headers)
        for col_idx, _ in enumerate(headers, start=1):
            cell = ws.cell(row=1, column=col_idx)
            cell.fill = header_fill
            cell.font = header_font
        for row in rows:
            ws.append(row)
            for col_idx, _ in enumerate(headers, start=1):
                cell = ws.cell(row=ws.max_row, column=col_idx)
                cell.alignment = wrap
                _apply_format(cell, formats.get(col_idx))
        widths = {
            1: 26, 2: 14, 3: 18, 4: 14, 5: 12, 6: 22, 7: 22, 8: 22,
            9: 12, 10: 12, 11: 10, 12: 11, 13: 12, 14: 12, 15: 18,
            16: 18, 17: 10, 18: 26, 19: 32, 20: 12, 21: 6,
            22: 24, 23: 24,
        }
        for idx, width in widths.items():
            if idx <= len(headers):
                ws.column_dimensions[
                    openpyxl.utils.get_column_letter(idx)].width = width
        ws.freeze_panes = "A2"

    summary_rows: list[list[Any]] = []
    risk_rows: list[list[Any]] = []
    files_rows: list[list[Any]] = []
    runs_rows: list[list[Any]] = []
    backtest_rows: list[list[Any]] = []
    tca_rows: list[list[Any]] = []
    audit_rows: list[list[Any]] = []
    for r in records:
        label = r.ticker or r.fund_name or "—"
        summary_rows.append([
            r.run_id,                                      # 1 str
            r.kind,                                        # 2 str
            label,                                         # 3 str
            r.mode or "",                                  # 4 str
            _excel_date(r.trade_date),                     # 5 date
            _excel_datetime(r.created_at),                 # 6 datetime
            _excel_datetime(r.started_at),                 # 7 datetime
            _excel_datetime(r.ended_at),                   # 8 datetime
            _excel_number(r.duration_seconds),             # 9 number
            r.status or "",                                # 10 str
            r.signal or "",                                # 11 str
            _excel_number(r.confidence),                   # 12 number
            r.trade_status or "",                          # 13 str
            r.provider or "",                              # 14 str
            r.deep_model or "",                            # 15 str
            r.quick_model or "",                           # 16 str
            r.depth or "",                                 # 17 str
            r.csv_filename or "",                          # 18 str
            r.primary_path or "",                          # 19 str (path)
            _excel_number(r.total_size),                   # 20 number (bytes)
            bool(r.kept),                                  # 21 bool
            r.schema_version or "",                        # 22 str
            r.provenance_summary or "",                    # 23 str
            # Phase 3
            r.readiness_label or "",                       # 24 str
            r.backtest_status or "",                       # 25 str
            _excel_number(r.tca_round_trip_bps),           # 26 number
            r.liquidity_overall or "",                     # 27 str
            r.risk_model_status or "",                     # 28 str
            (r.config_hash or "")[:16],                    # 29 str (truncated)
        ])
        risk_rows.append([
            r.run_id, label,
            _join_lines(r.bullish), _join_lines(r.bearish),
            _join_lines(r.rationale),
        ])
        for entry in r.files:
            files_rows.append([
                r.run_id, label, entry["name"], entry.get("ext", ""),
                _excel_number(entry.get("size", 0)),
                _excel_datetime(entry.get("mtime", "")), entry["rel"],
            ])
        runs_rows.append([
            r.run_id,
            _excel_datetime(r.created_at),
            _excel_datetime(r.started_at),
            _excel_datetime(r.ended_at),
            _excel_number(r.duration_seconds),
            r.status or "", r.mode or "", r.provider or "",
            r.deep_model or "", r.quick_model or "",
        ])
        # Phase 3 sheets — only emit when the trade plan actually
        # produced these blocks (avoids polluting the workbook with
        # blank rows for retirement-fund / options analyzer runs that
        # never went through the trading-decision layer).
        if r.backtest_status or r.readiness_label or r.tca_round_trip_bps is not None:
            backtest_rows.append([
                r.run_id, label, r.backtest_status or "",
                r.schema_version or "",
                "", "", "",  # benchmark/start/end best-effort blank
            ])
            tca_rows.append([
                r.run_id, label, r.tca_round_trip_bps and "ok" or "",
                _excel_number(r.tca_round_trip_bps),
                "",  # total_cost not surfaced into the record
                "",  # over_cap
                "",  # participation
                r.liquidity_overall or "",
                "",  # blocks_institutional
            ])
            audit_rows.append([
                r.run_id, label, r.readiness_label or "",
                "", "",  # branch/commit best-effort blank in record
                (r.config_hash or "")[:16],
                "True",  # execution_disabled — invariant of this scaffold
                "",      # run_timestamp best-effort blank
            ])

    summary_formats = {
        5: DATE_FMT,
        6: DATETIME_FMT, 7: DATETIME_FMT, 8: DATETIME_FMT,
        9: NUMBER_FMT_INT,
        12: NUMBER_FMT_DEC,
        20: NUMBER_FMT_BYTES,
        26: NUMBER_FMT_DEC,
    }
    tca_formats = {4: NUMBER_FMT_DEC}
    files_formats = {
        5: NUMBER_FMT_BYTES,
        6: DATETIME_FMT,
    }
    runs_formats = {
        2: DATETIME_FMT, 3: DATETIME_FMT, 4: DATETIME_FMT,
        5: NUMBER_FMT_INT,
    }

    _write_sheet("Summary", SUMMARY_HEADERS, summary_rows, summary_formats)
    _write_sheet("Risks", RISK_HEADERS, risk_rows)
    _write_sheet("Files", FILES_HEADERS, files_rows, files_formats)
    _write_sheet("Runs", RUNS_HEADERS, runs_rows, runs_formats)
    if backtest_rows:
        _write_sheet("Backtest", BACKTEST_HEADERS, backtest_rows)
    if tca_rows:
        _write_sheet("TCA", TCA_HEADERS, tca_rows, tca_formats)
    if audit_rows:
        _write_sheet("Audit", AUDIT_HEADERS, audit_rows)

    # Phase 1: dedicated provenance sheet so analysts can pivot the
    # workbook on schema/provider drift directly.
    prov_headers = [
        "Run ID", "Ticker / Fund", "Schema version",
        "Provenance (provider/timestamp_status)",
    ]
    prov_rows = [
        [r.run_id, r.ticker or r.fund_name or "—",
         r.schema_version or "", r.provenance_summary or ""]
        for r in records
    ]
    _write_sheet("Provenance", prov_headers, prov_rows)

    # Optional Signal Store / Backtest sheets — only when the caller
    # passes them. Keeps the workbook caveat-led for users who haven't
    # enabled the signal store yet.
    if signal_store:
        store_rows: list[list[Any]] = []
        for r in signal_store:
            d = r.to_dict() if hasattr(r, "to_dict") else dict(r)
            flags = d.get("risk_flags") or []
            if isinstance(flags, list):
                flags_s = "|".join(str(x) for x in flags)
            else:
                flags_s = str(flags or "")
            store_rows.append([
                d.get("id") or "",
                d.get("ticker") or "",
                _excel_date(d.get("trade_date")),
                _excel_datetime(d.get("created_at")),
                d.get("signal") or "",
                _excel_number(d.get("confidence")),
                d.get("final_status") or "",
                _excel_number(d.get("current_price")),
                d.get("provider") or "",
                d.get("mode") or "",
                d.get("strategy") or "",
                d.get("schema_version") or "",
                flags_s,
                d.get("report_primary_path") or "",
            ])
        _write_sheet("Signal Store", SIGNAL_STORE_HEADERS, store_rows,
                     {3: "yyyy-mm-dd", 4: "yyyy-mm-dd hh:mm:ss",
                      6: "0.0", 8: "0.00"})

    if backtest:
        # Summary block — flat key/value sheet, mirrors the CLI text
        # render so analysts can pivot without re-running.
        meta_headers = ["Field", "Value"]
        meta_rows = []
        for k in (
            "schema_version", "horizons", "benchmark", "tca_bps_round_trip",
            "n_signals", "n_used", "n_skipped_missing_price",
            "n_skipped_no_horizon",
        ):
            v = backtest.get(k)
            if isinstance(v, (list, tuple)):
                v = ", ".join(str(x) for x in v)
            meta_rows.append([k, v])
        meta_rows.append([
            "caveats", "\n".join(backtest.get("caveats", [])),
        ])
        _write_sheet("Backtest summary", meta_headers, meta_rows)

        horizons = backtest.get("horizons", [])
        fwd = backtest.get("summary", {}).get("forward_by_horizon", {})
        bench = backtest.get("summary", {}).get("benchmark_by_horizon", {})
        rel = backtest.get("summary", {}).get(
            "benchmark_relative_by_horizon", {}
        )
        horizon_rows: list[list[Any]] = []
        for h in horizons:
            key = str(h)
            row_fwd = fwd.get(key, {}) or {}
            row_bench = bench.get(key, {}) or {}
            row_rel = rel.get(key, {}) or {}
            horizon_rows.append([
                int(h),
                row_fwd.get("n"),
                _excel_number(row_fwd.get("mean")),
                _excel_number(row_fwd.get("median")),
                _excel_number(row_fwd.get("min")),
                _excel_number(row_fwd.get("max")),
                _excel_number(row_bench.get("mean")),
                _excel_number(row_rel.get("mean")),
            ])
        _write_sheet(
            "Backtest horizons", BACKTEST_HORIZON_HEADERS, horizon_rows,
            {3: "0.0000", 4: "0.0000", 5: "0.0000", 6: "0.0000",
             7: "0.0000", 8: "0.0000"},
        )

        sig_rows: list[list[Any]] = []
        for s, st in (
            backtest.get("summary", {}).get("by_signal", {}) or {}
        ).items():
            sig_rows.append([
                s, st.get("n"),
                _excel_number(st.get("mean")),
                _excel_number(st.get("median")),
                _excel_number(st.get("hit_rate")),
            ])
        _write_sheet(
            "Backtest by signal", BACKTEST_BY_SIGNAL_HEADERS, sig_rows,
            {3: "0.0000", 4: "0.0000", 5: "0.00"},
        )

    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(dest_path)
    return dest_path
