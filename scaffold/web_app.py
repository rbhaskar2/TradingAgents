"""Local-only web UI for the TradingAgents scaffold.

A single-file web app (Python stdlib ``http.server`` — no Flask/FastAPI
required) that lets you submit ``scaffold/run_one_go.py`` jobs from the
browser instead of the CLI:

  * Enter one or more tickers, OR upload a positions CSV.
  * Pick a mode (single / multi / portfolio / retirement) + depth
    (lite / deep), provider (default ``ollama``), and trade date
    (default: today's local date, configurable via ``--default-trade-date``).
  * Submit. The backend runs the existing CLI in a background thread
    via ``subprocess`` (it never duplicates agent code) and streams
    log output to a job record.
  * The job table shows queued / running / succeeded / failed, command,
    start/end time, tail of log, and links to any Markdown / JSON /
    DOCX reports under ``scaffold/runs``. Markdown reports render in
    the browser.
  * A "Preflight" panel runs ``scaffold/preflight.py --json`` on demand.

Hard safety rules (do not relax):
  * Bind to ``127.0.0.1`` only — the listener refuses non-loopback hosts.
  * Never display environment variable values; only *names* of detected
    keys via the preflight summary.
  * Validate every ticker through ``safe_ticker_component`` before it
    reaches a subprocess argv.
  * Sanitize uploaded CSV filenames; store under
    ``scaffold/uploads/<timestamp>_<safe-name>.csv`` only.
  * No order placement — the underlying CLI hard-codes
    ``allow_order_placement=False`` and we never pass anything that
    would change that.

Run:
    python scaffold/web_app.py            # http://127.0.0.1:8765
    python scaffold/web_app.py --port 9000
    make ui                               # convenience target
"""

from __future__ import annotations

import argparse
import csv as _csv
import html
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from datetime import date, datetime, timezone
from email.parser import BytesParser
from email.policy import default as email_default
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterable
from urllib import error as urllib_error
from urllib import request as urllib_request
from urllib.parse import parse_qs, unquote, urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = Path(__file__).resolve().parent
RUNS_DIR = SCAFFOLD / "runs"
UPLOADS_DIR = SCAFFOLD / "uploads"
ONEGO_PY = SCAFFOLD / "run_one_go.py"
PREFLIGHT_PY = SCAFFOLD / "preflight.py"

# Centralized default-model resolution (env-overridable). Importing the
# private helper keeps the form pre-fill, the form-fallback validator,
# and the CLI in lockstep so changing $TRADINGAGENTS_DEFAULT_MODEL flips
# all three at once.
sys.path.insert(0, str(SCAFFOLD))
from _defaults import default_ollama_model  # noqa: E402
import settings as user_settings  # noqa: E402
import keys_manager  # noqa: E402
import model_discovery  # noqa: E402
import csv_classifier  # noqa: E402

LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB — positions CSVs are small.
LOG_TAIL_LINES = 400
DEFAULT_PORT = 8765

# Same conservative ticker pattern used by tradingagents.dataflows.utils
# (we duplicate it locally so the web app does not need the full package
# importable; the unit tests assert the two stay in sync).
_TICKER_RE = re.compile(r"^[A-Za-z0-9._^-]{1,32}$")
_BAD_TICKERS = {"", ".", "..", "...", "...."}

# Filenames in uploads/: timestamp + sanitized stem + .csv. We only
# allow ASCII alnum, dash, underscore, dot in the stem.
_FILENAME_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")

# CSV preview: column names that mark the symbol. Kept in sync with
# scaffold/portfolio_to_docx.py — covers Fidelity positions ("Symbol")
# and retirement-plan exports ("Symbol", "Ticker", "Fund Symbol").
_PREVIEW_SYMBOL_HEADERS = (
    "symbol", "ticker", "security id", "security symbol", "fund symbol",
)
# Lines a typical positions CSV puts in the symbol column for non-position
# rows (cash, pending activity, totals). We hide these from the preview.
_PREVIEW_SKIP_VALUES = {
    "", "--", "n/a", "na", "pending activity", "cash", "total",
    "account total", "subtotal", "spaxx**", "fdrxx**",
}
PREVIEW_MAX_SYMBOLS = 25
PREVIEW_MAX_BYTES = 5 * 1024 * 1024  # mirrors MAX_UPLOAD_BYTES


# ---------------------------------------------------------------------------
# Validation helpers (pure functions — exercised by unit tests)
# ---------------------------------------------------------------------------


def validate_ticker(raw: Any) -> str:
    """Normalize a ticker and reject anything path-traversal-shaped.

    Trims surrounding whitespace, but rejects embedded whitespace,
    null bytes, slashes, and dot-only inputs so the result is safe
    to use as a CLI argument and a path component downstream.
    """
    if not isinstance(raw, str):
        raise ValueError("ticker must be a string")
    if any(ch.isspace() for ch in raw) or "\x00" in raw:
        raise ValueError(f"invalid ticker: {raw!r}")
    s = raw.upper()
    if s in _BAD_TICKERS:
        raise ValueError(f"invalid ticker: {raw!r}")
    if not _TICKER_RE.match(s):
        raise ValueError(f"invalid ticker: {raw!r}")
    if "/" in s or "\\" in s:
        raise ValueError(f"invalid ticker: {raw!r}")
    if set(s) <= {"."}:
        raise ValueError(f"invalid ticker: {raw!r}")
    return s


def parse_tickers(raw: str) -> list[str]:
    """Split a free-form ticker string (commas/whitespace/newlines)."""
    parts = [p for p in re.split(r"[\s,;]+", raw or "") if p]
    out: list[str] = []
    seen: set[str] = set()
    for p in parts:
        t = validate_ticker(p)
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def safe_upload_filename(name: str) -> str:
    """Reduce a user-supplied filename to a safe stem.csv form."""
    if not isinstance(name, str) or not name:
        raise ValueError("missing filename")
    base = os.path.basename(name.replace("\\", "/"))
    stem, ext = os.path.splitext(base)
    if ext.lower() != ".csv":
        raise ValueError("only .csv uploads are accepted")
    cleaned = _FILENAME_STEM_RE.sub("_", stem).strip("._-")
    if not cleaned:
        cleaned = "upload"
    cleaned = cleaned[:64]
    return f"{cleaned}.csv"


def _detect_header_row(text: str) -> int:
    """Find the index of the first line that looks like a CSV header.

    Some Fidelity exports prepend blank lines, account names, or a
    "Date downloaded" stamp before the real header. We skip ahead until
    we hit a row that contains one of the known symbol-column names.
    Returns 0 if no such row is found.
    """
    lines = text.splitlines()
    for i, line in enumerate(lines):
        lowered = line.lower()
        for h in _PREVIEW_SYMBOL_HEADERS:
            if h in lowered:
                return i
    # Fall back to the first non-blank line so leading blank rows from
    # Excel-exported CSVs do not poison DictReader with empty fieldnames.
    for i, line in enumerate(lines):
        if line.strip():
            return i
    return 0


def _cell_to_text(value: Any) -> str:
    """Coerce a csv.DictReader cell to a string for previewing.

    DictReader can emit non-str values:
      * ``None`` for trailing cells missing from a short row.
      * ``list[str]`` under the special key ``None`` when a row has more
        fields than the header (Excel export, stray commas, etc.).
      * Anything custom subclasses might pass through.

    We coerce uniformly so callers never crash on ``.strip()``.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return ",".join(_cell_to_text(v) for v in value)
    return str(value)


def _normalize_fieldnames(
    raw: list[str] | None,
) -> tuple[list[str], list[str], list[str]]:
    """Clean DictReader fieldnames.

    Returns ``(display_fieldnames, positional_keys, notes)``:
      * ``display_fieldnames`` — deduped, non-blank, BOM/whitespace stripped;
        what the UI shows.
      * ``positional_keys`` — same length as the input; blanks become
        ``__blank_N`` and duplicates become ``__dup_N`` so each row dict
        still has a stable unique key per cell. Set this on
        ``reader.fieldnames`` so row lookups work positionally.
      * ``notes`` — human-readable warnings about anything we rewrote.
    """
    display: list[str] = []
    positional: list[str] = []
    seen: set[str] = set()
    notes: list[str] = []
    blank = 0
    duplicates: list[str] = []
    for idx, f in enumerate(raw or []):
        cleaned = f.lstrip("﻿").strip() if isinstance(f, str) else ""
        if not cleaned:
            blank += 1
            positional.append(f"__blank_{idx}")
            continue
        key = cleaned.lower()
        if key in seen:
            duplicates.append(cleaned)
            positional.append(f"__dup_{idx}")
            continue
        seen.add(key)
        display.append(cleaned)
        positional.append(cleaned)
    if blank:
        notes.append(f"{blank} blank header column(s) ignored")
    if duplicates:
        notes.append(
            "duplicate header column(s) ignored: "
            + ", ".join(sorted(set(duplicates)))
        )
    return display, positional, notes


def preview_csv(payload: bytes, *, max_symbols: int = PREVIEW_MAX_SYMBOLS) -> dict:
    """Inspect an uploaded CSV without running anything.

    Returns a JSON-serializable summary:
      - ``ok``: bool
      - ``columns``: list of column names (after header detection)
      - ``symbol_column``: name of the matched column, or None
      - ``symbols``: first N candidate tickers from the symbol column
      - ``symbol_count``: total count of candidate tickers
      - ``row_count``: total non-blank rows beneath the header
      - ``format``: ``"symbol"`` | ``"fidelity"`` | ``"unknown"``
      - ``error``: human-readable error message if ``ok`` is False

    The function never raises on malformed input — it returns an
    ``ok=False`` payload so the UI can render a clear message. The
    symbols list is normalized via ``validate_ticker`` and de-duplicated
    while preserving order.
    """
    base: dict = {
        "ok": False,
        "columns": [],
        "symbol_column": None,
        "symbols": [],
        "symbol_count": 0,
        "row_count": 0,
        "format": "unknown",
        "error": None,
        "warnings": [],
    }
    if not isinstance(payload, (bytes, bytearray)):
        base["error"] = "preview requires bytes"
        return base
    if not payload:
        base["error"] = "empty CSV"
        return base
    if len(payload) > PREVIEW_MAX_BYTES:
        base["error"] = f"CSV exceeds {PREVIEW_MAX_BYTES // (1024 * 1024)} MB"
        return base
    try:
        text = payload.decode("utf-8-sig", errors="replace")
    except Exception as exc:  # pragma: no cover — decode never raises with replace
        base["error"] = f"decode failed: {exc}"
        return base

    start = _detect_header_row(text)
    body = "\n".join(text.splitlines()[start:])
    try:
        reader = _csv.DictReader(io.StringIO(body))
        fieldnames, positional, header_notes = _normalize_fieldnames(reader.fieldnames)
        if positional:
            reader.fieldnames = positional
    except _csv.Error as exc:
        base["error"] = f"could not parse CSV: {exc}"
        return base
    if not fieldnames:
        base["error"] = "no header row found"
        return base
    base["columns"] = fieldnames
    if header_notes:
        base["warnings"].extend(header_notes)

    sym_col: str | None = None
    lower_map = {f.lower(): f for f in fieldnames}
    for h in _PREVIEW_SYMBOL_HEADERS:
        if h in lower_map:
            sym_col = lower_map[h]
            break
    if sym_col is None:
        # Permissive partial-match fallback so "Symbol Code" still works.
        for f in fieldnames:
            low = f.lower()
            if any(h in low for h in _PREVIEW_SYMBOL_HEADERS):
                sym_col = f
                break

    if sym_col is None:
        base["error"] = (
            "No Symbol/Ticker column found. "
            f"Recognized columns: {', '.join(fieldnames) or '(none)'}. "
            "Expected one of: "
            + ", ".join(_PREVIEW_SYMBOL_HEADERS)
            + ". Tip: rename your symbol column to 'Symbol' or 'Ticker', "
            "or pick the column manually and switch to Auto mode."
        )
        base["format"] = "unknown"
        return base

    # Format heuristic: a Fidelity positions export has a "Quantity" or
    # "Current Value" column; a clean retirement-plan CSV typically only
    # has Symbol + Fund Name + tier/return columns.
    lowered_cols = {f.lower() for f in fieldnames}
    fidelity_markers = {"quantity", "current value", "% of account",
                         "percent of account"}
    if lowered_cols & fidelity_markers:
        fmt = "fidelity"
    else:
        fmt = "symbol"

    seen: set[str] = set()
    symbols: list[str] = []
    row_count = 0
    saw_overflow = False
    for row in reader:
        if not row:
            continue
        # csv.DictReader emits overflow cells under the special key
        # ``None`` as a list when a row has more fields than the header.
        # Track it (so we can warn) and treat its contents as text.
        if None in row:
            saw_overflow = True
        if not any(_cell_to_text(v).strip() for v in row.values()):
            continue
        row_count += 1
        raw = _cell_to_text(row.get(sym_col)).strip()
        if not raw:
            continue
        low = raw.lower()
        if low in _PREVIEW_SKIP_VALUES:
            continue
        # Strip trailing "*", "**" markers Fidelity adds for money funds.
        cleaned = raw.rstrip("*").strip()
        if not cleaned or cleaned.lower() in _PREVIEW_SKIP_VALUES:
            continue
        try:
            t = validate_ticker(cleaned)
        except ValueError:
            continue
        if t in seen:
            continue
        seen.add(t)
        symbols.append(t)
    if saw_overflow:
        base["warnings"].append(
            "extra_columns: some rows had more fields than the header; "
            "extra cells were ignored"
        )

    base["ok"] = True
    base["symbol_column"] = sym_col
    base["symbols"] = symbols[:max_symbols]
    base["symbol_count"] = len(symbols)
    base["row_count"] = row_count
    base["format"] = fmt
    # If the CSV looks like a retirement-plan roster (Symbol + Asset
    # Class / Category + period-returns columns), surface that so the
    # UI can suggest the dedicated Retirement Fund Analyzer mode.
    base["is_retirement_roster"] = _is_retirement_roster(payload)
    # Centralized classifier output — preferred by the UI for routing.
    try:
        cls = csv_classifier.classify_csv(payload).to_dict()
    except Exception as exc:  # pragma: no cover — classifier never raises
        cls = {"ok": False, "error": str(exc), "csv_type": "unsupported"}
    base["classification"] = cls
    return base


def _is_retirement_roster(payload: bytes) -> bool:
    """Best-effort detector — never raises. Used both by preview_csv and
    directly by the /api/jobs path to auto-route uploads."""
    try:
        # retirement_funds is a sibling module inside scaffold/.
        import sys as _sys
        if str(SCAFFOLD) not in _sys.path:
            _sys.path.insert(0, str(SCAFFOLD))
        import retirement_funds  # type: ignore[import-not-found]
        return bool(retirement_funds.detect_retirement_csv(payload))
    except Exception:
        return False


def validate_trade_date(raw: str) -> str:
    """YYYY-MM-DD only."""
    if not isinstance(raw, str):
        raise ValueError("trade-date must be a string")
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", raw):
        raise ValueError(f"trade-date must be YYYY-MM-DD, got {raw!r}")
    # parse to make sure month/day are real
    datetime.strptime(raw, "%Y-%m-%d")
    return raw


def today_iso() -> str:
    """Today's local date as YYYY-MM-DD.

    Wrapped in a function so tests can monkey-patch it and so callers
    don't capture the import-time value (which would freeze the default
    for the lifetime of the process).
    """
    return date.today().isoformat()


_ALLOWED_PROVIDERS = {
    "ollama", "openai", "anthropic", "google", "deepseek", "openrouter", "xai",
}
_ALLOWED_DEPTHS = {"off", "lite", "deep"}
_ALLOWED_MODES = {
    "single", "multi", "portfolio", "retirement", "retirement-funds",
    "options", "auto",
}
# Strategies surfaced through the UI for the deterministic options
# analyzer. Kept in sync with scaffold.options_analyzer.ALLOWED_STRATEGIES.
_ALLOWED_OPTIONS_STRATEGIES = {
    "chain_summary", "expected_move", "covered_call",
    "cash_secured_put", "unusual_activity",
}
# 'nearest' or YYYY-MM-DD only; same regex used by the analyzer module.
_OPTIONS_EXPIRATION_RE = re.compile(r"^(?:nearest|\d{4}-\d{2}-\d{2})$")
# Language defaults for the UI. We only expose a small set; users who
# need anything else can still drive the CLI directly.
_ALLOWED_LANGUAGES = {"English", "中文", "Español", "日本語", "Français"}
_ALLOWED_LANGUAGE_GUARD_MODES = {"off", "warn", "flag", "translate", "fail"}


def validate_choice(value: str, allowed: Iterable[str], label: str) -> str:
    if value not in allowed:
        raise ValueError(f"invalid {label}: {value!r}")
    return value


def validate_model(name: str, label: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{label} required")
    s = name.strip()
    if not re.match(r"^[A-Za-z0-9_.:/\-]+$", s) or len(s) > 96:
        raise ValueError(f"invalid {label}: {name!r}")
    return s


# ---------------------------------------------------------------------------
# Command construction (pure — exercised by unit tests)
# ---------------------------------------------------------------------------


def build_command(form: dict, *, csv_path: Path | None, output_dir: Path) -> list[str]:
    """Translate a validated form dict into a ``run_one_go.py`` argv.

    ``form`` keys (all already validated):
        mode, tickers (list[str]), trade_date, depth, provider,
        deep_model, quick_model, dry_run (bool).

    For ``portfolio`` mode, ``csv_path`` must be a Path inside
    ``UPLOADS_DIR`` (the caller is responsible for ensuring this); we
    re-check here as defense-in-depth.
    """
    mode = validate_choice(form["mode"], _ALLOWED_MODES, "mode")
    trade_date = validate_trade_date(form["trade_date"])
    depth = validate_choice(form["depth"], _ALLOWED_DEPTHS, "depth")
    provider = validate_choice(form["provider"], _ALLOWED_PROVIDERS, "provider")
    deep_model = validate_model(form["deep_model"], "deep-model")
    quick_model = validate_model(form["quick_model"], "quick-model")
    tickers: list[str] = [validate_ticker(t) for t in form.get("tickers") or []]

    cmd = [sys.executable, str(ONEGO_PY)]

    common = [
        "--trade-date", trade_date,
        "--depth", depth,
        "--provider", provider,
        "--deep-model", deep_model,
        "--quick-model", quick_model,
        "--output-dir", str(output_dir),
        # Default the local UI to English-only output with the language
        # guard in ``warn`` mode. Users running Ollama / Qwen locally
        # otherwise see Chinese text bleed into the report; the guard
        # appends a clear warning block so the issue is impossible to
        # miss in the rendered Markdown.
        "--language", validate_choice(
            form.get("language") or "English", _ALLOWED_LANGUAGES, "language"),
        "--language-guard", validate_choice(
            form.get("language_guard") or "warn",
            _ALLOWED_LANGUAGE_GUARD_MODES, "language-guard"),
    ]
    if form.get("dry_run"):
        common.append("--dry-run")

    if mode == "single":
        if len(tickers) != 1:
            raise ValueError("single mode requires exactly one ticker")
        cmd += ["single", tickers[0], *common]
    elif mode == "multi":
        if not tickers:
            raise ValueError("multi mode requires at least one ticker")
        cmd += ["multi", *tickers, *common]
    elif mode == "portfolio":
        if csv_path is None:
            raise ValueError("portfolio mode requires a CSV upload")
        resolved = Path(csv_path).resolve()
        if not str(resolved).startswith(str(UPLOADS_DIR.resolve())):
            raise ValueError("csv_path must be inside UPLOADS_DIR")
        cmd += ["portfolio", "--csv", str(resolved), *common]
    elif mode == "retirement":
        cmd += ["retirement", *common]
        if tickers:
            cmd += ["--tickers", *tickers]
    elif mode == "retirement-funds":
        # Deterministic analyzer — does NOT take provider/depth/model
        # flags (no LLM is involved). Only --output-dir is forwarded.
        if csv_path is None:
            raise ValueError("retirement-funds mode requires a CSV upload")
        resolved = Path(csv_path).resolve()
        if not str(resolved).startswith(str(UPLOADS_DIR.resolve())):
            raise ValueError("csv_path must be inside UPLOADS_DIR")
        cmd += [
            "retirement-funds",
            "--csv", str(resolved),
            "--output-dir", str(output_dir),
        ]
    elif mode == "options":
        # Deterministic options analyzer — single ticker, no LLM, no
        # orders. Provider/depth/model flags are ignored on the CLI side.
        if len(tickers) != 1:
            raise ValueError("options mode requires exactly one ticker")
        expiration = str(form.get("expiration") or "nearest").strip()
        if not _OPTIONS_EXPIRATION_RE.match(expiration):
            raise ValueError(f"invalid expiration: {expiration!r}")
        strategies_raw = form.get("strategies") or ""
        if isinstance(strategies_raw, list):
            strategy_list = [str(s).strip() for s in strategies_raw if str(s).strip()]
        else:
            strategy_list = [
                s.strip() for s in str(strategies_raw).split(",") if s.strip()
            ]
        for s in strategy_list:
            if s not in _ALLOWED_OPTIONS_STRATEGIES:
                raise ValueError(f"invalid options strategy: {s!r}")
        cmd += ["options", tickers[0],
                "--expiration", expiration,
                "--output-dir", str(output_dir)]
        if strategy_list:
            cmd += ["--strategy", ",".join(strategy_list)]
        # Beginner mode is the default; only pass --no-beginner when the
        # caller explicitly opts out. Truthy values + missing key both
        # leave the tutorial / checklist in the report.
        beginner = form.get("beginner", True)
        if beginner is False or str(beginner).lower() in ("0", "false", "no", "off"):
            cmd += ["--no-beginner"]
    else:  # pragma: no cover — validate_choice already raised
        raise ValueError(f"unsupported mode: {mode}")

    return cmd


# ---------------------------------------------------------------------------
# Job manager
# ---------------------------------------------------------------------------


_JOB_LOCK = threading.Lock()
JOBS: "dict[str, Job]" = {}
JOB_ORDER: deque[str] = deque(maxlen=200)

# Terminal statuses cannot be cancelled — they're already done.
_TERMINAL_STATUSES = frozenset({"succeeded", "failed", "error", "cancelled"})


class Job:
    """A single background subprocess invocation."""

    __slots__ = (
        "id", "cmd", "mode", "tickers", "status", "created_at",
        "started_at", "ended_at", "returncode", "log", "log_lock",
        "log_path", "output_dir", "csv_path", "deep_model", "quick_model",
        "_proc", "_cancel_requested", "_state_lock",
    )

    def __init__(
        self,
        *,
        cmd: list[str],
        mode: str,
        tickers: list[str],
        output_dir: Path,
        csv_path: Path | None,
        deep_model: str | None = None,
        quick_model: str | None = None,
    ) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.cmd = list(cmd)
        self.mode = mode
        self.tickers = list(tickers)
        self.status = "queued"
        self.created_at = _now()
        self.started_at: str | None = None
        self.ended_at: str | None = None
        self.returncode: int | None = None
        self.log: deque[str] = deque(maxlen=LOG_TAIL_LINES)
        self.log_lock = threading.Lock()
        self.output_dir = Path(output_dir)
        self.csv_path = Path(csv_path) if csv_path else None
        self.deep_model = deep_model
        self.quick_model = quick_model
        self._proc: Any = None
        self._cancel_requested = False
        self._state_lock = threading.Lock()
        log_dir = SCAFFOLD / "runs" / "_web_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_dir / f"job_{self.id}.log"

    # ---- log handling ----
    def append_log(self, line: str) -> None:
        with self.log_lock:
            self.log.append(line.rstrip("\n"))

    def log_tail(self, n: int = LOG_TAIL_LINES) -> list[str]:
        with self.log_lock:
            return list(self.log)[-n:]

    # ---- dict for the JSON status API ----
    def to_dict(self) -> dict:
        csv_name: str | None = None
        csv_rel: str | None = None
        if self.csv_path is not None:
            try:
                csv_name = self.csv_path.name
                csv_rel = str(self.csv_path.resolve()
                              .relative_to(UPLOADS_DIR.resolve()))
            except (ValueError, OSError):
                csv_name = self.csv_path.name
                csv_rel = None
        return {
            "id": self.id,
            "mode": self.mode,
            "tickers": list(self.tickers),
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "returncode": self.returncode,
            "command": " ".join(_shquote(x) for x in self.cmd),
            "log_tail": self.log_tail(50),
            "deep_model": self.deep_model,
            "quick_model": self.quick_model,
            "cancellable": self.status not in _TERMINAL_STATUSES,
            "cancel_requested": self._cancel_requested,
            "csv_filename": csv_name,
            "csv_rel": csv_rel,
        }


def _shquote(arg: str) -> str:
    if re.match(r"^[A-Za-z0-9_./:=@%+-]+$", arg):
        return arg
    return "'" + arg.replace("'", "'\\''") + "'"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def register_job(job: Job) -> None:
    with _JOB_LOCK:
        JOBS[job.id] = job
        JOB_ORDER.appendleft(job.id)


def list_jobs() -> list[dict]:
    with _JOB_LOCK:
        ids = list(JOB_ORDER)
    return [JOBS[jid].to_dict() for jid in ids if jid in JOBS]


def get_job(job_id: str) -> Job | None:
    return JOBS.get(job_id)


def update_status(job: Job, status: str) -> None:
    job.status = status
    if status == "running" and job.started_at is None:
        job.started_at = _now()
    if status in ("succeeded", "failed", "error") and job.ended_at is None:
        job.ended_at = _now()


def run_job(job: Job, *, runner: Any | None = None) -> None:
    """Start the subprocess for ``job``. ``runner`` lets tests inject a fake."""
    # Honor cancellation requested while still queued — never spawn at all.
    with job._state_lock:
        if job._cancel_requested:
            job.append_log("[web_app] job cancelled before execution")
            job.returncode = None
            update_status(job, "cancelled")
            return
        update_status(job, "running")
    try:
        env = os.environ.copy()
        env.setdefault("PYTHONUNBUFFERED", "1")
        # Use Popen so we can stream output; the runner hook lets the
        # unit tests substitute a fake without touching subprocess.
        opener = runner or subprocess.Popen
        popen_kwargs: dict[str, Any] = dict(
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=str(REPO_ROOT),
            env=env,
            text=True,
            bufsize=1,
        )
        # Put the child in its own process group on POSIX so a cancel
        # can deliver SIGTERM to the whole tree (run_one_go.py shells
        # out further). On Windows, CREATE_NEW_PROCESS_GROUP serves the
        # same purpose for CTRL_BREAK_EVENT.
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
        elif os.name == "nt":  # pragma: no cover — posix-only test env
            popen_kwargs["creationflags"] = getattr(
                subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        proc = opener(job.cmd, **popen_kwargs)  # type: ignore[operator]

        with job._state_lock:
            job._proc = proc
            # If cancellation was requested between the queued check and
            # the spawn, terminate immediately rather than waiting on
            # the read loop to notice.
            if job._cancel_requested:
                _terminate_proc(proc)

        with open(job.log_path, "w", encoding="utf-8") as fh:
            assert proc.stdout is not None
            for line in proc.stdout:
                fh.write(line)
                fh.flush()
                job.append_log(line)
        rc = proc.wait()
        job.returncode = rc
        with job._state_lock:
            if job._cancel_requested:
                job.append_log(
                    f"[web_app] job cancelled (exit code {rc})")
                update_status(job, "cancelled")
            else:
                update_status(job, "succeeded" if rc == 0 else "failed")
    except Exception as exc:  # pragma: no cover — defensive only
        job.append_log(f"[web_app] runner error: {exc!r}")
        job.returncode = -1
        update_status(job, "error")
    finally:
        with job._state_lock:
            job._proc = None


def _terminate_proc(proc: Any, *, kill_after: float = 5.0) -> None:
    """Best-effort terminate the subprocess (and its group on POSIX).

    Sends SIGTERM, then SIGKILL after ``kill_after`` seconds if the
    process is still alive. Safe to call on already-exited processes.
    """
    pid = getattr(proc, "pid", None)
    if pid is None:
        return
    try:
        if os.name == "posix":
            try:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                # Group may have already exited; fall back to plain terminate
                try:
                    proc.terminate()
                except Exception:
                    pass
        else:
            try:
                proc.terminate()
            except Exception:
                pass
    except Exception:  # pragma: no cover — defensive
        pass

    def _force_kill():
        try:
            if proc.poll() is None:
                if os.name == "posix":
                    try:
                        os.killpg(os.getpgid(pid), signal.SIGKILL)
                    except (ProcessLookupError, PermissionError, OSError):
                        try:
                            proc.kill()
                        except Exception:
                            pass
                else:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        except Exception:  # pragma: no cover — defensive
            pass

    threading.Timer(kill_after, _force_kill).start()


def cancel_job(job: Job) -> dict:
    """Cancel a queued or running job. Idempotent.

    Returns a dict with the new (or unchanged) status and a short
    message describing what happened. Finished jobs cannot be
    cancelled — callers should surface this to the user.
    """
    with job._state_lock:
        if job.status in _TERMINAL_STATUSES:
            return {
                "status": job.status,
                "cancelled": False,
                "message": f"job already {job.status}; cannot cancel",
            }
        already_requested = job._cancel_requested
        job._cancel_requested = True

        if job.status == "queued":
            # Mark as cancelled now; run_job will see the flag and exit
            # without spawning. We still flip status here so the UI
            # reflects it immediately.
            job.append_log("[web_app] cancel requested; job was queued")
            update_status(job, "cancelled")
            return {
                "status": "cancelled",
                "cancelled": True,
                "message": "queued job cancelled before execution",
            }

        # Running — signal the subprocess. The reader thread will pick
        # up EOF, set status to ``cancelled``, and clean up.
        proc = job._proc
        if proc is not None and getattr(proc, "poll", lambda: 0)() is None:
            job.append_log("[web_app] cancel requested; terminating subprocess")
            _terminate_proc(proc)
            return {
                "status": job.status,
                "cancelled": True,
                "message": (
                    "cancel re-requested; subprocess re-signalled"
                    if already_requested
                    else "cancellation signalled; status will flip to cancelled"
                ),
            }
        # Process slot is empty (race: just spawned or just exited).
        # Setting _cancel_requested above is enough — the read loop or
        # the spawn path will honor it.
        return {
            "status": job.status,
            "cancelled": True,
            "message": "cancel flag set; awaiting runner",
        }


def submit_job(job: Job) -> None:
    register_job(job)
    t = threading.Thread(target=run_job, args=(job,), daemon=True)
    t.start()


# ---------------------------------------------------------------------------
# Reports listing
# ---------------------------------------------------------------------------


_REPORT_EXTS = {".md", ".json", ".docx"}


# ---------------------------------------------------------------------------
# Calculation metadata ("Explain calculations")
# ---------------------------------------------------------------------------


def _read_text_safe(path: Path, *, max_bytes: int = 256 * 1024) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace")[:max_bytes]
    except OSError:
        return None


def explain_job(job: "Job") -> dict:
    """Best-effort calculation metadata for a single job.

    The web UI never re-implements calculations — it surfaces what the
    underlying CLI already wrote to ``scaffold/runs/...``. This function
    inspects the artifacts the run produced (``portfolio_plan_*.csv``,
    ``portfolio_plan_*.txt``, simulation JSON, etc.) and assembles a
    human-readable explanation. When nothing useful is available we
    return a clear fallback so the UI can render "details unavailable".
    """
    meta: dict = {
        "job_id": job.id,
        "mode": job.mode,
        "tickers": list(job.tickers),
        "deep_model": job.deep_model,
        "quick_model": job.quick_model,
        "csv_filename": job.csv_path.name if job.csv_path else None,
        "sections": [],
        "fallback": False,
        "notes": [],
    }

    # Always include a "How the run was assembled" section — input
    # arguments and which custom roles the depth choice activated. This
    # is purely derived from job state so it works even before the run
    # has produced any artifacts.
    cmd_summary = " ".join(_shquote(x) for x in job.cmd)
    meta["sections"].append({
        "title": "Run inputs",
        "kind": "inputs",
        "rows": [
            {"label": "Mode", "value": job.mode},
            {"label": "Tickers", "value": ", ".join(job.tickers) or "(none — preset/CSV)"},
            {"label": "Deep model", "value": job.deep_model or "(default)"},
            {"label": "Quick model", "value": job.quick_model or "(default)"},
            {"label": "CSV upload", "value": meta["csv_filename"] or "(n/a)"},
            {"label": "Command", "value": cmd_summary, "mono": True},
        ],
        "caveats": [
            "Models, depth, and ticker list are validated against allow-lists "
            "before the subprocess is spawned. Ticker patterns must match "
            "^[A-Za-z0-9._^-]{1,32}$.",
        ],
    })

    # Portfolio-plan artifacts: when run_one_go.py portfolio runs, it
    # writes portfolio_plan_<stamp>.csv + .txt next to the report. The
    # CSV explains every include/exclude decision per ticker.
    if job.output_dir.exists():
        plan_csvs = sorted(
            job.output_dir.rglob("portfolio_plan_*.csv"),
            key=lambda p: p.stat().st_mtime, reverse=True,
        )
        if plan_csvs:
            plan = plan_csvs[0]
            text = _read_text_safe(plan)
            included: list[dict] = []
            excluded: list[dict] = []
            if text:
                try:
                    reader = _csv.DictReader(io.StringIO(text))
                    for row in reader:
                        bucket = included if (row.get("included") or "").lower() in (
                            "true", "1", "yes") else excluded
                        bucket.append({
                            "raw": row.get("raw") or row.get("Raw") or "",
                            "normalized": row.get("normalized") or "",
                            "reason": row.get("reason") or "",
                            "current_value": row.get("current_value") or "",
                            "pct_of_account": row.get("pct_of_account") or "",
                        })
                except _csv.Error:
                    pass
            meta["sections"].append({
                "title": "Portfolio plan",
                "kind": "portfolio_plan",
                "source_file": str(plan.relative_to(job.output_dir)),
                "included": included[:50],
                "excluded": excluded[:50],
                "included_count": len(included),
                "excluded_count": len(excluded),
                "caveats": [
                    "Inclusion uses normalized tickers (uppercase, validated). "
                    "Filters applied in order: --exclude → --include → "
                    "--min-value → --min-pct → --top-n.",
                    "Money-market and cash rows are dropped as 'unrecognized "
                    "symbol format'.",
                ],
            })

        # Simulation artifacts: simulation_agent writes a JSON sidecar.
        sim_jsons = sorted(
            job.output_dir.rglob("*simulation*.json"),
            key=lambda p: p.stat().st_mtime, reverse=True,
        )
        if sim_jsons:
            text = _read_text_safe(sim_jsons[0])
            params: dict = {}
            if text:
                try:
                    data = json.loads(text)
                    params = data.get("params") or data.get("parameters") or {}
                    if not params and isinstance(data, dict):
                        # Fallback: pull horizon/path keys directly from top level.
                        for k in ("horizon", "horizons", "paths", "n_paths",
                                   "vol_source", "random_seed", "seed"):
                            if k in data:
                                params[k] = data[k]
                except (ValueError, TypeError):
                    pass
            meta["sections"].append({
                "title": "Monte Carlo simulation",
                "kind": "simulation",
                "source_file": str(sim_jsons[0].relative_to(job.output_dir)),
                "params": params,
                "caveats": [
                    "Simulation outputs are illustrative — paths assume the "
                    "volatility source is representative of the holding period.",
                    "Random seed is logged so a re-run with the same inputs "
                    "produces the same paths.",
                ],
            })

    # Retirement-fund analyzer: it writes a JSON sidecar named
    # ``retirement_fund_analyzer_*.json`` next to the Markdown report.
    # Surface the deterministic summary + per-category leaders so the
    # "Explain calculations" panel actually has something to show.
    if job.output_dir.exists():
        rf_jsons = sorted(
            job.output_dir.rglob("retirement_fund_analyzer_*.json"),
            key=lambda p: p.stat().st_mtime, reverse=True,
        )
        if rf_jsons:
            text = _read_text_safe(rf_jsons[0])
            summary: dict = {}
            categories: list[dict] = []
            scores: list[dict] = []
            if text:
                try:
                    data = json.loads(text)
                    summary = data.get("summary") or {}
                    cat_list = data.get("categories") or []
                    for c in cat_list:
                        if isinstance(c, dict):
                            categories.append({
                                "asset_class": c.get("asset_class") or "",
                                "category": c.get("category") or "",
                                "leader": c.get("leader") or "",
                                "members": c.get("members") or [],
                                "redundancies": c.get("redundancies") or [],
                            })
                    sc_list = data.get("scores") or []
                    for s in sc_list[:50]:
                        if isinstance(s, dict):
                            scores.append({
                                "symbol": s.get("symbol") or "",
                                "label": s.get("label") or "",
                                "score": s.get("score"),
                                "rank": s.get("rank_in_category"),
                                "size": s.get("category_size"),
                                "category": s.get("category") or "",
                            })
                except (ValueError, TypeError):
                    pass
            meta["sections"].append({
                "title": "Retirement Fund Analyzer",
                "kind": "retirement_funds",
                "source_file": str(rf_jsons[0].relative_to(job.output_dir)),
                "summary": summary,
                "categories": categories,
                "scores": scores,
                "caveats": [
                    "Deterministic ranking — no LLM, no network.",
                    "Expense ratios, Morningstar ratings, and external "
                    "benchmark data are NOT in the source CSV; those "
                    "sections render as 'data unavailable'.",
                    "Money-market and target-date funds are scored "
                    "separately and never compete against equity funds.",
                ],
            })

    # Trading Decision Layer sidecars: ``*_trade_plan.json`` next to each
    # per-ticker run output. Surface the compact plan in the "Explain
    # calculations" panel so a reader sees the actionable summary
    # without opening the JSON.
    if job.output_dir.exists():
        td_jsons = sorted(
            job.output_dir.rglob("*_trade_plan.json"),
            key=lambda p: p.stat().st_mtime, reverse=True,
        )
        for td_path in td_jsons[:10]:
            text = _read_text_safe(td_path)
            if not text:
                continue
            try:
                data = json.loads(text)
            except (ValueError, TypeError):
                continue
            if not isinstance(data, dict):
                continue
            meta["sections"].append({
                "title": f"Trade plan — {data.get('ticker', '?')}",
                "kind": "trade_plan",
                "source_file": str(td_path.relative_to(job.output_dir)),
                "ticker": data.get("ticker"),
                "trade_date": data.get("trade_date"),
                "signal": data.get("signal"),
                "status": data.get("status"),
                "confidence": data.get("confidence"),
                "current_price": data.get("current_price"),
                "entry_zone": data.get("entry_zone"),
                "stop_level": data.get("stop_level"),
                "target_zone": data.get("target_zone"),
                "reward_risk_ratio": data.get("reward_risk_ratio"),
                "max_position_pct": data.get("max_position_pct"),
                "max_risk_per_trade_pct": data.get("max_risk_per_trade_pct"),
                "follow_up_date": data.get("follow_up_date"),
                "agent_agreement": data.get("agent_agreement"),
                "data_freshness": data.get("data_freshness"),
                "rationale": data.get("rationale") or [],
                "catalyst_summary": data.get("catalyst_summary") or [],
                "risk_flags": data.get("risk_flags") or [],
                "risk_manager_notes": data.get("risk_manager_notes") or [],
                "backtest": data.get("backtest") or {},
                "no_orders_placed": True,
                "caveats": [
                    "Read-only research output — no orders placed, no broker "
                    "contacted.",
                    "Position size and per-trade risk are conservative caps "
                    "scaled by confidence — never exceed the maxima here, "
                    "and always re-validate before acting.",
                    "Backtest support is a placeholder (status='not_run'); "
                    "no historical performance is fabricated.",
                ],
            })

    if len(meta["sections"]) <= 1:
        meta["fallback"] = True
        meta["notes"].append(
            "Calculation details unavailable; see raw report section.")

    return meta


def _web_jobs_index() -> dict[str, dict]:
    """Map run primary path -> web-job metadata for the report library.

    The library uses this so jobs launched by the web UI carry real
    started_at / ended_at timestamps from the Job record. Web jobs do
    not write a sidecar; this function instead matches by output_dir +
    ticker + the most recent file mtime range, falling back to no
    match.
    """
    index: dict[str, dict] = {}
    for jid in list(JOBS.keys()):
        try:
            j = JOBS[jid]
        except KeyError:
            continue
        meta = {
            "job_id": j.id,
            "mode": j.mode,
            "status": j.status,
            "created_at": j.created_at,
            "started_at": j.started_at,
            "ended_at": j.ended_at,
            "deep_model": j.deep_model,
            "quick_model": j.quick_model,
            "csv_filename": j.csv_path.name if j.csv_path else None,
        }
        # Walk job.output_dir for files mtime'd within the run window
        # and key the index by their relative path so report_library
        # can find them.
        if not j.output_dir.exists():
            continue
        for p in j.output_dir.rglob("*"):
            if not p.is_file():
                continue
            if p.suffix.lower() not in {".md", ".json", ".docx"}:
                continue
            try:
                rel = str(p.resolve().relative_to(RUNS_DIR.resolve())
                          ).replace(os.sep, "/")
            except ValueError:
                continue
            # Don't overwrite — first writer wins (newest job processed first
            # is fine; we just need at least one match per file).
            index.setdefault(rel, meta)
    return index


def list_reports(runs_dir: Path = RUNS_DIR, limit: int = 200) -> list[dict]:
    if not runs_dir.exists():
        return []
    base = runs_dir.resolve()
    items: list[tuple[float, dict]] = []
    for path in runs_dir.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in _REPORT_EXTS:
            continue
        # Skip web app's own log dir.
        try:
            rel = path.resolve().relative_to(base)
        except ValueError:
            continue
        if rel.parts and rel.parts[0] == "_web_logs":
            continue
        stat = path.stat()
        # ``foo.raw.md`` is the un-cleaned debug sidecar emitted by the
        # report cleaner. Mark it so the UI can render it as a
        # secondary/raw entry rather than the primary report.
        is_raw = path.name.endswith(".raw.md")
        items.append((
            stat.st_mtime,
            {
                "name": path.name,
                "rel": str(rel).replace(os.sep, "/"),
                "size": stat.st_size,
                "mtime": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
                                  .strftime("%Y-%m-%dT%H:%M:%SZ"),
                "ext": path.suffix.lower().lstrip("."),
                "raw": is_raw,
            },
        ))
    items.sort(key=lambda kv: kv[0], reverse=True)
    return [d for _, d in items[:limit]]


def safe_report_path(rel: str, runs_dir: Path = RUNS_DIR) -> Path:
    """Resolve ``rel`` under ``runs_dir`` and reject traversal."""
    if not isinstance(rel, str) or not rel:
        raise ValueError("missing path")
    if "\x00" in rel or rel.startswith("/") or "\\" in rel:
        raise ValueError("invalid path")
    base = runs_dir.resolve()
    candidate = (base / rel).resolve()
    if not str(candidate).startswith(str(base) + os.sep) and candidate != base:
        raise ValueError("path escapes runs dir")
    if not candidate.is_file():
        raise ValueError("not a file")
    if candidate.suffix.lower() not in _REPORT_EXTS:
        raise ValueError("disallowed extension")
    return candidate


# ---------------------------------------------------------------------------
# Preflight wrapper
# ---------------------------------------------------------------------------


def list_ollama_models(
    host: str = "127.0.0.1",
    port: int = 11434,
    *,
    fetcher: Any | None = None,
    timeout: float = 3.0,
) -> dict:
    """Query the local Ollama daemon for installed models.

    Returns ``{"ok": bool, "host": ..., "port": ..., "models": [...],
               "error": str | None}``.
    Never raises — callers expect a JSON-serializable payload either
    way (the UI treats ``ok=False`` as "fall back to text input").
    """
    url = f"http://{host}:{port}/api/tags"

    def _default_fetcher(u: str) -> tuple[int, bytes]:
        req = urllib_request.Request(u, headers={"User-Agent": "tradingagents-webui"})
        try:
            with urllib_request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
                return resp.status, resp.read(1 << 20)  # 1 MiB cap
        except urllib_error.HTTPError as exc:
            return exc.code, b""

    fetch = fetcher or _default_fetcher
    base = {"host": host, "port": port}
    try:
        code, body = fetch(url)
    except OSError as exc:
        return {**base, "ok": False, "models": [], "error": f"unreachable: {exc}"}
    if code != 200:
        return {**base, "ok": False, "models": [], "error": f"HTTP {code}"}
    try:
        data = json.loads(body)
    except (ValueError, TypeError) as exc:
        return {**base, "ok": False, "models": [], "error": f"bad JSON: {exc}"}

    models: list[dict] = []
    for m in data.get("models") or []:
        if not isinstance(m, dict):
            continue
        name = m.get("name")
        if not isinstance(name, str) or not name:
            continue
        # Only surface names that pass the same validator we use for
        # CLI args, so the UI can submit them without further escaping.
        try:
            validate_model(name, "ollama-model")
        except ValueError:
            continue
        models.append({
            "name": name,
            "size": m.get("size"),
            "modified_at": m.get("modified_at"),
        })
    models.sort(key=lambda m: m["name"].lower())
    return {**base, "ok": True, "models": models, "error": None}


def run_preflight(check_network: bool = False, *, runner: Any | None = None) -> dict:
    """Invoke ``scaffold/preflight.py --json`` and return the parsed dict."""
    cmd = [sys.executable, str(PREFLIGHT_PY), "--json"]
    if check_network:
        cmd.append("--check-network")
    invoke = runner or (lambda c: subprocess.run(
        c, capture_output=True, text=True, cwd=str(REPO_ROOT), timeout=60))
    proc = invoke(cmd)
    out = (getattr(proc, "stdout", "") or "").strip()
    if not out:
        return {"error": "no preflight output", "stderr": getattr(proc, "stderr", "")}
    try:
        return json.loads(out)
    except json.JSONDecodeError as exc:
        return {"error": f"could not parse preflight JSON: {exc}", "raw": out[:2000]}


# ---------------------------------------------------------------------------
# HTML / static
# ---------------------------------------------------------------------------


INDEX_HTML = """<!doctype html>
<html lang=\"en\">
<head>
<meta charset=\"utf-8\">
<title>TradingAgents — Local UI</title>
<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
<link rel=\"stylesheet\" href=\"/static/style.css\">
</head>
<body>
<header>
  <h1>TradingAgents <span class=\"sub\">local control panel</span></h1>
  <p class=\"banner\">Local-only · 127.0.0.1 · read-only · no order placement</p>
  <nav class=\"navlinks\"><a href=\"/\">Run</a> · <a href=\"/library\">Library</a> · <a href=\"/settings\">Settings</a></nav>
</header>

<main>
<section class=\"card\" id=\"submit-card\">
  <h2>Submit a run</h2>
  <form id=\"runForm\" enctype=\"multipart/form-data\" autocomplete=\"off\">
    <div class=\"grid\">
      <label>Mode
        <select name=\"mode\" id=\"mode\">
          <option value=\"auto\">auto — detect mode from uploaded CSV</option>
          <option value=\"single\">single — one ticker</option>
          <option value=\"multi\" selected>multi — list of tickers</option>
          <option value=\"portfolio\">portfolio — CSV upload</option>
          <option value=\"retirement\">retirement — preset ETF basket</option>
          <option value=\"retirement-funds\">retirement-funds — mutual-fund roster CSV (no LLM)</option>
          <option value=\"options\">options — read-only options-chain analyzer (no LLM, no orders)</option>
        </select>
      </label>
      <label>Depth
        <select name=\"depth\">
          <option value=\"lite\" selected>lite</option>
          <option value=\"deep\">deep</option>
          <option value=\"off\">off (core 4 only)</option>
        </select>
      </label>
      <label>Provider
        <select name=\"provider\">
          <option value=\"ollama\" selected>ollama (local, no key)</option>
          <option value=\"openai\">openai</option>
          <option value=\"anthropic\">anthropic</option>
          <option value=\"google\">google</option>
          <option value=\"deepseek\">deepseek</option>
          <option value=\"openrouter\">openrouter</option>
          <option value=\"xai\">xai</option>
        </select>
      </label>
      <label>Trade date
        <input type=\"date\" name=\"trade_date\" id=\"trade_date\" value=\"__DEFAULT_DATE__\">
      </label>
      <label>Output language
        <select name=\"language\">
          <option value=\"English\" selected>English (default)</option>
          <option value=\"中文\">中文</option>
          <option value=\"Español\">Español</option>
          <option value=\"日本語\">日本語</option>
          <option value=\"Français\">Français</option>
        </select>
      </label>
      <label>Language guard
        <select name=\"language_guard\">
          <option value=\"warn\" selected>warn — flag Chinese with warning block (default)</option>
          <option value=\"translate\">translate — auto-translate via local Ollama</option>
          <option value=\"flag\">flag — silent warning block</option>
          <option value=\"fail\">fail — abort run on non-English output</option>
          <option value=\"off\">off — disable guard</option>
        </select>
      </label>
      <label>Deep model <span class=\"hint\" id=\"deep-model-hint\"></span>
        <input type=\"text\" name=\"deep_model\" id=\"deep_model\" value=\"__DEFAULT_MODEL__\"
               list=\"discovered-models\" autocomplete=\"off\">
      </label>
      <label>Quick model <span class=\"hint\" id=\"quick-model-hint\"></span>
        <input type=\"text\" name=\"quick_model\" id=\"quick_model\" value=\"__DEFAULT_QUICK_MODEL__\"
               list=\"discovered-models\" autocomplete=\"off\">
      </label>
    </div>
    <div class=\"row\" style=\"margin-top:-6px\">
      <button type=\"button\" class=\"link\" id=\"refresh-models-btn\">Refresh models</button>
      <span class=\"hint\">Manual override is fine — type a model name even if discovery is unavailable.</span>
    </div>
    <datalist id=\"discovered-models\"></datalist>

    <label class=\"full\">Tickers <span class=\"hint\">(space, comma, or newline separated)</span>
      <textarea name=\"tickers\" id=\"tickers\" rows=\"2\" placeholder=\"NVDA AAPL MSFT\"></textarea>
    </label>

    <div class=\"full\" id=\"options-row\" hidden>
      <label class=\"full\">Expiration <span class=\"hint\">(<code>nearest</code> or YYYY-MM-DD)</span>
        <input type=\"text\" name=\"expiration\" id=\"expiration\" value=\"nearest\"
               pattern=\"^(?:nearest|\\d{4}-\\d{2}-\\d{2})$\" autocomplete=\"off\">
      </label>
      <fieldset class=\"options-strats\">
        <legend>Strategies <span class=\"hint\">(leave all checked for the full report)</span></legend>
        <label class=\"check\"><input type=\"checkbox\" name=\"strategies\" value=\"chain_summary\" checked> chain summary</label>
        <label class=\"check\"><input type=\"checkbox\" name=\"strategies\" value=\"expected_move\" checked> expected move</label>
        <label class=\"check\"><input type=\"checkbox\" name=\"strategies\" value=\"covered_call\" checked> covered call</label>
        <label class=\"check\"><input type=\"checkbox\" name=\"strategies\" value=\"cash_secured_put\" checked> cash-secured put</label>
        <label class=\"check\"><input type=\"checkbox\" name=\"strategies\" value=\"unusual_activity\" checked> unusual activity</label>
      </fieldset>
      <label class=\"check\"><input type=\"checkbox\" name=\"beginner\" id=\"options-beginner\" value=\"1\" checked>
        Beginner mode — include plain-English tutorial, hints, action items, and a decision checklist (recommended)
      </label>
      <p class=\"hint\">Single ticker only. Provider, depth, and language settings are ignored — the analyzer is fully deterministic.</p>

      <details class=\"options-tutorial-panel\" id=\"options-tutorial-panel\">
        <summary>Options Tutorial — never traded options? read this first.</summary>
        __OPTIONS_TUTORIAL_HTML__
      </details>
    </div>

    <label class=\"full\" id=\"csv-row\">CSV upload <span class=\"hint\">(portfolio or retirement-funds mode — max 5 MB)</span>
      <input type=\"file\" name=\"csv\" id=\"csv\" accept=\".csv\">
      <p id=\"csv-selected\" class=\"hint csv-selected\" hidden></p>
      <div class=\"row\" style=\"margin-top:6px\">
        <button type=\"button\" class=\"link\" id=\"csv-preview-btn\">Preview CSV</button>
        <span class=\"hint\">Detects Symbol/Ticker column · Fidelity or retirement-plan layouts</span>
      </div>
      <div id=\"csv-preview\" class=\"csv-preview\" hidden></div>
    </label>

    <div class=\"row\">
      <label class=\"check\"><input type=\"checkbox\" name=\"dry_run\" value=\"1\"> Dry run (validate only, no LLM call)</label>
      <button type=\"submit\" class=\"primary\">Submit run</button>
    </div>
    <p id=\"submit-error\" class=\"error\" hidden></p>
  </form>
</section>

<section class=\"card\">
  <h2>Preflight <button class=\"link\" id=\"preflight-btn\">Run check</button>
    <label class=\"check inline\"><input type=\"checkbox\" id=\"preflight-net\"> probe network</label>
  </h2>
  <pre id=\"preflight-out\" class=\"mono\">click \"Run check\" to inspect the local environment.</pre>
</section>

<section class=\"card\">
  <h2>Jobs <button class=\"link\" id=\"refresh-jobs\">Refresh</button></h2>
  <div id=\"jobs\" class=\"jobs\"><p class=\"hint\">No jobs yet.</p></div>
</section>

<section class=\"card\">
  <h2>Reports <button class=\"link\" id=\"refresh-reports\">Refresh</button></h2>
  <div id=\"reports\"><p class=\"hint\">Loading…</p></div>
</section>
</main>

<footer>
  <p>Education / research only — not financial advice.</p>
</footer>

<script src=\"/static/app.js\"></script>
</body>
</html>
"""


STYLE_CSS = """:root {
  --bg: #0f1419;
  --panel: #161c24;
  --panel-2: #1d2530;
  --ink: #e6edf3;
  --muted: #8b98a9;
  --accent: #4ea3ff;
  --ok: #39d98a;
  --warn: #f4c000;
  --fail: #ff6b6b;
  --border: #283142;

  /* Typography — refined system stacks, fully offline. The serif is
     used for long-form report bodies; the sans is used for the
     control-panel chrome; the mono is used for code, logs, and
     command lines. */
  --font-sans: "Inter", "Inter var", -apple-system, BlinkMacSystemFont,
               "SF Pro Text", "Segoe UI", "Roboto", "Helvetica Neue",
               Arial, sans-serif;
  --font-serif: "Source Serif Pro", "Source Serif 4", ui-serif,
                "Iowan Old Style", "Charter", "Georgia", "Cambria",
                "Times New Roman", serif;
  --font-mono: ui-monospace, "SF Mono", "JetBrains Mono", "Menlo",
               "Consolas", "Liberation Mono", monospace;

  /* Reading rhythm */
  --reading-line: 1.7;
  --reading-width: 72ch;
  --content-width: 1100px;
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body {
  font-family: var(--font-sans);
  font-size: 14px;
  line-height: 1.5;
  background: var(--bg);
  color: var(--ink);
  min-height: 100vh;
  font-feature-settings: "ss01", "cv11", "kern";
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
}
header {
  padding: 18px 28px 12px;
  border-bottom: 1px solid var(--border);
  background: linear-gradient(180deg, #131923, #0f1419);
}
header h1 { margin: 0; font-size: 22px; letter-spacing: 0.2px; }
header h1 .sub { color: var(--muted); font-weight: 400; font-size: 14px; margin-left: 8px; }
.banner {
  margin: 6px 0 0;
  font-size: 12px;
  color: var(--muted);
}
.options-tutorial-panel {
  margin-top: 14px;
  padding: 10px 14px;
  border: 1px solid var(--border);
  border-radius: 6px;
  background: var(--panel-2);
}
.options-tutorial-panel summary {
  cursor: pointer;
  font-weight: 600;
  color: var(--accent);
}
.options-tutorial-panel .options-tutorial { margin-top: 10px; }
.options-tutorial-panel h3 { margin: 12px 0 4px; font-size: 14px; }
.options-tutorial-panel p { margin: 6px 0; }
.options-tutorial-panel ul { margin: 4px 0 8px 18px; }
.options-tutorial-panel dl.glossary dt {
  font-weight: 600; margin-top: 6px;
}
.options-tutorial-panel dl.glossary dd {
  margin: 0 0 4px 14px; color: var(--muted);
}
.options-tutorial-panel .disclaimer {
  margin-top: 10px;
  color: var(--muted);
  font-style: italic;
  font-size: 12px;
}
.options-strats {
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 8px 12px;
  margin-top: 8px;
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
}
.options-strats legend {
  padding: 0 6px;
  font-size: 12px;
  color: var(--muted);
}
#options-row { display: block; }
#options-row[hidden] { display: none; }
.navlinks {
  margin: 4px 0 0;
  font-size: 13px;
}
.navlinks a {
  color: var(--accent);
  text-decoration: none;
  margin-right: 4px;
}
.navlinks a:hover { text-decoration: underline; }
main {
  max-width: 1100px;
  margin: 0 auto;
  padding: 18px;
  display: grid;
  gap: 16px;
}
.card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px 18px;
}
.card h2 {
  margin: 0 0 12px;
  font-size: 16px;
  display: flex;
  align-items: center;
  gap: 10px;
}
.card h2 .link { margin-left: auto; }
button.primary {
  background: var(--accent);
  color: #0a1322;
  border: 0;
  border-radius: 6px;
  padding: 8px 16px;
  font-weight: 600;
  cursor: pointer;
}
button.primary:hover { filter: brightness(1.1); }
button.link {
  background: transparent;
  color: var(--accent);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 4px 10px;
  font-size: 12px;
  cursor: pointer;
}
button.link:hover { border-color: var(--accent); }
.grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 12px;
}
label {
  display: flex;
  flex-direction: column;
  font-size: 12px;
  color: var(--muted);
  gap: 4px;
}
label.full { display: block; margin-top: 12px; }
label.full > textarea, label.full > input { margin-top: 4px; }
input, select, textarea {
  background: var(--panel-2);
  color: var(--ink);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 8px 10px;
  font: inherit;
  width: 100%;
}
textarea { resize: vertical; font-family: var(--font-mono); }
.hint { color: var(--muted); font-weight: 400; }
.row {
  display: flex;
  align-items: center;
  gap: 16px;
  margin-top: 12px;
  flex-wrap: wrap;
}
.check { display: inline-flex; flex-direction: row; align-items: center; gap: 6px; color: var(--ink); }
.check.inline { font-weight: 400; font-size: 12px; color: var(--muted); margin-left: 12px; }
.error { color: var(--fail); margin: 8px 0 0; }
.mono {
  font-family: var(--font-mono);
  font-size: 12px;
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 10px;
  white-space: pre-wrap;
  word-break: break-word;
  max-height: 320px;
  overflow: auto;
}
.csv-selected { margin: 6px 0 0; }
.csv-selected.ok { color: var(--ok); }
.csv-selected.fail { color: var(--fail); }
.csv-preview {
  margin-top: 8px;
  padding: 10px 12px;
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 6px;
  font-size: 12px;
  color: var(--muted);
}
.csv-preview h4 { margin: 0 0 4px; color: var(--ink); font-size: 13px; }
.csv-preview .symbols {
  font-family: var(--font-mono);
  color: var(--ink);
  word-break: break-word;
}
.csv-preview .columns { color: var(--muted); margin-top: 4px; }
.csv-preview .err { color: var(--fail); }
.csv-suggest {
  margin-top: 8px;
  padding: 8px 10px;
  border: 1px dashed var(--accent);
  border-radius: 6px;
  color: var(--ink);
  background: rgba(78, 163, 255, 0.08);
}
.csv-suggest.ok { border-style: solid; color: var(--ok); }
.csv-suggest button { margin-left: 6px; }
.explain-panel {
  margin-top: 10px;
  padding: 12px 14px;
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 8px;
  font-size: 12px;
}
.explain-panel h4 {
  margin: 0 0 6px;
  font-size: 13px;
  color: var(--ink);
  font-family: var(--font-serif);
  letter-spacing: 0.2px;
}
.explain-panel section { margin-top: 10px; }
.explain-panel section:first-of-type { margin-top: 4px; }
.explain-panel .kv { display: grid; grid-template-columns: 140px 1fr; gap: 4px 12px; }
.explain-panel .kv .k { color: var(--muted); }
.explain-panel .kv .v { color: var(--ink); word-break: break-word; }
.explain-panel .kv .v.mono { font-family: var(--font-mono); font-size: 11px; }
.explain-panel ul { padding-left: 18px; margin: 6px 0; }
.explain-panel li { line-height: 1.5; }
.explain-panel .caveat { color: var(--muted); font-style: italic; }
.explain-panel .fallback {
  color: var(--warn); font-style: italic; padding: 6px 0;
}
.explain-panel table {
  width: 100%; border-collapse: collapse; margin-top: 6px;
  font-family: var(--font-mono); font-size: 11px;
}
.explain-panel th, .explain-panel td {
  border-bottom: 1px solid var(--border);
  padding: 4px 8px; text-align: left;
}
.explain-panel th { color: var(--muted); font-weight: 500; }
.explain-btn { margin-left: 8px; }
.csv-meta { color: var(--muted); font-size: 12px; margin-top: 4px; }
.csv-meta code { font-family: var(--font-mono); }
.jobs { display: grid; gap: 10px; }
.job {
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 10px 12px;
  background: var(--panel-2);
}
.job header {
  display: flex; align-items: center; gap: 10px;
  border: 0; padding: 0; background: transparent;
}
.badge {
  display: inline-block;
  padding: 2px 8px; border-radius: 999px;
  font-size: 11px; font-weight: 600; letter-spacing: 0.3px;
  background: #2b384b; color: var(--muted);
}
.badge.queued { background: #2b384b; color: var(--muted); }
.badge.running { background: #1f3556; color: var(--accent); }
.badge.succeeded { background: #103d2a; color: var(--ok); }
.badge.failed, .badge.error { background: #3d1414; color: var(--fail); }
.badge.cancelled { background: #2a2a36; color: var(--warn); }
.cancel-btn { margin-left: auto; }
.job h3 { margin: 0; font-size: 14px; }
.job .meta { color: var(--muted); font-size: 12px; margin-top: 4px; }
.job pre { margin: 8px 0 0; max-height: 200px; }
.reports table { width: 100%; border-collapse: collapse; }
.reports th, .reports td {
  text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border);
  font-size: 12px;
}
.reports th { color: var(--muted); font-weight: 500; }
.reports a { color: var(--accent); text-decoration: none; }
.reports a:hover { text-decoration: underline; }
.libtoolbar {
  display: flex; flex-wrap: wrap; gap: 6px; margin: 10px 0;
  align-items: center;
}
.libtoolbar .sep { color: var(--muted); padding: 0 4px; }
.libtoolbar button {
  padding: 4px 10px; font-size: 12px; background: var(--panel-2);
  color: var(--ink); border: 1px solid var(--border); border-radius: 4px;
  cursor: pointer;
}
.libtoolbar button:hover { background: var(--border); }
.libtoolbar button.danger { border-color: #5a2222; color: var(--fail); }
.libtoolbar button.danger:hover { background: #2a1414; }
.libfilter input {
  background: var(--panel-2); color: var(--ink);
  border: 1px solid var(--border); border-radius: 4px;
  padding: 4px 8px; font-size: 12px; width: 220px;
}
.libstatus {
  margin: 8px 0; padding: 8px 10px; border-radius: 4px;
  font-size: 12px; background: var(--panel-2);
  border: 1px solid var(--border);
}
.libstatus.ok { border-color: #1f4a30; color: var(--ok); }
.libstatus.err { border-color: #5a2222; color: var(--fail); }
.libtable .libt {
  width: 100%; border-collapse: collapse; font-size: 12px;
}
.libtable .libt th, .libtable .libt td {
  text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border);
  vertical-align: top;
}
.libtable .libt th { color: var(--muted); font-weight: 500; }
.libtable .libt tr.kept { background: rgba(57, 217, 138, 0.04); }
.libtable .libt .keepcol { text-align: center; color: var(--warn); }
.libtable .libt .files a {
  color: var(--accent); text-decoration: none; margin-right: 4px;
}
.libtable .libt .files a:hover { text-decoration: underline; }
.libtable .err { color: var(--fail); }
footer {
  text-align: center;
  color: var(--muted);
  padding: 24px 0 32px;
  font-size: 12px;
}
"""


APP_JS = """const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

// Classifier-recommended mode → run-form mode value. Kept in sync with
// scaffold/web_app.py::_CLASSIFIER_TO_RUN_MODE.
const CLASSIFIER_TO_MODE = {
  'retirement-funds': 'retirement-funds',
  'portfolio': 'portfolio',
  'options': 'options',
  'multi': 'multi',
  'single': 'single',
};

function csvTypeLabel(t) {
  switch (t) {
    case 'retirement_funds': return 'Retirement mutual-fund roster';
    case 'brokerage_positions': return 'Brokerage stock portfolio';
    case 'ticker_list': return 'Generic ticker list';
    case 'options_watchlist': return 'Options watchlist';
    case 'signals_export': return 'Saved signal export';
    case 'ambiguous': return 'Ambiguous CSV';
    case 'unsupported': return 'Unsupported CSV';
    default: return t || 'unknown';
  }
}

function setMode(mode) {
  const csvRow = $('#csv-row');
  const csvNeeded = (mode === 'portfolio' || mode === 'retirement-funds' || mode === 'auto');
  csvRow.style.display = csvNeeded ? '' : 'none';
  const optRow = $('#options-row');
  if (optRow) optRow.hidden = (mode !== 'options');
}
$('#mode').addEventListener('change', (e) => setMode(e.target.value));
setMode($('#mode').value);

// Pre-fill select fields from saved Settings — happens at page load so
// the static `selected` markers in the HTML are overridden when the
// user has saved a different default. Falls through silently if the
// /api/settings endpoint is unavailable so the form still works.
async function applySavedSettings() {
  try {
    const r = await fetch('/api/settings');
    if (!r.ok) return;
    const data = await r.json();
    const s = (data && data.settings) || {};
    const setSel = (id, value) => {
      const el = $('#' + id) || document.querySelector('[name=' + id + ']');
      if (!el || !value) return;
      el.value = value;
      if (el.tagName === 'SELECT' && el.value !== value) {
        // value not in option list — leave default selected.
        el.value = el.options[el.selectedIndex] ? el.options[el.selectedIndex].value : el.value;
      }
    };
    setSel('mode', null);  // mode is not a setting
    if (s.default_provider) setSel('provider', s.default_provider);
    if (s.default_run_depth) setSel('depth', s.default_run_depth);
    if (s.language) setSel('language', s.language);
    if (s.language_guard_mode) setSel('language_guard', s.language_guard_mode);
    setMode($('#mode').value);
  } catch (_e) { /* non-fatal */ }
}
applySavedSettings();

// --- CSV upload helpers ---------------------------------------------------
// Always re-read the file from the input. The form's FileList is the
// source of truth; we never cache the bytes between submits.
function selectedCsvFile() {
  const inp = $('#csv');
  return inp && inp.files && inp.files.length ? inp.files[0] : null;
}

function showSelectedCsv() {
  const sel = $('#csv-selected');
  const f = selectedCsvFile();
  if (!f) {
    sel.hidden = true; sel.textContent = '';
    return;
  }
  sel.hidden = false;
  sel.classList.remove('fail');
  sel.classList.add('ok');
  sel.textContent = 'Selected: ' + f.name + ' (' + formatBytes(f.size) + ')';
}

async function previewCsv() {
  const f = selectedCsvFile();
  const out = $('#csv-preview');
  if (!f) {
    out.hidden = false;
    out.innerHTML = '<span class="err">Pick a CSV first.</span>';
    return;
  }
  out.hidden = false;
  out.innerHTML = '<em>previewing…</em>';
  const fd = new FormData();
  fd.append('csv', f);
  try {
    const r = await fetch('/api/csv/preview', { method: 'POST', body: fd });
    const data = await r.json();
    if (!data.ok) {
      out.innerHTML = '<span class="err">' + escapeHTML(data.error || 'preview failed') + '</span>';
      return;
    }
    const sym = (data.symbols || []).map(escapeHTML).join(', ');
    const more = data.symbol_count > data.symbols.length
      ? ' <span class="hint">+ ' + (data.symbol_count - data.symbols.length) + ' more</span>'
      : '';
    const cls = data.classification || {};
    const detectedTitle = csvTypeLabel(cls.csv_type || 'unknown');
    const conf = (cls.confidence != null) ? Math.round(cls.confidence * 100) + '%' : '?';
    const recommended = cls.recommended_mode || '';
    const cur = $('#mode').value;
    let suggestion = '';
    if (recommended && CLASSIFIER_TO_MODE[recommended]) {
      const targetMode = CLASSIFIER_TO_MODE[recommended];
      if (cur !== targetMode && cur !== 'auto') {
        suggestion = '<div class="csv-suggest">' +
          'Recommended mode: <strong>' + escapeHTML(targetMode) + '</strong>. ' +
          '<button type="button" class="link" id="csv-suggest-btn" data-target="' +
          escapeHTML(targetMode) + '">Use recommended mode</button>' +
          '</div>';
      } else {
        suggestion = '<div class="csv-suggest ok">Mode <strong>' +
          escapeHTML(targetMode) +
          '</strong> matches the recommendation.</div>';
      }
    } else if (cls.csv_type === 'unsupported' || cls.csv_type === 'ambiguous') {
      suggestion = '<div class="csv-suggest err">' +
        'Unsupported / ambiguous CSV: ' +
        escapeHTML(cls.error || 'no recommended mode') +
        '. Pick a mode manually if you want to proceed.</div>';
    }
    let exclusions = '';
    if (cls.excluded_rows && cls.excluded_rows.length) {
      exclusions = '<details class="csv-exclusions"><summary>' +
        cls.excluded_rows.length + ' row(s) excluded</summary><ul>' +
        cls.excluded_rows.slice(0, 10).map((r) =>
          '<li>' + escapeHTML(r.reason || '') + '</li>').join('') +
        '</ul></details>';
    }
    out.innerHTML = `
      <h4>${escapeHTML(data.filename || f.name)}</h4>
      <div class="csv-detect"><strong>Detected:</strong> ${escapeHTML(detectedTitle)} ·
        confidence ${escapeHTML(conf)} ·
        recommended: <code>${escapeHTML(recommended || 'none')}</code></div>
      <div>Format: <strong>${escapeHTML(data.format)}</strong> ·
        Symbol column: <code>${escapeHTML(data.symbol_column || '?')}</code> ·
        ${data.symbol_count} symbols · ${data.row_count} rows</div>
      <div class="symbols">First symbols: ${sym || '(none)'}${more}</div>
      <div class="columns">Columns: ${(data.columns || []).map(escapeHTML).join(', ')}</div>
      ${exclusions}
      ${suggestion}
    `;
  } catch (e) {
    out.innerHTML = '<span class="err">' + escapeHTML(String(e)) + '</span>';
  }
}

document.addEventListener('change', (ev) => {
  if (ev.target && ev.target.id === 'csv') {
    showSelectedCsv();
    // Auto-preview when the user picks a file so they see what
    // will run — addressing "wrong stale file" surprises.
    previewCsv();
  }
});

$('#runForm').addEventListener('submit', async (ev) => {
  ev.preventDefault();
  const errBox = $('#submit-error');
  errBox.hidden = true; errBox.textContent = '';
  // Defensive client-side guard: portfolio mode must have a *current*
  // file selection. Rebuilding FormData from the form element below
  // also guarantees we read whatever the file input has now — never
  // a stale, previously-uploaded blob.
  const mode = $('#mode').value;
  if ((mode === 'portfolio' || mode === 'retirement-funds' || mode === 'auto') && !selectedCsvFile()) {
    errBox.textContent = mode + ' mode requires a CSV upload — select a file before submitting';
    errBox.hidden = false;
    return;
  }
  if (mode === 'options') {
    const tickerInput = ($('#tickers').value || '').trim();
    const tickers = tickerInput ? tickerInput.split(/[\\s,;]+/).filter(Boolean) : [];
    if (tickers.length !== 1) {
      errBox.textContent = 'options mode requires exactly one ticker';
      errBox.hidden = false;
      return;
    }
  }
  const form = new FormData(ev.target);
  try {
    const r = await fetch('/api/jobs', { method: 'POST', body: form });
    const data = await r.json();
    if (!r.ok) {
      errBox.textContent = data.error || ('HTTP ' + r.status);
      errBox.hidden = false;
    } else {
      ev.target.reset();
      $('#trade_date').value = window._defaultDate;
      setMode($('#mode').value);
      // Reset CSV display state so a stale name does not linger.
      $('#csv-selected').hidden = true;
      $('#csv-selected').textContent = '';
      $('#csv-preview').hidden = true;
      $('#csv-preview').innerHTML = '';
      refreshJobs();
    }
  } catch (e) {
    errBox.textContent = String(e);
    errBox.hidden = false;
  }
});

document.addEventListener('click', (ev) => {
  if (ev.target && ev.target.id === 'csv-preview-btn') {
    ev.preventDefault();
    previewCsv();
  }
  if (ev.target && ev.target.id === 'csv-suggest-btn') {
    ev.preventDefault();
    const target = ev.target.getAttribute('data-target') || 'retirement-funds';
    $('#mode').value = target;
    setMode(target);
    previewCsv();
  }
});

async function refreshJobs() {
  const r = await fetch('/api/jobs');
  const data = await r.json();
  const root = $('#jobs');
  if (!data.jobs.length) {
    root.innerHTML = '<p class="hint">No jobs yet.</p>';
    return;
  }
  root.innerHTML = data.jobs.map(jobHTML).join('');
}

function jobHTML(j) {
  const tickers = (j.tickers || []).join(', ') || '—';
  const tail = (j.log_tail || []).slice(-20).join('\\n');
  const cancelBtn = j.cancellable
    ? `<button class="link cancel-btn" data-job-id="${escapeHTML(j.id)}" type="button">${j.cancel_requested ? 'Cancelling…' : 'Cancel'}</button>`
    : '';
  const explainBtn = `<button class="link explain-btn" data-job-id="${escapeHTML(j.id)}" type="button">Explain calculations</button>`;
  const models = (j.deep_model || j.quick_model)
    ? `<br>deep=${escapeHTML(j.deep_model || '?')} · quick=${escapeHTML(j.quick_model || '?')}`
    : '';
  const csvLine = j.csv_filename
    ? `<div class="csv-meta">CSV: <code>${escapeHTML(j.csv_filename)}</code>${j.csv_rel ? ' (uploads/' + escapeHTML(j.csv_rel) + ')' : ''}</div>`
    : '';
  return `<div class="job" data-job-id="${escapeHTML(j.id)}">
    <header>
      <span class="badge ${j.status}">${j.status}</span>
      <h3>${j.mode} · ${escapeHTML(tickers)}</h3>
      ${explainBtn}
      ${cancelBtn}
    </header>
    <div class="meta">
      <code>${escapeHTML(j.command)}</code>${models}<br>
      created ${j.created_at} · started ${j.started_at || '—'} · ended ${j.ended_at || '—'}
      ${j.returncode != null ? '· rc=' + j.returncode : ''}
    </div>
    ${csvLine}
    <pre class="mono">${escapeHTML(tail || '(no output yet)')}</pre>
    <div class="explain-slot" id="explain-${escapeHTML(j.id)}" hidden></div>
  </div>`;
}

async function showExplain(jobId) {
  const slot = document.getElementById('explain-' + jobId);
  if (!slot) return;
  if (!slot.hidden) { slot.hidden = true; return; }
  slot.hidden = false;
  slot.innerHTML = '<div class="explain-panel"><em>loading…</em></div>';
  try {
    const r = await fetch('/api/jobs/' + encodeURIComponent(jobId) + '/explain');
    const data = await r.json();
    if (!r.ok) {
      slot.innerHTML = '<div class="explain-panel"><span class="err">' +
        escapeHTML(data.error || ('HTTP ' + r.status)) + '</span></div>';
      return;
    }
    slot.innerHTML = explainHTML(data);
  } catch (e) {
    slot.innerHTML = '<div class="explain-panel"><span class="err">' +
      escapeHTML(String(e)) + '</span></div>';
  }
}

function explainHTML(meta) {
  const sections = (meta.sections || []).map(s => {
    if (s.kind === 'inputs') {
      const rows = (s.rows || []).map(r =>
        `<div class="k">${escapeHTML(r.label)}</div><div class="v${r.mono ? ' mono' : ''}">${escapeHTML(String(r.value))}</div>`
      ).join('');
      return `<section><h4>${escapeHTML(s.title)}</h4>
        <div class="kv">${rows}</div>
        ${(s.caveats || []).map(c => '<div class="caveat">' + escapeHTML(c) + '</div>').join('')}
      </section>`;
    }
    if (s.kind === 'portfolio_plan') {
      const incRows = (s.included || []).map(r =>
        `<tr><td>${escapeHTML(r.normalized || r.raw)}</td><td>${escapeHTML(r.reason)}</td>
         <td>${escapeHTML(r.current_value)}</td><td>${escapeHTML(r.pct_of_account)}</td></tr>`
      ).join('');
      const excRows = (s.excluded || []).slice(0, 20).map(r =>
        `<tr><td>${escapeHTML(r.raw)}</td><td>${escapeHTML(r.reason)}</td></tr>`
      ).join('');
      return `<section><h4>${escapeHTML(s.title)}</h4>
        <div>Source: <code>${escapeHTML(s.source_file || '')}</code></div>
        <div>Included: ${s.included_count} · Excluded: ${s.excluded_count}</div>
        ${incRows ? '<table><thead><tr><th>ticker</th><th>reason</th><th>value</th><th>%</th></tr></thead><tbody>' + incRows + '</tbody></table>' : ''}
        ${excRows ? '<details><summary>excluded (first 20)</summary><table><thead><tr><th>raw</th><th>reason</th></tr></thead><tbody>' + excRows + '</tbody></table></details>' : ''}
        ${(s.caveats || []).map(c => '<div class="caveat">' + escapeHTML(c) + '</div>').join('')}
      </section>`;
    }
    if (s.kind === 'retirement_funds') {
      const sm = s.summary || {};
      const sumRows = Object.keys(sm).map(k =>
        `<div class="k">${escapeHTML(k)}</div><div class="v">${escapeHTML(String(sm[k]))}</div>`
      ).join('');
      const catRows = (s.categories || []).map(c =>
        `<tr><td>${escapeHTML(c.asset_class)}</td><td>${escapeHTML(c.category)}</td>
         <td>${escapeHTML(c.leader || '—')}</td>
         <td>${(c.members || []).map(escapeHTML).join(', ')}</td></tr>`
      ).join('');
      const scoreRows = (s.scores || []).map(r =>
        `<tr><td>${escapeHTML(r.symbol)}</td><td>${escapeHTML(r.label)}</td>
         <td>${escapeHTML(String(r.score == null ? '—' : Number(r.score).toFixed(2)))}</td>
         <td>${escapeHTML(String(r.rank || '—'))}/${escapeHTML(String(r.size || '—'))}</td>
         <td>${escapeHTML(r.category)}</td></tr>`
      ).join('');
      return `<section><h4>${escapeHTML(s.title)}</h4>
        <div>Source: <code>${escapeHTML(s.source_file || '')}</code></div>
        <div class="kv">${sumRows || '<div class="k">summary</div><div class="v">(none)</div>'}</div>
        ${catRows ? '<details open><summary>Within-roster categories</summary><table><thead><tr><th>asset class</th><th>category</th><th>leader</th><th>members</th></tr></thead><tbody>' + catRows + '</tbody></table></details>' : ''}
        ${scoreRows ? '<details><summary>Per-fund scores (first 50)</summary><table><thead><tr><th>symbol</th><th>label</th><th>score</th><th>rank</th><th>category</th></tr></thead><tbody>' + scoreRows + '</tbody></table></details>' : ''}
        ${(s.caveats || []).map(c => '<div class="caveat">' + escapeHTML(c) + '</div>').join('')}
      </section>`;
    }
    if (s.kind === 'simulation') {
      const params = s.params || {};
      const rows = Object.keys(params).map(k =>
        `<div class="k">${escapeHTML(k)}</div><div class="v">${escapeHTML(String(params[k]))}</div>`
      ).join('');
      return `<section><h4>${escapeHTML(s.title)}</h4>
        <div>Source: <code>${escapeHTML(s.source_file || '')}</code></div>
        <div class="kv">${rows || '<div class="k">params</div><div class="v">(none extracted)</div>'}</div>
        ${(s.caveats || []).map(c => '<div class="caveat">' + escapeHTML(c) + '</div>').join('')}
      </section>`;
    }
    if (s.kind === 'trade_plan') {
      const ez = s.entry_zone ? (s.entry_zone[0] + ' – ' + s.entry_zone[1]) : 'n/a';
      const tz = s.target_zone ? (s.target_zone[0] + ' – ' + s.target_zone[1]) : 'n/a';
      const fresh = s.data_freshness || {};
      const agree = s.agent_agreement || {};
      const bt = s.backtest || {};
      const rationale = (s.rationale || []).map(r => '<li>' + escapeHTML(r) + '</li>').join('');
      const notes = (s.risk_manager_notes || []).map(n => '<li>' + escapeHTML(n) + '</li>').join('');
      const cats = (s.catalyst_summary || []).map(c => '<code>' + escapeHTML(c) + '</code>').join(' ');
      const risks = (s.risk_flags || []).map(r => '<code>' + escapeHTML(r) + '</code>').join(' ');
      return `<section><h4>${escapeHTML(s.title)}</h4>
        <div class="caveat"><b>Read-only research output — no orders placed, no broker contacted.</b></div>
        <div>Source: <code>${escapeHTML(s.source_file || '')}</code></div>
        <div class="kv">
          <div class="k">Signal</div><div class="v">${escapeHTML(String(s.signal || '—'))}</div>
          <div class="k">Status</div><div class="v">${escapeHTML(String(s.status || '—'))}</div>
          <div class="k">Confidence</div><div class="v">${escapeHTML(String(s.confidence ?? '—'))} / 100</div>
          <div class="k">Current price</div><div class="v">${escapeHTML(String(s.current_price ?? 'n/a'))}</div>
          <div class="k">Entry zone</div><div class="v">${escapeHTML(ez)}</div>
          <div class="k">Stop level</div><div class="v">${escapeHTML(String(s.stop_level ?? 'n/a'))}</div>
          <div class="k">Target zone</div><div class="v">${escapeHTML(tz)}</div>
          <div class="k">Reward / risk</div><div class="v">${escapeHTML(String(s.reward_risk_ratio ?? 'n/a'))}</div>
          <div class="k">Max position</div><div class="v">${escapeHTML(String(s.max_position_pct ?? '—'))}%</div>
          <div class="k">Max risk / trade</div><div class="v">${escapeHTML(String(s.max_risk_per_trade_pct ?? '—'))}%</div>
          <div class="k">Follow-up</div><div class="v">${escapeHTML(String(s.follow_up_date || '—'))}</div>
          <div class="k">Data freshness</div><div class="v">${escapeHTML(String(fresh.status || '—'))} (age=${escapeHTML(String(fresh.age_days ?? '?'))}d)</div>
          <div class="k">Agent agreement</div><div class="v">${escapeHTML(String(agree.label || '—'))}</div>
          <div class="k">Backtest</div><div class="v">${escapeHTML(String(bt.status || '—'))}</div>
        </div>
        ${cats ? '<div><b>Catalysts:</b> ' + cats + '</div>' : ''}
        ${risks ? '<div><b>Risk flags:</b> ' + risks + '</div>' : ''}
        ${rationale ? '<details open><summary>Rationale</summary><ul>' + rationale + '</ul></details>' : ''}
        ${notes ? '<details><summary>Risk manager notes</summary><ul>' + notes + '</ul></details>' : ''}
        ${(s.caveats || []).map(c => '<div class="caveat">' + escapeHTML(c) + '</div>').join('')}
      </section>`;
    }
    return '';
  }).join('');
  const fallback = meta.fallback
    ? '<div class="fallback">' + escapeHTML((meta.notes || []).join(' ') ||
      'Calculation details unavailable; see raw report section') + '</div>'
    : '';
  return `<div class="explain-panel">${sections}${fallback}</div>`;
}

async function cancelJob(jobId) {
  if (!jobId) return;
  if (!confirm('Cancel job ' + jobId + '?')) return;
  try {
    const r = await fetch('/api/jobs/' + encodeURIComponent(jobId) + '/cancel', {
      method: 'POST',
    });
    const data = await r.json().catch(() => ({}));
    if (!r.ok && r.status !== 409) {
      alert('cancel failed: ' + (data.error || data.message || ('HTTP ' + r.status)));
    }
  } catch (e) {
    alert('cancel failed: ' + e);
  } finally {
    refreshJobs();
  }
}

document.addEventListener('click', (ev) => {
  const cancelBtn = ev.target.closest && ev.target.closest('.cancel-btn');
  if (cancelBtn) {
    ev.preventDefault();
    cancelJob(cancelBtn.getAttribute('data-job-id'));
    return;
  }
  const explainBtn = ev.target.closest && ev.target.closest('.explain-btn');
  if (explainBtn) {
    ev.preventDefault();
    showExplain(explainBtn.getAttribute('data-job-id'));
  }
});

async function refreshReports() {
  const r = await fetch('/api/reports');
  const data = await r.json();
  const root = $('#reports');
  if (!data.reports.length) {
    root.innerHTML = '<p class="hint">No reports under scaffold/runs yet.</p>';
    return;
  }
  const rows = data.reports.map(rpt => {
    const view = rpt.ext === 'md'
      ? `<a href="/reports/view/${encodeURIComponent(rpt.rel)}">view</a>`
      : '—';
    const dl = `<a href="/reports/raw/${encodeURIComponent(rpt.rel)}">download</a>`;
    // Cleaned (.md) reports are the default view; the un-cleaned
    // ``.raw.md`` sidecar is shown as a debug link only.
    const typeLabel = rpt.raw ? 'md (raw)' : rpt.ext;
    const rowClass = rpt.raw ? ' class="raw-report"' : '';
    return `<tr${rowClass}>
      <td>${escapeHTML(rpt.rel)}</td>
      <td>${typeLabel}</td>
      <td>${formatBytes(rpt.size)}</td>
      <td>${rpt.mtime}</td>
      <td>${view} · ${dl}</td>
    </tr>`;
  }).join('');
  root.innerHTML = `<div class="reports"><table>
    <thead><tr><th>file</th><th>type</th><th>size</th><th>modified</th><th></th></tr></thead>
    <tbody>${rows}</tbody></table></div>`;
}

function formatBytes(n) {
  if (n < 1024) return n + ' B';
  if (n < 1024*1024) return (n/1024).toFixed(1) + ' KB';
  return (n/1024/1024).toFixed(2) + ' MB';
}

function escapeHTML(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  })[c]);
}

$('#refresh-jobs').addEventListener('click', refreshJobs);
$('#refresh-reports').addEventListener('click', refreshReports);

$('#preflight-btn').addEventListener('click', async () => {
  const out = $('#preflight-out');
  out.textContent = 'running…';
  const net = $('#preflight-net').checked ? '?network=1' : '';
  try {
    const r = await fetch('/api/preflight' + net);
    const data = await r.json();
    out.textContent = JSON.stringify(data, null, 2);
  } catch (e) {
    out.textContent = String(e);
  }
});

async function fetchModelsForProvider() {
  const dl = $('#discovered-models');
  const deepHint = $('#deep-model-hint');
  const quickHint = $('#quick-model-hint');
  const setHint = (msg) => {
    if (deepHint) deepHint.textContent = msg;
    if (quickHint) quickHint.textContent = msg;
  };
  const provSel = document.querySelector('select[name=\"provider\"]');
  const provider = (provSel && provSel.value) || 'ollama';
  setHint('(loading ' + provider + '…)');
  try {
    const r = await fetch('/api/models/' + encodeURIComponent(provider));
    const data = await r.json();
    if (!data.ok || !Array.isArray(data.models) || !data.models.length) {
      dl.innerHTML = '';
      if (data.implemented === false) {
        setHint('(no auto-discovery for ' + provider + ' — type a model name)');
      } else if (data.env_var && !data.key_present) {
        setHint('(' + data.env_var + ' missing — set it in Settings, then refresh)');
      } else if (data.error) {
        setHint('(' + provider + ': ' + data.error + ' — type a model name)');
      } else {
        setHint('(' + provider + ' unreachable — type a model name)');
      }
      return;
    }
    dl.innerHTML = data.models.map(m =>
      `<option value=\"${escapeHTML(m.name)}\"></option>`
    ).join('');
    setHint('(' + data.models.length + ' models from ' + provider + ')');
  } catch (e) {
    dl.innerHTML = '';
    setHint('(' + provider + ' lookup failed — type a model name)');
  }
}

window._defaultDate = $('#trade_date').value;
fetchModelsForProvider();
const _runRefreshBtn = document.getElementById('refresh-models-btn');
if (_runRefreshBtn) _runRefreshBtn.addEventListener('click', fetchModelsForProvider);
const _runProvSel = document.querySelector('select[name=\"provider\"]');
if (_runProvSel) _runProvSel.addEventListener('change', fetchModelsForProvider);
refreshJobs();
refreshReports();
setInterval(refreshJobs, 4000);
"""


# Very small Markdown -> HTML renderer. Sufficient for the headers,
# lists, code blocks, and bold/italic that the scaffold reports use.
def render_markdown(text: str) -> str:
    out: list[str] = []
    lines = text.replace("\r\n", "\n").split("\n")
    in_code = False
    in_ul = False
    in_ol = False

    def close_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    def inline(s: str) -> str:
        s = html.escape(s)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)
        s = re.sub(
            r"\[([^\]]+)\]\((https?://[^\s)]+)\)",
            r'<a href="\2" rel="noopener noreferrer">\1</a>',
            s,
        )
        # BUY/HOLD/SELL recommendation badges — match a leading or
        # standalone uppercase recommendation token. We only wrap the
        # exact word so surrounding text is untouched.
        def _badge(m: "re.Match[str]") -> str:
            word = m.group(0)
            cls = word.lower()
            return f'<span class="badge-rec {cls}">{word}</span>'
        s = re.sub(r"\b(BUY|HOLD|SELL)\b", _badge, s)
        return s

    for line in lines:
        if line.strip().startswith("```"):
            close_lists()
            if not in_code:
                out.append("<pre><code>")
                in_code = True
            else:
                out.append("</code></pre>")
                in_code = False
            continue
        if in_code:
            out.append(html.escape(line))
            continue

        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            close_lists()
            level = len(m.group(1))
            out.append(f"<h{level}>{inline(m.group(2))}</h{level}>")
            continue

        if re.match(r"^\s*[-*]\s+", line):
            if not in_ul:
                close_lists()
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{inline(re.sub(r'^\\s*[-*]\\s+', '', line))}</li>")
            continue

        if re.match(r"^\s*\d+\.\s+", line):
            if not in_ol:
                close_lists()
                out.append("<ol>")
                in_ol = True
            out.append(f"<li>{inline(re.sub(r'^\\s*\\d+\\.\\s+', '', line))}</li>")
            continue

        if not line.strip():
            close_lists()
            out.append("")
            continue

        close_lists()
        out.append(f"<p>{inline(line)}</p>")

    if in_code:
        out.append("</code></pre>")
    close_lists()
    return "\n".join(out)


LIBRARY_HTML = """<!doctype html>
<html lang=\"en\">
<head>
<meta charset=\"utf-8\">
<title>Report Library — TradingAgents</title>
<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
<link rel=\"stylesheet\" href=\"/static/style.css\">
</head>
<body>
<header>
  <h1>TradingAgents <span class=\"sub\">report library</span></h1>
  <p class=\"banner\">Local-only · 127.0.0.1 · runs/uploads only · destructive actions confirm</p>
  <nav class=\"navlinks\"><a href=\"/\">Run</a> · <a href=\"/library\">Library</a> · <a href=\"/settings\">Settings</a></nav>
</header>
<main>
<section class=\"card\">
  <h2>Reports
    <button class=\"link\" id=\"libRefresh\">Refresh</button>
    <span id=\"libCount\" class=\"hint\"></span>
  </h2>
  <p class=\"hint\">
    Mark reports as <strong>kept</strong> to protect them from cleanup.
    Bulk actions act on the rows you select with the checkboxes.
    All file actions are restricted to <code>scaffold/runs/</code> and
    <code>scaffold/uploads/</code> — <code>.env</code>, source code, and
    saved settings cannot be deleted.
  </p>
  <div class=\"libtoolbar\">
    <label class=\"libfilter\">Filter
      <input type=\"text\" id=\"libFilter\" placeholder=\"ticker / mode / signal\">
    </label>
    <span class=\"sep\">·</span>
    <button type=\"button\" id=\"libKeepBtn\">Keep selected</button>
    <button type=\"button\" id=\"libUnkeepBtn\">Un-keep selected</button>
    <button type=\"button\" id=\"libDeleteBtn\" class=\"danger\">Delete selected</button>
    <button type=\"button\" id=\"libExportBtn\">Export selected → Excel</button>
    <button type=\"button\" id=\"libExportAllBtn\">Export all → Excel</button>
    <span class=\"sep\">·</span>
    <button type=\"button\" id=\"libCleanUnkeptBtn\" class=\"danger\">Clean unkept</button>
    <button type=\"button\" id=\"libCleanUploadsBtn\" class=\"danger\">Clean uploads</button>
    <button type=\"button\" id=\"libCleanLogsBtn\" class=\"danger\">Clean logs</button>
  </div>
  <div id=\"libStatus\" class=\"libstatus\" hidden></div>
  <div id=\"libTable\" class=\"libtable\"><p class=\"hint\">Loading…</p></div>
</section>
<section class=\"card\">
  <h2>Signal store &amp; exports
    <button class=\"link\" id=\"libExportsRefresh\">Refresh</button>
  </h2>
  <p class=\"hint\">
    The signal store records every BUY/HOLD/SELL signal emitted by the
    trading-decision layer. <strong>Sync</strong> imports any new
    reports from <code>scaffold/runs/</code>, refreshes the canonical
    exports under <code>scaffold/runs/exports/</code>, and (optionally)
    runs the read-only forward-return backtest. Mark an export with a
    sibling <code>&lt;name&gt;.keep</code> file to protect it from
    overwrite.
  </p>
  <div class=\"libtoolbar\">
    <button type=\"button\" id=\"libSyncBtn\">Sync signals &amp; exports</button>
    <label class=\"libfilter\">
      <input type=\"checkbox\" id=\"libSyncBacktest\"> Also run backtest
    </label>
    <span id=\"libLastSync\" class=\"hint\"></span>
  </div>
  <div id=\"libExports\" class=\"libtable\"><p class=\"hint\">Loading…</p></div>
</section>
</main>

<footer>
  <p>Education / research only — not financial advice.</p>
</footer>

<script src=\"/static/library.js\"></script>
</body>
</html>
"""


LIBRARY_JS = r"""// Report library page — discovery, keep/delete, Excel export.
// All actions go through /api/library/* on 127.0.0.1.
const $ = (s) => document.querySelector(s);
const fmtSize = (n) => {
  if (!Number.isFinite(n)) return '';
  const u = ['B','KB','MB','GB'];
  let f = n; let i = 0;
  while (f >= 1024 && i < u.length - 1) { f /= 1024; i++; }
  return (i === 0 ? Math.round(f) : f.toFixed(1)) + ' ' + u[i];
};
const fmtDur = (s) => {
  if (s === null || s === undefined || s === '') return '';
  if (s < 60) return Math.round(s) + 's';
  if (s < 3600) return Math.round(s/60) + 'm';
  return (s/3600).toFixed(1) + 'h';
};
let LIB_RUNS = [];

function setStatus(msg, kind) {
  const el = $('#libStatus');
  if (!msg) { el.hidden = true; el.textContent = ''; return; }
  el.hidden = false;
  el.className = 'libstatus' + (kind ? (' ' + kind) : '');
  el.textContent = msg;
}

async function loadLibrary() {
  $('#libTable').innerHTML = '<p class=\"hint\">Loading…</p>';
  setStatus('');
  try {
    const r = await fetch('/api/library/reports');
    if (!r.ok) throw new Error('http ' + r.status);
    const data = await r.json();
    LIB_RUNS = data.reports || [];
    renderTable();
    $('#libCount').textContent =
      LIB_RUNS.length + ' run' + (LIB_RUNS.length === 1 ? '' : 's') +
      ' · ' + (data.kept_count || 0) + ' kept';
  } catch (e) {
    $('#libTable').innerHTML =
      '<p class=\"hint err\">Failed to load: ' + (e && e.message) + '</p>';
  }
}

function renderTable() {
  const filt = ($('#libFilter').value || '').toLowerCase().trim();
  const rows = LIB_RUNS.filter((r) => {
    if (!filt) return true;
    const hay = [
      r.ticker, r.fund_name, r.mode, r.signal, r.trade_date,
      r.provider, r.deep_model, r.csv_filename
    ].filter(Boolean).join(' ').toLowerCase();
    return hay.includes(filt);
  });
  if (rows.length === 0) {
    $('#libTable').innerHTML =
      '<p class=\"hint\">No matching reports.</p>';
    return;
  }
  let html = ['<table class=\"libt\">',
    '<thead><tr>',
    '<th><input type=\"checkbox\" id=\"libSelAll\"></th>',
    '<th>Keep</th><th>Ticker / Fund</th><th>Mode</th><th>Trade date</th>',
    '<th>Created</th><th>Runtime</th><th>Status</th><th>Signal</th>',
    '<th>Conf</th><th>Provider</th><th>Model</th><th>Source CSV</th>',
    '<th>Files</th><th>Size</th>',
    '</tr></thead><tbody>'];
  for (const r of rows) {
    const id = r.primary_path || r.run_id;
    const lab = r.ticker || r.fund_name || '—';
    const created = (r.created_at || '').replace('T',' ').replace('Z','');
    const conf = (r.confidence !== null && r.confidence !== undefined)
                  ? Math.round(r.confidence) : '';
    const star = r.kept ? '★' : '';
    const trClass = r.kept ? 'kept' : '';
    const fileLinks = (r.files || []).map((f) => {
      const view = f.ext === 'md'
        ? `<a href=\"/reports/view/${encodeURIComponent(f.rel)}\" target=\"_blank\">view</a>`
        : '';
      const raw = `<a href=\"/reports/raw/${encodeURIComponent(f.rel)}\" target=\"_blank\">${f.ext}</a>`;
      return view ? raw + '·' + view : raw;
    }).join(' ');
    html.push(`<tr class=\"${trClass}\" data-rel=\"${id}\">`,
      `<td><input type=\"checkbox\" class=\"librow\" value=\"${id}\"></td>`,
      `<td class=\"keepcol\">${star}</td>`,
      `<td>${lab}</td>`,
      `<td>${r.mode || ''}</td>`,
      `<td>${r.trade_date || ''}</td>`,
      `<td title=\"${r.started_at || ''} → ${r.ended_at || ''}\">${created}</td>`,
      `<td>${fmtDur(r.duration_seconds)}</td>`,
      `<td>${r.status || ''}</td>`,
      `<td>${r.signal || ''}</td>`,
      `<td>${conf}</td>`,
      `<td>${r.provider || ''}</td>`,
      `<td>${r.deep_model || ''}</td>`,
      `<td>${r.csv_filename || ''}</td>`,
      `<td class=\"files\">${fileLinks}</td>`,
      `<td>${fmtSize(r.total_size)}</td>`,
      '</tr>');
  }
  html.push('</tbody></table>');
  $('#libTable').innerHTML = html.join('');
  $('#libSelAll').addEventListener('change', (ev) => {
    const checked = ev.target.checked;
    document.querySelectorAll('.librow').forEach((c) => { c.checked = checked; });
  });
}

function selectedRels() {
  return Array.from(document.querySelectorAll('.librow'))
              .filter((c) => c.checked).map((c) => c.value);
}

async function postJson(path, body) {
  const r = await fetch(path, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body || {}),
  });
  let data = null;
  try { data = await r.json(); } catch (e) {}
  if (!r.ok) {
    const msg = (data && data.error) || ('http ' + r.status);
    throw new Error(msg);
  }
  return data;
}

async function keepSelected(kept) {
  const rels = selectedRels();
  if (!rels.length) { setStatus('Nothing selected.', 'err'); return; }
  try {
    await postJson('/api/library/keep', { runs: rels, kept });
    setStatus(`Marked ${rels.length} run(s) as ${kept ? 'kept' : 'unkept'}.`, 'ok');
    await loadLibrary();
  } catch (e) {
    setStatus('Failed: ' + e.message, 'err');
  }
}

async function deleteSelected() {
  const rels = selectedRels();
  if (!rels.length) { setStatus('Nothing selected.', 'err'); return; }
  if (!confirm(`Delete ${rels.length} run(s)? Kept runs are skipped.`)) return;
  try {
    const data = await postJson('/api/library/delete', { runs: rels, confirm: true });
    setStatus(
      `Deleted ${data.deleted.length} file(s); skipped ${data.skipped_kept.length} kept; ${data.errors.length} error(s).`,
      data.errors.length ? 'err' : 'ok',
    );
    await loadLibrary();
  } catch (e) {
    setStatus('Failed: ' + e.message, 'err');
  }
}

async function exportXlsx(rels) {
  const params = new URLSearchParams();
  for (const rel of (rels || [])) params.append('rel', rel);
  setStatus('Generating .xlsx…', '');
  const r = await fetch('/api/library/export.xlsx?' + params.toString());
  if (!r.ok) {
    let msg = 'http ' + r.status;
    try { const j = await r.json(); msg = j.error || msg; } catch (e) {}
    setStatus('Export failed: ' + msg, 'err');
    return;
  }
  const blob = await r.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'tradingagents_reports.xlsx';
  document.body.appendChild(a); a.click(); a.remove();
  URL.revokeObjectURL(url);
  setStatus(`Exported ${rels && rels.length ? rels.length : 'all'} run(s).`, 'ok');
}

async function cleanAction(scope) {
  const labels = {
    unkept: 'unkept reports',
    uploads: 'uploaded CSVs',
    logs: 'web log files',
  };
  if (!confirm('Permanently delete ' + labels[scope] + '? Kept reports are not touched.')) return;
  try {
    const data = await postJson('/api/library/clean', { scope, confirm: true });
    setStatus(
      `${scope}: ${data.deleted.length} removed; ${data.errors.length} error(s).`,
      data.errors.length ? 'err' : 'ok',
    );
    await loadLibrary();
  } catch (e) {
    setStatus('Failed: ' + e.message, 'err');
  }
}

function fmtBytes(n) {
  if (!Number.isFinite(n) || n <= 0) return '—';
  return fmtSize(n);
}

function fmtTs(s) {
  if (!s) return '—';
  return s.replace('T', ' ').replace('Z', ' UTC');
}

async function loadExports() {
  const ex = $('#libExports');
  if (!ex) return;
  ex.innerHTML = '<p class=\"hint\">Loading…</p>';
  try {
    const r = await fetch('/api/signals/exports');
    if (!r.ok) throw new Error('http ' + r.status);
    const data = await r.json();
    const last = data.last_sync;
    if (last && last.timestamp) {
      $('#libLastSync').textContent =
        'last sync ' + fmtTs(last.timestamp) +
        ' · imported=' + (last.imported || 0) +
        ' · total=' + (last.total_signals || 0);
    } else {
      $('#libLastSync').textContent = 'never synced';
    }
    const rows = data.exports || [];
    if (rows.length === 0) {
      ex.innerHTML = '<p class=\"hint\">No exports configured.</p>';
      return;
    }
    let html = ['<table class=\"libt\"><thead><tr>',
      '<th>File</th><th>Status</th><th>Size</th>',
      '<th>Modified</th><th>Protected</th><th></th></tr></thead><tbody>'];
    for (const row of rows) {
      const link = row.exists
        ? `<a href=\"/api/signals/exports/${encodeURIComponent(row.name)}\">download</a>`
        : '';
      html.push('<tr>',
        `<td>${row.name}</td>`,
        `<td>${row.exists ? 'present' : '<span class=\"hint\">not generated yet</span>'}</td>`,
        `<td>${fmtBytes(row.size)}</td>`,
        `<td>${fmtTs(row.modified)}</td>`,
        `<td>${row.kept ? '★ kept' : ''}</td>`,
        `<td>${link}</td>`,
        '</tr>');
    }
    html.push('</tbody></table>');
    html.push('<p class=\"hint\">dir: <code>' +
              (data.exports_dir || '') + '</code></p>');
    ex.innerHTML = html.join('');
  } catch (e) {
    ex.innerHTML = '<p class=\"hint err\">Failed to load exports: ' +
                   (e && e.message) + '</p>';
  }
}

async function syncSignals() {
  const btn = $('#libSyncBtn');
  if (btn) { btn.disabled = true; btn.textContent = 'Syncing…'; }
  setStatus('Syncing signals & exports…', '');
  try {
    const body = {};
    const bt = $('#libSyncBacktest');
    if (bt && bt.checked) body.run_backtest = true;
    const data = await postJson('/api/signals/sync', body);
    const r = data.result || {};
    const errs = (r.errors || []).length;
    setStatus(
      'Sync done: imported ' + (r.imported || 0) +
      ' · total ' + (r.total_signals || 0) +
      ' · exports ' + ((r.written || []).length) +
      ' · protected ' + ((r.protected || []).length) +
      ' · errors ' + errs,
      errs ? 'err' : 'ok',
    );
    await loadExports();
  } catch (e) {
    setStatus('Sync failed: ' + (e && e.message), 'err');
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = 'Sync signals & exports'; }
  }
}

document.addEventListener('DOMContentLoaded', () => {
  $('#libRefresh').addEventListener('click', loadLibrary);
  $('#libFilter').addEventListener('input', renderTable);
  $('#libKeepBtn').addEventListener('click', () => keepSelected(true));
  $('#libUnkeepBtn').addEventListener('click', () => keepSelected(false));
  $('#libDeleteBtn').addEventListener('click', deleteSelected);
  if ($('#libSyncBtn')) $('#libSyncBtn').addEventListener('click', syncSignals);
  if ($('#libExportsRefresh')) $('#libExportsRefresh').addEventListener('click', loadExports);
  if ($('#libExports')) loadExports();
  $('#libExportBtn').addEventListener('click', () => {
    const rels = selectedRels();
    if (!rels.length) { setStatus('Nothing selected.', 'err'); return; }
    exportXlsx(rels);
  });
  $('#libExportAllBtn').addEventListener('click', () => exportXlsx([]));
  $('#libCleanUnkeptBtn').addEventListener('click', () => cleanAction('unkept'));
  $('#libCleanUploadsBtn').addEventListener('click', () => cleanAction('uploads'));
  $('#libCleanLogsBtn').addEventListener('click', () => cleanAction('logs'));
  loadLibrary();
});
"""


SETTINGS_HTML = """<!doctype html>
<html lang=\"en\">
<head>
<meta charset=\"utf-8\">
<title>Settings — TradingAgents</title>
<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
<link rel=\"stylesheet\" href=\"/static/style.css\">
</head>
<body>
<header>
  <h1>TradingAgents <span class=\"sub\">settings</span></h1>
  <p class=\"banner\">Local-only · 127.0.0.1 · no secrets stored · file: <code>__SETTINGS_PATH__</code></p>
  <nav class=\"navlinks\"><a href=\"/\">Run</a> · <a href=\"/library\">Library</a> · <a href=\"/settings\">Settings</a></nav>
</header>
<main>
<section class=\"card\">
  <h2>Defaults</h2>
  <p class=\"hint\">These prefill the run form and seed CLI defaults when a flag is omitted.
  CLI flags always override saved settings; settings override environment variables.
  No API keys or .env contents are read or stored here.</p>
  <form id=\"settingsForm\" autocomplete=\"off\">
    <div class=\"grid\">
      <label>Default provider
        <select name=\"default_provider\" id=\"default_provider\"></select>
      </label>
      <label>Default run depth
        <select name=\"default_run_depth\" id=\"default_run_depth\"></select>
      </label>
      <label>Default Ollama model <span class=\"hint\" id=\"default_ollama_model_hint\"></span>
        <input type=\"text\" name=\"default_ollama_model\" id=\"default_ollama_model\"
               list=\"settings-models-ollama\" autocomplete=\"off\">
      </label>
      <label>Default deep model <span class=\"hint\" id=\"default_deep_model_hint\"></span>
        <input type=\"text\" name=\"default_deep_model\" id=\"default_deep_model\"
               list=\"settings-models-current\" autocomplete=\"off\">
      </label>
      <label>Default quick model <span class=\"hint\" id=\"default_quick_model_hint\"></span>
        <input type=\"text\" name=\"default_quick_model\" id=\"default_quick_model\"
               list=\"settings-models-current\" autocomplete=\"off\">
      </label>
      <datalist id=\"settings-models-current\"></datalist>
      <datalist id=\"settings-models-ollama\"></datalist>
      <label>Trade date mode
        <select name=\"default_trade_date_mode\" id=\"default_trade_date_mode\"></select>
      </label>
      <label>Explicit trade date <span class=\"hint\">(used when mode = explicit)</span>
        <input type=\"date\" name=\"default_trade_date\" id=\"default_trade_date\">
      </label>
      <label>Output language
        <select name=\"language\" id=\"language\"></select>
      </label>
      <label>Language guard mode
        <select name=\"language_guard_mode\" id=\"language_guard_mode\"></select>
      </label>
      <label>Retirement preset
        <select name=\"retirement_preset\" id=\"retirement_preset\"></select>
      </label>
      <label class=\"full\">Custom retirement tickers <span class=\"hint\">(used when preset = custom; whitespace or comma separated)</span>
        <input type=\"text\" name=\"custom_retirement_tickers\" id=\"custom_retirement_tickers\" placeholder=\"FXAIX FSPSX FXNAX\">
      </label>
      <label>Max position % <span class=\"hint\">(0–100)</span>
        <input type=\"number\" step=\"0.1\" min=\"0\" max=\"100\" name=\"max_position_pct\" id=\"max_position_pct\">
      </label>
      <label>Max risk per trade % <span class=\"hint\">(0–100)</span>
        <input type=\"number\" step=\"0.1\" min=\"0\" max=\"100\" name=\"max_risk_per_trade_pct\" id=\"max_risk_per_trade_pct\">
      </label>
      <label>Min reward / risk
        <input type=\"number\" step=\"0.1\" min=\"0\" max=\"100\" name=\"min_reward_risk\" id=\"min_reward_risk\">
      </label>
      <label>Follow-up days <span class=\"hint\">(1–365)</span>
        <input type=\"number\" step=\"1\" min=\"1\" max=\"365\" name=\"follow_up_days\" id=\"follow_up_days\">
      </label>
    </div>
    <h2 style=\"margin-top:24px\">Models</h2>
    <p class=\"hint\">
      Click <strong>Refresh models</strong> to populate the dropdowns
      above with whatever the configured provider exposes — Ollama
      lists locally installed models, OpenAI / Anthropic / Google list
      what their API key entitles you to. Cloud lookups need the
      provider's API key in <code>.env</code>; without one the dropdown
      stays empty and you can still type the model name manually.
      <strong>API key values are never sent back from this endpoint.</strong>
    </p>
    <div class=\"row\" style=\"margin:6px 0\">
      <button type=\"button\" class=\"link\" id=\"refreshModelsBtn\">Refresh models</button>
      <span id=\"modelsStatus\" class=\"hint\"></span>
    </div>
    <div id=\"modelsPanel\" class=\"hint\"></div>
    <h2 style=\"margin-top:24px\">API keys</h2>
    <p class=\"hint\">
      Keys live in <code>.env</code> at the repo root, never in the
      settings file. This panel shows whether each provider's keys are
      <strong>present</strong> or <strong>missing</strong> — values are
      never displayed. Prefer the CLI for routine changes:
      <code>python scaffold/run_one_go.py keys set &lt;provider&gt;</code>.
      You can also update them here; the secret stays on the loopback
      socket and is written straight to <code>.env</code>.
    </p>
    <div id=\"apiKeysPanel\" class=\"hint\">loading…</div>
    <p id=\"apiKeysError\" class=\"error\" hidden></p>
    <h2 style=\"margin-top:24px\">Data sources</h2>
    <p class=\"hint\">
      Configure which market-data providers the scaffold uses, and in
      what order. <strong>Add API keys to <code>.env</code> in the repo
      root, not here.</strong> This panel only stores the <em>names</em>
      of the env vars that hold your keys — never the keys themselves.
      If you don't add anything here, the default order is
      <code>alpaca → yahoo</code>: Alpaca first when its creds are set,
      otherwise yfinance.
    </p>
    <p class=\"hint\">
      Built-in adapters: <code>alpaca</code> (read-only OHLCV;
      requires <code>ALPACA_API_KEY</code> and
      <code>ALPACA_SECRET_KEY</code>) and <code>yahoo</code>
      (yfinance; no key required). Choose <code>custom</code> for a
      placeholder row (e.g. polygon / finnhub / benzinga / quiver) —
      preflight will surface it as <em>not implemented</em> until an
      adapter ships.
    </p>
    <div id=\"dataSourcesTable\"></div>
    <div class=\"row\">
      <button type=\"button\" class=\"link\" id=\"addDataSourceBtn\">+ add provider</button>
    </div>
    <div class=\"row\">
      <button type=\"submit\" class=\"primary\">Save settings</button>
      <button type=\"button\" class=\"link\" id=\"resetBtn\">Reset to defaults</button>
      <span id=\"settingsStatus\" class=\"hint\"></span>
    </div>
    <p id=\"settingsError\" class=\"error\" hidden></p>
  </form>
</section>
</main>
<footer>
  <p>Education / research only — not financial advice.</p>
</footer>
<script>
const $$$ = (sel) => document.querySelector(sel);
const SELECT_FIELDS = {
  default_provider: 'providers',
  default_run_depth: 'depths',
  default_trade_date_mode: 'trade_date_modes',
  language: 'languages',
  language_guard_mode: 'language_guard_modes',
  retirement_preset: 'retirement_presets',
};
const TEXT_FIELDS = [
  'default_ollama_model', 'default_deep_model', 'default_quick_model',
  'default_trade_date', 'max_position_pct', 'max_risk_per_trade_pct',
  'min_reward_risk', 'follow_up_days',
];

function fillSelect(id, options, current) {
  const sel = document.getElementById(id);
  sel.innerHTML = '';
  for (const opt of options) {
    const o = document.createElement('option');
    o.value = opt; o.textContent = opt;
    if (opt === current) o.selected = true;
    sel.appendChild(o);
  }
}

function applyToForm(s, schema) {
  for (const [id, key] of Object.entries(SELECT_FIELDS)) {
    fillSelect(id, schema[key] || [], s[id] ?? '');
  }
  for (const id of TEXT_FIELDS) {
    const el = document.getElementById(id);
    if (!el) continue;
    const val = s[id];
    el.value = val == null ? '' : val;
  }
  const tickers = Array.isArray(s.custom_retirement_tickers)
    ? s.custom_retirement_tickers.join(' ') : (s.custom_retirement_tickers || '');
  document.getElementById('custom_retirement_tickers').value = tickers;
  if (Array.isArray(schema.data_provider_types) && schema.data_provider_types.length) {
    DATA_SOURCE_TYPES = schema.data_provider_types;
  }
  applyDataSources(s.data_sources || []);
}

function readForm() {
  const out = {};
  for (const id of Object.keys(SELECT_FIELDS)) {
    out[id] = document.getElementById(id).value;
  }
  for (const id of TEXT_FIELDS) {
    const el = document.getElementById(id);
    if (!el) continue;
    out[id] = el.value;
  }
  out.custom_retirement_tickers =
    document.getElementById('custom_retirement_tickers').value;
  out.data_sources = readDataSources();
  return out;
}

let DATA_SOURCE_TYPES = ['alpaca', 'yahoo', 'custom'];

function dataSourceRow(ds, idx) {
  const wrap = document.createElement('div');
  wrap.className = 'data-source-row';
  wrap.style.cssText =
    'display:grid;grid-template-columns:1fr 1fr 90px 90px 1.4fr 1.4fr auto;' +
    'gap:6px;align-items:end;margin:6px 0;';
  wrap.dataset.idx = String(idx);
  const mk = (label, html) =>
    `<label style=\"display:flex;flex-direction:column;font-size:.8em\">${label}${html}</label>`;
  const opts = DATA_SOURCE_TYPES.map(
    (t) => `<option value=\"${t}\"${t === ds.type ? ' selected' : ''}>${t}</option>`
  ).join('');
  wrap.innerHTML =
    mk('name', `<input type=\"text\" data-field=\"name\" value=\"${(ds.name||'').replace(/\"/g,'&quot;')}\" placeholder=\"alpaca\">`) +
    mk('type', `<select data-field=\"type\">${opts}</select>`) +
    mk('enabled', `<input type=\"checkbox\" data-field=\"enabled\"${ds.enabled === false ? '' : ' checked'}>`) +
    mk('priority', `<input type=\"number\" data-field=\"priority\" min=\"0\" max=\"10000\" value=\"${ds.priority ?? (10 + idx*10)}\">`) +
    mk('api_key_env_var', `<input type=\"text\" data-field=\"api_key_env_var\" value=\"${(ds.api_key_env_var||'').replace(/\"/g,'&quot;')}\" placeholder=\"e.g. ALPACA_API_KEY\">`) +
    mk('api_secret_env_var', `<input type=\"text\" data-field=\"api_secret_env_var\" value=\"${(ds.api_secret_env_var||'').replace(/\"/g,'&quot;')}\" placeholder=\"e.g. ALPACA_SECRET_KEY\">`) +
    `<button type=\"button\" class=\"link\" data-action=\"remove\" title=\"remove\">×</button>`;
  wrap.querySelector('button[data-action=\"remove\"]').addEventListener('click', () => {
    wrap.remove();
  });
  return wrap;
}

function applyDataSources(rows) {
  const tbl = document.getElementById('dataSourcesTable');
  tbl.innerHTML = '';
  (rows || []).forEach((ds, i) => tbl.appendChild(dataSourceRow(ds, i)));
}

function readDataSources() {
  const tbl = document.getElementById('dataSourcesTable');
  const out = [];
  tbl.querySelectorAll('.data-source-row').forEach((row) => {
    const get = (f) => row.querySelector(`[data-field=\"${f}\"]`);
    const name = (get('name').value || '').trim();
    const type = (get('type').value || '').trim();
    if (!name && !type) return;
    out.push({
      name: name || type,
      type: type,
      enabled: get('enabled').checked,
      priority: parseInt(get('priority').value || '100', 10),
      api_key_env_var: (get('api_key_env_var').value || '').trim(),
      api_secret_env_var: (get('api_secret_env_var').value || '').trim(),
    });
  });
  return out;
}

async function loadSettings() {
  const r = await fetch('/api/settings');
  const data = await r.json();
  applyToForm(data.settings, data.schema);
  return data;
}

// ----- Model discovery -----------------------------------------------------
//
// Populate <datalist> elements driving the deep / quick / ollama model
// inputs from /api/models. The endpoint never returns API key values;
// we surface only the env-var name and a key_present flag so the user
// knows which providers are missing keys. If discovery fails, the
// inputs remain free-text — users can always type a model manually.
let LAST_MODELS_RESULT = null;

function fillDatalist(id, names) {
  const dl = document.getElementById(id);
  if (!dl) return;
  if (!names || !names.length) {
    dl.innerHTML = '';
    return;
  }
  dl.innerHTML = names.map(
    (n) => '<option value=\"' + escapeHtml(n) + '\"></option>'
  ).join('');
}

function applyModelLists(result) {
  // result = {providers, results: {provider: {ok, models: [{name}]}}}
  const provSel = document.getElementById('default_provider');
  const provider = (provSel && provSel.value) || 'ollama';
  const results = (result && result.results) || {};
  const cur = results[provider] || {};
  const curNames = ((cur.models) || []).map((m) => m.name);
  const ollamaRes = results.ollama || {};
  const ollamaNames = ((ollamaRes.models) || []).map((m) => m.name);
  fillDatalist('settings-models-current', curNames);
  fillDatalist('settings-models-ollama', ollamaNames);

  const setHint = (id, text) => {
    const el = document.getElementById(id);
    if (el) el.textContent = text;
  };
  if (cur.ok) {
    setHint('default_deep_model_hint', '(' + curNames.length + ' from ' + provider + ')');
    setHint('default_quick_model_hint', '(' + curNames.length + ' from ' + provider + ')');
  } else if (cur.implemented === false) {
    setHint('default_deep_model_hint',
      '(no discovery for ' + provider + ' — type a model name)');
    setHint('default_quick_model_hint',
      '(no discovery for ' + provider + ' — type a model name)');
  } else {
    const reason = cur.error ? ': ' + cur.error : '';
    setHint('default_deep_model_hint', '(' + provider + ' lookup failed' + reason + ')');
    setHint('default_quick_model_hint', '(' + provider + ' lookup failed' + reason + ')');
  }
  if (ollamaRes.ok) {
    setHint('default_ollama_model_hint', '(' + ollamaNames.length + ' local)');
  } else {
    const reason = ollamaRes.error ? ': ' + ollamaRes.error : '';
    setHint('default_ollama_model_hint', '(Ollama lookup failed' + reason + ')');
  }
}

function renderModelsPanel(result) {
  const panel = document.getElementById('modelsPanel');
  if (!panel) return;
  if (!result || !result.results) {
    panel.innerHTML = '';
    return;
  }
  const rows = (result.providers || []).map((p) => {
    const r = result.results[p] || {};
    const status = r.ok
      ? '<span style=\"color:#4caf50\">' + ((r.models || []).length) + ' models</span>'
      : (r.implemented === false
          ? '<span class=\"hint\">no discovery</span>'
          : '<span style=\"color:#e57373\">' + escapeHtml(r.error || 'unavailable') + '</span>');
    const keyHint = r.env_var
      ? ('<span class=\"hint\">key ' + escapeHtml(r.env_var) + ': '
         + (r.key_present ? '<span style=\"color:#4caf50\">set</span>'
                          : '<span style=\"color:#e57373\">missing</span>')
         + '</span>')
      : '<span class=\"hint\">no key required</span>';
    return '<li><strong>' + escapeHtml(p) + '</strong> — ' + status
           + ' · ' + keyHint + '</li>';
  }).join('');
  panel.innerHTML = '<ul style=\"margin:4px 0;padding-left:18px\">' + rows + '</ul>';
}

async function refreshModels() {
  const status = document.getElementById('modelsStatus');
  if (status) status.textContent = 'discovering…';
  try {
    const r = await fetch('/api/models');
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || ('HTTP ' + r.status));
    LAST_MODELS_RESULT = data;
    applyModelLists(data);
    renderModelsPanel(data);
    if (status) {
      const ok = (data.providers || []).filter(
        (p) => (data.results[p] || {}).ok
      ).length;
      status.textContent = 'discovered ' + ok + '/'
        + (data.providers || []).length + ' providers';
      setTimeout(() => { if (status.textContent.startsWith('discovered')) status.textContent = ''; }, 4000);
    }
  } catch (exc) {
    if (status) status.textContent = 'failed: ' + (exc.message || exc);
  }
}

async function saveSettings() {
  const status = $$$('#settingsStatus');
  const errBox = $$$('#settingsError');
  errBox.hidden = true; errBox.textContent = '';
  status.textContent = 'saving…';
  const payload = readForm();
  const r = await fetch('/api/settings', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload),
  });
  const data = await r.json();
  if (!r.ok) {
    status.textContent = '';
    errBox.hidden = false; errBox.textContent = data.error || 'save failed';
    return;
  }
  status.textContent = 'saved · ' + (data.path || '');
  setTimeout(() => { status.textContent = ''; }, 4000);
}

async function resetSettings() {
  const status = $$$('#settingsStatus');
  status.textContent = 'resetting…';
  const r = await fetch('/api/settings/reset', {method: 'POST'});
  const data = await r.json();
  if (!r.ok) {
    status.textContent = '';
    const errBox = $$$('#settingsError');
    errBox.hidden = false; errBox.textContent = data.error || 'reset failed';
    return;
  }
  await loadSettings();
  status.textContent = 'reset to defaults';
  setTimeout(() => { status.textContent = ''; }, 4000);
}

document.getElementById('settingsForm').addEventListener('submit', (ev) => {
  ev.preventDefault(); saveSettings();
});
document.getElementById('resetBtn').addEventListener('click', resetSettings);
document.getElementById('refreshModelsBtn').addEventListener('click', refreshModels);
document.getElementById('default_provider').addEventListener('change', () => {
  if (LAST_MODELS_RESULT) applyModelLists(LAST_MODELS_RESULT);
});
document.getElementById('addDataSourceBtn').addEventListener('click', () => {
  const tbl = document.getElementById('dataSourcesTable');
  const idx = tbl.querySelectorAll('.data-source-row').length;
  tbl.appendChild(dataSourceRow({
    name: '', type: DATA_SOURCE_TYPES[0] || 'alpaca',
    enabled: true, priority: 10 + idx*10,
    api_key_env_var: '', api_secret_env_var: '',
  }, idx));
});

// ----- API key management ---------------------------------------------------
//
// All requests stay on the loopback socket. The GET endpoint never
// returns secret values; the POST endpoints require an explicit
// confirm:true and never round-trip the value back. We deliberately
// avoid storing the typed secret in the JS heap longer than necessary
// (clear the input + form state immediately after submit), and never
// log the secret to the console.
function escapeHtml(s) {
  return String(s == null ? '' : s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/\"/g, '&quot;').replace(/'/g, '&#39;');
}

async function loadApiKeys() {
  const panel = document.getElementById('apiKeysPanel');
  const err = document.getElementById('apiKeysError');
  err.hidden = true; err.textContent = '';
  try {
    const r = await fetch('/api/keys');
    if (!r.ok) throw new Error('GET /api/keys failed: ' + r.status);
    const data = await r.json();
    renderApiKeys(panel, data);
  } catch (exc) {
    err.hidden = false; err.textContent = String(exc.message || exc);
    panel.innerHTML = '';
  }
}

function renderApiKeys(panel, data) {
  const exists = data.env_file_exists;
  const head = document.createElement('p');
  head.className = 'hint';
  head.innerHTML = '.env file: <code>' + escapeHtml(data.env_file) + '</code>'
    + (exists ? '' : ' <em>(not found — will be created on save)</em>');
  panel.innerHTML = '';
  panel.appendChild(head);
  const grid = document.createElement('div');
  grid.style.cssText = 'display:grid;gap:10px;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));';
  for (const prov of (data.providers || [])) {
    grid.appendChild(providerCard(prov));
  }
  panel.appendChild(grid);
}

function providerCard(prov) {
  const card = document.createElement('div');
  card.className = 'card';
  card.style.cssText = 'padding:12px;border:1px solid var(--border,#444);border-radius:6px;';
  const status = prov.ready
    ? '<span style=\"color:#4caf50;font-weight:600\">✓ ready</span>'
    : '<span style=\"color:#e57373;font-weight:600\">✗ missing</span>';
  const keysList = (prov.keys || []).map((k) => (
    '<li>' + escapeHtml(k.name) + ' — '
    + (k.present
        ? '<span style=\"color:#4caf50\">set</span>'
          + (k.source ? ' <span class=\"hint\">(' + escapeHtml(k.source) + ')</span>' : '')
        : '<span style=\"color:#e57373\">missing</span>')
    + '</li>'
  )).join('');
  let docs = '';
  if (prov.docs_url) {
    docs = '<p class=\"hint\"><a href=\"' + escapeHtml(prov.docs_url)
      + '\" target=\"_blank\" rel=\"noopener\">' + escapeHtml(prov.docs_url) + '</a></p>';
  }
  let notes = '';
  if (prov.notes) notes = '<p class=\"hint\">' + escapeHtml(prov.notes) + '</p>';
  card.innerHTML = (
    '<h3 style=\"margin:0 0 4px\">' + escapeHtml(prov.label || prov.name) + ' ' + status + '</h3>' +
    '<p class=\"hint\" style=\"margin:0 0 6px\">provider id: <code>' + escapeHtml(prov.name) + '</code></p>' +
    '<ul style=\"margin:4px 0 8px;padding-left:18px\">' + keysList + '</ul>' +
    notes + docs +
    '<form data-provider=\"' + escapeHtml(prov.name) + '\" autocomplete=\"off\">' +
    (prov.keys || []).map((k) => (
      '<label style=\"display:flex;flex-direction:column;font-size:.8em;margin:4px 0\">' +
      escapeHtml(k.name) +
      '<input type=\"password\" data-var=\"' + escapeHtml(k.name)
        + '\" autocomplete=\"new-password\" placeholder=\"' +
        (k.present ? 'leave blank to keep current value' : 'paste secret here') +
        '\">' +
      '</label>'
    )).join('') +
    '<div class=\"row\" style=\"gap:6px;margin-top:6px\">' +
    '<button type=\"submit\" class=\"primary\">Save</button>' +
    (prov.keys && prov.keys.some((k) => k.present)
      ? '<button type=\"button\" class=\"link\" data-action=\"unset\">Remove from .env</button>' : '') +
    '<span class=\"hint\" data-status></span>' +
    '</div>' +
    '<p class=\"hint\" style=\"margin:6px 0 0\">Secret stays on the loopback socket; never echoed back, never stored in settings.</p>' +
    '</form>'
  );
  const form = card.querySelector('form');
  form.addEventListener('submit', (ev) => {
    ev.preventDefault();
    submitProviderForm(prov.name, form);
  });
  const unsetBtn = card.querySelector('button[data-action=\"unset\"]');
  if (unsetBtn) {
    unsetBtn.addEventListener('click', () => unsetProvider(prov.name));
  }
  return card;
}

async function submitProviderForm(provider, form) {
  const status = form.querySelector('[data-status]');
  const errBox = document.getElementById('apiKeysError');
  errBox.hidden = true; errBox.textContent = '';
  status.textContent = 'saving…';
  const values = {};
  let any = false;
  form.querySelectorAll('input[data-var]').forEach((inp) => {
    const v = inp.value || '';
    if (v) { values[inp.dataset.var] = v; any = true; }
  });
  if (!any) {
    status.textContent = 'no values entered';
    return;
  }
  if (!confirm('Write these values to .env? They will not be displayed again.')) {
    status.textContent = 'cancelled';
    return;
  }
  try {
    const r = await fetch('/api/keys/set', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({provider: provider, values: values, confirm: true}),
    });
    const data = await r.json();
    if (!r.ok) {
      status.textContent = '';
      errBox.hidden = false; errBox.textContent = data.error || 'save failed';
      return;
    }
    // Wipe values from DOM immediately so they cannot be inspected.
    form.querySelectorAll('input[data-var]').forEach((inp) => { inp.value = ''; });
    status.textContent = 'saved (' + (data.updated || []).join(', ') + ')';
    setTimeout(() => { status.textContent = ''; loadApiKeys(); }, 800);
  } catch (exc) {
    status.textContent = '';
    errBox.hidden = false; errBox.textContent = String(exc.message || exc);
  }
}

async function unsetProvider(provider) {
  const errBox = document.getElementById('apiKeysError');
  errBox.hidden = true; errBox.textContent = '';
  if (!confirm('Remove ' + provider + ' keys from .env? You can re-enter them later.')) return;
  try {
    const r = await fetch('/api/keys/unset', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({provider: provider, confirm: true}),
    });
    const data = await r.json();
    if (!r.ok) {
      errBox.hidden = false; errBox.textContent = data.error || 'unset failed';
      return;
    }
    loadApiKeys();
  } catch (exc) {
    errBox.hidden = false; errBox.textContent = String(exc.message || exc);
  }
}
loadApiKeys();
loadSettings().then(refreshModels).catch(() => refreshModels());
</script>
</body>
</html>
"""


MARKDOWN_VIEWER = """<!doctype html>
<html lang=\"en\"><head><meta charset=\"utf-8\">
<title>__TITLE__ — TradingAgents</title>
<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
<link rel=\"stylesheet\" href=\"/static/style.css\">
<style>
/* Reading view — elegant, generous, accessible. The body uses a
   refined system serif (Source Serif Pro / ui-serif / Georgia) for
   long-form readability; UI chrome stays sans. */
body.reader { background: var(--bg); }
.toolbar {
  max-width: var(--reading-width); margin: 18px auto 0; padding: 0 24px;
  color: var(--muted); font-size: 13px; display: flex; gap: 14px;
  align-items: center; font-family: var(--font-sans);
}
.toolbar a { color: var(--accent); text-decoration: none; }
.toolbar a:hover { text-decoration: underline; }
.toolbar .toolbar-title { color: var(--ink); font-weight: 500;
  font-family: var(--font-serif); margin-left: auto; }
.viewer {
  max-width: var(--reading-width); margin: 16px auto 48px; padding: 36px 48px;
  background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
  font-family: var(--font-serif);
  font-size: 17px;
  line-height: var(--reading-line);
  color: var(--ink);
  font-feature-settings: "kern", "liga";
  text-rendering: optimizeLegibility;
}
.viewer h1, .viewer h2, .viewer h3, .viewer h4, .viewer h5, .viewer h6 {
  font-family: var(--font-sans); color: var(--ink);
  letter-spacing: 0.1px; line-height: 1.25;
  margin: 1.6em 0 0.6em;
}
.viewer h1 { font-size: 1.85em; border-bottom: 1px solid var(--border); padding-bottom: .25em; margin-top: 0; }
.viewer h2 { font-size: 1.4em; border-bottom: 1px solid var(--border); padding-bottom: .2em; }
.viewer h3 { font-size: 1.18em; }
.viewer h4 { font-size: 1.05em; color: var(--muted); }
.viewer p { margin: 0 0 1em; }
.viewer code {
  font-family: var(--font-mono); font-size: .9em;
  background: var(--panel-2); padding: 1px 6px; border-radius: 4px;
  color: var(--ink);
}
.viewer pre {
  background: var(--panel-2); padding: 14px 16px; border-radius: 8px;
  overflow: auto; font-family: var(--font-mono); font-size: .85em;
  line-height: 1.5; border: 1px solid var(--border);
}
.viewer pre code { background: transparent; padding: 0; }
.viewer table {
  border-collapse: collapse; width: 100%; margin: 1em 0;
  font-family: var(--font-sans); font-size: .92em;
}
.viewer th, .viewer td {
  border-bottom: 1px solid var(--border); padding: 8px 12px; text-align: left;
}
.viewer th { color: var(--muted); font-weight: 600; }
.viewer ul, .viewer ol { padding-left: 1.4em; }
.viewer li { margin: 0.25em 0; }
.viewer blockquote {
  border-left: 3px solid var(--accent);
  margin: 1em 0; padding: 0.4em 0 0.4em 1em;
  color: var(--muted); background: var(--panel-2);
  border-radius: 0 6px 6px 0;
}
.viewer hr { border: 0; border-top: 1px solid var(--border); margin: 2em 0; }
.viewer a { color: var(--accent); }
/* BUY / HOLD / SELL badges — case-insensitive match injected
   inline at render time via the Markdown renderer. */
.viewer .badge-rec {
  display: inline-block; padding: 1px 8px; border-radius: 999px;
  font-family: var(--font-sans); font-size: 0.78em; font-weight: 600;
  letter-spacing: 0.4px; vertical-align: 1px;
}
.viewer .badge-rec.buy  { background: #103d2a; color: var(--ok); }
.viewer .badge-rec.hold { background: #2a2a36; color: var(--warn); }
.viewer .badge-rec.sell { background: #3d1414; color: var(--fail); }
@media (max-width: 760px) {
  .viewer { padding: 22px 18px; font-size: 16px; }
  .toolbar { padding: 0 12px; }
}
</style></head><body class=\"reader\">
<div class=\"toolbar\">
  <a href=\"/\">← back</a>
  <a href=\"/reports/raw/__REL__\">raw</a>
  <span class=\"toolbar-title\">__TITLE__</span>
</div>
<article class=\"viewer\">__BODY__</article>
</body></html>"""


# ---------------------------------------------------------------------------
# Multipart parsing (uses stdlib email.parser to avoid third-party deps)
# ---------------------------------------------------------------------------


def parse_multipart(content_type: str, body: bytes) -> dict[str, Any]:
    """Parse a multipart/form-data body into {name: value | (filename, bytes)}.

    Caller has already enforced ``len(body) <= MAX_UPLOAD_BYTES``.
    """
    msg_bytes = (
        b"Content-Type: " + content_type.encode("latin-1") + b"\r\n\r\n" + body
    )
    msg = BytesParser(policy=email_default).parsebytes(msg_bytes)
    if not msg.is_multipart():
        raise ValueError("not a multipart body")
    out: dict[str, Any] = {}
    for part in msg.iter_parts():
        cd = part.get("Content-Disposition", "")
        name_m = re.search(r'name="([^"]*)"', cd)
        if not name_m:
            continue
        name = name_m.group(1)
        filename_m = re.search(r'filename="([^"]*)"', cd)
        if filename_m:
            payload = part.get_payload(decode=True) or b""
            out[name] = (filename_m.group(1), payload)
        else:
            payload = part.get_payload(decode=True)
            if payload is None:
                out[name] = ""
            else:
                out[name] = payload.decode(part.get_content_charset() or "utf-8",
                                           errors="replace")
    return out


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------


class _Handler(BaseHTTPRequestHandler):
    server_version = "TradingAgentsLocalUI/0.1"
    # Set per-server in make_server(); falls back to today's local date
    # if a handler is somehow instantiated without going through the
    # bound subclass.
    default_trade_date: str | None = None

    # Refuse to serve clients other than loopback. The bind address
    # already prevents this in practice, but we double-check the peer.
    def _peer_is_local(self) -> bool:
        host = self.client_address[0]
        return host in ("127.0.0.1", "::1") or host.startswith("127.")

    # Quieter access logging — go to stderr only.
    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        sys.stderr.write("[web_app] %s - %s\n" % (
            self.address_string(), fmt % args))

    # ---- response helpers ----
    def _send_json(self, code: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, code: int, body: str, content_type: str = "text/plain") -> None:
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def _send_bytes(self, code: int, body: bytes, content_type: str,
                    *, filename: str | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if filename:
            self.send_header("Content-Disposition",
                             f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self, *, max_bytes: int = 256 * 1024) -> dict | None:
        """Read + parse a JSON request body. Sends an error on failure."""
        clen = int(self.headers.get("Content-Length") or 0)
        if clen <= 0 or clen > max_bytes:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                            {"error": "request too large or empty"})
            return None
        raw = self.rfile.read(clen)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST,
                            {"error": f"invalid JSON: {exc}"})
            return None
        if not isinstance(data, dict):
            self._send_json(HTTPStatus.BAD_REQUEST,
                            {"error": "JSON body must be an object"})
            return None
        return data

    # ---- routing ----
    def do_GET(self) -> None:  # noqa: N802
        if not self._peer_is_local():
            self._send_text(HTTPStatus.FORBIDDEN, "loopback only")
            return
        url = urlparse(self.path)
        path = url.path

        if path == "/" or path == "/index.html":
            # Re-resolve on every render so the form pre-fill follows
            # the wall clock — long-running UI sessions still get
            # today's date the next time the page loads. The model
            # default is also re-resolved so changes to
            # $TRADINGAGENTS_DEFAULT_MODEL take effect on the next GET.
            # Saved settings (if any) take precedence over env defaults.
            saved = user_settings.load_settings()
            today = today_iso()
            current = user_settings.resolve_trade_date(
                saved, self.default_trade_date or today,
            )
            try:
                import options_tutorial as _ot  # type: ignore[import-not-found]
                tutorial_html = _ot.render_html_panel()
            except Exception:
                tutorial_html = (
                    "<p>Options tutorial content unavailable — see "
                    "scaffold/options_tutorial.py.</p>"
                )
            html_body = (
                INDEX_HTML
                .replace("__DEFAULT_DATE__", html.escape(current))
                .replace("__DEFAULT_MODEL__", html.escape(saved.default_deep_model))
                .replace("__DEFAULT_QUICK_MODEL__", html.escape(saved.default_quick_model))
                .replace("__DEFAULT_PROVIDER__", html.escape(saved.default_provider))
                .replace("__DEFAULT_DEPTH__", html.escape(saved.default_run_depth))
                .replace("__DEFAULT_LANGUAGE__", html.escape(saved.language))
                .replace("__DEFAULT_LANGUAGE_GUARD__", html.escape(saved.language_guard_mode))
                .replace("__OPTIONS_TUTORIAL_HTML__", tutorial_html)
            )
            self._send_text(HTTPStatus.OK, html_body, "text/html")
            return
        if path == "/settings" or path == "/settings/":
            html_body = SETTINGS_HTML.replace(
                "__SETTINGS_PATH__", html.escape(str(user_settings.settings_path()))
            )
            self._send_text(HTTPStatus.OK, html_body, "text/html")
            return
        if path == "/library" or path == "/library/":
            self._send_text(HTTPStatus.OK, LIBRARY_HTML, "text/html")
            return
        if path == "/static/library.js":
            self._send_text(HTTPStatus.OK, LIBRARY_JS, "application/javascript")
            return
        if path == "/api/library/reports":
            try:
                import report_library as rl  # type: ignore[import-not-found]
                index = _web_jobs_index()
                records = rl.discover_runs(RUNS_DIR, web_jobs_index=index)
                self._send_json(HTTPStatus.OK, {
                    "reports": [r.to_dict() for r in records],
                    "kept_count": sum(1 for r in records if r.kept),
                    "runs_dir": str(RUNS_DIR),
                })
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR,
                                {"error": str(exc)})
            return
        if path == "/api/library/export.xlsx":
            try:
                import report_library as rl  # type: ignore[import-not-found]
                index = _web_jobs_index()
                records = rl.discover_runs(RUNS_DIR, web_jobs_index=index)
                qs = parse_qs(url.query)
                wanted = set(qs.get("rel", []))
                if wanted:
                    records = [r for r in records if r.primary_path in wanted]
                if not records:
                    self._send_json(HTTPStatus.BAD_REQUEST,
                                    {"error": "no matching reports"})
                    return
                import io as _io
                from openpyxl import Workbook  # noqa: F401  — re-export check
                tmp = SCAFFOLD / "runs" / "_web_logs" / "_export.xlsx"
                tmp.parent.mkdir(parents=True, exist_ok=True)
                rl.export_xlsx(records, tmp, runs_dir=RUNS_DIR)
                payload = tmp.read_bytes()
                try:
                    tmp.unlink()
                except OSError:
                    pass
                self._send_bytes(
                    HTTPStatus.OK, payload,
                    "application/vnd.openxmlformats-officedocument."
                    "spreadsheetml.sheet",
                    filename="tradingagents_reports.xlsx",
                )
            except RuntimeError as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR,
                                {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR,
                                {"error": str(exc)})
            return
        if path == "/api/signals/list":
            try:
                import signal_store as ss  # type: ignore[import-not-found]
                conn = ss.open_db()
                try:
                    rows = ss.list_signals(conn, limit=500)
                finally:
                    conn.close()
                self._send_json(HTTPStatus.OK, {
                    "signals": [r.to_dict() for r in rows],
                    "db_path": str(ss.default_db_path()),
                    "schema_version": ss.SIGNAL_STORE_SCHEMA_VERSION,
                })
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR,
                                {"error": str(exc)})
            return
        if path == "/api/signals/exports":
            try:
                import signal_sync as sync_mod  # type: ignore[import-not-found]
                exports = sync_mod.list_exports(
                    sync_mod.resolve_exports_dir(runs_dir=RUNS_DIR)
                )
                last = sync_mod.read_last_sync(
                    sync_mod.resolve_exports_dir(runs_dir=RUNS_DIR)
                )
                self._send_json(HTTPStatus.OK, {
                    "exports": exports,
                    "exports_dir": str(
                        sync_mod.resolve_exports_dir(runs_dir=RUNS_DIR)
                    ),
                    "last_sync": last,
                })
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR,
                                {"error": str(exc)})
            return
        # Stream a standard export file by name (signals.csv,
        # signals.xlsx, backtest_summary.csv, backtest_summary.xlsx).
        if path.startswith("/api/signals/exports/"):
            try:
                import signal_sync as sync_mod  # type: ignore[import-not-found]
                allowed = {
                    sync_mod.EXPORT_SIGNALS_CSV: "text/csv",
                    sync_mod.EXPORT_SIGNALS_XLSX: (
                        "application/vnd.openxmlformats-officedocument."
                        "spreadsheetml.sheet"
                    ),
                    sync_mod.EXPORT_BACKTEST_SUMMARY_CSV: "text/csv",
                    sync_mod.EXPORT_BACKTEST_SUMMARY_XLSX: (
                        "application/vnd.openxmlformats-officedocument."
                        "spreadsheetml.sheet"
                    ),
                    sync_mod.EXPORT_LAST_SYNC: "application/json",
                }
                fname = path[len("/api/signals/exports/"):]
                if fname not in allowed:
                    self._send_json(HTTPStatus.BAD_REQUEST,
                                    {"error": "unknown export"})
                    return
                exports_dir = sync_mod.resolve_exports_dir(runs_dir=RUNS_DIR)
                p = exports_dir / fname
                # Defense in depth — exports_dir is trusted, but make
                # sure the resolved path stays within it.
                p_resolved = p.resolve()
                if exports_dir.resolve() not in p_resolved.parents \
                        and p_resolved != (exports_dir.resolve() / fname):
                    self._send_json(HTTPStatus.BAD_REQUEST,
                                    {"error": "path escape"})
                    return
                if not p_resolved.exists() or not p_resolved.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND,
                                    {"error": "export not generated yet"})
                    return
                self._send_bytes(
                    HTTPStatus.OK, p_resolved.read_bytes(),
                    allowed[fname], filename=fname,
                )
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR,
                                {"error": str(exc)})
            return
        if path == "/api/signals/export.csv":
            try:
                import signal_store as ss  # type: ignore[import-not-found]
                conn = ss.open_db()
                try:
                    rows = ss.list_signals(conn)
                finally:
                    conn.close()
                tmp = SCAFFOLD / "runs" / "_web_logs" / "_signals.csv"
                tmp.parent.mkdir(parents=True, exist_ok=True)
                ss.export_csv(rows, tmp)
                payload = tmp.read_bytes()
                try:
                    tmp.unlink()
                except OSError:
                    pass
                self._send_bytes(
                    HTTPStatus.OK, payload, "text/csv",
                    filename="tradingagents_signals.csv",
                )
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR,
                                {"error": str(exc)})
            return
        if path == "/api/keys":
            # Status-only API: per-provider presence summary. Never
            # returns secret material; the only "value-like" field
            # is a boolean ``present`` per env var.
            rows = keys_manager.provider_status()
            self._send_json(HTTPStatus.OK, {
                "env_file": str(keys_manager.DEFAULT_ENV_FILE),
                "env_file_exists": keys_manager.DEFAULT_ENV_FILE.exists(),
                "providers": [r.to_dict() for r in rows],
            })
            return
        if path == "/api/settings":
            saved = user_settings.load_settings()
            self._send_json(HTTPStatus.OK, {
                "settings": saved.to_dict(),
                "path": str(user_settings.settings_path()),
                "version": user_settings.SETTINGS_VERSION,
                "fallback": user_settings.Settings.fallback().to_dict(),
                "schema": {
                    "providers": list(user_settings.ALLOWED_PROVIDERS),
                    "depths": list(user_settings.ALLOWED_DEPTHS),
                    "languages": list(user_settings.ALLOWED_LANGUAGES),
                    "language_guard_modes": list(user_settings.ALLOWED_LANGUAGE_GUARD_MODES),
                    "trade_date_modes": list(user_settings.ALLOWED_TRADE_DATE_MODES),
                    "retirement_presets": list(user_settings.ALLOWED_RETIREMENT_PRESETS),
                    "data_provider_types": list(user_settings.ALLOWED_DATA_PROVIDER_TYPES),
                    "default_data_provider_order": list(user_settings.DEFAULT_DATA_PROVIDER_ORDER),
                },
                "resolved_data_providers": user_settings.resolve_data_provider_order(saved),
            })
            return
        if path == "/static/style.css":
            self._send_text(HTTPStatus.OK, STYLE_CSS, "text/css")
            return
        if path == "/static/app.js":
            self._send_text(HTTPStatus.OK, APP_JS, "application/javascript")
            return
        if path == "/healthz":
            self._send_json(HTTPStatus.OK, {"ok": True})
            return
        if path == "/api/jobs":
            self._send_json(HTTPStatus.OK, {"jobs": list_jobs()})
            return
        if path.startswith("/api/jobs/"):
            tail = path[len("/api/jobs/"):].strip("/")
            # /api/jobs/{id}/explain — calculation metadata
            m = re.match(r"^([A-Za-z0-9]+)/explain/?$", tail)
            if m:
                j = get_job(m.group(1))
                if not j:
                    self._send_json(HTTPStatus.NOT_FOUND,
                                    {"error": "no such job"})
                    return
                self._send_json(HTTPStatus.OK, explain_job(j))
                return
            j = get_job(tail)
            if not j:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "no such job"})
                return
            self._send_json(HTTPStatus.OK, j.to_dict())
            return
        if path == "/api/reports":
            self._send_json(HTTPStatus.OK, {"reports": list_reports()})
            return
        if path == "/api/preflight":
            qs = parse_qs(url.query)
            check_net = qs.get("network", ["0"])[0] in ("1", "true", "yes")
            self._send_json(HTTPStatus.OK, run_preflight(check_network=check_net))
            return
        if path == "/api/ollama/models":
            self._send_json(HTTPStatus.OK, list_ollama_models())
            return
        if path == "/api/models":
            # Aggregate model discovery across every supported provider.
            # The payload never echoes API key values — only env-var
            # names and a boolean ``key_present``.
            qs = parse_qs(url.query)
            wanted = qs.get("providers")
            chosen: list[str] | None = None
            if wanted:
                # ?providers=openai,anthropic — keep only known names.
                names: list[str] = []
                for raw in wanted:
                    for token in str(raw).split(","):
                        t = token.strip().lower()
                        if t and t in model_discovery.supported_providers():
                            names.append(t)
                chosen = names or None
            try:
                data = model_discovery.list_all_models(providers=chosen)
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR,
                                {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, data)
            return
        if path.startswith("/api/models/"):
            provider = path[len("/api/models/"):].strip("/").lower()
            if not provider:
                self._send_json(HTTPStatus.BAD_REQUEST,
                                {"error": "provider required"})
                return
            try:
                data = model_discovery.list_models(provider)
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR,
                                {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, data)
            return
        if path.startswith("/reports/view/"):
            rel = unquote(path[len("/reports/view/"):])
            try:
                p = safe_report_path(rel, RUNS_DIR)
            except ValueError as exc:
                self._send_text(HTTPStatus.BAD_REQUEST, f"bad path: {exc}")
                return
            if p.suffix.lower() != ".md":
                self._send_text(HTTPStatus.BAD_REQUEST,
                                "only .md files can be viewed; use /reports/raw/")
                return
            body_html = render_markdown(p.read_text(encoding="utf-8", errors="replace"))
            page = (MARKDOWN_VIEWER
                    .replace("__TITLE__", html.escape(p.name))
                    .replace("__REL__", html.escape(rel))
                    .replace("__BODY__", body_html))
            self._send_text(HTTPStatus.OK, page, "text/html")
            return
        if path.startswith("/reports/raw/"):
            rel = unquote(path[len("/reports/raw/"):])
            try:
                p = safe_report_path(rel, RUNS_DIR)
            except ValueError as exc:
                self._send_text(HTTPStatus.BAD_REQUEST, f"bad path: {exc}")
                return
            ctype = {
                ".md": "text/markdown",
                ".json": "application/json",
                ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            }.get(p.suffix.lower(), "application/octet-stream")
            self._send_bytes(HTTPStatus.OK, p.read_bytes(), ctype, filename=p.name)
            return

        self._send_text(HTTPStatus.NOT_FOUND, "not found")

    def do_POST(self) -> None:  # noqa: N802
        if not self._peer_is_local():
            self._send_text(HTTPStatus.FORBIDDEN, "loopback only")
            return
        url = urlparse(self.path)
        path = url.path

        # CSV preview: POST /api/csv/preview with multipart/form-data.
        # Inspects the uploaded CSV without saving it; the form's "csv"
        # part is the file. Returns the preview JSON shape from
        # ``preview_csv``. Always uses the freshly-uploaded payload so
        # the UI cannot accidentally show a cached/older file.
        # Classifier-only endpoint. Same wire format as /api/csv/preview
        # but returns *only* the classifier dict (no preview symbols
        # list duplicated). Useful for the CLI / external tools.
        if path == "/api/csv/classify":
            ctype = self.headers.get("Content-Type", "")
            clen = int(self.headers.get("Content-Length") or 0)
            if clen <= 0 or clen > MAX_UPLOAD_BYTES:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                                {"error": "request too large or empty"})
                return
            body = self.rfile.read(clen)
            if "multipart/form-data" not in ctype:
                self._send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                                {"error": "expected multipart/form-data"})
                return
            try:
                form = parse_multipart(ctype, body)
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST,
                                {"error": f"parse failed: {exc}"})
                return
            csv_field = form.get("csv")
            if not (isinstance(csv_field, tuple) and csv_field[1]):
                self._send_json(HTTPStatus.BAD_REQUEST,
                                {"error": "no CSV file in 'csv' field"})
                return
            original_name, payload = csv_field
            try:
                safe = safe_upload_filename(original_name)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            cls = csv_classifier.classify_csv(payload).to_dict()
            cls["filename"] = safe
            self._send_json(HTTPStatus.OK, cls)
            return

        if path == "/api/csv/preview":
            ctype = self.headers.get("Content-Type", "")
            clen = int(self.headers.get("Content-Length") or 0)
            if clen <= 0 or clen > MAX_UPLOAD_BYTES:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                                {"error": "request too large or empty"})
                return
            body = self.rfile.read(clen)
            if "multipart/form-data" not in ctype:
                self._send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                                {"error": "expected multipart/form-data"})
                return
            try:
                form = parse_multipart(ctype, body)
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST,
                                {"error": f"parse failed: {exc}"})
                return
            csv_field = form.get("csv")
            if not (isinstance(csv_field, tuple) and csv_field[1]):
                self._send_json(HTTPStatus.BAD_REQUEST,
                                {"error": "no CSV file in 'csv' field"})
                return
            original_name, payload = csv_field
            try:
                safe = safe_upload_filename(original_name)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            preview = preview_csv(payload)
            preview["filename"] = safe
            preview["size"] = len(payload)
            self._send_json(HTTPStatus.OK, preview)
            return

        # Settings: save + reset.
        if path == "/api/settings":
            ctype = self.headers.get("Content-Type", "")
            clen = int(self.headers.get("Content-Length") or 0)
            if clen <= 0 or clen > 64 * 1024:  # settings payloads are tiny
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                                {"error": "request too large or empty"})
                return
            body = self.rfile.read(clen)
            try:
                if "application/json" in ctype:
                    payload = json.loads(body.decode("utf-8"))
                elif "application/x-www-form-urlencoded" in ctype:
                    payload = {
                        k: v[0] if v else ""
                        for k, v in parse_qs(body.decode("utf-8")).items()
                    }
                else:
                    self._send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                                    {"error": "expected application/json"})
                    return
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST,
                                {"error": f"parse failed: {exc}"})
                return
            if not isinstance(payload, dict):
                self._send_json(HTTPStatus.BAD_REQUEST,
                                {"error": "settings payload must be an object"})
                return
            try:
                validated = user_settings.validate_settings(payload)
                p = user_settings.save_settings(validated)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, {
                "ok": True,
                "settings": validated.to_dict(),
                "path": str(p),
            })
            return

        if path == "/api/settings/reset":
            fallback = user_settings.reset_settings()
            self._send_json(HTTPStatus.OK, {
                "ok": True,
                "settings": fallback.to_dict(),
                "path": str(user_settings.settings_path()),
            })
            return

        # API keys: set / unset. Loopback-only; the secret value never
        # round-trips back to the response body. Both endpoints require
        # ``confirm: true`` so an accidental form submit (or browser
        # autofill) cannot silently overwrite a live .env file.
        if path == "/api/keys/set":
            payload = self._read_json_body()
            if payload is None:
                return
            if not payload.get("confirm"):
                self._send_json(HTTPStatus.BAD_REQUEST,
                                {"error": "confirm:true required"})
                return
            provider = str(payload.get("provider") or "").strip()
            try:
                prov = keys_manager.get_provider(provider)
            except KeyError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            raw_values = payload.get("values") or {}
            if not isinstance(raw_values, dict):
                self._send_json(HTTPStatus.BAD_REQUEST,
                                {"error": "values must be an object"})
                return
            updated: list[str] = []
            try:
                for var in prov.env_vars:
                    val = raw_values.get(var)
                    if val is None:
                        continue
                    if not isinstance(val, str):
                        raise ValueError(f"{var} must be a string")
                    val = val.strip()
                    if not val:
                        # Empty input means "leave previous value alone";
                        # users delete a key via /api/keys/unset.
                        continue
                    keys_manager.set_key(var, val)
                    updated.append(var)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            # Status-only response: redacted lengths so the UI can show
            # "saved" without the secret round-tripping.
            rows = keys_manager.provider_status()
            self._send_json(HTTPStatus.OK, {
                "ok": True,
                "provider": prov.name,
                "updated": updated,
                "providers": [r.to_dict() for r in rows],
            })
            return

        if path == "/api/keys/unset":
            payload = self._read_json_body()
            if payload is None:
                return
            if not payload.get("confirm"):
                self._send_json(HTTPStatus.BAD_REQUEST,
                                {"error": "confirm:true required"})
                return
            provider = str(payload.get("provider") or "").strip()
            try:
                prov = keys_manager.get_provider(provider)
            except KeyError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            removed: list[str] = []
            for var in prov.env_vars:
                if keys_manager.unset_key(var):
                    removed.append(var)
            rows = keys_manager.provider_status()
            self._send_json(HTTPStatus.OK, {
                "ok": True,
                "provider": prov.name,
                "removed": removed,
                "providers": [r.to_dict() for r in rows],
            })
            return

        # Library: keep / unkeep / delete / clean. JSON body. Only the
        # delete and clean endpoints touch the filesystem; both require
        # ``confirm: true`` in the payload (the UI prompts the user).
        if path in ("/api/library/keep", "/api/library/delete",
                    "/api/library/clean"):
            payload = self._read_json_body()
            if payload is None:
                return
            try:
                import report_library as rl  # type: ignore[import-not-found]
            except ImportError as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR,
                                {"error": f"report_library import: {exc}"})
                return
            if path == "/api/library/keep":
                rels = payload.get("runs") or []
                kept = bool(payload.get("kept", True))
                if not isinstance(rels, list):
                    self._send_json(HTTPStatus.BAD_REQUEST,
                                    {"error": "runs must be a list"})
                    return
                try:
                    state = rl.mark_kept(RUNS_DIR, rels, kept=kept)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST,
                                    {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK,
                                {"ok": True, "kept": state})
                return
            if path == "/api/library/delete":
                if not payload.get("confirm"):
                    self._send_json(HTTPStatus.BAD_REQUEST,
                                    {"error": "confirm:true required"})
                    return
                rels = payload.get("runs") or []
                if not isinstance(rels, list) or not rels:
                    self._send_json(HTTPStatus.BAD_REQUEST,
                                    {"error": "runs must be a non-empty list"})
                    return
                try:
                    result = rl.delete_runs(rels, RUNS_DIR)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST,
                                    {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, result)
                return
            if path == "/api/library/clean":
                if not payload.get("confirm"):
                    self._send_json(HTTPStatus.BAD_REQUEST,
                                    {"error": "confirm:true required"})
                    return
                scope = payload.get("scope") or ""
                older = int(payload.get("older_than_days") or 0)
                if scope == "unkept":
                    self._send_json(HTTPStatus.OK, rl.clean_unkept(RUNS_DIR))
                    return
                if scope == "uploads":
                    self._send_json(HTTPStatus.OK, rl.clean_uploads(
                        UPLOADS_DIR, older_than_days=older))
                    return
                if scope == "logs":
                    self._send_json(HTTPStatus.OK, rl.clean_web_logs(
                        RUNS_DIR, older_than_days=older))
                    return
                self._send_json(HTTPStatus.BAD_REQUEST,
                                {"error": "scope must be unkept|uploads|logs"})
                return

        if path == "/api/signals/sync":
            payload = self._read_json_body() or {}
            try:
                import signal_sync as sync_mod  # type: ignore[import-not-found]
            except ImportError as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR,
                                {"error": f"signal_sync import: {exc}"})
                return
            try:
                saved = user_settings.load_settings()
                opts = sync_mod.options_from_settings(saved)

                def _flag(name: str, default: bool) -> bool:
                    v = payload.get(name)
                    return bool(v) if v is not None else default

                do_import = _flag("do_import", opts.auto_import_reports)
                do_export = _flag("do_export", opts.auto_export_signals)
                run_backtest = _flag(
                    "run_backtest", opts.auto_backtest_after_import,
                )
                benchmark = (
                    None if payload.get("no_benchmark")
                    else (payload.get("benchmark") or opts.benchmark)
                )
                horizons_raw = payload.get("horizons") or list(opts.horizons)
                try:
                    horizons = [int(h) for h in horizons_raw if int(h) > 0]
                except (TypeError, ValueError):
                    horizons = list(opts.horizons)
                try:
                    tca_bps = float(
                        payload.get("tca_bps")
                        if payload.get("tca_bps") is not None
                        else opts.tca_bps
                    )
                except (TypeError, ValueError):
                    tca_bps = opts.tca_bps

                result = sync_mod.sync(
                    runs_dir=RUNS_DIR,
                    do_import=do_import,
                    do_export=do_export,
                    run_backtest=run_backtest,
                    benchmark=benchmark,
                    horizons=horizons,
                    tca_bps=tca_bps,
                    replace=bool(payload.get("replace")),
                )
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR,
                                {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, {
                "ok": True,
                "result": result.to_dict(),
                "exports": sync_mod.list_exports(result.exports_dir),
            })
            return

        if path in ("/api/signals/import", "/api/signals/backtest"):
            payload = self._read_json_body() or {}
            try:
                import signal_store as ss  # type: ignore[import-not-found]
            except ImportError as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR,
                                {"error": f"signal_store import: {exc}"})
                return
            if path == "/api/signals/import":
                conn = ss.open_db()
                try:
                    result = ss.import_reports(
                        conn, RUNS_DIR, replace=bool(payload.get("replace")),
                    )
                finally:
                    conn.close()
                self._send_json(HTTPStatus.OK, {
                    "ok": True, **result,
                    "db_path": str(ss.default_db_path()),
                })
                return
            if path == "/api/signals/backtest":
                horizons = payload.get("horizons") or list(ss.DEFAULT_HORIZONS)
                try:
                    horizons = [int(h) for h in horizons if int(h) > 0]
                except (TypeError, ValueError):
                    horizons = list(ss.DEFAULT_HORIZONS)
                bench = payload.get("benchmark") or ss.DEFAULT_BENCHMARK
                if payload.get("no_benchmark"):
                    bench = None
                tca = float(payload.get("tca_bps") or 0.0)
                conn = ss.open_db()
                try:
                    rows = ss.list_signals(conn)
                finally:
                    conn.close()
                lookup = ss.yfinance_price_lookup()
                try:
                    backtest = ss.compute_forward_returns(
                        rows, lookup,
                        horizons=horizons, benchmark=bench,
                        tca_bps_round_trip=tca,
                    )
                except Exception as exc:  # noqa: BLE001
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR,
                                    {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, {
                    "ok": True, "backtest": backtest,
                    "n_stored": len(rows),
                })
                return

        # Cancel a job — POST /api/jobs/{id}/cancel.
        m = re.match(r"^/api/jobs/([A-Za-z0-9]+)/cancel/?$", path)
        if m:
            jid = m.group(1)
            j = get_job(jid)
            if not j:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "no such job"})
                return
            result = cancel_job(j)
            code = HTTPStatus.OK
            if not result.get("cancelled") and j.status in _TERMINAL_STATUSES:
                code = HTTPStatus.CONFLICT
            self._send_json(code, {"job_id": j.id, **result})
            return

        if path != "/api/jobs":
            self._send_text(HTTPStatus.NOT_FOUND, "not found")
            return

        ctype = self.headers.get("Content-Type", "")
        clen = int(self.headers.get("Content-Length") or 0)
        if clen <= 0 or clen > MAX_UPLOAD_BYTES:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                            {"error": "request too large or empty"})
            return
        body = self.rfile.read(clen)

        try:
            if "multipart/form-data" in ctype:
                form = parse_multipart(ctype, body)
            elif "application/x-www-form-urlencoded" in ctype:
                form = {k: v[0] if v else "" for k, v in
                        parse_qs(body.decode("utf-8")).items()}
            elif "application/json" in ctype:
                form = json.loads(body.decode("utf-8"))
            else:
                self._send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                                {"error": "unsupported content type"})
                return
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST,
                            {"error": f"parse failed: {exc}"})
            return

        try:
            job = build_job_from_form(form)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        submit_job(job)
        self._send_json(HTTPStatus.ACCEPTED, {"job_id": job.id, "status": job.status})


# ---------------------------------------------------------------------------
# Form -> Job
# ---------------------------------------------------------------------------


def build_job_from_form(form: dict) -> Job:
    """Validate the submitted form and produce a Job ready to submit."""
    saved = user_settings.load_settings()
    mode = validate_choice(_get(form, "mode", default="single"),
                           _ALLOWED_MODES, "mode")
    depth = validate_choice(_get(form, "depth", default=saved.default_run_depth),
                            _ALLOWED_DEPTHS, "depth")
    provider = validate_choice(_get(form, "provider", default=saved.default_provider),
                               _ALLOWED_PROVIDERS, "provider")
    trade_date = validate_trade_date(_get(
        form, "trade_date",
        default=user_settings.resolve_trade_date(saved, today_iso()),
    ))
    deep_model = validate_model(
        _get(form, "deep_model", default=saved.default_deep_model),
        "deep-model")
    quick_model = validate_model(
        _get(form, "quick_model", default=saved.default_quick_model),
        "quick-model")
    dry_run = _truthy(_get(form, "dry_run", default=""))
    raw_tickers = _get(form, "tickers", default="")
    tickers = parse_tickers(raw_tickers) if raw_tickers else []
    language = validate_choice(
        _get(form, "language", default=saved.language),
        _ALLOWED_LANGUAGES, "language",
    )
    language_guard = validate_choice(
        _get(form, "language_guard", default=saved.language_guard_mode),
        _ALLOWED_LANGUAGE_GUARD_MODES, "language-guard",
    )

    csv_path: Path | None = None
    if mode in ("portfolio", "retirement-funds", "auto"):
        csv_field = form.get("csv")
        if not (isinstance(csv_field, tuple) and csv_field[1]):
            raise ValueError(f"{mode} mode requires a CSV upload")
        original_name, payload = csv_field
        if len(payload) > MAX_UPLOAD_BYTES:
            raise ValueError("uploaded CSV exceeds 5 MB limit")
        # Use the centralized classifier for routing. ``auto`` defers
        # entirely to the classifier; ``portfolio`` accepts the
        # classifier's recommendation when it's a retirement-roster /
        # ticker-list / options CSV (running those through the stock
        # TradingAgents graph would produce nonsense). The UI also
        # offers a one-click switch button, but this is the safety net
        # for users who skip the preview step.
        cls = csv_classifier.classify_csv(payload)
        if mode == "auto":
            if not csv_classifier.is_safe_for_auto_route(cls):
                raise ValueError(
                    "auto mode could not classify the CSV with high "
                    "confidence — pick a mode manually. Detection: "
                    f"{cls.csv_type} (confidence={cls.confidence:.2f})"
                )
            recommended = cls.recommended_mode or "multi"
            mode = _classifier_mode_to_run_mode(recommended)
            # ticker-list inputs feed multi/single via the symbols
            # extracted from the CSV — no csv_path is needed downstream.
            if mode in ("multi", "single") and not tickers:
                tickers = list(cls.symbols)
                if mode == "single" and len(tickers) != 1:
                    mode = "multi"
        elif mode == "portfolio" and cls.ok and cls.recommended_mode in (
            "retirement-funds",
        ):
            mode = "retirement-funds"
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        safe_name = safe_upload_filename(original_name)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        csv_path = UPLOADS_DIR / f"{stamp}_{safe_name}"
        csv_path.write_bytes(payload)
        # multi/single mode does not actually consume the CSV path;
        # discard it so build_command does not try to forward it.
        if mode in ("multi", "single"):
            csv_path = None

    # Pass through options-mode extras (ignored by other modes).
    raw_strategies = form.get("strategies")
    if isinstance(raw_strategies, list):
        strategies_list = [str(s) for s in raw_strategies if s]
    else:
        # Multipart parsers usually flatten repeated keys; honor a
        # `strategies[]` form field too just in case.
        repeated = form.get("strategies[]")
        if isinstance(repeated, list):
            strategies_list = [str(s) for s in repeated if s]
        else:
            strategies_list = [
                s.strip() for s in str(raw_strategies or "").split(",")
                if s.strip()
            ]
    cmd = build_command(
        {
            "mode": mode,
            "depth": depth,
            "provider": provider,
            "trade_date": trade_date,
            "deep_model": deep_model,
            "quick_model": quick_model,
            "dry_run": dry_run,
            "tickers": tickers,
            "language": language,
            "language_guard": language_guard,
            "expiration": _get(form, "expiration", default="nearest"),
            "strategies": strategies_list,
            "beginner": form.get("beginner") not in (None, "", "0", 0, False),
        },
        csv_path=csv_path,
        output_dir=RUNS_DIR,
    )
    return Job(
        cmd=cmd,
        mode=mode,
        tickers=tickers,
        output_dir=RUNS_DIR,
        csv_path=csv_path,
        deep_model=deep_model,
        quick_model=quick_model,
    )


_CLASSIFIER_TO_RUN_MODE: dict[str, str] = {
    "retirement-funds": "retirement-funds",
    "portfolio": "portfolio",
    "options": "options",
    "multi": "multi",
    "single": "single",
}


def _classifier_mode_to_run_mode(name: str) -> str:
    """Translate a classifier-recommended mode to a `_ALLOWED_MODES` value.

    Anything we don't know how to auto-run (e.g. ``signals import``)
    raises so the caller can fall back to manual selection.
    """
    name = (name or "").strip()
    if name in _CLASSIFIER_TO_RUN_MODE:
        return _CLASSIFIER_TO_RUN_MODE[name]
    raise ValueError(
        f"classifier recommended mode {name!r} which the web UI cannot "
        "auto-run; please pick a mode manually"
    )


def _get(form: dict, key: str, default: str = "") -> str:
    v = form.get(key, default)
    if isinstance(v, tuple):  # uploaded file shouldn't reach here
        return default
    if v is None:
        return default
    if isinstance(v, list):
        v = v[0] if v else default
    return str(v)


def _truthy(v: str) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "on")


# ---------------------------------------------------------------------------
# Server entry point
# ---------------------------------------------------------------------------


def make_server(host: str, port: int,
                default_trade_date: str | None) -> ThreadingHTTPServer:
    if host not in LOOPBACK_HOSTS:
        raise ValueError(
            f"refusing to bind {host!r} — web_app is loopback-only by design"
        )

    class BoundHandler(_Handler):
        pass

    # ``None`` means "follow the wall clock": each GET / re-resolves
    # today's local date when it renders the form.
    BoundHandler.default_trade_date = default_trade_date
    return ThreadingHTTPServer((host, port), BoundHandler)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="web_app",
        description="Local-only browser UI for the TradingAgents scaffold "
                    "(loopback bind, no order placement).",
    )
    p.add_argument("--host", default="127.0.0.1",
                   help="Host to bind. Must be a loopback address. Default: 127.0.0.1.")
    p.add_argument("--port", type=int, default=DEFAULT_PORT,
                   help=f"Port to bind. Default: {DEFAULT_PORT}.")
    p.add_argument("--default-trade-date", default=None,
                   help="Pre-fill the trade-date field. "
                        "Default: today's local date (YYYY-MM-DD).")
    args = p.parse_args(argv)

    if args.default_trade_date is None:
        args.default_trade_date = today_iso()
    validate_trade_date(args.default_trade_date)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

    server = make_server(args.host, args.port, args.default_trade_date)
    print(f"[web_app] serving on http://{args.host}:{args.port}  (Ctrl-C to stop)")
    print("[web_app] local-only: loopback bind, never any order placement.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[web_app] shutting down")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
