"""Local-only web UI for the TradingAgents scaffold.

A single-file web app (Python stdlib ``http.server`` — no Flask/FastAPI
required) that lets you submit ``scaffold/run_one_go.py`` jobs from the
browser instead of the CLI:

  * Enter one or more tickers, OR upload a positions CSV.
  * Pick a mode (single / multi / portfolio / retirement) + depth
    (lite / deep), provider (default ``ollama``), and trade date
    (default ``2026-05-01``, configurable via ``--default-trade-date``).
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
from datetime import datetime, timezone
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


def validate_trade_date(raw: str) -> str:
    """YYYY-MM-DD only."""
    if not isinstance(raw, str):
        raise ValueError("trade-date must be a string")
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", raw):
        raise ValueError(f"trade-date must be YYYY-MM-DD, got {raw!r}")
    # parse to make sure month/day are real
    datetime.strptime(raw, "%Y-%m-%d")
    return raw


_ALLOWED_PROVIDERS = {
    "ollama", "openai", "anthropic", "google", "deepseek", "openrouter", "xai",
}
_ALLOWED_DEPTHS = {"off", "lite", "deep"}
_ALLOWED_MODES = {"single", "multi", "portfolio", "retirement"}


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
        items.append((
            stat.st_mtime,
            {
                "name": path.name,
                "rel": str(rel).replace(os.sep, "/"),
                "size": stat.st_size,
                "mtime": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
                                  .strftime("%Y-%m-%dT%H:%M:%SZ"),
                "ext": path.suffix.lower().lstrip("."),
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
</header>

<main>
<section class=\"card\" id=\"submit-card\">
  <h2>Submit a run</h2>
  <form id=\"runForm\" enctype=\"multipart/form-data\" autocomplete=\"off\">
    <div class=\"grid\">
      <label>Mode
        <select name=\"mode\" id=\"mode\">
          <option value=\"single\">single — one ticker</option>
          <option value=\"multi\" selected>multi — list of tickers</option>
          <option value=\"portfolio\">portfolio — CSV upload</option>
          <option value=\"retirement\">retirement — preset ETF basket</option>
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
      <label>Deep model <span class=\"hint\" id=\"deep-model-hint\"></span>
        <input type=\"text\" name=\"deep_model\" id=\"deep_model\" value=\"qwen2.5:14b\"
               list=\"ollama-models\" autocomplete=\"off\">
      </label>
      <label>Quick model <span class=\"hint\" id=\"quick-model-hint\"></span>
        <input type=\"text\" name=\"quick_model\" id=\"quick_model\" value=\"qwen2.5:14b\"
               list=\"ollama-models\" autocomplete=\"off\">
      </label>
    </div>
    <datalist id=\"ollama-models\"></datalist>

    <label class=\"full\">Tickers <span class=\"hint\">(space, comma, or newline separated)</span>
      <textarea name=\"tickers\" id=\"tickers\" rows=\"2\" placeholder=\"NVDA AAPL MSFT\"></textarea>
    </label>

    <label class=\"full\" id=\"csv-row\">Positions CSV <span class=\"hint\">(portfolio mode only — max 5 MB)</span>
      <input type=\"file\" name=\"csv\" id=\"csv\" accept=\".csv\">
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
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body {
  font: 14px/1.45 -apple-system, BlinkMacSystemFont, "SF Pro Text",
        Segoe UI, Roboto, Helvetica, Arial, sans-serif;
  background: var(--bg);
  color: var(--ink);
  min-height: 100vh;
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
textarea { resize: vertical; font-family: ui-monospace, Menlo, Consolas, monospace; }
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
  font-family: ui-monospace, Menlo, Consolas, monospace;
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
footer {
  text-align: center;
  color: var(--muted);
  padding: 24px 0 32px;
  font-size: 12px;
}
"""


APP_JS = """const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function setMode(mode) {
  const csvRow = $('#csv-row');
  csvRow.style.display = mode === 'portfolio' ? '' : 'none';
}
$('#mode').addEventListener('change', (e) => setMode(e.target.value));
setMode($('#mode').value);

$('#runForm').addEventListener('submit', async (ev) => {
  ev.preventDefault();
  const errBox = $('#submit-error');
  errBox.hidden = true; errBox.textContent = '';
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
      refreshJobs();
    }
  } catch (e) {
    errBox.textContent = String(e);
    errBox.hidden = false;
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
  const models = (j.deep_model || j.quick_model)
    ? `<br>deep=${escapeHTML(j.deep_model || '?')} · quick=${escapeHTML(j.quick_model || '?')}`
    : '';
  return `<div class="job" data-job-id="${escapeHTML(j.id)}">
    <header>
      <span class="badge ${j.status}">${j.status}</span>
      <h3>${j.mode} · ${escapeHTML(tickers)}</h3>
      ${cancelBtn}
    </header>
    <div class="meta">
      <code>${escapeHTML(j.command)}</code>${models}<br>
      created ${j.created_at} · started ${j.started_at || '—'} · ended ${j.ended_at || '—'}
      ${j.returncode != null ? '· rc=' + j.returncode : ''}
    </div>
    <pre class="mono">${escapeHTML(tail || '(no output yet)')}</pre>
  </div>`;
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
  const btn = ev.target.closest && ev.target.closest('.cancel-btn');
  if (!btn) return;
  ev.preventDefault();
  cancelJob(btn.getAttribute('data-job-id'));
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
    return `<tr>
      <td>${escapeHTML(rpt.rel)}</td>
      <td>${rpt.ext}</td>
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

async function fetchOllamaModels() {
  const dl = $('#ollama-models');
  const deepHint = $('#deep-model-hint');
  const quickHint = $('#quick-model-hint');
  const setHint = (msg) => {
    if (deepHint) deepHint.textContent = msg;
    if (quickHint) quickHint.textContent = msg;
  };
  setHint('(loading…)');
  try {
    const r = await fetch('/api/ollama/models');
    const data = await r.json();
    if (!data.ok || !Array.isArray(data.models) || !data.models.length) {
      dl.innerHTML = '';
      setHint(data.error ? '(Ollama: ' + data.error + ' — type a model name)'
                         : '(Ollama unreachable — type a model name)');
      return;
    }
    dl.innerHTML = data.models.map(m =>
      `<option value="${escapeHTML(m.name)}"></option>`
    ).join('');
    setHint('(' + data.models.length + ' local models)');
  } catch (e) {
    dl.innerHTML = '';
    setHint('(Ollama unreachable — type a model name)');
  }
}

window._defaultDate = $('#trade_date').value;
fetchOllamaModels();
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


MARKDOWN_VIEWER = """<!doctype html>
<html><head><meta charset=\"utf-8\">
<title>__TITLE__ — TradingAgents</title>
<link rel=\"stylesheet\" href=\"/static/style.css\">
<style>
.viewer { max-width: 920px; margin: 24px auto; padding: 24px;
  background: var(--panel); border: 1px solid var(--border); border-radius: 10px; }
.viewer h1, .viewer h2, .viewer h3 { color: var(--ink); }
.viewer code { background: var(--panel-2); padding: 1px 4px; border-radius: 4px; }
.viewer pre { background: var(--panel-2); padding: 10px; border-radius: 6px; overflow: auto; }
.viewer table { border-collapse: collapse; }
.viewer th, .viewer td { border: 1px solid var(--border); padding: 4px 8px; }
.toolbar { max-width: 920px; margin: 12px auto 0; padding: 0 24px; color: var(--muted); }
.toolbar a { color: var(--accent); }
</style></head><body>
<div class=\"toolbar\"><a href=\"/\">← back</a> · <a href=\"/reports/raw/__REL__\">raw</a></div>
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
    default_trade_date: str = "2026-05-01"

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

    # ---- routing ----
    def do_GET(self) -> None:  # noqa: N802
        if not self._peer_is_local():
            self._send_text(HTTPStatus.FORBIDDEN, "loopback only")
            return
        url = urlparse(self.path)
        path = url.path

        if path == "/" or path == "/index.html":
            html_body = INDEX_HTML.replace("__DEFAULT_DATE__",
                                           html.escape(self.default_trade_date))
            self._send_text(HTTPStatus.OK, html_body, "text/html")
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
            jid = path[len("/api/jobs/"):].strip("/")
            j = get_job(jid)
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
        if path.startswith("/reports/view/"):
            rel = unquote(path[len("/reports/view/"):])
            try:
                p = safe_report_path(rel)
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
                p = safe_report_path(rel)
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
    mode = validate_choice(_get(form, "mode", default="single"),
                           _ALLOWED_MODES, "mode")
    depth = validate_choice(_get(form, "depth", default="lite"),
                            _ALLOWED_DEPTHS, "depth")
    provider = validate_choice(_get(form, "provider", default="ollama"),
                               _ALLOWED_PROVIDERS, "provider")
    trade_date = validate_trade_date(_get(form, "trade_date", default="2026-05-01"))
    deep_model = validate_model(_get(form, "deep_model", default="qwen2.5:14b"),
                                "deep-model")
    quick_model = validate_model(_get(form, "quick_model", default="qwen2.5:14b"),
                                 "quick-model")
    dry_run = _truthy(_get(form, "dry_run", default=""))
    raw_tickers = _get(form, "tickers", default="")
    tickers = parse_tickers(raw_tickers) if raw_tickers else []

    csv_path: Path | None = None
    if mode == "portfolio":
        csv_field = form.get("csv")
        if not (isinstance(csv_field, tuple) and csv_field[1]):
            raise ValueError("portfolio mode requires a CSV upload")
        original_name, payload = csv_field
        if len(payload) > MAX_UPLOAD_BYTES:
            raise ValueError("uploaded CSV exceeds 5 MB limit")
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        safe_name = safe_upload_filename(original_name)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        csv_path = UPLOADS_DIR / f"{stamp}_{safe_name}"
        csv_path.write_bytes(payload)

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


def make_server(host: str, port: int, default_trade_date: str) -> ThreadingHTTPServer:
    if host not in LOOPBACK_HOSTS:
        raise ValueError(
            f"refusing to bind {host!r} — web_app is loopback-only by design"
        )

    class BoundHandler(_Handler):
        pass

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
    p.add_argument("--default-trade-date", default="2026-05-01",
                   help="Pre-fill the trade-date field. Default: 2026-05-01.")
    args = p.parse_args(argv)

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
