"""HTTP-level tests for the library page in ``scaffold/web_app.py``.

Exercises the new /library page, /api/library/reports, /api/library/keep,
/api/library/delete, /api/library/clean, and /api/library/export.xlsx
endpoints. Same style as ``test_scaffold_web_app.py``: the BaseHTTPRequestHandler
is invoked through a fake socket so we run against the real routing
without binding a port.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = REPO_ROOT / "scaffold"
sys.path.insert(0, str(SCAFFOLD))

import report_library as rl  # noqa: E402
import web_app  # noqa: E402


# ---------------------------------------------------------------------------
# Test scaffolding — call _Handler with a fake request without binding.
# ---------------------------------------------------------------------------


class _FakeRequest:
    """Minimal stand-in for socket.makefile() inputs."""

    def __init__(self, body: bytes = b""):
        self._buf = body

    def makefile(self, mode: str, *args: Any, **kwargs: Any):  # noqa: A003
        if "r" in mode and "b" in mode:
            return io.BytesIO(self._buf)
        if "w" in mode and "b" in mode:
            return io.BytesIO()
        return io.BytesIO(self._buf)


def _invoke(method: str, path: str, *, body: bytes = b"",
            content_type: str = "", runs_dir: Path | None = None,
            uploads_dir: Path | None = None) -> tuple[int, bytes, dict]:
    """Drive web_app._Handler directly. Returns (status, body, headers)."""
    request_line = f"{method} {path} HTTP/1.1\r\n"
    headers = "Host: 127.0.0.1\r\n"
    if body:
        headers += f"Content-Length: {len(body)}\r\n"
    if content_type:
        headers += f"Content-Type: {content_type}\r\n"
    raw = (request_line + headers + "\r\n").encode("utf-8") + body

    if runs_dir is not None:
        web_app.RUNS_DIR = runs_dir
    if uploads_dir is not None:
        web_app.UPLOADS_DIR = uploads_dir

    captured: dict = {}
    out_buf = io.BytesIO()

    class _Handler(web_app._Handler):
        bound_default_trade_date = "2026-04-15"
        default_trade_date = "2026-04-15"

        # Skip the loopback check (we're not in a real socket).
        def _peer_is_local(self) -> bool:
            return True

        def setup(self) -> None:
            self.rfile = io.BytesIO(raw)
            self.wfile = out_buf
            self.connection = None
            self.request = self.rfile

        def finish(self) -> None:
            return

        def address_string(self) -> str:  # noqa: A003
            return "127.0.0.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
            captured.setdefault("logs", []).append(fmt % args)

    # Construct the handler — BaseHTTPRequestHandler.__init__ runs the
    # request automatically, so the response is fully written by the time
    # we get control back.
    _Handler(request=None, client_address=("127.0.0.1", 0), server=None)

    raw_resp = out_buf.getvalue()
    head, _, body_out = raw_resp.partition(b"\r\n\r\n")
    head_lines = head.split(b"\r\n")
    status_line = head_lines[0].decode("latin-1")
    parts = status_line.split(" ", 2)
    status = int(parts[1]) if len(parts) >= 2 else 0
    resp_headers: dict[str, str] = {}
    for line in head_lines[1:]:
        if b": " in line:
            k, v = line.decode("latin-1").split(": ", 1)
            resp_headers[k] = v
    return status, body_out, resp_headers


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tree(tmp_path: Path):
    runs = tmp_path / "runs"
    uploads = tmp_path / "uploads"
    runs.mkdir()
    uploads.mkdir()
    payload = {
        "ticker": "NVDA",
        "trade_date": "2026-04-15",
        "provider": "ollama",
        "deep_think_llm": "qwen2.5:14b",
        "quick_think_llm": "qwen2.5:14b",
        "trading_decision": {
            "signal": "BUY", "status": "fresh", "confidence": 70.0,
            "rationale": ["a"], "catalyst_summary": ["b"],
            "risk_flags": ["c"],
        },
    }
    (runs / "NVDA_2026-04-15_20260415120000.json").write_text(
        json.dumps(payload), encoding="utf-8")
    (runs / "NVDA_2026-04-15_20260415120000.md").write_text(
        "# NVDA\n", encoding="utf-8")
    # An upload to clean.
    (uploads / "user.csv").write_text("Symbol\nNVDA\n", encoding="utf-8")
    return runs, uploads


# ---------------------------------------------------------------------------
# Page + JS assets
# ---------------------------------------------------------------------------


def test_library_page_served(tree, monkeypatch):
    status, body, _ = _invoke("GET", "/library", runs_dir=tree[0])
    assert status == 200
    assert b"report library" in body.lower() or b"Library" in body
    assert b"library.js" in body


def test_library_js_served(tree, monkeypatch):
    status, body, h = _invoke("GET", "/static/library.js", runs_dir=tree[0])
    assert status == 200
    assert h.get("Content-Type", "").startswith("application/javascript")
    assert b"loadLibrary" in body


# ---------------------------------------------------------------------------
# /api/library/reports
# ---------------------------------------------------------------------------


def test_api_reports_lists_runs(tree):
    status, body, _ = _invoke("GET", "/api/library/reports", runs_dir=tree[0])
    assert status == 200
    payload = json.loads(body)
    assert payload["kept_count"] == 0
    assert len(payload["reports"]) == 1
    rec = payload["reports"][0]
    assert rec["ticker"] == "NVDA"
    assert rec["signal"] == "BUY"


# ---------------------------------------------------------------------------
# /api/library/keep — POST, requires JSON body
# ---------------------------------------------------------------------------


def test_api_keep_marks_run(tree):
    runs = tree[0]
    primary = "NVDA_2026-04-15_20260415120000.json"
    body = json.dumps({"runs": [primary], "kept": True}).encode()
    status, _, _ = _invoke(
        "POST", "/api/library/keep", body=body,
        content_type="application/json", runs_dir=runs,
    )
    assert status == 200
    assert rl.load_keep_state(runs).get(primary) is True


def test_api_keep_rejects_traversal(tree):
    body = json.dumps({"runs": ["../etc/passwd"], "kept": True}).encode()
    status, body_out, _ = _invoke(
        "POST", "/api/library/keep", body=body,
        content_type="application/json", runs_dir=tree[0],
    )
    assert status == 400
    assert b"path" in body_out.lower() or b"invalid" in body_out.lower()


# ---------------------------------------------------------------------------
# /api/library/delete — requires confirm
# ---------------------------------------------------------------------------


def test_api_delete_requires_confirm(tree):
    body = json.dumps({"runs": ["NVDA_2026-04-15_20260415120000.json"]}).encode()
    status, body_out, _ = _invoke(
        "POST", "/api/library/delete", body=body,
        content_type="application/json", runs_dir=tree[0],
    )
    assert status == 400
    assert b"confirm" in body_out.lower()
    # File still exists.
    assert (tree[0] / "NVDA_2026-04-15_20260415120000.json").exists()


def test_api_delete_kept_run_is_skipped(tree):
    runs = tree[0]
    primary = "NVDA_2026-04-15_20260415120000.json"
    rl.mark_kept(runs, [primary], kept=True)
    body = json.dumps({"runs": [primary], "confirm": True}).encode()
    status, body_out, _ = _invoke(
        "POST", "/api/library/delete", body=body,
        content_type="application/json", runs_dir=runs,
    )
    assert status == 200
    data = json.loads(body_out)
    assert data["skipped_kept"] == [primary]
    assert data["deleted"] == []
    # The MD + JSON are still on disk.
    assert (runs / primary).exists()


def test_api_delete_unkept_run(tree):
    runs = tree[0]
    primary = "NVDA_2026-04-15_20260415120000.json"
    body = json.dumps({"runs": [primary], "confirm": True}).encode()
    status, body_out, _ = _invoke(
        "POST", "/api/library/delete", body=body,
        content_type="application/json", runs_dir=runs,
    )
    assert status == 200
    data = json.loads(body_out)
    assert primary in data["deleted"]
    assert not (runs / primary).exists()


# ---------------------------------------------------------------------------
# /api/library/clean
# ---------------------------------------------------------------------------


def test_api_clean_uploads(tree):
    runs, uploads = tree
    body = json.dumps({"scope": "uploads", "confirm": True}).encode()
    status, body_out, _ = _invoke(
        "POST", "/api/library/clean", body=body,
        content_type="application/json", runs_dir=runs, uploads_dir=uploads,
    )
    assert status == 200
    data = json.loads(body_out)
    assert "user.csv" in data["deleted"]
    assert not (uploads / "user.csv").exists()


def test_api_clean_unkept_skips_kept(tree):
    runs = tree[0]
    primary = "NVDA_2026-04-15_20260415120000.json"
    rl.mark_kept(runs, [primary], kept=True)
    body = json.dumps({"scope": "unkept", "confirm": True}).encode()
    status, _, _ = _invoke(
        "POST", "/api/library/clean", body=body,
        content_type="application/json", runs_dir=runs,
    )
    assert status == 200
    # Kept run survived.
    assert (runs / primary).exists()


# ---------------------------------------------------------------------------
# /api/library/export.xlsx
# ---------------------------------------------------------------------------


def test_api_export_xlsx(tree):
    pytest.importorskip("openpyxl")
    runs = tree[0]
    status, body, headers = _invoke(
        "GET", "/api/library/export.xlsx", runs_dir=runs,
    )
    assert status == 200
    assert headers.get("Content-Type", "").startswith(
        "application/vnd.openxmlformats-officedocument."
    )
    assert body[:4] == b"PK\x03\x04"   # zip / xlsx magic
    # Open it with openpyxl to make sure the structure is sane.
    import openpyxl
    wb = openpyxl.load_workbook(io.BytesIO(body), read_only=True)
    assert "Summary" in wb.sheetnames
