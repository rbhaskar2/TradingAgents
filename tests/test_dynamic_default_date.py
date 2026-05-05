"""Tests for dynamic default trade-date resolution.

Covers:
  * web_app.today_iso() returns YYYY-MM-DD and matches date.today().
  * web_app.make_server(default_trade_date=None) renders today's date
    into the form on each GET (re-resolved per request, not frozen).
  * web_app.make_server with an explicit pinned date renders that date.
  * web_app.build_job_from_form with no trade_date falls back to today.
  * scaffold/run_one_go.py main() resolves --trade-date / --default-
    -trade-date to today's local date when omitted.
"""

from __future__ import annotations

import re
import sys
import threading
from datetime import date
from pathlib import Path
from urllib.request import urlopen

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = REPO_ROOT / "scaffold"
sys.path.insert(0, str(SCAFFOLD))

import run_one_go  # noqa: E402
import web_app  # noqa: E402


_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@pytest.mark.unit
class TestTodayIso:
    def test_web_app_today_iso_matches_date_today(self):
        assert web_app.today_iso() == date.today().isoformat()
        assert _DATE_RE.match(web_app.today_iso())

    def test_run_one_go_today_iso_matches_date_today(self):
        assert run_one_go.today_iso() == date.today().isoformat()
        assert _DATE_RE.match(run_one_go.today_iso())


@pytest.mark.unit
class TestUiDefaultDateRendering:
    def _serve_and_get(self, default_trade_date):
        srv = web_app.make_server("127.0.0.1", 0, default_trade_date)
        host, port = srv.server_address
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with urlopen(f"http://{host}:{port}/") as resp:
                return resp.read().decode("utf-8")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_unspecified_default_renders_today(self):
        html = self._serve_and_get(None)
        today = date.today().isoformat()
        # The form pre-fills the trade_date field with today's date.
        assert f'value="{today}"' in html, html[:500]
        # Stale baseline must not leak through.
        assert "2026-05-01" not in html

    def test_explicit_default_renders_that_value(self):
        html = self._serve_and_get("2024-12-31")
        assert 'value="2024-12-31"' in html

    def test_default_is_re_resolved_per_request(self, monkeypatch):
        # Simulate the wall clock advancing between two GETs while the
        # server is alive — the second request must reflect the new
        # date, proving we do not freeze it at server-construction.
        seq = iter(["2026-01-15", "2026-01-16"])
        monkeypatch.setattr(web_app, "today_iso", lambda: next(seq))

        srv = web_app.make_server("127.0.0.1", 0, None)
        host, port = srv.server_address
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with urlopen(f"http://{host}:{port}/") as r1:
                page1 = r1.read().decode("utf-8")
            with urlopen(f"http://{host}:{port}/") as r2:
                page2 = r2.read().decode("utf-8")
            assert 'value="2026-01-15"' in page1
            assert 'value="2026-01-16"' in page2
        finally:
            srv.shutdown()
            srv.server_close()


@pytest.mark.unit
class TestBuildJobFromFormDefault:
    def test_missing_trade_date_falls_back_to_today(self, tmp_path, monkeypatch):
        monkeypatch.setattr(web_app, "RUNS_DIR", tmp_path)
        monkeypatch.setattr(web_app, "UPLOADS_DIR", tmp_path)
        # Build the smallest valid form. Because we omit trade_date,
        # build_job_from_form must default to today's local date.
        form = {
            "mode": "single",
            "depth": "lite",
            "provider": "ollama",
            "deep_model": "qwen2.5:14b",
            "quick_model": "qwen2.5:14b",
            "tickers": "NVDA",
        }
        job = web_app.build_job_from_form(form)
        assert "--trade-date" in job.cmd
        idx = job.cmd.index("--trade-date")
        assert job.cmd[idx + 1] == date.today().isoformat()


@pytest.mark.unit
class TestRunOneGoCliDefault:
    def test_cli_run_subcommand_resolves_today(self, monkeypatch):
        # Stub out the actual handler so we only inspect the resolved args.
        captured = {}

        def fake_single(args):
            captured["trade_date"] = args.trade_date
            return 0

        monkeypatch.setattr(run_one_go, "cmd_single", fake_single)
        # Also stub today_iso so the assertion is deterministic.
        monkeypatch.setattr(run_one_go, "today_iso", lambda: "2030-07-04")

        rc = run_one_go.main(["single", "NVDA"])
        assert rc == 0
        assert captured["trade_date"] == "2030-07-04"

    def test_cli_ui_subcommand_resolves_today(self, monkeypatch):
        captured = {}

        def fake_ui(args):
            captured["default_trade_date"] = args.default_trade_date
            return 0

        monkeypatch.setattr(run_one_go, "cmd_ui", fake_ui)
        monkeypatch.setattr(run_one_go, "today_iso", lambda: "2031-02-28")

        rc = run_one_go.main(["ui"])
        assert rc == 0
        assert captured["default_trade_date"] == "2031-02-28"

    def test_cli_explicit_trade_date_wins(self, monkeypatch):
        captured = {}

        def fake_single(args):
            captured["trade_date"] = args.trade_date
            return 0

        monkeypatch.setattr(run_one_go, "cmd_single", fake_single)
        monkeypatch.setattr(run_one_go, "today_iso", lambda: "2999-01-01")

        rc = run_one_go.main(["single", "NVDA", "--trade-date", "2026-04-15"])
        assert rc == 0
        assert captured["trade_date"] == "2026-04-15"


@pytest.mark.unit
class TestMakefileDefault:
    """The Makefile uses `$(shell date +%Y-%m-%d)` for TRADE_DATE.

    A plain regex is fine — we only need to catch the regression where
    someone resets TRADE_DATE back to a static literal date.
    """

    def test_makefile_trade_date_is_dynamic(self):
        mk = (REPO_ROOT / "Makefile").read_text()
        m = re.search(r"^TRADE_DATE\s*\?=\s*(.+)$", mk, flags=re.MULTILINE)
        assert m, "TRADE_DATE assignment missing from Makefile"
        rhs = m.group(1).strip()
        assert "$(shell date" in rhs, (
            f"Expected dynamic TRADE_DATE default, got literal {rhs!r}"
        )
        # Belt-and-braces: stale baseline must not creep back.
        assert "2026-05-01" not in rhs
