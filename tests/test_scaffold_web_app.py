"""Mocked unit tests for ``scaffold/web_app.py``.

No network, no real LLM calls, no real subprocess. Job execution is
exercised via a fake ``runner`` injected into ``run_job``.
"""

from __future__ import annotations

import io
import json
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlencode

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = REPO_ROOT / "scaffold"
sys.path.insert(0, str(SCAFFOLD))

import web_app  # noqa: E402


# ---------------------------------------------------------------------------
# Ticker validation
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestTickerValidation:
    def test_accepts_common_formats(self):
        for t in ("AAPL", "BRK-B", "BRK.A", "0700.HK", "7203.T", "^GSPC"):
            assert web_app.validate_ticker(t) == t

    def test_uppercases_normalized(self):
        assert web_app.validate_ticker("nvda") == "NVDA"
        # Splitting/trimming is parse_tickers' job; validate_ticker is strict.
        assert web_app.parse_tickers("  msft  ") == ["MSFT"]

    @pytest.mark.parametrize("bad", [
        "", ".", "..", "...", "....", "../etc", "a/b", "a\\b", "/abs",
        "AAPL\x00", "AAPL\n", "AA PL", "a" * 33,
    ])
    def test_rejects_bad_inputs(self, bad):
        with pytest.raises(ValueError):
            web_app.validate_ticker(bad)

    @pytest.mark.parametrize("bad", [None, 123, b"AAPL", []])
    def test_rejects_non_strings(self, bad):
        with pytest.raises(ValueError):
            web_app.validate_ticker(bad)

    def test_parse_tickers_splits_and_dedupes(self):
        out = web_app.parse_tickers("NVDA, aapl\nMSFT;NVDA\tGOOGL")
        assert out == ["NVDA", "AAPL", "MSFT", "GOOGL"]

    def test_parse_tickers_blank_returns_empty_list(self):
        assert web_app.parse_tickers("") == []
        assert web_app.parse_tickers("   \n\t  ") == []

    def test_parse_tickers_propagates_validation_error(self):
        with pytest.raises(ValueError):
            web_app.parse_tickers("NVDA, ../etc")


# ---------------------------------------------------------------------------
# Trade date / choice / model validation
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestOtherValidators:
    def test_trade_date_ok(self):
        assert web_app.validate_trade_date("2026-05-01") == "2026-05-01"

    @pytest.mark.parametrize("bad", ["", "2026/05/01", "2026-13-40", "tomorrow"])
    def test_trade_date_rejects_bad(self, bad):
        with pytest.raises(ValueError):
            web_app.validate_trade_date(bad)

    def test_validate_choice_ok(self):
        assert web_app.validate_choice("lite", web_app._ALLOWED_DEPTHS, "depth") == "lite"

    def test_validate_choice_bad(self):
        with pytest.raises(ValueError):
            web_app.validate_choice("ultra", web_app._ALLOWED_DEPTHS, "depth")

    def test_validate_model_ok(self):
        assert web_app.validate_model("qwen2.5:14b", "deep-model") == "qwen2.5:14b"

    def test_validate_model_rejects_shell_meta(self):
        for bad in ["foo;rm -rf /", "foo bar", "$(whoami)", "", "x" * 200]:
            with pytest.raises(ValueError):
                web_app.validate_model(bad, "deep-model")


# ---------------------------------------------------------------------------
# Upload safety
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestUploadSafety:
    def test_safe_filename_normal(self):
        assert web_app.safe_upload_filename("positions.csv") == "positions.csv"
        assert web_app.safe_upload_filename("My Holdings 2025.csv") == \
            "My_Holdings_2025.csv"

    def test_safe_filename_strips_directory_traversal(self):
        out = web_app.safe_upload_filename("../../../etc/passwd.csv")
        assert "/" not in out and ".." not in out
        assert out.endswith(".csv")

    def test_safe_filename_strips_backslash_traversal(self):
        out = web_app.safe_upload_filename("..\\..\\windows\\system.csv")
        assert "\\" not in out and ".." not in out

    def test_safe_filename_rejects_non_csv(self):
        with pytest.raises(ValueError):
            web_app.safe_upload_filename("malicious.exe")

    def test_safe_filename_rejects_empty(self):
        with pytest.raises(ValueError):
            web_app.safe_upload_filename("")

    def test_safe_filename_caps_length(self):
        long_name = ("a" * 200) + ".csv"
        out = web_app.safe_upload_filename(long_name)
        # 64-char stem + ".csv"
        assert len(out) <= 68 and out.endswith(".csv")


# ---------------------------------------------------------------------------
# Command construction
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestBuildCommand:
    def _base_form(self, **overrides):
        form = {
            "mode": "single",
            "depth": "lite",
            "provider": "ollama",
            "trade_date": "2026-05-01",
            "deep_model": "qwen2.5:14b",
            "quick_model": "qwen2.5:14b",
            "dry_run": False,
            "tickers": ["NVDA"],
        }
        form.update(overrides)
        return form

    def test_single_mode(self, tmp_path):
        cmd = web_app.build_command(self._base_form(), csv_path=None,
                                    output_dir=tmp_path)
        # First two args are interpreter + run_one_go.py
        assert cmd[1].endswith("run_one_go.py")
        assert "single" in cmd
        assert "NVDA" in cmd
        assert "--trade-date" in cmd and "2026-05-01" in cmd
        assert "--depth" in cmd and "lite" in cmd
        assert "--provider" in cmd and "ollama" in cmd

    def test_single_mode_requires_exactly_one_ticker(self, tmp_path):
        with pytest.raises(ValueError):
            web_app.build_command(
                self._base_form(tickers=["AAPL", "MSFT"]),
                csv_path=None, output_dir=tmp_path,
            )

    def test_multi_mode(self, tmp_path):
        cmd = web_app.build_command(
            self._base_form(mode="multi", tickers=["NVDA", "AAPL", "MSFT"]),
            csv_path=None, output_dir=tmp_path,
        )
        assert "multi" in cmd
        idx = cmd.index("multi")
        # tickers follow the subcommand and must all be there
        assert cmd[idx + 1:idx + 4] == ["NVDA", "AAPL", "MSFT"]

    def test_multi_mode_requires_at_least_one_ticker(self, tmp_path):
        with pytest.raises(ValueError):
            web_app.build_command(
                self._base_form(mode="multi", tickers=[]),
                csv_path=None, output_dir=tmp_path,
            )

    def test_retirement_mode_no_tickers(self, tmp_path):
        cmd = web_app.build_command(
            self._base_form(mode="retirement", tickers=[]),
            csv_path=None, output_dir=tmp_path,
        )
        assert "retirement" in cmd
        assert "--tickers" not in cmd

    def test_retirement_mode_with_override(self, tmp_path):
        cmd = web_app.build_command(
            self._base_form(mode="retirement", tickers=["VTI", "BND"]),
            csv_path=None, output_dir=tmp_path,
        )
        assert "retirement" in cmd
        assert "--tickers" in cmd
        idx = cmd.index("--tickers")
        assert cmd[idx + 1:idx + 3] == ["VTI", "BND"]

    def test_portfolio_requires_csv(self, tmp_path):
        with pytest.raises(ValueError):
            web_app.build_command(
                self._base_form(mode="portfolio"),
                csv_path=None, output_dir=tmp_path,
            )

    def test_portfolio_rejects_csv_outside_uploads_dir(self, tmp_path):
        bogus = tmp_path / "outside.csv"
        bogus.write_text("a,b\n")
        with pytest.raises(ValueError):
            web_app.build_command(
                self._base_form(mode="portfolio"),
                csv_path=bogus, output_dir=tmp_path,
            )

    def test_portfolio_accepts_csv_inside_uploads_dir(self, tmp_path, monkeypatch):
        monkeypatch.setattr(web_app, "UPLOADS_DIR", tmp_path)
        good = tmp_path / "ok.csv"
        good.write_text("a,b\n")
        cmd = web_app.build_command(
            self._base_form(mode="portfolio"),
            csv_path=good, output_dir=tmp_path,
        )
        assert "portfolio" in cmd
        assert "--csv" in cmd
        assert str(good.resolve()) in cmd

    def test_dry_run_flag_passed_through(self, tmp_path):
        cmd = web_app.build_command(
            self._base_form(dry_run=True),
            csv_path=None, output_dir=tmp_path,
        )
        assert "--dry-run" in cmd

    def test_invalid_mode_rejected(self, tmp_path):
        with pytest.raises(ValueError):
            web_app.build_command(
                self._base_form(mode="bogus"),
                csv_path=None, output_dir=tmp_path,
            )


# ---------------------------------------------------------------------------
# Job lifecycle / status
# ---------------------------------------------------------------------------


class _FakeProc:
    def __init__(self, lines, returncode=0):
        self._lines = list(lines)
        self.returncode = returncode
        self.stdout = io.StringIO("".join(self._lines))

    def wait(self):
        return self.returncode


def _fake_runner_factory(lines, rc):
    def runner(cmd, **kwargs):  # noqa: ARG001
        return _FakeProc(lines, rc)
    return runner


@pytest.mark.unit
class TestJobLifecycle:
    def test_run_job_succeeded(self, tmp_path, monkeypatch):
        monkeypatch.setattr(web_app, "SCAFFOLD", tmp_path)
        job = web_app.Job(
            cmd=["echo", "hi"], mode="single",
            tickers=["NVDA"], output_dir=tmp_path, csv_path=None,
        )
        # rebind log path under the temp dir
        log_dir = tmp_path / "runs" / "_web_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        job.log_path = log_dir / f"job_{job.id}.log"

        runner = _fake_runner_factory(["line1\n", "line2\n"], 0)
        web_app.run_job(job, runner=runner)
        assert job.status == "succeeded"
        assert job.returncode == 0
        assert job.started_at is not None
        assert job.ended_at is not None
        assert job.log_tail() == ["line1", "line2"]
        assert job.log_path.exists()
        assert "line1" in job.log_path.read_text()

    def test_run_job_failed_returncode(self, tmp_path):
        job = web_app.Job(
            cmd=["false"], mode="single",
            tickers=["NVDA"], output_dir=tmp_path, csv_path=None,
        )
        log_dir = tmp_path / "runs" / "_web_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        job.log_path = log_dir / f"job_{job.id}.log"

        runner = _fake_runner_factory(["boom\n"], 7)
        web_app.run_job(job, runner=runner)
        assert job.status == "failed"
        assert job.returncode == 7

    def test_to_dict_shape(self, tmp_path):
        job = web_app.Job(
            cmd=["python", "scaffold/run_one_go.py", "single", "NVDA"],
            mode="single", tickers=["NVDA"],
            output_dir=tmp_path, csv_path=None,
        )
        d = job.to_dict()
        for key in ("id", "mode", "tickers", "status",
                    "created_at", "started_at", "ended_at",
                    "returncode", "command", "log_tail"):
            assert key in d
        assert d["status"] == "queued"
        assert "single" in d["command"]
        assert "NVDA" in d["command"]


# ---------------------------------------------------------------------------
# Reports listing / safe path
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestReports:
    def test_list_reports_empty(self, tmp_path):
        assert web_app.list_reports(tmp_path) == []

    def test_list_reports_filters_extensions(self, tmp_path):
        (tmp_path / "a.md").write_text("# A")
        (tmp_path / "b.json").write_text("{}")
        (tmp_path / "c.txt").write_text("not included")
        nested = tmp_path / "nested"
        nested.mkdir()
        (nested / "d.docx").write_bytes(b"PK\x03\x04")
        names = {r["name"] for r in web_app.list_reports(tmp_path)}
        assert names == {"a.md", "b.json", "d.docx"}

    def test_list_reports_skips_web_logs(self, tmp_path):
        wl = tmp_path / "_web_logs"
        wl.mkdir()
        (wl / "x.json").write_text("{}")
        (tmp_path / "shown.md").write_text("# hi")
        names = {r["name"] for r in web_app.list_reports(tmp_path)}
        assert names == {"shown.md"}

    def test_safe_report_path_ok(self, tmp_path):
        f = tmp_path / "ok.md"
        f.write_text("# hi")
        out = web_app.safe_report_path("ok.md", runs_dir=tmp_path)
        assert out == f.resolve()

    def test_safe_report_path_rejects_traversal(self, tmp_path):
        with pytest.raises(ValueError):
            web_app.safe_report_path("../../etc/passwd", runs_dir=tmp_path)

    def test_safe_report_path_rejects_absolute(self, tmp_path):
        with pytest.raises(ValueError):
            web_app.safe_report_path("/etc/passwd", runs_dir=tmp_path)

    def test_safe_report_path_rejects_disallowed_ext(self, tmp_path):
        f = tmp_path / "weird.txt"
        f.write_text("nope")
        with pytest.raises(ValueError):
            web_app.safe_report_path("weird.txt", runs_dir=tmp_path)


# ---------------------------------------------------------------------------
# Multipart parsing
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestMultipart:
    def test_parse_text_field(self):
        boundary = "----X"
        body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="mode"\r\n\r\n'
            "single\r\n"
            f"--{boundary}--\r\n"
        ).encode()
        out = web_app.parse_multipart(
            f'multipart/form-data; boundary={boundary}', body)
        assert out["mode"] == "single"

    def test_parse_file_field(self):
        boundary = "----X"
        body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="csv"; filename="positions.csv"\r\n'
            "Content-Type: text/csv\r\n\r\n"
            "Symbol,Quantity\nAAPL,100\n\r\n"
            f"--{boundary}--\r\n"
        ).encode()
        out = web_app.parse_multipart(
            f'multipart/form-data; boundary={boundary}', body)
        name, payload = out["csv"]
        assert name == "positions.csv"
        assert payload.startswith(b"Symbol,Quantity")


# ---------------------------------------------------------------------------
# build_job_from_form (end-to-end form -> Job, no subprocess)
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestBuildJobFromForm:
    def test_multi_mode_form(self, tmp_path, monkeypatch):
        monkeypatch.setattr(web_app, "RUNS_DIR", tmp_path / "runs")
        form = {
            "mode": "multi",
            "depth": "lite",
            "provider": "ollama",
            "trade_date": "2026-05-01",
            "deep_model": "qwen2.5:14b",
            "quick_model": "qwen2.5:14b",
            "tickers": "NVDA,AAPL",
            "dry_run": "1",
        }
        job = web_app.build_job_from_form(form)
        assert job.mode == "multi"
        assert job.tickers == ["NVDA", "AAPL"]
        assert "--dry-run" in job.cmd
        assert job.status == "queued"

    def test_portfolio_mode_writes_csv_into_uploads(self, tmp_path, monkeypatch):
        uploads = tmp_path / "uploads"
        runs = tmp_path / "runs"
        monkeypatch.setattr(web_app, "UPLOADS_DIR", uploads)
        monkeypatch.setattr(web_app, "RUNS_DIR", runs)
        csv_payload = b"Symbol,Quantity\nAAPL,100\n"
        form = {
            "mode": "portfolio",
            "depth": "lite",
            "provider": "ollama",
            "trade_date": "2026-05-01",
            "deep_model": "qwen2.5:14b",
            "quick_model": "qwen2.5:14b",
            "tickers": "",
            "dry_run": "",
            "csv": ("../../sneaky.csv", csv_payload),
        }
        job = web_app.build_job_from_form(form)
        # csv was written into uploads dir, sanitized name
        assert job.csv_path is not None
        assert job.csv_path.parent.resolve() == uploads.resolve()
        assert job.csv_path.read_bytes() == csv_payload
        assert "/" not in job.csv_path.name and ".." not in job.csv_path.name

    def test_invalid_ticker_rejected(self, tmp_path, monkeypatch):
        monkeypatch.setattr(web_app, "RUNS_DIR", tmp_path)
        form = {
            "mode": "multi",
            "depth": "lite",
            "provider": "ollama",
            "trade_date": "2026-05-01",
            "deep_model": "qwen2.5:14b",
            "quick_model": "qwen2.5:14b",
            "tickers": "../etc/passwd",
        }
        with pytest.raises(ValueError):
            web_app.build_job_from_form(form)


# ---------------------------------------------------------------------------
# Server bind safety
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestServerBind:
    def test_refuses_non_loopback_bind(self):
        with pytest.raises(ValueError):
            web_app.make_server("0.0.0.0", 12345, "2026-05-01")

    def test_accepts_loopback_bind(self):
        srv = web_app.make_server("127.0.0.1", 0, "2026-05-01")
        try:
            host, port = srv.server_address[:2]
            assert host == "127.0.0.1"
            assert port > 0
        finally:
            srv.server_close()


# ---------------------------------------------------------------------------
# End-to-end HTTP smoke test (real loopback server, fake job runner)
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestHttpSmoke:
    def test_index_and_static_and_jobs_post(self, tmp_path, monkeypatch):
        # Sandbox state
        monkeypatch.setattr(web_app, "RUNS_DIR", tmp_path / "runs")
        monkeypatch.setattr(web_app, "UPLOADS_DIR", tmp_path / "uploads")
        web_app.RUNS_DIR.mkdir(parents=True, exist_ok=True)
        web_app.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        # Don't actually launch real subprocesses on submit
        monkeypatch.setattr(web_app, "submit_job", web_app.register_job)

        srv = web_app.make_server("127.0.0.1", 0, "2026-05-01")
        host, port = srv.server_address[:2]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            from urllib.request import urlopen, Request
            base = f"http://{host}:{port}"

            with urlopen(base + "/") as resp:
                html_bytes = resp.read()
            assert b"TradingAgents" in html_bytes
            assert b"2026-05-01" in html_bytes

            with urlopen(base + "/static/style.css") as resp:
                assert b"--accent" in resp.read()

            with urlopen(base + "/static/app.js") as resp:
                assert b"refreshJobs" in resp.read()

            with urlopen(base + "/healthz") as resp:
                assert json.loads(resp.read()) == {"ok": True}

            with urlopen(base + "/api/jobs") as resp:
                assert json.loads(resp.read()) == {"jobs": []}

            payload = urlencode({
                "mode": "multi",
                "depth": "lite",
                "provider": "ollama",
                "trade_date": "2026-05-01",
                "deep_model": "qwen2.5:14b",
                "quick_model": "qwen2.5:14b",
                "tickers": "NVDA AAPL",
            }).encode()
            req = Request(
                base + "/api/jobs",
                data=payload,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                method="POST",
            )
            with urlopen(req) as resp:
                body = json.loads(resp.read())
            assert "job_id" in body and body["status"] == "queued"

            with urlopen(base + "/api/jobs") as resp:
                listed = json.loads(resp.read())
            assert len(listed["jobs"]) == 1
            assert listed["jobs"][0]["mode"] == "multi"
            assert listed["jobs"][0]["tickers"] == ["NVDA", "AAPL"]
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5)

    def test_post_rejects_invalid_ticker(self, tmp_path, monkeypatch):
        monkeypatch.setattr(web_app, "RUNS_DIR", tmp_path / "runs")
        monkeypatch.setattr(web_app, "UPLOADS_DIR", tmp_path / "uploads")
        web_app.RUNS_DIR.mkdir(parents=True, exist_ok=True)
        web_app.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(web_app, "submit_job", web_app.register_job)

        srv = web_app.make_server("127.0.0.1", 0, "2026-05-01")
        host, port = srv.server_address[:2]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            from urllib.request import urlopen, Request
            from urllib.error import HTTPError
            payload = urlencode({
                "mode": "multi",
                "depth": "lite",
                "provider": "ollama",
                "trade_date": "2026-05-01",
                "deep_model": "qwen2.5:14b",
                "quick_model": "qwen2.5:14b",
                "tickers": "../etc/passwd",
            }).encode()
            req = Request(
                f"http://{host}:{port}/api/jobs", data=payload,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                method="POST",
            )
            try:
                urlopen(req)
                pytest.fail("expected HTTP error")
            except HTTPError as exc:
                assert exc.code == 400
                err = json.loads(exc.read())
                assert "invalid ticker" in err["error"]
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5)


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestMarkdown:
    def test_basic_headers_and_inline(self):
        html = web_app.render_markdown(
            "# Title\n\nSome **bold** and `code` and *em*.\n")
        assert "<h1>Title</h1>" in html
        assert "<strong>bold</strong>" in html
        assert "<code>code</code>" in html
        assert "<em>em</em>" in html

    def test_unordered_list(self):
        html = web_app.render_markdown("- one\n- two\n- three\n")
        assert html.count("<li>") == 3
        assert "<ul>" in html and "</ul>" in html

    def test_code_block(self):
        html = web_app.render_markdown("```\nfoo()\n```\n")
        assert "<pre><code>" in html and "foo()" in html

    def test_escapes_html_in_paragraphs(self):
        html = web_app.render_markdown("a <script>x</script>\n")
        assert "<script>" not in html
        assert "&lt;script&gt;" in html


# ---------------------------------------------------------------------------
# Preflight wrapper (mocked subprocess)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Job cancellation
# ---------------------------------------------------------------------------


class _CancellableFakeProc:
    """Fake subprocess.Popen that blocks on stdout until terminate()."""

    def __init__(self):
        self.pid = 99999  # not used (we patch _terminate_proc)
        self._terminate_event = threading.Event()
        self._exit_event = threading.Event()
        self._returncode: int | None = None
        self.terminated = False

        outer = self

        class _Stdout:
            def __iter__(self):
                # Yield one line, then block for terminate, then EOF.
                yield "started\n"
                outer._terminate_event.wait(timeout=5.0)

            def __next__(self):  # not used by run_job
                raise StopIteration

        self.stdout = _Stdout()

    def poll(self):
        return self._returncode

    def terminate(self):
        self.terminated = True
        self._returncode = -15
        self._terminate_event.set()
        self._exit_event.set()

    def kill(self):
        self.terminate()

    def wait(self):
        self._exit_event.wait(timeout=5.0)
        return self._returncode if self._returncode is not None else 0


@pytest.mark.unit
class TestJobCancellation:
    def _make_job(self, tmp_path):
        job = web_app.Job(
            cmd=[sys.executable, "-c", "pass"], mode="single",
            tickers=["NVDA"], output_dir=tmp_path, csv_path=None,
            deep_model="qwen2.5:14b", quick_model="qwen2.5:14b",
        )
        log_dir = tmp_path / "runs" / "_web_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        job.log_path = log_dir / f"job_{job.id}.log"
        return job

    def test_cancel_queued_job_marks_cancelled_and_skips_spawn(self, tmp_path):
        job = self._make_job(tmp_path)
        # Cancel before run_job is invoked — the runner must NOT be called.
        result = web_app.cancel_job(job)
        assert result["cancelled"] is True
        assert job.status == "cancelled"
        assert any("queued" in line for line in job.log_tail())

        called: list[bool] = []

        def runner(*a, **kw):
            called.append(True)
            raise AssertionError("runner must not be invoked for cancelled queued job")

        web_app.run_job(job, runner=runner)
        assert called == []
        assert job.status == "cancelled"

    def test_cancel_running_job_terminates_and_flips_status(self, tmp_path, monkeypatch):
        job = self._make_job(tmp_path)

        proc = _CancellableFakeProc()

        def runner(cmd, **kwargs):
            return proc

        # Skip the SIGTERM/SIGKILL path — just call proc.terminate() directly.
        monkeypatch.setattr(web_app, "_terminate_proc",
                            lambda p, **kw: p.terminate())

        # Run the job in a thread so we can cancel mid-flight.
        t = threading.Thread(target=web_app.run_job, args=(job,),
                             kwargs={"runner": runner}, daemon=True)
        t.start()
        # Wait for it to enter "running"
        for _ in range(50):
            if job.status == "running":
                break
            time.sleep(0.02)
        assert job.status == "running"

        result = web_app.cancel_job(job)
        assert result["cancelled"] is True

        t.join(timeout=5.0)
        assert not t.is_alive()
        assert job.status == "cancelled"
        assert proc.terminated is True

    def test_cancel_finished_job_is_idempotent_conflict(self, tmp_path):
        job = self._make_job(tmp_path)
        runner = _fake_runner_factory(["ok\n"], 0)
        web_app.run_job(job, runner=runner)
        assert job.status == "succeeded"

        # First cancel: refused (terminal).
        result = web_app.cancel_job(job)
        assert result["cancelled"] is False
        assert "already" in result["message"]
        assert job.status == "succeeded"

        # Second cancel: same answer (idempotent).
        result2 = web_app.cancel_job(job)
        assert result2["cancelled"] is False
        assert job.status == "succeeded"

    def test_cancel_already_cancelled_is_idempotent(self, tmp_path):
        job = self._make_job(tmp_path)
        web_app.cancel_job(job)  # cancel while queued
        assert job.status == "cancelled"
        # Second cancel returns cancelled:False (terminal) but does not raise.
        result = web_app.cancel_job(job)
        assert result["cancelled"] is False
        assert job.status == "cancelled"

    def test_to_dict_exposes_cancellable_flag(self, tmp_path):
        job = self._make_job(tmp_path)
        d = job.to_dict()
        assert d["cancellable"] is True  # queued
        assert d["cancel_requested"] is False
        assert d["deep_model"] == "qwen2.5:14b"
        assert d["quick_model"] == "qwen2.5:14b"
        web_app.cancel_job(job)
        d2 = job.to_dict()
        assert d2["cancellable"] is False
        assert d2["status"] == "cancelled"


# ---------------------------------------------------------------------------
# Ollama model listing
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestOllamaModels:
    def test_lists_models_from_fake_daemon(self):
        body = json.dumps({"models": [
            {"name": "qwen2.5:14b", "size": 9000000000, "modified_at": "x"},
            {"name": "llama3.1:8b", "size": 5000000000, "modified_at": "y"},
            {"name": "garbage with space", "size": 0},  # filtered by validator
            {"not-a-dict": True},  # skipped
        ]}).encode()
        out = web_app.list_ollama_models(fetcher=lambda u: (200, body))
        assert out["ok"] is True
        names = [m["name"] for m in out["models"]]
        assert "qwen2.5:14b" in names
        assert "llama3.1:8b" in names
        assert "garbage with space" not in names
        # sorted case-insensitively
        assert names == sorted(names, key=str.lower)

    def test_unreachable_returns_ok_false(self):
        def boom(_):
            raise OSError("connection refused")
        out = web_app.list_ollama_models(fetcher=boom)
        assert out["ok"] is False
        assert "unreachable" in (out["error"] or "")
        assert out["models"] == []

    def test_http_non_200(self):
        out = web_app.list_ollama_models(fetcher=lambda u: (503, b""))
        assert out["ok"] is False
        assert "503" in (out["error"] or "")

    def test_bad_json(self):
        out = web_app.list_ollama_models(fetcher=lambda u: (200, b"not json"))
        assert out["ok"] is False
        assert "JSON" in (out["error"] or "")


# ---------------------------------------------------------------------------
# Model name passes through into the constructed argv
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestModelArgs:
    def test_custom_models_appear_in_argv(self, tmp_path):
        cmd = web_app.build_command(
            {
                "mode": "single",
                "depth": "lite",
                "provider": "ollama",
                "trade_date": "2026-05-01",
                "deep_model": "llama3.1:8b",
                "quick_model": "qwen2.5:14b",
                "dry_run": False,
                "tickers": ["NVDA"],
            },
            csv_path=None, output_dir=tmp_path,
        )
        assert "--deep-model" in cmd
        assert cmd[cmd.index("--deep-model") + 1] == "llama3.1:8b"
        assert "--quick-model" in cmd
        assert cmd[cmd.index("--quick-model") + 1] == "qwen2.5:14b"

    @pytest.mark.parametrize("bad", [
        "foo;rm -rf /", "foo bar", "$(whoami)", "`id`", "foo|bar",
        "foo&&bar", "foo\nbar", "x" * 200, "",
    ])
    def test_shell_meta_in_model_rejected(self, bad, tmp_path):
        with pytest.raises(ValueError):
            web_app.build_command(
                {
                    "mode": "single",
                    "depth": "lite",
                    "provider": "ollama",
                    "trade_date": "2026-05-01",
                    "deep_model": bad,
                    "quick_model": "qwen2.5:14b",
                    "dry_run": False,
                    "tickers": ["NVDA"],
                },
                csv_path=None, output_dir=tmp_path,
            )


# ---------------------------------------------------------------------------
# HTTP routes for cancel and ollama models
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestHttpCancelAndOllama:
    def _serve(self, tmp_path, monkeypatch):
        monkeypatch.setattr(web_app, "RUNS_DIR", tmp_path / "runs")
        monkeypatch.setattr(web_app, "UPLOADS_DIR", tmp_path / "uploads")
        web_app.RUNS_DIR.mkdir(parents=True, exist_ok=True)
        web_app.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        # Don't actually launch real subprocesses on submit
        monkeypatch.setattr(web_app, "submit_job", web_app.register_job)
        srv = web_app.make_server("127.0.0.1", 0, "2026-05-01")
        host, port = srv.server_address[:2]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        return srv, thread, host, port

    def test_cancel_queued_job_via_http(self, tmp_path, monkeypatch):
        srv, thread, host, port = self._serve(tmp_path, monkeypatch)
        try:
            from urllib.request import urlopen, Request
            payload = urlencode({
                "mode": "multi",
                "depth": "lite",
                "provider": "ollama",
                "trade_date": "2026-05-01",
                "deep_model": "qwen2.5:14b",
                "quick_model": "qwen2.5:14b",
                "tickers": "NVDA",
            }).encode()
            req = Request(
                f"http://{host}:{port}/api/jobs", data=payload,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                method="POST",
            )
            with urlopen(req) as resp:
                jid = json.loads(resp.read())["job_id"]
            # Cancel
            req2 = Request(
                f"http://{host}:{port}/api/jobs/{jid}/cancel",
                method="POST", data=b"",
            )
            with urlopen(req2) as resp:
                body = json.loads(resp.read())
            assert body["job_id"] == jid
            assert body["cancelled"] is True
            assert body["status"] == "cancelled"
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5)

    def test_cancel_unknown_job_404(self, tmp_path, monkeypatch):
        srv, thread, host, port = self._serve(tmp_path, monkeypatch)
        try:
            from urllib.request import urlopen, Request
            from urllib.error import HTTPError
            req = Request(
                f"http://{host}:{port}/api/jobs/deadbeef/cancel",
                method="POST", data=b"",
            )
            try:
                urlopen(req)
                pytest.fail("expected HTTP error")
            except HTTPError as exc:
                assert exc.code == 404
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5)

    def test_cancel_finished_job_returns_409(self, tmp_path, monkeypatch):
        srv, thread, host, port = self._serve(tmp_path, monkeypatch)
        try:
            from urllib.request import urlopen, Request
            from urllib.error import HTTPError

            # Build & manually mark a job as succeeded.
            job = web_app.Job(
                cmd=["echo"], mode="single", tickers=["NVDA"],
                output_dir=tmp_path, csv_path=None,
            )
            job.status = "succeeded"
            web_app.register_job(job)

            req = Request(
                f"http://{host}:{port}/api/jobs/{job.id}/cancel",
                method="POST", data=b"",
            )
            try:
                urlopen(req)
                pytest.fail("expected 409")
            except HTTPError as exc:
                assert exc.code == 409
                body = json.loads(exc.read())
                assert body["cancelled"] is False
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5)

    def test_ollama_models_endpoint(self, tmp_path, monkeypatch):
        srv, thread, host, port = self._serve(tmp_path, monkeypatch)
        # Stub list_ollama_models so we don't hit a real daemon.
        monkeypatch.setattr(web_app, "list_ollama_models",
                            lambda **_: {"ok": True, "host": "127.0.0.1",
                                         "port": 11434, "models": [
                                             {"name": "qwen2.5:14b", "size": 1}],
                                         "error": None})
        try:
            from urllib.request import urlopen
            with urlopen(f"http://{host}:{port}/api/ollama/models") as resp:
                data = json.loads(resp.read())
            assert data["ok"] is True
            assert any(m["name"] == "qwen2.5:14b" for m in data["models"])
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5)


# ---------------------------------------------------------------------------
# Preflight wrapper (mocked subprocess)
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestPreflightWrapper:
    def test_returns_parsed_json(self):
        class _R:
            stdout = json.dumps({"status": "ok", "checks": []})
            stderr = ""
        out = web_app.run_preflight(runner=lambda c: _R())
        assert out["status"] == "ok"

    def test_handles_invalid_json(self):
        class _R:
            stdout = "not json"
            stderr = ""
        out = web_app.run_preflight(runner=lambda c: _R())
        assert "error" in out

    def test_handles_empty(self):
        class _R:
            stdout = ""
            stderr = "boom"
        out = web_app.run_preflight(runner=lambda c: _R())
        assert "error" in out


# ---------------------------------------------------------------------------
# CSV preview — endpoint + extraction logic
# ---------------------------------------------------------------------------


# Sample retirement-plan CSV matching the user's "retirement_plan_funds.csv"
# layout: Symbol column with VTINX as the first ticker, plus the retirement-
# specific columns (Tier, Asset Class, return percentages).
_RETIREMENT_CSV = (
    "Tier,Symbol,Fund Name,Inception Date,Asset Class,Category,"
    "Currently Owned,1 Year %,3 Year %,5 Year %,10 Year/LOF %,Returns As Of\n"
    "Tier 1,VTINX,Vanguard Target Retirement Income Fund,"
    "2003-10-27,Asset Allocation,Target Date,Yes,5.20,3.10,4.00,4.50,2026-03-31\n"
    "Tier 1,VTHRX,Vanguard Target Retirement 2030 Fund,"
    "2006-06-07,Asset Allocation,Target Date,No,9.10,6.20,6.80,6.90,2026-03-31\n"
    "Tier 2,VFIAX,Vanguard 500 Index Admiral,"
    "2000-11-13,Domestic Equity,Large Blend,No,12.30,9.80,11.20,12.10,2026-03-31\n"
).encode()


_FIDELITY_CSV = (
    "Some Account Header Line\n"
    "\n"
    "Symbol,Description,Quantity,Last Price,Current Value,Percent Of Account\n"
    "AAPL,APPLE INC,100,$170.00,$17000.00,40.00%\n"
    "MSFT,MICROSOFT CORP,50,$300.00,$15000.00,35.30%\n"
    "Pending Activity,,,,,,\n"
    "SPAXX**,FIDELITY GOVT MM,1000,$1.00,$1000.00,2.35%\n"
).encode()


@pytest.mark.unit
class TestCsvPreview:
    def test_retirement_csv_extracts_vtinx_first(self):
        out = web_app.preview_csv(_RETIREMENT_CSV)
        assert out["ok"] is True
        assert out["symbol_column"] == "Symbol"
        assert out["format"] == "symbol"
        assert out["symbols"][0] == "VTINX"
        assert out["symbol_count"] == 3
        # Retirement columns surfaced
        assert "Tier" in out["columns"]
        assert "Fund Name" in out["columns"]

    def test_fidelity_format_detected_and_money_market_skipped(self):
        out = web_app.preview_csv(_FIDELITY_CSV)
        assert out["ok"] is True
        assert out["format"] == "fidelity"
        assert out["symbol_column"].lower() == "symbol"
        # SPAXX** and Pending Activity should be filtered out
        assert "AAPL" in out["symbols"]
        assert "MSFT" in out["symbols"]
        assert "SPAXX" not in out["symbols"]
        assert "PENDING" not in [s for s in out["symbols"]]

    def test_csv_without_symbol_column_returns_error(self):
        bad = b"Foo,Bar\n1,2\n3,4\n"
        out = web_app.preview_csv(bad)
        assert out["ok"] is False
        assert "Symbol/Ticker column" in (out["error"] or "")

    def test_empty_payload_returns_error(self):
        out = web_app.preview_csv(b"")
        assert out["ok"] is False
        assert "empty" in (out["error"] or "").lower()

    def test_dedupes_and_caps_first_n(self):
        rows = ["Symbol"]
        for i in range(60):
            rows.append(f"AAA{i:02d}")
        # add a dup
        rows.append("AAA00")
        payload = ("\n".join(rows) + "\n").encode()
        out = web_app.preview_csv(payload, max_symbols=5)
        assert out["ok"] is True
        assert len(out["symbols"]) == 5
        assert out["symbol_count"] == 60  # dedup'd

    def test_preview_endpoint_via_http(self, tmp_path, monkeypatch):
        monkeypatch.setattr(web_app, "RUNS_DIR", tmp_path / "runs")
        monkeypatch.setattr(web_app, "UPLOADS_DIR", tmp_path / "uploads")
        web_app.RUNS_DIR.mkdir(parents=True, exist_ok=True)
        web_app.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

        srv = web_app.make_server("127.0.0.1", 0, "2026-05-01")
        host, port = srv.server_address[:2]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            from urllib.request import urlopen, Request
            boundary = "----X"
            body = (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="csv"; filename="retirement_plan_funds.csv"\r\n'
                "Content-Type: text/csv\r\n\r\n"
            ).encode() + _RETIREMENT_CSV + (
                f"\r\n--{boundary}--\r\n"
            ).encode()
            req = Request(
                f"http://{host}:{port}/api/csv/preview",
                data=body,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                method="POST",
            )
            with urlopen(req) as resp:
                data = json.loads(resp.read())
            assert data["ok"] is True
            assert data["filename"] == "retirement_plan_funds.csv"
            assert data["symbols"][0] == "VTINX"
            assert data["format"] == "symbol"
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5)

    def test_preview_endpoint_rejects_no_file(self, tmp_path, monkeypatch):
        monkeypatch.setattr(web_app, "RUNS_DIR", tmp_path / "runs")
        monkeypatch.setattr(web_app, "UPLOADS_DIR", tmp_path / "uploads")
        web_app.RUNS_DIR.mkdir(parents=True, exist_ok=True)
        web_app.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

        srv = web_app.make_server("127.0.0.1", 0, "2026-05-01")
        host, port = srv.server_address[:2]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            from urllib.request import urlopen, Request
            from urllib.error import HTTPError
            boundary = "----X"
            body = (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="other"\r\n\r\n'
                "x\r\n"
                f"--{boundary}--\r\n"
            ).encode()
            req = Request(
                f"http://{host}:{port}/api/csv/preview",
                data=body,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                method="POST",
            )
            try:
                urlopen(req)
                pytest.fail("expected HTTP error")
            except HTTPError as exc:
                assert exc.code == 400
                err = json.loads(exc.read())
                assert "no CSV" in err["error"]
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5)


# ---------------------------------------------------------------------------
# CSV preview — overflow rows, BOM, blank/duplicate headers (regression
# guard for the Book2-like AttributeError: 'list' object has no attribute
# 'strip' crash from csv.DictReader's ``None: [..]`` overflow key).
# ---------------------------------------------------------------------------


# Book2-like Excel export: more cells in some rows than the header. csv.DictReader
# packs the overflow under the special key ``None`` as a list.
_BOOK2_OVERFLOW_CSV = (
    b"\xef\xbb\xbfSymbol,Name\n"
    b"AAPL,Apple Inc,extra1,extra2\n"
    b"MSFT,Microsoft\n"
    b",\n"
    b"GOOG,Alphabet,stray\n"
)


@pytest.mark.unit
class TestCsvPreviewOverflowAndMalformed:
    def test_dictreader_none_overflow_does_not_crash(self):
        """Rows with more cells than headers used to raise
        ``AttributeError: 'list' object has no attribute 'strip'``."""
        out = web_app.preview_csv(_BOOK2_OVERFLOW_CSV)
        assert out["ok"] is True
        assert out["symbols"] == ["AAPL", "MSFT", "GOOG"]
        assert any("extra_columns" in w for w in out.get("warnings", []))

    def test_book2_like_with_bom_and_blank_rows(self):
        # Leading blank rows + BOM still parse, retaining overflow warning.
        payload = b"\xef\xbb\xbf\n\n,\nSymbol,Name\nAAPL,Apple,bonus,stuff\n"
        out = web_app.preview_csv(payload)
        assert out["ok"] is True
        assert "AAPL" in out["symbols"]
        assert any("extra_columns" in w for w in out.get("warnings", []))

    def test_no_symbol_column_lists_recognized_columns(self):
        out = web_app.preview_csv(b"Foo,Bar\n1,2\n3,4\n")
        assert out["ok"] is False
        msg = out["error"] or ""
        assert "No Symbol/Ticker column" in msg
        assert "Foo" in msg and "Bar" in msg
        assert "Auto" in msg  # tip mentions Auto mode

    def test_blank_and_duplicate_headers_warn_not_crash(self):
        payload = (
            b"Symbol,,Name,Symbol,Notes\n"
            b"AAPL,,Apple,X,hi\n"
            b"MSFT,,Microsoft,Y,there\n"
        )
        out = web_app.preview_csv(payload)
        assert out["ok"] is True
        assert "AAPL" in out["symbols"]
        warnings = " ".join(out.get("warnings", []))
        assert "blank header" in warnings or "duplicate" in warnings

    def test_whitespace_and_bom_in_headers_normalize(self):
        payload = b"\xef\xbb\xbf  Symbol  , Name \nAAPL,Apple\n"
        out = web_app.preview_csv(payload)
        assert out["ok"] is True
        assert out["symbol_column"] == "Symbol"
        assert "AAPL" in out["symbols"]

    def test_classifier_handles_overflow_and_blank_rows(self):
        import csv_classifier
        result = csv_classifier.classify_csv(_BOOK2_OVERFLOW_CSV).to_dict()
        # Should NOT raise; returns a usable result with the warning note.
        assert isinstance(result, dict)
        assert result["symbols"][:1] == ["AAPL"]
        assert any("extra_columns" in n for n in result.get("notes", []))

    def test_preview_endpoint_returns_200_for_overflow_csv(self, tmp_path, monkeypatch):
        """Repro of the user-reported crash: the /api/csv/preview endpoint
        must respond 200 with the warning, not raise an exception."""
        monkeypatch.setattr(web_app, "RUNS_DIR", tmp_path / "runs")
        monkeypatch.setattr(web_app, "UPLOADS_DIR", tmp_path / "uploads")
        web_app.RUNS_DIR.mkdir(parents=True, exist_ok=True)
        web_app.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

        srv = web_app.make_server("127.0.0.1", 0, "2026-05-01")
        host, port = srv.server_address[:2]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            from urllib.request import urlopen, Request
            boundary = "----X"
            body = (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="csv"; filename="Book2.csv"\r\n'
                "Content-Type: text/csv\r\n\r\n"
            ).encode() + _BOOK2_OVERFLOW_CSV + (
                f"\r\n--{boundary}--\r\n"
            ).encode()
            req = Request(
                f"http://{host}:{port}/api/csv/preview",
                data=body,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                method="POST",
            )
            with urlopen(req) as resp:
                assert resp.status == 200
                data = json.loads(resp.read())
            assert data["ok"] is True
            assert data["filename"] == "Book2.csv"
            assert data["symbols"][0] == "AAPL"
            assert any("extra_columns" in w for w in data.get("warnings", []))
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5)


# ---------------------------------------------------------------------------
# Portfolio mode — no-file error & "stale upload not reused"
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestPortfolioFileFlow:
    def test_portfolio_without_file_raises_clear_error(self, tmp_path, monkeypatch):
        monkeypatch.setattr(web_app, "UPLOADS_DIR", tmp_path / "uploads")
        monkeypatch.setattr(web_app, "RUNS_DIR", tmp_path / "runs")
        form = {
            "mode": "portfolio",
            "depth": "lite",
            "provider": "ollama",
            "trade_date": "2026-05-01",
            "deep_model": "qwen2.5:14b",
            "quick_model": "qwen2.5:14b",
            "tickers": "",
        }
        with pytest.raises(ValueError) as exc:
            web_app.build_job_from_form(form)
        assert "portfolio mode requires a CSV upload" in str(exc.value)

    def test_each_submit_writes_a_new_uploads_file(self, tmp_path, monkeypatch):
        """Two consecutive submits must produce two distinct files in UPLOADS_DIR.

        This is the regression guard for "stale Portfolio_Positions.csv being
        run again": each submit's csv_path is a freshly-written file built
        from the *current* form payload, never an older saved one.
        """
        uploads = tmp_path / "uploads"
        runs = tmp_path / "runs"
        monkeypatch.setattr(web_app, "UPLOADS_DIR", uploads)
        monkeypatch.setattr(web_app, "RUNS_DIR", runs)
        first = b"Symbol\nAAPL\n"
        second = b"Symbol\nMSFT\n"
        base_form = {
            "mode": "portfolio",
            "depth": "lite",
            "provider": "ollama",
            "trade_date": "2026-05-01",
            "deep_model": "qwen2.5:14b",
            "quick_model": "qwen2.5:14b",
            "tickers": "",
        }
        # Slight delay between writes so the timestamp prefix differs.
        time.sleep(1.1)
        j1 = web_app.build_job_from_form({
            **base_form, "csv": ("first.csv", first)})
        time.sleep(1.1)
        j2 = web_app.build_job_from_form({
            **base_form, "csv": ("second.csv", second)})
        assert j1.csv_path != j2.csv_path
        assert j1.csv_path.read_bytes() == first
        assert j2.csv_path.read_bytes() == second
        # Both saved into UPLOADS_DIR with sanitized names
        assert j1.csv_path.parent.resolve() == uploads.resolve()
        assert j2.csv_path.parent.resolve() == uploads.resolve()

    def test_to_dict_exposes_csv_filename(self, tmp_path, monkeypatch):
        uploads = tmp_path / "uploads"
        runs = tmp_path / "runs"
        monkeypatch.setattr(web_app, "UPLOADS_DIR", uploads)
        monkeypatch.setattr(web_app, "RUNS_DIR", runs)
        form = {
            "mode": "portfolio",
            "depth": "lite",
            "provider": "ollama",
            "trade_date": "2026-05-01",
            "deep_model": "qwen2.5:14b",
            "quick_model": "qwen2.5:14b",
            "tickers": "",
            "csv": ("retirement_plan_funds.csv", _RETIREMENT_CSV),
        }
        job = web_app.build_job_from_form(form)
        d = job.to_dict()
        assert d["csv_filename"] is not None
        # sanitized: name preserved (no traversal in the test input)
        assert d["csv_filename"].endswith("retirement_plan_funds.csv")
        assert d["csv_rel"] is not None


# ---------------------------------------------------------------------------
# Calculation details ("Explain calculations")
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestExplainJob:
    def _make_job(self, tmp_path, *, mode="multi", tickers=None):
        return web_app.Job(
            cmd=["python", "run_one_go.py", mode, *(tickers or [])],
            mode=mode,
            tickers=tickers or ["AAPL"],
            output_dir=tmp_path,
            csv_path=None,
            deep_model="qwen2.5:14b",
            quick_model="qwen2.5:14b",
        )

    def test_explain_always_returns_inputs_section(self, tmp_path):
        job = self._make_job(tmp_path)
        meta = web_app.explain_job(job)
        assert meta["job_id"] == job.id
        kinds = [s["kind"] for s in meta["sections"]]
        assert "inputs" in kinds

    def test_explain_falls_back_when_no_artifacts(self, tmp_path):
        job = self._make_job(tmp_path)
        meta = web_app.explain_job(job)
        assert meta["fallback"] is True
        assert any("unavailable" in n.lower() for n in meta["notes"])

    def test_explain_picks_up_portfolio_plan(self, tmp_path):
        job = self._make_job(tmp_path, mode="portfolio")
        plan_csv = tmp_path / "portfolio_plan_2026-05-01.csv"
        plan_csv.write_text(
            "raw,normalized,included,reason,current_value,pct_of_account\n"
            "aapl,AAPL,true,ok,17000,40.0\n"
            "spaxx,,false,unrecognized symbol format,1000,2.4\n"
        )
        meta = web_app.explain_job(job)
        plan_sections = [s for s in meta["sections"] if s["kind"] == "portfolio_plan"]
        assert plan_sections
        plan = plan_sections[0]
        assert plan["included_count"] == 1
        assert plan["excluded_count"] == 1
        assert plan["included"][0]["normalized"] == "AAPL"
        assert meta["fallback"] is False

    def test_explain_picks_up_simulation_params(self, tmp_path):
        job = self._make_job(tmp_path)
        sim = tmp_path / "AAPL_simulation.json"
        sim.write_text(json.dumps({
            "params": {"horizon": 252, "paths": 1000, "random_seed": 7},
            "results": {},
        }))
        meta = web_app.explain_job(job)
        sims = [s for s in meta["sections"] if s["kind"] == "simulation"]
        assert sims
        assert sims[0]["params"]["horizon"] == 252
        assert sims[0]["params"]["paths"] == 1000

    def test_explain_endpoint_via_http(self, tmp_path, monkeypatch):
        monkeypatch.setattr(web_app, "RUNS_DIR", tmp_path / "runs")
        monkeypatch.setattr(web_app, "UPLOADS_DIR", tmp_path / "uploads")
        web_app.RUNS_DIR.mkdir(parents=True, exist_ok=True)
        web_app.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

        # Pre-register a job
        job = self._make_job(web_app.RUNS_DIR)
        web_app.register_job(job)

        srv = web_app.make_server("127.0.0.1", 0, "2026-05-01")
        host, port = srv.server_address[:2]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            from urllib.request import urlopen
            with urlopen(f"http://{host}:{port}/api/jobs/{job.id}/explain") as resp:
                data = json.loads(resp.read())
            assert data["job_id"] == job.id
            assert any(s["kind"] == "inputs" for s in data["sections"])
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5)

    def test_explain_unknown_job_returns_404(self, tmp_path, monkeypatch):
        monkeypatch.setattr(web_app, "RUNS_DIR", tmp_path / "runs")
        monkeypatch.setattr(web_app, "UPLOADS_DIR", tmp_path / "uploads")
        web_app.RUNS_DIR.mkdir(parents=True, exist_ok=True)
        web_app.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

        srv = web_app.make_server("127.0.0.1", 0, "2026-05-01")
        host, port = srv.server_address[:2]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            from urllib.request import urlopen
            from urllib.error import HTTPError
            try:
                urlopen(f"http://{host}:{port}/api/jobs/nope/explain")
                pytest.fail("expected 404")
            except HTTPError as exc:
                assert exc.code == 404
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5)


# ---------------------------------------------------------------------------
# Report rendering — fonts, BUY/HOLD/SELL badges, viewer hooks
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestReportRendering:
    def test_style_css_uses_elegant_font_stack(self):
        css = web_app.STYLE_CSS
        assert "--font-serif" in css
        assert "--font-sans" in css
        assert "--font-mono" in css
        # Refined serif preferences before generic Georgia/Times fallback
        assert "ui-serif" in css or "Source Serif" in css
        assert "Inter" in css  # preferred sans

    def test_viewer_uses_serif_for_long_form(self):
        viewer = web_app.MARKDOWN_VIEWER
        assert "var(--font-serif)" in viewer
        assert "max-width" in viewer
        assert "reading-line" in viewer or "line-height" in viewer

    def test_render_markdown_wraps_buy_hold_sell_badges(self):
        h = web_app.render_markdown("Recommendation: BUY today, HOLD tomorrow, SELL next week.")
        assert 'class="badge-rec buy"' in h
        assert 'class="badge-rec hold"' in h
        assert 'class="badge-rec sell"' in h

    def test_render_markdown_does_not_badge_lowercase(self):
        h = web_app.render_markdown("we will buy this stock and hold it.")
        assert "badge-rec" not in h

    def test_viewer_route_serves_styled_html(self, tmp_path, monkeypatch):
        runs = tmp_path / "runs"
        runs.mkdir()
        report = runs / "AAPL_2026-05-01.md"
        report.write_text("# AAPL Report\n\nRecommendation: **BUY**\n")
        monkeypatch.setattr(web_app, "RUNS_DIR", runs)

        srv = web_app.make_server("127.0.0.1", 0, "2026-05-01")
        host, port = srv.server_address[:2]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            from urllib.request import urlopen
            with urlopen(f"http://{host}:{port}/reports/view/AAPL_2026-05-01.md") as resp:
                body = resp.read().decode()
            assert "<h1>AAPL Report</h1>" in body
            assert "badge-rec buy" in body
            assert "var(--font-serif)" in body
            # back link to index
            assert 'href="/"' in body
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5)

    def test_viewer_rejects_path_traversal(self, tmp_path, monkeypatch):
        runs = tmp_path / "runs"
        runs.mkdir()
        monkeypatch.setattr(web_app, "RUNS_DIR", runs)

        srv = web_app.make_server("127.0.0.1", 0, "2026-05-01")
        host, port = srv.server_address[:2]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            from urllib.request import urlopen
            from urllib.error import HTTPError
            try:
                urlopen(f"http://{host}:{port}/reports/view/..%2F..%2Fetc%2Fpasswd")
                pytest.fail("expected error")
            except HTTPError as exc:
                assert exc.code == 400
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5)


# ---------------------------------------------------------------------------
# UI HTML hooks — make sure the form/JS can find new elements by id
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestUiHooks:
    def test_index_html_has_csv_preview_hooks(self):
        html_text = web_app.INDEX_HTML
        assert 'id="csv-preview"' in html_text
        assert 'id="csv-preview-btn"' in html_text
        assert 'id="csv-selected"' in html_text

    def test_app_js_has_preview_and_explain_handlers(self):
        js = web_app.APP_JS
        assert "previewCsv" in js
        assert "/api/csv/preview" in js
        assert "showExplain" in js
        assert "/api/jobs/" in js and "/explain" in js
