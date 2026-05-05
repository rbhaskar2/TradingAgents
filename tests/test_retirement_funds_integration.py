"""Integration tests covering web_app + run_one_go wiring for the
deterministic Retirement Fund Analyzer mode.

No real subprocess — we exercise the pure-Python plumbing (command
construction, mode allow-list, CSV detection, explain_job sidecar
reader) on synthetic inputs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = REPO_ROOT / "scaffold"
sys.path.insert(0, str(SCAFFOLD))

import retirement_funds as rf  # noqa: E402
import run_one_go  # noqa: E402
import web_app  # noqa: E402


SAMPLE_CSV = """\
Tier,Symbol,Fund Name,Asset Class,Category,Currently Owned,1 Year %,3 Year %,5 Year %,10 Year/LOF %
Core,VFIAX,Vanguard 500 Index,US Equity,Large Blend,Yes,12.34,9.87,11.20,11.45
Core,VBTLX,Vanguard Total Bond,US Bond,Intermediate Core Bond,Yes,2.10,-1.20,1.30,2.20
TD,VFIFX,Vanguard Target Retire 2050,Target Date,Target-Date 2050,Yes,11.10,7.20,9.10,8.30
Cash,VMFXX,Vanguard Federal Money Market,Cash,Money Market,Yes,5.20,3.50,2.10,1.50
"""


# ---------------------------------------------------------------------------
# run_one_go subcommand wiring
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRunOneGoCli:
    def test_parser_accepts_retirement_funds(self, tmp_path):
        csv = tmp_path / "x.csv"
        csv.write_text(SAMPLE_CSV)
        ns = run_one_go.build_parser().parse_args([
            "retirement-funds",
            "--csv", str(csv),
            "--output-dir", str(tmp_path / "runs"),
            "--no-docx",
        ])
        assert ns.command == "retirement-funds"
        assert ns.csv == str(csv)
        assert ns.no_docx is True
        assert ns.title is None

    def test_main_dispatches_to_retirement_funds(self, tmp_path, capsys):
        csv = tmp_path / "x.csv"
        csv.write_text(SAMPLE_CSV)
        rc = run_one_go.main([
            "retirement-funds",
            "--csv", str(csv),
            "--output-dir", str(tmp_path / "runs"),
            "--no-docx",
        ])
        assert rc == 0
        out = capsys.readouterr().out
        assert "retirement-funds analyzer" in out
        assert "markdown:" in out

    def test_handlers_dict_has_retirement_funds(self):
        # Defensive — every parser command should have a handler.
        parser = run_one_go.build_parser()
        # _SubParsersAction.choices is a dict of subcommand parsers.
        sub_action = next(
            a for a in parser._actions  # noqa: SLF001 — argparse internals
            if isinstance(a, type(parser._subparsers._group_actions[0]))  # type: ignore[union-attr]
            or a.__class__.__name__ == "_SubParsersAction"
        )
        assert "retirement-funds" in sub_action.choices


# ---------------------------------------------------------------------------
# web_app mode allow-list + command construction
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestWebAppCommand:
    def test_retirement_funds_in_allowed_modes(self):
        assert "retirement-funds" in web_app._ALLOWED_MODES

    def test_build_command_for_retirement_funds(self, tmp_path, monkeypatch):
        # build_command rejects csv_path that is not under UPLOADS_DIR;
        # pretend tmp_path is the uploads dir for this test.
        uploads = tmp_path / "uploads"
        uploads.mkdir()
        monkeypatch.setattr(web_app, "UPLOADS_DIR", uploads)
        csv_path = uploads / "20260101T000000Z_retirement_plan_funds.csv"
        csv_path.write_text(SAMPLE_CSV)
        out_dir = tmp_path / "runs"

        cmd = web_app.build_command(
            {
                "mode": "retirement-funds",
                "depth": "lite",
                "provider": "ollama",
                "trade_date": "2026-05-01",
                "deep_model": "qwen2.5:14b",
                "quick_model": "qwen2.5:14b",
                "tickers": [],
                "dry_run": False,
            },
            csv_path=csv_path,
            output_dir=out_dir,
        )
        # Command structure: [python, run_one_go.py, retirement-funds,
        # --csv, <path>, --output-dir, <out>]
        assert cmd[1].endswith("run_one_go.py")
        assert "retirement-funds" in cmd
        assert "--csv" in cmd
        assert str(csv_path.resolve()) in cmd
        assert "--output-dir" in cmd
        # The deterministic analyzer must not receive --provider/--depth
        # /--deep-model — it doesn't use any LLM at all.
        assert "--provider" not in cmd
        assert "--depth" not in cmd
        assert "--deep-model" not in cmd

    def test_build_command_rejects_missing_csv(self, tmp_path):
        with pytest.raises(ValueError, match="requires a CSV upload"):
            web_app.build_command(
                {
                    "mode": "retirement-funds",
                    "depth": "lite",
                    "provider": "ollama",
                    "trade_date": "2026-05-01",
                    "deep_model": "qwen2.5:14b",
                    "quick_model": "qwen2.5:14b",
                    "tickers": [],
                    "dry_run": False,
                },
                csv_path=None,
                output_dir=tmp_path / "runs",
            )

    def test_build_command_rejects_csv_outside_uploads(self, tmp_path):
        # Simulate a csv path that is not inside UPLOADS_DIR — should
        # raise rather than silently allow path-traversal-shaped input.
        outside = tmp_path / "outside.csv"
        outside.write_text(SAMPLE_CSV)
        with pytest.raises(ValueError, match="must be inside UPLOADS_DIR"):
            web_app.build_command(
                {
                    "mode": "retirement-funds",
                    "depth": "lite",
                    "provider": "ollama",
                    "trade_date": "2026-05-01",
                    "deep_model": "qwen2.5:14b",
                    "quick_model": "qwen2.5:14b",
                    "tickers": [],
                    "dry_run": False,
                },
                csv_path=outside,
                output_dir=tmp_path / "runs",
            )


# ---------------------------------------------------------------------------
# CSV preview surfaces is_retirement_roster
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestPreviewSuggestion:
    def test_retirement_csv_marked(self):
        result = web_app.preview_csv(SAMPLE_CSV.encode("utf-8"))
        assert result["ok"] is True
        assert result["is_retirement_roster"] is True

    def test_portfolio_csv_not_marked(self):
        portfolio = (
            "Account,Symbol,Quantity,Current Value\n"
            "Acme,AAPL,10,1900\n"
        )
        result = web_app.preview_csv(portfolio.encode("utf-8"))
        # We can't assert ok=True here (preview's heuristics decide
        # format) — but is_retirement_roster MUST be False for a
        # plain positions CSV.
        assert result.get("is_retirement_roster") is False


# ---------------------------------------------------------------------------
# explain_job picks up the retirement-fund JSON sidecar
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestExplainJob:
    def test_explain_includes_retirement_fund_section(self, tmp_path):
        # Run the analyzer to produce real artifacts, then build a fake
        # Job pointed at that output_dir and call explain_job.
        csv = tmp_path / "r.csv"
        csv.write_text(SAMPLE_CSV)
        runs = tmp_path / "runs"
        rf.run_cli(csv, runs, docx=False)

        job = web_app.Job(
            cmd=[sys.executable, str(SCAFFOLD / "run_one_go.py"),
                 "retirement-funds", "--csv", str(csv),
                 "--output-dir", str(runs)],
            mode="retirement-funds",
            tickers=[],
            output_dir=runs,
            csv_path=csv,
            deep_model=None,
            quick_model=None,
        )
        meta = web_app.explain_job(job)
        kinds = [s["kind"] for s in meta["sections"]]
        assert "retirement_funds" in kinds
        rf_section = next(
            s for s in meta["sections"] if s["kind"] == "retirement_funds"
        )
        assert rf_section["summary"]["fund_count"] == 4
        assert rf_section["categories"]
        assert rf_section["caveats"]


# ---------------------------------------------------------------------------
# Build-job-from-form (ensures multipart wiring requires the CSV)
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestBuildJobFromForm:
    def test_retirement_funds_form_with_csv(self, tmp_path, monkeypatch):
        uploads = tmp_path / "uploads"
        uploads.mkdir()
        monkeypatch.setattr(web_app, "UPLOADS_DIR", uploads)

        form = {
            "mode": "retirement-funds",
            "depth": "lite",
            "provider": "ollama",
            "trade_date": "2026-05-01",
            "deep_model": "qwen2.5:14b",
            "quick_model": "qwen2.5:14b",
            "csv": ("retirement_plan_funds.csv", SAMPLE_CSV.encode("utf-8")),
        }
        job = web_app.build_job_from_form(form)
        assert job.mode == "retirement-funds"
        assert job.csv_path is not None
        assert job.csv_path.exists()
        assert "retirement-funds" in job.cmd
        assert "--csv" in job.cmd

    def test_retirement_funds_form_without_csv_rejected(self):
        form = {
            "mode": "retirement-funds",
            "depth": "lite",
            "provider": "ollama",
            "trade_date": "2026-05-01",
            "deep_model": "qwen2.5:14b",
            "quick_model": "qwen2.5:14b",
        }
        with pytest.raises(ValueError, match="requires a CSV upload"):
            web_app.build_job_from_form(form)
