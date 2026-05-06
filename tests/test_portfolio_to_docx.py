"""Tests for scaffold/portfolio_to_docx.py.

These cover ticker extraction/filtering and the command construction
helpers used to invoke run.py + pandoc. No network, no LLM, no
filesystem mutation outside ``tmp_path``.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from textwrap import dedent

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = REPO_ROOT / "scaffold"
sys.path.insert(0, str(SCAFFOLD))

import portfolio_to_docx as p2d  # noqa: E402  — sys.path tweak above


# ---------------------------------------------------------------------------
# normalize_ticker
# ---------------------------------------------------------------------------

@pytest.mark.unit
class TestNormalizeTicker:
    def test_simple_uppercase(self):
        assert p2d.normalize_ticker("aapl") == ("AAPL", "ok")

    def test_brkb_to_brk_b(self):
        assert p2d.normalize_ticker("BRKB") == ("BRK-B", "ok")

    def test_brk_b_passthrough(self):
        assert p2d.normalize_ticker("BRK-B") == ("BRK-B", "ok")

    def test_eth_usd_pair(self):
        assert p2d.normalize_ticker("ETH/USD") == ("ETH-USD", "ok")

    def test_btc_usd_pair_lowercase(self):
        norm, reason = p2d.normalize_ticker("btc/usd")
        assert norm == "BTC-USD"
        assert reason == "ok"

    def test_cash_placeholder_rejected(self):
        norm, reason = p2d.normalize_ticker("FCASH")
        assert norm is None
        assert "cash" in reason.lower()

    def test_spaxx_rejected(self):
        norm, reason = p2d.normalize_ticker("SPAXX")
        assert norm is None
        assert "cash" in reason.lower() or "money-market" in reason.lower()

    def test_cusip_like_rejected(self):
        # Standard 9-char alnum with at least one digit.
        norm, reason = p2d.normalize_ticker("037833100")
        assert norm is None
        assert "CUSIP" in reason or "plan" in reason

    def test_cusip_letters_only_passes_format_check_but_lengths_too_long(self):
        # 9 alpha-only chars are *not* CUSIP-like (need a digit) but
        # still fail the ticker-format check (>5 chars + no suffix).
        norm, reason = p2d.normalize_ticker("ABCDEFGHI")
        assert norm is None

    def test_pending_activity_skipped(self):
        norm, reason = p2d.normalize_ticker("Pending Activity")
        assert norm is None

    def test_empty_skipped(self):
        norm, reason = p2d.normalize_ticker("")
        assert norm is None
        assert reason == "empty"

    def test_exchange_suffix_preserved(self):
        norm, reason = p2d.normalize_ticker("CNC.TO")
        assert norm == "CNC.TO"
        assert reason == "ok"

    def test_dash_class_preserved(self):
        norm, reason = p2d.normalize_ticker("RDS-A")
        assert norm == "RDS-A"
        assert reason == "ok"


# ---------------------------------------------------------------------------
# parse_positions_csv
# ---------------------------------------------------------------------------

def _write_csv(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "positions.csv"
    path.write_text(dedent(body).lstrip(), encoding="utf-8")
    return path


@pytest.mark.unit
class TestParsePositionsCsv:
    def test_filters_cash_and_keeps_equities(self, tmp_path):
        csv_path = _write_csv(tmp_path, """
            Symbol,Description,Current Value,Percent of Account
            AAPL,Apple Inc,15000.00,30%
            FCASH,Cash Sweep,2000.00,4%
            NVDA,Nvidia,8000.00,16%
            SPAXX,Money Market,500.00,1%
            BRKB,Berkshire,9000.00,18%
            """)
        plan = p2d.parse_positions_csv(csv_path)
        included = [d.normalized for d in plan.included]
        assert "AAPL" in included
        assert "NVDA" in included
        assert "BRK-B" in included
        assert "FCASH" not in included
        assert "SPAXX" not in included
        # Excluded entries must explain themselves.
        excluded_reasons = {d.raw: d.reason for d in plan.excluded}
        assert "FCASH" in excluded_reasons
        assert "cash" in excluded_reasons["FCASH"].lower()

    def test_cusip_like_plan_rows_are_filtered(self, tmp_path):
        csv_path = _write_csv(tmp_path, """
            Symbol,Description,Current Value
            037833100,Old Apple CUSIP plan row,5000.00
            AAPL,Apple Inc,15000.00
            """)
        plan = p2d.parse_positions_csv(csv_path)
        included = [d.normalized for d in plan.included]
        assert included == ["AAPL"]
        cusip_decision = next(d for d in plan.excluded if d.raw == "037833100")
        assert "CUSIP" in cusip_decision.reason or "plan" in cusip_decision.reason

    def test_min_value_filter(self, tmp_path):
        csv_path = _write_csv(tmp_path, """
            Symbol,Current Value
            AAPL,500.00
            NVDA,15000.00
            """)
        plan = p2d.parse_positions_csv(csv_path, min_value=1000.0)
        included = [d.normalized for d in plan.included]
        assert included == ["NVDA"]
        aapl = next(d for d in plan.excluded if d.raw == "AAPL")
        assert "min-value" in aapl.reason

    def test_top_n_keeps_largest_positions(self, tmp_path):
        csv_path = _write_csv(tmp_path, """
            Symbol,Current Value
            AAPL,500.00
            NVDA,15000.00
            MSFT,7500.00
            """)
        plan = p2d.parse_positions_csv(csv_path, top_n=2)
        included = sorted(d.normalized for d in plan.included)
        assert included == ["MSFT", "NVDA"]

    def test_include_overrides_csv(self, tmp_path):
        csv_path = _write_csv(tmp_path, """
            Symbol,Current Value
            AAPL,15000.00
            NVDA,8000.00
            """)
        plan = p2d.parse_positions_csv(csv_path, include={"NVDA"})
        included = [d.normalized for d in plan.included]
        assert included == ["NVDA"]

    def test_exclude_skips_listed(self, tmp_path):
        csv_path = _write_csv(tmp_path, """
            Symbol,Current Value
            AAPL,15000.00
            NVDA,8000.00
            """)
        plan = p2d.parse_positions_csv(csv_path, exclude={"AAPL"})
        assert [d.normalized for d in plan.included] == ["NVDA"]

    def test_eth_usd_normalized_from_csv(self, tmp_path):
        csv_path = _write_csv(tmp_path, """
            Symbol,Current Value
            ETH/USD,1200.00
            """)
        plan = p2d.parse_positions_csv(csv_path)
        assert [d.normalized for d in plan.included] == ["ETH-USD"]

    def test_dollar_signs_and_commas_parsed(self, tmp_path):
        csv_path = _write_csv(tmp_path, """
            Symbol,Current Value,Percent of Account
            AAPL,"$1,234.56",2.5%
            """)
        plan = p2d.parse_positions_csv(csv_path)
        assert plan.included[0].current_value == pytest.approx(1234.56)
        assert plan.included[0].pct_of_account == pytest.approx(2.5)

    def test_duplicate_rows_deduped(self, tmp_path):
        csv_path = _write_csv(tmp_path, """
            Symbol,Current Value
            AAPL,500.00
            AAPL,250.00
            """)
        plan = p2d.parse_positions_csv(csv_path)
        included = [d.normalized for d in plan.included]
        assert included.count("AAPL") == 1
        # Second row appears in excluded with a duplicate reason.
        dups = [d for d in plan.excluded if d.raw == "AAPL"]
        assert dups and "duplicate" in dups[0].reason.lower()


# ---------------------------------------------------------------------------
# Command construction
# ---------------------------------------------------------------------------

@pytest.mark.unit
class TestBuildRunCommand:
    def test_uses_python_executable_and_run_py(self, tmp_path):
        cfg = tmp_path / "AAPL.yaml"
        cfg.write_text("run: {tickers: [AAPL]}\n")
        cmd = p2d.build_run_command(cfg)
        assert cmd[0]  # python interpreter present
        assert cmd[-2:] == ["--config", str(cfg)]
        assert any(part.endswith("run.py") for part in cmd)

    def test_explicit_python(self, tmp_path):
        cfg = tmp_path / "x.yaml"
        cfg.write_text("")
        cmd = p2d.build_run_command(cfg, python="/usr/bin/python3")
        assert cmd[0] == "/usr/bin/python3"


@pytest.mark.unit
class TestBuildPandocCommand:
    def test_default_args(self, tmp_path):
        md = tmp_path / "in.md"
        docx = tmp_path / "out.docx"
        cmd = p2d.build_pandoc_command(md, docx)
        assert cmd[0] == "pandoc"
        assert "-f" in cmd and "markdown" in cmd
        assert "-t" in cmd and "docx" in cmd
        assert str(md) in cmd
        # Output path must be after `-o`.
        idx = cmd.index("-o")
        assert cmd[idx + 1] == str(docx)

    def test_custom_pandoc_bin(self, tmp_path):
        md = tmp_path / "in.md"
        docx = tmp_path / "out.docx"
        cmd = p2d.build_pandoc_command(md, docx, pandoc_bin="/opt/homebrew/bin/pandoc")
        assert cmd[0] == "/opt/homebrew/bin/pandoc"


# ---------------------------------------------------------------------------
# render_docx fallback behavior (no pandoc on PATH)
# ---------------------------------------------------------------------------

@pytest.mark.unit
class TestRenderDocxFallback:
    def test_pandoc_missing_writes_fallback_md_and_raises(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(p2d.shutil, "which", lambda *_a, **_k: None)
        fallback = tmp_path / "out" / "combined.md"
        with pytest.raises(p2d.PandocMissingError) as excinfo:
            p2d.render_docx(
                "# hi\n",
                tmp_path / "out" / "out.docx",
                fallback_md_path=fallback,
            )
        assert "pandoc" in str(excinfo.value).lower()
        assert "brew install pandoc" in str(excinfo.value)
        assert fallback.exists()
        assert fallback.read_text(encoding="utf-8") == "# hi\n"


# ---------------------------------------------------------------------------
# render_ticker_config + assemble_combined_markdown
# ---------------------------------------------------------------------------

@pytest.mark.unit
class TestRenderTickerConfig:
    def test_overrides_run_block(self, tmp_path):
        base = {"run": {"tickers": ["NVDA"], "trade_date": "2024-05-10"}}
        cfg = p2d.render_ticker_config(base, "AAPL", "2025-06-01", tmp_path / "runs")
        assert cfg["run"]["tickers"] == ["AAPL"]
        assert cfg["run"]["trade_date"] == "2025-06-01"
        assert Path(cfg["run"]["output_dir"]) == (tmp_path / "runs")
        # Original is untouched.
        assert base["run"]["tickers"] == ["NVDA"]


@pytest.mark.unit
class TestAssembleCombinedMarkdown:
    def test_concatenates_reports_and_demotes_h1(self, tmp_path):
        for sym in ["AAPL", "NVDA"]:
            (tmp_path / f"{sym}_2024-05-10_20240601T000000Z.md").write_text(
                f"# TradingAgents report — {sym} @ 2024-05-10\n\n"
                f"## Decision\n\nHold\n",
                encoding="utf-8",
            )
        text, missing = p2d.assemble_combined_markdown(["AAPL", "NVDA"], tmp_path)
        assert missing == []
        # Original H1 demoted to H2; original H2 demoted to H3.
        assert "## TradingAgents report — AAPL @ 2024-05-10" in text
        assert "### Decision" in text
        # Single top-level heading (the combined doc's title).
        assert text.count("\n# ") == 0  # no demoted h1s remain
        assert text.startswith("# TradingAgents portfolio report")

    def test_missing_report_listed(self, tmp_path):
        text, missing = p2d.assemble_combined_markdown(["AAPL"], tmp_path)
        assert missing == ["AAPL"]
        assert "Report not found" in text


# ---------------------------------------------------------------------------
# write_plan
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_write_plan_outputs_csv_and_txt(tmp_path):
    plan = p2d.PortfolioPlan(decisions=[
        p2d.TickerDecision(raw="AAPL", normalized="AAPL", included=True,
                           reason="ok", current_value=15000.0, pct_of_account=30.0),
        p2d.TickerDecision(raw="FCASH", normalized=None, included=False,
                           reason="cash/money-market placeholder (FCASH)"),
    ])
    txt = tmp_path / "plan.txt"
    csv_path = tmp_path / "plan.csv"
    p2d.write_plan(plan, txt, csv_path)
    txt_body = txt.read_text(encoding="utf-8")
    assert "AAPL" in txt_body
    assert "FCASH" in txt_body
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert {r["raw_symbol"] for r in rows} == {"AAPL", "FCASH"}
    aapl_row = next(r for r in rows if r["raw_symbol"] == "AAPL")
    assert aapl_row["included"] == "yes"
    assert aapl_row["normalized"] == "AAPL"
