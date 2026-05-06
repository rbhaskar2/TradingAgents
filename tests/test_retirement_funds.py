"""Unit tests for ``scaffold/retirement_funds.py``.

No network, no LLM, no real subprocess — all tests run on synthetic
CSV strings/bytes constructed inline.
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


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


SAMPLE_CSV = """\
Tier,Symbol,Fund Name,Inception Date,Asset Class,Category,Currently Owned,1 Year %,3 Year %,5 Year %,10 Year/LOF %,Returns As Of
Core,VFIAX,Vanguard 500 Index Admiral,2000-11-13,US Equity,Large Blend,Yes,12.34,9.87,11.20,11.45,2026-03-31
Core,SWPPX,Schwab S&P 500 Index,1997-05-19,US Equity,Large Blend,No,12.31,9.84,11.17,11.42,2026-03-31
Core,FXAIX,Fidelity 500 Index,1988-02-17,US Equity,Large Blend,No,12.36,9.89,11.23,11.48,2026-03-31
Core,VBTLX,Vanguard Total Bond Index,2001-11-12,US Bond,Intermediate Core Bond,Yes,2.10,-1.20,1.30,2.20,2026-03-31
Core,VTSAX,Vanguard Total Stock Mkt,2000-11-13,US Equity,Total Market,Yes,12.50,9.95,11.30,11.55,2026-03-31
TD,VFIFX,Vanguard Target Retire 2050,2006-06-07,Target Date,Target-Date 2050,Yes,11.10,7.20,9.10,8.30,2026-03-31
TD,VTIVX,Vanguard Target Retire 2045,2003-10-27,Target Date,Target-Date 2045,No,10.90,7.10,9.00,8.20,2026-03-31
Cash,VMFXX,Vanguard Federal Money Market,1981-07-13,Cash,Money Market,Yes,5.20,3.50,2.10,1.50,2026-03-31
Specialty,VGSLX,Vanguard Real Estate Index,2001-11-12,Real Estate,Real Estate,No,4.20,1.50,3.80,6.20,2026-03-31
Intl,VTIAX,Vanguard Total International Stock,2010-11-29,International Equity,Foreign Large Blend,Yes,8.50,4.20,7.00,5.50,2026-03-31
"""


# A roster with messy rows: blank lines, trailing asterisk on a money
# fund, missing returns, and a pre-header "Plan name" line.
MESSY_CSV = """\
Plan: Acme Corp 401(k)
Date downloaded: 2026-04-15

Tier,Symbol,Fund Name,Asset Class,Category,1 Year %,3 Year %,5 Year %,10 Year/LOF %,Returns As Of
Core,VFIAX,Vanguard 500 Index,US Equity,Large Blend,12.34,9.87,11.20,11.45,2026-03-31
,,,,,,,,,,
Core,SWPPX*,Schwab S&P 500,US Equity,Large Blend,12.31,9.84,11.17,--,2026-03-31
Cash,SPAXX**,Fidelity Money Market,Cash,Money Market,5.10,,,,2026-03-31
"""


# Definitely not a retirement-plan roster.
PORTFOLIO_LIKE_CSV = """\
Account,Symbol,Quantity,Current Value
Acme,AAPL,10,1900.00
Acme,MSFT,5,1800.00
"""


@pytest.fixture
def sample_rows():
    rows, _meta = rf.parse_retirement_csv(SAMPLE_CSV)
    return rows


@pytest.fixture
def sample_result(sample_rows):
    return rf.analyze(sample_rows)


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestDetect:
    def test_accepts_clean_roster(self):
        assert rf.detect_retirement_csv(SAMPLE_CSV) is True

    def test_accepts_bytes_too(self):
        assert rf.detect_retirement_csv(SAMPLE_CSV.encode("utf-8")) is True

    def test_accepts_messy_with_preheader(self):
        assert rf.detect_retirement_csv(MESSY_CSV) is True

    def test_rejects_portfolio_csv(self):
        assert rf.detect_retirement_csv(PORTFOLIO_LIKE_CSV) is False

    def test_rejects_empty(self):
        assert rf.detect_retirement_csv("") is False
        assert rf.detect_retirement_csv(b"") is False

    def test_rejects_garbage_input(self):
        assert rf.detect_retirement_csv(b"\x00\x01\x02") is False
        # Non-string/bytes input should not raise.
        assert rf.detect_retirement_csv(None) is False  # type: ignore[arg-type]
        assert rf.detect_retirement_csv(123) is False  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestParse:
    def test_parses_all_rows(self, sample_rows):
        symbols = [r.symbol for r in sample_rows]
        assert "VFIAX" in symbols
        assert "VMFXX" in symbols
        assert len(sample_rows) == 10

    def test_returns_are_floats_or_none(self, sample_rows):
        vfiax = next(r for r in sample_rows if r.symbol == "VFIAX")
        assert vfiax.ret_1y == pytest.approx(12.34)
        assert vfiax.ret_3y == pytest.approx(9.87)
        assert vfiax.ret_5y == pytest.approx(11.20)
        assert vfiax.ret_10y == pytest.approx(11.45)

    def test_messy_csv_skips_blank_rows(self):
        rows, meta = rf.parse_retirement_csv(MESSY_CSV)
        assert meta["header_row"] > 0
        symbols = [r.symbol for r in rows]
        assert "VFIAX" in symbols
        assert "SWPPX" in symbols  # trailing * stripped
        assert "SPAXX" in symbols  # trailing ** stripped

    def test_messy_csv_handles_dashes(self):
        rows, _ = rf.parse_retirement_csv(MESSY_CSV)
        swppx = next(r for r in rows if r.symbol == "SWPPX")
        assert swppx.ret_1y == pytest.approx(12.31)
        assert swppx.ret_10y is None  # the "--" cell

    def test_target_date_detection(self, sample_rows):
        td = [r for r in sample_rows if r.is_target_date]
        assert {r.symbol for r in td} == {"VFIFX", "VTIVX"}
        years = {r.target_year for r in td}
        assert years == {2050, 2045}

    def test_money_market_detection(self, sample_rows):
        mm = [r for r in sample_rows if r.is_money_market]
        assert {r.symbol for r in mm} == {"VMFXX"}

    def test_owned_flag_parsed(self, sample_rows):
        vfiax = next(r for r in sample_rows if r.symbol == "VFIAX")
        swppx = next(r for r in sample_rows if r.symbol == "SWPPX")
        assert vfiax.owned is True
        assert swppx.owned is False


# ---------------------------------------------------------------------------
# Scoring + labeling
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestScoring:
    def test_weighted_return_uses_long_horizon_more(self):
        # If 10Y outperforms 1Y, weighted score should reflect that
        # rather than chasing the 1Y noise.
        good_long = rf.FundRow(
            symbol="A", name="A", asset_class="Eq", category="C",
            ret_1y=1.0, ret_3y=10.0, ret_5y=10.0, ret_10y=10.0,
        )
        good_short = rf.FundRow(
            symbol="B", name="B", asset_class="Eq", category="C",
            ret_1y=20.0, ret_3y=2.0, ret_5y=2.0, ret_10y=2.0,
        )
        assert rf._weighted_return(good_long) > rf._weighted_return(good_short)

    def test_consistency_full_history(self):
        full = rf.FundRow(
            symbol="A", name="A", asset_class="E", category="C",
            ret_3y=1.0, ret_5y=1.0, ret_10y=1.0,
        )
        assert rf._consistency(full) == 1.0
        partial = rf.FundRow(
            symbol="B", name="B", asset_class="E", category="C",
            ret_5y=1.0,
        )
        assert rf._consistency(partial) == pytest.approx(1 / 3)
        none = rf.FundRow(symbol="C", name="C", asset_class="E", category="C")
        assert rf._consistency(none) == 0.0

    def test_score_is_none_when_all_returns_missing(self):
        empty = rf.FundRow(symbol="X", name="X", asset_class="E", category="C")
        assert rf._weighted_return(empty) is None

    def test_category_leader_is_highest_scored(self, sample_result):
        large_blend = next(
            c for c in sample_result.categories
            if c.category == "Large Blend"
        )
        # FXAIX has the best returns across all 4 periods → leader.
        assert large_blend.leader == "FXAIX"
        assert "VFIAX" in large_blend.redundancies
        assert "SWPPX" in large_blend.redundancies

    def test_label_buy_for_leader(self, sample_result):
        fxaix = next(s for s in sample_result.scores if s.symbol == "FXAIX")
        assert fxaix.label == "Buy / Core Hold"

    def test_label_hold_for_close_followers(self, sample_result):
        # VFIAX & SWPPX are within 0.75 pp of FXAIX → Hold.
        vfiax = next(s for s in sample_result.scores if s.symbol == "VFIAX")
        swppx = next(s for s in sample_result.scores if s.symbol == "SWPPX")
        assert vfiax.label == "Hold"
        assert swppx.label == "Hold"

    def test_label_reduce_for_distant_followers(self):
        # Construct a category with a far-trailing follower.
        rows = [
            rf.FundRow(symbol="LEAD", name="Lead", asset_class="Eq",
                       category="Cat",
                       ret_1y=15.0, ret_3y=12.0, ret_5y=12.0, ret_10y=12.0),
            rf.FundRow(symbol="LAG", name="Lag", asset_class="Eq",
                       category="Cat",
                       ret_1y=4.0, ret_3y=3.0, ret_5y=3.0, ret_10y=3.0),
        ]
        result = rf.analyze(rows)
        labels = {s.symbol: s.label for s in result.scores}
        assert labels["LEAD"] == "Buy / Core Hold"
        assert labels["LAG"] == "Reduce / Replace"


# ---------------------------------------------------------------------------
# Category comparison & redundancy
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestCategories:
    def test_redundancies_only_for_multi_member_categories(self, sample_result):
        for cv in sample_result.categories:
            if len(cv.members) == 1:
                assert cv.redundancies == []
            else:
                assert cv.redundancies == cv.members[1:]

    def test_target_date_excluded_from_categories(self, sample_result):
        all_cat_members: set[str] = set()
        for cv in sample_result.categories:
            all_cat_members.update(cv.members)
        assert "VFIFX" not in all_cat_members
        assert "VTIVX" not in all_cat_members

    def test_money_market_excluded_from_categories(self, sample_result):
        all_cat_members: set[str] = set()
        for cv in sample_result.categories:
            all_cat_members.update(cv.members)
        assert "VMFXX" not in all_cat_members


# ---------------------------------------------------------------------------
# Target-date handling
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestTargetDate:
    def test_target_date_funds_in_dedicated_bucket(self, sample_result):
        td_syms = {s.symbol for s in sample_result.target_date}
        assert td_syms == {"VFIFX", "VTIVX"}
        for s in sample_result.target_date:
            assert s.is_target_date is True
            assert s.label == "Buy / Core Hold"

    def test_target_year_extracted(self, sample_result):
        years = {s.target_year for s in sample_result.target_date}
        assert years == {2050, 2045}

    def test_sort_by_target_year(self, sample_result):
        years = [s.target_year for s in sample_result.target_date]
        assert years == sorted(y for y in years if y is not None)


# ---------------------------------------------------------------------------
# Money-market handling
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestMoneyMarket:
    def test_money_market_labelled_cash_only(self, sample_result):
        mm = sample_result.money_market
        assert len(mm) == 1
        assert mm[0].symbol == "VMFXX"
        assert mm[0].label == "Cash Only"
        assert mm[0].is_money_market is True

    def test_money_market_score_nan(self, sample_result):
        mm = sample_result.money_market[0]
        assert mm.score != mm.score  # NaN — never compared to equity.

    def test_stable_value_also_flagged(self):
        rows, _ = rf.parse_retirement_csv(
            "Tier,Symbol,Fund Name,Asset Class,Category,1 Year %,3 Year %,5 Year %,10 Year/LOF %\n"
            "Cash,STBL,Acme Stable Value Fund,Cash,Stable Value,3.10,2.90,2.50,2.20\n",
        )
        result = rf.analyze(rows)
        assert len(result.money_market) == 1
        assert result.money_market[0].symbol == "STBL"


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestReport:
    def test_markdown_has_required_sections(self, sample_result):
        md = rf.render_markdown(sample_result)
        for section in (
            "## Summary",
            "## Performance Analyst",
            "## Benchmark / Peer Analyst",
            "## Allocation Analyst",
            "## Simplification Agent",
            "## Fees Analyst",
            "## Factor Analyst",
            "## Per-fund Detail",
        ):
            assert section in md, f"missing: {section}"

    def test_markdown_marks_unavailable_data(self, sample_result):
        md = rf.render_markdown(sample_result)
        # The Fees + Factor sections must say data unavailable, not
        # fabricated numbers.
        assert "data unavailable" in md.lower()

    def test_markdown_renders_labels(self, sample_result):
        md = rf.render_markdown(sample_result)
        assert "Buy / Core Hold" in md
        assert "Hold" in md
        assert "Cash Only" in md

    def test_json_round_trip(self, sample_result):
        text = rf.render_json(sample_result)
        data = json.loads(text)
        assert data["schema"] == "retirement-fund-analyzer/v1"
        assert data["summary"]["fund_count"] == 10
        assert any(s["symbol"] == "FXAIX" for s in data["scores"])

    def test_json_handles_nan_safely(self, sample_result):
        text = rf.render_json(sample_result)
        # NaN must serialize as null, not the literal NaN (which is
        # invalid JSON in strict mode).
        assert "NaN" not in text


# ---------------------------------------------------------------------------
# CLI integration
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRunCli:
    def test_writes_md_and_json(self, tmp_path):
        csv_path = tmp_path / "retirement_plan_funds.csv"
        csv_path.write_text(SAMPLE_CSV, encoding="utf-8")
        out_dir = tmp_path / "runs"
        result = rf.run_cli(csv_path, out_dir, docx=False)
        assert result["ok"] is True
        assert Path(result["md_path"]).exists()
        assert Path(result["json_path"]).exists()
        assert result["docx_path"] is None
        assert result["summary"]["fund_count"] == 10
        assert "FXAIX" in result["tickers"]

    def test_missing_csv_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            rf.run_cli(tmp_path / "does_not_exist.csv", tmp_path)

    def test_non_retirement_csv_warns_but_parses(self, tmp_path):
        csv_path = tmp_path / "positions.csv"
        csv_path.write_text(PORTFOLIO_LIKE_CSV, encoding="utf-8")
        # Even when not detected, run_cli still produces a report.
        result = rf.run_cli(csv_path, tmp_path / "runs", docx=False)
        assert result["ok"] is True
        assert result["detected"] is False

    def test_no_docx_skipped_when_requested(self, tmp_path):
        csv_path = tmp_path / "r.csv"
        csv_path.write_text(SAMPLE_CSV, encoding="utf-8")
        result = rf.run_cli(csv_path, tmp_path / "runs", docx=False)
        assert result["docx_path"] is None

    def test_main_returns_zero_on_success(self, tmp_path, capsys):
        csv_path = tmp_path / "r.csv"
        csv_path.write_text(SAMPLE_CSV, encoding="utf-8")
        rc = rf.main([
            "--csv", str(csv_path),
            "--output-dir", str(tmp_path / "runs"),
            "--no-docx",
        ])
        assert rc == 0
        out = capsys.readouterr().out
        assert "markdown:" in out
        assert "json:" in out

    def test_main_returns_nonzero_on_missing_csv(self, tmp_path, capsys):
        rc = rf.main([
            "--csv", str(tmp_path / "missing.csv"),
            "--output-dir", str(tmp_path),
            "--no-docx",
        ])
        assert rc == 2


# ---------------------------------------------------------------------------
# Pandoc fallback (no real pandoc invocation)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_maybe_render_docx_returns_false_without_pandoc(tmp_path, monkeypatch):
    md = tmp_path / "x.md"
    md.write_text("# hi", encoding="utf-8")
    docx = tmp_path / "x.docx"
    monkeypatch.setattr(rf.shutil, "which", lambda _: None)
    assert rf.maybe_render_docx(md, docx) is False
    assert not docx.exists()


@pytest.mark.unit
def test_maybe_render_docx_invokes_pandoc(tmp_path, monkeypatch):
    md = tmp_path / "x.md"
    md.write_text("# hi", encoding="utf-8")
    docx = tmp_path / "x.docx"

    calls: list[list[str]] = []

    def fake_call(cmd, shell=False):  # noqa: ARG001 — match signature
        calls.append(list(cmd))
        # Simulate pandoc creating the file.
        docx.write_bytes(b"PK\x03\x04 fake docx")
        return 0

    monkeypatch.setattr(rf.shutil, "which", lambda _: "/usr/bin/pandoc")
    monkeypatch.setattr(rf.subprocess, "call", fake_call)
    assert rf.maybe_render_docx(md, docx) is True
    assert calls and calls[0][0] == "/usr/bin/pandoc"
    # No shell=True allowed for security.
    # (fake_call verifies the call was made; the production call uses
    # shell=False explicitly.)


# ---------------------------------------------------------------------------
# Morningstar / Fidelity-style "Symbol and name (TICKER)" fund export
# ---------------------------------------------------------------------------


SYMBOL_AND_NAME_CSV = (
    "Action,Symbol and name,Asset Class,Morningstar Category,"
    "YTD # (Daily),1 Yr,3 Yr,5 Yr,10 Yr,Life of Fund,Net †,"
    "Gross ‡,Overall\n"
    ",Vanguard Institutional Index Fund Institutional Plus Shares (VIIIX),"
    "Stock,Large Blend,12.34,15.20,9.87,14.10,12.50,10.20,0.02,0.02,5\n"
    ",JPMorgan U.S. Equity Fund Class R6 (JUEMX),"
    "Stock,Large Blend,11.10,14.20,8.50,13.20,11.80,9.10,0.44,0.44,4\n"
    ",Vanguard Target Retirement 2050 Fund (VFIFX),"
    "Asset Allocation,Target-Date 2050,8.30,11.40,6.50,9.80,8.50,7.80,"
    "0.08,0.08,4\n"
).encode("utf-8")


SYMBOL_AND_NAME_WITH_PREAMBLE_CSV = (
    "Plan Name: Acme 401k\n\nDate Downloaded: 2026-04-01\n"
    + SYMBOL_AND_NAME_CSV.decode("utf-8")
).encode("utf-8")


@pytest.mark.unit
class TestSymbolAndNameExport:
    def test_detect_symbol_and_name(self):
        assert rf.detect_retirement_csv(SYMBOL_AND_NAME_CSV) is True

    def test_detect_with_preamble(self):
        assert rf.detect_retirement_csv(SYMBOL_AND_NAME_WITH_PREAMBLE_CSV) is True

    def test_parse_extracts_ticker_from_parenthetical(self):
        rows, meta = rf.parse_retirement_csv(SYMBOL_AND_NAME_CSV)
        assert {r.symbol for r in rows} == {"VIIIX", "JUEMX", "VFIFX"}
        # Fund name has trailing parenthetical ticker stripped.
        viiix = next(r for r in rows if r.symbol == "VIIIX")
        assert "(VIIIX)" not in viiix.name
        assert "Vanguard" in viiix.name
        # Column map points at the combined header for symbol_and_name
        # but does NOT alias plain "symbol"/"name" to it.
        assert meta["column_map"].get("symbol_and_name") == "Symbol and name"
        assert "symbol" not in meta["column_map"]

    def test_parse_morningstar_category(self):
        rows, _ = rf.parse_retirement_csv(SYMBOL_AND_NAME_CSV)
        viiix = next(r for r in rows if r.symbol == "VIIIX")
        assert viiix.category == "Large Blend"
        assert viiix.asset_class == "Stock"

    def test_parse_morningstar_returns(self):
        rows, _ = rf.parse_retirement_csv(SYMBOL_AND_NAME_CSV)
        viiix = next(r for r in rows if r.symbol == "VIIIX")
        assert viiix.ret_ytd == pytest.approx(12.34)
        assert viiix.ret_1y == pytest.approx(15.20)
        assert viiix.ret_3y == pytest.approx(9.87)
        assert viiix.ret_5y == pytest.approx(14.10)
        assert viiix.ret_10y == pytest.approx(12.50)
        assert viiix.ret_lof == pytest.approx(10.20)

    def test_parse_expense_ratios(self):
        rows, _ = rf.parse_retirement_csv(SYMBOL_AND_NAME_CSV)
        viiix = next(r for r in rows if r.symbol == "VIIIX")
        assert viiix.expense_net == pytest.approx(0.02)
        assert viiix.expense_gross == pytest.approx(0.02)
        juemx = next(r for r in rows if r.symbol == "JUEMX")
        assert juemx.expense_net == pytest.approx(0.44)

    def test_parse_overall_rating(self):
        rows, _ = rf.parse_retirement_csv(SYMBOL_AND_NAME_CSV)
        viiix = next(r for r in rows if r.symbol == "VIIIX")
        assert viiix.rating_overall == "5"

    def test_parse_target_date_detection(self):
        rows, _ = rf.parse_retirement_csv(SYMBOL_AND_NAME_CSV)
        vfifx = next(r for r in rows if r.symbol == "VFIFX")
        assert vfifx.is_target_date is True
        assert vfifx.target_year == 2050

    def test_parse_with_preamble_lines(self):
        rows, _ = rf.parse_retirement_csv(SYMBOL_AND_NAME_WITH_PREAMBLE_CSV)
        assert {r.symbol for r in rows} == {"VIIIX", "JUEMX", "VFIFX"}

    def test_render_markdown_includes_fees_section(self):
        rows, _ = rf.parse_retirement_csv(SYMBOL_AND_NAME_CSV)
        result = rf.analyze(rows)
        md = rf.render_markdown(result)
        # Fees section should now show actual values rather than the
        # "data unavailable" placeholder.
        assert "## Fees Analyst" in md
        assert "data unavailable" not in md.split("## Fees Analyst", 1)[1].split("##", 1)[0]
        assert "Net Expense" in md
        # Net expense ratios from the CSV (formatted with sign).
        assert "+0.02%" in md
        assert "+0.44%" in md

    def test_render_markdown_summary_counts(self):
        rows, _ = rf.parse_retirement_csv(SYMBOL_AND_NAME_CSV)
        result = rf.analyze(rows)
        assert result.summary["fund_count"] == 3
        # VFIFX is target-date.
        assert result.summary["target_date_count"] == 1

    def test_extract_ticker_helper(self):
        t, n = rf._extract_ticker_from_name_cell(
            "Vanguard Institutional Index Fund Institutional Plus Shares (VIIIX)"
        )
        assert t == "VIIIX"
        assert n == "Vanguard Institutional Index Fund Institutional Plus Shares"
        assert rf._extract_ticker_from_name_cell("")[0] == ""
        # Ticker shape filter: free-form trailing parens are not tickers.
        t, _ = rf._extract_ticker_from_name_cell("Some Fund (no comma here)")
        assert t == ""
