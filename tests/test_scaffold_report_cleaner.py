"""Tests for scaffold/report_cleaner.py.

Covers:
  * Internal/debug section removal (history, judge_decision, ...).
  * Heading and paragraph deduplication.
  * Decision Summary card injection (top of report, valid table syntax).
  * Conflict detection between final HOLD and bullish/bearish bodies.
  * Markdown table repair when separator row is missing.
  * Synthetic Markdown end-to-end pipeline.
  * Pass-through behaviour on empty / malformed input (defensive).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = REPO_ROOT / "scaffold"
sys.path.insert(0, str(SCAFFOLD))

import report_cleaner  # noqa: E402


# ---------------------------------------------------------------------------
# Internal section removal
# ---------------------------------------------------------------------------


def test_strip_internal_sections_removes_history_and_judge_decision():
    md = (
        "# Report\n\n"
        "## Market analyst report\n\nbody1\n\n"
        "## history\n\nlots of debug spew\n\n"
        "## judge_decision\n\nraw judge text\n\n"
        "## Final\n\ndone\n"
    )
    cleaned, removed = report_cleaner.strip_internal_sections(md)
    assert "history" not in cleaned.lower().split("##")[0]  # removed from H2 list
    assert "judge_decision" not in cleaned
    # The named sub-headings are gone.
    titles = {t.strip() for t in removed}
    assert "history" in titles
    assert "judge_decision" in titles
    # Surviving content is intact.
    assert "Market analyst report" in cleaned
    assert "## Final" in cleaned


def test_strip_internal_keeps_unrelated_content():
    md = "# Title\n\n## Market analyst report\n\nbody\n"
    cleaned, removed = report_cleaner.strip_internal_sections(md)
    assert removed == []
    assert cleaned.strip() == md.strip()


def test_strip_internal_sections_handles_messages_dump():
    md = (
        "# Title\n\n"
        "## Decision\n\nBuy\n\n"
        "## messages\n\n```\nHumanMessage(...)\nAIMessage(...)\n```\n\n"
        "## News report\n\n- positive\n"
    )
    cleaned, removed = report_cleaner.strip_internal_sections(md)
    assert "messages" in [r.lower() for r in removed]
    assert "HumanMessage" not in cleaned
    assert "News report" in cleaned


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------


def test_deduplicate_sections_drops_repeated_heading():
    md = (
        "# Title\n\n"
        "## Market analyst report\n\nfirst version\n\n"
        "## Market analyst report\n\nsecond duplicate\n"
    )
    cleaned, dropped = report_cleaner.deduplicate_sections(md)
    assert dropped, "expected a duplicate to be dropped"
    # Only one heading remains.
    assert cleaned.count("## Market analyst report") == 1


def test_deduplicate_keeps_distinct_sections():
    md = (
        "# Title\n\n"
        "## Market analyst report\n\nx\n\n"
        "## News report\n\ny\n"
    )
    cleaned, dropped = report_cleaner.deduplicate_sections(md)
    assert dropped == []
    assert "Market analyst report" in cleaned
    assert "News report" in cleaned


def test_deduplicate_replaces_short_with_longer_version():
    md = (
        "# T\n\n"
        "## News report\n\nshort\n\n"
        "## News report\n\n" + ("longer body " * 50) + "\n"
    )
    cleaned, dropped = report_cleaner.deduplicate_sections(md)
    assert dropped
    assert "longer body" in cleaned


def test_dedupe_adjacent_paragraphs_within_section():
    md = (
        "# T\n\n"
        "## Market analyst report\n\n"
        "Same para.\n\nSame para.\n\nDifferent.\n"
    )
    cleaned, _ = report_cleaner.deduplicate_sections(md)
    assert cleaned.count("Same para.") == 1
    assert "Different." in cleaned


# ---------------------------------------------------------------------------
# Signal extraction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("BUY", "BUY"),
        ("Strong Buy with high conviction", "BUY"),
        ("Sell — weak fundamentals", "SELL"),
        ("HOLD for now", "HOLD"),
        ("neutral / wait and see", "HOLD"),
        ("", "UNKNOWN"),
    ],
)
def test_normalize_signal(text, expected):
    assert report_cleaner.normalize_signal(text) == expected


def test_extract_signal_from_decision_dict():
    assert report_cleaner.extract_signal_from_decision({"signal": "Buy"}) == "BUY"
    assert (
        report_cleaner.extract_signal_from_decision({"recommendation": "Sell"})
        == "SELL"
    )
    assert report_cleaner.extract_signal_from_decision({"foo": "bar"}) == "UNKNOWN"


def test_extract_signal_from_decision_string():
    assert report_cleaner.extract_signal_from_decision("HOLD") == "HOLD"


# ---------------------------------------------------------------------------
# Conflict detection
# ---------------------------------------------------------------------------


def test_find_conflicting_signals_flags_buy_under_hold():
    sections = {
        "Market analyst report": "Strong buy opportunity, accumulate aggressively.",
        "News report": "Neutral coverage.",
    }
    conflicts = report_cleaner.find_conflicting_signals("HOLD", sections)
    assert len(conflicts) == 1
    name, snippet = conflicts[0]
    assert name == "Market analyst report"
    assert "buy" in snippet.lower()


def test_find_conflicting_signals_flags_sell_under_buy():
    sections = {
        "Risk team": "We see significant downside; recommend sell.",
    }
    conflicts = report_cleaner.find_conflicting_signals("BUY", sections)
    assert len(conflicts) == 1
    assert "sell" in conflicts[0][1].lower()


def test_find_conflicting_signals_unknown_returns_empty():
    sections = {"News": "Buy! Sell!"}
    assert report_cleaner.find_conflicting_signals("UNKNOWN", sections) == []


# ---------------------------------------------------------------------------
# Markdown table repair
# ---------------------------------------------------------------------------


def test_repair_markdown_tables_inserts_separator():
    md = (
        "Some text\n\n"
        "| Field | Value |\n"
        "| Ticker | UNH |\n"
        "| Signal | HOLD |\n\n"
        "More text\n"
    )
    repaired, n = report_cleaner.repair_markdown_tables(md)
    assert n == 1
    assert "|---|---|" in repaired


def test_repair_markdown_tables_leaves_valid_tables_alone():
    md = "| a | b |\n|---|---|\n| 1 | 2 |\n"
    repaired, n = report_cleaner.repair_markdown_tables(md)
    assert n == 0
    assert repaired == md


# ---------------------------------------------------------------------------
# Decision Summary card
# ---------------------------------------------------------------------------


def test_render_decision_summary_includes_table_and_signal():
    summary = {
        "ticker": "UNH",
        "trade_date": "2025-01-15",
        "final_signal": "HOLD",
        "confidence": 64,
        "status": "Watchlist",
        "bullish_factors": ["Healthy margin"],
        "bearish_factors": ["DOJ probe overhang"],
        "conflicts": [
            {"section": "Trader plan", "snippet": "Strong buy at $470."},
        ],
        "disclaimer": report_cleaner.RESEARCH_DISCLAIMER,
    }
    md = report_cleaner.render_decision_summary_markdown(summary)
    assert "## Decision Summary" in md
    assert "| Field | Value |" in md
    assert "|---|---|" in md
    assert "`UNH`" in md
    assert "**`HOLD`**" in md
    assert "Conflicting signals detected" in md
    assert "Strong buy at $470" in md
    assert report_cleaner.RESEARCH_DISCLAIMER in md


# ---------------------------------------------------------------------------
# End-to-end pipeline
# ---------------------------------------------------------------------------


SYNTHETIC_REPORT = """# TradingAgents report — UNH @ 2025-01-15

> Education / research only.

## Run metadata

- Provider: `openai`

## Market analyst report

Strong buy opportunity, healthy margin, accumulate aggressively.

## Market analyst report

Strong buy opportunity, healthy margin, accumulate aggressively.

## history

[debug spew] HumanMessage(content=...) AIMessage(content=...)

## judge_decision

raw judge text dump that should not be in the user-facing report.

## News report

Neutral coverage of recent earnings beat.

## Risk judge — final trade decision

Final decision: HOLD pending DOJ overhang.

## messages

```
HumanMessage(...)
```
"""


def test_clean_report_full_pipeline():
    result = report_cleaner.clean_report(
        SYNTHETIC_REPORT,
        ticker="UNH",
        trade_date="2025-01-15",
        decision="HOLD pending overhang",
        sections={
            "Market analyst report": (
                "Strong buy opportunity, healthy margin, accumulate aggressively."
            ),
            "News report": "Neutral coverage.",
            "Risk judge": "Final decision: HOLD.",
        },
        trade_plan={"confidence": 64, "status": "Watchlist"},
    )
    assert isinstance(result, report_cleaner.CleanResult)
    md = result.markdown

    # Decision Summary up top, before the original sections.
    decision_idx = md.find("## Decision Summary")
    market_idx = md.find("## Market analyst report")
    assert decision_idx > 0, "Decision Summary should be present"
    assert market_idx > decision_idx, "Decision Summary should come before report body"

    # Internal sections are gone.
    assert "judge_decision" not in md
    assert "## history" not in md
    assert "## messages" not in md
    assert "HumanMessage" not in md

    # Duplicate Market analyst report is collapsed.
    assert md.count("## Market analyst report") == 1

    # Conflict detection: final is HOLD, body says BUY.
    assert "Conflicting signals detected" in md

    # Final summary uses a real Markdown table.
    assert "| Field | Value |" in md
    assert "|---|---|" in md

    # Confidence + status surfaced.
    assert "64/100" in md
    assert "Watchlist" in md

    # Disclaimer present.
    assert report_cleaner.RESEARCH_DISCLAIMER in md

    # Diagnostics describe what was done.
    assert any("Decision Summary" in d for d in result.diagnostics)
    assert any("internal" in d.lower() for d in result.diagnostics)
    assert any("dedup" in d.lower() or "duplicat" in d.lower()
               for d in result.diagnostics)


def test_clean_report_no_conflicts_when_aligned():
    md = (
        "# T\n\n"
        "## Market analyst report\n\nStrong buy, accumulate.\n"
    )
    result = report_cleaner.clean_report(
        md,
        ticker="X",
        trade_date="2025-01-01",
        decision="BUY",
        sections={"Market analyst report": "Strong buy, accumulate."},
    )
    assert "Conflicting signals detected" not in result.markdown
    assert result.summary["final_signal"] == "BUY"


def test_clean_report_handles_empty_input():
    assert report_cleaner.clean_report("").markdown == ""
    assert report_cleaner.clean_report("").diagnostics == []


def test_clean_report_handles_non_string_input():
    # Defensive — must not raise.
    result = report_cleaner.clean_report(None)  # type: ignore[arg-type]
    assert result.markdown == ""


def test_clean_report_chinese_passthrough_left_to_language_guard():
    """The cleaner should not mangle Chinese — that's the language
    guard's job. We only verify the cleaner doesn't drop the
    surrounding structure when CJK is present."""
    md = (
        "# Title\n\n"
        "## Market analyst report\n\n买入信号 strong buy\n\n"
        "## judge_decision\n\n这是内部内容\n"
    )
    result = report_cleaner.clean_report(
        md,
        ticker="X",
        trade_date="2025-01-01",
        decision="HOLD",
        sections={"Market analyst report": "买入信号 strong buy"},
    )
    # Internal section is still removed.
    assert "judge_decision" not in result.markdown
    # Surrounding content (including the CJK passage) is preserved
    # for the language guard to handle.
    assert "买入信号" in result.markdown


def test_phase0_provenance_metadata_present():
    """Phase-0 hardening: the cleaner must declare itself as a
    presentation layer and point at the JSON sidecars as canonical."""
    md = "# T\n\n## Market analyst report\n\nBuy.\n"
    result = report_cleaner.clean_report(
        md, ticker="UNH", trade_date="2026-05-01",
        decision="BUY",
    )
    assert result.provenance["source_of_truth"] == "json_sidecars"
    assert result.provenance["cleaner_ran"] is True
    assert result.provenance["ticker"] == "UNH"
    # Inline Markdown banner is also present so a human reader is
    # aware the markdown is presentation-only.
    assert "report_cleaner" in result.markdown
    assert "presentation" in result.markdown.lower()


def test_phase0_provenance_when_input_empty():
    result = report_cleaner.clean_report(
        "", ticker="X", trade_date="2026-05-01",
    )
    assert result.provenance["source_of_truth"] == "json_sidecars"
    assert result.provenance["cleaner_ran"] is False
