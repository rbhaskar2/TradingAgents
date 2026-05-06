"""Unit tests for the beginner Options Tutorial integration.

These tests verify that:
  * the standalone tutorial module renders the required sections,
  * Markdown output (beginner mode ON) contains the tutorial text,
    metric hints, action items, and the decision checklist,
  * Markdown output (beginner mode OFF) drops the tutorial body but
    still keeps the general action items as an educational guardrail,
  * JSON output exposes the beginner block when requested,
  * the web UI's INDEX_HTML and build_command honor the beginner flag.

All tests are offline — no LLM, no network, no yfinance. The shared
``MockProvider`` mirrors the one used in ``test_options_analyzer.py``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = REPO_ROOT / "scaffold"
sys.path.insert(0, str(SCAFFOLD))

import options_analyzer as oa  # noqa: E402
import options_tutorial as ot  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _quote(strike, mid, *, vol=200, oi=1500, iv=0.4):
    bid = max(0.0, mid - 0.05)
    ask = mid + 0.05
    return oa.OptionQuote(
        strike=float(strike),
        last_price=mid,
        bid=round(bid, 4),
        ask=round(ask, 4),
        mid=round(mid, 4),
        implied_vol=iv,
        volume=vol,
        open_interest=oi,
        in_the_money=False,
        contract_symbol=None,
    )


class MockProvider:
    name = "mock"

    def list_expirations(self, ticker):
        return ["2026-05-15", "2026-05-22", "2026-06-19"]

    def get_underlying_price(self, ticker):
        return 500.0

    def get_chain(self, ticker, expiration):
        return oa.OptionsChain(
            ticker=ticker,
            expiration=expiration,
            calls=[
                _quote(490, 15.0, vol=400, oi=2000),
                _quote(500, 9.0, vol=900, oi=3000),
                _quote(510, 4.5, vol=600, oi=1800),
                _quote(520, 2.0, vol=300, oi=1200),
                _quote(530, 0.8, vol=150, oi=600),
            ],
            puts=[
                _quote(470, 1.0, vol=200, oi=1100),
                _quote(480, 2.5, vol=350, oi=1400),
                _quote(490, 5.5, vol=500, oi=1900),
                _quote(500, 9.5, vol=700, oi=2200),
                _quote(510, 15.0, vol=400, oi=1700),
            ],
        )


# ---------------------------------------------------------------------------
# Tutorial module — standalone rendering
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestTutorialModule:
    def test_required_glossary_topics(self):
        titles = {sec["title"] for sec in ot.TUTORIAL_SECTIONS}
        # Each beginner topic from the requirements must be present.
        for required in (
            "Calls and puts",
            "Strike price",
            "Expiration",
            "Premium",
            "Bid / ask spread",
            "Open interest (OI)",
            "Volume",
            "Implied volatility (IV) and the expected move",
            "Covered calls",
            "Cash-secured puts",
            "Assignment risk",
            "Why options can lose money quickly",
        ):
            assert required in titles, f"missing tutorial topic: {required}"

    def test_panel_sections_have_content(self):
        assert ot.BEFORE_YOU_RUN, "Before-you-run list must not be empty"
        assert ot.HOW_TO_READ_THE_REPORT, "How-to-read list must not be empty"
        assert ot.WHAT_NOT_TO_DO, "What-not-to-do list must not be empty"

    def test_checklist_topics(self):
        joined = " ".join(ot.BEGINNER_CHECKLIST).lower()
        for topic in (
            "explain the strategy",
            "liquidity",
            "spread",
            "maximum loss",
            "earnings",
            "position size",
            "paper-trade",
            "assignment",
        ):
            assert topic in joined, f"checklist missing topic: {topic}"

    def test_action_items_have_required_buckets(self):
        for bucket in (
            "general",
            "expected_move",
            "liquidity",
            "covered_call",
            "cash_secured_put",
            "unusual_activity",
            "data_unavailable",
        ):
            assert bucket in ot.ACTION_ITEMS, f"missing bucket: {bucket}"
            assert ot.ACTION_ITEMS[bucket], f"empty bucket: {bucket}"
            for item in ot.ACTION_ITEMS[bucket]:
                assert item.startswith("Action item:"), (
                    f"action item must start with marker: {item!r}"
                )

    def test_metric_hints_cover_each_metric(self):
        for metric in (
            "expected_move",
            "put_call_ratio",
            "liquidity_score",
            "bid_ask_spread",
            "open_interest",
            "volume",
            "premium_yield",
            "breakeven",
            "annualized_yield",
            "iv",
            "vol_oi_ratio",
        ):
            hint = ot.metric_hint(metric)
            assert hint, f"missing hint for {metric}"
            assert len(hint) > 30, f"hint too short for {metric}"

    def test_render_tutorial_markdown_has_required_sections(self):
        md = ot.render_tutorial_markdown()
        assert ot.TUTORIAL_TITLE in md
        assert "## Plain-English glossary" in md
        assert "## Before you run the analyzer" in md
        assert "## How to read the report" in md
        assert "## What NOT to do" in md
        # Must NOT recommend any specific contract.
        assert "buy this option" not in md.lower()

    def test_render_checklist_markdown(self):
        md = ot.render_checklist_markdown()
        assert "## Beginner Decision Checklist" in md
        # Markdown task-list items
        assert "- [ ] " in md
        # All checklist points are present
        for item in ot.BEGINNER_CHECKLIST:
            assert item in md

    def test_render_html_panel_is_safe(self):
        html = ot.render_html_panel()
        assert "<dl class=\"glossary\">" in html
        assert "Beginner decision checklist" in html or "checklist" in html.lower()
        # Disclaimer appears in panel.
        assert "research only" in html.lower()


# ---------------------------------------------------------------------------
# Markdown rendering — beginner ON / OFF
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestMarkdownBeginnerMode:
    def test_beginner_on_includes_tutorial_and_checklist(self):
        result = oa.analyze("NVDA", as_of="2026-05-05", provider=MockProvider())
        md = oa.render_markdown(result, beginner=True)
        # Banner
        assert "Beginner mode is ON" in md
        # Tutorial title pulled from the tutorial module
        assert ot.TUTORIAL_TITLE in md
        # Glossary headings
        assert "Calls and puts" in md
        assert "Assignment risk" in md
        # Decision checklist
        assert "## Beginner Decision Checklist" in md
        assert "- [ ] " in md
        # Sections that appear in beginner panel
        assert "## Before you run the analyzer" in md
        assert "## What NOT to do" in md
        # No language that recommends a specific trade
        assert "buy this option" not in md.lower()
        assert "sell this option" not in md.lower()

    def test_beginner_off_drops_tutorial_but_keeps_action_items(self):
        result = oa.analyze("NVDA", as_of="2026-05-05", provider=MockProvider())
        md = oa.render_markdown(result, beginner=False)
        assert "Beginner mode is ON" not in md
        assert ot.TUTORIAL_TITLE not in md
        # The general action-items section remains as a guardrail.
        assert "## Action items (research-only)" in md
        assert "Paper trade first" in md or "paper trade first" in md.lower()
        # No checklist when beginner is off.
        assert "## Beginner Decision Checklist" not in md

    def test_metric_hints_appear_inside_each_section(self):
        result = oa.analyze("NVDA", as_of="2026-05-05", provider=MockProvider())
        md = oa.render_markdown(result, beginner=True)
        # Expected move hint
        assert ot.METRIC_HINTS["expected_move"][:40] in md
        # Put/call hint
        assert ot.METRIC_HINTS["put_call_ratio"][:40] in md
        # Liquidity score hint
        assert ot.METRIC_HINTS["liquidity_score"][:40] in md
        # Premium yield hint (in covered-call / CSP sections)
        assert ot.METRIC_HINTS["premium_yield"][:40] in md
        # Breakeven hint
        assert ot.METRIC_HINTS["breakeven"][:40] in md

    def test_action_items_appear_in_relevant_sections(self):
        result = oa.analyze("NVDA", as_of="2026-05-05", provider=MockProvider())
        md = oa.render_markdown(result, beginner=True)
        assert "Action item: Avoid illiquid contracts" in md
        assert "Action item: Only sell covered calls" in md
        assert "Action item: Keep the full strike" in md
        assert "Action item: Paper trade first" in md

    def test_candidates_labeled_review_not_buy(self):
        result = oa.analyze("NVDA", as_of="2026-05-05", provider=MockProvider())
        md = oa.render_markdown(result, beginner=True)
        assert "candidates to review" in md.lower()
        # Must not say "buy" in a directive way for any candidate row.
        # "buy the stock" appears in the cash-secured put explanation,
        # which is fine — but no "buy this contract" or similar.
        assert "buy this option" not in md.lower()
        assert "buy this contract" not in md.lower()

    def test_data_unavailable_still_includes_action_items_and_checklist(self):
        class Dead:
            name = "dead"

            def list_expirations(self, t):
                return []

            def get_underlying_price(self, t):
                return None

            def get_chain(self, t, e):
                return oa.OptionsChain(
                    ticker=t, expiration=e, calls=[], puts=[],
                )

        result = oa.analyze("ZZZZ", provider=Dead())
        md = oa.render_markdown(result, beginner=True)
        assert "data unavailable" in md.lower()
        assert "Action item:" in md
        assert "## Beginner Decision Checklist" in md


# ---------------------------------------------------------------------------
# JSON rendering — beginner block
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestJsonBeginnerBlock:
    def test_beginner_on_emits_block(self):
        result = oa.analyze("X", as_of="2026-05-05", provider=MockProvider())
        payload = json.loads(oa.render_json(result, beginner=True))
        assert "beginner" in payload
        b = payload["beginner"]
        for key in (
            "intro", "sections", "before_you_run", "how_to_read_the_report",
            "what_not_to_do", "metric_hints", "action_items",
            "decision_checklist",
        ):
            assert key in b, f"missing JSON beginner key: {key}"
        # Spot-check a metric hint round-trips.
        assert "expected_move" in b["metric_hints"]

    def test_beginner_off_omits_block(self):
        result = oa.analyze("X", as_of="2026-05-05", provider=MockProvider())
        payload = json.loads(oa.render_json(result, beginner=False))
        assert "beginner" not in payload


# ---------------------------------------------------------------------------
# CLI / web-UI integration
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRunCliBeginner:
    def test_run_cli_default_writes_tutorial(self, tmp_path: Path):
        out = oa.run_cli(
            "NVDA", tmp_path,
            expiration="nearest",
            strategies=list(oa.ALLOWED_STRATEGIES),
            provider=MockProvider(),
            top_n=3,
        )
        md = Path(out["md_path"]).read_text(encoding="utf-8")
        assert "Beginner mode is ON" in md
        assert "## Beginner Decision Checklist" in md

    def test_run_cli_no_beginner_flag(self, tmp_path: Path):
        out = oa.run_cli(
            "NVDA", tmp_path,
            expiration="nearest",
            strategies=list(oa.ALLOWED_STRATEGIES),
            provider=MockProvider(),
            top_n=3,
            beginner=False,
        )
        md = Path(out["md_path"]).read_text(encoding="utf-8")
        assert "Beginner mode is ON" not in md
        assert "## Beginner Decision Checklist" not in md
        # Action items still appear.
        assert "## Action items (research-only)" in md


@pytest.mark.unit
class TestRunOneGoBeginnerFlag:
    def test_parser_has_no_beginner_flag(self):
        sys.path.insert(0, str(SCAFFOLD))
        import run_one_go

        parser = run_one_go.build_parser()
        args = parser.parse_args(["options", "NVDA", "--no-beginner"])
        assert args.no_beginner is True
        args2 = parser.parse_args(["options", "NVDA"])
        assert args2.no_beginner is False


@pytest.mark.unit
class TestWebUiTutorialPanel:
    def test_index_html_has_tutorial_placeholder(self):
        sys.path.insert(0, str(SCAFFOLD))
        import web_app

        # The placeholder is replaced at request time by render_html_panel().
        assert "__OPTIONS_TUTORIAL_HTML__" in web_app.INDEX_HTML
        # Beginner-mode toggle exists in the form, defaulting on.
        assert 'name="beginner"' in web_app.INDEX_HTML
        assert "Beginner mode" in web_app.INDEX_HTML
        # Toggle is checked by default.
        assert 'id="options-beginner"' in web_app.INDEX_HTML
        assert 'value="1" checked' in web_app.INDEX_HTML

    def test_build_command_default_passes_beginner(self, tmp_path: Path):
        sys.path.insert(0, str(SCAFFOLD))
        import web_app

        cmd = web_app.build_command(
            {
                "mode": "options",
                "depth": "lite",
                "provider": "ollama",
                "trade_date": "2026-05-05",
                "deep_model": "gpt-oss:20b",
                "quick_model": "gpt-oss:20b",
                "dry_run": False,
                "tickers": ["NVDA"],
                "language": "English",
                "language_guard": "warn",
                "expiration": "nearest",
                "strategies": ["covered_call"],
                # beginner key omitted -> default ON -> no flag forwarded
            },
            csv_path=None,
            output_dir=tmp_path,
        )
        assert "--no-beginner" not in cmd

    def test_build_command_opt_out(self, tmp_path: Path):
        sys.path.insert(0, str(SCAFFOLD))
        import web_app

        cmd = web_app.build_command(
            {
                "mode": "options",
                "depth": "lite",
                "provider": "ollama",
                "trade_date": "2026-05-05",
                "deep_model": "gpt-oss:20b",
                "quick_model": "gpt-oss:20b",
                "dry_run": False,
                "tickers": ["NVDA"],
                "language": "English",
                "language_guard": "warn",
                "expiration": "nearest",
                "strategies": ["covered_call"],
                "beginner": False,
            },
            csv_path=None,
            output_dir=tmp_path,
        )
        assert "--no-beginner" in cmd
