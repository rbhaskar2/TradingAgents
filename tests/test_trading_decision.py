"""Deterministic tests for the Trading Decision Layer.

These tests must run with no network access and no LLM API keys. They
construct synthetic agent reports / final-state shapes and assert that
the planner, risk manager, and renderers behave as documented.

Covered:
  * Signal extraction from structured + free-text decisions.
  * Confidence scoring and label thresholds.
  * Missing-price gating → ``Needs data`` and zero recommended size.
  * Reward/risk threshold demoting Buy → Watchlist.
  * Disagreement penalty and stale-data penalty.
  * JSON/Markdown rendering shape.
  * run_one_go CLI wiring (``--no-trade-plan``, knob plumbing) and
    run.py dry-run echoing the new ``trading_decision`` block.
  * No order-placement code paths exist (read-only guarantee).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = REPO_ROOT / "scaffold"
sys.path.insert(0, str(SCAFFOLD))

from trading_decision import (  # noqa: E402  — sys.path tweak above
    DISCLAIMER,
    DecisionConfig,
    SIGNAL_AVOID,
    SIGNAL_BUY,
    SIGNAL_HOLD,
    SIGNAL_STRONG_BUY,
    SIGNAL_TRIM,
    SIGNAL_WATCHLIST,
    STATUS_DO_NOT_TRADE,
    STATUS_NEEDS_DATA,
    STATUS_TRADE,
    STATUS_WATCHLIST,
    VALID_SIGNALS,
    _extract_decision_signal,
    _normalize_signal_string,
    build_trade_plan,
    decision_from_run_payload,
    render_markdown_card,
    run_backtest,
    write_trade_plan,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _bullish_reports(price: float = 100.0) -> dict:
    """Synthetic bullish-leaning report bundle."""
    return {
        "market_report": (
            "## Market read\n"
            f"- Trend is up; price near `${price:.2f}`.\n"
            "- Above 50d/200d MAs.\n"
            "- Buy on pullbacks.\n"
            "Volume confirms."
        ) * 5,  # length boost for confidence scoring
        "fundamentals_report": (
            "**Strong revenue growth**\n"
            "- Buybacks announced.\n"
            "- Earnings next quarter.\n"
            "Buy thesis intact."
        ) * 5,
        "investment_plan": (
            "Plan to BUY into strength. Entry near current. Buy buy buy."
        ) * 5,
        "trader_investment_plan": (
            "Trader recommends BUY. Holding period ~1 month. Buy plan."
        ) * 5,
        "final_trade_decision": (
            "Risk judge: BUY. Position sizing: standard. Buy approved."
        ) * 5,
    }


# ---------------------------------------------------------------------------
# Signal extraction
# ---------------------------------------------------------------------------


def test_normalize_signal_string_handles_canonical_labels():
    assert _normalize_signal_string("Strong Buy") == SIGNAL_STRONG_BUY
    assert _normalize_signal_string("BUY") == SIGNAL_BUY
    assert _normalize_signal_string("Watchlist") == SIGNAL_WATCHLIST
    assert _normalize_signal_string("HOLD") == SIGNAL_HOLD
    assert _normalize_signal_string("Trim") == SIGNAL_TRIM
    assert _normalize_signal_string("Avoid") == SIGNAL_AVOID
    assert _normalize_signal_string("Sell") == SIGNAL_TRIM
    assert _normalize_signal_string("Do not trade") == SIGNAL_AVOID
    assert _normalize_signal_string("") == ""


def test_normalize_signal_string_finds_label_in_freeform():
    assert _normalize_signal_string(
        "After review, we recommend a STRONG BUY on the catalyst."
    ) == SIGNAL_STRONG_BUY


def test_extract_decision_signal_from_structured_dict():
    assert _extract_decision_signal({"signal": "Buy"}) == SIGNAL_BUY
    assert _extract_decision_signal({"recommendation": "Watchlist"}) == SIGNAL_WATCHLIST
    assert _extract_decision_signal({"final_trade_decision": "Avoid"}) == SIGNAL_AVOID


def test_extract_decision_signal_from_free_text():
    assert _extract_decision_signal("Final: Strong Buy on this idea.") == SIGNAL_STRONG_BUY


def test_extract_decision_signal_empty():
    assert _extract_decision_signal(None) == ""
    assert _extract_decision_signal({}) == ""


# ---------------------------------------------------------------------------
# Risk gates
# ---------------------------------------------------------------------------


def test_missing_price_gates_to_needs_data():
    """Rule 1: no current price ⇒ Needs data, zero size, zero risk."""
    plan = build_trade_plan(
        ticker="ZZZZ",
        trade_date="2026-05-01",
        reports={"final_trade_decision": "Strong Buy"},
        decision={"signal": "Strong Buy"},
        current_price=None,
        run_date=date(2026, 5, 1),
    )
    assert plan["status"] == STATUS_NEEDS_DATA
    assert plan["max_position_pct"] == 0.0
    assert plan["max_risk_per_trade_pct"] == 0.0
    assert plan["reward_risk_ratio"] is None
    assert plan["entry_zone"] is None
    assert plan["no_orders_placed"] is True
    assert any("No current/reference price" in n for n in plan["risk_manager_notes"])


def _structured_simulation(price: float = 100.0) -> dict:
    """Helper: a Monte Carlo block with valid 1-month percentile bands."""
    return {
        "inputs": {"last_price": price, "annual_vol": 0.30},
        "horizons": {
            "1_month": {
                "data_available": True,
                "trading_days": 21,
                "scenarios": {"bear": price * 0.9, "base": price, "bull": price * 1.15},
                "percentiles": {
                    "p5": price * 0.85, "p25": price * 0.95,
                    "p50": price, "p75": price * 1.10,
                    "p95": price * 1.20,
                },
            },
        },
    }


def test_high_confidence_buy_with_good_rr_is_trade_candidate():
    plan = build_trade_plan(
        ticker="AAA",
        trade_date="2026-05-01",
        reports=_bullish_reports(100.0),
        decision={"signal": "Strong Buy"},
        current_price=100.0,
        simulation=_structured_simulation(100.0),
        run_date=date(2026, 5, 1),
        config=DecisionConfig(min_reward_risk=1.5),
    )
    assert plan["signal"] == SIGNAL_STRONG_BUY
    assert plan["status"] == STATUS_TRADE
    assert plan["reward_risk_ratio"] is not None
    assert plan["reward_risk_ratio"] >= 1.5
    assert plan["max_position_pct"] > 0
    assert plan["max_risk_per_trade_pct"] > 0
    assert plan["risk_reward_status"] == "structured"


def test_buy_with_insufficient_reward_risk_demotes_to_watchlist():
    """Rule 4: a Buy with R:R below threshold becomes Watchlist."""
    cfg = DecisionConfig(min_reward_risk=10.0)  # impossible R:R
    plan = build_trade_plan(
        ticker="BBB",
        trade_date="2026-05-01",
        reports=_bullish_reports(100.0),
        decision={"signal": "Strong Buy"},
        current_price=100.0,
        run_date=date(2026, 5, 1),
        config=cfg,
    )
    assert plan["signal"] == SIGNAL_WATCHLIST
    assert plan["status"] == STATUS_WATCHLIST


def test_disagreement_penalty_applied_to_confidence():
    """Rule 3: explicit bull/bear disagreement subtracts from confidence."""
    reports = _bullish_reports(100.0)
    # Inject a clearly disagreeing debate state.
    reports["investment_debate_state"] = {
        "bull_history": "We should buy this. Buy buy buy.",
        "bear_history": "We should sell this. Sell sell sell.",
        "judge_decision": "Buy mostly.",
    }
    reports["risk_debate_state"] = {
        "risky_history": "Sell short here.",
        "safe_history": "Buy carefully.",
        "neutral_history": "Hold and wait.",
    }
    cfg = DecisionConfig(disagreement_penalty=20)
    plan_dis = build_trade_plan(
        ticker="DIS",
        trade_date="2026-05-01",
        reports=reports,
        decision={"signal": "Buy"},
        current_price=100.0,
        run_date=date(2026, 5, 1),
        config=cfg,
    )
    plan_clean = build_trade_plan(
        ticker="DIS",
        trade_date="2026-05-01",
        reports=_bullish_reports(100.0),
        decision={"signal": "Buy"},
        current_price=100.0,
        run_date=date(2026, 5, 1),
        config=cfg,
    )
    assert plan_dis["agent_agreement"]["label"] in ("disagree", "mixed")
    assert plan_dis["confidence"] < plan_clean["confidence"]


def test_stale_data_penalty_applied():
    """Rule 2: data older than ~14 days takes a confidence hit."""
    cfg = DecisionConfig(stale_data_penalty=20)
    today = date(2026, 5, 1)
    fresh_plan = build_trade_plan(
        ticker="STA",
        trade_date=today.isoformat(),
        reports=_bullish_reports(100.0),
        decision={"signal": "Buy"},
        current_price=100.0,
        run_date=today,
        config=cfg,
    )
    stale_date = (today - timedelta(days=60)).isoformat()
    stale_plan = build_trade_plan(
        ticker="STA",
        trade_date=stale_date,
        reports=_bullish_reports(100.0),
        decision={"signal": "Buy"},
        current_price=100.0,
        run_date=today,
        config=cfg,
    )
    assert fresh_plan["data_freshness"]["status"] in ("fresh", "recent")
    assert stale_plan["data_freshness"]["status"] == "stale"
    assert stale_plan["confidence"] < fresh_plan["confidence"]
    assert any("stale" in n.lower() for n in stale_plan["risk_manager_notes"])


def test_position_and_risk_caps_never_exceed_config():
    cfg = DecisionConfig(max_position_pct=2.5, max_risk_per_trade_pct=0.4)
    plan = build_trade_plan(
        ticker="CAP",
        trade_date="2026-05-01",
        reports=_bullish_reports(100.0),
        decision={"signal": "Strong Buy"},
        current_price=100.0,
        run_date=date(2026, 5, 1),
        config=cfg,
    )
    assert plan["max_position_pct"] <= 2.5
    assert plan["max_risk_per_trade_pct"] <= 0.4


def test_phase0_no_regex_price_extraction_from_reports():
    """Phase-0 hardening: when no structured price source is provided,
    the planner MUST NOT mine a number out of agent prose. The plan
    falls to ``Needs data`` even if the report mentions ``$100`` etc."""
    plan = build_trade_plan(
        ticker="REGX",
        trade_date="2026-05-01",
        reports={
            "market_report": "The stock is trading at $123.45 today, lots of volume.",
            "final_trade_decision": "Strong Buy near $123.45",
        },
        decision={"signal": "Strong Buy"},
        current_price=None,
        alpaca=None,
        simulation=None,
        run_date=date(2026, 5, 1),
    )
    assert plan["current_price"] is None
    assert plan["reference_price_source"] == "none"
    assert plan["status"] == STATUS_NEEDS_DATA
    assert plan["entry_zone"] is None


def test_phase0_heuristic_rr_demotes_buy_to_watchlist():
    """Phase-0 hardening: when stop/target come from the default
    bracket (no simulation, no structured zones), the plan must NOT be
    a Trade candidate by default — even with high confidence."""
    plan = build_trade_plan(
        ticker="HRR",
        trade_date="2026-05-01",
        reports=_bullish_reports(100.0),
        decision={"signal": "Strong Buy"},
        current_price=100.0,
        simulation=None,
        run_date=date(2026, 5, 1),
        config=DecisionConfig(min_reward_risk=1.5),
    )
    assert plan["risk_reward_status"] == "heuristic"
    assert plan["status"] == STATUS_WATCHLIST
    assert any("heuristic" in n.lower() for n in plan["risk_manager_notes"])


def test_phase0_heuristic_rr_can_be_opted_in():
    plan = build_trade_plan(
        ticker="HRR2",
        trade_date="2026-05-01",
        reports=_bullish_reports(100.0),
        decision={"signal": "Strong Buy"},
        current_price=100.0,
        simulation=None,
        run_date=date(2026, 5, 1),
        config=DecisionConfig(
            min_reward_risk=1.5, allow_heuristic_rr_for_trade=True,
        ),
    )
    # Caller has explicitly opted in to heuristic R:R for trade
    # candidacy — gate should NOT demote.
    assert plan["risk_reward_status"] == "heuristic"
    assert plan["status"] == STATUS_TRADE


def test_phase0_structured_rr_when_simulation_provides_percentiles():
    plan = build_trade_plan(
        ticker="SRR",
        trade_date="2026-05-01",
        reports=_bullish_reports(100.0),
        decision={"signal": "Buy"},
        current_price=100.0,
        simulation=_structured_simulation(100.0),
        run_date=date(2026, 5, 1),
    )
    assert plan["risk_reward_status"] == "structured"


def test_phase0_confidence_is_not_affected_by_verbose_prose():
    """Phase-0 hardening: confidence is built from structured signals
    only. A short report and a verbose report with the same structured
    decision must yield the same confidence."""
    short_reports = {
        "market_report": "trend up",
        "final_trade_decision": "Buy",
    }
    verbose_reports = {
        # Same structural content, just much longer prose. Confidence
        # MUST NOT increase just because the LLM kept talking.
        "market_report": ("trend up. " * 200),
        "fundamentals_report": ("strong buy thesis. " * 200),
        "investment_plan": ("plan to buy. " * 200),
        "trader_investment_plan": ("buy. " * 200),
        "final_trade_decision": ("Buy approved. " * 200),
    }
    common_kwargs = dict(
        ticker="VRB",
        trade_date="2026-05-01",
        decision={"signal": "Buy"},
        current_price=100.0,
        simulation=_structured_simulation(100.0),
        run_date=date(2026, 5, 1),
    )
    short_plan = build_trade_plan(reports=short_reports, **common_kwargs)
    verbose_plan = build_trade_plan(reports=verbose_reports, **common_kwargs)
    assert short_plan["confidence"] == verbose_plan["confidence"]
    # Components are deterministic and present.
    assert isinstance(short_plan["confidence_components"], list)
    # Phase 1: components are dicts; legacy substring lives in the notes.
    legacy_notes = short_plan.get("confidence_components_legacy_notes") or []
    assert any("structured" in note for note in legacy_notes)
    names = {c["name"] for c in short_plan["confidence_components"] if isinstance(c, dict)}
    assert "price_availability" in names and "risk_reward_validity" in names


def test_phase0_confidence_rewards_structured_inputs():
    """Removing the structured price should drop confidence on the
    Watchlist branch (we never reach the Buy branch without a price)."""
    no_price_plan = build_trade_plan(
        ticker="NOP",
        trade_date="2026-05-01",
        reports={"final_trade_decision": "Watchlist"},
        decision={"signal": "Watchlist"},
        current_price=None,
        run_date=date(2026, 5, 1),
    )
    priced_plan = build_trade_plan(
        ticker="PRI",
        trade_date="2026-05-01",
        reports={"final_trade_decision": "Watchlist"},
        decision={"signal": "Watchlist"},
        current_price=100.0,
        simulation=_structured_simulation(100.0),
        run_date=date(2026, 5, 1),
    )
    assert priced_plan["confidence"] > no_price_plan["confidence"]


def test_avoid_signal_routes_to_do_not_trade():
    plan = build_trade_plan(
        ticker="AVD",
        trade_date="2026-05-01",
        reports={"final_trade_decision": "AVOID this name."},
        decision={"signal": "Avoid"},
        current_price=42.0,
        run_date=date(2026, 5, 1),
    )
    assert plan["signal"] == SIGNAL_AVOID
    assert plan["status"] == STATUS_DO_NOT_TRADE


# ---------------------------------------------------------------------------
# Catalysts / risk flags
# ---------------------------------------------------------------------------


def test_catalyst_and_risk_flag_extraction():
    reports = _bullish_reports(50.0)
    reports["news_report"] = (
        "Earnings on Tuesday. The company also faces a lawsuit. "
        "Lower(ed) guidance from competitors raises macro CPI concerns."
    )
    plan = build_trade_plan(
        ticker="CAT",
        trade_date="2026-05-01",
        reports=reports,
        decision={"signal": "Buy"},
        current_price=50.0,
        run_date=date(2026, 5, 1),
    )
    assert "earnings" in plan["catalyst_summary"]
    assert "macro" in plan["catalyst_summary"]
    assert "litigation" in plan["risk_flags"]


# ---------------------------------------------------------------------------
# Renderers
# ---------------------------------------------------------------------------


def test_render_markdown_card_contains_key_fields_and_disclaimer():
    plan = build_trade_plan(
        ticker="MDX",
        trade_date="2026-05-01",
        reports=_bullish_reports(100.0),
        decision={"signal": "Buy"},
        current_price=100.0,
        run_date=date(2026, 5, 1),
    )
    md = render_markdown_card(plan)
    assert "## Trade Plan — MDX @ 2026-05-01" in md
    assert DISCLAIMER in md
    assert "Signal:" in md
    assert "Confidence:" in md
    assert "Reward / risk" in md
    assert "Max position size" in md
    assert "Max risk per trade" in md
    assert "Follow-up date" in md
    assert "No orders are placed" in md


def test_write_trade_plan_round_trips_json(tmp_path):
    plan = build_trade_plan(
        ticker="RT",
        trade_date="2026-05-01",
        reports=_bullish_reports(100.0),
        decision={"signal": "Buy"},
        current_price=100.0,
        run_date=date(2026, 5, 1),
    )
    out = write_trade_plan(plan, tmp_path / "rt.json")
    data = json.loads(out.read_text())
    assert data["ticker"] == "RT"
    assert data["status"] in (STATUS_TRADE, STATUS_WATCHLIST)
    assert data["no_orders_placed"] is True
    assert data["disclaimer"] == DISCLAIMER
    # Phase 3: with no historical signals supplied, the backtest is
    # ``not_applicable`` rather than the legacy ``not_run`` stub.
    assert data["backtest"]["status"] in ("not_run", "not_applicable")


def test_decision_from_run_payload_handles_full_shape():
    payload = {
        "ticker": "DRP",
        "trade_date": "2026-05-01",
        "decision": "Strong Buy with high conviction.",
        "reports": _bullish_reports(75.0),
        "final_state": {},
        "simulation": {
            "inputs": {"last_price": 75.0, "annual_vol": 0.3},
            "horizons": {
                "1m": {
                    "data_available": True,
                    "trading_days": 21,
                    "scenarios": {"bear": 70.0, "base": 78.0, "bull": 85.0},
                    "percentiles": {
                        "p5": 65.0, "p25": 73.0, "p50": 78.0,
                        "p75": 82.0, "p95": 90.0,
                    },
                },
            },
        },
    }
    plan = decision_from_run_payload(payload, run_date=date(2026, 5, 1))
    assert plan["ticker"] == "DRP"
    assert plan["current_price"] == 75.0
    assert plan["target_zone"] is not None
    assert plan["signal"] in (SIGNAL_STRONG_BUY, SIGNAL_BUY, SIGNAL_WATCHLIST)


# ---------------------------------------------------------------------------
# Backtest stub — never fabricates history
# ---------------------------------------------------------------------------


def test_backtest_stub_is_not_run():
    bt = run_backtest({}, None)
    assert bt["status"] == "not_run"
    assert "scaffold.trading_decision.run_backtest" in bt["interface"]
    # We never invent historical numbers.
    for k in ("returns", "sharpe", "alpha", "drawdown", "winrate"):
        assert k not in bt


# ---------------------------------------------------------------------------
# Read-only guarantee — no order-placement code paths
# ---------------------------------------------------------------------------


def test_no_order_placement_code_paths_exist():
    """Static check: nothing in trading_decision.py imports broker SDKs or
    references order-submission functions. The Trading Decision Layer
    must remain read-only.
    """
    src = (SCAFFOLD / "trading_decision.py").read_text()
    forbidden_imports = (
        "alpaca.trading", "tradeapi.REST", "ibapi", "alpaca_trade_api",
    )
    for needle in forbidden_imports:
        assert needle not in src, f"forbidden broker import: {needle}"
    forbidden_calls = (
        "submit_order", "place_order", "create_order",
        "buy(", "sell(", ".place(",
    )
    for needle in forbidden_calls:
        assert needle not in src, f"forbidden order call: {needle}"


# ---------------------------------------------------------------------------
# CLI wiring
# ---------------------------------------------------------------------------


@pytest.fixture()
def _ollama_env(monkeypatch):
    """run_one_go's --dry-run still imports tradingagents — make sure the
    test suite's API-key fixtures don't accidentally point us at a real
    backend. A localhost Ollama URL with no actual server is fine because
    --dry-run never makes a call."""
    monkeypatch.setenv("OPENAI_API_KEY", "dry-run")
    return monkeypatch


def _run_one_go(args, env=None):
    cmd = [sys.executable, str(SCAFFOLD / "run_one_go.py"), *args]
    return subprocess.run(
        cmd, capture_output=True, text=True, env=env, cwd=str(REPO_ROOT)
    )


def test_run_one_go_single_dry_run_includes_trading_decision_block(
    _ollama_env, tmp_path
):
    out = _run_one_go(
        [
            "single", "NVDA",
            "--dry-run",
            "--provider", "ollama",
            "--deep-model", "qwen2.5:14b",
            "--quick-model", "qwen2.5:14b",
            "--output-dir", str(tmp_path),
            "--max-position-pct", "2.0",
            "--min-reward-risk", "2.5",
        ],
        env={**__import__("os").environ},
    )
    assert out.returncode == 0, out.stderr
    # The dry-run echoes the merged config; locate the JSON blob.
    text = out.stdout
    # Find the {... trading_decision ...} subobject.
    match = re.search(r'"trading_decision": \{[^}]*\}', text, flags=re.DOTALL)
    # The dry-run dumps a nested dict (config inside trading_decision); allow that.
    assert "trading_decision" in text
    assert '"max_position_pct": 2.0' in text
    assert '"min_reward_risk": 2.5' in text
    assert '"enabled": true' in text


def test_run_one_go_single_dry_run_no_trade_plan_disables_layer(
    _ollama_env, tmp_path
):
    out = _run_one_go(
        [
            "single", "NVDA",
            "--dry-run",
            "--provider", "ollama",
            "--output-dir", str(tmp_path),
            "--no-trade-plan",
        ],
        env={**__import__("os").environ},
    )
    assert out.returncode == 0, out.stderr
    assert '"enabled": false' in out.stdout


# ---------------------------------------------------------------------------
# Misc invariants
# ---------------------------------------------------------------------------


def test_signal_set_is_exactly_six_canonical_labels():
    assert set(VALID_SIGNALS) == {
        SIGNAL_STRONG_BUY, SIGNAL_BUY, SIGNAL_WATCHLIST,
        SIGNAL_HOLD, SIGNAL_TRIM, SIGNAL_AVOID,
    }


def test_default_config_is_conservative():
    cfg = DecisionConfig()
    assert cfg.max_position_pct <= 3.0
    assert cfg.max_risk_per_trade_pct <= 0.5
    assert cfg.min_reward_risk >= 1.5


def test_disclaimer_is_embedded_in_every_plan():
    plan = build_trade_plan(
        ticker="DIS2",
        trade_date="2026-05-01",
        reports={},
        decision=None,
        current_price=10.0,
        run_date=date(2026, 5, 1),
    )
    assert plan["disclaimer"] == DISCLAIMER
    assert plan["no_orders_placed"] is True
