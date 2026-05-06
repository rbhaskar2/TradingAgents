"""Phase 3 institutional research controls — invariants.

These tests cover:

* TCA math: bps math, round-trip multiplier, ADV participation cap
  and overage penalty, ``insufficient_inputs`` when notional/price
  are missing.
* Slippage / spread term contributes to total cost.
* ADV participation: numeric value, status thresholds (ok/warn/block),
  ``unknown`` when ADV missing, ``unknown`` blocks institutional.
* Liquidity report: aggregates worst status, blocks_institutional
  when any check is unknown or block.
* Risk model: placeholder when no portfolio, simple_exposure with
  Herfindahl when sector_weights present, full when factor data
  supplied.
* Backtest event_study: deterministic forward returns from a
  hand-constructed price series, ``not_applicable`` with no signals,
  ``insufficient_data`` when prices are too short.
* Walk-forward: ``rolling_windows`` produces strictly OOS windows
  and reports ``not_applicable`` by default.
* Audit redaction: api_key/secret/token values are removed; stable
  config_hash across dict-key reorderings.
* Readiness gate: needs_data when TCA insufficient, paper_trade_only
  when only backtest fails, institutional_ready_candidate only when
  every gate passes.
* End-to-end ``build_trade_plan`` output: defaults to a non-promoted
  readiness label and an audit block; redacted holdings path; missing
  data blocks readiness.
* No-trading invariant: no order-placement-style symbols in any
  Phase-3 module.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = REPO_ROOT / "scaffold"
sys.path.insert(0, str(SCAFFOLD))

from tca import (  # noqa: E402
    TCA_SCHEMA_VERSION,
    TCAConfig,
    estimate_tca,
)
from liquidity import (  # noqa: E402
    LIQUIDITY_SCHEMA_VERSION,
    LiquidityConfig,
    STATUS_BLOCK,
    STATUS_OK,
    STATUS_UNKNOWN,
    STATUS_WARN,
    assess_liquidity,
    check_adv_participation,
    check_options_capacity,
    check_spread_penalty,
)
from risk_model import (  # noqa: E402
    MODEL_FULL,
    MODEL_PLACEHOLDER,
    MODEL_SIMPLE,
    RISK_MODEL_SCHEMA_VERSION,
    aggregate_sector_exposures,
    build_risk_report,
)
from backtest import (  # noqa: E402
    BACKTEST_SCHEMA_VERSION,
    STATUS_INSUFFICIENT_DATA,
    STATUS_NOT_APPLICABLE,
    STATUS_OK as BT_OK,
    event_study,
    not_run_event_study,
    strategy_backtest,
)
from walk_forward import (  # noqa: E402
    WALK_FORWARD_SCHEMA_VERSION,
    not_applicable_walk_forward,
    rolling_windows,
)
from audit_trail import (  # noqa: E402
    AUDIT_SCHEMA_VERSION,
    build_audit_block,
    config_hash,
    redact_secrets,
)
from institutional_readiness import (  # noqa: E402
    ALL_LABELS,
    LABEL_INSTITUTIONAL_READY,
    LABEL_NEEDS_BACKTEST,
    LABEL_NEEDS_DATA,
    LABEL_PAPER_TRADE,
    LABEL_RESEARCH_ONLY,
    LABEL_RISK_REVIEW,
    READINESS_SCHEMA_VERSION,
    evaluate_readiness,
)
from trading_decision import (  # noqa: E402
    DecisionConfig,
    build_trade_plan,
    render_markdown_card,
)


# ---------------------------------------------------------------------------
# TCA
# ---------------------------------------------------------------------------


def test_tca_schema_version():
    est = estimate_tca(notional=10_000.0)
    assert est.schema_version == TCA_SCHEMA_VERSION


def test_tca_basic_math_round_trip():
    cfg = TCAConfig(commission_bps=1.0, spread_bps=5.0, slippage_bps=4.0,
                    round_trip=True)
    est = estimate_tca(notional=1_000_000.0, config=cfg)
    # one-side = 10 bps, round-trip = 20 bps, cost = 1M * 20bps = $2,000
    assert est.status == "ok"
    assert est.total_bps_one_side == pytest.approx(10.0)
    assert est.total_bps_round_trip == pytest.approx(20.0)
    assert est.total_cost == pytest.approx(2_000.0)


def test_tca_one_side_when_round_trip_false():
    cfg = TCAConfig(commission_bps=1.0, spread_bps=5.0, slippage_bps=4.0,
                    round_trip=False)
    est = estimate_tca(notional=1_000_000.0, config=cfg)
    assert est.total_bps_round_trip == pytest.approx(10.0)
    assert est.total_cost == pytest.approx(1_000.0)


def test_tca_insufficient_inputs_when_notional_missing():
    est = estimate_tca()  # no notional, no shares
    assert est.status == "insufficient_inputs"
    assert "notional" in " ".join(est.notes).lower()


def test_tca_derives_notional_from_shares_and_price():
    est = estimate_tca(shares=100.0, price=50.0,
                       config=TCAConfig(commission_bps=2.0, spread_bps=0.0,
                                        slippage_bps=0.0, round_trip=False))
    # 100 * 50 = 5000 notional, 2 bps = $1.00
    assert est.notional == pytest.approx(5_000.0)
    assert est.total_cost == pytest.approx(1.0)


def test_tca_participation_cap_and_overage_penalty():
    cfg = TCAConfig(commission_bps=0.0, spread_bps=0.0, slippage_bps=0.0,
                    participation_cap=0.10, overage_bps_per_cap_unit=100.0,
                    round_trip=False)
    # 1500 shares vs ADV 10000 = 15% participation, 5% over cap
    est = estimate_tca(shares=1500.0, price=10.0, adv=10_000.0, config=cfg)
    assert est.over_cap is True
    # overage = 0.05 * 100 = 5 bps
    assert est.overage_bps == pytest.approx(5.0)
    assert est.total_bps_one_side == pytest.approx(5.0)


def test_tca_no_overage_when_within_cap():
    cfg = TCAConfig(commission_bps=0.0, spread_bps=0.0, slippage_bps=0.0,
                    participation_cap=0.10)
    est = estimate_tca(shares=500.0, price=10.0, adv=10_000.0, config=cfg)
    assert est.over_cap is False
    assert est.overage_bps == 0.0


def test_tca_slippage_term_contributes_to_total():
    cfg_a = TCAConfig(commission_bps=1.0, spread_bps=0.0, slippage_bps=0.0,
                      round_trip=False)
    cfg_b = TCAConfig(commission_bps=1.0, spread_bps=0.0, slippage_bps=10.0,
                      round_trip=False)
    a = estimate_tca(notional=100_000.0, config=cfg_a)
    b = estimate_tca(notional=100_000.0, config=cfg_b)
    assert b.total_bps_one_side > a.total_bps_one_side
    assert b.total_cost > a.total_cost


# ---------------------------------------------------------------------------
# Liquidity / ADV participation
# ---------------------------------------------------------------------------


def test_liquidity_schema_version():
    rep = assess_liquidity(shares=100, adv=10000, spread_bps=5)
    assert rep.schema_version == LIQUIDITY_SCHEMA_VERSION


def test_adv_participation_value_and_status():
    cfg = LiquidityConfig(participation_cap=0.10, participation_block=0.25)
    chk_ok = check_adv_participation(shares=500, adv=10_000, config=cfg)
    chk_warn = check_adv_participation(shares=1500, adv=10_000, config=cfg)
    chk_block = check_adv_participation(shares=3000, adv=10_000, config=cfg)
    assert chk_ok.status == STATUS_OK
    assert chk_warn.status == STATUS_WARN
    assert chk_block.status == STATUS_BLOCK
    assert chk_warn.value == pytest.approx(0.15)


def test_adv_participation_unknown_when_adv_missing():
    chk = check_adv_participation(shares=500, adv=None)
    assert chk.status == STATUS_UNKNOWN
    assert chk.value is None


def test_spread_penalty_thresholds():
    cfg = LiquidityConfig(spread_bps_warn=25, spread_bps_block=75)
    assert check_spread_penalty(spread_bps=10, config=cfg).status == STATUS_OK
    assert check_spread_penalty(spread_bps=30, config=cfg).status == STATUS_WARN
    assert check_spread_penalty(spread_bps=100, config=cfg).status == STATUS_BLOCK
    assert check_spread_penalty(spread_bps=None, config=cfg).status == STATUS_UNKNOWN


def test_options_capacity_warn_when_above_oi_cap():
    cfg = LiquidityConfig(options_oi_cap=0.05)
    chk = check_options_capacity(
        contracts=100, open_interest=1000, session_volume=None, config=cfg,
    )
    assert chk.status == STATUS_WARN  # 100/1000 = 10% > 5%


def test_liquidity_unknown_blocks_institutional():
    rep = assess_liquidity(shares=None, adv=None, spread_bps=None)
    assert rep.blocks_institutional is True
    assert any(c.status == STATUS_UNKNOWN for c in rep.checks)


def test_liquidity_block_propagates_to_overall():
    rep = assess_liquidity(shares=10_000, adv=10_000, spread_bps=10)
    # 100% participation → block; spread ok → overall=block
    assert rep.overall == STATUS_BLOCK
    assert rep.blocks_institutional is True


# ---------------------------------------------------------------------------
# Risk model
# ---------------------------------------------------------------------------


def test_risk_model_schema_version():
    rep = build_risk_report()
    assert rep.schema_version == RISK_MODEL_SCHEMA_VERSION


def test_risk_model_placeholder_by_default():
    rep = build_risk_report()
    assert rep.model_status == MODEL_PLACEHOLDER
    assert rep.has_factor_data is False
    assert rep.blocks_institutional is True


def test_risk_model_simple_exposure_from_holdings_dict():
    holdings = [
        {"ticker": "AAA", "value": 100.0, "sector": "Tech"},
        {"ticker": "BBB", "value": 100.0, "sector": "Tech"},
        {"ticker": "CCC", "value": 200.0, "sector": "Energy"},
    ]
    sectors, total = aggregate_sector_exposures(holdings)
    assert total == 400.0
    assert sectors == {"Tech": 200.0, "Energy": 200.0}


def test_risk_model_full_when_factor_data_supplied():
    rep = build_risk_report(
        factor_loadings={"momentum": 0.5, "value": -0.2},
        factor_returns={"momentum": 0.01, "value": -0.005},
    )
    assert rep.model_status == MODEL_FULL
    assert rep.has_factor_data is True
    assert rep.blocks_institutional is False
    assert len(rep.factor_exposures) == 2


def test_risk_model_simple_exposure_from_portfolio_object():
    class FakePortfolio:
        sector_weights = {"Tech": 0.6, "Energy": 0.4}
        total_value = 100_000.0

    rep = build_risk_report(portfolio=FakePortfolio())
    assert rep.model_status == MODEL_SIMPLE
    assert rep.concentration_index is not None
    # H = 0.6^2 + 0.4^2 = 0.52
    assert rep.concentration_index == pytest.approx(0.52, rel=1e-3)


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------


def test_backtest_schema_version():
    r = not_run_event_study()
    assert r.schema_version == BACKTEST_SCHEMA_VERSION


def test_event_study_not_applicable_without_signals():
    r = event_study(signals=[], prices={"2024-01-01": 1.0, "2024-01-02": 1.1})
    assert r.status == STATUS_NOT_APPLICABLE


def test_event_study_deterministic_forward_returns():
    # Ten daily closes that go up by 1% per day.
    prices = {f"2024-01-{i+1:02d}": 100.0 * (1.01 ** i) for i in range(10)}
    signals = [
        {"date": "2024-01-01", "direction": "buy"},
        {"date": "2024-01-03", "direction": "buy"},
    ]
    r = event_study(signals=signals, prices=prices,
                    horizons=(1, 5),
                    data_provider="testfeed")
    assert r.status == BT_OK
    assert r.n_signals == 2
    assert r.n_used == 2
    # 1-day return after a buy should be ~+1%
    assert r.mean_returns[1] == pytest.approx(0.01, rel=1e-3)
    # 5-day forward = 1.01^5 - 1 ≈ 5.10%
    assert r.mean_returns[5] == pytest.approx(1.01 ** 5 - 1, rel=1e-3)
    assert r.data_provider == "testfeed"


def test_event_study_sell_flips_sign():
    prices = {f"2024-01-{i+1:02d}": 100.0 * (1.01 ** i) for i in range(5)}
    r_buy = event_study(signals=[{"date": "2024-01-01", "direction": "buy"}],
                        prices=prices, horizons=(1,))
    r_sell = event_study(signals=[{"date": "2024-01-01", "direction": "sell"}],
                         prices=prices, horizons=(1,))
    assert r_buy.mean_returns[1] == pytest.approx(-r_sell.mean_returns[1])


def test_event_study_insufficient_data_short_series():
    r = event_study(signals=[{"date": "2024-01-01"}],
                    prices={"2024-01-01": 1.0})
    assert r.status == STATUS_INSUFFICIENT_DATA


def test_strategy_backtest_no_signals_yields_zero_trades():
    prices = {f"2024-01-{i+1:02d}": 100.0 + i for i in range(5)}
    r = strategy_backtest(rule=lambda px: 0, prices=prices)
    assert r.status == BT_OK
    assert r.n_trades == 0


# ---------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------


def test_walk_forward_schema_version():
    r = not_applicable_walk_forward()
    assert r.schema_version == WALK_FORWARD_SCHEMA_VERSION
    assert r.status == "not_applicable"


def test_rolling_windows_oos_invariant():
    dates = [f"2024-01-{i+1:02d}" for i in range(20)]
    r = rolling_windows(dates, train_size=5, test_size=2, step=2)
    assert r.status == "ok"
    assert r.n_windows > 0
    for w in r.windows:
        assert w.is_oos is True
        assert w.test_start > w.train_end


def test_rolling_windows_insufficient_data():
    r = rolling_windows(["2024-01-01", "2024-01-02"], train_size=5, test_size=2)
    assert r.status == "insufficient_data"
    assert r.n_windows == 0


# ---------------------------------------------------------------------------
# Audit trail
# ---------------------------------------------------------------------------


def test_audit_schema_version():
    a = build_audit_block()
    assert a.schema_version == AUDIT_SCHEMA_VERSION


def test_audit_redacts_api_key():
    cfg = {
        "openai_api_key": "sk-DO-NOT-LEAK",
        "ANTHROPIC_TOKEN": "leakytoken",
        "harmless_value": "ok",
    }
    red = redact_secrets(cfg)
    assert red["openai_api_key"] == "<redacted>"
    assert red["ANTHROPIC_TOKEN"] == "<redacted>"
    assert red["harmless_value"] == "ok"


def test_audit_redacts_home_paths():
    import os
    home = os.path.expanduser("~")
    cfg = {"holdings_path": f"{home}/private/holdings.csv",
           "report_dir": f"{home}/runs"}
    red = redact_secrets(cfg)
    assert red["holdings_path"] == "<redacted>"
    assert red["report_dir"] == "<redacted>"


def test_config_hash_is_stable_across_key_order():
    a = {"alpha": 1, "beta": 2, "gamma": 3}
    b = {"gamma": 3, "alpha": 1, "beta": 2}
    assert config_hash(a) == config_hash(b)


def test_config_hash_changes_with_value_change():
    a = {"alpha": 1, "beta": 2}
    b = {"alpha": 1, "beta": 3}
    assert config_hash(a) != config_hash(b)


def test_config_hash_redacts_secrets_before_hashing():
    a = {"openai_api_key": "secretA", "x": 1}
    b = {"openai_api_key": "secretB", "x": 1}
    # Both redact to <redacted>, so the hash should be identical.
    assert config_hash(a) == config_hash(b)


def test_audit_block_has_no_secrets_in_serialization():
    a = build_audit_block(
        configs={"main": {"api_key": "leak", "x": 1}},
        schema_versions={"trade_plan": "trading-decision/v2"},
        provenance={"price": {"timestamp_status": "fresh"}},
    )
    blob = json.dumps(a.to_dict())
    assert "leak" not in blob
    assert "redacted" in blob.lower() or "leak" not in blob
    assert a.execution_disabled is True
    assert a.run_timestamp  # populated


def test_audit_freshness_summary_extracted():
    a = build_audit_block(
        provenance={
            "price": {"timestamp_status": "stale"},
            "options": {"timestamp_status": "fresh"},
        },
    )
    assert a.data_freshness == {"price": "stale", "options": "fresh"}


# ---------------------------------------------------------------------------
# Readiness gate
# ---------------------------------------------------------------------------


def test_readiness_default_is_research_only_or_needs_data():
    r = evaluate_readiness()
    assert r.label in ALL_LABELS
    # With nothing supplied we expect a non-promoted state.
    assert r.label != LABEL_INSTITUTIONAL_READY


def test_readiness_needs_data_when_tca_insufficient():
    r = evaluate_readiness(
        tca={"status": "insufficient_inputs"},
        liquidity={"overall": "ok", "blocks_institutional": False},
        risk={"model_status": "full"},
        backtest={"status": "ok", "n_used": 5},
        provenance={"price": {"timestamp_status": "fresh"}},
        audit={"execution_disabled": True},
        plan={"no_orders_placed": True},
    )
    assert r.label == LABEL_NEEDS_DATA


def test_readiness_paper_trade_only_when_only_backtest_fails():
    r = evaluate_readiness(
        tca={"status": "ok", "over_cap": False},
        liquidity={"overall": "ok", "blocks_institutional": False},
        risk={"model_status": "full"},
        backtest={"status": "not_run"},
        provenance={"price": {"timestamp_status": "fresh"}},
        audit={"execution_disabled": True},
        plan={"no_orders_placed": True},
    )
    assert r.label == LABEL_PAPER_TRADE


def test_readiness_institutional_ready_only_when_all_pass():
    r = evaluate_readiness(
        tca={"status": "ok", "over_cap": False},
        liquidity={"overall": "ok", "blocks_institutional": False},
        risk={"model_status": "full"},
        backtest={"status": "ok", "n_used": 10},
        provenance={"price": {"timestamp_status": "fresh"}},
        audit={"execution_disabled": True},
        plan={"no_orders_placed": True},
    )
    assert r.label == LABEL_INSTITUTIONAL_READY
    assert all(g.passed for g in r.gates)


def test_readiness_blocks_when_no_orders_contract_violated():
    # Plan claims orders WERE placed → hard research_only.
    r = evaluate_readiness(
        tca={"status": "ok", "over_cap": False},
        liquidity={"overall": "ok", "blocks_institutional": False},
        risk={"model_status": "full"},
        backtest={"status": "ok", "n_used": 10},
        provenance={"price": {"timestamp_status": "fresh"}},
        audit={"execution_disabled": True},
        plan={"no_orders_placed": False},
    )
    assert r.label == LABEL_RESEARCH_ONLY


def test_readiness_risk_review_when_risk_is_placeholder():
    r = evaluate_readiness(
        tca={"status": "ok", "over_cap": False},
        liquidity={"overall": "ok", "blocks_institutional": False},
        risk={"model_status": "placeholder"},
        backtest={"status": "ok", "n_used": 10},
        provenance={"price": {"timestamp_status": "fresh"}},
        audit={"execution_disabled": True},
    )
    assert r.label == LABEL_RISK_REVIEW


def test_readiness_schema_version():
    r = evaluate_readiness()
    assert r.schema_version == READINESS_SCHEMA_VERSION


# ---------------------------------------------------------------------------
# build_trade_plan integration
# ---------------------------------------------------------------------------


def test_build_trade_plan_attaches_phase3_blocks():
    plan = build_trade_plan(
        ticker="AAPL", trade_date="2024-06-01", current_price=200.0,
    )
    for k in ("tca", "liquidity", "risk_model", "backtest",
              "walk_forward", "audit", "institutional_readiness"):
        assert k in plan, f"trade plan is missing {k}"
    # Default state must NOT promote to institutional ready.
    assert plan["institutional_readiness"]["label"] != LABEL_INSTITUTIONAL_READY
    # Audit invariant.
    assert plan["audit"]["execution_disabled"] is True
    # No-trading invariant.
    assert plan["no_orders_placed"] is True


def test_build_trade_plan_missing_data_blocks_readiness():
    plan = build_trade_plan(
        ticker="AAPL", trade_date="2024-06-01", current_price=100.0,
    )
    label = plan["institutional_readiness"]["label"]
    # Possible labels for "nothing supplied" — never promoted.
    assert label in (LABEL_RESEARCH_ONLY, LABEL_NEEDS_DATA,
                     LABEL_RISK_REVIEW, LABEL_NEEDS_BACKTEST)


def test_build_trade_plan_promotes_only_with_full_inputs():
    # Ten-day rising series, two buy signals.
    prices = {f"2024-01-{i+1:02d}": 100.0 * (1.01 ** i) for i in range(10)}
    signals = [{"date": "2024-01-02", "direction": "buy"},
               {"date": "2024-01-04", "direction": "buy"}]
    plan = build_trade_plan(
        ticker="AAPL", trade_date="2024-06-01",
        current_price=100.0,
        notional=100_000.0,
        shares=1_000.0,
        adv=1_000_000.0,
        spread_bps=10.0,
        historical_signals=signals,
        historical_prices=prices,
        factor_loadings={"momentum": 0.5},
        factor_returns={"momentum": 0.01},
    )
    # Provenance for "price" defaults to caller/unknown timestamp_status,
    # which is NOT stale — the freshness gate should pass.
    label = plan["institutional_readiness"]["label"]
    assert label == LABEL_INSTITUTIONAL_READY


def test_build_trade_plan_audit_has_schema_versions():
    plan = build_trade_plan(
        ticker="AAPL", trade_date="2024-06-01", current_price=200.0,
    )
    sv = plan["audit"]["schema_versions"]
    assert sv.get("trade_plan", "").startswith("trading-decision/")
    assert sv.get("tca", "").startswith("tca/")
    assert sv.get("liquidity", "").startswith("liquidity/")
    assert sv.get("risk_model", "").startswith("risk-model/")
    assert sv.get("backtest", "").startswith("backtest/")


def test_build_trade_plan_redacts_holdings_path_in_config():
    cfg = DecisionConfig(portfolio_holdings_csv="/home/user/secret/holdings.csv")
    plan = build_trade_plan(
        ticker="AAPL", trade_date="2024-06-01", current_price=200.0,
        config=cfg,
    )
    assert plan["config"]["portfolio_holdings_csv"] == "<redacted>"


def test_render_markdown_card_includes_phase3_sections():
    plan = build_trade_plan(
        ticker="AAPL", trade_date="2024-06-01", current_price=200.0,
    )
    md = render_markdown_card(plan)
    assert "Institutional readiness" in md
    assert "TCA estimate" in md
    assert "Liquidity" in md
    assert "Risk model" in md
    assert "Audit:" in md
    # No-trading invariant in the rendered card too.
    assert "No orders are placed" in md


# ---------------------------------------------------------------------------
# No-trading invariants on Phase 3 modules
# ---------------------------------------------------------------------------


def test_phase3_modules_do_not_import_broker_apis():
    """No Phase-3 module should reference order placement.

    A grep on each module file for forbidden symbols. We are an
    explicitly-research-only scaffold; any token from this list would
    indicate a regression.
    """
    forbidden = (
        "submit_order", "place_order", "OrderRequest", "MarketOrderRequest",
        "cancel_order", "BrokerClient",
    )
    for fname in (
        "tca.py", "liquidity.py", "risk_model.py", "backtest.py",
        "walk_forward.py", "audit_trail.py", "institutional_readiness.py",
    ):
        text = (SCAFFOLD / fname).read_text(encoding="utf-8")
        for sym in forbidden:
            assert sym not in text, f"{fname} references {sym}"


def test_phase3_trade_plan_no_order_placement_field_invariant():
    plan = build_trade_plan(
        ticker="AAPL", trade_date="2024-06-01", current_price=100.0,
    )
    assert plan["no_orders_placed"] is True
    assert plan["audit"]["execution_disabled"] is True
    assert plan["disclaimer"].startswith("Research only")


def test_phase3_readiness_label_is_in_canonical_set():
    plan = build_trade_plan(
        ticker="AAPL", trade_date="2024-06-01", current_price=100.0,
    )
    assert plan["institutional_readiness"]["label"] in ALL_LABELS
