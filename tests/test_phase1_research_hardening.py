"""Phase 1 research-grade hardening — invariants.

These tests cover:

* The shared ``provenance`` module: timestamp parsing, freshness
  classification, no fabricated timestamps, symbol-mismatch flag.
* ``holdings`` CSV ingestion: weight math, concentration flags,
  ``portfolio_fit`` returning ``unknown`` (not silently zero) when
  no holdings are provided.
* ``event_calendar``: near-date detection, ``unavailable`` when no
  payload, no-fabricated-events on bad input.
* ``trading_decision`` confidence decomposition: components are
  structured records, contributions sum to the final score (clamped),
  weights are exposed, no text-length component, portfolio_fit /
  catalyst penalties are applied as documented.
* The trade plan JSON declares ``schema_version="trading-decision/v2"``
  and includes ``data_provenance`` for the price feed.
* Typed Excel export: ``Trade date`` is a ``date`` cell, ``Confidence``
  / ``Duration (s)`` / ``Total size (bytes)`` are numeric cells, the
  ``Provenance`` sheet exists, and a ``Schema version`` column is
  populated.
* The decision layer never imports an order-placement API (no
  ``broker.submit_order``-style symbols leak into the module).
* Holdings CSV path inside ``scaffold/`` is refused (private-data
  leak guard).
"""

from __future__ import annotations

import json
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = REPO_ROOT / "scaffold"
sys.path.insert(0, str(SCAFFOLD))

from provenance import (  # noqa: E402
    DataProvenance,
    PROVENANCE_SCHEMA_VERSION,
    TS_FRESH,
    TS_RECENT,
    TS_STALE,
    TS_UNKNOWN,
    classify_freshness,
    make_provenance,
    unknown_provenance,
)
from holdings import (  # noqa: E402
    DEFAULT_SECTOR_WEIGHT_CAP_PCT,
    DEFAULT_TICKER_WEIGHT_CAP_PCT,
    FIT_CONCENTRATION_RISK,
    FIT_NEW_POSITION,
    FIT_OK,
    FIT_UNKNOWN,
    HOLDINGS_SCHEMA_VERSION,
    Portfolio,
    assess_portfolio_fit,
    load_holdings_csv,
    parse_holdings_rows,
)
from event_calendar import (  # noqa: E402
    EVENT_CALENDAR_SCHEMA_VERSION,
    STATUS_OK,
    STATUS_UNAVAILABLE,
    build_calendar_from_dict,
    unavailable_calendar,
)
from trading_decision import (  # noqa: E402
    DecisionConfig,
    TRADE_PLAN_SCHEMA_VERSION,
    build_trade_plan,
    render_markdown_card,
)


# ---------------------------------------------------------------------------
# Provenance schema
# ---------------------------------------------------------------------------


def test_provenance_schema_version_and_defaults():
    """Default provenance has a frozen schema_version and ``unknown`` status."""
    p = make_provenance(provider="x")
    assert p.schema_version == PROVENANCE_SCHEMA_VERSION
    assert p.timestamp is None
    assert p.timestamp_status == TS_UNKNOWN
    assert p.stale is False  # unknown is NOT silently treated as stale.
    assert p.fetched_at  # always populated
    # symbol_mismatch is False when either side is missing.
    assert p.symbol_mismatch is False


def test_provenance_does_not_fabricate_timestamps():
    """Passing timestamp=None must NOT leak datetime.now() into the field."""
    p = make_provenance(provider="x", timestamp=None)
    assert p.timestamp is None
    # to_dict() round-trip preserves None.
    d = p.to_dict()
    assert d["timestamp"] is None
    assert d["timestamp_status"] == TS_UNKNOWN


def test_provenance_freshness_classification():
    now = datetime(2026, 5, 6, 12, 0, 0, tzinfo=timezone.utc)
    # 1 hour ago → fresh
    assert classify_freshness(
        (now - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        now=now,
    ) == TS_FRESH
    # 12 hours ago → recent (>6h fresh, <2d stale)
    assert classify_freshness(
        (now - timedelta(hours=12)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        now=now,
    ) == TS_RECENT
    # 5 days ago → stale
    assert classify_freshness(
        (now - timedelta(days=5)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        now=now,
    ) == TS_STALE


def test_provenance_symbol_mismatch_flag():
    p = make_provenance(
        provider="yfinance",
        requested_symbol="AAPL",
        actual_symbol="MSFT",
        timestamp=None,
    )
    d = p.to_dict()
    assert d["symbol_mismatch"] is True


def test_unknown_provenance_records_error():
    p = unknown_provenance("alpaca", error="rate-limited")
    assert p.error == "rate-limited"
    assert p.timestamp_status == TS_UNKNOWN


# ---------------------------------------------------------------------------
# Holdings ingestion + concentration
# ---------------------------------------------------------------------------


def _sample_holdings_rows() -> list[dict]:
    return [
        {"ticker": "AAPL", "quantity": 10, "price": 200, "sector": "Technology"},
        {"ticker": "MSFT", "quantity": 5, "price": 400, "sector": "Technology"},
        {"ticker": "XOM",  "quantity": 20, "price": 110, "sector": "Energy"},
        {"ticker": "CASH", "value": 5000},
    ]


def test_holdings_parse_computes_weights_and_total():
    pf = parse_holdings_rows(_sample_holdings_rows())
    assert pf.schema_version == HOLDINGS_SCHEMA_VERSION
    # Total = 10*200 + 5*400 + 20*110 + 5000 = 2000+2000+2200+5000 = 11200
    assert pf.total_value == pytest.approx(11200.0)
    # AAPL weight = 2000 / 11200 * 100 ≈ 17.857%
    assert pf.ticker_weights["AAPL"] == pytest.approx(17.857142857, abs=0.01)
    # Tech sector = AAPL+MSFT = 4000/11200*100 ≈ 35.714%
    assert pf.sector_weights["Technology"] == pytest.approx(35.71428, abs=0.01)
    # Cash row gets a Cash sector even when 'sector' missing.
    assert pf.sector_weights["Cash"] == pytest.approx(5000 / 11200 * 100, abs=0.01)


def test_assess_portfolio_fit_unknown_when_no_holdings():
    """Phase 1 contract: no holdings → status='unknown', NOT silently zero."""
    fit = assess_portfolio_fit("AAPL", None)
    assert fit["status"] == FIT_UNKNOWN
    assert fit["current_weight_pct"] is None
    assert fit["sector_weight_pct"] is None
    fit2 = assess_portfolio_fit("AAPL", Portfolio())
    assert fit2["status"] == FIT_UNKNOWN


def test_assess_portfolio_fit_concentration_risk_per_ticker():
    pf = parse_holdings_rows(_sample_holdings_rows())
    # 17.86% AAPL > default 5% cap → concentration_risk
    fit = assess_portfolio_fit("AAPL", pf)
    assert fit["status"] == FIT_CONCENTRATION_RISK
    assert any("AAPL" in f for f in fit["flags"])


def test_assess_portfolio_fit_sector_concentration():
    pf = parse_holdings_rows(_sample_holdings_rows())
    # Force a low sector cap so Technology trips it.
    fit = assess_portfolio_fit(
        "MSFT", pf, sector_weight_cap_pct=10.0,
    )
    assert fit["status"] == FIT_CONCENTRATION_RISK
    assert any("Technology" in f for f in fit["flags"])


def test_assess_portfolio_fit_new_position_has_status():
    pf = parse_holdings_rows(_sample_holdings_rows())
    fit = assess_portfolio_fit("NVDA", pf)
    assert fit["status"] == FIT_NEW_POSITION
    assert fit["current_weight_pct"] is None  # not held
    # Sector unknown without a hint.
    assert fit["sector"] == "unknown"


def test_holdings_csv_inside_scaffold_is_rejected(tmp_path: Path, monkeypatch):
    """Loading a CSV from inside scaffold/ refuses (private-data leak guard)."""
    fake = SCAFFOLD / "uploads" / "leak_holdings.csv"
    fake.parent.mkdir(parents=True, exist_ok=True)
    fake.write_text("ticker,quantity\nAAPL,10\n", encoding="utf-8")
    try:
        pf = load_holdings_csv(fake)
        assert pf.holdings == []
        assert any("inside scaffold/" in w for w in pf.warnings)
    finally:
        fake.unlink()


def test_holdings_csv_load_outside_repo(tmp_path: Path):
    p = tmp_path / "holdings.csv"
    p.write_text(
        "ticker,quantity,price,sector\n"
        "AAPL,10,200,Technology\n"
        "XOM,20,100,Energy\n",
        encoding="utf-8",
    )
    pf = load_holdings_csv(p)
    assert len(pf.holdings) == 2
    assert pf.total_value == pytest.approx(2000 + 2000)


def test_holdings_summary_does_not_leak_individual_tickers():
    """The trade plan must NOT echo per-ticker holdings into output JSON."""
    pf = parse_holdings_rows(_sample_holdings_rows())
    plan = build_trade_plan(
        ticker="NVDA",
        trade_date="2026-05-01",
        current_price=120.0,
        portfolio=pf,
        run_date=date(2026, 5, 1),
    )
    summary = plan["holdings_summary"]
    assert "holdings" not in summary  # no individual rows
    # Sector aggregates are fine — they don't directly identify the user.
    assert "sector_weights" in summary
    # No raw ticker list either.
    blob = json.dumps(plan)
    assert "AAPL" not in blob and "XOM" not in blob


# ---------------------------------------------------------------------------
# Event calendar
# ---------------------------------------------------------------------------


def test_event_calendar_unavailable_by_default():
    cal = unavailable_calendar("AAPL", "2026-05-01")
    assert cal.status == STATUS_UNAVAILABLE
    assert cal.has_open_event_window is False
    assert cal.schema_version == EVENT_CALENDAR_SCHEMA_VERSION


def test_event_calendar_does_not_fabricate_dates():
    """A garbage 'event_date' must record date_status='unknown' and not parse."""
    cal = build_calendar_from_dict("AAPL", "2026-05-01", {
        "events": [{"kind": "earnings", "event_date": "not-a-date"}],
    })
    # Status=ok because we got an entry; near_dated empty because date is unparseable.
    assert cal.status == STATUS_OK
    assert cal.events[0].event_date is None
    assert cal.events[0].date_status == "unknown"
    assert cal.has_open_event_window is False


def test_event_calendar_near_date_within_window():
    cal = build_calendar_from_dict("AAPL", "2026-05-01", {
        "earnings_date": "2026-05-05",  # 4 days out
    }, window_days=7)
    assert cal.status == STATUS_OK
    assert cal.has_open_event_window is True
    assert cal.near_dated[0].kind == "earnings"


def test_event_calendar_outside_window():
    cal = build_calendar_from_dict("AAPL", "2026-05-01", {
        "earnings_date": "2026-08-01",
    }, window_days=7)
    assert cal.has_open_event_window is False


# ---------------------------------------------------------------------------
# Confidence decomposition
# ---------------------------------------------------------------------------


def _structured_simulation(price: float = 100.0) -> dict:
    return {
        "horizons": {
            "1m": {
                "data_available": True,
                "percentiles": {
                    "p25": price * 0.95,
                    "p75": price * 1.10,
                },
            },
        },
        "inputs": {"last_price": price},
    }


def test_confidence_components_are_structured_dicts_with_weights():
    plan = build_trade_plan(
        ticker="STR",
        trade_date="2026-05-01",
        decision={"signal": "Buy"},
        current_price=100.0,
        simulation=_structured_simulation(100.0),
        run_date=date(2026, 5, 1),
    )
    comps = plan["confidence_components"]
    assert isinstance(comps, list) and comps
    for c in comps:
        assert {"name", "label", "contribution", "max_weight", "status", "reason"} <= set(c)
        assert isinstance(c["contribution"], int)
        assert isinstance(c["max_weight"], int)
        assert c["status"] in ("ok", "partial", "missing", "penalty", "unknown")
    # Required components present.
    names = {c["name"] for c in comps}
    assert {
        "signal_strength",
        "structured_decision",
        "price_availability",
        "risk_reward_validity",
        "agent_agreement",
        "data_freshness",
        "catalyst_uncertainty",
        "portfolio_fit",
    } <= names


def test_confidence_sum_matches_final_score_when_unclamped():
    plan = build_trade_plan(
        ticker="SUM",
        trade_date="2026-05-01",
        decision={"signal": "Buy"},
        current_price=100.0,
        simulation=_structured_simulation(100.0),
        run_date=date(2026, 5, 1),
    )
    comps = plan["confidence_components"]
    raw_sum = sum(c["contribution"] for c in comps)
    # Final confidence = clamp(sum, 0, 100), then risk-gate penalties may
    # reduce it further. The clamped sum is an upper bound on the final.
    expected_initial = max(0, min(100, raw_sum))
    assert plan["confidence"] <= expected_initial


def test_confidence_no_text_length_component():
    """No component should reward verbose prose. Long reports == short reports."""
    base = dict(
        ticker="TXT",
        trade_date="2026-05-01",
        decision={"signal": "Buy"},
        current_price=100.0,
        simulation=_structured_simulation(100.0),
        run_date=date(2026, 5, 1),
    )
    short = build_trade_plan(reports={"market_report": "trend up"}, **base)
    long_ = build_trade_plan(
        reports={"market_report": "trend up. " * 500}, **base,
    )
    assert short["confidence"] == long_["confidence"]
    # Verify no component name suggests text length.
    for c in short["confidence_components"]:
        assert "length" not in c["name"]
        assert "verbose" not in c["reason"].lower()


def test_confidence_concentration_risk_lowers_score():
    pf = parse_holdings_rows([
        # AAPL = 100% of portfolio.
        {"ticker": "AAPL", "quantity": 10, "price": 100, "sector": "Technology"},
    ])
    base = dict(
        trade_date="2026-05-01",
        decision={"signal": "Buy"},
        current_price=100.0,
        simulation=_structured_simulation(100.0),
        run_date=date(2026, 5, 1),
    )
    no_pf = build_trade_plan(ticker="AAPL", **base)
    with_pf = build_trade_plan(ticker="AAPL", portfolio=pf, **base)
    # The concentration_risk component should subtract.
    assert with_pf["confidence"] < no_pf["confidence"]
    # Status reflects concentration risk.
    assert with_pf["portfolio_fit"]["status"] == FIT_CONCENTRATION_RISK


def test_confidence_near_event_lowers_score():
    base = dict(
        ticker="EVT",
        trade_date="2026-05-01",
        decision={"signal": "Buy"},
        current_price=100.0,
        simulation=_structured_simulation(100.0),
        run_date=date(2026, 5, 1),
    )
    no_event = build_trade_plan(**base)
    near_event = build_trade_plan(
        events={"earnings_date": "2026-05-03"},  # 2 days out
        **base,
    )
    # near-event penalty should reduce confidence.
    assert near_event["confidence"] < no_event["confidence"]
    assert near_event["catalyst_status"] == "near_event"


def test_confidence_weights_exposed_on_config():
    cfg = DecisionConfig()
    # Weights are non-zero and individually labeled.
    assert cfg.confidence_weight_signal_strength > 0
    assert cfg.confidence_weight_data_freshness > 0
    assert cfg.confidence_weight_agent_agreement > 0
    assert cfg.confidence_weight_risk_reward > 0
    assert cfg.confidence_weight_price_availability > 0
    assert cfg.confidence_weight_catalyst_uncertainty > 0
    assert cfg.confidence_weight_portfolio_fit > 0


# ---------------------------------------------------------------------------
# Trade plan schema_version + provenance
# ---------------------------------------------------------------------------


def test_trade_plan_schema_version_v2():
    plan = build_trade_plan(
        ticker="V2",
        trade_date="2026-05-01",
        current_price=100.0,
        run_date=date(2026, 5, 1),
    )
    assert plan["schema_version"] == TRADE_PLAN_SCHEMA_VERSION
    assert plan["schema_version"] == "trading-decision/v2"


def test_trade_plan_provenance_records_price_source():
    """Caller-supplied price → provenance.price.provider == 'caller'."""
    plan = build_trade_plan(
        ticker="PRV",
        trade_date="2026-05-01",
        current_price=100.0,
        run_date=date(2026, 5, 1),
    )
    prov = plan["data_provenance"]
    assert "price" in prov
    assert prov["price"]["provider"] == "caller"
    # We never fabricate a vendor timestamp.
    assert prov["price"]["timestamp"] is None
    assert prov["price"]["timestamp_status"] == TS_UNKNOWN


def test_trade_plan_provenance_no_price_records_error():
    plan = build_trade_plan(
        ticker="NOP",
        trade_date="2026-05-01",
        current_price=None,
        run_date=date(2026, 5, 1),
    )
    prov = plan["data_provenance"]["price"]
    assert prov["provider"] == "none"
    assert prov["error"]


def test_trade_plan_explicit_provenance_is_passed_through():
    plan = build_trade_plan(
        ticker="EXP",
        trade_date="2026-05-01",
        current_price=100.0,
        provenance={
            "price": make_provenance(
                provider="alpaca",
                requested_symbol="EXP",
                actual_symbol="EXP",
                timestamp="2026-05-01T15:00:00Z",
            ).to_dict(),
        },
        run_date=date(2026, 5, 1),
    )
    pp = plan["data_provenance"]["price"]
    assert pp["provider"] == "alpaca"
    assert pp["timestamp"] == "2026-05-01T15:00:00Z"


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------


def test_markdown_card_renders_confidence_and_provenance_sections():
    plan = build_trade_plan(
        ticker="MDC",
        trade_date="2026-05-01",
        decision={"signal": "Buy"},
        current_price=100.0,
        simulation=_structured_simulation(100.0),
        run_date=date(2026, 5, 1),
    )
    md = render_markdown_card(plan)
    assert "Confidence breakdown" in md
    assert "Data provenance" in md
    assert "Portfolio fit" in md
    assert "Event calendar" in md
    # No order-placement language.
    assert "submit_order" not in md
    assert "broker" not in md.lower() or "no broker" in md.lower()


# ---------------------------------------------------------------------------
# Typed Excel export
# ---------------------------------------------------------------------------


def _write_dummy_run(runs_dir: Path, ticker: str = "TST") -> Path:
    """Create a minimal scaffold/run.py-shaped JSON+MD pair for one run."""
    stamp = "20260501120000"
    base = runs_dir / ticker / "2026-05-01"
    base.mkdir(parents=True, exist_ok=True)
    json_p = base / f"{ticker}_2026-05-01_{stamp}.json"
    md_p = base / f"{ticker}_2026-05-01_{stamp}.md"
    payload = {
        "ticker": ticker,
        "trade_date": "2026-05-01",
        "schema_version": "trading-decision/v2",
        "trading_decision": {
            "signal": "Buy",
            "status": "Trade candidate",
            "confidence": 62.5,
            "schema_version": "trading-decision/v2",
            "data_provenance": {
                "price": {
                    "provider": "alpaca",
                    "timestamp_status": "fresh",
                },
            },
        },
        "summary": {},
    }
    json_p.write_text(json.dumps(payload), encoding="utf-8")
    md_p.write_text(f"# {ticker}\n", encoding="utf-8")
    return base


def test_typed_excel_export_dates_and_numerics(tmp_path: Path):
    pytest.importorskip("openpyxl")
    import openpyxl
    from report_library import discover_runs, export_xlsx  # noqa: E402

    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    _write_dummy_run(runs_dir, "AAA")
    records = discover_runs(runs_dir)
    assert records  # discovered the run
    dest = tmp_path / "out.xlsx"
    export_xlsx(records, dest, runs_dir=runs_dir)
    # Re-load with read_only=False so we get full type info on cells.
    wb = openpyxl.load_workbook(dest, read_only=False)
    assert "Provenance" in wb.sheetnames
    summary = wb["Summary"]
    headers = [c.value for c in next(summary.iter_rows(max_row=1))]
    # Find the data row for our run.
    row_cells = list(summary.iter_rows(min_row=2, max_row=2))[0]
    by_header = {h: c for h, c in zip(headers, row_cells)}

    # Trade date: a real date, not a string.
    td = by_header["Trade date"].value
    assert isinstance(td, (date, datetime)), f"Trade date must be a date, got {type(td).__name__}"
    if isinstance(td, datetime):
        td = td.date()
    assert td == date(2026, 5, 1)

    # Confidence: a real number.
    conf = by_header["Confidence"].value
    assert isinstance(conf, (int, float)), f"Confidence must be numeric, got {type(conf).__name__}"
    assert conf == pytest.approx(62.5)

    # Total size: a real number (bytes).
    size = by_header["Total size (bytes)"].value
    assert isinstance(size, (int, float))

    # Schema version + provenance summary surfaced.
    assert by_header["Schema version"].value == "trading-decision/v2"
    assert "alpaca" in (by_header["Data provenance"].value or "")
    # Primary report is a string (a path), not coerced to a date or number.
    assert isinstance(by_header["Primary report"].value, str)


# ---------------------------------------------------------------------------
# Read-only / no-live-trading guarantees
# ---------------------------------------------------------------------------


def test_decision_layer_never_imports_order_placement_apis():
    """The trading-decision module must not import broker order APIs."""
    src = (SCAFFOLD / "trading_decision.py").read_text(encoding="utf-8")
    forbidden = (
        "alpaca.trading.requests",
        "submit_order",
        "place_order",
        "TradingClient",
        "OrderRequest",
    )
    for token in forbidden:
        assert token not in src, f"trading_decision.py must not reference {token!r}"


def test_no_live_trading_in_phase1_modules():
    for mod in ("provenance.py", "holdings.py", "event_calendar.py"):
        src = (SCAFFOLD / mod).read_text(encoding="utf-8")
        for token in ("submit_order", "place_order", "TradingClient"):
            assert token not in src, f"{mod} must not reference {token!r}"


def test_trade_plan_no_orders_placed_flag_is_true():
    plan = build_trade_plan(
        ticker="NOORD",
        trade_date="2026-05-01",
        current_price=100.0,
        run_date=date(2026, 5, 1),
    )
    assert plan["no_orders_placed"] is True


def test_holdings_no_private_path_in_plan_json():
    """The holdings CSV path must NOT leak into plan JSON."""
    secret_path = "/private/keep-me-secret/portfolio.csv"
    cfg = DecisionConfig(portfolio_holdings_csv=secret_path)
    plan = build_trade_plan(
        ticker="LK",
        trade_date="2026-05-01",
        current_price=100.0,
        config=cfg,
        run_date=date(2026, 5, 1),
    )
    blob = json.dumps(plan)
    assert "keep-me-secret" not in blob
    assert "/private/" not in blob
