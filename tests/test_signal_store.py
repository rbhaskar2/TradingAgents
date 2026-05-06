"""Deterministic tests for the local signal store + backtest layer.

These tests must run with no network access and no LLM API keys. They
construct a synthetic signal store, exercise the schema/migration,
import path, forward-return math, missing-price handling,
benchmark-relative math, TCA adjustment, and verify there is no
private-data leak and no order placement code path.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = REPO_ROOT / "scaffold"
sys.path.insert(0, str(SCAFFOLD))

import signal_store as ss  # noqa: E402


# ---------- helpers ---------------------------------------------------------


def _tmp_db(tmp_path: Path) -> Path:
    return tmp_path / "sig.db"


def _sample_record(**overrides) -> ss.SignalRecord:
    base = dict(
        ticker="NVDA",
        trade_date="2025-01-15",
        signal="BUY",
        confidence=72.0,
        current_price=140.0,
        provider="yfinance",
        deep_model="ollama/qwen3:8b",
        quick_model="ollama/qwen3:8b",
        schema_version="trade-plan/v3",
        risk_flags=["macro:rate-shock"],
        strategy="single",
        mode="deep",
        report_primary_path="NVDA_2025-01-15_001_trade_plan.json",
    )
    base.update(overrides)
    return ss.SignalRecord(**base)


# ---------- schema / migration ---------------------------------------------


def test_schema_creation_and_version(tmp_path: Path) -> None:
    db = _tmp_db(tmp_path)
    conn = ss.open_db(db)
    try:
        assert ss.schema_version(conn) == ss.SIGNAL_STORE_SCHEMA_VERSION
        cur = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
        tables = {row["name"] for row in cur.fetchall()}
        assert "signals" in tables
        assert "schema_meta" in tables
    finally:
        conn.close()


def test_open_db_is_idempotent(tmp_path: Path) -> None:
    db = _tmp_db(tmp_path)
    c1 = ss.open_db(db)
    c1.close()
    # Reopen — must not raise and must keep the same schema version.
    c2 = ss.open_db(db)
    try:
        assert ss.schema_version(c2) == ss.SIGNAL_STORE_SCHEMA_VERSION
    finally:
        c2.close()


# ---------- insert / idempotency -------------------------------------------


def test_record_signal_idempotent(tmp_path: Path) -> None:
    db = _tmp_db(tmp_path)
    conn = ss.open_db(db)
    try:
        rec = _sample_record()
        rid1, ins1 = ss.record_signal(conn, rec)
        rid2, ins2 = ss.record_signal(conn, rec)
        assert ins1 is True
        assert ins2 is False
        assert rid1 == rid2
        assert ss.count_signals(conn) == 1
    finally:
        conn.close()


def test_record_signal_replace_updates_in_place(tmp_path: Path) -> None:
    db = _tmp_db(tmp_path)
    conn = ss.open_db(db)
    try:
        rec = _sample_record(confidence=50.0)
        rid1, _ = ss.record_signal(conn, rec)
        rec2 = _sample_record(confidence=88.0)
        rid2, inserted = ss.record_signal(conn, rec2, replace=True)
        assert inserted is False
        assert rid1 == rid2
        rows = ss.list_signals(conn)
        assert len(rows) == 1
        assert rows[0].confidence == 88.0
    finally:
        conn.close()


def test_record_signal_requires_core_fields(tmp_path: Path) -> None:
    db = _tmp_db(tmp_path)
    conn = ss.open_db(db)
    try:
        with pytest.raises(ValueError):
            ss.record_signal(conn, ss.SignalRecord(
                ticker="", trade_date="2025-01-01", signal="BUY",
            ))
    finally:
        conn.close()


def test_list_signals_filters(tmp_path: Path) -> None:
    db = _tmp_db(tmp_path)
    conn = ss.open_db(db)
    try:
        ss.record_signal(conn, _sample_record(
            ticker="AAPL", trade_date="2025-01-02", signal="HOLD",
            report_primary_path="AAPL_2025-01-02_a.json",
        ))
        ss.record_signal(conn, _sample_record(
            ticker="NVDA", trade_date="2025-02-15", signal="BUY",
            report_primary_path="NVDA_2025-02-15_b.json",
        ))
        ss.record_signal(conn, _sample_record(
            ticker="NVDA", trade_date="2025-01-15", signal="BUY",
            report_primary_path="NVDA_2025-01-15_c.json",
        ))
        rows = ss.list_signals(conn, ticker="NVDA")
        assert {r.trade_date for r in rows} == {"2025-01-15", "2025-02-15"}
        rows = ss.list_signals(
            conn, signal="BUY", since="2025-02-01",
        )
        assert len(rows) == 1
        assert rows[0].trade_date == "2025-02-15"
    finally:
        conn.close()


# ---------- import-reports --------------------------------------------------


def _write_trade_plan(path: Path, *, ticker: str, trade_date: str,
                      signal: str, confidence: int = 60) -> None:
    plan = {
        "schema_version": "trade-plan/v3",
        "ticker": ticker,
        "trade_date": trade_date,
        "signal": signal,
        "confidence": confidence,
        "current_price": 100.0,
        "status": "fresh",
        "risk_flags": ["macro:demo"],
        "config": {"depth": "deep", "model": "ollama/qwen3:8b"},
        "no_orders_placed": True,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan), encoding="utf-8")


def test_import_reports_walks_runs_dir(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    _write_trade_plan(
        runs / "NVDA_2025-01-15_001_trade_plan.json",
        ticker="NVDA", trade_date="2025-01-15", signal="BUY",
    )
    _write_trade_plan(
        runs / "AAPL_2025-02-04_001_trade_plan.json",
        ticker="AAPL", trade_date="2025-02-04", signal="HOLD",
    )
    # A non-trade-plan json should be ignored (no_signal).
    (runs / "garbage.json").write_text(
        json.dumps({"unrelated": True}), encoding="utf-8"
    )

    db = _tmp_db(tmp_path)
    conn = ss.open_db(db)
    try:
        result = ss.import_reports(conn, runs)
        assert result["scanned"] == 3
        assert result["imported"] == 2
        assert result["no_signal"] == 1
        # Re-running is a no-op.
        result2 = ss.import_reports(conn, runs)
        assert result2["imported"] == 0
        assert result2["skipped"] == 2
        rows = ss.list_signals(conn)
        assert {r.ticker for r in rows} == {"NVDA", "AAPL"}
    finally:
        conn.close()


def test_record_from_run_payload_file(tmp_path: Path) -> None:
    """run.py-style payload with embedded trading_decision is supported."""
    payload = {
        "ticker": "MSFT",
        "trade_date": "2025-03-01",
        "provider": "ollama",
        "deep_think_llm": "qwen3:8b",
        "quick_think_llm": "qwen3:8b",
        "selected_analysts": ["market", "fundamentals"],
        "trading_decision": {
            "schema_version": "trade-plan/v3",
            "ticker": "MSFT",
            "trade_date": "2025-03-01",
            "signal": "BUY",
            "confidence": 65,
            "current_price": 415.0,
            "status": "fresh",
            "risk_flags": [],
            "config": {"x": 1},
        },
    }
    p = tmp_path / "MSFT_payload.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    rec = ss.record_from_payload_file(p)
    assert rec is not None
    assert rec.ticker == "MSFT"
    assert rec.signal == "BUY"
    assert rec.deep_model == "qwen3:8b"
    assert rec.strategy == "market,fundamentals"
    assert rec.config_hash  # non-empty (sha256[:12])


# ---------- forward returns / backtest math --------------------------------


def _sequence(start_date: str, n: int, step: float = 1.0,
              start: float = 100.0) -> dict[str, float]:
    """Build a simple yyyy-mm-dd → close map starting at start_date."""
    from datetime import date, timedelta

    d = date.fromisoformat(start_date)
    out: dict[str, float] = {}
    px = start
    for i in range(n):
        out[d.isoformat()] = px
        px += step
        d += timedelta(days=1)
    return out


def test_forward_return_basic_math(tmp_path: Path) -> None:
    db = _tmp_db(tmp_path)
    conn = ss.open_db(db)
    try:
        ss.record_signal(conn, _sample_record(
            trade_date="2025-01-02",
            report_primary_path="r1.json",
        ))
        prices = {
            "NVDA": _sequence("2025-01-02", 30, step=1.0, start=100.0),
            "SPY": _sequence("2025-01-02", 30, step=0.1, start=500.0),
        }
        bt = ss.compute_forward_returns(
            ss.list_signals(conn),
            lambda t: prices.get(t),
            horizons=(1, 5),
            benchmark="SPY",
        )
        assert bt["n_signals"] == 1
        assert bt["n_used"] == 1
        # 1d return: (101-100)/100 = 0.01
        h1 = bt["summary"]["forward_by_horizon"]["1"]
        assert h1["mean"] == pytest.approx(0.01, abs=1e-9)
        # 5d return: (105-100)/100 = 0.05
        h5 = bt["summary"]["forward_by_horizon"]["5"]
        assert h5["mean"] == pytest.approx(0.05, abs=1e-9)
        # Benchmark 1d: 0.1/500 = 0.0002
        b1 = bt["summary"]["benchmark_by_horizon"]["1"]
        assert b1["mean"] == pytest.approx(0.0002, abs=1e-9)
        # Relative: 0.01 - 0.0002 = 0.0098
        r1 = bt["summary"]["benchmark_relative_by_horizon"]["1"]
        assert r1["mean"] == pytest.approx(0.0098, abs=1e-9)
    finally:
        conn.close()


def test_sell_signal_flips_sign(tmp_path: Path) -> None:
    db = _tmp_db(tmp_path)
    conn = ss.open_db(db)
    try:
        ss.record_signal(conn, _sample_record(
            signal="SELL", trade_date="2025-01-02", report_primary_path="r1.json",
        ))
        prices = {"NVDA": _sequence("2025-01-02", 10, step=1.0, start=100.0)}
        bt = ss.compute_forward_returns(
            ss.list_signals(conn),
            lambda t: prices.get(t),
            horizons=(5,),
            benchmark=None,
        )
        # Raw return is +0.05; SELL flips to -0.05.
        assert bt["summary"]["forward_by_horizon"]["5"]["mean"] == pytest.approx(
            -0.05, abs=1e-9,
        )
        # Hit rate for SELL: signed return is -0.05 ≤ 0 → hit_rate=0
        sell = bt["summary"]["by_signal"]["SELL"]
        assert sell["hit_rate"] == 0.0
    finally:
        conn.close()


def test_missing_price_marked_not_fabricated(tmp_path: Path) -> None:
    db = _tmp_db(tmp_path)
    conn = ss.open_db(db)
    try:
        # Trade date precedes any price row → no horizon data.
        ss.record_signal(conn, _sample_record(
            trade_date="2024-12-31", report_primary_path="r1.json",
        ))
        prices = {"NVDA": _sequence("2025-01-02", 5)}
        bt = ss.compute_forward_returns(
            ss.list_signals(conn),
            lambda t: prices.get(t),
            horizons=(5,),
            benchmark=None,
        )
        assert bt["n_skipped_missing_price"] == 1
        # No fabrication: zero rows aggregated into the horizon stat.
        assert bt["summary"]["forward_by_horizon"]["5"]["n"] == 0
        assert bt["summary"]["forward_by_horizon"]["5"]["mean"] is None
    finally:
        conn.close()


def test_horizon_truncation_when_series_too_short(tmp_path: Path) -> None:
    db = _tmp_db(tmp_path)
    conn = ss.open_db(db)
    try:
        ss.record_signal(conn, _sample_record(
            trade_date="2025-01-02", report_primary_path="r1.json",
        ))
        # Only 3 rows — 1d works, 5d / 20d cannot.
        prices = {"NVDA": _sequence("2025-01-02", 3)}
        bt = ss.compute_forward_returns(
            ss.list_signals(conn),
            lambda t: prices.get(t),
            horizons=(1, 5, 20),
            benchmark=None,
        )
        h1 = bt["summary"]["forward_by_horizon"]["1"]
        h5 = bt["summary"]["forward_by_horizon"]["5"]
        h20 = bt["summary"]["forward_by_horizon"]["20"]
        assert h1["n"] == 1
        assert h5["n"] == 0
        assert h20["n"] == 0
    finally:
        conn.close()


def test_tca_haircut_is_applied(tmp_path: Path) -> None:
    db = _tmp_db(tmp_path)
    conn = ss.open_db(db)
    try:
        ss.record_signal(conn, _sample_record(
            trade_date="2025-01-02", report_primary_path="r1.json",
        ))
        prices = {"NVDA": _sequence("2025-01-02", 10, step=1.0, start=100.0)}
        bt = ss.compute_forward_returns(
            ss.list_signals(conn),
            lambda t: prices.get(t),
            horizons=(5,),
            benchmark=None,
            tca_bps_round_trip=10.0,  # 10 bps = 0.001
        )
        assert bt["summary"]["forward_by_horizon"]["5"]["mean"] == pytest.approx(
            0.05 - 0.001, abs=1e-9,
        )
    finally:
        conn.close()


def test_benchmark_relative_fallback_when_no_benchmark_data(
    tmp_path: Path,
) -> None:
    db = _tmp_db(tmp_path)
    conn = ss.open_db(db)
    try:
        ss.record_signal(conn, _sample_record(
            trade_date="2025-01-02", report_primary_path="r1.json",
        ))
        prices = {"NVDA": _sequence("2025-01-02", 10)}
        # benchmark lookup returns None → relative is None across horizons.
        bt = ss.compute_forward_returns(
            ss.list_signals(conn),
            lambda t: prices.get(t),
            horizons=(5,),
            benchmark="SPY",
            benchmark_lookup=lambda _t: None,
        )
        rel = bt["summary"]["benchmark_relative_by_horizon"]["5"]
        assert rel["n"] == 0
        assert rel["mean"] is None
    finally:
        conn.close()


def test_caveats_present(tmp_path: Path) -> None:
    db = _tmp_db(tmp_path)
    conn = ss.open_db(db)
    try:
        bt = ss.compute_forward_returns(
            [], lambda _t: None, horizons=(1,), benchmark=None,
        )
        joined = " ".join(bt["caveats"])
        assert "Historical, not predictive" in joined
        assert "TCA" in joined
    finally:
        conn.close()


# ---------- export ----------------------------------------------------------


def test_export_csv_round_trip(tmp_path: Path) -> None:
    db = _tmp_db(tmp_path)
    conn = ss.open_db(db)
    try:
        ss.record_signal(conn, _sample_record(report_primary_path="r1.json"))
        ss.record_signal(conn, _sample_record(
            ticker="AAPL", trade_date="2025-02-02",
            report_primary_path="r2.json",
        ))
        out = tmp_path / "signals.csv"
        ss.export_csv(ss.list_signals(conn), out)
        assert out.exists()
        text = out.read_text(encoding="utf-8")
        assert "ticker" in text
        assert "NVDA" in text
        assert "AAPL" in text
    finally:
        conn.close()


def test_export_xlsx_with_backtest(tmp_path: Path) -> None:
    pytest.importorskip("openpyxl")
    db = _tmp_db(tmp_path)
    conn = ss.open_db(db)
    try:
        ss.record_signal(conn, _sample_record(
            trade_date="2025-01-02", report_primary_path="r1.json",
        ))
        prices = {"NVDA": _sequence("2025-01-02", 10)}
        bt = ss.compute_forward_returns(
            ss.list_signals(conn),
            lambda t: prices.get(t),
            horizons=(1, 5), benchmark=None,
        )
        out = tmp_path / "signals.xlsx"
        ss.export_xlsx(ss.list_signals(conn), out, backtest=bt)
        assert out.exists()
        # Verify sheets are wired.
        import openpyxl

        wb = openpyxl.load_workbook(out)
        names = set(wb.sheetnames)
        assert {"Signals", "Backtest summary",
                "Backtest horizons", "Backtest by signal"} <= names
    finally:
        conn.close()


# ---------- private-data leak guard ----------------------------------------


def test_signal_record_no_holdings_or_secrets() -> None:
    """The SignalRecord schema must not include private holdings or
    free-form notes that could leak portfolio composition.
    """
    fields = set(ss._FIELDS)
    forbidden = {
        "holdings", "positions", "portfolio", "balance",
        "api_key", "secret", "token",
    }
    leaks = forbidden & fields
    assert not leaks, f"signal_store schema leaks: {leaks}"


def test_no_orders_placed_invariant() -> None:
    """signal_store must never reference order-placement APIs."""
    src = (SCAFFOLD / "signal_store.py").read_text(encoding="utf-8")
    forbidden = (
        "submit_order", "place_order", "create_order",
        "alpaca_trade_api.rest.REST", "TradingClient",
        "broker.execute", "TradeAPI(", "alpaca.trading.client",
    )
    for needle in forbidden:
        assert needle not in src, f"signal_store leaks order-placement: {needle}"


# ---------- defaults --------------------------------------------------------


def test_default_db_path_env_override(monkeypatch, tmp_path: Path) -> None:
    target = tmp_path / "custom.db"
    monkeypatch.setenv("TRADINGAGENTS_SIGNAL_DB", str(target))
    assert ss.default_db_path() == target.resolve()


def test_default_db_path_repo_local(monkeypatch) -> None:
    monkeypatch.delenv("TRADINGAGENTS_SIGNAL_DB", raising=False)
    p = ss.default_db_path()
    assert p.name == "signals.db"
    assert p.parent.name == "data"


# ---------- CLI smoke ------------------------------------------------------


def test_cli_signals_list_empty(tmp_path: Path) -> None:
    """`run_one_go signals list` on a fresh DB exits 0 with a no-rows note."""
    import subprocess

    db = tmp_path / "sig.db"
    cmd = [
        sys.executable, str(SCAFFOLD / "run_one_go.py"),
        "signals", "--db", str(db), "list",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert "no signals" in proc.stdout


def test_cli_signals_backtest_with_prices_json(tmp_path: Path) -> None:
    """End-to-end CLI: import a fake report → backtest with prices JSON."""
    import subprocess

    runs = tmp_path / "runs"
    _write_trade_plan(
        runs / "NVDA_2025-01-02_001_trade_plan.json",
        ticker="NVDA", trade_date="2025-01-02", signal="BUY",
    )
    db = tmp_path / "sig.db"
    prices = {
        "NVDA": _sequence("2025-01-02", 30, step=1.0, start=100.0),
        "SPY":  _sequence("2025-01-02", 30, step=0.1, start=500.0),
    }
    prices_path = tmp_path / "prices.json"
    prices_path.write_text(json.dumps(prices), encoding="utf-8")

    base = [
        sys.executable, str(SCAFFOLD / "run_one_go.py"),
        "signals", "--db", str(db),
    ]
    p1 = subprocess.run(
        [*base, "import-reports", "--runs-dir", str(runs)],
        capture_output=True, text=True, timeout=30,
    )
    assert p1.returncode == 0, p1.stderr
    assert "imported=1" in p1.stdout

    p2 = subprocess.run(
        [*base, "backtest",
         "--prices-json", str(prices_path),
         "--horizons", "1", "5",
         "--json"],
        capture_output=True, text=True, timeout=30,
    )
    assert p2.returncode == 0, p2.stderr
    out = json.loads(p2.stdout)
    assert out["n_used"] == 1
    assert out["summary"]["forward_by_horizon"]["1"]["mean"] == pytest.approx(
        0.01, abs=1e-9,
    )


# ---------- trading_decision auto-append integration -----------------------


def test_write_trade_plan_appends_to_signal_store(
    tmp_path: Path, monkeypatch
) -> None:
    """``write_trade_plan`` should append to the signal store (best-effort)."""
    import importlib

    monkeypatch.setenv(
        "TRADINGAGENTS_SIGNAL_DB", str(tmp_path / "from_write.db"),
    )
    # Reload the module so the env var takes effect when the helper opens
    # the DB. trading_decision reads the env at write time, so no reload
    # needed for that side; but signal_store.default_db_path is read at
    # call time, so we just need to ensure the env var is set before the
    # call happens (it is, via monkeypatch).
    from trading_decision import write_trade_plan  # type: ignore

    plan = {
        "schema_version": "trade-plan/v3",
        "ticker": "TSLA",
        "trade_date": "2025-04-04",
        "signal": "BUY",
        "confidence": 70,
        "current_price": 200.0,
        "status": "fresh",
        "risk_flags": [],
        "config": {"x": 1},
        "no_orders_placed": True,
    }
    json_path = tmp_path / "TSLA_2025-04-04_001_trade_plan.json"
    write_trade_plan(plan, json_path)
    assert json_path.exists()

    conn = ss.open_db(tmp_path / "from_write.db")
    try:
        rows = ss.list_signals(conn)
    finally:
        conn.close()
    assert len(rows) == 1
    assert rows[0].ticker == "TSLA"
    assert rows[0].signal == "BUY"


def test_write_trade_plan_disable_via_env(
    tmp_path: Path, monkeypatch
) -> None:
    """Setting the disable env var must skip the signal-store side effect."""
    monkeypatch.setenv(
        "TRADINGAGENTS_SIGNAL_DB", str(tmp_path / "disabled.db"),
    )
    monkeypatch.setenv("TRADINGAGENTS_SIGNAL_STORE_DISABLED", "1")
    from trading_decision import write_trade_plan  # type: ignore

    plan = {
        "schema_version": "trade-plan/v3",
        "ticker": "AMZN",
        "trade_date": "2025-04-04",
        "signal": "BUY",
        "confidence": 70,
        "current_price": 180.0,
        "status": "fresh",
        "risk_flags": [],
        "config": {"x": 1},
        "no_orders_placed": True,
    }
    json_path = tmp_path / "AMZN_disabled.json"
    write_trade_plan(plan, json_path)
    assert json_path.exists()
    # The DB must not have been created (or at least empty).
    db = tmp_path / "disabled.db"
    if db.exists():
        conn = sqlite3.connect(str(db))
        try:
            try:
                rows = conn.execute("SELECT COUNT(*) FROM signals").fetchone()
            except sqlite3.OperationalError:
                rows = (0,)
        finally:
            conn.close()
        assert rows[0] == 0
