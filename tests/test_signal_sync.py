"""Deterministic tests for the auto sync + standard-export layer.

These tests exercise :mod:`scaffold.signal_sync`. They must run with
no network access and no LLM API keys. They:

  * verify that ``sync`` is idempotent (re-running on an unchanged
    runs_dir produces no new signal rows and the same exports);
  * verify the standard exports land under ``scaffold/runs/exports/``
    with safe names and never escape;
  * verify ``.keep`` markers protect a kept export from overwrite;
  * verify settings defaults (auto-import / auto-export ON, backtest
    OFF) and that the options-from-settings projection honours them;
  * verify the post-run hook is a no-op when both flags are off and
    that it never raises;
  * verify the offline backtest path (synthetic prices, no yfinance)
    writes ``backtest_summary.csv`` and respects the
    ``$TRADINGAGENTS_EXPORTS_DIR`` override;
  * smoke-test the public CLI ``signals sync`` so the argparse plumbing
    is covered.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = REPO_ROOT / "scaffold"
sys.path.insert(0, str(SCAFFOLD))

import signal_store as ss  # noqa: E402
import signal_sync as sync_mod  # noqa: E402


# ---------- helpers ---------------------------------------------------------


def _trade_plan(ticker: str, trade_date: str, signal: str = "BUY",
                confidence: int = 70) -> dict:
    return {
        "schema_version": "trade-plan/v3",
        "ticker": ticker,
        "trade_date": trade_date,
        "signal": signal,
        "confidence": confidence,
        "current_price": 100.0,
        "status": "fresh",
        "risk_flags": [],
        "config": {"depth": "deep"},
    }


def _seed_runs_dir(runs: Path, *records: tuple[str, str, str]) -> None:
    runs.mkdir(parents=True, exist_ok=True)
    for ticker, date_str, sig in records:
        p = runs / f"{ticker}_{date_str}_001_trade_plan.json"
        p.write_text(json.dumps(_trade_plan(ticker, date_str, sig)),
                     encoding="utf-8")


def _seed_db(monkeypatch, tmp_path: Path) -> Path:
    """Point the signal store at a tmp DB so tests don't share state."""
    db = tmp_path / "signals.db"
    monkeypatch.setenv("TRADINGAGENTS_SIGNAL_DB", str(db))
    return db


# ---------- defaults / settings projection ---------------------------------


def test_options_from_settings_defaults() -> None:
    sys.path.insert(0, str(SCAFFOLD))
    import settings as user_settings  # noqa: WPS433

    s = user_settings.Settings.fallback()
    # Documented safe defaults.
    assert s.auto_import_reports is True
    assert s.auto_export_signals is True
    assert s.auto_backtest_after_import is False
    assert s.signal_benchmark == "SPY"
    assert list(s.signal_horizons) == [1, 5, 20, 60]
    assert s.signal_tca_bps == 0.0

    opts = sync_mod.options_from_settings(s)
    assert opts.auto_import_reports is True
    assert opts.auto_export_signals is True
    assert opts.auto_backtest_after_import is False
    assert opts.benchmark == "SPY"
    assert opts.horizons == (1, 5, 20, 60)
    assert opts.tca_bps == 0.0


def test_options_from_settings_handles_none_and_dict() -> None:
    """Accept dict-shaped settings as well as Settings dataclass."""
    opts = sync_mod.options_from_settings(None)
    assert opts.auto_import_reports is True

    opts = sync_mod.options_from_settings({
        "auto_import_reports": False,
        "auto_export_signals": False,
        "auto_backtest_after_import": True,
        "signal_benchmark": "QQQ",
        "signal_horizons": [3, 10],
        "signal_tca_bps": 5.0,
    })
    assert opts.auto_import_reports is False
    assert opts.auto_export_signals is False
    assert opts.auto_backtest_after_import is True
    assert opts.benchmark == "QQQ"
    assert opts.horizons == (3, 10)
    assert opts.tca_bps == 5.0


def test_settings_validate_rejects_bad_horizons() -> None:
    sys.path.insert(0, str(SCAFFOLD))
    import settings as user_settings  # noqa: WPS433

    base = user_settings.Settings.fallback().to_dict()
    base["signal_horizons"] = [-1]
    with pytest.raises(ValueError):
        user_settings.validate_settings(base)
    base["signal_horizons"] = "abc"
    with pytest.raises(ValueError):
        user_settings.validate_settings(base)


# ---------- sync end-to-end -------------------------------------------------


def test_sync_imports_and_exports(monkeypatch, tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    exports = tmp_path / "exports"
    db = _seed_db(monkeypatch, tmp_path)
    _seed_runs_dir(
        runs,
        ("NVDA", "2025-01-15", "BUY"),
        ("AAPL", "2025-02-04", "HOLD"),
    )

    result = sync_mod.sync(
        runs_dir=runs, exports_dir=exports, db_path=db,
        do_export=True, do_import=True, run_backtest=False,
    )
    # Two new signals imported, no duplicates.
    assert result.imported == 2
    assert result.skipped_imports == 0
    assert result.total_signals == 2
    assert result.errors == [] or all(
        # The only allowed "error" is openpyxl missing; CSV must always work.
        "openpyxl" in e for e in result.errors
    )
    # signals.csv must exist and be inside the exports dir.
    csv_path = exports / sync_mod.EXPORT_SIGNALS_CSV
    assert csv_path.exists()
    assert csv_path.parent == exports
    assert "NVDA" in csv_path.read_text(encoding="utf-8")

    # last_sync.json is written.
    last = sync_mod.read_last_sync(exports)
    assert last is not None
    assert last["imported"] == 2
    assert last["total_signals"] == 2


def test_sync_is_idempotent(monkeypatch, tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    exports = tmp_path / "exports"
    db = _seed_db(monkeypatch, tmp_path)
    _seed_runs_dir(runs, ("NVDA", "2025-01-15", "BUY"))

    r1 = sync_mod.sync(runs_dir=runs, exports_dir=exports, db_path=db)
    r2 = sync_mod.sync(runs_dir=runs, exports_dir=exports, db_path=db)
    assert r1.imported == 1
    assert r2.imported == 0
    assert r2.skipped_imports == 1
    assert r2.total_signals == 1
    # The CSV is overwritten (same content) — file still there.
    assert (exports / sync_mod.EXPORT_SIGNALS_CSV).exists()


def test_sync_no_duplicate_signals_after_double_run(
    monkeypatch, tmp_path: Path,
) -> None:
    runs = tmp_path / "runs"
    db = _seed_db(monkeypatch, tmp_path)
    _seed_runs_dir(
        runs,
        ("NVDA", "2025-01-15", "BUY"),
        ("AAPL", "2025-02-04", "HOLD"),
    )
    sync_mod.sync(runs_dir=runs, exports_dir=tmp_path / "ex", db_path=db)
    sync_mod.sync(runs_dir=runs, exports_dir=tmp_path / "ex", db_path=db)
    conn = ss.open_db(db)
    try:
        rows = ss.list_signals(conn)
    finally:
        conn.close()
    assert len(rows) == 2
    # The unique key (ticker, trade_date, report_primary_path) holds.
    keys = {(r.ticker, r.trade_date, r.report_primary_path) for r in rows}
    assert len(keys) == 2


def test_sync_keep_marker_protects_export(monkeypatch, tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    exports = tmp_path / "exports"
    db = _seed_db(monkeypatch, tmp_path)
    _seed_runs_dir(runs, ("NVDA", "2025-01-15", "BUY"))

    # First sync writes signals.csv normally.
    sync_mod.sync(runs_dir=runs, exports_dir=exports, db_path=db)
    csv_path = exports / sync_mod.EXPORT_SIGNALS_CSV
    csv_path.write_text("custom-content,kept", encoding="utf-8")
    # Drop a .keep marker so the next sync must NOT overwrite it.
    (exports / (sync_mod.EXPORT_SIGNALS_CSV + ".keep")).write_text(
        "kept", encoding="utf-8",
    )

    _seed_runs_dir(runs, ("AAPL", "2025-02-04", "HOLD"))
    result = sync_mod.sync(runs_dir=runs, exports_dir=exports, db_path=db)
    assert str(csv_path) in result.protected
    # Hand-edited content survived.
    assert csv_path.read_text(encoding="utf-8") == "custom-content,kept"


def test_resolve_exports_dir_env_override(monkeypatch, tmp_path: Path) -> None:
    target = tmp_path / "env-exports"
    monkeypatch.setenv("TRADINGAGENTS_EXPORTS_DIR", str(target))
    assert sync_mod.resolve_exports_dir() == target.resolve()
    monkeypatch.delenv("TRADINGAGENTS_EXPORTS_DIR")
    # Without env, falls back to runs_dir/exports.
    assert sync_mod.resolve_exports_dir(runs_dir=tmp_path / "runs") == \
        (tmp_path / "runs" / "exports").resolve()


def test_sync_safe_paths_only_under_exports_dir(
    monkeypatch, tmp_path: Path,
) -> None:
    """Files written must live under the exports dir — never escape."""
    runs = tmp_path / "runs"
    exports = tmp_path / "exports"
    db = _seed_db(monkeypatch, tmp_path)
    _seed_runs_dir(runs, ("NVDA", "2025-01-15", "BUY"))
    result = sync_mod.sync(runs_dir=runs, exports_dir=exports, db_path=db)
    for w in result.written:
        wp = Path(w).resolve()
        assert exports.resolve() in wp.parents or wp.parent == exports.resolve(), \
            f"export {wp} escaped exports dir"


# ---------- backtest path (offline) ----------------------------------------


def test_sync_backtest_offline(monkeypatch, tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    exports = tmp_path / "exports"
    db = _seed_db(monkeypatch, tmp_path)
    _seed_runs_dir(runs, ("NVDA", "2025-01-15", "BUY"))

    # Synthetic price series — no network.
    from datetime import date, timedelta
    base = date.fromisoformat("2025-01-15")
    nvda = {(base + timedelta(days=i)).isoformat(): 100.0 + i for i in range(30)}
    spy = {(base + timedelta(days=i)).isoformat(): 500.0 + i * 0.1 for i in range(30)}

    def lookup(t: str):
        return {"NVDA": nvda, "SPY": spy}.get(t)

    result = sync_mod.sync(
        runs_dir=runs, exports_dir=exports, db_path=db,
        run_backtest=True, horizons=(1, 5),
        price_lookup=lookup, benchmark_lookup=lookup,
    )
    assert result.backtest_ran is True
    assert result.backtest_signals_used == 1
    csv_path = exports / sync_mod.EXPORT_BACKTEST_SUMMARY_CSV
    assert csv_path.exists()
    body = csv_path.read_text(encoding="utf-8")
    assert "horizon,n,mean" in body
    assert "meta:benchmark" in body


# ---------- post-run hook ---------------------------------------------------


def test_auto_sync_after_run_no_op_when_disabled(
    monkeypatch, tmp_path: Path,
) -> None:
    sys.path.insert(0, str(SCAFFOLD))
    import settings as user_settings  # noqa: WPS433

    s = user_settings.Settings.fallback()
    s.auto_import_reports = False
    s.auto_export_signals = False
    s.auto_backtest_after_import = False
    res = sync_mod.auto_sync_after_run(tmp_path / "runs", settings=s,
                                       quiet=True)
    assert res is None


def test_auto_sync_after_run_runs_default(monkeypatch, tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    exports = tmp_path / "ex"
    monkeypatch.setenv("TRADINGAGENTS_EXPORTS_DIR", str(exports))
    _seed_db(monkeypatch, tmp_path)
    _seed_runs_dir(runs, ("NVDA", "2025-01-15", "BUY"))

    sys.path.insert(0, str(SCAFFOLD))
    import settings as user_settings  # noqa: WPS433
    s = user_settings.Settings.fallback()  # defaults: import/export ON
    res = sync_mod.auto_sync_after_run(runs, settings=s, quiet=True)
    assert res is not None
    assert res.imported == 1
    assert (exports / sync_mod.EXPORT_SIGNALS_CSV).exists()


def test_auto_sync_after_run_swallows_errors(monkeypatch, tmp_path: Path) -> None:
    """Hook must never raise — even if sync blows up internally."""
    def boom(*_a, **_kw):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(sync_mod, "sync", boom)
    sys.path.insert(0, str(SCAFFOLD))
    import settings as user_settings  # noqa: WPS433
    s = user_settings.Settings.fallback()
    res = sync_mod.auto_sync_after_run(tmp_path / "runs", settings=s,
                                       quiet=True)
    assert res is None  # swallowed


# ---------- list_exports ----------------------------------------------------


def test_list_exports_reports_existence(monkeypatch, tmp_path: Path) -> None:
    exports = tmp_path / "ex"
    exports.mkdir()
    rows = sync_mod.list_exports(exports)
    # Always reports the canonical names, exists=False before any sync.
    names = [r["name"] for r in rows]
    assert sync_mod.EXPORT_SIGNALS_CSV in names
    assert sync_mod.EXPORT_BACKTEST_SUMMARY_CSV in names
    for r in rows:
        if r["name"] == sync_mod.EXPORT_SIGNALS_CSV:
            assert r["exists"] is False


# ---------- CLI smoke test (no network) ------------------------------------


def test_cli_signals_sync(monkeypatch, tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    exports = tmp_path / "exports"
    db = tmp_path / "signals.db"
    _seed_runs_dir(runs, ("NVDA", "2025-01-15", "BUY"))

    env = os.environ.copy()
    env["TRADINGAGENTS_SIGNAL_DB"] = str(db)
    env["TRADINGAGENTS_EXPORTS_DIR"] = str(exports)
    # Avoid touching the user's real settings file.
    env["TRADINGAGENTS_SETTINGS_FILE"] = str(tmp_path / "settings.yaml")

    proc = subprocess.run(
        [sys.executable, str(SCAFFOLD / "run_one_go.py"), "signals", "sync",
         "--runs-dir", str(runs), "--exports-dir", str(exports), "--json"],
        capture_output=True, text=True, env=env, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["imported"] == 1
    assert (exports / sync_mod.EXPORT_SIGNALS_CSV).exists()


# ---------- privacy / no-network guard -------------------------------------


def test_no_private_data_in_exports(monkeypatch, tmp_path: Path) -> None:
    """Imported signals are public report metadata only — never .env / secrets."""
    runs = tmp_path / "runs"
    exports = tmp_path / "ex"
    db = _seed_db(monkeypatch, tmp_path)
    _seed_runs_dir(runs, ("NVDA", "2025-01-15", "BUY"))
    # Put a fake secret in the env to make sure it never lands in the CSV.
    monkeypatch.setenv("ALPACA_API_KEY", "super-secret-test-token-xyz")
    sync_mod.sync(runs_dir=runs, exports_dir=exports, db_path=db)
    body = (exports / sync_mod.EXPORT_SIGNALS_CSV).read_text(encoding="utf-8")
    assert "super-secret-test-token-xyz" not in body
    assert "ALPACA_API_KEY" not in body
