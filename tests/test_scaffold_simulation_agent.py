"""Tests for the scaffold's simulation custom agent.

These tests must run with no network access and no LLM API keys. They
inject deterministic numerical context and a fake LLM, then assert that

* the structured Monte Carlo output has the expected horizons / scenario
  / percentile shape;
* the heuristic fallback engages when volatility data is missing and
  flags the report as degraded;
* the factor-impact breakdown reflects which upstream reports were
  passed in;
* `run_custom_agents` round-trips the simulation role with `structured`
  attached to the result; and
* the scaffold dry-run echoes the simulation config block.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = REPO_ROOT / "scaffold"
sys.path.insert(0, str(SCAFFOLD))

from custom_agents import (  # noqa: E402  — sys.path tweak above
    CUSTOM_ROLE_REGISTRY,
    SIMULATION_DEFAULTS,
    _factor_impact_breakdown,
    _monte_carlo_terminal_prices,
    _percentile,
    run_custom_agents,
    run_simulation,
)
import random  # noqa: E402


class _FakeLLM:
    """Minimal langchain-style stand-in: echoes the system role label."""

    class _Msg:
        def __init__(self, content: str):
            self.content = content

    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    def invoke(self, messages):
        sys_msg = next((m["content"] for m in messages if m["role"] == "system"), "")
        usr_msg = next((m["content"] for m in messages if m["role"] == "user"), "")
        self.calls.append((sys_msg, usr_msg))
        return self._Msg(f"REPORT for: {sys_msg[:80]}")


def _ok_gather(_ticker: str) -> tuple[dict, bool]:
    return (
        {
            "last_price": 100.0,
            "annual_vol": 0.30,
            "history_days": 120,
            "vol_source": "test_fixture",
            "notes": [],
        },
        True,
    )


def _missing_gather(_ticker: str) -> tuple[dict, bool]:
    return (
        {
            "last_price": None,
            "annual_vol": None,
            "history_days": 0,
            "vol_source": "unavailable",
            "notes": ["test fixture: yfinance not available"],
        },
        False,
    )


def _no_vol_gather(_ticker: str) -> tuple[dict, bool]:
    """Last price present, vol missing — exercises the heuristic fallback."""
    return (
        {
            "last_price": 50.0,
            "annual_vol": None,
            "history_days": 5,
            "vol_source": "unavailable",
            "notes": ["only 5 closes available"],
        },
        False,
    )


# --- Registry / module-level invariants ------------------------------------


def test_simulation_role_is_registered() -> None:
    assert "simulation" in CUSTOM_ROLE_REGISTRY
    key, title = CUSTOM_ROLE_REGISTRY["simulation"]
    assert key == "simulation_report"
    assert "simulation" in title.lower() or "scenario" in title.lower()


def test_simulation_defaults_cover_required_horizons() -> None:
    assert set(SIMULATION_DEFAULTS["horizons"]) == {"1_week", "1_month", "3_months"}
    assert SIMULATION_DEFAULTS["monte_carlo_paths"] >= 100
    assert SIMULATION_DEFAULTS["volatility_source"] in ("yfinance", "heuristic")
    # Phase-0 hardening: default seed is None ("draw fresh entropy") so
    # consecutive runs do not produce identical bands. Tests / configs
    # that need reproducibility must set an explicit seed.
    assert SIMULATION_DEFAULTS["random_seed"] is None


# --- Numerical helpers ------------------------------------------------------


def test_percentile_basic() -> None:
    xs = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert _percentile(xs, 0) == 1.0
    assert _percentile(xs, 50) == 3.0
    assert _percentile(xs, 100) == 5.0


def test_monte_carlo_paths_terminal_prices_sorted_and_bounded() -> None:
    rng = random.Random(123)
    terminals = _monte_carlo_terminal_prices(
        last_price=100.0,
        annual_vol=0.30,
        annual_drift=0.0,
        trading_days=21,
        paths=1000,
        rng=rng,
    )
    assert len(terminals) == 1000
    assert terminals == sorted(terminals)
    # All positive (GBM never produces negative prices).
    assert all(p > 0 for p in terminals)
    # Median should be in the same order of magnitude as last price.
    median = terminals[500]
    assert 70.0 < median < 140.0


# --- run_simulation ---------------------------------------------------------


def test_run_simulation_full_path_produces_expected_shape() -> None:
    structured, ok = run_simulation(
        ticker="NVDA",
        trade_date="2026-05-01",
        base_reports={
            "market_report": "trend up",
            "fundamentals_report": "good earnings",
            "news_report": "no major events",
        },
        config={"monte_carlo_paths": 500, "random_seed": 42},
        gather_override=_ok_gather,
    )
    assert ok is True
    assert structured["method"] == "monte_carlo_gbm"
    assert set(structured["horizons"]) == {"1_week", "1_month", "3_months"}
    for h in ("1_week", "1_month", "3_months"):
        block = structured["horizons"][h]
        assert block["data_available"] is True
        assert set(block["scenarios"]) == {"bear", "base", "bull"}
        assert set(block["percentiles"]) == {"p5", "p25", "p50", "p75", "p95"}
        # Bands should be ordered.
        sc = block["scenarios"]
        assert sc["bear"] <= sc["base"] <= sc["bull"]
        pc = block["percentiles"]
        assert pc["p5"] <= pc["p25"] <= pc["p50"] <= pc["p75"] <= pc["p95"]
    # Factor breakdown reflects the inputs we passed.
    factors = structured["factor_impacts"]
    assert factors["news_items"]["available"] is True
    assert factors["fundamentals"]["available"] is True
    assert factors["technicals"]["available"] is True
    # No sentiment / macro / valuation reports were passed.
    assert factors["sentiment"]["available"] is False


def test_run_simulation_heuristic_fallback_when_vol_missing() -> None:
    structured, ok = run_simulation(
        ticker="ZZZZ",
        trade_date="2026-05-01",
        base_reports={},
        config={"monte_carlo_paths": 200, "random_seed": 7},
        gather_override=_no_vol_gather,
    )
    assert ok is False
    assert structured["method"] == "heuristic_band"
    # Last price was present, so we still got bands.
    assert structured["horizons"]["1_month"]["data_available"] is True
    # Caveats explicitly mention the heuristic fallback.
    assert any(
        "heuristic" in c.lower() for c in structured["caveats"]
    )


def test_run_simulation_unavailable_when_no_price() -> None:
    structured, ok = run_simulation(
        ticker="ZZZZ",
        trade_date="2026-05-01",
        base_reports={},
        gather_override=_missing_gather,
    )
    assert ok is False
    assert structured["method"] == "unavailable"
    for block in structured["horizons"].values():
        assert block["data_available"] is False


def test_phase0_default_seed_is_random_and_disclosed() -> None:
    """Phase-0 hardening: default seed handling MUST be 'random',
    disclosed in caveats, and surfaced in the config block. No more
    hard-coded 1729 illusion of stability."""
    structured, _ = run_simulation(
        ticker="NVDA",
        trade_date="2026-05-01",
        base_reports={},
        config={"monte_carlo_paths": 100},  # no seed → default
        gather_override=_ok_gather,
    )
    assert structured["config"]["random_seed_source"] == "random"
    assert any(
        "seed source" in c.lower() or "seed_source" in c.lower()
        for c in structured["caveats"]
    )


def test_phase0_ticker_date_seed_is_deterministic() -> None:
    """When seed='ticker_date', two runs with the same (ticker, date)
    must produce identical bands, but a different ticker must NOT."""
    a, _ = run_simulation(
        ticker="NVDA",
        trade_date="2026-05-01",
        base_reports={},
        config={"monte_carlo_paths": 200, "random_seed": "ticker_date"},
        gather_override=_ok_gather,
    )
    b, _ = run_simulation(
        ticker="NVDA",
        trade_date="2026-05-01",
        base_reports={},
        config={"monte_carlo_paths": 200, "random_seed": "ticker_date"},
        gather_override=_ok_gather,
    )
    c, _ = run_simulation(
        ticker="AMD",
        trade_date="2026-05-01",
        base_reports={},
        config={"monte_carlo_paths": 200, "random_seed": "ticker_date"},
        gather_override=_ok_gather,
    )
    assert a["config"]["random_seed_source"] == "ticker_date"
    assert (
        a["horizons"]["1_month"]["percentiles"]
        == b["horizons"]["1_month"]["percentiles"]
    )
    assert (
        a["horizons"]["1_month"]["percentiles"]
        != c["horizons"]["1_month"]["percentiles"]
    )


def test_run_simulation_respects_seed_for_reproducibility() -> None:
    a, _ = run_simulation(
        ticker="NVDA",
        trade_date="2026-05-01",
        base_reports={},
        config={"monte_carlo_paths": 500, "random_seed": 12345},
        gather_override=_ok_gather,
    )
    b, _ = run_simulation(
        ticker="NVDA",
        trade_date="2026-05-01",
        base_reports={},
        config={"monte_carlo_paths": 500, "random_seed": 12345},
        gather_override=_ok_gather,
    )
    assert a["horizons"]["1_month"]["percentiles"] == b["horizons"]["1_month"]["percentiles"]


def test_run_simulation_horizons_subset_works() -> None:
    structured, _ = run_simulation(
        ticker="NVDA",
        trade_date="2026-05-01",
        base_reports={},
        config={"horizons": ["1_week"], "monte_carlo_paths": 100, "random_seed": 1},
        gather_override=_ok_gather,
    )
    assert list(structured["horizons"]) == ["1_week"]


def test_factor_impact_breakdown_marks_unavailable_when_no_reports() -> None:
    factors = _factor_impact_breakdown({})
    for fname in (
        "news_items",
        "macro_economics",
        "socio_economic",
        "technicals",
        "fundamentals",
        "sentiment",
        "idiosyncratic_company_risk",
    ):
        assert fname in factors
        assert factors[fname]["available"] is False


# --- run_custom_agents wiring ----------------------------------------------


def test_run_custom_agents_simulation_attaches_structured() -> None:
    llm = _FakeLLM()
    results = run_custom_agents(
        enabled_roles=["simulation"],
        ticker="NVDA",
        trade_date="2026-05-01",
        llm=llm,
        base_reports={"market_report": "m", "news_report": "n"},
        simulation_config={"monte_carlo_paths": 200, "random_seed": 1},
        simulation_gather_override=_ok_gather,
    )
    assert len(results) == 1
    res = results[0]
    assert res.role == "simulation"
    assert res.report_key == "simulation_report"
    assert res.data_available is True
    assert res.structured is not None
    assert "horizons" in res.structured
    assert res.text.startswith("REPORT for:")
    # Educational caveat appended.
    assert "educational" in res.text.lower()


def test_run_custom_agents_simulation_degraded_prepends_warning() -> None:
    llm = _FakeLLM()
    results = run_custom_agents(
        enabled_roles=["simulation"],
        ticker="ZZZZ",
        trade_date="2026-05-01",
        llm=llm,
        base_reports={},
        simulation_config={"monte_carlo_paths": 100, "random_seed": 1},
        simulation_gather_override=_no_vol_gather,
    )
    assert len(results) == 1
    res = results[0]
    assert res.data_available is False
    # Either the LLM stub was extended with the degraded warning OR the
    # narrative already contains 'degraded' / 'data unavailable'.
    assert (
        "degraded" in res.text.lower()
        or "data unavailable" in res.text.lower()
    )


def test_run_custom_agents_runs_simulation_alongside_other_roles() -> None:
    llm = _FakeLLM()
    results = run_custom_agents(
        enabled_roles=["simulation", "macro"],
        ticker="NVDA",
        trade_date="2026-05-01",
        llm=llm,
        base_reports={"market_report": "m"},
        gather_override=lambda role, ticker: ("ctx", True),
        simulation_config={"monte_carlo_paths": 100, "random_seed": 1},
        simulation_gather_override=_ok_gather,
    )
    assert [r.role for r in results] == ["simulation", "macro"]
    sim = results[0]
    macro = results[1]
    assert sim.structured is not None
    assert macro.structured is None


# --- End-to-end dry-run -----------------------------------------------------


def test_dry_run_echoes_simulation_config(tmp_path: Path) -> None:
    cfg = {
        "run": {
            "tickers": ["NVDA"],
            "trade_date": "2026-05-01",
            "selected_analysts": ["market", "social", "news", "fundamentals"],
            "debug": False,
            "output_dir": str(tmp_path),
        },
        "llm": {
            "provider": "openai",
            "deep_think_model": "gpt-5.4-mini",
            "quick_think_model": "gpt-5.4-mini",
        },
        "custom_agents": {
            "enabled": ["simulation"],
            "simulation": {
                "horizons": ["1_week", "1_month"],
                "monte_carlo_paths": 1500,
                "volatility_source": "yfinance",
                "include_factor_impacts": True,
                "random_seed": 99,
            },
        },
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    result = subprocess.run(
        [sys.executable, str(SCAFFOLD / "run.py"), "--config", str(cfg_path), "--dry-run"],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["custom_agents"] == ["simulation"]
    assert payload["simulation_config"]["monte_carlo_paths"] == 1500
    assert payload["simulation_config"]["random_seed"] == 99
    assert payload["simulation_config"]["horizons"] == ["1_week", "1_month"]


def test_dry_run_simulation_config_optional(tmp_path: Path) -> None:
    """Omitting the `simulation` block must not crash the dry-run."""
    cfg = {
        "run": {"tickers": ["NVDA"], "trade_date": "2026-05-01"},
        "llm": {"provider": "openai", "deep_think_model": "x", "quick_think_model": "x"},
        "custom_agents": {"enabled": ["simulation"]},
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    result = subprocess.run(
        [sys.executable, str(SCAFFOLD / "run.py"), "--config", str(cfg_path), "--dry-run"],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["custom_agents"] == ["simulation"]
    # Empty dict means "use defaults from custom_agents.py".
    assert payload["simulation_config"] == {}
