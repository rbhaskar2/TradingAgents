"""Tests for the scaffold's custom post-processing agents.

These tests must run with no network access and no LLM API keys: they
inject a fake LLM, override the data-gathering hook, and verify the
config-merge / reporting plumbing in scaffold/run.py end-to-end via
its --dry-run path.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = REPO_ROOT / "scaffold"

# Make `scaffold/custom_agents.py` importable in this test module.
sys.path.insert(0, str(SCAFFOLD))

from custom_agents import (  # noqa: E402  — sys.path tweak above
    CUSTOM_ROLE_REGISTRY,
    DEFAULT_PROVIDERS,
    PROVIDER_ENV_VARS,
    CustomAgentResult,
    resolve_provider,
    run_custom_agents,
)


class _FakeLLM:
    """Minimal stand-in for a langchain chat model.

    Returns a deterministic message whose `.content` echoes what
    section it's covering, so tests can assert the right prompt was
    routed to the right role.
    """

    class _Msg:
        def __init__(self, content: str):
            self.content = content

    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    def invoke(self, messages):
        sys_msg = next((m["content"] for m in messages if m["role"] == "system"), "")
        usr_msg = next((m["content"] for m in messages if m["role"] == "user"), "")
        self.calls.append((sys_msg, usr_msg))
        # Echo the role label from the system prompt so we can assert it.
        return self._Msg(f"REPORT for: {sys_msg[:80]}")


def _gather_ok(role: str, ticker: str) -> tuple[str, bool]:
    return (f"fake-{role}-context-for-{ticker}", True)


def _gather_missing(role: str, ticker: str) -> tuple[str, bool]:
    return ("data unavailable", False)


def test_registry_covers_required_roles() -> None:
    """The custom roles the product spec asks for must all be present."""
    expected = {
        "options",
        "macro",
        "valuation",
        "congress_trading",
        "whale_activity",
        "insider_trading",
    }
    assert set(CUSTOM_ROLE_REGISTRY) >= expected
    for role, (key, title) in CUSTOM_ROLE_REGISTRY.items():
        assert key.endswith("_report")
        assert isinstance(title, str) and title


def test_run_custom_agents_happy_path_produces_report_per_role() -> None:
    llm = _FakeLLM()
    results = run_custom_agents(
        enabled_roles=["options", "macro", "valuation"],
        ticker="NVDA",
        trade_date="2024-05-10",
        llm=llm,
        base_reports={"market_report": "m", "fundamentals_report": "f"},
        gather_override=_gather_ok,
    )
    assert [r.role for r in results] == ["options", "macro", "valuation"]
    assert all(r.data_available for r in results)
    assert all(r.text.startswith("REPORT for:") for r in results)
    # Educational caveat is appended when missing from the LLM output.
    assert all("educational" in r.text.lower() for r in results)
    # Each role generated exactly one LLM call.
    assert len(llm.calls) == 3


def test_run_custom_agents_data_unavailable_adds_caveat() -> None:
    llm = _FakeLLM()
    results = run_custom_agents(
        enabled_roles=["options"],
        ticker="ZZZZ",
        trade_date="2024-05-10",
        llm=llm,
        base_reports={},
        gather_override=_gather_missing,
    )
    assert len(results) == 1
    res = results[0]
    assert res.data_available is False
    assert "data unavailable" in res.text.lower()


def test_run_custom_agents_skips_unknown_roles_silently() -> None:
    llm = _FakeLLM()
    results = run_custom_agents(
        enabled_roles=["options", "not-a-role", "valuation"],
        ticker="NVDA",
        trade_date="2024-05-10",
        llm=llm,
        base_reports={},
        gather_override=_gather_ok,
    )
    assert [r.role for r in results] == ["options", "valuation"]


def test_run_custom_agents_swallows_llm_errors() -> None:
    """A flaky LLM should not kill the run — we want a stub paragraph."""

    class Boom:
        def invoke(self, _messages):
            raise RuntimeError("provider down")

    results = run_custom_agents(
        enabled_roles=["macro"],
        ticker="NVDA",
        trade_date="2024-05-10",
        llm=Boom(),
        base_reports={"market_report": "m"},
        gather_override=_gather_ok,
    )
    assert len(results) == 1
    assert "LLM call failed" in results[0].text


def test_dry_run_reports_custom_agents(tmp_path: Path) -> None:
    """End-to-end CLI smoke: --dry-run echoes the custom_agents list."""
    cfg = {
        "run": {
            "tickers": ["NVDA"],
            "trade_date": "2024-05-10",
            "selected_analysts": ["market", "social", "news", "fundamentals"],
            "debug": False,
            "output_dir": str(tmp_path),
        },
        "llm": {
            "provider": "openai",
            "deep_think_model": "gpt-5.4-mini",
            "quick_think_model": "gpt-5.4-mini",
        },
        "custom_agents": {"enabled": ["options", "macro", "valuation"]},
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
    assert payload["custom_agents"] == ["options", "macro", "valuation"]
    assert "social" in payload["selected_analysts"]


def test_dry_run_warns_on_unknown_custom_agent(tmp_path: Path) -> None:
    cfg = {
        "run": {"tickers": ["NVDA"], "trade_date": "2024-05-10"},
        "llm": {"provider": "openai", "deep_think_model": "x", "quick_think_model": "x"},
        "custom_agents": {"enabled": ["macro", "not-a-role"]},
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    result = subprocess.run(
        [sys.executable, str(SCAFFOLD / "run.py"), "--config", str(cfg_path), "--dry-run"],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert result.returncode == 0
    payload = json.loads(result.stdout)
    assert payload["custom_agents"] == ["macro"]
    assert "not-a-role" in result.stderr


# ---------------------------------------------------------------------------
# New roles: congress_trading / whale_activity / insider_trading
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "role,report_key",
    [
        ("congress_trading", "congress_trading_report"),
        ("whale_activity", "whale_activity_report"),
        ("insider_trading", "insider_trading_report"),
    ],
)
def test_new_flow_roles_render_data_unavailable_section(role: str, report_key: str) -> None:
    """When the gather hook reports no data, the result must say so and
    NEVER fabricate trades, holders, or filings."""
    llm = _FakeLLM()
    results = run_custom_agents(
        enabled_roles=[role],
        ticker="NVDA",
        trade_date="2026-05-01",
        llm=llm,
        base_reports={},
        gather_override=_gather_missing,
    )
    assert len(results) == 1
    res = results[0]
    assert res.role == role
    assert res.report_key == report_key
    assert res.data_available is False
    # The "Data unavailable" caveat is enforced by the runner itself
    # whenever data_ok is False, regardless of LLM output.
    assert "data unavailable" in res.text.lower()


def test_new_flow_roles_data_available_path_is_grounded() -> None:
    """Happy path: the LLM is fed role-specific context and produces a
    non-empty report. We assert that the role label propagated into the
    system prompt so the LLM cannot route to the wrong section."""
    llm = _FakeLLM()
    results = run_custom_agents(
        enabled_roles=["congress_trading", "whale_activity", "insider_trading"],
        ticker="NVDA",
        trade_date="2026-05-01",
        llm=llm,
        base_reports={"market_report": "m", "fundamentals_report": "f"},
        gather_override=_gather_ok,
    )
    assert [r.role for r in results] == [
        "congress_trading",
        "whale_activity",
        "insider_trading",
    ]
    assert all(r.data_available for r in results)
    # Role labels in the system prompt route the LLM to the right section.
    sys_prompts = [s for s, _ in llm.calls]
    assert any("congressional-trading-flow" in s for s in sys_prompts)
    assert any("whale" in s for s in sys_prompts)
    assert any("insider" in s for s in sys_prompts)


def test_congress_trading_user_prompt_includes_caveats_and_no_named_filers() -> None:
    """The data-unavailable congressional prompt must list the four
    canonical caveats AND must NOT seed the LLM with politician names."""
    from custom_agents import _congress_trading_user_prompt  # noqa: PLC0415

    p = _congress_trading_user_prompt(
        ticker="NVDA",
        trade_date="2026-05-01",
        context="No congressional-trading provider configured.",
        data_ok=False,
    )
    # Caveats must be present so the LLM can't omit them silently.
    assert "45-day" in p or "45 days" in p
    assert "$1k-$50k" in p or "size buckets" in p
    assert "spousal" in p.lower()
    # No politician names — we never seed the prompt with people.
    for forbidden in ("Pelosi", "Tuberville", "McConnell", "Schumer"):
        assert forbidden not in p


def test_whale_activity_user_prompt_lists_limitations() -> None:
    from custom_agents import _whale_activity_user_prompt  # noqa: PLC0415

    p = _whale_activity_user_prompt(
        ticker="NVDA",
        trade_date="2026-05-01",
        context="(empty)",
        data_ok=False,
    )
    assert "13F" in p
    assert "dark-pool" in p.lower() or "dark pool" in p.lower()
    assert "options" in p.lower()


def test_insider_trading_user_prompt_lists_10b51_caveat() -> None:
    from custom_agents import _insider_trading_user_prompt  # noqa: PLC0415

    p = _insider_trading_user_prompt(
        ticker="NVDA",
        trade_date="2026-05-01",
        context="(empty)",
        data_ok=False,
    )
    assert "10b5-1" in p
    assert "form 4" in p.lower()


def test_resolve_provider_falls_back_to_default() -> None:
    # No config supplied → DEFAULT_PROVIDERS wins.
    assert resolve_provider("congress_trading", None) == DEFAULT_PROVIDERS["congress_trading"]
    assert resolve_provider("whale_activity", {}) == DEFAULT_PROVIDERS["whale_activity"]
    # User override wins.
    assert resolve_provider("insider_trading", {"insider_trading": "finnhub"}) == "finnhub"
    # Dict form with name key.
    assert resolve_provider(
        "insider_trading", {"insider_trading": {"name": "sec_edgar"}}
    ) == "sec_edgar"
    # Unknown role with no config and no default returns "".
    assert resolve_provider("not-a-role", None) == ""


def test_provider_env_vars_documented_for_paid_roles() -> None:
    """Each role that *would* need a paid provider documents its env var
    so users know what to set without reading code."""
    for role in ("congress_trading", "whale_activity", "insider_trading"):
        envs = PROVIDER_ENV_VARS.get(role, ())
        assert envs, f"role {role} should declare at least one provider env var"
        for env in envs:
            assert env.isupper() and "_" in env


def test_run_custom_agents_records_provider_in_result() -> None:
    """Provider name from config must surface on CustomAgentResult so the
    JSON output can show which source produced each section."""
    llm = _FakeLLM()
    results = run_custom_agents(
        enabled_roles=["whale_activity"],
        ticker="NVDA",
        trade_date="2026-05-01",
        llm=llm,
        base_reports={},
        gather_override=_gather_ok,
        providers_cfg={"whale_activity": "whalewisdom"},
    )
    assert len(results) == 1
    assert results[0].provider == "whalewisdom"


def test_dry_run_includes_new_roles_and_providers(tmp_path: Path) -> None:
    """End-to-end CLI smoke: --dry-run echoes the new roles and the
    providers map."""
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
            "enabled": [
                "options",
                "macro",
                "valuation",
                "congress_trading",
                "whale_activity",
                "insider_trading",
            ],
            "providers": {
                "congress_trading": "stub",
                "whale_activity": "yfinance",
                "insider_trading": "yfinance",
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
    assert payload["custom_agents"] == [
        "options",
        "macro",
        "valuation",
        "congress_trading",
        "whale_activity",
        "insider_trading",
    ]
    assert payload["custom_agents_providers"]["congress_trading"] == "stub"
    assert payload["custom_agents_providers"]["whale_activity"] == "yfinance"


def test_congress_trading_default_gather_does_not_fabricate(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no env vars and no provider, the default gather function for
    congress_trading must return data_ok=False — i.e. we degrade rather
    than invent filings."""
    from custom_agents import _gather_congress_trading_context  # noqa: PLC0415

    for env in PROVIDER_ENV_VARS["congress_trading"]:
        monkeypatch.delenv(env, raising=False)
    text, ok = _gather_congress_trading_context("NVDA")
    assert ok is False
    assert "do not fabricate" in text.lower() or "not fabricate" in text.lower() or "will not fabricate" in text.lower()


def test_congress_trading_default_gather_with_env_var_still_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even if a paid-provider env var is set, the *default* scaffold
    does not ship a client for it — so we must still report
    data_ok=False rather than pretending to have data."""
    from custom_agents import _gather_congress_trading_context  # noqa: PLC0415

    monkeypatch.setenv("QUIVER_API_KEY", "fake-test-key-not-real")
    text, ok = _gather_congress_trading_context("NVDA")
    assert ok is False
    assert "QUIVER_API_KEY" in text or "default scaffold does not ship a client" in text
