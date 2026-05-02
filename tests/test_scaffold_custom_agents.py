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
    CustomAgentResult,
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
    """The three custom roles the product spec asks for must all be present."""
    assert set(CUSTOM_ROLE_REGISTRY) >= {"options", "macro", "valuation"}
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
