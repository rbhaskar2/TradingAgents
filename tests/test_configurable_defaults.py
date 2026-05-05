"""Tests for centrally-configurable scaffold defaults.

Covers:

  * scaffold/_defaults.py:default_ollama_model() honours
    $TRADINGAGENTS_DEFAULT_MODEL and falls back to qwen2.5:14b.
  * scaffold/_defaults.py:default_retirement_preset() honours
    $TRADINGAGENTS_RETIREMENT_PRESET (whitespace + comma separated)
    and falls back to the built-in ETF basket.
  * scaffold/run_one_go.py picks up the env override for --deep-model /
    --quick-model defaults at parse time.
  * scaffold/run_one_go.py cmd_retirement re-resolves the preset on
    each call, so $TRADINGAGENTS_RETIREMENT_PRESET takes effect without
    restarting the process.
  * scaffold/web_app.py form pre-fill follows $TRADINGAGENTS_DEFAULT_MODEL.
  * scaffold/language_guard.py GuardConfig().ollama_model defaults to
    the env-resolved value via field(default_factory=...).
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from urllib.request import urlopen

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = REPO_ROOT / "scaffold"
sys.path.insert(0, str(SCAFFOLD))

import _defaults  # noqa: E402
import language_guard  # noqa: E402
import run_one_go  # noqa: E402
import web_app  # noqa: E402


@pytest.mark.unit
class TestDefaultOllamaModel:
    def test_fallback_when_env_unset(self, monkeypatch):
        monkeypatch.delenv("TRADINGAGENTS_DEFAULT_MODEL", raising=False)
        assert _defaults.default_ollama_model() == "qwen2.5:14b"

    def test_fallback_when_env_blank(self, monkeypatch):
        monkeypatch.setenv("TRADINGAGENTS_DEFAULT_MODEL", "   ")
        assert _defaults.default_ollama_model() == "qwen2.5:14b"

    def test_env_override(self, monkeypatch):
        monkeypatch.setenv("TRADINGAGENTS_DEFAULT_MODEL", "qwen2.5:32b")
        assert _defaults.default_ollama_model() == "qwen2.5:32b"

    def test_env_override_strips_whitespace(self, monkeypatch):
        monkeypatch.setenv("TRADINGAGENTS_DEFAULT_MODEL", "  llama3.1:8b\n")
        assert _defaults.default_ollama_model() == "llama3.1:8b"


@pytest.mark.unit
class TestDefaultRetirementPreset:
    def test_fallback_when_env_unset(self, monkeypatch):
        monkeypatch.delenv("TRADINGAGENTS_RETIREMENT_PRESET", raising=False)
        out = _defaults.default_retirement_preset()
        assert out == ["VTI", "VXUS", "BND", "VOO", "QQQ", "SCHD", "VNQ"]

    def test_returns_fresh_list(self, monkeypatch):
        monkeypatch.delenv("TRADINGAGENTS_RETIREMENT_PRESET", raising=False)
        a = _defaults.default_retirement_preset()
        b = _defaults.default_retirement_preset()
        assert a is not b
        a.append("XYZ")
        assert "XYZ" not in _defaults.default_retirement_preset()

    def test_env_override_whitespace_separated(self, monkeypatch):
        monkeypatch.setenv(
            "TRADINGAGENTS_RETIREMENT_PRESET",
            "FXAIX FSPSX FXNAX FZROX",
        )
        assert _defaults.default_retirement_preset() == [
            "FXAIX", "FSPSX", "FXNAX", "FZROX",
        ]

    def test_env_override_comma_separated_uppercased(self, monkeypatch):
        monkeypatch.setenv(
            "TRADINGAGENTS_RETIREMENT_PRESET",
            "fxaix, fspsx ,fxnax",
        )
        assert _defaults.default_retirement_preset() == [
            "FXAIX", "FSPSX", "FXNAX",
        ]

    def test_env_override_dedupes_preserving_order(self, monkeypatch):
        monkeypatch.setenv(
            "TRADINGAGENTS_RETIREMENT_PRESET",
            "VTI VXUS VTI BND",
        )
        assert _defaults.default_retirement_preset() == [
            "VTI", "VXUS", "BND",
        ]

    def test_env_override_drops_invalid_tokens(self, monkeypatch):
        monkeypatch.setenv(
            "TRADINGAGENTS_RETIREMENT_PRESET",
            "VTI not_a_ticker!! VXUS 1FOO BND",
        )
        # "not_a_ticker!!" has invalid chars, "1FOO" starts with a digit.
        assert _defaults.default_retirement_preset() == ["VTI", "VXUS", "BND"]

    def test_env_override_falls_back_when_all_invalid(self, monkeypatch):
        monkeypatch.setenv("TRADINGAGENTS_RETIREMENT_PRESET", "!!! ###")
        assert _defaults.default_retirement_preset() == [
            "VTI", "VXUS", "BND", "VOO", "QQQ", "SCHD", "VNQ",
        ]


@pytest.mark.unit
class TestRunOneGoModelDefault:
    def test_argparse_default_follows_env(self, monkeypatch):
        monkeypatch.setenv("TRADINGAGENTS_DEFAULT_MODEL", "phi3:14b")
        # _add_common_run_flags binds the default at parse time, so we
        # must rebuild the parser after the env var changes.
        parser = run_one_go.build_parser()
        args = parser.parse_args(["single", "NVDA"])
        assert args.deep_model == "phi3:14b"
        assert args.quick_model == "phi3:14b"

    def test_argparse_default_fallback(self, monkeypatch):
        monkeypatch.delenv("TRADINGAGENTS_DEFAULT_MODEL", raising=False)
        parser = run_one_go.build_parser()
        args = parser.parse_args(["single", "NVDA"])
        assert args.deep_model == "qwen2.5:14b"
        assert args.quick_model == "qwen2.5:14b"


@pytest.mark.unit
class TestRunOneGoRetirementPreset:
    def test_cmd_retirement_uses_env_preset(self, monkeypatch):
        monkeypatch.setenv(
            "TRADINGAGENTS_RETIREMENT_PRESET",
            "FXAIX FSPSX FXNAX",
        )

        captured: dict = {}

        def fake_run_with_yaml(cfg, dry_run):
            captured["cfg"] = cfg
            return 0

        monkeypatch.setattr(run_one_go, "_run_with_yaml", fake_run_with_yaml)

        parser = run_one_go.build_parser()
        args = parser.parse_args(["retirement", "--dry-run"])
        # Mirror the deferred-default resolution main() performs.
        if getattr(args, "trade_date", None) is None:
            args.trade_date = run_one_go.today_iso()
        run_one_go.cmd_retirement(args)

        assert captured["cfg"]["run"]["tickers"] == [
            "FXAIX", "FSPSX", "FXNAX",
        ]


@pytest.mark.unit
class TestWebAppModelDefault:
    def _serve_and_get(self):
        srv = web_app.make_server("127.0.0.1", 0, None)
        host, port = srv.server_address
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with urlopen(f"http://{host}:{port}/") as resp:
                return resp.read().decode("utf-8")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_form_prefills_env_model(self, monkeypatch):
        monkeypatch.setenv("TRADINGAGENTS_DEFAULT_MODEL", "qwen2.5:32b")
        html = self._serve_and_get()
        assert 'value="qwen2.5:32b"' in html
        # Placeholder must be substituted.
        assert "__DEFAULT_MODEL__" not in html

    def test_form_prefills_fallback_model(self, monkeypatch):
        monkeypatch.delenv("TRADINGAGENTS_DEFAULT_MODEL", raising=False)
        html = self._serve_and_get()
        assert 'value="qwen2.5:14b"' in html

    def test_form_default_is_html_escaped(self, monkeypatch):
        # Defensive: even if a user exports a weird-looking model name,
        # it must be HTML-escaped before injection.
        monkeypatch.setenv("TRADINGAGENTS_DEFAULT_MODEL", '<script>alert(1)</script>')
        html = self._serve_and_get()
        assert "<script>alert(1)</script>" not in html
        assert "&lt;script&gt;" in html


@pytest.mark.unit
class TestLanguageGuardModelDefault:
    def test_guardconfig_default_model_follows_env(self, monkeypatch):
        monkeypatch.setenv("TRADINGAGENTS_DEFAULT_MODEL", "llama3.1:70b")
        cfg = language_guard.GuardConfig()
        assert cfg.ollama_model == "llama3.1:70b"

    def test_guardconfig_default_model_fallback(self, monkeypatch):
        monkeypatch.delenv("TRADINGAGENTS_DEFAULT_MODEL", raising=False)
        cfg = language_guard.GuardConfig()
        assert cfg.ollama_model == "qwen2.5:14b"

    def test_guardconfig_explicit_model_wins(self, monkeypatch):
        monkeypatch.setenv("TRADINGAGENTS_DEFAULT_MODEL", "llama3.1:70b")
        cfg = language_guard.GuardConfig(ollama_model="phi3")
        assert cfg.ollama_model == "phi3"


@pytest.mark.unit
class TestRetirementRosterAutoRoute:
    def test_portfolio_csv_with_retirement_layout_routes_to_analyzer(self, monkeypatch):
        # Build a minimal retirement-plan-style CSV payload: Symbol +
        # Asset Class + period-return columns is the detector signature.
        csv_payload = (
            b"Tier,Symbol,Fund Name,Asset Class,Category,"
            b"1 Year %,3 Year %,5 Year %,10 Year/LOF %,Returns As Of\n"
            b"Tier 1,FXAIX,Fidelity 500 Index,US Equity,Large Blend,"
            b"22.0,9.5,12.0,11.0,2026-01-31\n"
        )
        # The stand-in retirement_funds module is used by the detector;
        # only assert the auto-route happens when it returns True.
        monkeypatch.setattr(web_app, "_is_retirement_roster", lambda payload: True)

        form = {
            "mode": "portfolio",
            "depth": "lite",
            "provider": "ollama",
            "trade_date": web_app.today_iso(),
            "deep_model": "qwen2.5:14b",
            "quick_model": "qwen2.5:14b",
            "csv": ("retirement_plan_funds.csv", csv_payload),
        }
        job = web_app.build_job_from_form(form)
        assert job.mode == "retirement-funds"
        # The synthesized run_one_go command must reflect the redirect.
        assert "retirement-funds" in job.cmd

    def test_portfolio_csv_without_retirement_layout_stays_portfolio(self, monkeypatch):
        monkeypatch.setattr(web_app, "_is_retirement_roster", lambda payload: False)

        form = {
            "mode": "portfolio",
            "depth": "lite",
            "provider": "ollama",
            "trade_date": web_app.today_iso(),
            "deep_model": "qwen2.5:14b",
            "quick_model": "qwen2.5:14b",
            "csv": ("positions.csv", b"Symbol,Quantity\nNVDA,10\n"),
        }
        job = web_app.build_job_from_form(form)
        assert job.mode == "portfolio"
        assert "portfolio" in job.cmd
