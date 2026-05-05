"""Tests for the user-configurable data-sources schema.

Covers:

  * scaffold/settings.py — DataSource dataclass, validate_settings,
    no-secret guard, alias normalization, resolve_data_provider_order,
    core_stock_apis_string, chosen_data_provider.
  * scaffold/preflight.py — check_data_providers (OK / WARN / FAIL,
    redaction of key values).
  * scaffold/run_one_go.py — generated YAML embeds the resolved
    provider order + chosen-provider metadata.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = REPO_ROOT / "scaffold"
sys.path.insert(0, str(SCAFFOLD))

import settings as user_settings  # noqa: E402
import preflight  # noqa: E402
import run_one_go  # noqa: E402


@pytest.fixture()
def tmp_settings(tmp_path, monkeypatch):
    p = tmp_path / "config.yaml"
    monkeypatch.setenv("TRADINGAGENTS_SETTINGS_FILE", str(p))
    return p


# ---------------------------------------------------------------------------
# Schema + validation
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestDataSourceValidation:
    def test_default_settings_have_no_data_sources(self):
        s = user_settings.Settings.fallback()
        assert s.data_sources == []

    def test_validate_full_data_source_payload(self):
        payload = {
            "data_sources": [
                {
                    "name": "alpaca",
                    "type": "alpaca",
                    "enabled": True,
                    "priority": 10,
                    "api_key_env_var": "ALPACA_API_KEY",
                    "api_secret_env_var": "ALPACA_SECRET_KEY",
                    "notes": "primary OHLCV",
                },
                {
                    "name": "yahoo",
                    "type": "yahoo",
                    "enabled": True,
                    "priority": 50,
                },
            ]
        }
        s = user_settings.validate_settings(payload)
        assert len(s.data_sources) == 2
        assert s.data_sources[0].type == "alpaca"
        assert s.data_sources[0].api_key_env_var == "ALPACA_API_KEY"
        assert s.data_sources[1].type == "yahoo"

    def test_yfinance_alias_normalized_to_yahoo(self):
        s = user_settings.validate_settings(
            {"data_sources": [{"name": "yfinance", "type": "yfinance"}]}
        )
        assert s.data_sources[0].type == "yahoo"
        assert s.data_sources[0].name == "yahoo"

    def test_invalid_provider_type_rejected(self):
        with pytest.raises(ValueError, match="invalid data_sources"):
            user_settings.validate_settings(
                {"data_sources": [{"name": "x", "type": "BOGUS"}]}
            )

    def test_invalid_env_var_name_rejected(self):
        with pytest.raises(ValueError, match="api_key_env_var"):
            user_settings.validate_settings(
                {"data_sources": [{
                    "name": "alpaca", "type": "alpaca",
                    "api_key_env_var": "lowercase_bad",
                }]}
            )

    def test_raw_api_key_rejected(self):
        # The user must NEVER persist a raw key in the settings file.
        # The recursive guard catches the credential-shaped child key
        # even when it's nested inside a data_sources row.
        with pytest.raises(ValueError, match="credential-shaped"):
            user_settings.validate_settings({
                "data_sources": [{
                    "name": "alpaca", "type": "alpaca",
                    "api_key": "PKABC123",
                }],
            })

    def test_raw_secret_rejected(self):
        with pytest.raises(ValueError, match="credential-shaped"):
            user_settings.validate_settings({
                "data_sources": [{
                    "name": "alpaca", "type": "alpaca",
                    "secret": "shhhh",
                }],
            })

    def test_env_var_suffix_keys_allowed(self):
        # api_key_env_var contains 'api_key' but is the *name* of the
        # env var, not the value. Must be permitted.
        s = user_settings.validate_settings({
            "data_sources": [{
                "name": "alpaca", "type": "alpaca",
                "api_key_env_var": "ALPACA_API_KEY",
                "api_secret_env_var": "ALPACA_SECRET_KEY",
            }],
        })
        assert s.data_sources[0].api_key_env_var == "ALPACA_API_KEY"

    def test_duplicate_rows_rejected(self):
        with pytest.raises(ValueError, match="duplicate"):
            user_settings.validate_settings({
                "data_sources": [
                    {"name": "alpaca", "type": "alpaca"},
                    {"name": "alpaca", "type": "alpaca"},
                ]
            })

    def test_priority_out_of_range_rejected(self):
        with pytest.raises(ValueError, match="priority"):
            user_settings.validate_settings({
                "data_sources": [{
                    "name": "alpaca", "type": "alpaca",
                    "priority": -1,
                }]
            })

    def test_enabled_must_be_bool(self):
        with pytest.raises(ValueError, match="enabled must be a boolean"):
            user_settings.validate_settings({
                "data_sources": [{
                    "name": "alpaca", "type": "alpaca",
                    "enabled": "yes",
                }]
            })


# ---------------------------------------------------------------------------
# Round-trip persistence
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestPersistence:
    def test_save_load_round_trip_keeps_data_sources(self, tmp_settings):
        s = user_settings.Settings.fallback()
        s.data_sources = [
            user_settings.DataSource(
                name="alpaca", type="alpaca", priority=10,
                api_key_env_var="ALPACA_API_KEY",
                api_secret_env_var="ALPACA_SECRET_KEY",
            ),
            user_settings.DataSource(name="yahoo", type="yahoo", priority=50),
        ]
        user_settings.save_settings(s, tmp_settings)
        loaded = user_settings.load_settings(tmp_settings)
        assert len(loaded.data_sources) == 2
        assert loaded.data_sources[0].api_key_env_var == "ALPACA_API_KEY"

    def test_saved_yaml_does_not_contain_real_keys(self, tmp_settings, monkeypatch):
        monkeypatch.setenv("ALPACA_API_KEY", "PK_REAL_VALUE")
        monkeypatch.setenv("ALPACA_SECRET_KEY", "SECRET_REAL_VALUE")
        s = user_settings.Settings.fallback()
        s.data_sources = [
            user_settings.DataSource(
                name="alpaca", type="alpaca",
                api_key_env_var="ALPACA_API_KEY",
                api_secret_env_var="ALPACA_SECRET_KEY",
            ),
        ]
        user_settings.save_settings(s, tmp_settings)
        text = tmp_settings.read_text(encoding="utf-8")
        assert "PK_REAL_VALUE" not in text
        assert "SECRET_REAL_VALUE" not in text
        # But the env-var *names* should be present (that's the point).
        assert "ALPACA_API_KEY" in text


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestResolution:
    def test_default_order_is_alpaca_then_yahoo(self):
        s = user_settings.Settings.fallback()
        order = user_settings.resolve_data_provider_order(s, env={})
        assert [r["type"] for r in order] == ["alpaca", "yahoo"]
        # Alpaca creds missing → yahoo gets chosen.
        chosen = user_settings.chosen_data_provider(order)
        assert chosen["used"] == "yahoo"
        assert "alpaca credentials missing" in chosen["fallback_reason"]

    def test_default_order_chooses_alpaca_when_creds_present(self):
        s = user_settings.Settings.fallback()
        order = user_settings.resolve_data_provider_order(
            s, env={"ALPACA_API_KEY": "x", "ALPACA_SECRET_KEY": "y"},
        )
        chosen = user_settings.chosen_data_provider(order)
        assert chosen["used"] == "alpaca"
        assert chosen["fallback_reason"] == ""

    def test_apca_fallback_keys_satisfy_alpaca(self):
        s = user_settings.Settings.fallback()
        order = user_settings.resolve_data_provider_order(
            s, env={"APCA_API_KEY_ID": "x", "APCA_API_SECRET_KEY": "y"},
        )
        alpaca_row = [r for r in order if r["type"] == "alpaca"][0]
        assert alpaca_row["credentials_present"] is True

    def test_user_priority_overrides_default_order(self):
        s = user_settings.validate_settings({
            "data_sources": [
                {"name": "yahoo", "type": "yahoo", "priority": 1},
                {
                    "name": "alpaca", "type": "alpaca", "priority": 99,
                    "api_key_env_var": "ALPACA_API_KEY",
                    "api_secret_env_var": "ALPACA_SECRET_KEY",
                },
            ]
        })
        order = user_settings.resolve_data_provider_order(
            s, env={"ALPACA_API_KEY": "x", "ALPACA_SECRET_KEY": "y"},
        )
        assert order[0]["type"] == "yahoo"
        assert order[1]["type"] == "alpaca"
        chosen = user_settings.chosen_data_provider(order)
        assert chosen["used"] == "yahoo"

    def test_disabled_rows_pushed_to_end(self):
        s = user_settings.validate_settings({
            "data_sources": [
                {"name": "alpaca", "type": "alpaca", "priority": 1, "enabled": False},
                {"name": "yahoo", "type": "yahoo", "priority": 100},
            ]
        })
        order = user_settings.resolve_data_provider_order(s, env={})
        assert order[0]["type"] == "yahoo"
        assert order[0]["enabled"] is True
        assert order[-1]["type"] == "alpaca"
        assert order[-1]["enabled"] is False

    def test_custom_provider_marked_not_implemented(self):
        s = user_settings.validate_settings({
            "data_sources": [
                {
                    "name": "polygon", "type": "custom", "priority": 1,
                    "api_key_env_var": "POLYGON_API_KEY",
                },
                {"name": "yahoo", "type": "yahoo", "priority": 100},
            ]
        })
        order = user_settings.resolve_data_provider_order(
            s, env={"POLYGON_API_KEY": "x"},
        )
        polygon = [r for r in order if r["name"] == "polygon"][0]
        assert polygon["implemented"] is False
        # Even though credentials are present, we don't pick it because
        # there is no built-in adapter.
        chosen = user_settings.chosen_data_provider(order)
        assert chosen["used"] == "yahoo"
        assert "polygon" in chosen["fallback_reason"]

    def test_core_stock_apis_string_redacts_alpaca_without_creds(self):
        s = user_settings.Settings.fallback()
        order = user_settings.resolve_data_provider_order(s, env={})
        # Alpaca first in default order, but no creds → drop it.
        assert user_settings.core_stock_apis_string(order) == "yfinance"

    def test_core_stock_apis_string_with_alpaca_creds(self):
        s = user_settings.Settings.fallback()
        order = user_settings.resolve_data_provider_order(
            s, env={"ALPACA_API_KEY": "x", "ALPACA_SECRET_KEY": "y"},
        )
        assert user_settings.core_stock_apis_string(order) == "alpaca,yfinance"


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestPreflightDataProviders:
    def test_default_with_no_alpaca_is_warn(self):
        loader = lambda: user_settings.Settings.fallback()
        r = preflight.check_data_providers(settings_loader=loader, env={})
        assert r.status == preflight.WARN
        # Should mention alpaca creds missing as the issue.
        assert any("creds missing" in i for i in r.detail["issues"])
        # Yahoo still ready.
        ready = [row for row in r.detail["order"] if row["status"] == "ready"]
        assert any(row["type"] == "yahoo" for row in ready)

    def test_alpaca_with_creds_is_ok(self):
        loader = lambda: user_settings.Settings.fallback()
        r = preflight.check_data_providers(
            settings_loader=loader,
            env={"ALPACA_API_KEY": "x", "ALPACA_SECRET_KEY": "y"},
        )
        assert r.status == preflight.OK
        assert r.detail["chosen"]["used"] == "alpaca"

    def test_no_usable_provider_is_fail(self):
        s = user_settings.validate_settings({
            "data_sources": [
                {"name": "polygon", "type": "custom",
                 "api_key_env_var": "POLYGON_API_KEY"},
            ]
        })
        r = preflight.check_data_providers(
            settings_loader=lambda: s,
            env={"POLYGON_API_KEY": "x"},
        )
        assert r.status == preflight.FAIL

    def test_preflight_does_not_leak_key_values(self):
        loader = lambda: user_settings.Settings.fallback()
        r = preflight.check_data_providers(
            settings_loader=loader,
            env={"ALPACA_API_KEY": "PK_SECRET_VALUE",
                 "ALPACA_SECRET_KEY": "SHHH_SECRET"},
        )
        # Render to JSON the same way preflight.render_json does.
        from dataclasses import asdict
        text = str(asdict(r))
        assert "PK_SECRET_VALUE" not in text
        assert "SHHH_SECRET" not in text
        # Names are fine to surface.
        assert "ALPACA_API_KEY" in text


# ---------------------------------------------------------------------------
# run_one_go YAML wiring
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRunOneGoYAML:
    def test_default_yaml_contains_alpaca_yahoo_resolution(self, monkeypatch):
        monkeypatch.delenv("ALPACA_API_KEY", raising=False)
        monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)
        monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
        monkeypatch.delenv("APCA_API_SECRET_KEY", raising=False)

        order, chosen = run_one_go._resolve_data_providers()
        cfg = run_one_go._build_yaml(
            tickers=["NVDA"], trade_date="2026-01-01",
            provider="ollama", deep_model="qwen2.5:14b",
            quick_model="qwen2.5:14b", backend_url=None,
            output_dir=Path("/tmp/x"), custom_roles=[],
            use_alpaca_data=False, debug=False,
            data_provider_order=order, chosen_provider=chosen,
        )
        # Round-trip through YAML so the test mirrors what the runner sees.
        text = yaml.safe_dump(cfg, sort_keys=False)
        loaded = yaml.safe_load(text)
        assert "_resolution" in loaded["data_vendors"]
        names = [r["name"] for r in loaded["data_vendors"]["_resolution"]["order"]]
        assert names == ["alpaca", "yahoo"]
        # Without creds, core_stock_apis collapses to yfinance.
        assert loaded["data_vendors"]["core_stock_apis"] == "yfinance"
        assert loaded["data_vendors"]["_resolution"]["chosen"]["used"] == "yahoo"

    def test_yaml_with_alpaca_creds_uses_alpaca(self, monkeypatch):
        monkeypatch.setenv("ALPACA_API_KEY", "PK")
        monkeypatch.setenv("ALPACA_SECRET_KEY", "SK")

        order, chosen = run_one_go._resolve_data_providers()
        cfg = run_one_go._build_yaml(
            tickers=["NVDA"], trade_date="2026-01-01",
            provider="ollama", deep_model="m", quick_model="m",
            backend_url=None, output_dir=Path("/tmp/x"),
            custom_roles=[], use_alpaca_data=False, debug=False,
            data_provider_order=order, chosen_provider=chosen,
        )
        assert cfg["data_vendors"]["core_stock_apis"] == "alpaca,yfinance"
        assert cfg["data_vendors"]["_resolution"]["chosen"]["used"] == "alpaca"
        # Embeds env-var *names*, not values.
        text = yaml.safe_dump(cfg, sort_keys=False)
        assert "PK" not in text or text.count("PK") <= text.count("ALPACA")
        assert "SK" not in text.replace("ALPACA_SECRET_KEY", "")
        # Alpaca block present so downstream runner picks it up.
        assert cfg["alpaca"]["enabled"] is True
        assert cfg["alpaca"]["allow_order_placement"] is False

    def test_yaml_with_custom_provider_falls_back_to_yahoo(self, tmp_path, monkeypatch):
        # Configure a custom polygon row + yahoo, then build YAML.
        cfg_path = tmp_path / "config.yaml"
        monkeypatch.setenv("TRADINGAGENTS_SETTINGS_FILE", str(cfg_path))
        s = user_settings.validate_settings({
            "data_sources": [
                {"name": "polygon", "type": "custom", "priority": 1,
                 "api_key_env_var": "POLYGON_API_KEY"},
                {"name": "yahoo", "type": "yahoo", "priority": 50},
            ]
        })
        user_settings.save_settings(s, cfg_path)
        monkeypatch.setenv("POLYGON_API_KEY", "X")

        order, chosen = run_one_go._resolve_data_providers()
        cfg = run_one_go._build_yaml(
            tickers=["NVDA"], trade_date="2026-01-01",
            provider="ollama", deep_model="m", quick_model="m",
            backend_url=None, output_dir=Path("/tmp/x"),
            custom_roles=[], use_alpaca_data=False, debug=False,
            data_provider_order=order, chosen_provider=chosen,
        )
        # Polygon is not implemented → core_stock_apis reduces to yfinance.
        assert cfg["data_vendors"]["core_stock_apis"] == "yfinance"
        assert cfg["data_vendors"]["_resolution"]["chosen"]["used"] == "yahoo"
        assert "polygon" in (cfg["data_vendors"]["_resolution"]["chosen"]
                             .get("fallback_reason") or "")
