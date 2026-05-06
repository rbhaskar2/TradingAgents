"""Tests for the local user-defaults Settings system.

Covers:

  * scaffold/settings.py — load / save / reset / validation, no-secrets
    guard, path resolution.
  * scaffold/web_app.py — GET/POST /api/settings, /api/settings/reset,
    /settings page rendering, form prefill from saved settings.
  * scaffold/run_one_go.py — argparse defaults follow saved settings,
    explicit CLI flags still override, env vars seed initial defaults.
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = REPO_ROOT / "scaffold"
sys.path.insert(0, str(SCAFFOLD))

import settings as user_settings  # noqa: E402
import web_app  # noqa: E402
import run_one_go  # noqa: E402


@pytest.fixture()
def tmp_settings(tmp_path, monkeypatch):
    """Redirect the settings file to a tmp path for the test."""
    p = tmp_path / "config.yaml"
    monkeypatch.setenv("TRADINGAGENTS_SETTINGS_FILE", str(p))
    return p


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSettingsPath:
    def test_default_path_under_home(self, monkeypatch):
        monkeypatch.delenv("TRADINGAGENTS_SETTINGS_FILE", raising=False)
        monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
        p = user_settings.settings_path()
        assert p.name == "config.yaml"
        assert p.parent.name == ".tradingagents"

    def test_xdg_overrides_home(self, monkeypatch, tmp_path):
        monkeypatch.delenv("TRADINGAGENTS_SETTINGS_FILE", raising=False)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        p = user_settings.settings_path()
        assert p == tmp_path / "tradingagents" / "config.yaml"

    def test_explicit_env_wins(self, monkeypatch, tmp_path):
        target = tmp_path / "x" / "y.yaml"
        monkeypatch.setenv("TRADINGAGENTS_SETTINGS_FILE", str(target))
        assert user_settings.settings_path() == target


# ---------------------------------------------------------------------------
# Schema, validation, no-secrets
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestValidation:
    def test_fallback_uses_env_model(self, monkeypatch):
        monkeypatch.setenv("TRADINGAGENTS_DEFAULT_MODEL", "qwen2.5:32b")
        s = user_settings.Settings.fallback()
        assert s.default_ollama_model == "qwen2.5:32b"
        assert s.default_deep_model == "qwen2.5:32b"
        assert s.default_quick_model == "qwen2.5:32b"

    def test_validate_settings_full_payload(self):
        payload = {
            "default_provider": "ollama",
            "default_ollama_model": "qwen2.5:14b",
            "default_deep_model": "qwen2.5:14b",
            "default_quick_model": "qwen2.5:7b",
            "default_trade_date_mode": "today",
            "language": "English",
            "language_guard_mode": "warn",
            "retirement_preset": "etf",
            "default_run_depth": "lite",
            "max_position_pct": 3.0,
            "max_risk_per_trade_pct": 0.5,
            "min_reward_risk": 1.5,
            "follow_up_days": 7,
        }
        s = user_settings.validate_settings(payload)
        assert s.default_quick_model == "qwen2.5:7b"
        assert s.follow_up_days == 7

    def test_explicit_mode_requires_date(self):
        with pytest.raises(ValueError, match="default_trade_date is required"):
            user_settings.validate_settings({
                "default_trade_date_mode": "explicit",
                "default_trade_date": "",
            })

    def test_explicit_mode_with_date(self):
        s = user_settings.validate_settings({
            "default_trade_date_mode": "explicit",
            "default_trade_date": "2026-05-01",
        })
        assert s.default_trade_date == "2026-05-01"

    @pytest.mark.parametrize("bad", ["2026/05/01", "tomorrow", "2026-13-40"])
    def test_invalid_date(self, bad):
        with pytest.raises(ValueError):
            user_settings.validate_settings({
                "default_trade_date_mode": "explicit",
                "default_trade_date": bad,
            })

    @pytest.mark.parametrize("field, value", [
        ("default_provider", "junk"),
        ("default_run_depth", "huge"),
        ("language", "klingon"),
        ("language_guard_mode", "yelling"),
        ("retirement_preset", "ouroboros"),
        ("default_trade_date_mode", "yesterday"),
    ])
    def test_invalid_choice(self, field, value):
        with pytest.raises(ValueError):
            user_settings.validate_settings({field: value})

    @pytest.mark.parametrize("field", [
        "max_position_pct", "max_risk_per_trade_pct",
        "min_reward_risk", "follow_up_days",
    ])
    def test_invalid_number(self, field):
        with pytest.raises(ValueError):
            user_settings.validate_settings({field: "lots"})

    def test_number_range_check(self):
        with pytest.raises(ValueError):
            user_settings.validate_settings({"max_position_pct": -1})
        with pytest.raises(ValueError):
            user_settings.validate_settings({"max_position_pct": 200})
        with pytest.raises(ValueError):
            user_settings.validate_settings({"follow_up_days": 0})
        with pytest.raises(ValueError):
            user_settings.validate_settings({"follow_up_days": 999})

    def test_invalid_model_name(self):
        with pytest.raises(ValueError):
            user_settings.validate_settings({"default_deep_model": "bad name"})
        with pytest.raises(ValueError):
            user_settings.validate_settings({"default_deep_model": "model;rm -rf"})

    def test_custom_tickers_validated(self):
        s = user_settings.validate_settings({
            "retirement_preset": "custom",
            "custom_retirement_tickers": "fxaix, fspsx FXAIX",
        })
        # Uppercased and de-duped.
        assert s.custom_retirement_tickers == ["FXAIX", "FSPSX"]

    def test_custom_tickers_reject_garbage(self):
        with pytest.raises(ValueError):
            user_settings.validate_settings({
                "custom_retirement_tickers": ["../etc"],
            })

    @pytest.mark.parametrize("forbidden_key", [
        "openai_api_key", "OPENAI_API_KEY", "alpaca_secret",
        "auth_token", "user_password", "credentials",
    ])
    def test_rejects_secret_keys(self, forbidden_key):
        with pytest.raises(ValueError, match="credential-shaped"):
            user_settings.validate_settings({forbidden_key: "x"})

    def test_rejects_nested_secret_keys(self):
        with pytest.raises(ValueError, match="credential-shaped"):
            user_settings.validate_settings({"nested": {"my_password": "y"}})

    def test_unknown_keys_are_dropped(self):
        # Forward-compat: extra keys don't break loading.
        s = user_settings.validate_settings({"new_field_in_v9": 42})
        assert s.language == "English"

    def test_payload_must_be_dict(self):
        with pytest.raises(ValueError):
            user_settings.validate_settings([1, 2, 3])


# ---------------------------------------------------------------------------
# Load / save / reset round-trip
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestLoadSaveReset:
    def test_load_when_missing_returns_fallback(self, tmp_settings, monkeypatch):
        monkeypatch.setenv("TRADINGAGENTS_DEFAULT_MODEL", "qwen2.5:14b")
        s = user_settings.load_settings()
        assert s.default_provider == "ollama"
        assert s.default_deep_model == "qwen2.5:14b"

    def test_save_then_load_roundtrip(self, tmp_settings):
        original = user_settings.Settings.fallback()
        original.default_run_depth = "deep"
        original.language = "Español"
        original.max_position_pct = 5.0
        path = user_settings.save_settings(original)
        assert path == tmp_settings
        loaded = user_settings.load_settings()
        assert loaded.default_run_depth == "deep"
        assert loaded.language == "Español"
        assert loaded.max_position_pct == 5.0

    def test_save_writes_versioned_envelope(self, tmp_settings):
        s = user_settings.Settings.fallback()
        user_settings.save_settings(s)
        data = yaml.safe_load(tmp_settings.read_text(encoding="utf-8"))
        assert data["version"] == user_settings.SETTINGS_VERSION
        assert "settings" in data

    def test_save_uses_0600_mode(self, tmp_settings):
        s = user_settings.Settings.fallback()
        user_settings.save_settings(s)
        # Permission bits we *care* about — owner-only read/write.
        mode = tmp_settings.stat().st_mode & 0o777
        assert mode == 0o600

    def test_reset_removes_file(self, tmp_settings):
        user_settings.save_settings(user_settings.Settings.fallback())
        assert tmp_settings.exists()
        fallback = user_settings.reset_settings()
        assert not tmp_settings.exists()
        assert fallback.default_provider == "ollama"

    def test_reset_when_no_file(self, tmp_settings):
        # Should be a no-op rather than an error.
        fallback = user_settings.reset_settings()
        assert fallback.default_provider == "ollama"

    def test_load_corrupt_yaml_returns_fallback(self, tmp_settings):
        tmp_settings.parent.mkdir(parents=True, exist_ok=True)
        tmp_settings.write_text("not: [valid yaml :", encoding="utf-8")
        s = user_settings.load_settings()
        assert s.default_provider == "ollama"

    def test_load_invalid_settings_returns_fallback(self, tmp_settings):
        tmp_settings.parent.mkdir(parents=True, exist_ok=True)
        tmp_settings.write_text("settings:\n  default_provider: nope\n", encoding="utf-8")
        s = user_settings.load_settings()
        assert s.default_provider == "ollama"


# ---------------------------------------------------------------------------
# Resolution helpers
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestResolution:
    def test_trade_date_today_mode(self):
        s = user_settings.Settings.fallback()
        s.default_trade_date_mode = "today"
        s.default_trade_date = "2020-01-01"  # ignored
        assert user_settings.resolve_trade_date(s, "2026-05-01") == "2026-05-01"

    def test_trade_date_explicit_mode(self):
        s = user_settings.Settings.fallback()
        s.default_trade_date_mode = "explicit"
        s.default_trade_date = "2026-05-01"
        assert user_settings.resolve_trade_date(s, "2099-12-31") == "2026-05-01"

    def test_retirement_etf_default(self, monkeypatch):
        monkeypatch.delenv("TRADINGAGENTS_RETIREMENT_PRESET", raising=False)
        s = user_settings.Settings.fallback()
        out = user_settings.resolve_retirement_tickers(s)
        assert "VTI" in out

    def test_retirement_fidelity(self):
        s = user_settings.Settings.fallback()
        s.retirement_preset = "fidelity"
        out = user_settings.resolve_retirement_tickers(s)
        assert out[0] == "FXAIX"

    def test_retirement_custom(self):
        s = user_settings.Settings.fallback()
        s.retirement_preset = "custom"
        s.custom_retirement_tickers = ["AAA", "BBB"]
        assert user_settings.resolve_retirement_tickers(s) == ["AAA", "BBB"]

    def test_retirement_custom_empty_falls_back(self, monkeypatch):
        monkeypatch.delenv("TRADINGAGENTS_RETIREMENT_PRESET", raising=False)
        s = user_settings.Settings.fallback()
        s.retirement_preset = "custom"
        s.custom_retirement_tickers = []
        out = user_settings.resolve_retirement_tickers(s)
        assert "VTI" in out


# ---------------------------------------------------------------------------
# HTTP API
# ---------------------------------------------------------------------------


@pytest.fixture()
def http_server(tmp_path, monkeypatch, tmp_settings):
    monkeypatch.setattr(web_app, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(web_app, "UPLOADS_DIR", tmp_path / "uploads")
    web_app.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    web_app.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(web_app, "submit_job", web_app.register_job)

    srv = web_app.make_server("127.0.0.1", 0, "2026-05-01")
    host, port = srv.server_address[:2]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    base = f"http://{host}:{port}"
    try:
        yield base
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


@pytest.mark.unit
class TestSettingsApi:
    def test_get_settings_returns_fallback_when_unset(self, http_server):
        with urlopen(http_server + "/api/settings") as resp:
            body = json.loads(resp.read())
        assert body["settings"]["default_provider"] == "ollama"
        assert "schema" in body
        assert "ollama" in body["schema"]["providers"]
        assert body["version"] == user_settings.SETTINGS_VERSION

    def test_post_settings_saves_then_get_reads(self, http_server, tmp_settings):
        payload = json.dumps({
            "default_provider": "ollama",
            "default_run_depth": "deep",
            "language": "Español",
            "default_deep_model": "qwen2.5:32b",
            "default_quick_model": "qwen2.5:7b",
        }).encode("utf-8")
        req = Request(
            http_server + "/api/settings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as resp:
            body = json.loads(resp.read())
        assert body["ok"] is True
        assert body["settings"]["default_run_depth"] == "deep"
        assert tmp_settings.exists()

        with urlopen(http_server + "/api/settings") as resp:
            data = json.loads(resp.read())
        assert data["settings"]["language"] == "Español"
        assert data["settings"]["default_quick_model"] == "qwen2.5:7b"

    def test_post_invalid_returns_400(self, http_server):
        payload = json.dumps({"default_provider": "nonsense"}).encode("utf-8")
        req = Request(
            http_server + "/api/settings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(Exception) as excinfo:
            with urlopen(req):
                pass
        # urllib raises HTTPError on 400; capture the body.
        assert "400" in str(excinfo.value)

    def test_post_secret_key_rejected(self, http_server):
        payload = json.dumps({"openai_api_key": "sk-leak"}).encode("utf-8")
        req = Request(
            http_server + "/api/settings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(Exception) as excinfo:
            with urlopen(req):
                pass
        assert "400" in str(excinfo.value)

    def test_reset_endpoint(self, http_server, tmp_settings):
        # First save something so reset has work to do.
        payload = json.dumps({"language": "中文"}).encode("utf-8")
        req = Request(
            http_server + "/api/settings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req):
            pass
        assert tmp_settings.exists()

        req = Request(http_server + "/api/settings/reset", method="POST",
                      data=b"", headers={"Content-Type": "application/json"})
        with urlopen(req) as resp:
            body = json.loads(resp.read())
        assert body["ok"] is True
        assert body["settings"]["language"] == "English"
        assert not tmp_settings.exists()

    def test_settings_page_renders(self, http_server):
        with urlopen(http_server + "/settings") as resp:
            html = resp.read().decode("utf-8")
        assert "Settings" in html
        assert "Save settings" in html
        assert "/api/settings" in html
        # The Data Sources section is allowed to mention env-var
        # *names* like ALPACA_API_KEY / ALPACA_SECRET_KEY in its help
        # text — those are the names the user types into their
        # ``.env``, not values. The hard rule is that no real key
        # value can ever be echoed into the HTML.
        assert "Data sources" in html or "data_sources" in html

    def test_index_uses_saved_defaults(self, http_server):
        # Save a setting and then load index — placeholder substitution
        # should reflect the saved deep model.
        payload = json.dumps({"default_deep_model": "llama3.1:70b"}).encode("utf-8")
        req = Request(
            http_server + "/api/settings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req):
            pass
        with urlopen(http_server + "/") as resp:
            html = resp.read().decode("utf-8")
        assert "llama3.1:70b" in html


# ---------------------------------------------------------------------------
# Form prefill (build_job_from_form pulls saved settings as defaults)
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestFormPrefill:
    def test_form_uses_saved_defaults_when_fields_omitted(self, tmp_settings):
        s = user_settings.Settings.fallback()
        s.default_run_depth = "deep"
        s.language = "中文"
        s.language_guard_mode = "translate"
        s.default_deep_model = "qwen2.5:32b"
        s.default_quick_model = "qwen2.5:7b"
        user_settings.save_settings(s)

        # Minimal form — only mode + tickers; everything else from settings.
        job = web_app.build_job_from_form({
            "mode": "single", "tickers": "NVDA",
        })
        cmd = job.cmd
        assert "--depth" in cmd and cmd[cmd.index("--depth") + 1] == "deep"
        assert "--language" in cmd and cmd[cmd.index("--language") + 1] == "中文"
        assert "--language-guard" in cmd and cmd[cmd.index("--language-guard") + 1] == "translate"
        assert cmd[cmd.index("--deep-model") + 1] == "qwen2.5:32b"
        assert cmd[cmd.index("--quick-model") + 1] == "qwen2.5:7b"

    def test_form_explicit_field_overrides_setting(self, tmp_settings):
        s = user_settings.Settings.fallback()
        s.default_run_depth = "deep"
        user_settings.save_settings(s)
        job = web_app.build_job_from_form({
            "mode": "single", "tickers": "NVDA", "depth": "off",
        })
        cmd = job.cmd
        assert cmd[cmd.index("--depth") + 1] == "off"


# ---------------------------------------------------------------------------
# CLI precedence: CLI > settings > env > fallback
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestCliPrecedence:
    def test_settings_seed_argparse_defaults(self, tmp_settings, monkeypatch):
        monkeypatch.setenv("TRADINGAGENTS_DEFAULT_MODEL", "qwen2.5:14b")
        s = user_settings.Settings.fallback()
        s.default_deep_model = "llama3.1:70b"
        s.default_run_depth = "deep"
        user_settings.save_settings(s)

        parser = run_one_go.build_parser()
        args = parser.parse_args(["single", "NVDA"])
        # CLI omitted → settings value wins over env fallback.
        assert args.deep_model == "llama3.1:70b"
        assert args.depth == "deep"

    def test_explicit_cli_overrides_settings(self, tmp_settings):
        s = user_settings.Settings.fallback()
        s.default_deep_model = "llama3.1:70b"
        user_settings.save_settings(s)

        parser = run_one_go.build_parser()
        args = parser.parse_args([
            "single", "NVDA", "--deep-model", "qwen2.5:32b",
        ])
        assert args.deep_model == "qwen2.5:32b"

    def test_env_used_when_no_settings_file(self, tmp_settings, monkeypatch):
        # No settings file → env var seeds the model default.
        monkeypatch.setenv("TRADINGAGENTS_DEFAULT_MODEL", "qwen2.5:32b")
        parser = run_one_go.build_parser()
        args = parser.parse_args(["single", "NVDA"])
        assert args.deep_model == "qwen2.5:32b"

    def test_fallback_when_neither_set(self, tmp_settings, monkeypatch):
        monkeypatch.delenv("TRADINGAGENTS_DEFAULT_MODEL", raising=False)
        parser = run_one_go.build_parser()
        args = parser.parse_args(["single", "NVDA"])
        assert args.deep_model == "qwen2.5:14b"

    def test_cli_trade_date_overrides_explicit_setting(
        self, tmp_settings, monkeypatch,
    ):
        s = user_settings.Settings.fallback()
        s.default_trade_date_mode = "explicit"
        s.default_trade_date = "2025-01-01"
        user_settings.save_settings(s)
        # main() resolves None to the saved explicit date; if the user
        # passes a flag, that flag wins because argparse stores it.
        rc = run_one_go.build_parser().parse_args([
            "single", "NVDA", "--trade-date", "2026-12-31",
        ])
        assert rc.trade_date == "2026-12-31"

    def test_main_resolves_none_trade_date_from_settings(
        self, tmp_settings, monkeypatch,
    ):
        s = user_settings.Settings.fallback()
        s.default_trade_date_mode = "explicit"
        s.default_trade_date = "2025-01-01"
        user_settings.save_settings(s)
        # main() short-circuits via cmd_test=lambda; we verify the
        # resolution logic by calling run_one_go.main with a stub handler.
        called = {}

        def fake_handler(args):
            called["trade_date"] = args.trade_date
            return 0

        monkeypatch.setitem(
            run_one_go.__dict__,
            "cmd_single", fake_handler,
        )
        # argparse "single NVDA" with no --trade-date → resolved to the
        # settings explicit date in main().
        run_one_go.main(["single", "NVDA"])
        assert called["trade_date"] == "2025-01-01"


# ---------------------------------------------------------------------------
# Retirement preset wiring
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRetirementWiring:
    def test_cmd_retirement_uses_settings_preset(
        self, tmp_settings, monkeypatch, tmp_path,
    ):
        s = user_settings.Settings.fallback()
        s.retirement_preset = "fidelity"
        user_settings.save_settings(s)

        captured = {}

        def fake_run(cfg, dry_run):
            captured["tickers"] = cfg["run"]["tickers"]
            return 0

        monkeypatch.setattr(run_one_go, "_run_with_yaml", fake_run)
        monkeypatch.setenv("TRADINGAGENTS_DEFAULT_MODEL", "qwen2.5:14b")

        parser = run_one_go.build_parser()
        args = parser.parse_args([
            "retirement", "--output-dir", str(tmp_path),
        ])
        # main() fills in trade_date.
        from datetime import date
        if args.trade_date is None:
            args.trade_date = date.today().isoformat()
        rc = run_one_go.cmd_retirement(args)
        assert rc == 0
        assert captured["tickers"][0] == "FXAIX"


# ---------------------------------------------------------------------------
# No-secrets guarantees on disk
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestNoSecretsOnDisk:
    def test_saved_file_contains_no_known_secrets(self, tmp_settings):
        s = user_settings.Settings.fallback()
        user_settings.save_settings(s)
        text = tmp_settings.read_text(encoding="utf-8").lower()
        for needle in ("api_key", "apikey", "secret", "token",
                       "password", "credential"):
            assert needle not in text, f"unexpected {needle!r} in settings file"

    def test_settings_field_names_have_no_secret_keywords(self):
        for name in user_settings.settings_field_names():
            for needle in ("password", "secret", "token", "api_key"):
                assert needle not in name.lower()
