"""Tests for scaffold/model_discovery.py and the /api/models endpoints.

All HTTP traffic is mocked via injectable fetchers — no real network is
performed. Environment-variable handling goes through the injected
``env`` dict so we never touch the actual process env.

The contract verified here:

  * Ollama list works against a fake daemon body and skips invalid names.
  * Cloud providers return ``ok=False`` with a clear error when their
    API key is absent.
  * OpenAI / Anthropic / Google list models from a mocked HTTPS body
    and never echo the API key value back in the payload.
  * The HTTP endpoints (``/api/models`` and ``/api/models/<provider>``)
    return JSON whose body never contains a secret string.
  * Settings save accepts a discovered model name and persists it.
  * The CLI ``models list`` subcommand emits redacted output.
"""

from __future__ import annotations

import io
import json
import re
import sys
import threading
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = REPO_ROOT / "scaffold"
sys.path.insert(0, str(SCAFFOLD))

import model_discovery  # noqa: E402
import settings as user_settings  # noqa: E402
import run_one_go  # noqa: E402
import web_app  # noqa: E402


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestOllamaDiscovery:
    def test_lists_models_from_fake_daemon(self):
        body = json.dumps({"models": [
            {"name": "qwen2.5:14b", "size": 9_000_000_000, "modified_at": "x"},
            {"name": "llama3.1:8b", "size": 5_000_000_000, "modified_at": "y"},
            {"name": "garbage with space", "size": 0},  # filtered
            {"not-a-dict": True},
        ]}).encode()
        out = model_discovery.list_ollama_models(
            fetcher=lambda u: (200, body),
        )
        assert out["ok"] is True
        assert out["provider"] == "ollama"
        names = [m["name"] for m in out["models"]]
        assert "qwen2.5:14b" in names
        assert "llama3.1:8b" in names
        assert "garbage with space" not in names

    def test_unreachable(self):
        def boom(_):
            raise OSError("connection refused")
        out = model_discovery.list_ollama_models(fetcher=boom)
        assert out["ok"] is False
        assert "unreachable" in (out["error"] or "")
        assert out["models"] == []

    def test_http_non_200(self):
        out = model_discovery.list_ollama_models(
            fetcher=lambda u: (503, b""),
        )
        assert out["ok"] is False
        assert "503" in (out["error"] or "")


# ---------------------------------------------------------------------------
# Cloud providers (mocked)
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestCloudProviderDiscovery:
    def test_openai_missing_key(self, tmp_path):
        # Use an empty .env so nothing leaks in from the user's home env.
        env_file = tmp_path / ".env"
        env_file.write_text("", encoding="utf-8")
        out = model_discovery.list_openai_models(
            env={}, env_path=env_file,
            fetcher=lambda *a, **kw: (200, b""),
        )
        assert out["ok"] is False
        assert out["key_present"] is False
        assert out["env_var"] == "OPENAI_API_KEY"
        # Error message names the env var, not the value.
        assert "OPENAI_API_KEY" in out["error"]
        # No way the secret could appear when key is missing — sanity
        # check that the payload is JSON-serializable as well.
        assert json.loads(json.dumps(out)) == out

    def test_openai_lists_models_from_mocked_body(self, tmp_path):
        env_file = tmp_path / ".env"
        env_file.write_text("", encoding="utf-8")
        secret = "sk-test-DO-NOT-LEAK-1234567890"
        captured: dict = {}

        def fake(url, headers=None):
            captured["url"] = url
            captured["headers"] = dict(headers or {})
            return 200, json.dumps({"data": [
                {"id": "gpt-4o-mini"},
                {"id": "gpt-4o"},
                {"id": "bad name with spaces"},  # filtered
                {"name": "o1-mini"},
            ]}).encode()

        out = model_discovery.list_openai_models(
            env={"OPENAI_API_KEY": secret}, env_path=env_file,
            fetcher=fake,
        )
        assert out["ok"] is True
        names = [m["name"] for m in out["models"]]
        assert "gpt-4o-mini" in names
        assert "gpt-4o" in names
        assert "o1-mini" in names
        assert "bad name with spaces" not in names
        # Auth header was sent — but the secret never leaks into the
        # response payload returned to callers.
        assert captured["headers"].get("Authorization") == f"Bearer {secret}"
        rendered = json.dumps(out)
        assert secret not in rendered

    def test_anthropic_uses_x_api_key_header(self, tmp_path):
        env_file = tmp_path / ".env"
        env_file.write_text("", encoding="utf-8")
        secret = "sk-ant-test-DO-NOT-LEAK"
        captured: dict = {}

        def fake(url, headers=None):
            captured["url"] = url
            captured["headers"] = dict(headers or {})
            return 200, json.dumps({"data": [
                {"id": "claude-opus-4-7"},
                {"id": "claude-sonnet-4-6"},
            ]}).encode()

        out = model_discovery.list_anthropic_models(
            env={"ANTHROPIC_API_KEY": secret}, env_path=env_file,
            fetcher=fake,
        )
        assert out["ok"] is True
        assert {m["name"] for m in out["models"]} == {
            "claude-opus-4-7", "claude-sonnet-4-6"}
        assert captured["headers"].get("x-api-key") == secret
        assert "anthropic-version" in captured["headers"]
        assert secret not in json.dumps(out)

    def test_anthropic_unauthorized(self, tmp_path):
        env_file = tmp_path / ".env"
        env_file.write_text("", encoding="utf-8")
        out = model_discovery.list_anthropic_models(
            env={"ANTHROPIC_API_KEY": "x"}, env_path=env_file,
            fetcher=lambda *a, **kw: (401, b""),
        )
        assert out["ok"] is False
        assert "401" in (out["error"] or "")
        assert "ANTHROPIC_API_KEY" in (out["error"] or "")

    def test_google_strips_models_prefix(self, tmp_path):
        env_file = tmp_path / ".env"
        env_file.write_text("", encoding="utf-8")
        secret = "AIzaSyDOnotLeakThisGoogleKey"

        def fake(url, headers=None):
            # Google passes the key as a query param; the response shape
            # has ``models/<name>`` IDs that we should normalize.
            assert "key=" in url
            return 200, json.dumps({"models": [
                {"name": "models/gemini-2.5-flash"},
                {"name": "models/gemini-2.5-pro"},
                {"name": "garbage with space"},  # filtered
            ]}).encode()

        out = model_discovery.list_google_models(
            env={"GOOGLE_API_KEY": secret}, env_path=env_file,
            fetcher=fake,
        )
        assert out["ok"] is True
        names = [m["name"] for m in out["models"]]
        assert "gemini-2.5-flash" in names
        assert "gemini-2.5-pro" in names
        # Secret is in the URL but never round-tripped into the payload.
        assert secret not in json.dumps(out)

    def test_dispatch_unknown_provider(self):
        out = model_discovery.list_models("notarealthing")
        assert out["ok"] is False
        assert out["implemented"] is False
        assert "not implemented" in out["error"]


# ---------------------------------------------------------------------------
# list_all_models
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestListAll:
    def test_per_provider_results(self, tmp_path):
        env_file = tmp_path / ".env"
        env_file.write_text("", encoding="utf-8")

        # We pass a single fetcher and route by URL. Using a closure
        # keeps this lightweight without monkeypatching the network.
        def fake(url, headers=None):
            if "11434" in url:
                return 200, json.dumps({
                    "models": [{"name": "qwen2.5:14b"}],
                }).encode()
            if "api.openai.com" in url:
                return 200, json.dumps({
                    "data": [{"id": "gpt-4o-mini"}],
                }).encode()
            if "api.anthropic.com" in url:
                return 401, b""
            if "generativelanguage.googleapis.com" in url:
                return 200, json.dumps({
                    "models": [{"name": "models/gemini-2.5-pro"}],
                }).encode()
            return 200, b'{"data": []}'

        # Inject "OPENAI_API_KEY" + "ANTHROPIC_API_KEY" + "GOOGLE_API_KEY"
        # via ``env``, leaving Ollama keyless.
        env = {
            "OPENAI_API_KEY": "sk-x", "ANTHROPIC_API_KEY": "sk-ant-y",
            "GOOGLE_API_KEY": "AIzaSyZ",
        }
        out = model_discovery.list_all_models(
            providers=["ollama", "openai", "anthropic", "google"],
            env=env, env_path=env_file, fetcher=fake,
        )
        assert out["providers"] == ["ollama", "openai", "anthropic", "google"]
        assert out["results"]["ollama"]["ok"] is True
        assert out["results"]["openai"]["ok"] is True
        assert out["results"]["anthropic"]["ok"] is False
        assert "401" in out["results"]["anthropic"]["error"]
        assert out["results"]["google"]["ok"] is True


# ---------------------------------------------------------------------------
# Web endpoints
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestModelEndpoints:
    def _serve(self, tmp_path, monkeypatch):
        monkeypatch.setattr(web_app, "RUNS_DIR", tmp_path / "runs")
        monkeypatch.setattr(web_app, "UPLOADS_DIR", tmp_path / "uploads")
        web_app.RUNS_DIR.mkdir(parents=True, exist_ok=True)
        web_app.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        srv = web_app.make_server("127.0.0.1", 0, "2026-05-01")
        host, port = srv.server_address[:2]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        return srv, thread, host, port

    def test_models_endpoint_aggregate(self, tmp_path, monkeypatch):
        srv, thread, host, port = self._serve(tmp_path, monkeypatch)
        # Replace list_all_models so we never touch the network.
        sentinel = {
            "providers": ["ollama"],
            "results": {
                "ollama": {
                    "provider": "ollama", "ok": True, "models":
                    [{"name": "qwen2.5:14b"}], "error": None,
                    "env_var": None, "key_present": False, "implemented": True,
                },
            },
        }
        monkeypatch.setattr(model_discovery, "list_all_models",
                            lambda **kw: sentinel)
        try:
            from urllib.request import urlopen
            with urlopen(f"http://{host}:{port}/api/models") as resp:
                data = json.loads(resp.read())
            assert data["providers"] == ["ollama"]
            assert data["results"]["ollama"]["ok"] is True
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5)

    def test_models_per_provider_endpoint(self, tmp_path, monkeypatch):
        srv, thread, host, port = self._serve(tmp_path, monkeypatch)
        captured: list = []

        def fake_list_models(provider, **kw):
            captured.append(provider)
            return {
                "provider": provider, "ok": True, "models":
                [{"name": "gpt-4o-mini"}], "error": None,
                "env_var": "OPENAI_API_KEY", "key_present": True,
                "implemented": True,
            }
        monkeypatch.setattr(model_discovery, "list_models", fake_list_models)
        try:
            from urllib.request import urlopen
            with urlopen(f"http://{host}:{port}/api/models/openai") as resp:
                data = json.loads(resp.read())
            assert data["ok"] is True
            assert captured == ["openai"]
            # Endpoint must never contain a secret value — only the env
            # var name and a boolean.
            assert data["env_var"] == "OPENAI_API_KEY"
            assert data["key_present"] is True
            for value in (data.get("env_var"),):
                assert "sk-" not in str(value)
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5)

    def test_models_endpoint_no_secrets(self, tmp_path, monkeypatch):
        """The HTTP body must not contain any pasted-looking secret."""
        srv, thread, host, port = self._serve(tmp_path, monkeypatch)
        secret = "sk-NEVER_LEAK_THIS_IN_A_RESPONSE"
        # Pretend an API call happened with the key — but the discovery
        # function correctly only returns ``key_present`` + env_var.
        monkeypatch.setattr(
            model_discovery, "list_models",
            lambda provider, **kw: {
                "provider": provider, "ok": False, "models": [],
                "error": "HTTP 401",
                "env_var": "OPENAI_API_KEY", "key_present": True,
                "implemented": True,
            },
        )
        try:
            from urllib.request import urlopen
            with urlopen(f"http://{host}:{port}/api/models/openai") as resp:
                body = resp.read().decode("utf-8")
            assert secret not in body
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5)


# ---------------------------------------------------------------------------
# Settings save: a discovered name must validate
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSettingsAcceptDiscoveredName:
    def test_save_persists_chosen_model(self, tmp_path, monkeypatch):
        cfg = tmp_path / "config.yaml"
        monkeypatch.setenv("TRADINGAGENTS_SETTINGS_FILE", str(cfg))
        s = user_settings.Settings.fallback()
        s.default_provider = "openai"
        s.default_deep_model = "gpt-4o-mini"
        s.default_quick_model = "gpt-4o-mini"
        s.default_ollama_model = "qwen2.5:14b"
        out = user_settings.save_settings(s, cfg)
        assert out == cfg
        loaded = user_settings.load_settings(cfg)
        assert loaded.default_deep_model == "gpt-4o-mini"
        assert loaded.default_quick_model == "gpt-4o-mini"
        assert loaded.default_provider == "openai"

    def test_invalid_model_name_rejected(self, tmp_path):
        cfg = tmp_path / "config.yaml"
        s = user_settings.Settings.fallback()
        s.default_deep_model = "bad model with spaces"
        with pytest.raises(ValueError):
            user_settings.save_settings(s, cfg)


# ---------------------------------------------------------------------------
# CLI: ``models list``
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestModelsCli:
    def test_list_all_text(self, capsys, monkeypatch):
        monkeypatch.setattr(model_discovery, "list_all_models",
                            lambda **kw: {
                                "providers": ["ollama", "openai"],
                                "results": {
                                    "ollama": {
                                        "ok": True, "implemented": True,
                                        "models": [{"name": "qwen2.5:14b"}],
                                        "error": None, "env_var": None,
                                        "key_present": False,
                                        "provider": "ollama",
                                    },
                                    "openai": {
                                        "ok": False, "implemented": True,
                                        "models": [],
                                        "error": "OPENAI_API_KEY not set",
                                        "env_var": "OPENAI_API_KEY",
                                        "key_present": False,
                                        "provider": "openai",
                                    },
                                },
                            })
        rc = run_one_go.main(["models", "list", "--provider", "all"])
        out = capsys.readouterr().out
        assert rc == 0
        assert "qwen2.5:14b" in out
        assert "OPENAI_API_KEY not set" in out
        # Stdout never contains a secret value.
        assert not re.search(r"sk-[A-Za-z0-9]{8,}", out)

    def test_list_specific_provider_json(self, capsys, monkeypatch):
        monkeypatch.setattr(model_discovery, "list_models",
                            lambda provider, **kw: {
                                "ok": True, "implemented": True,
                                "models": [{"name": "claude-opus-4-7"}],
                                "error": None,
                                "env_var": "ANTHROPIC_API_KEY",
                                "key_present": True,
                                "provider": "anthropic",
                            })
        rc = run_one_go.main([
            "models", "list", "--provider", "anthropic", "--json",
        ])
        out = capsys.readouterr().out
        assert rc == 0
        data = json.loads(out)
        assert data["ok"] is True
        assert data["models"][0]["name"] == "claude-opus-4-7"

    def test_list_unknown_provider_returns_nonzero(self, capsys, monkeypatch):
        # Don't monkey-patch model_discovery — exercise the real
        # dispatch table so unknown providers emit the standard
        # "not implemented" payload.
        rc = run_one_go.main([
            "models", "list", "--provider", "notarealthing",
        ])
        assert rc != 0
