"""Tests for the local API-key manager (scaffold/keys_manager.py).

Covers:

  * Atomic ``.env`` updates (chmod 0o600, comments preserved, atomic
    rename via a same-directory tmp file).
  * Redaction (``redact``) and the raw-secret heuristic
    (``looks_like_secret``).
  * ``provider_status`` / ``key_status`` never echo a value.
  * CLI surface (``cli_set`` / ``cli_unset`` / ``cli_list`` / ``cli_check``)
    rejects unknown providers, prints redacted summaries, and never
    leaks secret material to stdout/stderr.
  * Settings-page validator gives a friendly error when a raw-looking
    secret is pasted into the env-var-name field, and never echoes the
    value back.
  * Web-UI endpoints (/api/keys, /api/keys/set, /api/keys/unset) only
    return presence + redacted status; the secret never round-trips.
"""

from __future__ import annotations

import io
import json
import os
import re
import stat
import sys
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = REPO_ROOT / "scaffold"
sys.path.insert(0, str(SCAFFOLD))

import keys_manager  # noqa: E402
import settings as user_settings  # noqa: E402
import web_app  # noqa: E402


SECRET = "sk-do-not-log-this-1234567890ABCDEFGH"
SECRET2 = "alpaca-secret-do-not-log-1234567890XYZ"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.fixture()
def tmp_env(tmp_path, monkeypatch):
    """Redirect DEFAULT_ENV_FILE / settings file into ``tmp_path``."""
    env = tmp_path / ".env"
    settings = tmp_path / "config.yaml"
    monkeypatch.setattr(keys_manager, "DEFAULT_ENV_FILE", env)
    monkeypatch.setenv("TRADINGAGENTS_SETTINGS_FILE", str(settings))
    # Also clear any provider-related env vars so process_env doesn't
    # mask the file-presence test results.
    for var in keys_manager.all_managed_env_vars():
        monkeypatch.delenv(var, raising=False)
    return env


def _file_perm(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _content(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Validation primitives
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestValidation:
    @pytest.mark.parametrize("good", [
        "OPENAI_API_KEY", "ALPACA_API_KEY", "X1_API_KEY", "FOO_BAR",
    ])
    def test_is_env_var_name_accepts(self, good):
        assert keys_manager.is_env_var_name(good)

    @pytest.mark.parametrize("bad", [
        "", "lower_name", "1STARTS_WITH_DIGIT", "has space",
        "has-dash", SECRET, "FOO=BAR",
    ])
    def test_is_env_var_name_rejects(self, bad):
        assert not keys_manager.is_env_var_name(bad)

    @pytest.mark.parametrize("v,expected", [
        ("sk-abcdef0123456789ABCDEF", True),
        ("ghp_aaaaaaaaaaaaaaaaaaaa", True),
        ("AIzaSyBlahBlahBlahBlahBlah", True),
        ("aaaa/bbbb+cccc/dddd=eeee", True),
        ("sK_live_4eC39H7bUMfTYS123456", True),
        ("OPENAI_API_KEY", False),
        ("ALPACA_API_KEY", False),
        ("", False),
        ("short", False),
    ])
    def test_looks_like_secret(self, v, expected):
        assert keys_manager.looks_like_secret(v) is expected

    def test_redact_short(self):
        # An 8-char key returns the safe placeholder (never the value).
        assert keys_manager.redact("12345678") == "(set)"
        assert keys_manager.redact("") == ""

    def test_redact_long(self):
        out = keys_manager.redact(SECRET)
        # Must contain length but NOT the middle of the secret.
        assert "do-not-log" not in out
        assert SECRET not in out
        assert str(len(SECRET)) in out


# ---------------------------------------------------------------------------
# Atomic .env writes
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSetUnset:
    def test_set_creates_file_with_0600(self, tmp_env):
        assert not tmp_env.exists()
        keys_manager.set_key("OPENAI_API_KEY", SECRET, env_path=tmp_env)
        assert tmp_env.exists()
        assert _file_perm(tmp_env) == 0o600
        body = _content(tmp_env)
        assert "OPENAI_API_KEY=" + SECRET in body

    def test_set_preserves_comments_and_other_vars(self, tmp_env):
        tmp_env.write_text(
            "# comment line\n"
            "FOO=bar\n"
            "\n"
            "OPENAI_API_KEY=old\n"
            "# trailing comment\n"
            "BAZ=qux\n",
            encoding="utf-8",
        )
        keys_manager.set_key("OPENAI_API_KEY", SECRET, env_path=tmp_env)
        body = _content(tmp_env)
        assert body.startswith("# comment line\n")
        assert "FOO=bar" in body
        assert "BAZ=qux" in body
        assert "# trailing comment" in body
        assert "OPENAI_API_KEY=old" not in body
        assert "OPENAI_API_KEY=" + SECRET in body

    def test_set_appends_when_missing(self, tmp_env):
        tmp_env.write_text("FOO=bar\n", encoding="utf-8")
        keys_manager.set_key("OPENAI_API_KEY", SECRET, env_path=tmp_env)
        body = _content(tmp_env)
        assert body.startswith("FOO=bar")
        assert body.rstrip().endswith("OPENAI_API_KEY=" + SECRET)

    def test_set_replaces_duplicates(self, tmp_env):
        tmp_env.write_text(
            "OPENAI_API_KEY=one\nOPENAI_API_KEY=two\nFOO=bar\n",
            encoding="utf-8",
        )
        keys_manager.set_key("OPENAI_API_KEY", SECRET, env_path=tmp_env)
        body = _content(tmp_env)
        # Only one OPENAI_API_KEY line remains, and it's the new value.
        assert body.count("OPENAI_API_KEY=") == 1
        assert "OPENAI_API_KEY=" + SECRET in body
        assert "FOO=bar" in body

    def test_set_quotes_value_with_whitespace(self, tmp_env):
        keys_manager.set_key("OPENAI_API_KEY", "value with space",
                             env_path=tmp_env)
        body = _content(tmp_env)
        assert "OPENAI_API_KEY='value with space'" in body
        # parse_env_file should give us back the unquoted value.
        assert keys_manager.parse_env_file(tmp_env)["OPENAI_API_KEY"] \
            == "value with space"

    def test_set_rejects_invalid_name(self, tmp_env):
        with pytest.raises(ValueError, match="invalid env var name"):
            keys_manager.set_key("lower_name", SECRET, env_path=tmp_env)

    def test_set_rejects_empty_value(self, tmp_env):
        with pytest.raises(ValueError, match="empty value"):
            keys_manager.set_key("OPENAI_API_KEY", "", env_path=tmp_env)

    def test_set_rejects_newline_in_value(self, tmp_env):
        with pytest.raises(ValueError, match="newline"):
            keys_manager.set_key("OPENAI_API_KEY", "a\nb", env_path=tmp_env)

    def test_set_does_not_leave_tmp_files(self, tmp_env):
        keys_manager.set_key("OPENAI_API_KEY", SECRET, env_path=tmp_env)
        # After the atomic rename, no .tmp.* sibling should remain.
        siblings = list(tmp_env.parent.glob(".env.tmp.*"))
        assert siblings == []
        assert _file_perm(tmp_env) == 0o600

    def test_unset_removes_only_target(self, tmp_env):
        tmp_env.write_text(
            "OPENAI_API_KEY=" + SECRET + "\nFOO=bar\n", encoding="utf-8",
        )
        changed = keys_manager.unset_key("OPENAI_API_KEY", env_path=tmp_env)
        assert changed is True
        body = _content(tmp_env)
        assert "OPENAI_API_KEY" not in body
        assert "FOO=bar" in body
        assert _file_perm(tmp_env) == 0o600

    def test_unset_idempotent_when_absent(self, tmp_env):
        tmp_env.write_text("FOO=bar\n", encoding="utf-8")
        assert keys_manager.unset_key("OPENAI_API_KEY", env_path=tmp_env) is False

    def test_unset_no_file(self, tmp_env):
        assert not tmp_env.exists()
        assert keys_manager.unset_key("OPENAI_API_KEY", env_path=tmp_env) is False


# ---------------------------------------------------------------------------
# Status / list / check
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestStatus:
    def test_provider_status_missing_then_set(self, tmp_env):
        rows = {r.name: r for r in keys_manager.provider_status(env_path=tmp_env)}
        assert rows["openai"].ready is False
        assert rows["openai"].missing == ["OPENAI_API_KEY"]

        keys_manager.set_key("OPENAI_API_KEY", SECRET, env_path=tmp_env)
        rows = {r.name: r for r in keys_manager.provider_status(env_path=tmp_env)}
        assert rows["openai"].ready is True
        # Status payload never contains the secret value.
        as_json = json.dumps([r.to_dict() for r in
                              keys_manager.provider_status(env_path=tmp_env)])
        assert SECRET not in as_json

    def test_alpaca_requires_both_keys(self, tmp_env):
        keys_manager.set_key("ALPACA_API_KEY", SECRET, env_path=tmp_env)
        rows = {r.name: r for r in keys_manager.provider_status(env_path=tmp_env)}
        assert rows["alpaca"].ready is False
        assert rows["alpaca"].missing == ["ALPACA_SECRET_KEY"]
        keys_manager.set_key("ALPACA_SECRET_KEY", SECRET2, env_path=tmp_env)
        rows = {r.name: r for r in keys_manager.provider_status(env_path=tmp_env)}
        assert rows["alpaca"].ready is True

    def test_key_status_show_redacted_opt_in(self, tmp_env):
        keys_manager.set_key("OPENAI_API_KEY", SECRET, env_path=tmp_env)
        # Default: never redact.
        ks = keys_manager.key_status(["OPENAI_API_KEY"], env_path=tmp_env)
        assert ks[0].redacted == ""
        # Opt-in: redacted suffix only, never the secret itself.
        ks = keys_manager.key_status(["OPENAI_API_KEY"], env_path=tmp_env,
                                     show_redacted=True)
        assert ks[0].redacted
        assert SECRET not in ks[0].redacted


# ---------------------------------------------------------------------------
# CLI surface
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestCli:
    def test_set_unknown_provider(self, tmp_env, capsys):
        rc = keys_manager.cli_set("nope", env_path=tmp_env, prompt=lambda _: "x")
        assert rc == 2
        captured = capsys.readouterr()
        assert "unknown provider" in captured.err.lower()

    def test_set_writes_and_redacts_output(self, tmp_env, capsys):
        secrets = iter([SECRET, SECRET2])
        rc = keys_manager.cli_set(
            "alpaca", env_path=tmp_env,
            prompt=lambda _label: next(secrets),
        )
        assert rc == 0
        body = _content(tmp_env)
        assert SECRET in body
        assert SECRET2 in body
        captured = capsys.readouterr()
        # Stdout must NOT echo the secret values, only redacted summaries.
        assert SECRET not in captured.out
        assert SECRET2 not in captured.out
        assert SECRET not in captured.err
        assert "ALPACA_API_KEY=" in captured.out  # the redacted line label

    def test_set_skips_blank_input(self, tmp_env, capsys):
        rc = keys_manager.cli_set(
            "openai", env_path=tmp_env, prompt=lambda _: "",
        )
        assert rc == 0
        # No file written.
        assert not tmp_env.exists() or "OPENAI_API_KEY=" not in _content(tmp_env)

    def test_unset_removes_provider_vars(self, tmp_env, capsys):
        keys_manager.set_key("OPENAI_API_KEY", SECRET, env_path=tmp_env)
        rc = keys_manager.cli_unset("openai", env_path=tmp_env)
        assert rc == 0
        assert "OPENAI_API_KEY" not in _content(tmp_env)
        captured = capsys.readouterr()
        assert SECRET not in captured.out

    def test_list_redacts_and_no_secret_in_output(self, tmp_env, capsys):
        keys_manager.set_key("OPENAI_API_KEY", SECRET, env_path=tmp_env)
        rc = keys_manager.cli_list(env_path=tmp_env, show_redacted=True)
        assert rc == 0
        captured = capsys.readouterr()
        assert "openai" in captured.out
        assert SECRET not in captured.out

    def test_check_exit_codes(self, tmp_env, capsys):
        # No keys configured → exit non-zero.
        rc = keys_manager.cli_check(env_path=tmp_env)
        assert rc == 1
        keys_manager.set_key("OPENAI_API_KEY", SECRET, env_path=tmp_env)
        rc = keys_manager.cli_check(env_path=tmp_env)
        assert rc == 0
        captured = capsys.readouterr()
        assert SECRET not in captured.out
        assert SECRET not in captured.err

    def test_list_json_no_secrets(self, tmp_env, capsys):
        keys_manager.set_key("OPENAI_API_KEY", SECRET, env_path=tmp_env)
        rc = keys_manager.cli_list(env_path=tmp_env, as_json=True,
                                   show_redacted=True)
        assert rc == 0
        out = capsys.readouterr().out
        assert SECRET not in out
        # Make sure the JSON still parses and reports presence.
        payload = json.loads(out)
        names = {p["name"]: p for p in payload["providers"]}
        assert names["openai"]["ready"] is True


# ---------------------------------------------------------------------------
# Settings validator: friendly raw-secret error
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSettingsValidator:
    def test_rejects_raw_secret_in_env_var_name(self, tmp_env):
        # User pasted the secret into the env-var-name field. The
        # validator must NOT echo the secret back, and must point at
        # the keys manager.
        with pytest.raises(ValueError) as exc:
            user_settings.validate_settings({
                "data_sources": [{
                    "type": "alpaca",
                    "api_key_env_var": SECRET,
                }],
            })
        msg = str(exc.value)
        assert "variable name" in msg
        assert "keys set" in msg
        assert SECRET not in msg
        # The friendly message reports length, not the raw value.
        assert str(len(SECRET)) in msg

    def test_still_rejects_normal_invalid_name(self):
        with pytest.raises(ValueError, match="invalid"):
            user_settings.validate_settings({
                "data_sources": [{
                    "type": "alpaca",
                    "api_key_env_var": "lower_name",
                }],
            })


# ---------------------------------------------------------------------------
# Web UI endpoints
# ---------------------------------------------------------------------------


def _start_local_server(monkeypatch, env_path: Path):
    """Bring up a real loopback server for the duration of one test."""
    monkeypatch.setattr(keys_manager, "DEFAULT_ENV_FILE", env_path)
    server = web_app.make_server("127.0.0.1", 0, default_trade_date=None)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _post_json(url: str, payload: dict) -> tuple[int, dict]:
    body = json.dumps(payload).encode("utf-8")
    req = Request(url, data=body, method="POST",
                  headers={"Content-Type": "application/json"})
    try:
        with urlopen(req) as resp:  # noqa: S310 — loopback only
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _get_json(url: str) -> tuple[int, dict]:
    with urlopen(url) as resp:  # noqa: S310 — loopback only
        return resp.status, json.loads(resp.read().decode("utf-8"))


@pytest.mark.unit
class TestWebUiKeysEndpoints:
    def test_status_endpoint_never_returns_secret(self, tmp_env, monkeypatch):
        keys_manager.set_key("OPENAI_API_KEY", SECRET, env_path=tmp_env)
        server, thread = _start_local_server(monkeypatch, tmp_env)
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}"
            code, payload = _get_json(base + "/api/keys")
            assert code == 200
            assert SECRET not in json.dumps(payload)
            names = {p["name"]: p for p in payload["providers"]}
            assert names["openai"]["ready"] is True
        finally:
            server.shutdown(); server.server_close()

    def test_set_endpoint_requires_confirm(self, tmp_env, monkeypatch):
        server, thread = _start_local_server(monkeypatch, tmp_env)
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}"
            code, payload = _post_json(
                base + "/api/keys/set",
                {"provider": "openai",
                 "values": {"OPENAI_API_KEY": SECRET}},
            )
            assert code == 400
            assert "confirm" in payload["error"]
            # No file written.
            assert not tmp_env.exists() or \
                "OPENAI_API_KEY=" not in _content(tmp_env)
        finally:
            server.shutdown(); server.server_close()

    def test_set_endpoint_writes_but_does_not_return_secret(
        self, tmp_env, monkeypatch
    ):
        server, thread = _start_local_server(monkeypatch, tmp_env)
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}"
            code, payload = _post_json(
                base + "/api/keys/set",
                {"provider": "openai",
                 "values": {"OPENAI_API_KEY": SECRET},
                 "confirm": True},
            )
            assert code == 200
            # File written with mode 0600.
            assert tmp_env.exists()
            assert _file_perm(tmp_env) == 0o600
            assert "OPENAI_API_KEY=" + SECRET in _content(tmp_env)
            # The HTTP response body contains presence info but NEVER
            # the secret material itself.
            blob = json.dumps(payload)
            assert SECRET not in blob
            assert payload["updated"] == ["OPENAI_API_KEY"]
        finally:
            server.shutdown(); server.server_close()

    def test_set_unknown_provider_400(self, tmp_env, monkeypatch):
        server, thread = _start_local_server(monkeypatch, tmp_env)
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}"
            code, payload = _post_json(
                base + "/api/keys/set",
                {"provider": "totally-not-real",
                 "values": {}, "confirm": True},
            )
            assert code == 400
            assert "unknown provider" in payload["error"].lower()
        finally:
            server.shutdown(); server.server_close()

    def test_unset_endpoint(self, tmp_env, monkeypatch):
        keys_manager.set_key("OPENAI_API_KEY", SECRET, env_path=tmp_env)
        server, thread = _start_local_server(monkeypatch, tmp_env)
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}"
            code, payload = _post_json(
                base + "/api/keys/unset",
                {"provider": "openai", "confirm": True},
            )
            assert code == 200
            assert payload["removed"] == ["OPENAI_API_KEY"]
            assert "OPENAI_API_KEY" not in _content(tmp_env)
        finally:
            server.shutdown(); server.server_close()


# ---------------------------------------------------------------------------
# Settings file never holds secrets
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestNoSecretsInSettings:
    def test_save_then_read_settings_yaml_no_secret(self, tmp_env, tmp_path):
        # Even after we set a real secret, the user-settings YAML must
        # never contain it.
        keys_manager.set_key("OPENAI_API_KEY", SECRET, env_path=tmp_env)
        s = user_settings.Settings.fallback()
        path = user_settings.save_settings(s)
        text = path.read_text(encoding="utf-8")
        assert SECRET not in text
        assert "OPENAI_API_KEY" not in text  # not even the *name* by accident
