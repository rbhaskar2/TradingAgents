"""Mocked unit tests for ``scaffold/preflight.py``.

No real network or subprocess calls — the checks all accept injection
points (``fetcher``, ``runner``, ``importer``, ``which``) so we exercise
the OK/WARN/FAIL branches deterministically.
"""

from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = REPO_ROOT / "scaffold"
sys.path.insert(0, str(SCAFFOLD))

import preflight  # noqa: E402  — sys.path tweak above


def test_check_python_ok_on_modern_interpreter():
    # The test runner itself is >= 3.10 in CI/dev.
    r = preflight.check_python()
    assert r.status == preflight.OK
    assert r.detail["version"].startswith(("3.10", "3.11", "3.12", "3.13", "3.14"))


def test_check_packages_all_present():
    r = preflight.check_packages(
        required=("a", "b"),
        optional=("c",),
        importer=lambda _name: True,
    )
    assert r.status == preflight.OK


def test_check_packages_missing_required_is_fail():
    seen = {"yes": True, "no": False}
    r = preflight.check_packages(
        required=("yes", "no"),
        optional=(),
        importer=lambda n: seen[n],
    )
    assert r.status == preflight.FAIL
    assert r.detail["missing_required"] == ["no"]


def test_check_packages_missing_optional_is_warn():
    r = preflight.check_packages(
        required=("a",),
        optional=("b",),
        importer=lambda n: n == "a",
    )
    assert r.status == preflight.WARN
    assert r.detail["missing_optional"] == ["b"]


def test_check_ollama_offline_is_warn():
    def offline(_url):
        raise OSError("connection refused")

    r = preflight.check_ollama(fetcher=offline)
    assert r.status == preflight.WARN
    assert "not reachable" in r.message


def test_check_ollama_with_target_model_ok():
    payload = json.dumps({"models": [{"name": "qwen2.5:14b"}, {"name": "llama3:8b"}]}).encode()

    def fetch(_url):
        return 200, payload

    r = preflight.check_ollama(fetcher=fetch, model="qwen2.5:14b")
    assert r.status == preflight.OK
    assert r.detail["models"] == ["qwen2.5:14b", "llama3:8b"]


def test_check_ollama_missing_model_is_warn():
    payload = json.dumps({"models": [{"name": "llama3:8b"}]}).encode()

    def fetch(_url):
        return 200, payload

    r = preflight.check_ollama(fetcher=fetch, model="qwen2.5:14b")
    assert r.status == preflight.WARN
    assert "not found" in r.message


def test_check_env_file_missing_is_warn(tmp_path, monkeypatch):
    for k in preflight.LLM_PROVIDER_KEYS + preflight.ALPACA_KEYS + preflight.ALPACA_FALLBACK_KEYS:
        monkeypatch.delenv(k, raising=False)
    r = preflight.check_env_file(env_path=tmp_path / "missing.env")
    assert r.status == preflight.WARN
    assert r.detail["env_file_exists"] is False


def test_check_env_file_no_secret_values_in_output(tmp_path, monkeypatch):
    for k in preflight.LLM_PROVIDER_KEYS + preflight.ALPACA_KEYS + preflight.ALPACA_FALLBACK_KEYS:
        monkeypatch.delenv(k, raising=False)
    secret = "sk-supersecret-DO-NOT-LEAK-12345"
    env = tmp_path / ".env"
    env.write_text(f"OPENAI_API_KEY={secret}\nALPACA_API_KEY=abc\nALPACA_SECRET_KEY=def\n")

    r = preflight.check_env_file(env_path=env)
    assert r.status == preflight.OK
    serialized = json.dumps({"msg": r.message, "detail": r.detail})
    assert secret not in serialized
    assert "OPENAI_API_KEY" in r.detail["llm_keys_set"]
    assert r.detail["alpaca_keys_set"] is True


def test_check_env_uses_shell_env_when_file_absent(tmp_path, monkeypatch):
    for k in preflight.LLM_PROVIDER_KEYS + preflight.ALPACA_KEYS + preflight.ALPACA_FALLBACK_KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "shhh")
    env = tmp_path / ".env"
    env.write_text("# nothing useful\n")
    r = preflight.check_env_file(env_path=env)
    assert "ANTHROPIC_API_KEY" in r.detail["llm_keys_set"]


def test_check_yfinance_dns_failure_is_warn():
    def bad_dns(_host):
        raise socket.gaierror("nope")

    r = preflight.check_yfinance(resolver=bad_dns)
    assert r.status == preflight.WARN
    assert "DNS" in r.message


def test_check_yfinance_dns_ok_http_ok():
    def good_dns(_host):
        return "1.2.3.4"

    def fetch(_url):
        return 200, b""

    r = preflight.check_yfinance(resolver=good_dns, fetcher=fetch)
    assert r.status == preflight.OK
    assert r.detail["ip"] == "1.2.3.4"


def test_check_pandoc_present():
    r = preflight.check_pandoc(which=lambda _name: "/usr/local/bin/pandoc")
    assert r.status == preflight.OK


def test_check_pandoc_missing():
    r = preflight.check_pandoc(which=lambda _name: None)
    assert r.status == preflight.WARN


def test_check_reports_dir_writable(tmp_path):
    r = preflight.check_reports_dir(base=tmp_path / "reports")
    assert r.status == preflight.OK
    assert (tmp_path / "reports").exists()


def test_check_reports_dir_lists_recent_files(tmp_path):
    base = tmp_path / "reports"
    base.mkdir()
    for i in range(3):
        (base / f"AAPL_{i}.json").write_text("{}")
    r = preflight.check_reports_dir(base=base)
    assert r.status == preflight.OK
    assert len(r.detail["recent"]) == 3


def test_check_alpaca_cli_present():
    # The alpaca_quote.py script ships in the repo; this should always be OK.
    r = preflight.check_alpaca_cli()
    assert r.status == preflight.OK


def test_check_key_files_all_present():
    r = preflight.check_key_files()
    assert r.status == preflight.OK


def test_check_smoke_uses_dry_run_and_succeeds():
    captured: dict[str, list[str]] = {}

    def fake_run(cmd):
        captured["cmd"] = cmd
        return 0, "dry-run OK\n", ""

    r = preflight.check_smoke(run=fake_run)
    assert r.status == preflight.OK
    assert "single" in captured["cmd"]
    assert "--dry-run" in captured["cmd"]


def test_check_smoke_propagates_failure():
    def fake_run(_cmd):
        return 7, "", "boom\n"

    r = preflight.check_smoke(run=fake_run)
    assert r.status == preflight.FAIL
    assert r.detail["exit_code"] == 7


def test_check_git_not_repo_is_warn():
    def runner(_cmd):
        return 128, "", "fatal: not a git repository\n"

    r = preflight.check_git(run=runner)
    assert r.status == preflight.WARN


def test_check_git_repo_ok():
    out_by_cmd = {
        "rev-parse --is-inside-work-tree": (0, "true\n", ""),
        "rev-parse --abbrev-ref HEAD": (0, "feature-x\n", ""),
        "remote -v": (0, "origin git@github.com:foo/bar.git (fetch)\n", ""),
    }

    def runner(cmd):
        key = " ".join(cmd[1:])
        return out_by_cmd.get(key, (0, "", ""))

    r = preflight.check_git(run=runner)
    assert r.status == preflight.OK
    assert r.detail["branch"] == "feature-x"
    assert r.detail["remotes"]


def test_overall_status_priority():
    res = [
        preflight.CheckResult("a", preflight.OK, ""),
        preflight.CheckResult("b", preflight.WARN, ""),
    ]
    assert preflight.overall_status(res) == preflight.WARN
    res.append(preflight.CheckResult("c", preflight.FAIL, ""))
    assert preflight.overall_status(res) == preflight.FAIL


def test_render_board_no_color_contains_all_names():
    res = [
        preflight.CheckResult("python", preflight.OK, "ok"),
        preflight.CheckResult("ollama", preflight.WARN, "down"),
    ]
    txt = preflight.render_board(res, color=False)
    assert "python" in txt and "ollama" in txt
    assert "\033[" not in txt  # no ANSI when color disabled


def test_render_json_is_valid_json():
    res = [preflight.CheckResult("python", preflight.OK, "ok", detail={"version": "3.12"})]
    payload = json.loads(preflight.render_json(res))
    assert payload["overall"] == preflight.OK
    assert payload["checks"][0]["name"] == "python"


def test_main_exit_code_ok(monkeypatch, capsys):
    monkeypatch.setattr(
        preflight,
        "run_all_checks",
        lambda **_: [preflight.CheckResult("x", preflight.OK, "ok")],
    )
    rc = preflight.main(["--no-color"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "overall: OK" in out


def test_main_exit_code_warn_strict(monkeypatch):
    monkeypatch.setattr(
        preflight,
        "run_all_checks",
        lambda **_: [preflight.CheckResult("x", preflight.WARN, "meh")],
    )
    assert preflight.main(["--no-color"]) == 0
    assert preflight.main(["--no-color", "--strict"]) == 2


def test_main_exit_code_fail(monkeypatch):
    monkeypatch.setattr(
        preflight,
        "run_all_checks",
        lambda **_: [preflight.CheckResult("x", preflight.FAIL, "broken")],
    )
    assert preflight.main(["--no-color"]) == 1


def test_main_json_mode_emits_json(monkeypatch, capsys):
    monkeypatch.setattr(
        preflight,
        "run_all_checks",
        lambda **_: [preflight.CheckResult("x", preflight.OK, "ok")],
    )
    preflight.main(["--json"])
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["overall"] == preflight.OK


def test_run_one_go_preflight_subcommand_dispatches(monkeypatch):
    """The `preflight` subcommand on run_one_go forwards flags."""
    sys.path.insert(0, str(SCAFFOLD))
    import run_one_go  # noqa: E402

    captured: dict[str, list[str]] = {}

    def fake_main(argv):
        captured["argv"] = list(argv)
        return 0

    monkeypatch.setattr(preflight, "main", fake_main)
    rc = run_one_go.main(["preflight", "--check-network", "--json", "--strict"])
    assert rc == 0
    assert "--check-network" in captured["argv"]
    assert "--json" in captured["argv"]
    assert "--strict" in captured["argv"]
