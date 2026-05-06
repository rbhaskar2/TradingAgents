"""Pre-flight health check for the local TradingAgents scaffold app.

Run before ``scaffold/run_one_go.py`` to catch the usual environment
surprises that break a one-go session: wrong Python, missing packages,
Ollama not running, ``.env`` keys missing, yfinance unreachable,
``pandoc`` not on PATH, reports dir not writable, and so on.

Output is a green/yellow/red status board on the terminal. Use
``--json`` for a machine-readable dump (e.g. for the parent
``run_one_go.py`` to consume). Exit code is 0 when only warnings or
all-green; non-zero when at least one critical check fails.

Hard rules:
  * Never print the value of an API key, only whether it is set.
  * Never place a real trade, even at level=full.
  * No outbound network calls unless ``--check-network`` is passed.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib import error as urllib_error
from urllib import request as urllib_request

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = Path(__file__).resolve().parent

sys.path.insert(0, str(SCAFFOLD))
from _defaults import default_ollama_model  # noqa: E402

OK = "ok"
WARN = "warn"
FAIL = "fail"

_STATUS_GLYPH = {OK: "✓", WARN: "!", FAIL: "✗"}
_STATUS_COLOR = {
    OK: "\033[32m",
    WARN: "\033[33m",
    FAIL: "\033[31m",
}
_RESET = "\033[0m"
_BOLD = "\033[1m"

LLM_PROVIDER_KEYS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY",
    "DEEPSEEK_API_KEY",
    "XAI_API_KEY",
    "DASHSCOPE_API_KEY",
    "ZHIPU_API_KEY",
    "OPENROUTER_API_KEY",
)
ALPACA_KEYS = ("ALPACA_API_KEY", "ALPACA_SECRET_KEY")
ALPACA_FALLBACK_KEYS = ("APCA_API_KEY_ID", "APCA_API_SECRET_KEY")

REQUIRED_PACKAGES = ("pytest", "yaml", "dotenv", "tradingagents", "yfinance")
OPTIONAL_PACKAGES = ("pandas",)

KEY_FILES = (
    "scaffold/run.py",
    "scaffold/run_one_go.py",
    "Makefile",
    "scaffold/configs/default.yaml",
    "scaffold/configs/live_with_alpaca.yaml",
    "scaffold/configs/live_with_custom_agents.yaml",
)


@dataclass
class CheckResult:
    name: str
    status: str
    message: str
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def is_critical_failure(self) -> bool:
        return self.status == FAIL


def _result(name: str, status: str, message: str, **detail: Any) -> CheckResult:
    return CheckResult(name=name, status=status, message=message, detail=detail)


# ---------------------------------------------------------------------------
# Individual checks. Each returns a CheckResult and never raises.
# ---------------------------------------------------------------------------


def check_cwd() -> CheckResult:
    cwd = Path.cwd()
    inside_repo = False
    try:
        cwd.resolve().relative_to(REPO_ROOT)
        inside_repo = True
    except ValueError:
        inside_repo = cwd.resolve() == REPO_ROOT

    if inside_repo:
        return _result("cwd", OK, f"Running from repo root: {REPO_ROOT}")
    return _result(
        "cwd",
        WARN,
        f"Working directory is {cwd}, expected to be under {REPO_ROOT}",
        cwd=str(cwd),
        repo_root=str(REPO_ROOT),
    )


def check_git(run: Callable[[list[str]], tuple[int, str, str]] | None = None) -> CheckResult:
    runner = run or _run_subprocess
    code, _, _ = runner(["git", "rev-parse", "--is-inside-work-tree"])
    if code != 0:
        return _result("git", WARN, "Not a git working tree (no remote / branch info)")

    branch_code, branch_out, _ = runner(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    branch = branch_out.strip() if branch_code == 0 else "unknown"

    rem_code, rem_out, _ = runner(["git", "remote", "-v"])
    remotes: list[str] = []
    if rem_code == 0:
        seen: set[str] = set()
        for line in rem_out.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] not in seen:
                remotes.append(f"{parts[0]} -> {parts[1]}")
                seen.add(parts[0])

    return _result(
        "git",
        OK,
        f"branch={branch} remotes={len(remotes)}",
        branch=branch,
        remotes=remotes,
    )


def check_python() -> CheckResult:
    v = sys.version_info
    label = f"{v.major}.{v.minor}.{v.micro}"
    if (v.major, v.minor) < (3, 10):
        return _result(
            "python",
            FAIL,
            f"Python {label} is too old; need >= 3.10",
            version=label,
        )
    return _result("python", OK, f"Python {label}", version=label)


def check_venv() -> CheckResult:
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    venv_path = os.environ.get("VIRTUAL_ENV") or (sys.prefix if in_venv else "")
    if in_venv or venv_path:
        return _result(
            "venv",
            OK,
            f"venv active: {venv_path or sys.prefix}",
            path=venv_path or sys.prefix,
        )
    return _result(
        "venv",
        WARN,
        "No virtualenv detected — using system Python may pollute global packages",
        path=sys.prefix,
    )


def check_key_files() -> CheckResult:
    missing = [p for p in KEY_FILES if not (REPO_ROOT / p).exists()]
    if not missing:
        return _result("key_files", OK, f"all {len(KEY_FILES)} key files present")
    status = FAIL if any(p.endswith(("run.py", "run_one_go.py", "Makefile")) for p in missing) else WARN
    return _result(
        "key_files",
        status,
        f"missing: {', '.join(missing)}",
        missing=missing,
    )


def check_packages(
    required: Iterable[str] = REQUIRED_PACKAGES,
    optional: Iterable[str] = OPTIONAL_PACKAGES,
    importer: Callable[[str], bool] | None = None,
) -> CheckResult:
    do_import = importer or _try_import
    missing_required = [pkg for pkg in required if not do_import(pkg)]
    missing_optional = [pkg for pkg in optional if not do_import(pkg)]

    if missing_required:
        return _result(
            "packages",
            FAIL,
            f"missing required: {', '.join(missing_required)}",
            missing_required=missing_required,
            missing_optional=missing_optional,
        )
    if missing_optional:
        return _result(
            "packages",
            WARN,
            f"missing optional: {', '.join(missing_optional)}",
            missing_required=[],
            missing_optional=missing_optional,
        )
    return _result(
        "packages",
        OK,
        f"all {len(list(required)) + len(list(optional))} packages importable",
    )


def check_ollama(
    host: str = "127.0.0.1",
    port: int = 11434,
    model: str | None = None,
    fetcher: Callable[[str], tuple[int, bytes]] | None = None,
) -> CheckResult:
    if model is None:
        model = default_ollama_model()
    fetch = fetcher or _http_get_short
    url = f"http://{host}:{port}/api/tags"
    try:
        code, body = fetch(url)
    except OSError as exc:
        return _result(
            "ollama",
            WARN,
            f"Ollama not reachable at {host}:{port} ({exc})",
            host=host,
            port=port,
            model=model,
        )

    if code != 200:
        return _result(
            "ollama",
            WARN,
            f"Ollama at {host}:{port} responded HTTP {code}",
            host=host,
            port=port,
            model=model,
        )

    try:
        data = json.loads(body)
    except (ValueError, TypeError):
        return _result(
            "ollama",
            WARN,
            "Ollama response was not valid JSON",
            host=host,
            port=port,
        )
    names = [m.get("name", "") for m in data.get("models", []) if isinstance(m, dict)]
    has_model = any(n == model or n.startswith(f"{model}:") or n.startswith(model) for n in names)
    if has_model:
        return _result(
            "ollama",
            OK,
            f"reachable; model {model} present",
            host=host,
            port=port,
            model=model,
            models=names,
        )
    return _result(
        "ollama",
        WARN,
        f"reachable but model {model} not found (have {len(names)} other models)",
        host=host,
        port=port,
        model=model,
        models=names,
    )


def check_env_file(env_path: Path | None = None) -> CheckResult:
    path = env_path if env_path is not None else REPO_ROOT / ".env"
    keys: dict[str, bool] = {}
    found_path = path if path.exists() else None
    if found_path:
        try:
            for raw in found_path.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                keys[k.strip()] = bool(v.strip().strip("'\""))
        except OSError:
            pass

    def _present(name: str) -> bool:
        if keys.get(name):
            return True
        return bool(os.environ.get(name))

    llm_present = {k: _present(k) for k in LLM_PROVIDER_KEYS}
    alpaca_present = {k: _present(k) for k in ALPACA_KEYS}
    alpaca_fallback = {k: _present(k) for k in ALPACA_FALLBACK_KEYS}

    has_any_llm = any(llm_present.values())
    has_alpaca = all(alpaca_present.values()) or all(alpaca_fallback.values())

    detail: dict[str, Any] = {
        "env_file": str(path),
        "env_file_exists": found_path is not None,
        "llm_keys_set": [k for k, v in llm_present.items() if v],
        "alpaca_keys_set": has_alpaca,
    }

    if not found_path:
        return _result(
            "env",
            WARN,
            f"{path.name} not found at {path}; relying on shell env",
            **detail,
        )
    if not has_any_llm:
        return _result(
            "env",
            WARN,
            f".env present but no LLM provider key set (Ollama-only OK)",
            **detail,
        )
    return _result(
        "env",
        OK,
        f".env loaded; {len(detail['llm_keys_set'])} LLM key(s), alpaca={'yes' if has_alpaca else 'no'}",
        **detail,
    )


def check_yfinance(
    fetcher: Callable[[str], tuple[int, bytes]] | None = None,
    resolver: Callable[[str], str] | None = None,
) -> CheckResult:
    resolve = resolver or socket.gethostbyname
    try:
        ip = resolve("query1.finance.yahoo.com")
    except OSError as exc:
        return _result(
            "yfinance",
            WARN,
            f"DNS lookup for query1.finance.yahoo.com failed ({exc})",
        )

    fetch = fetcher or _http_get_short
    url = "https://query1.finance.yahoo.com/v1/test/getcrumb"
    try:
        code, _ = fetch(url)
    except OSError as exc:
        return _result(
            "yfinance",
            WARN,
            f"DNS OK ({ip}) but HTTP probe failed ({exc})",
            ip=ip,
        )
    if 200 <= code < 500:
        return _result(
            "yfinance",
            OK,
            f"DNS OK ({ip}); HTTP {code}",
            ip=ip,
            http_code=code,
        )
    return _result(
        "yfinance",
        WARN,
        f"DNS OK ({ip}) but HTTP {code}",
        ip=ip,
        http_code=code,
    )


def check_alpaca_cli() -> CheckResult:
    path = SCAFFOLD / "alpaca_quote.py"
    if path.exists():
        return _result("alpaca_cli", OK, f"{path.name} present", path=str(path))
    return _result("alpaca_cli", WARN, f"{path.name} missing", path=str(path))


def check_data_providers(
    settings_loader: Callable[[], Any] | None = None,
    env: dict[str, str] | None = None,
) -> CheckResult:
    """Surface the resolved data-provider order from saved Settings.

    OK   — at least one implemented provider is usable.
    WARN — alpaca configured but creds missing → fall back to yahoo,
           or a custom row is configured but no adapter exists.
    FAIL — no usable provider in the resolved order.

    Key *values* are never read or echoed; only env-var *names* and a
    boolean ``credentials_present`` flag are emitted.
    """
    try:
        sys.path.insert(0, str(SCAFFOLD))
        import settings as user_settings  # noqa: WPS433
    except Exception as exc:
        return _result(
            "data_providers",
            FAIL,
            f"failed to import scaffold/settings.py: {exc}",
        )
    loader = settings_loader or user_settings.load_settings
    saved = loader()
    order = user_settings.resolve_data_provider_order(saved, env=env)
    chosen = user_settings.chosen_data_provider(order)

    summary_rows: list[dict[str, Any]] = []
    issues: list[str] = []
    has_implemented_usable = False
    for r in order:
        if not r.get("enabled"):
            issues.append(f"{r['name']}: disabled")
            summary_rows.append({**r, "status": "disabled"})
            continue
        if not r.get("implemented"):
            issues.append(f"{r['name']}: not implemented (no adapter)")
            summary_rows.append({**r, "status": "not_implemented"})
            continue
        if r["type"] == "alpaca" and not r.get("credentials_present"):
            issues.append(
                f"{r['name']}: alpaca creds missing "
                f"({r.get('api_key_env_var') or 'ALPACA_API_KEY'}/"
                f"{r.get('api_secret_env_var') or 'ALPACA_SECRET_KEY'})"
            )
            summary_rows.append({**r, "status": "creds_missing"})
            continue
        has_implemented_usable = True
        summary_rows.append({**r, "status": "ready"})

    detail: dict[str, Any] = {
        "order": [
            {
                "name": r["name"], "type": r["type"], "enabled": r["enabled"],
                "priority": r["priority"], "implemented": r["implemented"],
                "credentials_present": r["credentials_present"],
                "api_key_env_var": r.get("api_key_env_var", ""),
                "api_secret_env_var": r.get("api_secret_env_var", ""),
                "source": r.get("source", "user"),
                "status": r.get("status") or "ready",
            }
            for r in summary_rows
        ],
        "chosen": chosen,
        "issues": issues,
    }

    short = " → ".join(r["name"] for r in order if r.get("enabled")) or "(none)"
    if not has_implemented_usable:
        return _result(
            "data_providers",
            FAIL,
            f"no usable data provider; order: {short}",
            **detail,
        )
    if issues:
        return _result(
            "data_providers",
            WARN,
            f"order: {short}; chose {chosen.get('used') or 'none'}"
            + (f" (fallback: {chosen.get('fallback_reason')})"
               if chosen.get("fallback_reason") else ""),
            **detail,
        )
    return _result(
        "data_providers",
        OK,
        f"order: {short}; chose {chosen.get('used')}",
        **detail,
    )


def check_api_keys(
    env_path: Path | None = None,
    env: dict[str, str] | None = None,
) -> CheckResult:
    """Per-provider key-presence summary, redacted by name.

    Uses ``scaffold/keys_manager.py`` so the provider list, the
    presence rules, and the redaction policy live in exactly one place.
    The ``detail`` payload only ever contains env-var *names* and a
    boolean ``present`` flag — never any secret material.
    """
    try:
        sys.path.insert(0, str(SCAFFOLD))
        import keys_manager  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        return _result(
            "api_keys",
            FAIL,
            f"failed to import scaffold/keys_manager.py: {exc}",
        )
    rows = keys_manager.provider_status(env_path=env_path, env=env)
    ready = [r.name for r in rows if r.ready]
    detail: dict[str, Any] = {
        "providers": [
            {
                "name": r.name,
                "label": r.label,
                "ready": r.ready,
                "missing": list(r.missing),
                "keys": [
                    {"name": k.name, "present": k.present, "source": k.source}
                    for k in r.keys
                ],
            }
            for r in rows
        ],
        "ready_providers": ready,
    }
    if not ready:
        return _result(
            "api_keys",
            WARN,
            "no provider fully configured — run `keys set <provider>`",
            **detail,
        )
    return _result(
        "api_keys",
        OK,
        f"ready: {', '.join(ready)}",
        **detail,
    )


def check_pandoc(which: Callable[[str], str | None] | None = None) -> CheckResult:
    look = which or shutil.which
    found = look("pandoc")
    if found:
        return _result("pandoc", OK, f"pandoc found at {found}", path=found)
    return _result(
        "pandoc",
        WARN,
        "pandoc not on PATH (Word export from Markdown will fall back)",
    )


def check_reports_dir(base: Path | None = None) -> CheckResult:
    """Find a writable reports directory and list a few recent files.

    The scaffold writes per-ticker reports under ``scaffold/runs`` by
    default; portfolio runs land in ``$TMPDIR/tradingagents_portfolio_runs``
    or wherever the user passed ``--output-dir``. We probe both.
    """
    candidates = []
    if base is not None:
        candidates.append(Path(base))
    candidates.extend([
        SCAFFOLD / "runs",
        REPO_ROOT / "reports",
        Path("/tmp/tradingagents_portfolio_runs"),
    ])

    chosen: Path | None = None
    for cand in candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        probe = cand / ".preflight_write_probe"
        try:
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
        except OSError:
            continue
        chosen = cand
        break

    if chosen is None:
        return _result(
            "reports_dir",
            FAIL,
            "no writable reports directory found",
            tried=[str(c) for c in candidates],
        )

    recent: list[dict[str, Any]] = []
    try:
        files = [p for p in chosen.iterdir() if p.is_file()]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for p in files[:5]:
            recent.append({
                "name": p.name,
                "size": p.stat().st_size,
                "mtime": int(p.stat().st_mtime),
            })
    except OSError:
        pass

    return _result(
        "reports_dir",
        OK,
        f"writable: {chosen} ({len(recent)} recent file(s))",
        path=str(chosen),
        recent=recent,
    )


def check_smoke(run: Callable[[list[str]], tuple[int, str, str]] | None = None) -> CheckResult:
    """Optional dry-run smoke test through run_one_go single --dry-run."""
    runner = run or _run_subprocess
    cmd = [
        sys.executable,
        str(SCAFFOLD / "run_one_go.py"),
        "single",
        "NVDA",
        "--dry-run",
        "--quiet",
    ]
    code, out, err = runner(cmd)
    snippet = (out or err).strip().splitlines()[-3:]
    if code == 0:
        return _result(
            "smoke",
            OK,
            "run_one_go single --dry-run completed",
            tail=snippet,
        )
    return _result(
        "smoke",
        FAIL,
        f"run_one_go single --dry-run exited {code}",
        exit_code=code,
        tail=snippet,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _try_import(name: str) -> bool:
    import importlib

    try:
        importlib.import_module(name)
        return True
    except Exception:
        return False


def _run_subprocess(cmd: list[str]) -> tuple[int, str, str]:
    try:
        p = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, "", str(exc)
    return p.returncode, p.stdout, p.stderr


def _http_get_short(url: str, timeout: float = 3.0) -> tuple[int, bytes]:
    req = urllib_request.Request(url, headers={"User-Agent": "tradingagents-preflight"})
    try:
        with urllib_request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            return resp.status, resp.read(8192)
    except urllib_error.HTTPError as exc:
        return exc.code, b""


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_all_checks(*, network: bool, smoke: bool) -> list[CheckResult]:
    results: list[CheckResult] = [
        check_cwd(),
        check_git(),
        check_python(),
        check_venv(),
        check_key_files(),
        check_packages(),
        check_env_file(),
        check_api_keys(),
        check_alpaca_cli(),
        check_data_providers(),
        check_pandoc(),
        check_reports_dir(),
    ]
    if network:
        results.append(check_ollama())
        results.append(check_yfinance())
    if smoke:
        results.append(check_smoke())
    return results


def overall_status(results: list[CheckResult]) -> str:
    if any(r.status == FAIL for r in results):
        return FAIL
    if any(r.status == WARN for r in results):
        return WARN
    return OK


def render_board(results: list[CheckResult], *, color: bool = True) -> str:
    lines = []
    width = max((len(r.name) for r in results), default=10)
    header = f"{_BOLD if color else ''}TradingAgents preflight{_RESET if color else ''}"
    lines.append(header)
    lines.append("-" * 60)
    for r in results:
        glyph = _STATUS_GLYPH[r.status]
        if color:
            tag = f"{_STATUS_COLOR[r.status]}{glyph} {r.status.upper():<4}{_RESET}"
        else:
            tag = f"{glyph} {r.status.upper():<4}"
        lines.append(f"{tag}  {r.name:<{width}}  {r.message}")
    lines.append("-" * 60)
    overall = overall_status(results)
    if color:
        lines.append(f"{_STATUS_COLOR[overall]}overall: {overall.upper()}{_RESET}")
    else:
        lines.append(f"overall: {overall.upper()}")
    return "\n".join(lines)


def render_json(results: list[CheckResult]) -> str:
    payload = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "overall": overall_status(results),
        "checks": [asdict(r) for r in results],
    }
    return json.dumps(payload, indent=2, sort_keys=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="preflight",
        description="Pre-flight health check for the TradingAgents scaffold.",
    )
    p.add_argument("--json", action="store_true", help="Emit JSON instead of the board.")
    p.add_argument("--no-color", action="store_true", help="Disable ANSI colours.")
    p.add_argument(
        "--check-network",
        action="store_true",
        help="Probe Ollama (127.0.0.1:11434) and yfinance reachability.",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Run a one-go single --dry-run as a final smoke test.",
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="Treat warnings as failures for exit-code purposes.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results = run_all_checks(network=args.check_network, smoke=args.smoke)
    if args.json:
        print(render_json(results))
    else:
        color = not args.no_color and sys.stdout.isatty()
        print(render_board(results, color=color))

    overall = overall_status(results)
    if overall == FAIL:
        return 1
    if overall == WARN and args.strict:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
