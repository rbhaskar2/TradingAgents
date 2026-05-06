"""Local API-key manager for the TradingAgents scaffold.

A small, dependency-free helper that lets users update the repo-local
``.env`` without ever pasting secrets into the wrong place. Backs the
``keys`` subcommand of ``scaffold/run_one_go.py`` and the "API Keys"
panel of the web UI.

Hard rules (do not relax — preserved by tests):

  * Never echo a secret value back. ``set`` reads with ``getpass`` (or
    a typed-value parameter for the local web endpoint) and prints only
    a redacted summary. ``list`` / ``check`` only ever emit
    ``set`` / ``missing`` and the variable name.
  * Never store a key in the YAML settings file — keys live exclusively
    in ``.env`` at the repo root.
  * Atomic writes: write to ``<.env>.tmp.<rand>`` in the same directory,
    ``chmod 0600``, then ``os.replace``. If anything fails mid-write we
    leave the original file untouched.
  * Preserve unrelated lines: comments, blank lines, and other env vars
    are kept in original order. We only update the value of the env var
    being set, or append a new line if it did not exist before.
  * No subprocesses, no shell invocations, no network.

Public surface used by the CLI / web UI:

  * ``providers()``                 — registered provider records
  * ``provider_status(env)``        — per-provider presence summary
  * ``key_status(env, env_path)``   — per-env-var presence summary
  * ``set_key(name, value, ...)``   — atomic update of one var in .env
  * ``unset_key(name, ...)``        — atomic removal of one var
  * ``redact(value)``               — render a key as ``"sk-…1234"``
  * ``looks_like_secret(value)``    — heuristic for env-var-name fields

The file is intentionally small and stdlib-only; importing it must not
have side effects and must not read ``.env`` until a function is called.
"""

from __future__ import annotations

import getpass as _getpass
import os
import re
import secrets
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = REPO_ROOT / ".env"

_ENV_VAR_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
# Lines we recognize as "key=value" assignments. We deliberately do not
# try to be a full POSIX shell parser — `.env` files in this project are
# always machine-edited or simple ``KEY=value`` lines. Quoted values are
# preserved verbatim (we never re-quote).
_ENV_LINE_RE = re.compile(r"^(?P<key>[A-Z][A-Z0-9_]{0,63})\s*=(?P<value>.*)$")


# ---------------------------------------------------------------------------
# Provider registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Provider:
    """One registered provider users can manage with the keys CLI."""

    name: str
    label: str
    env_vars: tuple[str, ...]
    secret_env_vars: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()
    notes: str = ""
    docs_url: str = ""

    def required(self) -> tuple[str, ...]:
        """Env vars that must be set for the provider to be usable."""
        return tuple(v for v in self.env_vars if v not in self.optional)


# Curated provider list. Keep in sync with ``scaffold/preflight.py``
# (LLM_PROVIDER_KEYS / ALPACA_KEYS) and ``scaffold/settings.py``
# (DEFAULT_PROVIDER_ENV_VARS). The ``secret_env_vars`` set marks which
# vars hold "true" secret material (for getpass prompts and redaction);
# others (e.g. an ID-style key half) still go through getpass too — we
# never echo any of them.
_PROVIDERS: tuple[Provider, ...] = (
    Provider(
        name="alpaca",
        label="Alpaca (market data, read-only OHLCV)",
        env_vars=("ALPACA_API_KEY", "ALPACA_SECRET_KEY"),
        secret_env_vars=("ALPACA_API_KEY", "ALPACA_SECRET_KEY"),
        notes="Generate keys at https://app.alpaca.markets. Order placement "
              "stays disabled in code regardless of these credentials.",
        docs_url="https://app.alpaca.markets",
    ),
    Provider(
        name="alpaca-legacy",
        label="Alpaca (legacy header-style names)",
        env_vars=("APCA_API_KEY_ID", "APCA_API_SECRET_KEY"),
        secret_env_vars=("APCA_API_KEY_ID", "APCA_API_SECRET_KEY"),
        notes="Accepted as a fallback by the Alpaca adapter. Prefer the "
              "modern `alpaca` provider names unless you have legacy tooling.",
    ),
    Provider(
        name="openai",
        label="OpenAI",
        env_vars=("OPENAI_API_KEY",),
        secret_env_vars=("OPENAI_API_KEY",),
    ),
    Provider(
        name="anthropic",
        label="Anthropic",
        env_vars=("ANTHROPIC_API_KEY",),
        secret_env_vars=("ANTHROPIC_API_KEY",),
    ),
    Provider(
        name="google",
        label="Google (Gemini)",
        env_vars=("GOOGLE_API_KEY",),
        secret_env_vars=("GOOGLE_API_KEY",),
    ),
    Provider(
        name="deepseek",
        label="DeepSeek",
        env_vars=("DEEPSEEK_API_KEY",),
        secret_env_vars=("DEEPSEEK_API_KEY",),
    ),
    Provider(
        name="xai",
        label="xAI (Grok)",
        env_vars=("XAI_API_KEY",),
        secret_env_vars=("XAI_API_KEY",),
    ),
    Provider(
        name="dashscope",
        label="DashScope (Alibaba Qwen)",
        env_vars=("DASHSCOPE_API_KEY",),
        secret_env_vars=("DASHSCOPE_API_KEY",),
    ),
    Provider(
        name="zhipu",
        label="Zhipu",
        env_vars=("ZHIPU_API_KEY",),
        secret_env_vars=("ZHIPU_API_KEY",),
    ),
    Provider(
        name="openrouter",
        label="OpenRouter",
        env_vars=("OPENROUTER_API_KEY",),
        secret_env_vars=("OPENROUTER_API_KEY",),
    ),
    Provider(
        name="alpha_vantage",
        label="Alpha Vantage (news / fundamentals)",
        env_vars=("ALPHA_VANTAGE_API_KEY",),
        secret_env_vars=("ALPHA_VANTAGE_API_KEY",),
    ),
)

_PROVIDER_INDEX = {p.name: p for p in _PROVIDERS}


def providers() -> tuple[Provider, ...]:
    """Return the immutable provider registry."""
    return _PROVIDERS


def get_provider(name: str) -> Provider:
    """Look up a provider by name. Raises KeyError with a helpful list."""
    key = (name or "").strip().lower()
    if key in _PROVIDER_INDEX:
        return _PROVIDER_INDEX[key]
    valid = ", ".join(p.name for p in _PROVIDERS)
    raise KeyError(f"unknown provider {name!r} (valid: {valid})")


def all_managed_env_vars() -> tuple[str, ...]:
    """Every env var name across all providers, deduped, in registry order."""
    seen: set[str] = set()
    out: list[str] = []
    for p in _PROVIDERS:
        for v in p.env_vars:
            if v in seen:
                continue
            seen.add(v)
            out.append(v)
    return tuple(out)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def is_env_var_name(value: str) -> bool:
    """True iff ``value`` is a syntactically valid env var name."""
    return bool(value) and isinstance(value, str) and bool(_ENV_VAR_RE.match(value))


# A loose heuristic: things that *look like* a real secret rather than
# an env-var-name. Used by the web UI to give a friendly error if the
# user pastes the secret into the env-var-name field. This is not
# security-grade — it just catches the common mistake.
_SECRET_HINT_PREFIXES = (
    "sk-", "sk_", "rk-", "rk_", "pk-", "pk_", "PK", "AKID", "AKIA",
    "ya29.", "AIzaSy",  # Google API keys
    "ghp_", "gho_", "ghs_",  # GitHub
    "xoxb-", "xoxp-",  # Slack
)


def looks_like_secret(value: str) -> bool:
    """True if ``value`` looks like a secret pasted into a name field.

    Conservative — we want false negatives, not false positives. Returns
    True when:

      * the string is at least 20 chars and contains both a letter and a
        digit and is NOT a valid env-var name (i.e. it has lowercase
        letters or punctuation an env-var name cannot contain), or
      * it starts with a well-known secret prefix (``sk-``, ``ghp_`` …),
      * it is base64-y (``=``, ``/``, ``+``) and longer than 20 chars.
    """
    if not isinstance(value, str):
        return False
    s = value.strip()
    if not s or len(s) < 20:
        return False
    if any(s.startswith(prefix) for prefix in _SECRET_HINT_PREFIXES):
        return True
    # base64 / token-shaped material that wouldn't be a legal env-var name
    if any(c in s for c in "=/+") and len(s) >= 20:
        return True
    has_lower = any(c.islower() for c in s)
    has_digit = any(c.isdigit() for c in s)
    if has_lower and has_digit and not is_env_var_name(s):
        # something like "sk_live_4eC39H…" — not a name, smells like a secret
        return True
    return False


def redact(value: str) -> str:
    """Return a non-reversible display string for a key.

    Empty / very short → ``"(set)"`` so we never imply "missing" when a
    key is configured but too short to suffix-display safely.
    """
    if not isinstance(value, str) or not value:
        return ""
    s = value.strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "(set)"
    return f"{s[:2]}…{s[-4:]} ({len(s)} chars)"


# ---------------------------------------------------------------------------
# .env parsing — read-only helpers
# ---------------------------------------------------------------------------


def _read_env_lines(path: Path) -> list[str]:
    if not path.exists():
        return []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    # ``splitlines()`` drops the terminal newline — we restore it on write.
    return text.splitlines()


def parse_env_file(path: Path | None = None) -> dict[str, str]:
    """Return ``{KEY: value}`` for the .env file, or empty dict.

    Skips comments and blank lines. Does not interpret variable
    expansion or quoting beyond stripping a single layer of matching
    single/double quotes.
    """
    p = Path(path) if path is not None else DEFAULT_ENV_FILE
    out: dict[str, str] = {}
    for line in _read_env_lines(p):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = _ENV_LINE_RE.match(stripped)
        if not m:
            continue
        key = m.group("key")
        val = m.group("value")
        # Strip a single layer of matched quotes — this matches what
        # ``python-dotenv`` does for plain ``KEY=value`` lines and what
        # ``preflight.check_env_file`` did before this module existed.
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        out[key] = val
    return out


# ---------------------------------------------------------------------------
# Status / list / check
# ---------------------------------------------------------------------------


@dataclass
class KeyStatus:
    name: str
    present: bool
    source: str  # "env_file" | "process_env" | "missing"
    redacted: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "present": self.present,
            "source": self.source,
            "redacted": self.redacted,
        }


def _resolve_env(env: dict[str, str] | None) -> dict[str, str]:
    return env if env is not None else dict(os.environ)


def key_status(
    names: Iterable[str],
    *,
    env_path: Path | None = None,
    env: dict[str, str] | None = None,
    show_redacted: bool = False,
) -> list[KeyStatus]:
    """Return per-name presence info, never echoing a value.

    Resolution order: ``.env`` file, then process env. ``show_redacted``
    is opt-in — only the CLI ``keys list --show-redacted`` flag passes
    True; the web UI never asks for it.
    """
    file_vals = parse_env_file(env_path)
    env_vals = _resolve_env(env)
    out: list[KeyStatus] = []
    for raw in names:
        n = (raw or "").strip()
        if not n:
            continue
        if n in file_vals and file_vals[n]:
            present = True
            source = "env_file"
            value = file_vals[n]
        elif env_vals.get(n):
            present = True
            source = "process_env"
            value = env_vals[n]
        else:
            present = False
            source = "missing"
            value = ""
        redacted = redact(value) if (present and show_redacted) else ""
        out.append(KeyStatus(name=n, present=present, source=source,
                             redacted=redacted))
    return out


@dataclass
class ProviderStatus:
    name: str
    label: str
    ready: bool
    keys: list[KeyStatus] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    notes: str = ""
    docs_url: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "label": self.label,
            "ready": self.ready,
            "keys": [k.to_dict() for k in self.keys],
            "missing": list(self.missing),
            "notes": self.notes,
            "docs_url": self.docs_url,
        }


def provider_status(
    env_path: Path | None = None,
    env: dict[str, str] | None = None,
) -> list[ProviderStatus]:
    """Return a presence summary for every registered provider."""
    rows: list[ProviderStatus] = []
    for prov in _PROVIDERS:
        ks = key_status(prov.env_vars, env_path=env_path, env=env)
        required = prov.required()
        missing = [k.name for k in ks
                   if not k.present and k.name in required]
        ready = not missing and bool(prov.env_vars)
        rows.append(ProviderStatus(
            name=prov.name,
            label=prov.label,
            ready=ready,
            keys=ks,
            missing=missing,
            notes=prov.notes,
            docs_url=prov.docs_url,
        ))
    return rows


# ---------------------------------------------------------------------------
# Atomic .env writes
# ---------------------------------------------------------------------------


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _atomic_write(path: Path, lines: list[str]) -> None:
    """Write ``lines`` to ``path`` atomically with mode 0o600.

    ``lines`` are the body lines (no trailing newlines). We always emit
    a trailing newline, which is the POSIX convention and keeps editors
    from complaining.
    """
    _ensure_parent(path)
    text = "\n".join(lines) + ("\n" if lines else "")
    # Use an obscure suffix to avoid clobbering a user's own ``.env.tmp``.
    rand = secrets.token_hex(4)
    tmp = path.with_name(path.name + f".tmp.{rand}")
    # Create with restrictive mode from the start.
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = os.open(tmp, flags, 0o600)
    try:
        os.write(fd, text.encode("utf-8"))
    finally:
        os.close(fd)
    # Best-effort chmod — some filesystems (FAT) don't support modes.
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _format_assignment(name: str, value: str) -> str:
    """Render ``KEY=value`` line. Quote when value contains whitespace,
    ``#``, or a newline; never embed a real newline in the value (we
    refuse upstream)."""
    if any(c.isspace() for c in value) or "#" in value:
        # Single-quote and escape internal single quotes the POSIX way.
        escaped = value.replace("'", "'\"'\"'")
        return f"{name}='{escaped}'"
    return f"{name}={value}"


def set_key(
    name: str,
    value: str,
    *,
    env_path: Path | None = None,
    create: bool = True,
) -> Path:
    """Atomically set ``name=value`` in ``.env``.

    Preserves comments and the ordering of any unrelated lines. If
    ``name`` already exists, replaces only that line; otherwise appends
    a new line at the end. Sets file mode to ``0o600``.

    Raises:
        ValueError: if ``name`` is not a valid env-var name, or
            ``value`` is empty / contains a newline / NUL byte, or the
            file is missing and ``create`` is False.
    """
    if not is_env_var_name(name):
        raise ValueError(
            f"invalid env var name {name!r} — must be uppercase letters, "
            "digits, underscores; must start with a letter"
        )
    if not isinstance(value, str):
        raise ValueError("value must be a string")
    if not value:
        raise ValueError(
            f"refusing to set {name} to an empty value — use unset_key() instead"
        )
    if "\n" in value or "\r" in value or "\x00" in value:
        raise ValueError(f"value for {name} contains a newline or NUL byte")
    p = Path(env_path) if env_path is not None else DEFAULT_ENV_FILE
    if not p.exists() and not create:
        raise ValueError(f"env file {p} does not exist and create=False")
    lines = _read_env_lines(p)
    new_line = _format_assignment(name, value)
    replaced = False
    out: list[str] = []
    for raw in lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            out.append(raw)
            continue
        m = _ENV_LINE_RE.match(stripped)
        if m and m.group("key") == name:
            if not replaced:
                out.append(new_line)
                replaced = True
            # If the same key appears more than once, drop the duplicate
            # silently — having only the canonical line afterwards is
            # safer than ambiguous double assignments.
            continue
        out.append(raw)
    if not replaced:
        # Append after a separating blank line if the file is non-empty
        # and does not already end with one.
        if out and out[-1].strip() != "":
            out.append("")
        out.append(new_line)
    _atomic_write(p, out)
    return p


def unset_key(
    name: str,
    *,
    env_path: Path | None = None,
) -> bool:
    """Remove ``name`` from ``.env``. Returns True iff the file changed.

    Preserves all other lines and comments. Idempotent.
    """
    if not is_env_var_name(name):
        raise ValueError(f"invalid env var name {name!r}")
    p = Path(env_path) if env_path is not None else DEFAULT_ENV_FILE
    if not p.exists():
        return False
    lines = _read_env_lines(p)
    out: list[str] = []
    changed = False
    for raw in lines:
        stripped = raw.strip()
        if stripped.startswith("#") or not stripped:
            out.append(raw)
            continue
        m = _ENV_LINE_RE.match(stripped)
        if m and m.group("key") == name:
            changed = True
            continue
        out.append(raw)
    if changed:
        _atomic_write(p, out)
    return changed


# ---------------------------------------------------------------------------
# CLI surface — used by scaffold/run_one_go.py
# ---------------------------------------------------------------------------


def _print(line: str = "", *, stream=None) -> None:
    # Resolve sys.stdout/stderr at call time so pytest's ``capsys``
    # (which monkeypatches them per test) can intercept the output.
    if stream is None:
        stream = sys.stdout
    print(line, file=stream)


def _ensure_path(env_path: Path | None) -> Path:
    return Path(env_path) if env_path is not None else DEFAULT_ENV_FILE


def cli_set(
    provider: str,
    *,
    env_path: Path | None = None,
    prompt: Callable[[str], str] | None = None,
) -> int:
    """Implementation of ``run_one_go keys set <provider>``.

    ``prompt`` is injected for tests; it defaults to ``getpass.getpass``
    so the secret is never echoed to the terminal. We never log the
    secret, never write it anywhere except ``.env``, and only print a
    redacted summary on success.
    """
    try:
        prov = get_provider(provider)
    except KeyError as exc:
        _print(f"[keys] {exc}", stream=sys.stderr)
        return 2
    p = _ensure_path(env_path)
    asker = prompt or _getpass.getpass
    _print(f"[keys] setting {prov.label} in {p}")
    if prov.notes:
        _print(f"[keys] note: {prov.notes}")
    summary: list[str] = []
    for var in prov.env_vars:
        try:
            value = asker(f"  {var}: ")
        except (EOFError, KeyboardInterrupt):
            _print("[keys] cancelled — no changes written.", stream=sys.stderr)
            return 130
        value = value.strip()
        if not value:
            _print(f"[keys] {var}: empty input — leaving previous value untouched.")
            continue
        try:
            set_key(var, value, env_path=p)
        except ValueError as exc:
            _print(f"[keys] failed to set {var}: {exc}", stream=sys.stderr)
            return 1
        summary.append(f"{var}={redact(value)}")
    if not summary:
        _print("[keys] no values changed.")
        return 0
    _print("[keys] updated:")
    for line in summary:
        _print(f"  {line}")
    _print(f"[keys] file: {p} (mode 0600)")
    return 0


def cli_unset(
    provider: str,
    *,
    env_path: Path | None = None,
) -> int:
    """Remove every env var for ``provider``."""
    try:
        prov = get_provider(provider)
    except KeyError as exc:
        _print(f"[keys] {exc}", stream=sys.stderr)
        return 2
    p = _ensure_path(env_path)
    removed: list[str] = []
    for var in prov.env_vars:
        if unset_key(var, env_path=p):
            removed.append(var)
    if removed:
        _print(f"[keys] removed: {', '.join(removed)}  (file: {p})")
    else:
        _print(f"[keys] no matching variables found in {p}.")
    return 0


def cli_list(
    *,
    env_path: Path | None = None,
    show_redacted: bool = False,
    as_json: bool = False,
) -> int:
    """Print a per-provider presence table."""
    p = _ensure_path(env_path)
    rows = provider_status(env_path=p)
    if as_json:
        import json as _json
        payload = {
            "env_file": str(p),
            "env_file_exists": p.exists(),
            "providers": [r.to_dict() for r in rows],
        }
        if show_redacted:
            for prov_row, prov_dict in zip(rows, payload["providers"]):
                ks = key_status(
                    [k.name for k in prov_row.keys],
                    env_path=p, show_redacted=True,
                )
                prov_dict["keys"] = [k.to_dict() for k in ks]
        _print(_json.dumps(payload, indent=2))
        return 0
    _print(f"API keys ({p}{'' if p.exists() else ' — not found'}):")
    for r in rows:
        suffix = " ✓ ready" if r.ready else (
            f" ✗ missing: {', '.join(r.missing)}" if r.missing else ""
        )
        _print(f"  {r.name:<14} {r.label}{suffix}")
        if show_redacted:
            for k in r.keys:
                if k.present:
                    rk = key_status([k.name], env_path=p, show_redacted=True)[0]
                    _print(f"      {k.name} = {rk.redacted}  ({k.source})")
                else:
                    _print(f"      {k.name} = (missing)")
    return 0


def cli_check(
    *,
    env_path: Path | None = None,
    as_json: bool = False,
) -> int:
    """Exit non-zero if no provider is fully configured."""
    p = _ensure_path(env_path)
    rows = provider_status(env_path=p)
    ready = [r.name for r in rows if r.ready]
    if as_json:
        import json as _json
        _print(_json.dumps({
            "env_file": str(p),
            "ready_providers": ready,
            "providers": [r.to_dict() for r in rows],
        }, indent=2))
    else:
        if ready:
            _print(f"[keys] ready: {', '.join(ready)}")
        else:
            _print("[keys] no provider is fully configured. "
                   "Run `python scaffold/run_one_go.py keys set <provider>`.",
                   stream=sys.stderr)
    return 0 if ready else 1


def cli_path(*, env_path: Path | None = None) -> int:
    p = _ensure_path(env_path)
    _print(str(p))
    return 0
