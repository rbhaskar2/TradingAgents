"""Per-provider model discovery for the TradingAgents scaffold.

Lets the Settings UI, run form, and CLI populate model dropdowns
without the user having to remember exact model names. The supported
backends are kept narrow on purpose:

  * ``ollama``   — query the local daemon at ``127.0.0.1:11434/api/tags``
  * ``openai``   — call ``https://api.openai.com/v1/models`` when
    ``OPENAI_API_KEY`` is set in process env or ``.env``
  * ``anthropic``— call ``https://api.anthropic.com/v1/models`` when
    ``ANTHROPIC_API_KEY`` is set
  * ``google``   — call ``https://generativelanguage.googleapis.com/v1beta/models``
    when ``GOOGLE_API_KEY`` is set
  * any other registered provider returns a clear ``not_implemented``
    payload so the UI can fall back to the existing free-text input

Hard rules (mirrored by tests):

  * No secret value is ever returned in any payload — we only emit the
    *name* of the env var consulted and a boolean ``key_present``.
  * No real network is performed when an explicit ``fetcher`` is
    injected (used by tests).
  * Errors never raise — every helper returns a JSON-safe dict so the
    web layer can hand it straight to the client.
  * Stdlib only. ``urllib.request`` is the transport for cloud calls.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib import error as urllib_error
from urllib import request as urllib_request

SCAFFOLD = Path(__file__).resolve().parent
sys.path.insert(0, str(SCAFFOLD))

import keys_manager  # noqa: E402

# Mirrors web_app.validate_model + settings._MODEL_RE so a name returned
# from discovery can be submitted by the UI without escaping.
_MODEL_RE = re.compile(r"^[A-Za-z0-9_.:/\-]+$")
_MAX_MODEL_NAME = 96
_MAX_MODELS_RETURNED = 200


def _safe_model_name(name: Any) -> str | None:
    if not isinstance(name, str):
        return None
    s = name.strip()
    if not s or len(s) > _MAX_MODEL_NAME:
        return None
    if not _MODEL_RE.match(s):
        return None
    return s


def supported_providers() -> tuple[str, ...]:
    """Return the providers we know how to introspect (in display order)."""
    return ("ollama", "openai", "anthropic", "google",
            "deepseek", "openrouter", "xai")


# ``provider`` -> primary env var name (None for ollama, no key needed).
PROVIDER_ENV_VAR: dict[str, str | None] = {
    "ollama": None,
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GOOGLE_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "xai": "XAI_API_KEY",
}


def _resolve_key(env_var: str, env: dict[str, str] | None,
                 env_path: Path | None) -> str:
    """Return the secret value or '' (never echoed).

    When ``env`` is passed explicitly (including ``{}``) we treat it as
    the *only* source of process-env-style values — this lets tests
    reliably simulate a missing key even when the test session has the
    var set via a placeholder fixture.
    """
    if env is not None:
        if env.get(env_var):
            return env[env_var]
    elif os.environ.get(env_var):
        return os.environ[env_var]
    file_vals = keys_manager.parse_env_file(env_path)
    return file_vals.get(env_var, "")


def _empty_payload(provider: str, env_var: str | None,
                   key_present: bool, error: str | None) -> dict:
    return {
        "provider": provider,
        "ok": False,
        "models": [],
        "error": error,
        "env_var": env_var,
        "key_present": key_present,
        "implemented": True,
    }


# ---------------------------------------------------------------------------
# HTTP fetcher
# ---------------------------------------------------------------------------


def _default_fetcher(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 5.0,
) -> tuple[int, bytes]:
    """Plain GET that returns (status, body). Errors are translated into
    a non-200 status so callers don't need to catch."""
    req = urllib_request.Request(url, headers=headers or {})
    try:
        with urllib_request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            return resp.status, resp.read(2 << 20)  # 2 MiB cap
    except urllib_error.HTTPError as exc:
        body = b""
        try:
            body = exc.read()
        except Exception:  # noqa: BLE001
            body = b""
        return exc.code, body


Fetcher = Callable[..., tuple[int, bytes]]


def _decode(body: bytes) -> Any | None:
    try:
        return json.loads(body)
    except (ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------
# Per-provider implementations
# ---------------------------------------------------------------------------


def list_ollama_models(
    *,
    host: str = "127.0.0.1",
    port: int = 11434,
    fetcher: Fetcher | None = None,
    timeout: float = 3.0,
    env: dict[str, str] | None = None,
    env_path: Path | None = None,
) -> dict:
    """Query the local Ollama daemon for installed models.

    ``env`` / ``env_path`` are accepted for a uniform dispatch signature
    but ignored — Ollama needs no key.
    """
    del env, env_path  # noqa: B018
    url = f"http://{host}:{port}/api/tags"
    fetch = fetcher or (
        lambda u: _default_fetcher(u, timeout=timeout)
    )
    base = _empty_payload("ollama", None, False, None)
    base["host"] = host
    base["port"] = port
    try:
        code, body = fetch(url)
    except OSError as exc:
        base["error"] = f"unreachable: {exc}"
        return base
    if code != 200:
        base["error"] = f"HTTP {code}"
        return base
    data = _decode(body)
    if not isinstance(data, dict):
        base["error"] = "bad JSON"
        return base
    models: list[dict] = []
    for m in data.get("models") or []:
        if not isinstance(m, dict):
            continue
        name = _safe_model_name(m.get("name"))
        if not name:
            continue
        models.append({
            "name": name,
            "size": m.get("size"),
            "modified_at": m.get("modified_at"),
        })
        if len(models) >= _MAX_MODELS_RETURNED:
            break
    models.sort(key=lambda m: m["name"].lower())
    base["ok"] = True
    base["models"] = models
    return base


def _list_openai_compatible(
    provider: str,
    base_url: str,
    *,
    env_var: str,
    env: dict[str, str] | None,
    env_path: Path | None,
    fetcher: Fetcher | None,
    timeout: float,
    extra_headers: dict[str, str] | None = None,
) -> dict:
    """Fetch from an OpenAI-compatible /v1/models endpoint."""
    key = _resolve_key(env_var, env, env_path)
    if not key:
        return _empty_payload(provider, env_var, False,
                              f"{env_var} not set in .env or environment")
    headers = {
        "Authorization": f"Bearer {key}",
        "Accept": "application/json",
    }
    if extra_headers:
        headers.update(extra_headers)
    fetch = fetcher or (
        lambda u, **kw: _default_fetcher(u, headers=kw.get("headers"),
                                         timeout=timeout)
    )
    base = _empty_payload(provider, env_var, True, None)
    try:
        code, body = fetch(base_url, headers=headers)
    except OSError as exc:
        base["error"] = f"unreachable: {exc}"
        return base
    if code == 401 or code == 403:
        base["error"] = f"HTTP {code} — check {env_var}"
        return base
    if code != 200:
        base["error"] = f"HTTP {code}"
        return base
    data = _decode(body)
    if not isinstance(data, dict):
        base["error"] = "bad JSON"
        return base
    items = data.get("data") if isinstance(data.get("data"), list) else None
    if items is None:
        base["error"] = "unexpected payload shape"
        return base
    models: list[dict] = []
    seen: set[str] = set()
    for m in items:
        if not isinstance(m, dict):
            continue
        name = _safe_model_name(m.get("id") or m.get("name"))
        if not name or name in seen:
            continue
        seen.add(name)
        models.append({"name": name})
        if len(models) >= _MAX_MODELS_RETURNED:
            break
    models.sort(key=lambda m: m["name"].lower())
    base["ok"] = True
    base["models"] = models
    return base


def list_openai_models(
    *,
    env: dict[str, str] | None = None,
    env_path: Path | None = None,
    fetcher: Fetcher | None = None,
    timeout: float = 6.0,
) -> dict:
    return _list_openai_compatible(
        "openai", "https://api.openai.com/v1/models",
        env_var="OPENAI_API_KEY", env=env, env_path=env_path,
        fetcher=fetcher, timeout=timeout,
    )


def list_deepseek_models(
    *,
    env: dict[str, str] | None = None,
    env_path: Path | None = None,
    fetcher: Fetcher | None = None,
    timeout: float = 6.0,
) -> dict:
    return _list_openai_compatible(
        "deepseek", "https://api.deepseek.com/v1/models",
        env_var="DEEPSEEK_API_KEY", env=env, env_path=env_path,
        fetcher=fetcher, timeout=timeout,
    )


def list_openrouter_models(
    *,
    env: dict[str, str] | None = None,
    env_path: Path | None = None,
    fetcher: Fetcher | None = None,
    timeout: float = 6.0,
) -> dict:
    return _list_openai_compatible(
        "openrouter", "https://openrouter.ai/api/v1/models",
        env_var="OPENROUTER_API_KEY", env=env, env_path=env_path,
        fetcher=fetcher, timeout=timeout,
    )


def list_xai_models(
    *,
    env: dict[str, str] | None = None,
    env_path: Path | None = None,
    fetcher: Fetcher | None = None,
    timeout: float = 6.0,
) -> dict:
    return _list_openai_compatible(
        "xai", "https://api.x.ai/v1/models",
        env_var="XAI_API_KEY", env=env, env_path=env_path,
        fetcher=fetcher, timeout=timeout,
    )


def list_anthropic_models(
    *,
    env: dict[str, str] | None = None,
    env_path: Path | None = None,
    fetcher: Fetcher | None = None,
    timeout: float = 6.0,
) -> dict:
    """Anthropic /v1/models — uses ``x-api-key`` instead of bearer."""
    env_var = "ANTHROPIC_API_KEY"
    key = _resolve_key(env_var, env, env_path)
    if not key:
        return _empty_payload("anthropic", env_var, False,
                              f"{env_var} not set in .env or environment")
    headers = {
        "x-api-key": key,
        "anthropic-version": "2023-06-01",
        "Accept": "application/json",
    }
    fetch = fetcher or (
        lambda u, **kw: _default_fetcher(u, headers=kw.get("headers"),
                                         timeout=timeout)
    )
    base = _empty_payload("anthropic", env_var, True, None)
    try:
        code, body = fetch("https://api.anthropic.com/v1/models",
                           headers=headers)
    except OSError as exc:
        base["error"] = f"unreachable: {exc}"
        return base
    if code in (401, 403):
        base["error"] = f"HTTP {code} — check {env_var}"
        return base
    if code != 200:
        base["error"] = f"HTTP {code}"
        return base
    data = _decode(body)
    if not isinstance(data, dict):
        base["error"] = "bad JSON"
        return base
    items = data.get("data") if isinstance(data.get("data"), list) else None
    if items is None:
        base["error"] = "unexpected payload shape"
        return base
    models: list[dict] = []
    seen: set[str] = set()
    for m in items:
        if not isinstance(m, dict):
            continue
        name = _safe_model_name(m.get("id") or m.get("name"))
        if not name or name in seen:
            continue
        seen.add(name)
        models.append({"name": name})
        if len(models) >= _MAX_MODELS_RETURNED:
            break
    models.sort(key=lambda m: m["name"].lower())
    base["ok"] = True
    base["models"] = models
    return base


def list_google_models(
    *,
    env: dict[str, str] | None = None,
    env_path: Path | None = None,
    fetcher: Fetcher | None = None,
    timeout: float = 6.0,
) -> dict:
    """Gemini ``v1beta/models?key=...`` — key passed in query string by
    Google's REST API. We never echo the key back; it's stripped before
    any error is rendered."""
    env_var = "GOOGLE_API_KEY"
    key = _resolve_key(env_var, env, env_path)
    if not key:
        return _empty_payload("google", env_var, False,
                              f"{env_var} not set in .env or environment")
    base = _empty_payload("google", env_var, True, None)
    fetch = fetcher or (
        lambda u, **kw: _default_fetcher(u, headers=kw.get("headers"),
                                         timeout=timeout)
    )
    # urlencode the key so '+' and '/' don't survive into the URL.
    from urllib.parse import quote as _quote
    safe_url = ("https://generativelanguage.googleapis.com/v1beta/models"
                f"?key={_quote(key, safe='')}")
    headers = {"Accept": "application/json"}
    try:
        code, body = fetch(safe_url, headers=headers)
    except OSError as exc:
        base["error"] = f"unreachable: {exc}"
        return base
    if code in (401, 403):
        base["error"] = f"HTTP {code} — check {env_var}"
        return base
    if code != 200:
        base["error"] = f"HTTP {code}"
        return base
    data = _decode(body)
    if not isinstance(data, dict):
        base["error"] = "bad JSON"
        return base
    items = data.get("models")
    if not isinstance(items, list):
        base["error"] = "unexpected payload shape"
        return base
    models: list[dict] = []
    seen: set[str] = set()
    for m in items:
        if not isinstance(m, dict):
            continue
        # Gemini emits e.g. ``{"name": "models/gemini-1.5-flash", ...}``
        raw = m.get("name") or m.get("baseModelId")
        if isinstance(raw, str) and raw.startswith("models/"):
            raw = raw[len("models/"):]
        name = _safe_model_name(raw)
        if not name or name in seen:
            continue
        seen.add(name)
        models.append({"name": name})
        if len(models) >= _MAX_MODELS_RETURNED:
            break
    models.sort(key=lambda m: m["name"].lower())
    base["ok"] = True
    base["models"] = models
    return base


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


_HANDLERS: dict[str, Callable[..., dict]] = {
    "ollama": list_ollama_models,
    "openai": list_openai_models,
    "anthropic": list_anthropic_models,
    "google": list_google_models,
    "deepseek": list_deepseek_models,
    "openrouter": list_openrouter_models,
    "xai": list_xai_models,
}


def list_models(
    provider: str,
    *,
    env: dict[str, str] | None = None,
    env_path: Path | None = None,
    fetcher: Fetcher | None = None,
) -> dict:
    """Discover models for ``provider``. Always returns a JSON-safe dict.

    Unknown providers surface as ``not_implemented`` so the UI can show
    a polite message and fall back to the free-text input.
    """
    p = (provider or "").strip().lower()
    handler = _HANDLERS.get(p)
    if handler is None:
        return {
            "provider": p or "",
            "ok": False,
            "models": [],
            "error": "discovery not implemented for this provider",
            "env_var": PROVIDER_ENV_VAR.get(p),
            "key_present": False,
            "implemented": False,
        }
    return handler(env=env, env_path=env_path, fetcher=fetcher)


def list_all_models(
    *,
    providers: Iterable[str] | None = None,
    env: dict[str, str] | None = None,
    env_path: Path | None = None,
    fetcher: Fetcher | None = None,
) -> dict:
    """Discover for every supported provider in one call.

    Used by the Settings page to populate "Default deep model" and
    "Default quick model" dropdowns regardless of which provider is
    chosen later. Cloud providers without a key fall through with
    ``ok=False`` and a clear ``error`` — they never raise.
    """
    out: dict[str, dict] = {}
    chosen = list(providers) if providers else list(supported_providers())
    for prov in chosen:
        out[prov] = list_models(prov, env=env, env_path=env_path,
                                fetcher=fetcher)
    return {
        "providers": chosen,
        "results": out,
    }
