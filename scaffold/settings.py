"""Local user-defaults storage for the TradingAgents scaffold.

Provides a single source of truth for the *user-editable* defaults that
drive the web UI form pre-fill and the CLI's ``run_one_go.py`` argument
defaults. Loaded fresh on every call so changes via the Settings page
or the file on disk are visible without restart.

Storage
-------
By default we persist to::

    ~/.tradingagents/config.yaml

(falling back to ``$XDG_CONFIG_HOME/tradingagents/config.yaml`` if the
user has set XDG_CONFIG_HOME). Override the path entirely with::

    TRADINGAGENTS_SETTINGS_FILE=/path/to/settings.yaml

The file is created with mode ``0o600``. We never write secrets — this
file holds only model names, dates, language preferences, and numeric
risk parameters. API keys live exclusively in ``.env`` and are *never*
read or written by this module.

Precedence
----------
For every field the resolution order is::

    1. explicit CLI flag (caller's responsibility)
    2. saved settings file (this module)
    3. environment variable (e.g. ``$TRADINGAGENTS_DEFAULT_MODEL``)
    4. built-in fallback

So an env var seeds the *initial* default the user sees in the UI, but
once they save settings the saved value wins until they reset. This
matches what users expect from a Settings page.
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field, fields
from datetime import date as _date
from pathlib import Path
from typing import Any

import yaml

from _defaults import default_ollama_model, default_retirement_preset


SETTINGS_VERSION = 1

DEFAULT_DIR = Path.home() / ".tradingagents"
DEFAULT_FILENAME = "config.yaml"

ALLOWED_PROVIDERS = (
    "ollama", "openai", "anthropic", "google", "deepseek", "openrouter", "xai",
)
ALLOWED_DEPTHS = ("off", "lite", "deep")
ALLOWED_LANGUAGES = ("English", "中文", "Español", "日本語", "Français")
ALLOWED_LANGUAGE_GUARD_MODES = ("off", "warn", "flag", "translate", "fail")
ALLOWED_TRADE_DATE_MODES = ("today", "explicit")
ALLOWED_RETIREMENT_PRESETS = ("fidelity", "etf", "custom")

# Curated retirement presets. The "etf" preset reuses the centralized
# default so $TRADINGAGENTS_RETIREMENT_PRESET still works. The "fidelity"
# preset is a sensible 401(k)-style basket.
_FIDELITY_PRESET = ("FXAIX", "FSPSX", "FXNAX", "FZROX", "FSKAX")

_MODEL_RE = re.compile(r"^[A-Za-z0-9_.:/\-]+$")
_TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,11}$")

# Forbidden substrings — any settings file containing these is treated
# as a write error. Defense-in-depth: even if a caller bypasses the
# typed dataclass and writes raw yaml, we still refuse to persist
# anything that smells like a credential.
_FORBIDDEN_KEY_PARTS = (
    "api_key", "apikey", "secret", "token", "password", "passwd",
    "credential", "auth_header",
)


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------


def settings_path() -> Path:
    """Return the resolved settings file path (no IO)."""
    override = os.environ.get("TRADINGAGENTS_SETTINGS_FILE", "").strip()
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser() / "tradingagents" / DEFAULT_FILENAME
    return DEFAULT_DIR / DEFAULT_FILENAME


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


@dataclass
class Settings:
    """Typed view of the user-editable defaults.

    Every field has a safe default so a missing or partial config file
    still yields a fully populated object.
    """

    default_provider: str = "ollama"
    default_ollama_model: str = ""           # resolved at load time
    default_deep_model: str = ""             # resolved at load time
    default_quick_model: str = ""            # resolved at load time
    default_trade_date_mode: str = "today"   # today | explicit
    default_trade_date: str = ""             # only honoured when mode == explicit
    language: str = "English"
    language_guard_mode: str = "warn"
    retirement_preset: str = "etf"           # etf | fidelity | custom
    custom_retirement_tickers: list[str] = field(default_factory=list)
    default_run_depth: str = "lite"          # off | lite | deep
    max_position_pct: float = 3.0
    max_risk_per_trade_pct: float = 0.5
    min_reward_risk: float = 1.5
    follow_up_days: int = 7

    @classmethod
    def fallback(cls) -> "Settings":
        """A defaults-only instance, with env overrides applied."""
        s = cls()
        s.default_ollama_model = default_ollama_model()
        s.default_deep_model = default_ollama_model()
        s.default_quick_model = default_ollama_model()
        return s

    def to_dict(self) -> dict:
        d = asdict(self)
        d["custom_retirement_tickers"] = list(self.custom_retirement_tickers)
        return d


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _validate_choice(value: Any, allowed: tuple, label: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(
            f"invalid {label}: {value!r} (allowed: {', '.join(allowed)})"
        )
    return value


def _validate_model(name: Any, label: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{label} required")
    s = name.strip()
    if not _MODEL_RE.match(s) or len(s) > 96:
        raise ValueError(f"invalid {label}: {name!r}")
    return s


def _validate_trade_date(value: Any, *, allow_blank: bool = False) -> str:
    if value in (None, "") and allow_blank:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"trade_date must be a string, got {type(value).__name__}")
    s = value.strip()
    if not s and allow_blank:
        return ""
    try:
        _date.fromisoformat(s)
    except ValueError as exc:
        raise ValueError(f"invalid trade_date {value!r}: {exc}") from None
    return s


def _validate_ticker(raw: Any) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"ticker must be a string, got {type(raw).__name__}")
    s = raw.strip().upper()
    if not _TICKER_RE.match(s):
        raise ValueError(f"invalid ticker {raw!r}")
    return s


def _validate_tickers(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        parts = [p for p in re.split(r"[\s,;]+", raw) if p]
    elif isinstance(raw, (list, tuple)):
        parts = [str(p) for p in raw]
    else:
        raise ValueError(f"tickers must be a list or string, got {type(raw).__name__}")
    seen: set[str] = set()
    out: list[str] = []
    for p in parts:
        t = _validate_ticker(p)
        if t in seen:
            continue
        seen.add(t)
        out.append(t)
    return out


def _validate_number(value: Any, *, label: str, min_v: float, max_v: float,
                     integer: bool = False) -> float:
    if isinstance(value, bool):  # bool is a subclass of int — reject explicitly
        raise ValueError(f"{label} must be numeric, got bool")
    try:
        n = int(value) if integer else float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be numeric, got {value!r}") from None
    if integer and not float(value).is_integer():
        raise ValueError(f"{label} must be an integer, got {value!r}")
    if n < min_v or n > max_v:
        raise ValueError(f"{label} must be between {min_v} and {max_v}; got {n}")
    return n


def _has_forbidden_key(d: Any) -> str | None:
    """Return a forbidden key path if found, else None."""
    if isinstance(d, dict):
        for k, v in d.items():
            if not isinstance(k, str):
                continue
            lk = k.lower()
            for bad in _FORBIDDEN_KEY_PARTS:
                if bad in lk:
                    return k
            inner = _has_forbidden_key(v)
            if inner:
                return f"{k}.{inner}"
    elif isinstance(d, (list, tuple)):
        for i, v in enumerate(d):
            inner = _has_forbidden_key(v)
            if inner:
                return f"[{i}].{inner}"
    return None


def validate_settings(payload: dict) -> Settings:
    """Validate a raw dict and return a normalized Settings.

    Raises ``ValueError`` with a clear message on invalid input.
    Unknown keys are silently dropped (forward-compat); forbidden
    secret-shaped keys cause an explicit error.
    """
    if not isinstance(payload, dict):
        raise ValueError(f"settings payload must be a dict, got {type(payload).__name__}")

    forbidden = _has_forbidden_key(payload)
    if forbidden is not None:
        raise ValueError(
            f"settings cannot contain credential-shaped key: {forbidden!r}"
        )

    base = Settings.fallback()
    out = Settings(
        default_provider=_validate_choice(
            payload.get("default_provider", base.default_provider),
            ALLOWED_PROVIDERS, "default_provider",
        ),
        default_ollama_model=_validate_model(
            payload.get("default_ollama_model") or base.default_ollama_model,
            "default_ollama_model",
        ),
        default_deep_model=_validate_model(
            payload.get("default_deep_model") or base.default_deep_model,
            "default_deep_model",
        ),
        default_quick_model=_validate_model(
            payload.get("default_quick_model") or base.default_quick_model,
            "default_quick_model",
        ),
        default_trade_date_mode=_validate_choice(
            payload.get("default_trade_date_mode", base.default_trade_date_mode),
            ALLOWED_TRADE_DATE_MODES, "default_trade_date_mode",
        ),
        default_trade_date=_validate_trade_date(
            payload.get("default_trade_date", base.default_trade_date),
            allow_blank=True,
        ),
        language=_validate_choice(
            payload.get("language", base.language),
            ALLOWED_LANGUAGES, "language",
        ),
        language_guard_mode=_validate_choice(
            payload.get("language_guard_mode", base.language_guard_mode),
            ALLOWED_LANGUAGE_GUARD_MODES, "language_guard_mode",
        ),
        retirement_preset=_validate_choice(
            payload.get("retirement_preset", base.retirement_preset),
            ALLOWED_RETIREMENT_PRESETS, "retirement_preset",
        ),
        custom_retirement_tickers=_validate_tickers(
            payload.get("custom_retirement_tickers", base.custom_retirement_tickers),
        ),
        default_run_depth=_validate_choice(
            payload.get("default_run_depth", base.default_run_depth),
            ALLOWED_DEPTHS, "default_run_depth",
        ),
        max_position_pct=_validate_number(
            payload.get("max_position_pct", base.max_position_pct),
            label="max_position_pct", min_v=0.0, max_v=100.0,
        ),
        max_risk_per_trade_pct=_validate_number(
            payload.get("max_risk_per_trade_pct", base.max_risk_per_trade_pct),
            label="max_risk_per_trade_pct", min_v=0.0, max_v=100.0,
        ),
        min_reward_risk=_validate_number(
            payload.get("min_reward_risk", base.min_reward_risk),
            label="min_reward_risk", min_v=0.0, max_v=100.0,
        ),
        follow_up_days=int(_validate_number(
            payload.get("follow_up_days", base.follow_up_days),
            label="follow_up_days", min_v=1, max_v=365, integer=True,
        )),
    )

    # Cross-field validation: explicit-mode requires an actual date.
    if out.default_trade_date_mode == "explicit" and not out.default_trade_date:
        raise ValueError(
            "default_trade_date is required when default_trade_date_mode is 'explicit'"
        )
    return out


# ---------------------------------------------------------------------------
# Load / save / reset
# ---------------------------------------------------------------------------


def load_settings(path: Path | None = None) -> Settings:
    """Read settings from disk. Missing / unreadable file → fallback."""
    p = Path(path) if path is not None else settings_path()
    if not p.exists():
        return Settings.fallback()
    try:
        text = p.read_text(encoding="utf-8")
    except OSError:
        return Settings.fallback()
    try:
        data = yaml.safe_load(text) or {}
    except yaml.YAMLError:
        return Settings.fallback()
    if not isinstance(data, dict):
        return Settings.fallback()
    payload = data.get("settings", data)
    try:
        return validate_settings(payload)
    except ValueError:
        return Settings.fallback()


def save_settings(settings: Settings, path: Path | None = None) -> Path:
    """Validate + persist settings. Returns the path written."""
    # Round-trip through validate_settings so callers can't smuggle in
    # forbidden keys via dataclass mutation.
    validated = validate_settings(settings.to_dict())
    p = Path(path) if path is not None else settings_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": SETTINGS_VERSION,
        "settings": validated.to_dict(),
    }
    text = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    # Write to a temp file in the same directory then rename for atomicity.
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, p)
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass
    return p


def reset_settings(path: Path | None = None) -> Settings:
    """Delete the settings file (if any) and return the fallback."""
    p = Path(path) if path is not None else settings_path()
    if p.exists():
        try:
            p.unlink()
        except OSError:
            pass
    return Settings.fallback()


# ---------------------------------------------------------------------------
# Resolution helpers
# ---------------------------------------------------------------------------


def resolve_trade_date(settings: Settings, today: str) -> str:
    """Return the date to pre-fill in forms / use as CLI default."""
    if settings.default_trade_date_mode == "explicit" and settings.default_trade_date:
        return settings.default_trade_date
    return today


def resolve_retirement_tickers(settings: Settings) -> list[str]:
    """Return the configured retirement ticker list."""
    if settings.retirement_preset == "fidelity":
        return list(_FIDELITY_PRESET)
    if settings.retirement_preset == "custom" and settings.custom_retirement_tickers:
        return list(settings.custom_retirement_tickers)
    return default_retirement_preset()


def settings_field_names() -> list[str]:
    return [f.name for f in fields(Settings)]
