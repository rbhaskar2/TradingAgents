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

# Built-in data-source provider types. ``alpaca`` and ``yahoo`` (alias
# ``yfinance``) have first-class adapters wired through the scaffold;
# ``custom`` is a placeholder slot for a future adapter (polygon,
# finnhub, benzinga, quiver, ...). Custom rows are accepted in the
# settings file and surfaced in preflight, but the scaffold does not
# fabricate an implementation — they show as "not implemented" until a
# real adapter lands. ``yfinance`` is normalized to ``yahoo`` on save.
ALLOWED_DATA_PROVIDER_TYPES = ("alpaca", "yahoo", "custom")
DATA_PROVIDER_ALIASES = {"yfinance": "yahoo"}

# Default order applied when the user has not configured any data
# sources: try Alpaca first (read-only OHLCV when keys present), then
# fall back to Yahoo (yfinance). Both adapters are bundled.
DEFAULT_DATA_PROVIDER_ORDER = ("alpaca", "yahoo")

# Built-in env-var hints surfaced in the UI / preflight. Users supply
# the *names* of env vars they have set in ``.env``; this module never
# reads, writes, or echoes their values.
DEFAULT_PROVIDER_ENV_VARS = {
    "alpaca": ("ALPACA_API_KEY", "ALPACA_SECRET_KEY"),
    "yahoo": (),  # no key required
}

_PROVIDER_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
_ENV_VAR_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")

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
class DataSource:
    """One configured data-vendor entry.

    The settings file never stores raw key material; the ``*_env_var``
    fields hold only the *names* of env vars the user has set in
    ``.env`` (e.g. ``ALPACA_API_KEY``).
    """

    name: str
    type: str
    enabled: bool = True
    priority: int = 100
    api_key_env_var: str = ""
    api_secret_env_var: str = ""
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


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
    # Signal-store automation. Safe defaults: auto-import / auto-export
    # ON so users don't have to remember the manual CLI dance, backtest
    # OFF so we don't surprise people with a network call to yfinance.
    auto_import_reports: bool = True
    auto_export_signals: bool = True
    auto_backtest_after_import: bool = False
    signal_benchmark: str = "SPY"
    signal_horizons: list[int] = field(
        default_factory=lambda: [1, 5, 20, 60]
    )
    signal_tca_bps: float = 0.0
    # User-configured data-source rows. When empty, the scaffold falls
    # back to DEFAULT_DATA_PROVIDER_ORDER (alpaca → yahoo).
    data_sources: list[DataSource] = field(default_factory=list)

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
        d["signal_horizons"] = list(self.signal_horizons)
        d["data_sources"] = [
            ds.to_dict() if isinstance(ds, DataSource) else dict(ds)
            for ds in self.data_sources
        ]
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
    """Return a forbidden key path if found, else None.

    Note: keys ending in ``_env_var`` / ``_env_vars`` are explicitly
    allowed even when they contain a forbidden substring like
    ``api_key`` — those fields hold the *name* of an env var the user
    has set in ``.env``, not the secret itself. Values nested inside
    such fields are still scanned recursively to make sure nobody
    smuggles a real secret in under a benign-looking key.
    """
    if isinstance(d, dict):
        for k, v in d.items():
            if not isinstance(k, str):
                continue
            lk = k.lower()
            if lk.endswith("_env_var") or lk.endswith("_env_vars"):
                inner = _has_forbidden_key(v)
                if inner:
                    return f"{k}.{inner}"
                continue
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


def _validate_env_var_name(value: Any, *, label: str, allow_blank: bool = True) -> str:
    if value in (None, "") and allow_blank:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string, got {type(value).__name__}")
    s = value.strip()
    if not s:
        if allow_blank:
            return ""
        raise ValueError(f"{label} required")
    if not _ENV_VAR_RE.match(s):
        # Friendly hint when the user pastes a raw secret into a
        # variable-name field instead of putting the secret in .env via
        # the keys manager. We deliberately do not echo the offending
        # value — only its length — so the secret never lands in a log
        # line or HTTP response body.
        try:
            from keys_manager import looks_like_secret  # type: ignore[import-not-found]
            looks_secret = looks_like_secret(s)
        except Exception:
            looks_secret = False
        if looks_secret:
            raise ValueError(
                f"{label} expects a *variable name* (e.g. ALPACA_API_KEY), "
                "not the secret itself. Put the secret in .env via "
                "`python scaffold/run_one_go.py keys set <provider>` and "
                "enter only the variable name here. "
                f"(received {len(s)} chars; not echoed)"
            )
        raise ValueError(
            f"invalid {label}: {value!r} (expected an env var name like "
            "ALPACA_API_KEY — uppercase letters, digits, underscores)"
        )
    return s


def _validate_provider_name(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(
            f"data source name must be a string, got {type(value).__name__}"
        )
    s = value.strip().lower()
    s = DATA_PROVIDER_ALIASES.get(s, s)
    if not s:
        raise ValueError("data source name required")
    if s in ALLOWED_DATA_PROVIDER_TYPES:
        return s
    if not _PROVIDER_NAME_RE.match(s):
        raise ValueError(
            f"invalid data source name: {value!r} (lowercase letters, digits, "
            "underscore, dash; must start with a letter)"
        )
    return s


def _validate_data_source(raw: Any, index: int) -> DataSource:
    if not isinstance(raw, dict):
        raise ValueError(
            f"data_sources[{index}] must be an object, got {type(raw).__name__}"
        )
    forbidden = _has_forbidden_key(raw)
    if forbidden is not None:
        raise ValueError(
            f"data_sources[{index}] cannot contain credential-shaped key: "
            f"{forbidden!r} — put API keys in .env and reference their "
            "names via api_key_env_var / api_secret_env_var"
        )

    raw_type = raw.get("type")
    if raw_type is None:
        raise ValueError(f"data_sources[{index}].type is required")
    if not isinstance(raw_type, str):
        raise ValueError(
            f"data_sources[{index}].type must be a string, got "
            f"{type(raw_type).__name__}"
        )
    type_normalized = DATA_PROVIDER_ALIASES.get(raw_type.strip().lower(),
                                                raw_type.strip().lower())
    if type_normalized not in ALLOWED_DATA_PROVIDER_TYPES:
        raise ValueError(
            f"invalid data_sources[{index}].type: {raw_type!r} "
            f"(allowed: {', '.join(ALLOWED_DATA_PROVIDER_TYPES)})"
        )

    name = raw.get("name") or type_normalized
    name_normalized = _validate_provider_name(name)

    enabled_raw = raw.get("enabled", True)
    if not isinstance(enabled_raw, bool):
        raise ValueError(
            f"data_sources[{index}].enabled must be a boolean, got "
            f"{type(enabled_raw).__name__}"
        )

    priority = int(_validate_number(
        raw.get("priority", 100),
        label=f"data_sources[{index}].priority", min_v=0, max_v=10_000,
        integer=True,
    ))

    api_key_env_var = _validate_env_var_name(
        raw.get("api_key_env_var", ""),
        label=f"data_sources[{index}].api_key_env_var",
    )
    api_secret_env_var = _validate_env_var_name(
        raw.get("api_secret_env_var", ""),
        label=f"data_sources[{index}].api_secret_env_var",
    )

    notes_raw = raw.get("notes", "")
    if notes_raw is None:
        notes = ""
    elif isinstance(notes_raw, str):
        notes = notes_raw.strip()[:240]
    else:
        raise ValueError(
            f"data_sources[{index}].notes must be a string, got "
            f"{type(notes_raw).__name__}"
        )

    return DataSource(
        name=name_normalized,
        type=type_normalized,
        enabled=enabled_raw,
        priority=priority,
        api_key_env_var=api_key_env_var,
        api_secret_env_var=api_secret_env_var,
        notes=notes,
    )


def _validate_bool(value: Any, *, label: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        s = value.strip().lower()
        if s in ("true", "1", "yes", "on"):
            return True
        if s in ("false", "0", "no", "off"):
            return False
    raise ValueError(f"{label} must be a boolean, got {value!r}")


def _validate_signal_benchmark(value: Any) -> str:
    """Permit a single ticker (e.g. SPY) or empty string for "no benchmark"."""
    if value in (None, ""):
        return ""
    if not isinstance(value, str):
        raise ValueError(
            f"signal_benchmark must be a string, got {type(value).__name__}"
        )
    s = value.strip().upper()
    if not s:
        return ""
    if not _TICKER_RE.match(s):
        raise ValueError(f"invalid signal_benchmark {value!r}")
    return s


def _validate_signal_horizons(raw: Any) -> list[int]:
    if raw in (None, ""):
        return [1, 5, 20, 60]
    if isinstance(raw, str):
        parts = [p for p in re.split(r"[\s,;]+", raw) if p]
    elif isinstance(raw, (list, tuple)):
        parts = list(raw)
    else:
        raise ValueError(
            f"signal_horizons must be a list or string, got {type(raw).__name__}"
        )
    out: list[int] = []
    seen: set[int] = set()
    for p in parts:
        if isinstance(p, bool):
            raise ValueError("signal_horizons must be integers, not bool")
        try:
            n = int(p)
        except (TypeError, ValueError):
            raise ValueError(f"invalid signal_horizons entry {p!r}") from None
        if n <= 0 or n > 2520:  # ~10 trading years upper bound
            raise ValueError(
                f"signal_horizons entries must be between 1 and 2520; got {n}"
            )
        if n in seen:
            continue
        seen.add(n)
        out.append(n)
    if not out:
        out = [1, 5, 20, 60]
    return out


def _validate_data_sources(raw: Any) -> list[DataSource]:
    if raw in (None, ""):
        return []
    if not isinstance(raw, (list, tuple)):
        raise ValueError(
            f"data_sources must be a list, got {type(raw).__name__}"
        )
    out: list[DataSource] = []
    seen: set[str] = set()
    for i, row in enumerate(raw):
        ds = _validate_data_source(row, i)
        key = f"{ds.name}:{ds.type}"
        if key in seen:
            raise ValueError(
                f"data_sources[{i}] is a duplicate of an earlier row "
                f"({ds.name}/{ds.type})"
            )
        seen.add(key)
        out.append(ds)
    return out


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
        auto_import_reports=_validate_bool(
            payload.get("auto_import_reports", base.auto_import_reports),
            label="auto_import_reports",
        ),
        auto_export_signals=_validate_bool(
            payload.get("auto_export_signals", base.auto_export_signals),
            label="auto_export_signals",
        ),
        auto_backtest_after_import=_validate_bool(
            payload.get(
                "auto_backtest_after_import", base.auto_backtest_after_import
            ),
            label="auto_backtest_after_import",
        ),
        signal_benchmark=_validate_signal_benchmark(
            payload.get("signal_benchmark", base.signal_benchmark),
        ),
        signal_horizons=_validate_signal_horizons(
            payload.get("signal_horizons", base.signal_horizons),
        ),
        signal_tca_bps=_validate_number(
            payload.get("signal_tca_bps", base.signal_tca_bps),
            label="signal_tca_bps", min_v=0.0, max_v=10_000.0,
        ),
        data_sources=_validate_data_sources(
            payload.get("data_sources", base.data_sources),
        ),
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


# ---------------------------------------------------------------------------
# Data-provider resolution
# ---------------------------------------------------------------------------


def resolve_data_provider_order(
    settings: Settings,
    *,
    env: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Return the ordered list of data providers to try at runtime.

    When ``settings.data_sources`` is empty, returns the built-in
    Alpaca → Yahoo default. Disabled rows are kept (for UI display)
    but flagged ``enabled=False`` and pushed to the end.

    The function never reads or returns secret values. ``env`` is only
    inspected to compute ``credentials_present``; default is
    ``os.environ``.
    """
    e = env if env is not None else os.environ

    def _creds_present(key_var: str, secret_var: str, ptype: str) -> bool:
        if ptype == "alpaca":
            kv = key_var or "ALPACA_API_KEY"
            sv = secret_var or "ALPACA_SECRET_KEY"
            primary = bool(e.get(kv, "")) and bool(e.get(sv, ""))
            fallback = bool(e.get("APCA_API_KEY_ID", "")) and \
                bool(e.get("APCA_API_SECRET_KEY", ""))
            return primary or fallback
        if ptype == "yahoo":
            return True
        if not key_var:
            return False
        if secret_var:
            return bool(e.get(key_var, "")) and bool(e.get(secret_var, ""))
        return bool(e.get(key_var, ""))

    def _implemented(ptype: str) -> bool:
        return ptype in ("alpaca", "yahoo")

    rows: list[dict[str, Any]] = []

    if not settings.data_sources:
        for prio, ptype in enumerate(DEFAULT_DATA_PROVIDER_ORDER):
            kv, sv = "", ""
            env_vars = DEFAULT_PROVIDER_ENV_VARS.get(ptype, ())
            if env_vars:
                kv = env_vars[0]
                if len(env_vars) > 1:
                    sv = env_vars[1]
            rows.append({
                "name": ptype,
                "type": ptype,
                "enabled": True,
                "priority": prio,
                "api_key_env_var": kv,
                "api_secret_env_var": sv,
                "credentials_present": _creds_present(kv, sv, ptype),
                "implemented": _implemented(ptype),
                "source": "default",
            })
        return rows

    enabled_rows = [ds for ds in settings.data_sources if ds.enabled]
    disabled_rows = [ds for ds in settings.data_sources if not ds.enabled]
    enabled_rows.sort(key=lambda d: d.priority)

    for ds in (*enabled_rows, *disabled_rows):
        rows.append({
            "name": ds.name,
            "type": ds.type,
            "enabled": ds.enabled,
            "priority": ds.priority,
            "api_key_env_var": ds.api_key_env_var,
            "api_secret_env_var": ds.api_secret_env_var,
            "credentials_present": _creds_present(
                ds.api_key_env_var, ds.api_secret_env_var, ds.type
            ),
            "implemented": _implemented(ds.type),
            "source": "user",
            "notes": ds.notes,
        })
    return rows


def core_stock_apis_string(resolved: list[dict[str, Any]]) -> str:
    """Render the resolved order as the YAML ``data_vendors.core_stock_apis``
    comma-separated string (e.g. ``"alpaca,yfinance"``).

    Disabled or not-implemented rows are dropped. Alpaca is also
    dropped when its credentials are missing so the runner does not
    attempt and immediately fall back. Built-in ``yahoo`` is rendered
    as ``yfinance`` to match the upstream config name.
    """
    canon = {"yahoo": "yfinance", "alpaca": "alpaca"}
    parts: list[str] = []
    for r in resolved:
        if not r.get("enabled"):
            continue
        if not r.get("implemented"):
            continue
        if r["type"] == "alpaca" and not r.get("credentials_present"):
            continue
        token = canon.get(r["type"])
        if token and token not in parts:
            parts.append(token)
    if not parts:
        return "yfinance"
    return ",".join(parts)


def chosen_data_provider(resolved: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the first usable provider plus a fallback reason."""
    fallback_reason = ""
    for r in resolved:
        if not r.get("enabled"):
            continue
        if not r.get("implemented"):
            if not fallback_reason:
                fallback_reason = f"{r['name']} not implemented"
            continue
        if r["type"] == "alpaca" and not r.get("credentials_present"):
            if not fallback_reason:
                fallback_reason = "alpaca credentials missing"
            continue
        return {
            "used": r["type"],
            "name": r["name"],
            "fallback_reason": fallback_reason,
        }
    return {
        "used": None,
        "name": None,
        "fallback_reason": fallback_reason or "no implemented providers configured",
    }
