"""Audit-trail builder — Phase 3.

Every trade plan / report should carry a small, deterministic audit
block so a reader can answer "what code, what data, what assumptions
produced this number?" without having to dig through the run log.

The audit block contains:

  * ``code_branch``       — git branch name (best-effort; "unknown" if
                            the repo is unavailable or detached).
  * ``code_commit``       — short git SHA (best-effort).
  * ``code_dirty``        — True if there were uncommitted changes
                            when the audit was captured (best-effort).
  * ``schema_versions``   — dict of {component: schema_version} for
                            every Phase-3 schema attached to the plan.
  * ``config_hash``       — stable SHA-256 of the supplied config
                            dicts after secret-redaction. Same config
                            → same hash, regardless of dict order.
  * ``data_provider_order`` — list of provider labels in the order
                              they were attempted.
  * ``data_freshness``    — short summary {feed: timestamp_status}.
  * ``run_timestamp``     — ISO-8601 UTC when the audit was created.
  * ``key_assumptions``   — list of strings (free-form).
  * ``execution_disabled`` — *always True* in this scaffold; encodes
                             the no-orders-placed guarantee.
  * ``schema_version``    — frozen at AUDIT_SCHEMA_VERSION.

Secrets policy: any key whose name contains "key", "token", "secret",
"password", "apikey", or "auth" is redacted to "<redacted>" before
hashing or being echoed into the audit block. We never emit secrets.

Education / research only — not financial advice.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

AUDIT_SCHEMA_VERSION = "audit-trail/v1"

# Substrings that mark a config key as containing a secret. Matched
# case-insensitively. Kept conservative — a false-positive redaction
# is fine; a false negative is not.
_SECRET_SUBSTRINGS = (
    "key", "token", "secret", "password", "apikey", "auth", "credential",
)

# Redact keys whose names are filesystem-y enough to leak a private path.
# We only redact when the *value* looks like a path under $HOME.
_PATH_KEY_SUBSTRINGS = (
    "path", "csv", "file", "dir", "directory",
)


@dataclass
class AuditBlock:
    """The full audit payload."""

    schema_version: str = AUDIT_SCHEMA_VERSION
    code_branch: str = "unknown"
    code_commit: str = "unknown"
    code_dirty: bool | None = None
    schema_versions: dict[str, str] = field(default_factory=dict)
    config_hash: str = ""
    data_provider_order: list[str] = field(default_factory=list)
    data_freshness: dict[str, str] = field(default_factory=dict)
    run_timestamp: str = ""
    key_assumptions: list[str] = field(default_factory=list)
    execution_disabled: bool = True
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["schema_versions"] = dict(self.schema_versions)
        d["data_provider_order"] = list(self.data_provider_order)
        d["data_freshness"] = dict(self.data_freshness)
        d["key_assumptions"] = list(self.key_assumptions)
        d["notes"] = list(self.notes)
        return d


# ---------------------------------------------------------------------------
# Secret redaction
# ---------------------------------------------------------------------------


def _is_secret_key(key: str) -> bool:
    k = (key or "").lower()
    return any(sub in k for sub in _SECRET_SUBSTRINGS)


def _looks_like_home_path(value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    home = os.path.expanduser("~")
    if home and value.startswith(home + os.sep):
        return True
    # Common Unix prefixes that are likely user-owned.
    return bool(re.match(r"^/(home|Users)/[^/]+/", value))


def redact_secrets(obj: Any) -> Any:
    """Return a deep copy of ``obj`` with any secret-like values redacted.

    Rules:
      * dict keys whose name matches a secret substring → value
        replaced with ``"<redacted>"``.
      * dict keys whose name suggests a filesystem path AND whose
        value is a path under $HOME → value replaced with
        ``"<redacted>"``.
      * sequences (list/tuple) recursed into element-wise.
      * everything else returned as-is.
    """
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if _is_secret_key(str(k)):
                out[k] = "<redacted>"
                continue
            if any(sub in str(k).lower() for sub in _PATH_KEY_SUBSTRINGS) \
                    and _looks_like_home_path(v):
                out[k] = "<redacted>"
                continue
            out[k] = redact_secrets(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [redact_secrets(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Stable hashing (order-insensitive for dicts)
# ---------------------------------------------------------------------------


def _canonical_json(obj: Any) -> str:
    """Return a JSON serialization that's stable across dict orderings."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(*configs: dict[str, Any] | None) -> str:
    """SHA-256 of the (redacted) config dicts in order.

    Order across calls matters (you can mark which knob bag is which),
    but key ordering inside each dict does not — we sort keys before
    hashing.

    Returns the full 64-char hex digest. ``""`` configs are skipped.
    """
    payload: list[Any] = []
    for c in configs:
        if c is None:
            payload.append(None)
            continue
        payload.append(redact_secrets(c))
    h = hashlib.sha256(_canonical_json(payload).encode("utf-8"))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Git introspection (best-effort; never crashes on errors)
# ---------------------------------------------------------------------------


def _run_git(args: list[str], *, cwd: Path | None = None) -> str | None:
    try:
        out = subprocess.check_output(
            ["git"] + args, cwd=str(cwd) if cwd else None,
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
    except (subprocess.CalledProcessError, FileNotFoundError,
            subprocess.TimeoutExpired, OSError):
        return None
    return out.decode("utf-8", "replace").strip() or None


def git_info(repo_root: Path | None = None) -> dict[str, Any]:
    """Best-effort branch / commit / dirty flag.

    Returns ``{"branch": "...", "commit": "...", "dirty": bool}`` with
    "unknown" string fields when git is unavailable. Never raises.
    """
    cwd = repo_root or _detect_repo_root()
    branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=cwd) or "unknown"
    commit = _run_git(["rev-parse", "--short", "HEAD"], cwd=cwd) or "unknown"
    status = _run_git(["status", "--porcelain"], cwd=cwd)
    dirty: bool | None
    if status is None:
        dirty = None
    else:
        dirty = bool(status.strip())
    return {"branch": branch, "commit": commit, "dirty": dirty}


def _detect_repo_root() -> Path | None:
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / ".git").exists():
            return parent
    return None


# ---------------------------------------------------------------------------
# Public: build_audit_block
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_audit_block(
    *,
    configs: dict[str, dict[str, Any] | None] | None = None,
    schema_versions: dict[str, str] | None = None,
    data_provider_order: list[str] | None = None,
    provenance: dict[str, dict[str, Any]] | None = None,
    key_assumptions: list[str] | None = None,
    notes: list[str] | None = None,
    repo_root: Path | None = None,
    execution_disabled: bool = True,
) -> AuditBlock:
    """Construct an :class:`AuditBlock` from whatever is in scope.

    All inputs are optional — missing inputs degrade gracefully.

    Parameters
    ----------
    configs:
        Dict of {label: config_dict} hashed (in label-sorted order)
        into ``config_hash``. Secrets are redacted before hashing.
    schema_versions:
        Dict of {component: schema_version}. Echoed verbatim.
    data_provider_order:
        Ordered list of provider labels (e.g. ``["alpaca", "yfinance"]``).
    provenance:
        Dict shaped like the trade-plan ``data_provenance`` — we only
        extract a {feed: timestamp_status} summary.
    key_assumptions / notes:
        Free-form strings.
    """
    info = git_info(repo_root=repo_root)
    cfg_hash = config_hash(*(
        configs[k] for k in sorted(configs.keys())
    )) if configs else ""

    freshness: dict[str, str] = {}
    for feed, p in (provenance or {}).items():
        if not isinstance(p, dict):
            continue
        ts = p.get("timestamp_status") or p.get("status") or "unknown"
        freshness[str(feed)] = str(ts)

    return AuditBlock(
        code_branch=str(info.get("branch") or "unknown"),
        code_commit=str(info.get("commit") or "unknown"),
        code_dirty=info.get("dirty"),
        schema_versions=dict(schema_versions or {}),
        config_hash=cfg_hash,
        data_provider_order=list(data_provider_order or []),
        data_freshness=freshness,
        run_timestamp=_now_iso(),
        key_assumptions=list(key_assumptions or []),
        execution_disabled=bool(execution_disabled),
        notes=list(notes or []),
    )


__all__ = [
    "AUDIT_SCHEMA_VERSION",
    "AuditBlock",
    "redact_secrets",
    "config_hash",
    "git_info",
    "build_audit_block",
]
