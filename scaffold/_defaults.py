"""Centralized scaffold defaults that callers (CLI, web UI, preflight,
language guard, run.py) import instead of hard-coding strings.

Currently exposes:

- :func:`default_ollama_model` — the default Ollama model name the
  scaffold falls back to when the user does not pass ``--deep-model`` /
  ``--quick-model`` and no YAML override is present. Resolution order:

      1. ``$TRADINGAGENTS_DEFAULT_MODEL`` (if non-empty after strip)
      2. :data:`FALLBACK_OLLAMA_MODEL` (``qwen2.5:14b``)

- :func:`default_retirement_preset` — the curated retirement-fund
  ticker list. Resolution order:

      1. ``$TRADINGAGENTS_RETIREMENT_PRESET`` (comma- or whitespace-
         separated list of tickers — uppercased, deduped)
      2. :data:`FALLBACK_RETIREMENT_PRESET` (broad-market US/intl ETFs +
         bond ETF)

Both helpers re-read the environment on every call so tests / long-
running processes see env changes without restart.
"""

from __future__ import annotations

import os
import re

FALLBACK_OLLAMA_MODEL = "qwen2.5:14b"
FALLBACK_RETIREMENT_PRESET = (
    "VTI", "VXUS", "BND", "VOO", "QQQ", "SCHD", "VNQ",
)

_TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,11}$")


def default_ollama_model() -> str:
    """Return the default Ollama model name.

    Precedence: ``$TRADINGAGENTS_DEFAULT_MODEL`` > built-in fallback.
    Empty / whitespace-only env values are ignored so an accidentally
    blank export does not produce a useless model name.
    """
    raw = os.environ.get("TRADINGAGENTS_DEFAULT_MODEL", "")
    if raw and raw.strip():
        return raw.strip()
    return FALLBACK_OLLAMA_MODEL


def default_retirement_preset() -> list[str]:
    """Return the curated retirement-fund ticker preset as a fresh list.

    Override with ``$TRADINGAGENTS_RETIREMENT_PRESET`` (comma- or
    whitespace-separated). Invalid-looking tickers are silently dropped
    so a typo does not break ``run_one_go.py retirement``.
    """
    raw = os.environ.get("TRADINGAGENTS_RETIREMENT_PRESET", "")
    if raw and raw.strip():
        parts = [p.strip().upper() for p in re.split(r"[\s,]+", raw) if p.strip()]
        seen: set[str] = set()
        out: list[str] = []
        for p in parts:
            if p in seen or not _TICKER_RE.match(p):
                continue
            seen.add(p)
            out.append(p)
        if out:
            return out
    return list(FALLBACK_RETIREMENT_PRESET)
