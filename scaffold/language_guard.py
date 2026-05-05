"""English-only language guard for TradingAgents reports.

When the configured LLM (notably local Ollama / Qwen variants) emits Chinese
characters even though ``output_language=English``, downstream Markdown / JSON
reports become unreadable for English-speaking users. This module:

  1. Detects CJK Han characters (the practical proxy for "Chinese") in a
     string, list, or arbitrarily nested dict / JSON-like payload.
  2. Sanitizes content according to a configurable policy
     (``warn``, ``flag``, ``translate``, ``fail``, or ``off``).
  3. Optionally translates Chinese passages back to English using the same
     local Ollama HTTP endpoint the scaffold already targets — no extra
     dependency or API key required. Translation is best-effort and
     preserves Markdown structure on a best-effort basis; if it fails the
     guard falls back to ``flag`` mode so the user still gets a readable
     warning rather than silent corruption.

Design constraints:

  * Stdlib-only. ``urllib`` for HTTP, ``re`` for detection.
  * No secrets are ever printed. The translator only sees the offending
    passage and a fixed system prompt.
  * Never raises in default mode — a guard failure must not tank an
    otherwise-successful run. ``fail`` mode is the explicit opt-in.

Education / research only — not financial advice.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib import error as urllib_error
from urllib import request as urllib_request

# Centralized default-model resolution (env-overridable). See
# scaffold/_defaults.py.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _defaults import default_ollama_model  # noqa: E402

logger = logging.getLogger(__name__)

# Han ideographs. We deliberately exclude Hiragana / Katakana / Hangul —
# the upstream tooling does not produce Japanese or Korean by accident,
# and we do not want false positives on Korean / Japanese tickers if a
# user supplies them. CJK Unified Ideographs is the relevant block.
#   U+3400–U+4DBF   CJK Unified Ideographs Extension A
#   U+4E00–U+9FFF   CJK Unified Ideographs
#   U+20000–U+2A6DF CJK Unified Ideographs Extension B
#   U+F900–U+FAFF   CJK Compatibility Ideographs
# Plus the small set of CJK punctuation that frequently leaks alongside
# Chinese prose (full-width comma, full-width colon, etc.). We treat them
# as evidence of Chinese output but only when accompanied by a Han char.
_HAN_RE = re.compile(
    r"[㐀-䶿一-鿿豈-﫿\U00020000-\U0002A6DF]"
)
_CJK_PUNCT_RE = re.compile(r"[　-〿＀-￯]")

ALLOWED_MODES = ("off", "warn", "flag", "translate", "fail")
DEFAULT_MODE = "warn"


def cjk_char_count(text: str) -> int:
    """Return the number of Han ideograph characters in ``text``."""
    if not text:
        return 0
    return len(_HAN_RE.findall(text))


def contains_chinese(text: Any) -> bool:
    """Return True if ``text`` is a string with at least one Han character."""
    if not isinstance(text, str):
        return False
    return _HAN_RE.search(text) is not None


def chinese_passages(text: str, *, min_run: int = 1) -> list[str]:
    """Extract contiguous runs that contain Chinese characters.

    Splits the text on blank lines (paragraph boundaries) and returns
    every paragraph that contains at least ``min_run`` Han characters.
    The split keeps the guard's translation prompt focused — translating
    paragraph-at-a-time produces dramatically better English than the
    full-document approach when the LLM is a small local model.
    """
    if not text:
        return []
    paragraphs = re.split(r"\n\s*\n", text)
    out: list[str] = []
    for para in paragraphs:
        if cjk_char_count(para) >= min_run:
            out.append(para)
    return out


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class GuardConfig:
    """Configuration for :func:`apply_guard`.

    ``mode`` selects the high-level behaviour:

      * ``off``        — disable the guard. Reports pass through unchanged.
      * ``warn``       — log a warning, append a clearly-labelled warning
                         block at the bottom of the affected text, but
                         leave the original Chinese in place. Default.
      * ``flag``       — same as ``warn`` but does not log. Used when the
                         caller wants to stay silent on stderr (e.g. the
                         web UI which captures stderr into a job log).
      * ``translate``  — attempt translation via Ollama. On any failure
                         (no Ollama, network error, empty response) the
                         guard degrades to ``flag`` mode so the user
                         always gets a readable result.
      * ``fail``       — raise :class:`LanguageGuardError`. Reserved for
                         CI / strict offline checks.

    ``ollama_url`` and ``ollama_model`` only matter when ``mode`` is
    ``translate``. Defaults match the scaffold's Ollama defaults so the
    common case (``run_one_go.py single ...`` with the local Qwen model)
    just works without extra wiring.
    """

    mode: str = DEFAULT_MODE
    ollama_url: str = "http://127.0.0.1:11434/v1"
    ollama_model: str = field(default_factory=default_ollama_model)
    request_timeout: float = 30.0
    # Hard cap on translator input length per call — protects the local
    # model from a runaway prompt. Anything larger gets truncated with a
    # clear note in the translated text.
    max_chars_per_call: int = 6000
    # Only flag a string as containing Chinese when it has at least this
    # many Han characters. ``1`` is the safe default; raise it to e.g.
    # ``5`` to ignore stray single characters in ticker disclaimers.
    detection_threshold: int = 1

    def __post_init__(self) -> None:
        m = (self.mode or "").strip().lower()
        if m not in ALLOWED_MODES:
            raise ValueError(
                f"language_guard mode must be one of {ALLOWED_MODES}, got {self.mode!r}"
            )
        self.mode = m

    @classmethod
    def from_env_and_yaml(cls, yaml_block: dict | None = None) -> "GuardConfig":
        """Build a :class:`GuardConfig` from a YAML block + env overrides.

        Precedence (highest first): explicit YAML values, then env vars,
        then class defaults. The env hooks let the web UI / CI pin a
        mode without rewriting any YAML.
        """
        block = dict(yaml_block or {})
        env_mode = os.environ.get("TRADINGAGENTS_LANGUAGE_GUARD")
        if env_mode and "mode" not in block:
            block["mode"] = env_mode
        env_model = os.environ.get("TRADINGAGENTS_LANGUAGE_GUARD_MODEL")
        if env_model and "ollama_model" not in block:
            block["ollama_model"] = env_model
        env_url = os.environ.get("TRADINGAGENTS_LANGUAGE_GUARD_URL")
        if env_url and "ollama_url" not in block:
            block["ollama_url"] = env_url
        valid = {f for f in cls.__dataclass_fields__}
        block = {k: v for k, v in block.items() if k in valid}
        return cls(**block)


class LanguageGuardError(RuntimeError):
    """Raised in ``fail`` mode when Chinese is detected in a report."""


# ---------------------------------------------------------------------------
# Translation backend (Ollama)
# ---------------------------------------------------------------------------


_TRANSLATE_SYSTEM_PROMPT = (
    "You are a precise translator. Translate the user's text from Chinese "
    "to English. Preserve all Markdown structure, headings, bullet lists, "
    "tables, code fences, and inline code spans EXACTLY. Do not add "
    "commentary, prefaces, or 'here is the translation' wrappers. If a "
    "passage is already English, return it unchanged. Output English only."
)


def translate_with_ollama(
    text: str,
    *,
    url: str,
    model: str,
    timeout: float = 30.0,
) -> str:
    """Translate ``text`` to English via the Ollama OpenAI-compatible API.

    Raises ``urllib.error.URLError`` on network failure so the caller can
    fall back to ``flag`` mode. The function never reads or prints any
    environment variables — only the configured URL and model name.
    """
    base = url.rstrip("/")
    if base.endswith("/v1"):
        endpoint = f"{base}/chat/completions"
    else:
        endpoint = f"{base}/v1/chat/completions"

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": _TRANSLATE_SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        "temperature": 0.0,
        "stream": False,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib_request.Request(
        endpoint,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib_request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 — local loopback
        raw = resp.read()
    data = json.loads(raw.decode("utf-8"))
    choices = data.get("choices") or []
    if not choices:
        raise ValueError("ollama response had no choices")
    msg = choices[0].get("message") or {}
    content = msg.get("content") or ""
    if not content.strip():
        raise ValueError("ollama returned empty translation")
    return content


# ---------------------------------------------------------------------------
# Guard application
# ---------------------------------------------------------------------------


WARNING_BANNER = (
    "\n\n> ⚠️ **Language guard warning** — Chinese (CJK) text was detected "
    "in this section but could not be translated to English automatically. "
    "Re-run with `--language-guard translate` (Ollama running locally) or "
    "switch to a non-Chinese-defaulting model.\n"
)


def _wrap_translation_block(original: str, translated: str) -> str:
    """Format a translated paragraph alongside the original, clearly labelled."""
    return (
        f"{translated.rstrip()}\n\n"
        f"<!-- language-guard: translated-from-chinese -->\n"
    )


def _append_warning_block(text: str, sections: list[str]) -> str:
    """Append a single warning block listing affected sections."""
    if not sections:
        return text + WARNING_BANNER
    bullets = "\n".join(f"> - {s}" for s in sections)
    return (
        f"{text}\n\n"
        f"> ⚠️ **Language guard warning** — Chinese (CJK) text remains in "
        f"the following sections (translation unavailable):\n"
        f"{bullets}\n"
    )


def _translator(
    cfg: GuardConfig,
) -> Callable[[str], str] | None:
    """Build a translator callable bound to the configured Ollama instance.

    Returns ``None`` if translation is disabled. The callable raises on
    any failure so the caller can degrade gracefully.
    """
    if cfg.mode != "translate":
        return None

    def _call(passage: str) -> str:
        if len(passage) > cfg.max_chars_per_call:
            head = passage[: cfg.max_chars_per_call]
            tail_note = (
                "\n\n[language-guard: input truncated to "
                f"{cfg.max_chars_per_call} characters]"
            )
            return translate_with_ollama(
                head,
                url=cfg.ollama_url,
                model=cfg.ollama_model,
                timeout=cfg.request_timeout,
            ) + tail_note
        return translate_with_ollama(
            passage,
            url=cfg.ollama_url,
            model=cfg.ollama_model,
            timeout=cfg.request_timeout,
        )

    return _call


def sanitize_text(
    text: str,
    cfg: GuardConfig,
    *,
    section_label: str = "text",
    translator: Callable[[str], str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Sanitize a single string. Returns ``(new_text, report)``.

    ``report`` describes what happened: ``{"chinese_detected": bool,
    "han_chars": int, "action": "...", "translated": bool, "error": ...}``.
    """
    report: dict[str, Any] = {
        "section": section_label,
        "chinese_detected": False,
        "han_chars": 0,
        "action": "noop",
        "translated": False,
    }
    if not isinstance(text, str) or not text:
        return text, report
    han = cjk_char_count(text)
    if han < cfg.detection_threshold:
        return text, report
    report["chinese_detected"] = True
    report["han_chars"] = han

    if cfg.mode == "off":
        report["action"] = "off"
        return text, report
    if cfg.mode == "fail":
        report["action"] = "fail"
        raise LanguageGuardError(
            f"Chinese (CJK) text detected in section {section_label!r} "
            f"({han} Han characters). Re-run with --language-guard "
            f"warn|translate to handle non-English output."
        )

    if cfg.mode == "translate" and translator is not None:
        passages = chinese_passages(text, min_run=cfg.detection_threshold)
        if not passages:
            return text, report
        new_text = text
        translated_any = False
        first_error: str | None = None
        for passage in passages:
            try:
                translated = translator(passage)
            except (urllib_error.URLError, OSError, ValueError, TimeoutError) as exc:
                first_error = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "language_guard: translation failed for %s — %s",
                    section_label, first_error,
                )
                break
            replacement = _wrap_translation_block(passage, translated)
            # Replace only the first occurrence to avoid clobbering when
            # the same passage appears more than once verbatim.
            new_text = new_text.replace(passage, replacement, 1)
            translated_any = True
        if translated_any and first_error is None:
            report["action"] = "translated"
            report["translated"] = True
            return new_text, report
        # Translation failed (partially or fully) — fall through to flag.
        report["error"] = first_error
        if translated_any:
            text = new_text  # keep partial translations

    if cfg.mode == "warn":
        logger.warning(
            "language_guard: Chinese detected in %s (%d Han characters)",
            section_label, han,
        )
    report["action"] = "flag"
    return _append_warning_block(text, [section_label]), report


def sanitize_reports(
    reports: dict[str, Any],
    cfg: GuardConfig,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Sanitize a ``reports`` dict in-place style.

    Returns ``(new_reports, report_list)`` where ``new_reports`` is a copy
    with sanitized strings and ``report_list`` is a per-section diagnostic
    list. Non-string values are walked recursively (dicts, lists) so JSON
    sidecar payloads are covered too.
    """
    translator = _translator(cfg)
    out: dict[str, Any] = {}
    diagnostics: list[dict[str, Any]] = []
    for key, value in reports.items():
        new_val, diags = _walk(value, cfg, label=str(key), translator=translator)
        out[key] = new_val
        diagnostics.extend(diags)
    return out, diagnostics


def _walk(
    value: Any,
    cfg: GuardConfig,
    *,
    label: str,
    translator: Callable[[str], str] | None,
) -> tuple[Any, list[dict[str, Any]]]:
    """Recurse over ``value`` and sanitize every string we encounter."""
    if isinstance(value, str):
        new, rep = sanitize_text(
            value, cfg, section_label=label, translator=translator
        )
        return new, ([rep] if rep["chinese_detected"] else [])
    if isinstance(value, list):
        out_list: list[Any] = []
        diags: list[dict[str, Any]] = []
        for i, item in enumerate(value):
            ni, ds = _walk(item, cfg, label=f"{label}[{i}]", translator=translator)
            out_list.append(ni)
            diags.extend(ds)
        return out_list, diags
    if isinstance(value, dict):
        out_dict: dict[str, Any] = {}
        diags = []
        for k, v in value.items():
            nv, ds = _walk(
                v, cfg, label=f"{label}.{k}", translator=translator
            )
            out_dict[str(k)] = nv
            diags.extend(ds)
        return out_dict, diags
    return value, []


def apply_guard(
    payload: Any,
    cfg: GuardConfig | None = None,
    *,
    label: str = "report",
) -> tuple[Any, list[dict[str, Any]]]:
    """Apply the guard to an arbitrary payload (string / list / dict).

    This is the single entry point report writers should call. It is a
    no-op when ``cfg.mode == "off"`` or no Chinese is found, so it is
    cheap to call defensively before every write.
    """
    cfg = cfg or GuardConfig()
    if cfg.mode == "off":
        return payload, []
    translator = _translator(cfg)
    return _walk(payload, cfg, label=label, translator=translator)


# ---------------------------------------------------------------------------
# Prompt-side helpers
# ---------------------------------------------------------------------------


LANGUAGE_POLICY_INSTRUCTION = (
    "LANGUAGE POLICY: All analysis, headings, recommendations, reasoning, "
    "and final proposals MUST be written in English only. Do not include "
    "any Chinese, Japanese, Korean, or other non-English text in the "
    "report. If you would like to cite a non-English source, translate "
    "the relevant passage to English in-line and keep only the English "
    "translation in the final output."
)


def english_only_suffix(language: str | None) -> str:
    """Return a prompt suffix enforcing English-only output.

    Returns the language policy instruction whenever ``language`` is
    English (the default we want to enforce). If the user explicitly asks
    for a different ``output_language`` we return an empty string so the
    upstream multi-lingual support keeps working.
    """
    lang = (language or "English").strip().lower()
    if lang != "english":
        return ""
    return "\n\n" + LANGUAGE_POLICY_INSTRUCTION
