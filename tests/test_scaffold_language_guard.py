"""Tests for scaffold/language_guard.py.

Cover:
  * CJK detection (positive + negative).
  * Markdown sanitization in ``warn``/``flag`` modes.
  * Recursive sanitization of nested dicts / lists (JSON sidecar).
  * ``fail`` mode raises a clear exception.
  * ``translate`` mode hits a mocked Ollama endpoint and falls back to
    a flag block when the endpoint is unreachable.
  * English-only payloads pass through unchanged in every mode.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = REPO_ROOT / "scaffold"
sys.path.insert(0, str(SCAFFOLD))

import language_guard  # noqa: E402  — sys.path tweak above


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def test_contains_chinese_positive():
    assert language_guard.contains_chinese("买入信号 Buy signal")
    assert language_guard.contains_chinese("公司基本面分析")
    # CJK Extension A
    assert language_guard.contains_chinese("This includes 㐀")


def test_contains_chinese_negative():
    assert not language_guard.contains_chinese("Plain English text only")
    assert not language_guard.contains_chinese("Numbers 12345 and punctuation!")
    assert not language_guard.contains_chinese("")
    # Non-string values must not raise
    assert not language_guard.contains_chinese(None)
    assert not language_guard.contains_chinese(42)


def test_cjk_char_count():
    assert language_guard.cjk_char_count("买入信号") == 4
    assert language_guard.cjk_char_count("Buy signal") == 0
    assert language_guard.cjk_char_count("") == 0


def test_chinese_passages_splits_on_blank_lines():
    text = "First paragraph in English.\n\n买入信号\n\nFinal English line."
    passages = language_guard.chinese_passages(text)
    assert passages == ["买入信号"]


# ---------------------------------------------------------------------------
# GuardConfig
# ---------------------------------------------------------------------------


def test_guard_config_rejects_unknown_mode():
    with pytest.raises(ValueError):
        language_guard.GuardConfig(mode="banana")


def test_guard_config_normalizes_case():
    cfg = language_guard.GuardConfig(mode="WARN")
    assert cfg.mode == "warn"


def test_from_env_and_yaml_picks_up_env(monkeypatch):
    monkeypatch.setenv("TRADINGAGENTS_LANGUAGE_GUARD", "translate")
    cfg = language_guard.GuardConfig.from_env_and_yaml({})
    assert cfg.mode == "translate"


def test_from_env_and_yaml_yaml_wins(monkeypatch):
    monkeypatch.setenv("TRADINGAGENTS_LANGUAGE_GUARD", "translate")
    cfg = language_guard.GuardConfig.from_env_and_yaml({"mode": "fail"})
    assert cfg.mode == "fail"


# ---------------------------------------------------------------------------
# Sanitization — text
# ---------------------------------------------------------------------------


def test_sanitize_text_warn_appends_warning_block():
    cfg = language_guard.GuardConfig(mode="warn")
    text = "## Header\n\n这是中文段落。\n\nEnglish trailer."
    out, report = language_guard.sanitize_text(
        text, cfg, section_label="market_report"
    )
    assert "Language guard warning" in out
    # Original Chinese is preserved (warn never deletes content)
    assert "这是中文段落" in out
    assert report["chinese_detected"] is True
    assert report["han_chars"] >= 1
    assert report["action"] == "flag"


def test_sanitize_text_flag_silent_but_marks_block():
    cfg = language_guard.GuardConfig(mode="flag")
    out, _ = language_guard.sanitize_text("买入", cfg, section_label="x")
    assert "Language guard warning" in out


def test_sanitize_text_off_passes_through_untouched():
    cfg = language_guard.GuardConfig(mode="off")
    text = "买入信号"
    out, report = language_guard.sanitize_text(text, cfg, section_label="x")
    assert out == text
    # Off mode reports nothing (no detection performed)
    assert report["action"] == "off" or report["chinese_detected"] is False


def test_sanitize_text_fail_raises():
    cfg = language_guard.GuardConfig(mode="fail")
    with pytest.raises(language_guard.LanguageGuardError):
        language_guard.sanitize_text("买入信号", cfg, section_label="x")


def test_sanitize_text_english_only_unchanged():
    for mode in ("off", "warn", "flag", "fail"):
        cfg = language_guard.GuardConfig(mode=mode)
        out, report = language_guard.sanitize_text(
            "All English here.", cfg, section_label="x"
        )
        assert out == "All English here."
        assert report["chinese_detected"] is False


# ---------------------------------------------------------------------------
# Sanitization — recursive (JSON-shaped payloads)
# ---------------------------------------------------------------------------


def test_sanitize_reports_walks_nested_dicts_and_lists():
    cfg = language_guard.GuardConfig(mode="warn")
    payload = {
        "ticker": "NVDA",
        "reports": {
            "market_report": "Strong momentum. 强劲势头。",
            "news_items": ["Fed holds rates", "央行维持利率"],
        },
        "decision": {"format": "text", "decision": "BUY 买入"},
        "score": 7.5,
        "tags": ["technology", "ai"],
    }
    out, diag = language_guard.sanitize_reports(payload, cfg)
    # Untouched scalar fields preserved
    assert out["ticker"] == "NVDA"
    assert out["score"] == 7.5
    assert out["tags"] == ["technology", "ai"]
    # Affected sections each carry a warning block
    assert "Language guard warning" in out["reports"]["market_report"]
    assert any("Language guard warning" in s for s in out["reports"]["news_items"])
    assert "Language guard warning" in out["decision"]["decision"]
    # Diagnostics reflect each detected section
    sections = {d["section"] for d in diag}
    assert "reports.market_report" in sections
    assert "decision.decision" in sections


def test_sanitize_reports_english_payload_no_warnings():
    cfg = language_guard.GuardConfig(mode="warn")
    payload = {
        "reports": {"market_report": "All English."},
        "decision": {"decision": "HOLD"},
    }
    out, diag = language_guard.sanitize_reports(payload, cfg)
    assert "Language guard warning" not in out["reports"]["market_report"]
    assert diag == []


def test_apply_guard_off_returns_payload_unchanged():
    cfg = language_guard.GuardConfig(mode="off")
    payload = {"reports": {"market_report": "买入信号"}}
    out, diag = language_guard.apply_guard(payload, cfg)
    assert out == payload
    assert diag == []


# ---------------------------------------------------------------------------
# Translation (mocked)
# ---------------------------------------------------------------------------


def test_translate_mode_replaces_chinese_with_mocked_translation():
    cfg = language_guard.GuardConfig(mode="translate")
    text = "Header.\n\n买入信号强烈\n\nTrailer."

    def fake_translate(passage, **_):
        assert language_guard.contains_chinese(passage)
        return "Strong buy signal"

    with patch.object(language_guard, "translate_with_ollama", side_effect=fake_translate):
        out, report = language_guard.sanitize_text(
            text, cfg, section_label="market_report",
            translator=lambda p: fake_translate(p),
        )
    assert "Strong buy signal" in out
    assert "买入信号强烈" not in out
    assert report["translated"] is True
    assert report["action"] == "translated"


def test_translate_mode_falls_back_to_flag_when_ollama_unreachable():
    cfg = language_guard.GuardConfig(mode="translate")
    text = "买入信号"

    def boom(_passage):
        raise OSError("Connection refused")

    out, report = language_guard.sanitize_text(
        text, cfg, section_label="market_report", translator=boom
    )
    # Falls through to the warning block path so the user still gets a
    # readable result instead of silent corruption.
    assert "Language guard warning" in out
    assert report["chinese_detected"] is True
    assert report["action"] == "flag"
    assert "OSError" in (report.get("error") or "")


def test_apply_guard_translate_mode_with_mocked_ollama():
    cfg = language_guard.GuardConfig(mode="translate")
    payload = {"reports": {"market_report": "中文段落"}}

    def fake_translate(text, *, url, model, timeout):
        return "English paragraph"

    with patch.object(language_guard, "translate_with_ollama", side_effect=fake_translate):
        out, diag = language_guard.apply_guard(payload, cfg, label="payload")
    assert "English paragraph" in out["reports"]["market_report"]
    assert any(d["translated"] for d in diag)


# ---------------------------------------------------------------------------
# JSON round-trip integrity
# ---------------------------------------------------------------------------


def test_sanitized_payload_is_json_serializable():
    cfg = language_guard.GuardConfig(mode="warn")
    payload = {"reports": {"x": "中文"}, "n": 1, "f": 1.5, "ok": True}
    out, _ = language_guard.apply_guard(payload, cfg)
    # Must serialize without raising
    s = json.dumps(out, ensure_ascii=False)
    assert "Language guard warning" in s
    assert "中文" in s  # warn keeps the original text
