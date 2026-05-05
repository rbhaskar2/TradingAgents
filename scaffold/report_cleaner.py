"""Report post-processing / cleaning layer for TradingAgents output.

Generated agent reports often suffer from issues that hurt readability for
end users:

  * Raw internal headings (``judge_decision``, ``history``, ``messages``,
    ``count``, etc.) leaking into user-facing Markdown.
  * Repeated debate internals — the same paragraph reproduced under
    multiple sub-keys.
  * Duplicate H2/H3 sections caused by the LangGraph emitting the same
    content into two different keys.
  * The actionable decision (BUY / SELL / HOLD) being buried thousands of
    words deep instead of being visible in the first screen.
  * Internal disagreement: a HOLD decision that contradicts a "Buy"
    recommendation in the body, with no acknowledgement.
  * Loose Markdown tables that did not survive LLM rendering.

This module applies a deterministic post-processing pass to a Markdown
report (and to the structured ``reports`` payload feeding it) to fix the
above without touching agent logic. It runs after the language guard
(if enabled) and before the Markdown is written to disk.

Public surface (intentionally small):

    clean_report(md, *, payload=None, decision=None, ...) -> CleanResult

Education / research only — not financial advice.

Design constraints:

  * Stdlib-only (``re``, ``dataclasses``).
  * Pure: ``clean_report`` does not read or write any files.
  * Defensive: any unexpected shape returns the input unchanged.
  * Never raises in normal operation — a cleaning failure must not
    tank an otherwise-successful run.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

# Disclaimer banner reused on the decision summary card. Kept short
# enough to fit cleanly above the fold.
RESEARCH_DISCLAIMER = (
    "Education / research only. Not financial advice. Do not trade on this."
)

# Headings or section keys that are debug / internal noise. Anything
# matching this set (case-insensitive) is removed from the rendered
# Markdown. These are the keys that frequently leak from LangGraph
# state into user-facing reports.
INTERNAL_SECTION_TITLES = frozenset({
    "history",
    "judge_decision",
    "current_response",
    "count",
    "messages",
    "raw_messages",
    "tool_calls",
    "tool_use",
    "intermediate_steps",
    "agent_scratchpad",
    "scratchpad",
    "investment_debate_state",
    "risk_debate_state",
    "bull_history",
    "bear_history",
    "risky_history",
    "safe_history",
    "neutral_history",
})

# Map heading keywords → canonical title. Used both for de-duplication
# and to recognise a heading as one we know about.
_CANONICAL_HEADINGS: dict[str, str] = {
    "market analyst": "Market analyst report",
    "social sentiment": "Social sentiment report",
    "news report": "News report",
    "fundamentals report": "Fundamentals report",
    "research manager": "Research manager — investment plan",
    "trader": "Trader — investment plan",
    "risk judge": "Risk judge — final trade decision",
    "trade plan": "Trade Plan",
    "decision": "Decision (processed signal)",
}

# Common bullish / bearish trigger keywords. We keep these short and
# conservative — false positives are worse than false negatives. The
# strings are lowercased before matching.
_BULLISH_KEYWORDS = (
    " buy ",
    "strong buy",
    "long opportunity",
    "bullish",
    "upside",
    "outperform",
    "accumulate",
    "overweight",
)
_BEARISH_KEYWORDS = (
    " sell ",
    "strong sell",
    "short opportunity",
    "bearish",
    "downside",
    "underperform",
    "reduce",
    "underweight",
    "avoid",
)
_HOLD_KEYWORDS = (
    " hold ",
    "neutral",
    "watchlist",
    "do not trade",
)

# Rough heuristic: if the decision text starts with one of these words,
# we treat that as the dominant signal regardless of body content.
_SIGNAL_WORDS = ("buy", "sell", "hold", "strong buy", "strong sell")


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass
class CleanResult:
    """Return value from :func:`clean_report`.

    Attributes:
        markdown: the cleaned Markdown body.
        diagnostics: list of human-readable strings describing what the
            cleaner did. Always present, may be empty. Useful for tests
            and for surfacing cleaner activity in run logs.
        summary: the structured decision summary the cleaner generated
            (also embedded as Markdown in ``markdown``). May be empty if
            we couldn't extract anything meaningful.
        provenance: metadata documenting that the cleaner is a
            *presentation* layer only — the canonical structured payload
            (run.py JSON, trading_decision JSON, options-analyzer JSON)
            remains the source of truth. The cleaned Markdown is for
            human consumption and MUST NOT be parsed by downstream
            tooling as if it were structured data.
    """

    markdown: str
    diagnostics: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)


# Provenance banner injected into the cleaned Markdown (immediately
# below the title) so a human reader can see at a glance that the
# cleaner ran and that the JSON sidecars remain the authoritative
# source of truth.
PROVENANCE_BANNER = (
    "<!-- report_cleaner: presentation layer only. Canonical truth lives "
    "in the JSON sidecars (run.py final_state, trading_decision plan, "
    "options_analyzer payload). Do not parse this Markdown as structured "
    "data. -->"
)


# ---------------------------------------------------------------------------
# Heading helpers
# ---------------------------------------------------------------------------


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*$")


def _heading_level(line: str) -> int:
    m = _HEADING_RE.match(line)
    if not m:
        return 0
    return len(m.group(1))


def _heading_text(line: str) -> str:
    m = _HEADING_RE.match(line)
    if not m:
        return ""
    return m.group(2).strip()


def _is_internal_heading(text: str) -> bool:
    """True if ``text`` is one of the internal/debug headings we hide."""
    norm = re.sub(r"[^a-z0-9_]+", "_", text.lower()).strip("_")
    if not norm:
        return False
    if norm in INTERNAL_SECTION_TITLES:
        return True
    # Some headings come through as "Judge Decision" with spaces or
    # camel case — the substitution above handles those.
    return False


def _norm_heading_for_dedupe(text: str) -> str:
    """Loose normalization for de-duplicating headings that carry the
    same meaning but slightly different wording."""
    s = text.lower().strip()
    s = re.sub(r"\s+", " ", s)
    # Strip trailing punctuation (": ", ".", "—", etc.)
    s = re.sub(r"[\s\-—:.,]+$", "", s)
    for keyword, canonical in _CANONICAL_HEADINGS.items():
        if keyword in s:
            return canonical.lower()
    return s


# ---------------------------------------------------------------------------
# Internal section removal
# ---------------------------------------------------------------------------


def strip_internal_sections(markdown: str) -> tuple[str, list[str]]:
    """Remove sections whose heading is an internal/debug key.

    A section is from its heading line until the next heading at the
    same or shallower level.

    Returns ``(cleaned_md, removed_titles)``.
    """
    lines = markdown.splitlines()
    out: list[str] = []
    removed: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        level = _heading_level(line)
        if level and _is_internal_heading(_heading_text(line)):
            removed.append(_heading_text(line))
            # Skip until next heading at level <= current
            i += 1
            while i < len(lines):
                nlvl = _heading_level(lines[i])
                if nlvl and nlvl <= level:
                    break
                i += 1
            continue
        out.append(line)
        i += 1
    cleaned = "\n".join(out)
    # Collapse 3+ blank lines that the removal may have introduced.
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned, removed


# ---------------------------------------------------------------------------
# Heading / section deduplication
# ---------------------------------------------------------------------------


def deduplicate_sections(markdown: str) -> tuple[str, list[str]]:
    """De-duplicate adjacent identical-or-near-identical sections.

    Strategy:
      * Walk the document, slicing it into (heading, body) sections.
      * If two sections share the same normalized heading, keep the
        first one (which is usually the cleaner, summary version) and
        drop subsequent ones unless the later body is materially longer
        (heuristic: ``> 1.5x`` chars), in which case we replace the
        first occurrence with the longer text.
      * Also de-duplicates exact-duplicate paragraphs that appear back
        to back within the same section (a common LangGraph artefact).

    Returns ``(cleaned_md, dropped_headings)``.
    """
    lines = markdown.splitlines()
    sections: list[tuple[str, int, list[str]]] = []  # (heading_line, level, body)
    preamble: list[str] = []
    current: list[str] | None = None
    cur_heading: str = ""
    cur_level: int = 0
    for line in lines:
        lvl = _heading_level(line)
        if lvl:
            if current is not None:
                sections.append((cur_heading, cur_level, current))
            current = []
            cur_heading = line
            cur_level = lvl
        elif current is None:
            preamble.append(line)
        else:
            current.append(line)
    if current is not None:
        sections.append((cur_heading, cur_level, current))

    seen: dict[str, int] = {}  # normalized heading → index in kept
    kept: list[tuple[str, int, list[str]]] = []
    dropped: list[str] = []
    for heading, lvl, body in sections:
        norm = _norm_heading_for_dedupe(_heading_text(heading))
        body_text = "\n".join(body).strip()
        if not norm:
            kept.append((heading, lvl, body))
            continue
        if norm in seen:
            existing_idx = seen[norm]
            existing_body = "\n".join(kept[existing_idx][2]).strip()
            if len(body_text) > 1.5 * max(1, len(existing_body)):
                kept[existing_idx] = (heading, lvl, body)
            dropped.append(_heading_text(heading))
            continue
        seen[norm] = len(kept)
        kept.append((heading, lvl, body))

    out: list[str] = list(preamble)
    for heading, _lvl, body in kept:
        out.append(heading)
        # In-section paragraph dedupe: collapse adjacent identical paras.
        deduped_body = _dedupe_adjacent_paragraphs(body)
        out.extend(deduped_body)
    cleaned = "\n".join(out)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned, dropped


def _dedupe_adjacent_paragraphs(body: list[str]) -> list[str]:
    """Collapse adjacent identical paragraphs inside a section body."""
    text = "\n".join(body)
    paragraphs = re.split(r"\n\s*\n", text)
    out: list[str] = []
    last_norm = ""
    for para in paragraphs:
        norm = re.sub(r"\s+", " ", para).strip().lower()
        if not norm:
            continue
        if norm == last_norm:
            continue
        out.append(para)
        last_norm = norm
    if not out:
        return body
    return ("\n\n".join(out)).splitlines()


# ---------------------------------------------------------------------------
# Decision extraction & reconciliation
# ---------------------------------------------------------------------------


def normalize_signal(text: Any) -> str:
    """Map free-form text to one of BUY / SELL / HOLD / UNKNOWN.

    The cleaner only needs a coarse classification — we leave nuanced
    Strong-Buy / Trim / Avoid distinctions to the trading-decision
    layer. Returns one of ``"BUY"``, ``"SELL"``, ``"HOLD"`` or
    ``"UNKNOWN"`` (uppercase).
    """
    if not isinstance(text, str):
        return "UNKNOWN"
    s = text.strip().lower()
    if not s:
        return "UNKNOWN"
    # Match the very first signal word; this avoids being thrown by a
    # body that says "do not buy" or "do not sell".
    first_words = s.split()[:6]
    head = " ".join(first_words)
    if "strong buy" in head or head.startswith("buy"):
        return "BUY"
    if "strong sell" in head or head.startswith("sell"):
        return "SELL"
    if head.startswith("hold") or head.startswith("neutral"):
        return "HOLD"
    # Last resort: scan whole string for an exact signal word.
    for word in _SIGNAL_WORDS:
        if re.search(rf"\b{re.escape(word)}\b", s):
            return {
                "buy": "BUY", "strong buy": "BUY",
                "sell": "SELL", "strong sell": "SELL",
                "hold": "HOLD",
            }[word]
    return "UNKNOWN"


def extract_signal_from_decision(decision: Any) -> str:
    """Pull a coarse BUY/SELL/HOLD signal out of an agent decision.

    Accepts strings, dicts ({"signal": "..."} / {"recommendation": "..."}),
    or objects with a matching attribute. Falls back to ``UNKNOWN``.
    """
    if isinstance(decision, str):
        return normalize_signal(decision)
    if isinstance(decision, dict):
        for k in ("signal", "recommendation", "decision", "rating"):
            v = decision.get(k)
            if isinstance(v, str):
                norm = normalize_signal(v)
                if norm != "UNKNOWN":
                    return norm
        # Some upstream layers nest under "final_decision".
        nested = decision.get("final_decision")
        if isinstance(nested, str):
            return normalize_signal(nested)
    if hasattr(decision, "signal"):
        return normalize_signal(getattr(decision, "signal"))
    return "UNKNOWN"


def find_conflicting_signals(
    final_signal: str, sections: dict[str, str]
) -> list[tuple[str, str]]:
    """Return ``(section_name, snippet)`` pairs whose body contradicts
    ``final_signal``.

    A section "conflicts" if it strongly recommends the opposite of the
    final signal. We do not try to be clever about subtle disagreement
    — only direct contradictions ("Buy" vs final HOLD, "Sell" vs final
    BUY) trigger a flag. Returns at most one snippet per section.
    """
    if final_signal == "UNKNOWN":
        return []
    out: list[tuple[str, str]] = []
    for name, body in sections.items():
        if not isinstance(body, str) or not body:
            continue
        snippet = _first_conflicting_snippet(final_signal, body)
        if snippet:
            out.append((name, snippet))
    return out


def _first_conflicting_snippet(final_signal: str, body: str) -> str:
    """Return the first sentence in ``body`` that conflicts with the
    final signal, or empty string if none."""
    # Choose the keyword set that would conflict.
    if final_signal == "HOLD":
        triggers = _BULLISH_KEYWORDS + _BEARISH_KEYWORDS
    elif final_signal == "BUY":
        triggers = _BEARISH_KEYWORDS
    elif final_signal == "SELL":
        triggers = _BULLISH_KEYWORDS
    else:
        return ""
    # Walk sentences. ``re.split`` on terminal punctuation is good
    # enough — we just need a short snippet for the diagnostic.
    sentences = re.split(r"(?<=[.!?])\s+", body)
    for sent in sentences:
        low = " " + sent.lower() + " "
        for trig in triggers:
            if trig in low:
                snippet = sent.strip()
                if len(snippet) > 240:
                    snippet = snippet[:237] + "..."
                return snippet
    return ""


# ---------------------------------------------------------------------------
# Bullish / bearish factor extraction
# ---------------------------------------------------------------------------


def collect_factor_bullets(
    sections: dict[str, str], *, max_each: int = 4
) -> tuple[list[str], list[str]]:
    """Extract short bullish and bearish bullets from agent reports.

    Strategy: scan each section's bullets/sentences for our keyword
    sets and keep the first ``max_each`` distinct ones. The bullets are
    short — we trim long sentences. This is a heuristic, not parsing.
    """
    bullish: list[str] = []
    bearish: list[str] = []
    for body in sections.values():
        if not isinstance(body, str):
            continue
        for cand in _candidate_bullets(body):
            low = " " + cand.lower() + " "
            if any(k in low for k in _BULLISH_KEYWORDS) and len(bullish) < max_each:
                if cand not in bullish:
                    bullish.append(cand)
            elif any(k in low for k in _BEARISH_KEYWORDS) and len(bearish) < max_each:
                if cand not in bearish:
                    bearish.append(cand)
    return bullish, bearish


def _candidate_bullets(body: str) -> Iterable[str]:
    """Yield candidate one-line factor strings from a block of Markdown."""
    for raw in body.splitlines():
        line = raw.strip()
        if not line:
            continue
        # Pull out the bullet text.
        m = re.match(r"^[-*+]\s+(.*)", line)
        if m:
            text = m.group(1).strip()
            if 8 <= len(text) <= 200:
                yield _shorten(text)
            continue
        # Otherwise consider the line itself if it's short enough.
        if 30 <= len(line) <= 200:
            yield _shorten(line)


def _shorten(text: str, limit: int = 160) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


# ---------------------------------------------------------------------------
# Decision summary card
# ---------------------------------------------------------------------------


def build_decision_summary(
    *,
    ticker: str,
    trade_date: str,
    final_signal: str,
    decision_text: Any,
    sections: dict[str, str],
    trade_plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a structured Decision Summary suitable for both Markdown
    rendering and downstream consumption."""
    bullish, bearish = collect_factor_bullets(sections)
    conflicts = find_conflicting_signals(final_signal, sections)

    confidence: int | None = None
    status: str | None = None
    if isinstance(trade_plan, dict):
        c = trade_plan.get("confidence")
        if isinstance(c, (int, float)):
            confidence = int(c)
        s = trade_plan.get("status")
        if isinstance(s, str):
            status = s

    return {
        "ticker": ticker,
        "trade_date": trade_date,
        "final_signal": final_signal,
        "confidence": confidence,
        "status": status,
        "bullish_factors": bullish,
        "bearish_factors": bearish,
        "conflicts": [
            {"section": s, "snippet": snip} for s, snip in conflicts
        ],
        "disclaimer": RESEARCH_DISCLAIMER,
        "decision_text": (
            decision_text.strip() if isinstance(decision_text, str) else None
        ),
    }


def render_decision_summary_markdown(summary: dict[str, Any]) -> str:
    """Render the Decision Summary as a top-of-report Markdown card.

    The card uses a real two-column Markdown table for the headline
    facts, plus bullet lists for factors. It is intentionally compact
    (about one screen) so readers see the actionable signal first.
    """
    if not summary:
        return ""
    lines: list[str] = []
    lines.append("## Decision Summary")
    lines.append("")
    lines.append(f"> **{summary.get('disclaimer', RESEARCH_DISCLAIMER)}**")
    lines.append("")
    lines.append("| Field | Value |")
    lines.append("|---|---|")
    lines.append(f"| Ticker | `{summary.get('ticker', '?')}` |")
    lines.append(f"| Trade date | `{summary.get('trade_date', '?')}` |")
    lines.append(f"| Final signal | **`{summary.get('final_signal', 'UNKNOWN')}`** |")
    conf = summary.get("confidence")
    if conf is not None:
        lines.append(f"| Confidence | `{conf}/100` |")
    status = summary.get("status")
    if status:
        lines.append(f"| Trading-decision status | `{status}` |")
    lines.append("")

    bullish = summary.get("bullish_factors") or []
    if bullish:
        lines.append("**Key bullish factors:**")
        for b in bullish:
            lines.append(f"- {b}")
        lines.append("")
    bearish = summary.get("bearish_factors") or []
    if bearish:
        lines.append("**Key bearish / risk factors:**")
        for b in bearish:
            lines.append(f"- {b}")
        lines.append("")

    conflicts = summary.get("conflicts") or []
    if conflicts:
        lines.append("**Conflicting signals detected:**")
        lines.append("")
        lines.append(
            f"The final signal is **`{summary.get('final_signal', '?')}`**, "
            "but the following sections express the opposite view. "
            "The final decision is left unchanged — this is informational only."
        )
        lines.append("")
        for item in conflicts:
            sect = item.get("section", "?")
            snip = item.get("snippet", "")
            lines.append(f"- **{sect}:** {snip}")
        lines.append("")

    lines.append("---")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Markdown table touch-up
# ---------------------------------------------------------------------------


_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?\s*$")


def repair_markdown_tables(markdown: str) -> tuple[str, int]:
    """Add a missing separator row to obvious header-followed-by-row
    table fragments where the LLM forgot the ``|---|---|`` line.

    Returns ``(repaired_md, repairs_made)``.
    """
    lines = markdown.splitlines()
    trailing_nl = markdown.endswith("\n")
    out: list[str] = []
    repairs = 0
    i = 0
    in_table = False
    while i < len(lines):
        line = lines[i]
        if not _TABLE_LINE_RE.match(line):
            in_table = False
            out.append(line)
            i += 1
            continue
        # We're on a pipe-table line. If the previous emitted line was
        # a separator or another body row, just pass through.
        if in_table:
            out.append(line)
            i += 1
            continue
        # First table line in a run — check whether a separator follows.
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if _TABLE_LINE_RE.match(nxt) and not _TABLE_SEP_RE.match(nxt):
            cells = [c for c in line.split("|") if c.strip() != ""]
            if len(cells) >= 2:
                out.append(line)
                out.append("|" + "|".join("---" for _ in cells) + "|")
                repairs += 1
                in_table = True
                i += 1
                continue
        out.append(line)
        in_table = True
        i += 1
    result = "\n".join(out)
    if trailing_nl and not result.endswith("\n"):
        result += "\n"
    return result, repairs


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def clean_report(
    markdown: str,
    *,
    ticker: str = "?",
    trade_date: str = "?",
    decision: Any = None,
    sections: dict[str, str] | None = None,
    trade_plan: dict[str, Any] | None = None,
) -> CleanResult:
    """Apply the full cleaning pipeline to ``markdown``.

    Args:
        markdown: the raw report Markdown produced upstream.
        ticker / trade_date: used to label the Decision Summary card.
        decision: the run's final decision (string or dict). Used to
            classify the headline signal and detect conflicts.
        sections: a mapping of section name → body text, used for
            factor extraction. Typically the ``reports`` dict produced
            by :func:`scaffold.run._extract_reports`. ``None`` falls
            back to lightweight heading-based parsing of ``markdown``.
        trade_plan: optional output from
            :func:`scaffold.trading_decision.build_trade_plan` — its
            ``status`` and ``confidence`` are surfaced in the summary.

    Returns:
        :class:`CleanResult` with the cleaned Markdown, a structured
        decision summary, and a list of human-readable diagnostics.
    """
    if not isinstance(markdown, str) or not markdown:
        return CleanResult(
            markdown=markdown or "",
            diagnostics=[],
            summary={},
            provenance={
                "source_of_truth": "json_sidecars",
                "cleaner_ran": False,
                "ticker": ticker,
                "trade_date": trade_date,
            },
        )

    diagnostics: list[str] = []
    cleaned = markdown

    # 1. Strip internal/debug sections.
    cleaned, removed = strip_internal_sections(cleaned)
    if removed:
        diagnostics.append(
            f"Removed {len(removed)} internal section(s): {sorted(set(removed))}"
        )

    # 2. De-duplicate repeated headings/sections.
    cleaned, dropped = deduplicate_sections(cleaned)
    if dropped:
        diagnostics.append(
            f"De-duplicated {len(dropped)} section(s): {sorted(set(dropped))}"
        )

    # 3. Repair obvious broken Markdown tables.
    cleaned, repairs = repair_markdown_tables(cleaned)
    if repairs:
        diagnostics.append(f"Repaired {repairs} Markdown table(s)")

    # 4. Build & inject the Decision Summary card up top.
    parsed_sections = sections if isinstance(sections, dict) else _parse_sections(cleaned)
    final_signal = extract_signal_from_decision(decision)
    if final_signal == "UNKNOWN":
        # Fall back to scanning the cleaned report itself.
        final_signal = _signal_from_text(cleaned)

    summary = build_decision_summary(
        ticker=ticker,
        trade_date=trade_date,
        final_signal=final_signal,
        decision_text=decision if isinstance(decision, str) else None,
        sections={k: v for k, v in parsed_sections.items() if isinstance(v, str)},
        trade_plan=trade_plan,
    )
    summary_md = render_decision_summary_markdown(summary)

    if summary_md:
        cleaned = _inject_after_title(cleaned, summary_md)
        diagnostics.append(
            f"Injected Decision Summary (signal={summary.get('final_signal', '?')})"
        )
        if summary.get("conflicts"):
            diagnostics.append(
                f"Flagged {len(summary['conflicts'])} conflicting section(s)"
            )

    # 5. Provenance banner — explicit declaration that the cleaned
    # Markdown is presentation-only and JSON sidecars are authoritative.
    cleaned = _inject_after_title(cleaned, PROVENANCE_BANNER)

    # 6. Final whitespace tidy.
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).rstrip() + "\n"

    provenance = {
        "source_of_truth": "json_sidecars",
        "cleaner_ran": True,
        "ticker": ticker,
        "trade_date": trade_date,
        "diagnostics": list(diagnostics),
        "note": (
            "This Markdown is a presentation layer over the canonical "
            "JSON payloads (run.py final_state, trading_decision plan, "
            "options_analyzer result). Do not parse it as structured data."
        ),
    }
    return CleanResult(
        markdown=cleaned,
        diagnostics=diagnostics,
        summary=summary,
        provenance=provenance,
    )


def _parse_sections(markdown: str) -> dict[str, str]:
    """Lightweight fallback: return ``{heading_text: body_text}`` for
    H2 sections in ``markdown``. Used when the caller did not supply a
    structured ``sections`` mapping."""
    out: dict[str, str] = {}
    lines = markdown.splitlines()
    cur_title: str | None = None
    cur_body: list[str] = []
    for line in lines:
        if _heading_level(line) == 2:
            if cur_title is not None:
                out[cur_title] = "\n".join(cur_body).strip()
            cur_title = _heading_text(line)
            cur_body = []
        elif cur_title is not None:
            cur_body.append(line)
    if cur_title is not None:
        out[cur_title] = "\n".join(cur_body).strip()
    return out


def _signal_from_text(text: str) -> str:
    """Coarse signal detection from raw report text. Used when no
    structured decision is available."""
    # Look for an explicit "Decision:" or "Recommendation:" line first.
    m = re.search(
        r"(?im)^\s*(?:final\s+)?(?:decision|recommendation|signal)\s*[:\-]\s*(.+)$",
        text,
    )
    if m:
        sig = normalize_signal(m.group(1))
        if sig != "UNKNOWN":
            return sig
    # Next, look for the first signal word in the document.
    low = text.lower()
    if re.search(r"\bstrong buy\b", low) or re.search(r"\bbuy\b", low):
        if re.search(r"\bsell\b", low) and not re.search(r"\bdo not sell\b", low):
            # Both present — defer to HOLD.
            return "HOLD"
        return "BUY"
    if re.search(r"\bsell\b", low):
        return "SELL"
    if re.search(r"\bhold\b", low):
        return "HOLD"
    return "UNKNOWN"


def _inject_after_title(markdown: str, block: str) -> str:
    """Insert ``block`` immediately after the first H1 (and any
    immediately-following blockquote disclaimer) in ``markdown``.

    If no H1 is found, prepends ``block`` to the document.
    """
    lines = markdown.splitlines()
    insert_at = 0
    for i, line in enumerate(lines):
        if _heading_level(line) == 1:
            # Walk past the title and any immediately-following lines
            # that are blank, blockquote, or non-heading metadata.
            j = i + 1
            while j < len(lines):
                nlvl = _heading_level(lines[j])
                if nlvl:
                    break
                j += 1
            insert_at = j
            break
    pre = "\n".join(lines[:insert_at])
    post = "\n".join(lines[insert_at:])
    if pre and not pre.endswith("\n"):
        pre += "\n"
    if not block.endswith("\n"):
        block = block + "\n"
    return f"{pre}{block}{post}".rstrip() + "\n"
