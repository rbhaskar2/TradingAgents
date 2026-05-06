"""Deterministic Retirement Fund Analyzer.

A pure-Python, no-LLM, no-network analysis pass over a retirement-plan
fund roster CSV (the kind of "available investment options" sheet that
401(k) / 403(b) plans publish — symbol + name + 1Y / 3Y / 5Y / 10Y or
LOF returns + asset class + category).

This module deliberately does NOT run the TradingAgents stock graph.
The CSV columns we expect are reporting-period returns, not OHLCV bars,
and the user-facing question is "which of these funds are core holds,
which are redundant, which are cash-only?" — a deterministic ranking
problem, not a debate-agents problem.

Entry points
------------
* ``detect_retirement_csv(text)`` — heuristic, returns bool.
* ``parse_retirement_csv(payload)`` — bytes → list[FundRow] + meta.
* ``analyze(rows)`` — returns ``AnalysisResult`` (categories, picks,
  redundancies, simplification suggestions, per-fund scores, label).
* ``render_markdown(result)`` / ``render_json(result)`` — output formats.
* ``run_cli(csv_path, output_dir, ...)`` — top-level helper used by
  ``run_one_go.py retirement-funds`` and the web UI.

We are explicit about what the CSV does NOT contain — expense ratios,
Morningstar ratings, factor loadings, prospectus benchmark data. Those
sections render as ``data unavailable`` rather than fabricated values.

Education / research only — not financial advice.
"""

from __future__ import annotations

import csv as _csv
import io
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


# ---------------------------------------------------------------------------
# Column detection
# ---------------------------------------------------------------------------


# Header tokens that must appear (case-insensitive substring) for the
# CSV to count as a retirement-plan roster. We require at least the
# Symbol, an Asset Class / Category column, and at least one returns
# column. Order is permissive — we map by header name.
REQUIRED_HEADER_GROUPS: tuple[tuple[str, ...], ...] = (
    ("symbol", "ticker", "fund symbol", "symbol and name", "symbol / name"),
    ("asset class", "category", "morningstar category"),
    (
        "1 year", "3 year", "5 year", "10 year", "lof", "year/lof",
        "1 yr", "3 yr", "5 yr", "10 yr", "life of fund",
    ),
)

# Canonical column keys -> list of header substrings (lower-cased). The
# first match wins; we tolerate Fidelity/Schwab/Vanguard/Morningstar
# variants. The Morningstar export uses ``Symbol and name`` (combined
# fund name + parenthetical ticker), ``Morningstar Category``, ``1 Yr``
# / ``3 Yr`` / ``5 Yr`` / ``10 Yr`` / ``Life of Fund``, and ``Net`` /
# ``Gross`` expense-ratio columns (sometimes annotated with †/‡).
COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "tier": ("tier",),
    "symbol": ("symbol", "ticker", "fund symbol"),
    # ``symbol_and_name`` is intentionally a separate canonical key so
    # the parser can run an extraction step on it before populating
    # ``symbol`` and ``name``.
    "symbol_and_name": (
        "symbol and name", "symbol / name", "symbol/name", "name and symbol",
    ),
    "name": ("fund name", "investment name", "investment option", "name"),
    "inception": ("inception date", "inception"),
    "asset_class": ("asset class",),
    "category": ("morningstar category", "category"),
    "owned": ("currently owned", "owned"),
    "ret_ytd": ("ytd",),
    "ret_1y": ("1 year %", "1 year", "1 yr", "1y", "1-year"),
    "ret_3y": ("3 year %", "3 year", "3 yr", "3y", "3-year"),
    "ret_5y": ("5 year %", "5 year", "5 yr", "5y", "5-year"),
    "ret_10y": (
        "10 year/lof %", "10 year/lof", "10 year", "10 yr",
        "10y/lof", "10y", "10-year",
    ),
    "ret_lof": ("life of fund", "lof %", "lof", "year/lof"),
    "expense_net": ("net expense", "net †", "net"),
    "expense_gross": ("gross expense", "gross ‡", "gross"),
    "rating_overall": ("overall", "morningstar rating", "rating"),
    "as_of": ("returns as of", "as of"),
}


_TICKER_RE = re.compile(r"^[A-Za-z0-9._^-]{1,32}$")
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_TARGET_DATE_RE = re.compile(
    r"\b(20\d{2}|19[5-9]\d)\b|\btarget\s*(date|retire)|\bretire(?:ment)?\s*\d{4}",
    re.IGNORECASE,
)
_MONEY_MARKET_RE = re.compile(
    r"money\s*market|\bcash\s*reserve|treasury\s*money|government\s*money|"
    r"prime\s*money|stable\s*value|cash\s*equivalent",
    re.IGNORECASE,
)


def _detect_header_row(text: str) -> int:
    """Find the first line that looks like a CSV header for a retirement
    plan roster. Some plan exports prepend blank or "Plan name" lines.
    Returns 0 if no obvious header is found.
    """
    lines = text.splitlines()
    for i, line in enumerate(lines):
        low = line.lower()
        # Need the symbol token AND a returns/category token to count.
        has_sym = any(
            s in low
            for s in ("symbol", "ticker", "fund symbol", "symbol and name",
                      "symbol / name")
        )
        has_ret = any(
            s in low
            for s in ("year", "1y", "3y", "5y", "10y", "lof", "category",
                      "asset class", "1 yr", "3 yr", "5 yr", "10 yr",
                      "life of fund", "morningstar")
        )
        if has_sym and has_ret:
            return i
    return 0


def detect_retirement_csv(payload: bytes | str) -> bool:
    """Heuristic: return True iff the CSV looks like a retirement-plan
    fund roster (Symbol + Asset Class/Category + period-returns columns).

    Never raises — bad input → False.
    """
    if isinstance(payload, (bytes, bytearray)):
        try:
            text = bytes(payload).decode("utf-8-sig", errors="replace")
        except Exception:
            return False
    elif isinstance(payload, str):
        text = payload
    else:
        return False
    if not text.strip():
        return False
    start = _detect_header_row(text)
    body = "\n".join(text.splitlines()[start:start + 4])  # header + a few rows
    try:
        reader = _csv.reader(io.StringIO(body))
        header = next(reader, None)
    except _csv.Error:
        return False
    if not header:
        return False
    header_lc = [h.strip().lower() for h in header]
    for group in REQUIRED_HEADER_GROUPS:
        if not any(any(token in h for token in group) for h in header_lc):
            return False
    return True


_SYMBOL_NAME_HEADER_TOKENS = (
    "symbol and name", "symbol / name", "symbol/name", "name and symbol",
)


def _map_columns(header: list[str]) -> dict[str, str]:
    """Map canonical key -> actual header name, using COLUMN_ALIASES.

    The combined ``Symbol and name`` header is special-cased: when the
    only column that matches the ``symbol`` or ``name`` alias is in
    fact the combined column, we do *not* map ``symbol`` / ``name`` to
    it. Those values are reconstructed by ``parse_retirement_csv`` via
    the parenthetical-extraction step on ``symbol_and_name``.
    """
    out: dict[str, str] = {}
    lower = {h.strip().lower(): h for h in header if h and h.strip()}

    def _is_combined(hl: str) -> bool:
        return any(t in hl for t in _SYMBOL_NAME_HEADER_TOKENS)

    for key, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            for hl, orig in lower.items():
                if alias == hl or alias in hl:
                    # ``symbol`` and ``name`` must not be silently
                    # routed to a combined "Symbol and name" cell; the
                    # extraction step in ``parse_retirement_csv`` is
                    # responsible for splitting that.
                    if key in ("symbol", "name") and _is_combined(hl):
                        continue
                    out[key] = orig
                    break
            if key in out:
                break
    return out


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class FundRow:
    symbol: str
    name: str
    asset_class: str
    category: str
    tier: str = ""
    inception: str = ""
    owned: bool = False
    ret_1y: float | None = None
    ret_3y: float | None = None
    ret_5y: float | None = None
    ret_10y: float | None = None
    ret_lof: float | None = None
    ret_ytd: float | None = None
    expense_net: float | None = None
    expense_gross: float | None = None
    rating_overall: str = ""
    as_of: str = ""
    is_target_date: bool = False
    target_year: int | None = None
    is_money_market: bool = False
    raw: dict[str, str] = field(default_factory=dict)


@dataclass
class FundScore:
    symbol: str
    name: str
    asset_class: str
    category: str
    score: float
    rank_in_category: int
    category_size: int
    consistency: float
    label: str
    rationale: list[str]
    is_target_date: bool = False
    is_money_market: bool = False
    target_year: int | None = None
    ret_1y: float | None = None
    ret_3y: float | None = None
    ret_5y: float | None = None
    ret_10y: float | None = None


@dataclass
class CategoryView:
    asset_class: str
    category: str
    members: list[str]
    leader: str | None
    redundancies: list[str]


@dataclass
class AnalysisResult:
    rows: list[FundRow]
    scores: list[FundScore]
    categories: list[CategoryView]
    target_date: list[FundScore]
    money_market: list[FundScore]
    core_holds: list[FundScore]
    holds: list[FundScore]
    reduce_replace: list[FundScore]
    summary: dict[str, Any]
    notes: list[str]


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def _parse_pct(raw: Any) -> float | None:
    """Parse a percent-return cell. Accepts ``"12.34"``, ``"12.34%"``,
    ``"-3.21"``, ``"--"``, blanks. Returns None if not a number.
    """
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s in ("--", "-", "N/A", "n/a", "NA"):
        return None
    s = s.replace(",", "").replace("%", "").strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        m = _NUMBER_RE.search(s)
        if not m:
            return None
        try:
            return float(m.group(0))
        except ValueError:
            return None


def _parse_bool(raw: Any) -> bool:
    return str(raw or "").strip().lower() in ("y", "yes", "true", "1", "x")


def _detect_target_year(name: str, category: str) -> int | None:
    """Pull a 4-digit target-date year (e.g. 2055) from name / category."""
    for src in (name, category):
        if not src:
            continue
        for m in re.finditer(r"\b(19[5-9]\d|20\d{2})\b", src):
            year = int(m.group(0))
            if 1990 <= year <= 2080:
                return year
    return None


def _is_target_date(name: str, category: str) -> bool:
    text = f"{name} {category}"
    return bool(_TARGET_DATE_RE.search(text or ""))


def _is_money_market(name: str, category: str, asset_class: str) -> bool:
    text = f"{name} {category} {asset_class}"
    return bool(_MONEY_MARKET_RE.search(text or ""))


def parse_retirement_csv(payload: bytes | str) -> tuple[list[FundRow], dict]:
    """Parse a retirement-plan CSV into FundRows + metadata.

    Returns ``(rows, meta)``. ``meta`` includes ``column_map``, the
    detected ``header_row`` index, and a ``warnings`` list.
    """
    meta: dict[str, Any] = {"column_map": {}, "header_row": 0, "warnings": []}
    if isinstance(payload, (bytes, bytearray)):
        text = bytes(payload).decode("utf-8-sig", errors="replace")
    elif isinstance(payload, str):
        text = payload
    else:
        raise TypeError("payload must be bytes or str")
    if not text.strip():
        return [], meta
    start = _detect_header_row(text)
    meta["header_row"] = start
    body = "\n".join(text.splitlines()[start:])
    reader = _csv.DictReader(io.StringIO(body))
    fieldnames = [f.strip() for f in (reader.fieldnames or []) if f and f.strip()]
    if not fieldnames:
        meta["warnings"].append("no header row found")
        return [], meta
    cmap = _map_columns(fieldnames)
    meta["column_map"] = cmap
    # The symbol may live in a dedicated ``Symbol`` column OR in a
    # combined ``Symbol and name`` column where the ticker sits in
    # trailing parentheses. Either is fine.
    if "symbol" not in cmap and "symbol_and_name" not in cmap:
        meta["warnings"].append("no symbol/ticker column")
        return [], meta

    def _cell(raw_row: dict, key: str) -> str:
        if not key:
            return ""
        v = raw_row.get(key)
        if isinstance(v, list):
            v = v[0] if v else ""
        if v is None:
            return ""
        return str(v)

    rows: list[FundRow] = []
    seen: set[str] = set()
    for raw in reader:
        non_blank = False
        for v in raw.values():
            if isinstance(v, list):
                v = " ".join(str(x) for x in v if x)
            if v and str(v).strip():
                non_blank = True
                break
        if not non_blank:
            continue
        # Symbol can come from a dedicated ``Symbol`` column or be
        # extracted from a combined ``Symbol and name`` cell (Morningstar
        # / Fidelity-style fund-search exports).
        symbol = ""
        name_from_combined = ""
        sym_cell = _cell(raw, cmap.get("symbol", "")).strip().rstrip("*").strip()
        if sym_cell and _TICKER_RE.match(sym_cell):
            symbol = sym_cell.upper()
        elif "symbol_and_name" in cmap:
            combined = _cell(raw, cmap["symbol_and_name"]).strip()
            ticker, name_from_combined = _extract_ticker_from_name_cell(combined)
            if ticker:
                symbol = ticker
        if not symbol:
            continue
        if symbol in seen:
            continue
        seen.add(symbol)
        # Prefer an explicit Name column; fall back to the leading text
        # of the combined "Symbol and name" cell.
        name = _cell(raw, cmap.get("name", "")).strip()
        if not name and name_from_combined:
            name = name_from_combined
        asset_class = _cell(raw, cmap.get("asset_class", "")).strip()
        category = _cell(raw, cmap.get("category", "")).strip()
        tier = _cell(raw, cmap.get("tier", "")).strip()
        inception = _cell(raw, cmap.get("inception", "")).strip()
        owned = _parse_bool(_cell(raw, cmap.get("owned", "")))
        ret_1y = _parse_pct(_cell(raw, cmap.get("ret_1y", "")))
        ret_3y = _parse_pct(_cell(raw, cmap.get("ret_3y", "")))
        ret_5y = _parse_pct(_cell(raw, cmap.get("ret_5y", "")))
        ret_10y = _parse_pct(_cell(raw, cmap.get("ret_10y", "")))
        ret_lof = _parse_pct(_cell(raw, cmap.get("ret_lof", "")))
        ret_ytd = _parse_pct(_cell(raw, cmap.get("ret_ytd", "")))
        # Morningstar exports often present 10Y and Life of Fund as
        # separate columns; ``ret_10y`` slot consumes 10Y if present and
        # falls back to LOF, mirroring the Fidelity ``10 Year/LOF``
        # column semantics. ``ret_lof`` keeps the raw value separately
        # so the renderer can show it explicitly.
        if ret_10y is None and ret_lof is not None:
            ret_10y = ret_lof
        expense_net = _parse_pct(_cell(raw, cmap.get("expense_net", "")))
        expense_gross = _parse_pct(_cell(raw, cmap.get("expense_gross", "")))
        rating_overall = _cell(raw, cmap.get("rating_overall", "")).strip()
        as_of = _cell(raw, cmap.get("as_of", "")).strip()
        is_td = _is_target_date(name, category)
        is_mm = _is_money_market(name, category, asset_class)
        target_year = _detect_target_year(name, category) if is_td else None
        rows.append(FundRow(
            symbol=symbol,
            name=name,
            asset_class=asset_class or "(unspecified)",
            category=category or "(unspecified)",
            tier=tier,
            inception=inception,
            owned=owned,
            ret_1y=ret_1y,
            ret_3y=ret_3y,
            ret_5y=ret_5y,
            ret_10y=ret_10y,
            ret_lof=ret_lof,
            ret_ytd=ret_ytd,
            expense_net=expense_net,
            expense_gross=expense_gross,
            rating_overall=rating_overall,
            as_of=as_of,
            is_target_date=is_td,
            target_year=target_year,
            is_money_market=is_mm,
            raw={
                k: (" ".join(str(x) for x in v) if isinstance(v, list)
                    else ("" if v is None else str(v)))
                for k, v in raw.items() if k is not None
            },
        ))
    return rows, meta


def _extract_ticker_from_name_cell(raw: str) -> tuple[str, str]:
    """Pull the ticker out of a ``Fund Name (TICKER)`` cell.

    Returns ``(ticker_upper, name_without_ticker)``. ``ticker`` is the
    empty string if no parenthetical ticker is present or the candidate
    fails the ``_TICKER_RE`` shape check. ``name`` is the leading text
    with the trailing parenthetical and any trailing dash/whitespace
    stripped.
    """
    if not raw:
        return "", ""
    s = raw.strip()
    m = re.search(r"\(([A-Za-z0-9.\-\^]{1,32})\)\s*$", s)
    if not m:
        return "", s
    candidate = m.group(1).strip().rstrip("*")
    if not candidate or not _TICKER_RE.match(candidate):
        return "", s
    name = s[: m.start()].rstrip(" -–—\t").rstrip()
    return candidate.upper(), name


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


# Long-horizon weight is intentionally heavier — the spec asks us to
# prefer consistency across 3Y/5Y/10Y over only 1Y. Weights normalize
# implicitly: any None periods are skipped and the remaining weights
# are renormalized.
PERIOD_WEIGHTS: dict[str, float] = {
    "ret_1y": 0.10,
    "ret_3y": 0.25,
    "ret_5y": 0.30,
    "ret_10y": 0.35,
}


def _weighted_return(row: FundRow) -> float | None:
    """Weighted average of available period returns. None if no periods."""
    pairs: list[tuple[float, float]] = []
    for key, w in PERIOD_WEIGHTS.items():
        v = getattr(row, key)
        if isinstance(v, (int, float)):
            pairs.append((float(v), w))
    if not pairs:
        return None
    total_w = sum(w for _, w in pairs)
    if total_w == 0:
        return None
    return sum(v * w for v, w in pairs) / total_w


def _consistency(row: FundRow) -> float:
    """How many of {3Y, 5Y, 10Y} are present? Range [0, 1].

    Rewards funds with longer reporting histories. We deliberately do
    not look at 1Y — short-window noise is exactly what we are trying
    to look past.
    """
    long_periods = (row.ret_3y, row.ret_5y, row.ret_10y)
    return sum(1 for v in long_periods if isinstance(v, (int, float))) / 3.0


def _score_fund(row: FundRow) -> float | None:
    """Combine weighted return with a consistency bonus.

    score = weighted_return + (consistency_bonus * 0.5)
    The bonus is in percentage points; it nudges peers tied on
    weighted return towards the one with longer history.
    """
    wr = _weighted_return(row)
    if wr is None:
        return None
    return wr + (_consistency(row) * 0.5)


def _category_key(row: FundRow) -> tuple[str, str]:
    return (row.asset_class.strip().lower(), row.category.strip().lower())


def analyze(rows: list[FundRow]) -> AnalysisResult:
    """Score, rank within category, label, and identify redundancies."""
    if not rows:
        return AnalysisResult(
            rows=[], scores=[], categories=[], target_date=[],
            money_market=[], core_holds=[], holds=[], reduce_replace=[],
            summary={"fund_count": 0}, notes=["no rows parsed"],
        )

    # 1. Group rows by (asset_class, category). Money-market funds
    #    are pulled into their own bucket regardless of category text
    #    so they never compete against equity funds.
    cat_groups: dict[tuple[str, str], list[FundRow]] = {}
    mm_rows: list[FundRow] = []
    td_rows: list[FundRow] = []
    for r in rows:
        if r.is_money_market:
            mm_rows.append(r)
            continue
        if r.is_target_date:
            td_rows.append(r)
            continue
        cat_groups.setdefault(_category_key(r), []).append(r)

    scores: list[FundScore] = []
    cat_views: list[CategoryView] = []

    # 2. For each category bucket: score, rank, label.
    for key, members in sorted(cat_groups.items()):
        ranked: list[tuple[FundRow, float | None]] = [
            (r, _score_fund(r)) for r in members
        ]
        # Sort so that highest score comes first; None scores go last.
        ranked.sort(
            key=lambda kv: (kv[1] is None, -(kv[1] if kv[1] is not None else 0.0)),
        )
        leader_sym = ranked[0][0].symbol if ranked and ranked[0][1] is not None else None
        scored_syms: list[str] = []
        for idx, (r, sc) in enumerate(ranked):
            rank = idx + 1
            label, rationale = _label_for(r, sc, idx, ranked)
            scores.append(FundScore(
                symbol=r.symbol, name=r.name,
                asset_class=r.asset_class, category=r.category,
                score=float(sc) if sc is not None else float("nan"),
                rank_in_category=rank,
                category_size=len(ranked),
                consistency=_consistency(r),
                label=label,
                rationale=rationale,
                ret_1y=r.ret_1y, ret_3y=r.ret_3y,
                ret_5y=r.ret_5y, ret_10y=r.ret_10y,
            ))
            scored_syms.append(r.symbol)
        # Redundancies: for buckets with >1 member, every non-leader is
        # potentially redundant. We only flag them as "redundant" in
        # the simplification sense — the user can still choose to keep
        # both, this is just a signal.
        redundancies = scored_syms[1:] if len(scored_syms) > 1 else []
        cat_views.append(CategoryView(
            asset_class=members[0].asset_class,
            category=members[0].category,
            members=scored_syms,
            leader=leader_sym,
            redundancies=redundancies,
        ))

    # 3. Target-date funds — scored independently. Rank by target year
    #    if available, otherwise by score within the target-date group
    #    so the report is stable.
    td_scores: list[FundScore] = []
    if td_rows:
        td_ranked = [(r, _score_fund(r)) for r in td_rows]
        td_ranked.sort(key=lambda kv: (
            kv[0].target_year if kv[0].target_year is not None else 9999,
            -(kv[1] if kv[1] is not None else 0.0),
        ))
        for idx, (r, sc) in enumerate(td_ranked):
            td_scores.append(FundScore(
                symbol=r.symbol, name=r.name,
                asset_class=r.asset_class, category=r.category,
                score=float(sc) if sc is not None else float("nan"),
                rank_in_category=idx + 1,
                category_size=len(td_ranked),
                consistency=_consistency(r),
                label="Buy / Core Hold",
                rationale=[
                    "Target-date fund — selection driven by target year, "
                    "not category ranking.",
                    f"Target year: {r.target_year}" if r.target_year else
                    "Target year not detected from fund name.",
                ],
                is_target_date=True,
                target_year=r.target_year,
                ret_1y=r.ret_1y, ret_3y=r.ret_3y,
                ret_5y=r.ret_5y, ret_10y=r.ret_10y,
            ))

    # 4. Money-market funds — labelled Cash Only, never ranked vs equity.
    mm_scores: list[FundScore] = []
    for r in mm_rows:
        mm_scores.append(FundScore(
            symbol=r.symbol, name=r.name,
            asset_class=r.asset_class, category=r.category,
            score=float("nan"),
            rank_in_category=1,
            category_size=len(mm_rows),
            consistency=_consistency(r),
            label="Cash Only",
            rationale=[
                "Money-market / stable-value fund — treat as cash, not "
                "growth. Total-return comparisons against equity or bond "
                "funds are not meaningful.",
            ],
            is_money_market=True,
            ret_1y=r.ret_1y, ret_3y=r.ret_3y,
            ret_5y=r.ret_5y, ret_10y=r.ret_10y,
        ))

    all_scores = scores + td_scores + mm_scores
    core = [s for s in all_scores if s.label == "Buy / Core Hold"]
    holds = [s for s in all_scores if s.label == "Hold"]
    reduce = [s for s in all_scores if s.label == "Reduce / Replace"]

    notes: list[str] = []
    has_fees = any(
        r.expense_net is not None or r.expense_gross is not None
        for r in rows
    )
    if has_fees:
        notes.append(
            "Expense-ratio columns detected (Net / Gross) — Fees Analyst "
            "renders the values from the CSV directly.",
        )
    else:
        notes.append(
            "Expense ratio data unavailable in this CSV — Fees Analyst "
            "section renders as 'data unavailable'.",
        )
    notes.append(
        "Factor regression / style box data unavailable — Factor Analyst "
        "section renders as 'data unavailable'.",
    )
    notes.append(
        "Benchmark / peer-universe data unavailable — Benchmark Analyst "
        "compares within roster only, not against external indices.",
    )

    summary = {
        "fund_count": len(rows),
        "category_count": len(cat_views),
        "target_date_count": len(td_scores),
        "money_market_count": len(mm_scores),
        "core_hold_count": len(core),
        "hold_count": len(holds),
        "reduce_replace_count": len(reduce),
    }
    return AnalysisResult(
        rows=rows,
        scores=all_scores,
        categories=cat_views,
        target_date=td_scores,
        money_market=mm_scores,
        core_holds=core,
        holds=holds,
        reduce_replace=reduce,
        summary=summary,
        notes=notes,
    )


def _label_for(
    row: FundRow,
    score: float | None,
    idx: int,
    ranked: list[tuple[FundRow, float | None]],
) -> tuple[str, list[str]]:
    """Produce a label + rationale lines for a non-TD, non-MM fund."""
    rationale: list[str] = []
    if score is None:
        rationale.append(
            "No usable returns data (1Y/3Y/5Y/10Y all missing) — cannot rank.",
        )
        return "Hold", rationale

    cons = _consistency(row)
    if cons == 0.0:
        rationale.append(
            "Only short-window 1Y data available; longer periods missing.",
        )
    elif cons < 1.0:
        rationale.append(
            f"Partial long-window history — {int(cons * 3)} of "
            "{3Y, 5Y, 10Y} present.",
        )
    else:
        rationale.append("Full 3Y / 5Y / 10Y history available.")

    leader = ranked[0]
    leader_score = leader[1]
    rationale.append(
        f"Weighted score {score:.2f} (rank {idx + 1} of {len(ranked)} "
        f"in {row.category!r}).",
    )
    if leader_score is not None and leader[0].symbol != row.symbol:
        gap = leader_score - score
        rationale.append(
            f"Category leader is {leader[0].symbol} at {leader_score:.2f} "
            f"(gap {gap:+.2f}).",
        )

    if idx == 0:
        return "Buy / Core Hold", rationale
    # Within-category losers: if the gap to the leader is small AND
    # consistency is decent, demote only to Hold. Otherwise Reduce.
    if leader_score is not None:
        gap = leader_score - score
        if gap <= 0.75 and cons >= 0.66:
            rationale.append(
                "Trails category leader by less than 0.75 pp and has solid "
                "long-window history — keep as Hold.",
            )
            return "Hold", rationale
        rationale.append(
            "Trails category leader by more than 0.75 pp or lacks long "
            "history — flag as Reduce / Replace within this category.",
        )
        return "Reduce / Replace", rationale
    return "Hold", rationale


# ---------------------------------------------------------------------------
# Output rendering
# ---------------------------------------------------------------------------


def _fmt_pct(v: float | None) -> str:
    if v is None:
        return "—"
    return f"{v:+.2f}%"


def _fmt_score(v: float) -> str:
    if v != v:  # NaN
        return "—"
    return f"{v:.2f}"


def render_markdown(result: AnalysisResult, *, title: str | None = None) -> str:
    """Render a human-readable Markdown report."""
    out: list[str] = []
    title = title or "Retirement Fund Analyzer"
    out.append(f"# {title}")
    out.append("")
    out.append(
        "_Education / research only — not financial advice. Deterministic "
        "ranking from the uploaded CSV; no LLM calls, no order placement._",
    )
    out.append("")

    # --- Summary ---
    s = result.summary
    out.append("## Summary")
    out.append("")
    out.append(f"- Funds analyzed: **{s.get('fund_count', 0)}**")
    out.append(f"- Categories: **{s.get('category_count', 0)}**")
    out.append(f"- Target-date funds: **{s.get('target_date_count', 0)}**")
    out.append(f"- Money-market / cash: **{s.get('money_market_count', 0)}**")
    out.append(f"- Buy / Core Hold: **{s.get('core_hold_count', 0)}**")
    out.append(f"- Hold: **{s.get('hold_count', 0)}**")
    out.append(f"- Reduce / Replace: **{s.get('reduce_replace_count', 0)}**")
    out.append("")

    # --- Performance Analyst ---
    out.append("## Performance Analyst")
    out.append("")
    out.append(
        "Period returns scored with a long-horizon-weighted average "
        "(1Y=10%, 3Y=25%, 5Y=30%, 10Y/LOF=35%). A small consistency "
        "bonus rewards funds with full 3Y/5Y/10Y history.",
    )
    out.append("")
    out.append(
        "| Symbol | Fund | Asset Class | Category | 1Y | 3Y | 5Y | 10Y/LOF | Score | Rank | Label |",
    )
    out.append(
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    )
    for sc in sorted(result.scores, key=lambda x: (
        x.is_money_market, x.is_target_date,
        x.asset_class.lower(), x.category.lower(),
        x.rank_in_category,
    )):
        rank_cell = (
            "—" if (sc.is_money_market or sc.is_target_date)
            else f"{sc.rank_in_category}/{sc.category_size}"
        )
        out.append(
            f"| {sc.symbol} | {sc.name} | {sc.asset_class} | {sc.category} "
            f"| {_fmt_pct(sc.ret_1y)} | {_fmt_pct(sc.ret_3y)} "
            f"| {_fmt_pct(sc.ret_5y)} | {_fmt_pct(sc.ret_10y)} "
            f"| {_fmt_score(sc.score)} | {rank_cell} | **{sc.label}** |"
        )
    out.append("")

    # --- Benchmark / Peer Analyst ---
    out.append("## Benchmark / Peer Analyst")
    out.append("")
    out.append(
        "External benchmark / Morningstar peer-universe data is "
        "**data unavailable** in this CSV. Peer comparison below is "
        "*within the uploaded roster only* — funds in the same Asset "
        "Class + Category compete head-to-head; the highest weighted "
        "score is flagged as the within-roster leader.",
    )
    out.append("")
    if result.categories:
        out.append("| Asset Class | Category | Members | Leader | Followers |")
        out.append("|---|---|---|---|---|")
        for cv in result.categories:
            members = ", ".join(cv.members)
            followers = ", ".join(cv.redundancies) or "—"
            out.append(
                f"| {cv.asset_class} | {cv.category} | {len(cv.members)} "
                f"({members}) | {cv.leader or '—'} | {followers} |"
            )
        out.append("")
    else:
        out.append("_No within-roster category comparisons available._")
        out.append("")

    # --- Allocation Analyst ---
    out.append("## Allocation Analyst")
    out.append("")
    out.append(
        "Asset-class coverage (which boxes the roster fills). True "
        "portfolio weights require holdings/balance data, which this "
        "CSV does not include — coverage shown is by fund count, not "
        "dollar weight.",
    )
    out.append("")
    by_class: dict[str, list[str]] = {}
    for r in result.rows:
        by_class.setdefault(r.asset_class, []).append(r.symbol)
    if by_class:
        out.append("| Asset Class | Funds | Symbols |")
        out.append("|---|---:|---|")
        for cls, syms in sorted(by_class.items()):
            out.append(
                f"| {cls} | {len(syms)} | {', '.join(syms)} |"
            )
        out.append("")
    else:
        out.append("_No allocation rows parsed._")
        out.append("")

    # --- Target-date funds ---
    if result.target_date:
        out.append("## Target-Date Funds")
        out.append("")
        out.append(
            "Target-date funds are evaluated separately — selection "
            "should be driven by the participant's expected retirement "
            "year, not by within-roster ranking.",
        )
        out.append("")
        out.append("| Symbol | Fund | Target Year | 1Y | 3Y | 5Y | 10Y/LOF |")
        out.append("|---|---|---:|---:|---:|---:|---:|")
        for sc in result.target_date:
            ty = sc.target_year if sc.target_year is not None else "—"
            out.append(
                f"| {sc.symbol} | {sc.name} | {ty} "
                f"| {_fmt_pct(sc.ret_1y)} | {_fmt_pct(sc.ret_3y)} "
                f"| {_fmt_pct(sc.ret_5y)} | {_fmt_pct(sc.ret_10y)} |"
            )
        out.append("")

    # --- Money-market ---
    if result.money_market:
        out.append("## Money-Market / Cash")
        out.append("")
        out.append(
            "These funds are labelled **Cash Only**. Their returns are "
            "deliberately not compared against equity or bond funds.",
        )
        out.append("")
        out.append("| Symbol | Fund | Category | 1Y |")
        out.append("|---|---|---|---:|")
        for sc in result.money_market:
            out.append(
                f"| {sc.symbol} | {sc.name} | {sc.category} | "
                f"{_fmt_pct(sc.ret_1y)} |"
            )
        out.append("")

    # --- Simplification Agent ---
    out.append("## Simplification Agent")
    out.append("")
    redundant_blocks = [c for c in result.categories if c.redundancies]
    if redundant_blocks:
        out.append(
            "Categories with multiple funds — keep the leader, consider "
            "consolidating the rest:",
        )
        out.append("")
        for cv in redundant_blocks:
            out.append(
                f"- **{cv.category}** ({cv.asset_class}): keep "
                f"`{cv.leader}`; redundant: "
                + ", ".join(f"`{s}`" for s in cv.redundancies),
            )
        out.append("")
    else:
        out.append("_No redundant within-category overlap detected._")
        out.append("")

    # --- Fees Analyst ---
    out.append("## Fees Analyst")
    out.append("")
    fee_rows = [
        r for r in result.rows
        if r.expense_net is not None or r.expense_gross is not None
    ]
    if fee_rows:
        out.append(
            "Expense ratios from the uploaded CSV. Where both Net and "
            "Gross are present, Net is the fee actually borne by "
            "investors after waivers; Gross is the contractual maximum.",
        )
        out.append("")
        out.append("| Symbol | Fund | Net Expense | Gross Expense |")
        out.append("|---|---|---:|---:|")
        for r in sorted(fee_rows, key=lambda x: (
            x.expense_net if x.expense_net is not None else 99.0,
            x.symbol,
        )):
            out.append(
                f"| {r.symbol} | {r.name} | "
                f"{_fmt_pct(r.expense_net)} | {_fmt_pct(r.expense_gross)} |"
            )
        out.append("")
    else:
        out.append(
            "**data unavailable** — expense ratio is not present in this "
            "CSV. Fee analysis is intentionally not fabricated; consult "
            "the fund prospectus or plan summary for current expense "
            "ratios before making any decision.",
        )
        out.append("")

    # --- Factor Analyst placeholder ---
    out.append("## Factor Analyst")
    out.append("")
    out.append(
        "**data unavailable** — factor regression (size, value, "
        "momentum, quality) requires return-series data not present in "
        "this roster CSV. We do not fabricate factor loadings.",
    )
    out.append("")

    # --- Per-fund detail ---
    out.append("## Per-fund Detail")
    out.append("")
    for sc in result.scores:
        out.append(f"### {sc.symbol} — {sc.name}")
        out.append("")
        out.append(f"- Asset class: {sc.asset_class}")
        out.append(f"- Category: {sc.category}")
        out.append(f"- 1Y: {_fmt_pct(sc.ret_1y)}, 3Y: {_fmt_pct(sc.ret_3y)}, "
                   f"5Y: {_fmt_pct(sc.ret_5y)}, 10Y/LOF: {_fmt_pct(sc.ret_10y)}")
        out.append(f"- Score: {_fmt_score(sc.score)}; rank in category: "
                   f"{sc.rank_in_category}/{sc.category_size}")
        out.append(f"- Label: **{sc.label}**")
        if sc.rationale:
            out.append("- Rationale:")
            for line in sc.rationale:
                out.append(f"  - {line}")
        out.append("")

    # --- Notes ---
    if result.notes:
        out.append("## Notes")
        out.append("")
        for n in result.notes:
            out.append(f"- {n}")
        out.append("")

    out.append("---")
    out.append(
        "_No trades placed. No expense ratios, Morningstar ratings, or "
        "external benchmarks fabricated. Local-only deterministic "
        "analysis._",
    )
    return "\n".join(out)


def render_json(result: AnalysisResult) -> str:
    """Render the result as a JSON document (stable, sorted keys)."""
    # Phase 1: record provenance for the underlying CSV. Retirement
    # rosters come from a user-supplied CSV; we don't know the vendor
    # ``as_of`` so we leave timestamp=None (timestamp_status="unknown"
    # rather than fabricated).
    try:
        from provenance import make_provenance  # type: ignore[import-not-found]
    except ImportError:  # pragma: no cover
        from scaffold.provenance import make_provenance  # type: ignore[no-redef]
    prov = make_provenance(
        provider="local_csv",
        requested_symbol=None,
        actual_symbol=None,
        timestamp=None,
        notes=["Retirement-fund roster CSV — vendor as_of unknown."],
    )

    payload: dict[str, Any] = {
        "schema": "retirement-fund-analyzer/v1",
        "schema_version": "retirement-fund-analyzer/v1.1",
        "provenance": prov.to_dict(),
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "summary": result.summary,
        "rows": [_row_to_dict(r) for r in result.rows],
        "scores": [asdict(s) for s in result.scores],
        "categories": [asdict(c) for c in result.categories],
        "target_date": [asdict(s) for s in result.target_date],
        "money_market": [asdict(s) for s in result.money_market],
        "notes": list(result.notes),
    }
    return json.dumps(_scrub_nan(payload), indent=2, sort_keys=True,
                      default=_json_default, allow_nan=False)


def _scrub_nan(o: Any) -> Any:
    """Replace NaN floats with None so output is strict JSON."""
    if isinstance(o, float):
        return None if o != o else o  # NaN check
    if isinstance(o, dict):
        return {k: _scrub_nan(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_scrub_nan(v) for v in o]
    if isinstance(o, tuple):
        return [_scrub_nan(v) for v in o]
    return o


def _row_to_dict(r: FundRow) -> dict:
    d = asdict(r)
    d.pop("raw", None)  # raw row may contain noise; keep JSON tidy
    return d


def _json_default(o: Any) -> Any:
    if isinstance(o, float) and (o != o):  # NaN
        return None
    raise TypeError(f"not JSON-serializable: {type(o).__name__}")


# ---------------------------------------------------------------------------
# Optional Word doc via pandoc
# ---------------------------------------------------------------------------


def maybe_render_docx(md_path: Path, docx_path: Path) -> bool:
    """If pandoc is on PATH, convert ``md_path`` -> ``docx_path``.

    Returns True on success, False otherwise (including pandoc missing).
    Never raises.
    """
    pandoc = shutil.which("pandoc")
    if not pandoc:
        return False
    try:
        # Explicit argv list, no shell interpretation. md_path/docx_path
        # are Path objects we constructed ourselves under output_dir.
        rc = subprocess.call([pandoc, str(md_path), "-o", str(docx_path)])
        return rc == 0 and docx_path.exists()
    except (OSError, subprocess.SubprocessError):
        return False


# ---------------------------------------------------------------------------
# Top-level CLI helper
# ---------------------------------------------------------------------------


def _safe_stem(name: str) -> str:
    base = os.path.basename(name)
    stem, _ = os.path.splitext(base)
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-") or "report"
    return cleaned[:64]


def run_cli(
    csv_path: Path,
    output_dir: Path,
    *,
    docx: bool = True,
    title: str | None = None,
) -> dict:
    """Read CSV, analyze, write Markdown + JSON (+ optional DOCX).

    Returns a dict ``{ok, md_path, json_path, docx_path|None, summary,
    warnings}``.

    Path safety: ``csv_path`` and ``output_dir`` are resolved by the
    caller — we still validate that they are absolute and exist, and
    the optional pandoc step uses an explicit argv list (no shell
    interpretation).
    """
    csv_path = Path(csv_path).resolve()
    output_dir = Path(output_dir).resolve()
    if not csv_path.exists() or not csv_path.is_file():
        raise FileNotFoundError(f"csv not found: {csv_path}")
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = csv_path.read_bytes()
    if not detect_retirement_csv(payload):
        # Still parse — but warn loudly. The CLI surfaces this in stdout
        # and the return dict has ``detected=False``.
        rows, meta = parse_retirement_csv(payload)
        meta.setdefault("warnings", []).append(
            "CSV does not look like a retirement-plan roster (header "
            "detection failed). Parsed best-effort.",
        )
    else:
        rows, meta = parse_retirement_csv(payload)
    result = analyze(rows)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stem = _safe_stem(csv_path.name)
    md_path = output_dir / f"retirement_fund_analyzer_{stem}_{stamp}.md"
    json_path = output_dir / f"retirement_fund_analyzer_{stem}_{stamp}.json"
    md_text = render_markdown(result, title=title)
    json_text = render_json(result)
    # Apply the language guard. The retirement-fund analyzer is fully
    # deterministic and never produces non-English output itself, but
    # user-supplied fund names occasionally contain CJK characters; the
    # guard surfaces them clearly instead of silently passing through.
    try:
        from language_guard import GuardConfig, apply_guard

        guard_cfg = GuardConfig.from_env_and_yaml({})
        md_text, _ = apply_guard(md_text, guard_cfg, label=f"{md_path.name}")
        json_text, _ = apply_guard(json_text, guard_cfg, label=f"{json_path.name}")
    except Exception:
        # Defensive: never let a guard import / runtime issue tank the
        # deterministic analyzer.
        pass
    md_path.write_text(md_text, encoding="utf-8")
    json_path.write_text(json_text, encoding="utf-8")

    docx_path: Path | None = None
    if docx:
        candidate = output_dir / f"retirement_fund_analyzer_{stem}_{stamp}.docx"
        if maybe_render_docx(md_path, candidate):
            docx_path = candidate

    return {
        "ok": True,
        "csv_path": str(csv_path),
        "md_path": str(md_path),
        "json_path": str(json_path),
        "docx_path": str(docx_path) if docx_path else None,
        "summary": result.summary,
        "warnings": list(meta.get("warnings", [])),
        "detected": detect_retirement_csv(payload),
        "tickers": [r.symbol for r in result.rows],
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point so ``python scaffold/retirement_funds.py`` works
    standalone in addition to the run_one_go subcommand wrapper.
    """
    import argparse
    p = argparse.ArgumentParser(
        prog="retirement_funds",
        description="Deterministic retirement-fund roster analyzer "
                    "(no LLM, no network, no orders).",
    )
    p.add_argument("--csv", required=True,
                   help="Path to retirement_plan_funds.csv.")
    p.add_argument("--output-dir", default=None,
                   help="Where to write reports. Default: scaffold/runs/.")
    p.add_argument("--no-docx", action="store_true",
                   help="Skip the optional Word-doc render even if "
                        "pandoc is installed.")
    p.add_argument("--title", default=None,
                   help="Override the Markdown report title.")
    args = p.parse_args(argv)

    csv_path = Path(args.csv).expanduser().resolve()
    if args.output_dir:
        out_dir = Path(args.output_dir).expanduser().resolve()
    else:
        out_dir = Path(__file__).resolve().parent / "runs"

    try:
        result = run_cli(csv_path, out_dir, docx=not args.no_docx,
                         title=args.title)
    except FileNotFoundError as exc:
        print(f"[retirement_funds] {exc}")
        return 2
    print(f"[retirement_funds] markdown: {result['md_path']}")
    print(f"[retirement_funds] json:     {result['json_path']}")
    if result.get("docx_path"):
        print(f"[retirement_funds] docx:     {result['docx_path']}")
    else:
        print("[retirement_funds] docx:     (pandoc unavailable; skipped)")
    print(f"[retirement_funds] summary:  {result['summary']}")
    for w in result.get("warnings", []):
        print(f"[retirement_funds] warn:     {w}")
    return 0


if __name__ == "__main__":
    import sys as _sys
    _sys.exit(main())
