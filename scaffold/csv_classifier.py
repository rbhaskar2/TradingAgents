"""CSV auto-identifier for the TradingAgents scaffold.

A single, central, deterministic classifier that inspects an uploaded
CSV and decides what kind of input it is and which run mode it should
feed:

    * retirement mutual-fund roster   -> ``retirement-funds`` mode
    * brokerage positions / portfolio -> ``portfolio`` mode
    * generic ticker list             -> ``multi`` mode (or ``single``)
    * options watchlist               -> ``options`` mode
    * trade signal export             -> ``signals import`` (advisory)
    * unsupported / ambiguous         -> no auto-route; user override

The function ``classify_csv(payload)`` returns a JSON-serializable
``dict`` that the web UI and the CLI both consume. It never raises on
malformed input; bad bytes -> ``csv_type="unsupported"`` with an error
hint.

Hard rules:

* Pure-Python stdlib. No pandas / numpy / yfinance.
* Never logs values from the CSV — only column *names* and counts.
* Never reads from disk; the caller hands us bytes already capped at
  ``MAX_BYTES`` (5 MB, matching the web upload cap).
* Symbol normalization (BRKB -> BRK-B, ETH/USD -> ETH-USD) is shared
  with ``scaffold.web_app.validate_ticker`` semantics.

This module is imported by both ``scaffold/web_app.py`` (preview /
auto-route) and ``scaffold/run_one_go.py`` (``csv inspect`` / ``csv
run --auto`` subcommand). Tests live in ``tests/test_csv_classifier.py``.
"""

from __future__ import annotations

import csv as _csv
import io
import re
from dataclasses import dataclass, field, asdict
from typing import Any, Iterable

# ---------------------------------------------------------------------------
# Limits and shared regex
# ---------------------------------------------------------------------------

MAX_BYTES = 5 * 1024 * 1024  # mirrors web_app.MAX_UPLOAD_BYTES
PREVIEW_MAX_SYMBOLS = 25

# Conservative ticker pattern — must match scaffold/web_app.py::_TICKER_RE
# (after our normalization step). We intentionally allow ``-`` because
# Yahoo-style symbols use ``BRK-B`` / ``ETH-USD``.
_TICKER_RE = re.compile(r"^[A-Za-z0-9._^-]{1,32}$")
_BAD_TICKERS = {"", ".", "..", "...", "...."}

# Cash / money-market / placeholder rows we always exclude from the
# extracted symbol list. The values are matched case-insensitively
# against the *raw* symbol-column cell (after stripping trailing ``*``
# markers Fidelity adds for money funds).
_CASH_TOKENS = frozenset({
    "fcash", "fdrxx", "spaxx", "fzfxx", "fmpxx", "vmfxx", "vusxx",
    "vmsxx", "swvxx", "snvxx", "snoxx", "snaxx", "tcdxx",
})
_PLACEHOLDER_TOKENS = frozenset({
    "", "--", "n/a", "na", "none",
    "pending activity", "pending settlement", "pending", "settlement",
    "cash", "cash & cash investments", "cash and cash investments",
    "core account", "money market", "total", "subtotal",
    "account total", "grand total",
})

# Headers that mark a column carrying the symbol/ticker.
_SYMBOL_HEADERS = (
    "symbol", "ticker", "security symbol", "security id", "fund symbol",
    "underlying", "underlying symbol",
)

# Headers that carry "Fund Name (TICKER)" — both the human-readable name
# and the ticker live in the same cell, with the ticker in trailing
# parentheses. Morningstar / Fidelity / Schwab plan exports use this.
# When one of these is the only symbol-ish column, we extract the ticker
# from the parenthetical and treat the leading text as the fund name.
_SYMBOL_NAME_HEADERS = (
    "symbol and name", "symbol / name", "symbol/name", "name and symbol",
    "fund name", "name", "investment", "investment name", "investment option",
    "security name", "security",
)

# Pattern that matches a trailing parenthetical token that looks like a
# ticker, e.g. ``Vanguard Institutional Index Fund Institutional Plus
# Shares (VIIIX)`` -> ``VIIIX``. We allow the same character set as the
# main ticker pattern (letters, digits, dot, dash, caret) so symbols
# like ``BRK.B`` survive. Ignored if the parenthetical is more than 32
# chars (probably free-form text, not a ticker).
_TRAILING_PAREN_TICKER_RE = re.compile(r"\(([A-Za-z0-9.\-\^]{1,32})\)\s*$")

# Headers that strongly indicate a brokerage positions export.
_PORTFOLIO_MARKERS = (
    "quantity", "current value", "market value", "cost basis",
    "gain/loss", "gain / loss", "% of account", "percent of account",
    "last price", "average cost basis", "today's gain/loss dollar",
    "account name", "account number", "account type", "description",
)

# Headers that mark a retirement-plan roster. Includes both the
# Fidelity-style ``1 Year %`` headers and the Morningstar-style
# ``1 Yr`` / ``Life of Fund`` headers, plus the common Morningstar
# columns (Category / Asset Class / expense-ratio Net+Gross / Overall
# rating / YTD).
_RETIREMENT_MARKERS = (
    "asset class", "category", "morningstar category",
    "1 year", "3 year", "5 year", "10 year",
    "10 year/lof", "lof", "year/lof", "life of fund",
    "1 yr", "3 yr", "5 yr", "10 yr",
    "ytd", "returns as of",
    "fund name", "tier", "inception",
    "net", "gross", "expense ratio", "net expense", "gross expense",
    "overall", "morningstar rating",
)

# Headers that mark an options watchlist.
_OPTIONS_MARKERS = (
    "expiration", "expiry", "expiration date", "strike", "strike price",
    "call/put", "call_put", "option type", "right", "put/call",
    "contract", "occ symbol",
)

# Headers that mark a signal export (signal_store / signal_sync output).
_SIGNAL_MARKERS = (
    "signal", "rating", "confidence", "trade_date", "trade date",
    "action", "decision", "horizon",
)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class ClassifierResult:
    """Outcome of inspecting a CSV.

    All fields are JSON-serializable so the result can be returned
    straight to the web UI or printed by the CLI.
    """

    ok: bool = False
    csv_type: str = "unsupported"
    confidence: float = 0.0
    recommended_mode: str | None = None
    columns: list[str] = field(default_factory=list)
    symbol_column: str | None = None
    required_columns: list[str] = field(default_factory=list)
    recognized_columns: list[str] = field(default_factory=list)
    missing_columns: list[str] = field(default_factory=list)
    symbols: list[str] = field(default_factory=list)
    symbol_count: int = 0
    excluded_rows: list[dict[str, str]] = field(default_factory=list)
    row_count: int = 0
    preview_rows: list[dict[str, str]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    error: str | None = None
    size_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Symbol normalization
# ---------------------------------------------------------------------------


def normalize_symbol(raw: str) -> str | None:
    """Normalize a symbol-column cell to a Yahoo-style ticker.

    Returns ``None`` for cells that are clearly not symbols (cash,
    pending activity, blanks, placeholder rows). Otherwise applies the
    transforms callers expect:

        * Strip trailing ``*`` / ``**`` Fidelity markers.
        * Strip surrounding whitespace and quotes.
        * Upper-case.
        * ``BRKB`` / ``BRK B`` -> ``BRK-B`` (and similar share-class symbols).
        * ``ETH/USD`` -> ``ETH-USD`` (crypto pairs).
        * Reject 9-digit CUSIPs (e.g. ``037833100``) — those are *not*
          Yahoo-tradeable tickers; the row is excluded by the caller.
    """
    if not isinstance(raw, str):
        return None
    s = raw.strip().strip('"').strip("'")
    if not s:
        return None
    # Drop Fidelity money-market markers like SPAXX**
    s = s.rstrip("*").strip()
    if not s:
        return None
    low = s.lower()
    if low in _PLACEHOLDER_TOKENS or low in _CASH_TOKENS:
        return None
    # ETH/USD -> ETH-USD, but only when there's exactly one slash and
    # both sides look like a symbol. Avoids mangling addresses or paths.
    if "/" in s and s.count("/") == 1:
        a, b = s.split("/")
        if a and b and a.isalnum() and b.isalnum() and len(a) <= 10 and len(b) <= 10:
            s = f"{a}-{b}"
    # Reject 9-digit CUSIPs and other obvious non-symbols.
    if s.isdigit() and len(s) >= 7:
        return None
    s = s.upper()
    # BRKB / BRK B / BRK.B variants -> BRK-B
    m = re.fullmatch(r"([A-Z]{1,4})[ .]?([A-Z])", s)
    if m and len(m.group(1)) >= 2 and m.group(2) in {"A", "B", "C", "D", "K"}:
        # Only rewrite if the merged form is otherwise a known share-class
        # shape (3-5 characters total, last char is a class letter, no
        # existing dash). This catches ``BRKB`` / ``BRK B`` / ``BRK.B``
        # without breaking ordinary 4-letter tickers like ``AAPL``.
        if "-" not in s and len(s) <= 5 and m.group(1) in {"BRK", "BF", "GOOG", "RDS", "BIO"}:
            s = f"{m.group(1)}-{m.group(2)}"
    if s in _BAD_TICKERS:
        return None
    if not _TICKER_RE.match(s):
        return None
    if "/" in s or "\\" in s:
        return None
    if set(s) <= {"."}:
        return None
    return s


# ---------------------------------------------------------------------------
# Header detection
# ---------------------------------------------------------------------------


def _decode(payload: bytes | str) -> str | None:
    if isinstance(payload, str):
        return payload
    if not isinstance(payload, (bytes, bytearray)):
        return None
    try:
        return bytes(payload).decode("utf-8-sig", errors="replace")
    except Exception:
        return None


def _detect_header_row(text: str) -> int:
    """Find the first line that looks like a CSV header.

    Some brokerage exports prepend blank lines, account headers, or
    ``Date downloaded:`` stamps before the real header row. We scan the
    first 30 lines for one that:
      * contains an exact symbol-column token *as a whole field*, AND
      * has at least one comma (i.e. looks like a CSV header row, not
        a stray free-text sentence that happens to contain "symbol").
    Returns 0 if nothing matches.
    """
    lines = text.splitlines()
    for i, line in enumerate(lines[:30]):
        if "," not in line:
            continue
        fields = [f.strip().lower() for f in line.split(",")]
        for f in fields:
            if f in _SYMBOL_HEADERS:
                return i
            if f in _SYMBOL_NAME_HEADERS:
                return i
            # Allow narrow partial match for compound headers like
            # "Fund Symbol" or "Security Symbol" — but require the
            # match to be at a word boundary, not in the middle of a
            # free-form sentence.
            for h in _SYMBOL_HEADERS:
                if f == h or f.endswith(" " + h) or f.startswith(h + " "):
                    return i
    return 0


def extract_ticker_from_name_cell(raw: str) -> tuple[str | None, str]:
    """Pull a ticker out of a ``Fund Name (TICKER)`` cell.

    Returns ``(ticker_or_None, fund_name_without_ticker)``. The ticker
    is normalized via ``normalize_symbol``; the fund name has the
    trailing parenthetical stripped and surrounding whitespace cleaned.
    If no parenthetical ticker is present, returns ``(None, raw)``.
    """
    if not isinstance(raw, str):
        return None, ""
    s = raw.strip()
    if not s:
        return None, ""
    m = _TRAILING_PAREN_TICKER_RE.search(s)
    if not m:
        return None, s
    candidate = m.group(1)
    norm = normalize_symbol(candidate)
    if norm is None:
        return None, s
    name = s[: m.start()].rstrip(" -–—\t").rstrip()
    return norm, name


def _find_symbol_column(fieldnames: list[str]) -> str | None:
    lower_map = {f.strip().lower(): f for f in fieldnames if f}
    for header in _SYMBOL_HEADERS:
        if header in lower_map:
            return lower_map[header]
    # Fallback: partial substring match (e.g. "Symbol Code").
    for f in fieldnames:
        if f and any(h in f.strip().lower() for h in _SYMBOL_HEADERS):
            return f
    return None


def _find_symbol_name_column(
    fieldnames: list[str], *, strict: bool = True
) -> str | None:
    """Find a combined ``Fund Name (TICKER)`` column.

    With ``strict=True`` (default), only the unambiguous combined
    headers (``Symbol and name``, ``Symbol / Name``, ``Name and
    symbol``) are matched — these carry both the human-readable name
    and the ticker in the same cell.

    With ``strict=False``, the looser aliases (``Fund Name``, ``Name``,
    ``Investment``, etc.) are also accepted. The caller should only do
    this when no plain ``Symbol`` / ``Ticker`` column is present, since
    rosters frequently carry ``Symbol`` and ``Fund Name`` as separate
    columns where the name does not contain the ticker.
    """
    strict_aliases = (
        "symbol and name", "symbol / name", "symbol/name", "name and symbol",
    )
    aliases = strict_aliases if strict else _SYMBOL_NAME_HEADERS
    lower_map = {f.strip().lower(): f for f in fieldnames if f}
    for header in aliases:
        if header in lower_map:
            return lower_map[header]
    for f in fieldnames:
        if not f:
            continue
        low = f.strip().lower()
        for h in strict_aliases:
            if h in low:
                return f
    return None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def classify_csv(
    payload: bytes | str,
    *,
    max_symbols: int = PREVIEW_MAX_SYMBOLS,
) -> ClassifierResult:
    """Inspect ``payload`` and return a :class:`ClassifierResult`.

    Never raises. On parse error / unsupported input the result has
    ``ok=False`` and a populated ``error`` field; ``csv_type`` falls
    back to ``"unsupported"`` so callers do not auto-route blindly.
    """
    result = ClassifierResult()
    text = _decode(payload)
    if text is None:
        result.error = "could not decode payload as text"
        return result
    raw_size = len(payload) if isinstance(payload, (bytes, bytearray)) else len(text.encode("utf-8"))
    result.size_bytes = raw_size
    if raw_size == 0:
        result.error = "empty CSV"
        return result
    if raw_size > MAX_BYTES:
        result.error = f"CSV exceeds {MAX_BYTES // (1024 * 1024)} MB cap"
        return result

    start = _detect_header_row(text)
    body = "\n".join(text.splitlines()[start:])
    try:
        reader = _csv.DictReader(io.StringIO(body))
        fieldnames = [f.strip() for f in (reader.fieldnames or []) if f and f.strip()]
    except _csv.Error as exc:
        result.error = f"could not parse CSV: {exc}"
        return result
    if not fieldnames:
        # Maybe a header-less single-column ticker list?
        single = _try_single_column_tickers(text)
        if single is not None:
            symbols, row_count = single
            result.ok = True
            result.csv_type = "ticker_list"
            result.recommended_mode = "multi" if len(symbols) > 1 else "single"
            result.confidence = 0.85
            result.columns = ["Symbol"]
            result.symbol_column = "Symbol"
            result.required_columns = ["Symbol"]
            result.recognized_columns = ["Symbol"]
            result.symbols = symbols[:max_symbols]
            result.symbol_count = len(symbols)
            result.row_count = row_count
            result.notes.append("Header-less single-column ticker list.")
            return result
        result.error = "no header row found"
        return result

    # Header-less single-column ticker list: DictReader will treat the
    # first ticker as the column name. If we have exactly one field, no
    # symbol-column markers, but every body line normalizes to a valid
    # ticker, treat the whole thing as a header-less list.
    if (
        len(fieldnames) == 1
        and not any(h in fieldnames[0].strip().lower() for h in _SYMBOL_HEADERS)
    ):
        single = _try_single_column_tickers(text)
        if single is not None:
            symbols, row_count = single
            result.ok = True
            result.csv_type = "ticker_list"
            result.recommended_mode = "multi" if len(symbols) > 1 else "single"
            result.confidence = 0.85
            result.columns = ["Symbol"]
            result.symbol_column = "Symbol"
            result.required_columns = ["Symbol"]
            result.recognized_columns = ["Symbol"]
            result.symbols = symbols[:max_symbols]
            result.symbol_count = len(symbols)
            result.row_count = row_count
            result.notes.append("Header-less single-column ticker list.")
            return result

    result.columns = fieldnames
    lowered = {f.strip().lower() for f in fieldnames}
    # Prefer a *combined* "Symbol and name" / "Symbol / Name" column if
    # present — those carry the ticker in trailing parentheses. We only
    # check this first to avoid ``_find_symbol_column``'s substring rule
    # mis-matching ``Symbol and name`` and then trying to normalize the
    # whole fund-name string as a ticker. For looser aliases (``Fund
    # Name``, ``Investment``, etc.) we *only* use them if no plain
    # symbol column exists, since rosters often carry both ``Symbol``
    # and ``Fund Name`` separately.
    sym_name_col = _find_symbol_name_column(fieldnames, strict=True)
    extract_from_name = False
    if sym_name_col is not None:
        sym_col: str | None = sym_name_col
        extract_from_name = True
    else:
        sym_col = _find_symbol_column(fieldnames)
        if sym_col is None:
            sym_name_col = _find_symbol_name_column(fieldnames, strict=False)
            if sym_name_col is not None:
                sym_col = sym_name_col
                extract_from_name = True
    result.symbol_column = sym_col

    # Per-classifier scoring. Higher score = more confident match.
    retirement_score = sum(
        1 for m in _RETIREMENT_MARKERS if any(m in c for c in lowered)
    )
    portfolio_score = sum(
        1 for m in _PORTFOLIO_MARKERS if any(m in c for c in lowered)
    )
    options_score = sum(
        1 for m in _OPTIONS_MARKERS if any(m in c for c in lowered)
    )
    signals_score = sum(
        1 for m in _SIGNAL_MARKERS if any(m == c or m in c for c in lowered)
    )

    # Walk the rows once. We collect: symbol candidates, exclusion
    # reasons, and the first few preview rows for the UI.
    preview: list[dict[str, str]] = []
    excluded: list[dict[str, str]] = []
    seen: set[str] = set()
    symbols: list[str] = []
    row_count = 0
    for row in reader:
        if not any((v or "").strip() for v in (row.values() if row else [])):
            continue
        row_count += 1
        if len(preview) < 5:
            # Strip private values: only keep the symbol column and a
            # generic "row#" marker. Other columns are summarized as
            # their header name -> "(value omitted)" so the UI never
            # echoes account numbers / dollar amounts back.
            redacted = {h: "(omitted)" for h in fieldnames}
            if sym_col:
                redacted[sym_col] = (row.get(sym_col) or "").strip()
            preview.append(redacted)
        if sym_col is None:
            continue
        raw_sym = (row.get(sym_col) or "").strip()
        if extract_from_name:
            norm, _name = extract_ticker_from_name_cell(raw_sym)
            if norm is None:
                reason = (
                    "no ticker in trailing parenthesis"
                    if raw_sym
                    else "blank symbol"
                )
                if len(excluded) < 25:
                    excluded.append({"reason": reason})
                continue
        else:
            norm = normalize_symbol(raw_sym)
            if norm is None:
                reason = _exclusion_reason(raw_sym)
                if reason and len(excluded) < 25:
                    excluded.append({"reason": reason})
                continue
        if norm in seen:
            continue
        seen.add(norm)
        symbols.append(norm)

    result.symbols = symbols[:max_symbols]
    result.symbol_count = len(symbols)
    result.excluded_rows = excluded
    result.preview_rows = preview
    result.row_count = row_count

    # ---- decide csv_type ----
    # Retirement-plan rosters have at minimum: Symbol + Asset Class /
    # Category + at least one returns column. We require >= 2 retirement
    # markers AND a symbol column.
    has_returns = any(
        any(t in c for t in (
            "year", "lof", "1y", "3y", "5y", "10y",
            "1 yr", "3 yr", "5 yr", "10 yr", "life of fund",
        ))
        for c in lowered
    )
    has_class = any(
        any(t in c for t in ("asset class", "category"))
        for c in lowered
    )
    if sym_col and has_returns and has_class and retirement_score >= 2:
        result.ok = True
        result.csv_type = "retirement_funds"
        result.recommended_mode = "retirement-funds"
        result.confidence = min(0.99, 0.7 + 0.05 * retirement_score)
        result.required_columns = ["Symbol", "Asset Class/Category", "1Y/3Y/5Y/10Y returns"]
        result.recognized_columns = sorted(
            {c for c in fieldnames if any(m in c.lower() for m in _RETIREMENT_MARKERS)}
            | ({sym_col} if sym_col else set())
        )
        result.missing_columns = [
            c for c in result.required_columns
            if not any(t in " ".join(lowered) for t in [c.lower().split("/")[0].strip()])
        ]
        return result

    # Options watchlist: Symbol + (expiration OR strike OR call/put).
    if sym_col and options_score >= 2:
        result.ok = True
        result.csv_type = "options_watchlist"
        result.recommended_mode = "options"
        result.confidence = min(0.95, 0.6 + 0.1 * options_score)
        result.required_columns = ["Symbol", "Expiration", "Strike", "Call/Put"]
        result.recognized_columns = sorted(
            {c for c in fieldnames if any(m in c.lower() for m in _OPTIONS_MARKERS)}
            | ({sym_col} if sym_col else set())
        )
        result.missing_columns = [
            c for c in result.required_columns
            if not any(c.lower().split("/")[0].strip() in f.lower() for f in fieldnames)
        ]
        return result

    # Signals export: trade_date / signal / confidence / horizon.
    # Only flag when at least 3 signal markers are present AND no
    # portfolio/retirement markers dominate.
    if signals_score >= 3 and portfolio_score < 2 and retirement_score < 2:
        result.ok = True
        result.csv_type = "signals_export"
        result.recommended_mode = "signals import"
        result.confidence = min(0.9, 0.55 + 0.08 * signals_score)
        result.required_columns = ["ticker", "trade_date", "signal"]
        result.recognized_columns = sorted(
            {c for c in fieldnames if any(m in c.lower() for m in _SIGNAL_MARKERS)}
        )
        result.notes.append(
            "Looks like a saved signal export. Use `run_one_go.py signals` "
            "to re-import or backtest."
        )
        return result

    # Brokerage positions: Symbol + (Quantity OR Current/Market Value).
    if sym_col and portfolio_score >= 2:
        result.ok = True
        result.csv_type = "brokerage_positions"
        result.recommended_mode = "portfolio"
        result.confidence = min(0.97, 0.65 + 0.05 * portfolio_score)
        result.required_columns = ["Symbol", "Quantity", "Current Value"]
        result.recognized_columns = sorted(
            {c for c in fieldnames if any(m in c.lower() for m in _PORTFOLIO_MARKERS)}
            | ({sym_col} if sym_col else set())
        )
        result.missing_columns = [
            c for c in result.required_columns
            if not any(c.lower().split()[0] in f.lower() for f in fieldnames)
        ]
        if not symbols:
            result.notes.append(
                "Symbol column found but no recognizable tickers extracted "
                "(everything looked like cash / placeholder rows)."
            )
        return result

    # Generic ticker list: Symbol-only column, no portfolio markers.
    # We accept either a single-column CSV ("Symbol\nAAPL\nMSFT") or a
    # CSV where the only useful column is symbol.
    if sym_col and symbols and portfolio_score == 0 and retirement_score == 0:
        result.ok = True
        result.csv_type = "ticker_list"
        result.recommended_mode = "multi" if len(symbols) > 1 else "single"
        result.confidence = 0.85
        result.required_columns = ["Symbol"]
        result.recognized_columns = [sym_col]
        return result

    # Ambiguous: we found a symbol column but nothing else lines up.
    if sym_col:
        result.ok = False
        result.csv_type = "ambiguous"
        result.recommended_mode = None
        result.confidence = 0.3
        result.error = (
            "Symbol column found but other columns do not match a known "
            "format. Pick a mode manually if you want to proceed."
        )
        result.recognized_columns = [sym_col]
        return result

    result.ok = False
    result.csv_type = "unsupported"
    result.error = (
        "No Symbol/Ticker column found and no recognized format. Expected "
        "one of: " + ", ".join(_SYMBOL_HEADERS)
    )
    return result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _exclusion_reason(raw: str) -> str | None:
    if raw is None:
        return None
    s = raw.strip().rstrip("*").strip()
    if not s:
        return "blank symbol"
    low = s.lower()
    if low in _PLACEHOLDER_TOKENS:
        return f"placeholder row ({low!r})"
    if low in _CASH_TOKENS:
        return f"cash / money-market ticker ({low!r})"
    if s.isdigit() and len(s) >= 7:
        return "looks like a CUSIP, not a tradeable ticker"
    if not _TICKER_RE.match(s.upper()):
        return "value does not match the ticker pattern"
    return None


def _try_single_column_tickers(text: str) -> tuple[list[str], int] | None:
    """If the text is a header-less single-column list of tickers,
    return (symbols, row_count). Otherwise None."""
    rows = [line.strip() for line in text.splitlines() if line.strip()]
    if not rows:
        return None
    if any("," in r or "\t" in r for r in rows):
        return None
    seen: set[str] = set()
    out: list[str] = []
    for r in rows:
        norm = normalize_symbol(r)
        if norm is None or norm in seen:
            continue
        seen.add(norm)
        out.append(norm)
    if not out or len(out) < max(1, len(rows) // 2):
        return None
    return out, len(rows)


def recommended_mode_for(result: ClassifierResult) -> str | None:
    """Convenience accessor used by web_app and run_one_go."""
    return result.recommended_mode if result.ok else None


def is_safe_for_auto_route(result: ClassifierResult, *, min_confidence: float = 0.7) -> bool:
    """Whether the classifier is confident enough to silently route the
    upload to ``recommended_mode``. Below this threshold, the UI / CLI
    must show the detection and ask the user to confirm.
    """
    return bool(result.ok and result.recommended_mode
                and result.confidence >= min_confidence)
