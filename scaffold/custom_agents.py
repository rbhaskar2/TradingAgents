"""Custom post-processing agents for the TradingAgents scaffold.

The upstream LangGraph in `tradingagents.graph.setup` hard-codes the four
analyst nodes (market / social / news / fundamentals); adding new graph
nodes requires invasive library changes. Instead, we run extra roles as
*post-processing AI report sections* after `TradingAgentsGraph.propagate()`
finishes. They consume:

    * the same LLM client the graph used (config-driven, no extra keys);
    * lightweight context gathered from `yfinance` (no extra API keys);
    * the in-graph reports already produced (market / fundamentals / etc.).

If `yfinance` raises or returns empty for a role, we still produce a
report — clearly labelled with a "Data unavailable" caveat — so the
overall run never fails because of an extra role.

Education / research only — not financial advice.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

# yfinance is already a hard dependency of the upstream library, so
# importing it here does not add to the install surface. We still guard
# the import so a stripped-down environment doesn't crash the scaffold.
try:
    import yfinance as _yf  # type: ignore
except Exception:  # pragma: no cover — only triggers on broken installs
    _yf = None


# Public mapping: role name -> (report-key in JSON/MD, section title).
# The role name is what the user puts in `custom_agents.enabled` in YAML.
CUSTOM_ROLE_REGISTRY: dict[str, tuple[str, str]] = {
    "options": ("options_report", "Options analyst report"),
    "macro": ("macro_report", "Macro analyst report"),
    "valuation": ("valuation_report", "Valuation analyst report"),
}


_EDUCATIONAL_DISCLAIMER = (
    "This is an educational research artifact, not investment advice. "
    "Do not place trades on the basis of this section. Treat any numbers "
    "or qualitative views as illustrative."
)


@dataclass
class CustomAgentResult:
    role: str
    report_key: str
    title: str
    text: str
    data_available: bool


# --- Data gathering helpers -------------------------------------------------


def _safe_yf_ticker(ticker: str) -> Any | None:
    """Return a yfinance Ticker, or None if yfinance can't load it."""
    if _yf is None:
        return None
    try:
        return _yf.Ticker(ticker)
    except Exception:
        return None


def _gather_options_context(ticker: str) -> tuple[str, bool]:
    """Pull a *small* snapshot of the options chain for `ticker`.

    Returns (context_text, data_available). Never raises — on any error
    we return a clear "data unavailable" message and let the LLM produce
    a caveat-led report instead of failing the whole run.
    """
    yt = _safe_yf_ticker(ticker)
    if yt is None:
        return ("yfinance is not available in this environment.", False)
    try:
        expiries = list(getattr(yt, "options", []) or [])
    except Exception as exc:  # noqa: BLE001 — degrade gracefully
        return (f"yfinance failed to list option expiries: {exc!r}", False)
    if not expiries:
        return (
            "yfinance returned no option expiries for this ticker. "
            "It may not have listed options, or the data feed is empty.",
            False,
        )

    # Use the nearest expiry only — keeps the LLM context tight.
    nearest = expiries[0]
    try:
        chain = yt.option_chain(nearest)
    except Exception as exc:  # noqa: BLE001
        return (
            f"yfinance failed to fetch option chain for {nearest}: {exc!r}",
            False,
        )

    def _summarize(side_df: Any, label: str) -> str:
        if side_df is None or getattr(side_df, "empty", True):
            return f"- {label}: (empty)"
        cols = [
            c for c in ("strike", "lastPrice", "impliedVolatility", "volume", "openInterest")
            if c in side_df.columns
        ]
        head = side_df[cols].head(5).to_dict(orient="records") if cols else []
        return f"- {label} (first 5 by strike): {head}"

    lines = [
        f"Nearest expiry: {nearest}",
        f"Total expiries available: {len(expiries)}",
        _summarize(getattr(chain, "calls", None), "calls"),
        _summarize(getattr(chain, "puts", None), "puts"),
    ]
    return ("\n".join(lines), True)


def _gather_macro_context(ticker: str) -> tuple[str, bool]:
    """Light macro context derived from the ticker's own metadata.

    We do not call any macro data feed (FRED, etc.) because that would
    require a new API key. The macro analyst is therefore prompted to
    reason from publicly known macro themes plus the sector/country
    context from yfinance — and to be explicit when it is speculating.
    """
    yt = _safe_yf_ticker(ticker)
    if yt is None:
        return ("yfinance is not available in this environment.", False)
    try:
        info = yt.info or {}
    except Exception as exc:  # noqa: BLE001
        return (f"yfinance failed to fetch ticker info: {exc!r}", False)

    fields = ("sector", "industry", "country", "currency", "exchange", "marketCap")
    snapshot = {k: info.get(k) for k in fields if info.get(k) is not None}
    if not snapshot:
        return (
            "yfinance returned no usable sector/industry/country fields.",
            False,
        )
    return ("Ticker metadata: " + ", ".join(f"{k}={v}" for k, v in snapshot.items()), True)


def _gather_valuation_context(ticker: str) -> tuple[str, bool]:
    """Pull a few classic valuation multiples from yfinance `info`."""
    yt = _safe_yf_ticker(ticker)
    if yt is None:
        return ("yfinance is not available in this environment.", False)
    try:
        info = yt.info or {}
    except Exception as exc:  # noqa: BLE001
        return (f"yfinance failed to fetch ticker info: {exc!r}", False)

    fields = (
        "trailingPE", "forwardPE", "priceToBook", "priceToSalesTrailing12Months",
        "enterpriseToEbitda", "enterpriseToRevenue", "pegRatio",
        "profitMargins", "returnOnEquity", "marketCap", "enterpriseValue",
    )
    snapshot = {k: info.get(k) for k in fields if info.get(k) is not None}
    if not snapshot:
        return (
            "yfinance returned no usable valuation fields for this ticker.",
            False,
        )
    return ("Valuation snapshot: " + ", ".join(f"{k}={v}" for k, v in snapshot.items()), True)


# --- Prompt builders --------------------------------------------------------


def _shared_system_prompt(role_label: str) -> str:
    return (
        f"You are the {role_label} on a research desk. You write a concise, "
        "well-structured Markdown report (3-6 short paragraphs or bullet "
        "blocks). You are explicit when data is missing or stale and you "
        "label any forward-looking statements as views, not predictions. "
        "You never give a buy/sell/hold recommendation; that decision sits "
        "with the trader and risk team. End with a one-line educational "
        "caveat."
    )


def _options_user_prompt(ticker: str, trade_date: str, context: str, data_ok: bool) -> str:
    base = (
        f"Ticker: {ticker}\nAs-of date: {trade_date}\n\n"
        f"Options context (from yfinance):\n{context}\n\n"
    )
    if not data_ok:
        return base + (
            "Options data is UNAVAILABLE for this run. Produce a short "
            "report that (a) clearly notes the data gap up front in a "
            "'Data unavailable' section, (b) describes what an options "
            "analyst would normally look at (IV term structure, skew, "
            "open-interest concentration, upcoming-event-driven flow), "
            "and (c) ends with the educational caveat."
        )
    return base + (
        "Write an options-analyst section with: (1) what the nearest-"
        "expiry chain implies about positioning and implied volatility, "
        "(2) any obvious skew or OI concentration you can see in the "
        "snapshot, (3) caveats about the depth and freshness of this "
        "snapshot. End with the educational caveat."
    )


def _macro_user_prompt(
    ticker: str, trade_date: str, context: str, data_ok: bool, market_report: str
) -> str:
    market_excerpt = market_report[:2000] if isinstance(market_report, str) else ""
    base = (
        f"Ticker: {ticker}\nAs-of date: {trade_date}\n\n"
        f"Sector/country context (from yfinance):\n{context}\n\n"
        f"Existing market analyst report (excerpt):\n{market_excerpt}\n\n"
    )
    if not data_ok:
        return base + (
            "No structured macro data is available in this run. Write a "
            "macro section that opens with a 'Data unavailable' note, "
            "then sketches macro themes a human analyst would *normally* "
            "consider for this kind of name (rates, FX, sector cycle, "
            "regulation), explicitly flagging each as speculative. End "
            "with the educational caveat."
        )
    return base + (
        "Write a macro-analyst section that links the ticker's sector/"
        "country context to broad macro themes (rates, FX, growth, "
        "regulation). Be explicit about what you DON'T have data for "
        "(e.g. live rate prints, CPI). End with the educational caveat."
    )


def _valuation_user_prompt(
    ticker: str,
    trade_date: str,
    context: str,
    data_ok: bool,
    fundamentals_report: str,
) -> str:
    fundamentals_excerpt = (
        fundamentals_report[:2000] if isinstance(fundamentals_report, str) else ""
    )
    base = (
        f"Ticker: {ticker}\nAs-of date: {trade_date}\n\n"
        f"Valuation snapshot (from yfinance):\n{context}\n\n"
        f"Existing fundamentals analyst report (excerpt):\n{fundamentals_excerpt}\n\n"
    )
    if not data_ok:
        return base + (
            "Valuation multiples are UNAVAILABLE for this run. Write a "
            "section that opens with a 'Data unavailable' note, explains "
            "what an analyst would normally compare (PE / EV-EBITDA / "
            "PEG vs. sector peers and history), and ends with the "
            "educational caveat."
        )
    return base + (
        "Write a valuation-analyst section that interprets the multiples "
        "(P/E, P/B, P/S, EV/EBITDA, PEG) qualitatively and flags any "
        "that look stretched or depressed vs. typical ranges. Note that "
        "this is a single-vendor snapshot and may be stale. End with "
        "the educational caveat."
    )


# --- Runner -----------------------------------------------------------------


def _invoke_llm(llm: Any, system: str, user: str) -> str:
    """Invoke a langchain-style chat model and return a plain string.

    We accept anything with `.invoke([...])` returning a message-like
    object whose `.content` is a string. Errors are caught and turned
    into a stub paragraph so a flaky LLM call does not kill the run.
    """
    try:
        msg = llm.invoke(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
        )
    except Exception as exc:  # noqa: BLE001
        return f"_(LLM call failed: {exc!r}. No report generated.)_"
    content = getattr(msg, "content", msg)
    if isinstance(content, list):
        # Some clients return typed-block lists — normalize defensively.
        content = "\n".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    text = str(content or "").strip()
    if not text:
        return "_(LLM returned an empty response.)_"
    if "educational" not in text.lower():
        text = text + "\n\n_" + _EDUCATIONAL_DISCLAIMER + "_"
    return text


def _gather_for(role: str, ticker: str) -> tuple[str, bool]:
    if role == "options":
        return _gather_options_context(ticker)
    if role == "macro":
        return _gather_macro_context(ticker)
    if role == "valuation":
        return _gather_valuation_context(ticker)
    return ("Unknown role.", False)


def _build_prompt(
    role: str,
    ticker: str,
    trade_date: str,
    context: str,
    data_ok: bool,
    base_reports: dict[str, Any],
) -> tuple[str, str]:
    if role == "options":
        return (
            _shared_system_prompt("derivatives / options analyst"),
            _options_user_prompt(ticker, trade_date, context, data_ok),
        )
    if role == "macro":
        return (
            _shared_system_prompt("macro analyst"),
            _macro_user_prompt(
                ticker,
                trade_date,
                context,
                data_ok,
                str(base_reports.get("market_report", "")),
            ),
        )
    if role == "valuation":
        return (
            _shared_system_prompt("valuation / equity-research analyst"),
            _valuation_user_prompt(
                ticker,
                trade_date,
                context,
                data_ok,
                str(base_reports.get("fundamentals_report", "")),
            ),
        )
    raise ValueError(f"Unknown custom role: {role}")


def run_custom_agents(
    enabled_roles: list[str],
    ticker: str,
    trade_date: str,
    llm: Any,
    base_reports: dict[str, Any],
    *,
    gather_override: Callable[[str, str], tuple[str, bool]] | None = None,
) -> list[CustomAgentResult]:
    """Run each enabled custom role and return their reports.

    Unknown roles are skipped (with a stderr-style printed warning by the
    caller, not here, to keep this module side-effect free). The
    `gather_override` hook is for tests to inject deterministic context
    without touching yfinance or the network.
    """
    results: list[CustomAgentResult] = []
    for role in enabled_roles:
        if role not in CUSTOM_ROLE_REGISTRY:
            continue
        report_key, title = CUSTOM_ROLE_REGISTRY[role]
        gather = gather_override or _gather_for
        if gather_override is not None:
            context, data_ok = gather(role, ticker)
        else:
            context, data_ok = _gather_for(role, ticker)
        system, user = _build_prompt(
            role, ticker, trade_date, context, data_ok, base_reports
        )
        text = _invoke_llm(llm, system, user)
        if not data_ok and "data unavailable" not in text.lower():
            text = (
                "> **Data unavailable** — the upstream feed returned no "
                "data for this role; the section below is a structural "
                "placeholder, not analysis of live data.\n\n" + text
            )
        results.append(
            CustomAgentResult(
                role=role,
                report_key=report_key,
                title=title,
                text=text,
                data_available=data_ok,
            )
        )
    return results
