"""Beginner-friendly options-trading tutorial content.

A pure-Python module of plain-English explanations, action items, and
checklists used by the deterministic Options Analyzer. No I/O, no LLM,
no network calls — just text fixtures that the Markdown renderer and
the web UI both pull from so beginner content stays in one place.

Education / research only — not financial advice. Nothing in this
module recommends a specific trade or order.
"""

from __future__ import annotations


# ---------------------------------------------------------------------------
# Tutorial body — explained as if to a fifth grader
# ---------------------------------------------------------------------------
#
# Each entry is a short title + a fifth-grade-level explanation. Keep
# sentences short. Define jargon the first time it appears. Use trading
# card / lemonade-stand style analogies where helpful.

TUTORIAL_TITLE = "Options Tutorial — start here if you have never traded options"

TUTORIAL_INTRO = (
    "Options are like coupons. Each coupon lets you buy or sell 100 "
    "shares of a stock at a set price, but only until a certain date. "
    "You pay a small fee called a **premium** to get the coupon. If "
    "the coupon is useful by the deadline, you can use it or sell it. "
    "If it is not useful, the coupon expires worthless and you lose "
    "what you paid. That is why options can lose money very quickly."
)


TUTORIAL_SECTIONS: list[dict[str, str]] = [
    {
        "title": "Calls and puts",
        "body": (
            "A **call** is a coupon that lets you BUY a stock at a set "
            "price. People buy calls when they think the stock will go "
            "up. A **put** is a coupon that lets you SELL a stock at a "
            "set price. People buy puts when they think the stock will "
            "go down or want insurance. One option contract usually "
            "covers 100 shares."
        ),
    },
    {
        "title": "Strike price",
        "body": (
            "The **strike** is the price written on the coupon. For a "
            "call with a $100 strike, you can buy the stock for $100 "
            "even if the stock is trading at $130. For a put with a "
            "$100 strike, you can sell the stock for $100 even if it "
            "is trading at $70."
        ),
    },
    {
        "title": "Expiration",
        "body": (
            "Every option has a **deadline** called the expiration "
            "date. After that date the coupon is gone forever. Options "
            "lose value as the deadline gets closer — this is called "
            "**time decay**. Short-dated options (a few days out) can "
            "lose almost all their value in a single day."
        ),
    },
    {
        "title": "Premium",
        "body": (
            "The **premium** is the price of the coupon. You pay it if "
            "you BUY an option. You receive it if you SELL an option. "
            "Premiums are quoted per share, but each contract covers "
            "100 shares — so a $1.50 premium costs $150 per contract."
        ),
    },
    {
        "title": "Bid / ask spread",
        "body": (
            "The **bid** is the highest price someone is willing to "
            "PAY right now. The **ask** is the lowest price someone is "
            "willing to SELL for right now. The gap between them is "
            "the **spread**. A wide spread means buying and selling "
            "are far apart — you lose money on the way in AND on the "
            "way out. Beginners should avoid options with a spread "
            "wider than about 10% of the mid price."
        ),
    },
    {
        "title": "Open interest (OI)",
        "body": (
            "**Open interest** is how many contracts are open right "
            "now and not yet closed. It is a crowd-size measure. High "
            "OI means lots of people own this contract, which usually "
            "means it is easier to buy and sell without moving the "
            "price. Very low OI (under 50) means almost nobody owns "
            "it — you may not be able to get out cleanly."
        ),
    },
    {
        "title": "Volume",
        "body": (
            "**Volume** is how many contracts traded TODAY. If volume "
            "is zero, nobody traded this option today, and the last "
            "price you see may be very stale. High volume on a strike "
            "that has low OI means new positions are being opened — "
            "sometimes a hint that traders expect a move."
        ),
    },
    {
        "title": "Implied volatility (IV) and the expected move",
        "body": (
            "**Implied volatility** is the market's guess about how "
            "wiggly the stock will be before expiration. Higher IV "
            "means options cost more because big moves are expected. "
            "The **expected move** is a quick estimate of how far the "
            "stock might travel up or down by expiration based on "
            "the at-the-money straddle price. It is a one-sigma range — "
            "the stock stays inside it about two-thirds of the time."
        ),
    },
    {
        "title": "Covered calls",
        "body": (
            "If you already own 100 shares of a stock, you can **sell** "
            "a call against them. This is a **covered call**. You "
            "collect a premium today. In exchange, if the stock rallies "
            "above the strike by expiration, you have to sell your "
            "shares at the strike. Trade-off: you cap your upside in "
            "exchange for steady premium income. You still take all of "
            "the downside if the stock drops."
        ),
    },
    {
        "title": "Cash-secured puts",
        "body": (
            "If you have cash and would not mind owning the stock at a "
            "lower price, you can **sell** a put. This is a **cash-"
            "secured put**. You collect a premium today. In exchange, "
            "if the stock falls below the strike by expiration, you "
            "have to BUY 100 shares at the strike — so you must keep "
            "enough cash on hand (strike × 100). Trade-off: you get paid "
            "to wait, but if the stock crashes, you still buy it at the "
            "strike and now own a falling stock."
        ),
    },
    {
        "title": "Assignment risk",
        "body": (
            "When you SELL options, you do not control when they are "
            "exercised. If the option goes **in-the-money**, the buyer "
            "can demand their shares (call) or force their shares onto "
            "you (put) at any time before expiration — this is called "
            "**assignment**. You need the shares (covered call) or "
            "cash (cash-secured put) sitting in the account. If you do "
            "not understand assignment, do not sell options."
        ),
    },
    {
        "title": "Why options can lose money quickly",
        "body": (
            "Options are leveraged AND time-limited. Three ways to lose "
            "fast: (1) the stock moves the wrong way, (2) the stock "
            "moves nowhere and the option decays to zero by expiration, "
            "(3) implied volatility drops after you buy and the option "
            "loses value even if the stock does what you wanted. Many "
            "beginner option-buyers lose 100% of their premium because "
            "two of these three things happen at the same time."
        ),
    },
]


# ---------------------------------------------------------------------------
# UI panel sections
# ---------------------------------------------------------------------------


BEFORE_YOU_RUN: list[str] = [
    "Pick ONE ticker you already understand as a stock. Skip exotic "
    "tickers, leveraged ETFs, and meme names.",
    "Do not pick a ticker that has earnings inside the chosen "
    "expiration window unless you specifically want event exposure.",
    "Use 'nearest' expiration only if you understand that short-dated "
    "options decay extremely fast.",
    "Remember: this analyzer DOES NOT place orders. It produces a "
    "research report you read and discuss with someone qualified.",
]


HOW_TO_READ_THE_REPORT: list[str] = [
    "Start with the **Summary** — make sure the underlying price and "
    "expiration look right.",
    "Read the **Expected Move** to understand how far the market thinks "
    "the stock might travel before expiration.",
    "Check **Liquidity** — wide-spread, zero-volume rows are unsafe "
    "to trade even if the yield looks attractive.",
    "Treat **Covered-Call** and **Cash-Secured-Put** tables as "
    "research candidates only. They are sorted, not recommended.",
    "Take **Unusual Activity** flags with a grain of salt — they are "
    "hints, not predictions.",
    "End with the **Beginner Decision Checklist**. Do not act if you "
    "cannot tick every box.",
]


WHAT_NOT_TO_DO: list[str] = [
    "Do NOT buy out-of-the-money short-dated calls because they 'look "
    "cheap'. Cheap usually means the market thinks they will expire "
    "worthless.",
    "Do NOT chase wide-spread contracts. The spread alone can wipe "
    "out a winning trade.",
    "Do NOT sell options on a stock you would not be comfortable "
    "owning (cash-secured put) or selling (covered call).",
    "Do NOT trade through earnings, FDA dates, or other event windows "
    "without a plan for the move.",
    "Do NOT size a position so a 100% loss on the premium would matter "
    "to you. Beginners should use very small contract counts.",
    "Do NOT use real money before you have paper-traded the strategy "
    "and understood every line of the report.",
]


# ---------------------------------------------------------------------------
# Action items — short, educational, never directive about a specific trade
# ---------------------------------------------------------------------------


ACTION_ITEMS: dict[str, list[str]] = {
    "data_unavailable": [
        "Action item: Pick a different ticker or check that the data "
        "feed is online — do not guess at numbers when the chain is "
        "missing.",
    ],
    "general": [
        "Action item: Read every section of this report before treating "
        "any candidate as actionable.",
        "Action item: Paper trade first. Open a paper account at your "
        "broker and run the strategy for several expirations before "
        "risking real money.",
        "Action item: Do not trade if you cannot explain the strategy, "
        "the assignment risk, and the maximum loss in your own words.",
    ],
    "expected_move": [
        "Action item: If the expected move is large, expect bigger price "
        "swings — size positions smaller than usual.",
        "Action item: Compare the expected move to recent earnings "
        "moves before assuming the chain is calm.",
    ],
    "liquidity": [
        "Action item: Avoid illiquid contracts with wide spreads — the "
        "spread itself can be your largest loss.",
        "Action item: Prefer strikes with open interest above 500 and "
        "non-zero daily volume.",
    ],
    "covered_call": [
        "Action item: Only sell covered calls on shares you already "
        "own. Selling 'naked' calls has unlimited risk.",
        "Action item: Check for an upcoming earnings date inside the "
        "expiration — early assignment risk goes up around dividends "
        "and binary events.",
        "Action item: Be willing to sell your shares at the strike. If "
        "you would be unhappy capping upside there, the strike is too "
        "close.",
    ],
    "cash_secured_put": [
        "Action item: Keep the full strike × 100 in cash for every "
        "contract you sell. Do not use margin to fake the collateral.",
        "Action item: Check earnings, dividend, and product-launch "
        "dates inside the expiration window before selling puts.",
        "Action item: Be willing to BUY the stock at the strike. If you "
        "would not own it at that price, the strike is wrong.",
    ],
    "unusual_activity": [
        "Action item: Treat unusual-activity flags as a research "
        "starting point, not a buy signal. Always verify with news "
        "before acting.",
    ],
}


# ---------------------------------------------------------------------------
# Beginner decision checklist
# ---------------------------------------------------------------------------


BEGINNER_CHECKLIST: list[str] = [
    "I can explain the strategy out loud, including the worst-case "
    "outcome.",
    "Liquidity is OK: open interest is healthy and daily volume is "
    "non-zero.",
    "Bid/ask spread is tight (under ~10% of the mid price).",
    "My maximum loss is defined and I am OK with losing that amount.",
    "I have checked for earnings, dividends, or known events inside "
    "the expiration window.",
    "Position size is small — a 100% loss on the premium would not "
    "hurt my finances.",
    "I have paper-traded this exact strategy first.",
    "I understand assignment risk and have the shares (covered call) "
    "or cash (cash-secured put) sitting in the account.",
]


# ---------------------------------------------------------------------------
# Glossary of metrics shown inside the report — used to inject hints in
# the Markdown so a beginner reading top-to-bottom knows what each
# number means and how to interpret it.
# ---------------------------------------------------------------------------


METRIC_HINTS: dict[str, str] = {
    "expected_move": (
        "Expected move = the rough one-standard-deviation range the "
        "market is pricing in for the stock by expiration. Stocks stay "
        "inside this range about two-thirds of the time. A bigger "
        "expected move means the chain is pricing in more uncertainty."
    ),
    "put_call_ratio": (
        "Put/Call ratio = puts traded ÷ calls traded. Above 1.0 means "
        "more put activity than call activity. A spike can hint at "
        "hedging or bearish positioning, but it is NOT a reliable "
        "directional signal on its own."
    ),
    "liquidity_score": (
        "Liquidity score = a 0..100 blend of open interest, daily "
        "volume, and bid/ask spread width. Higher is easier to trade. "
        "Below ~40 means the contract is hard to enter and hard to "
        "exit at a fair price."
    ),
    "bid_ask_spread": (
        "Bid/ask spread = ask − bid. A wider spread is a hidden cost — "
        "you pay it on the way in AND on the way out. Quoted as a % of "
        "the mid price for fair comparison across strikes."
    ),
    "open_interest": (
        "Open interest (OI) = total contracts currently open at this "
        "strike. High OI generally means the strike is liquid and "
        "popular. OI under ~50 usually means thin liquidity."
    ),
    "volume": (
        "Volume = contracts traded today at this strike. Zero volume = "
        "no trading activity today, so the last price may be stale. "
        "High volume + low OI = new positions opening."
    ),
    "premium_yield": (
        "Premium yield % = premium received ÷ collateral. For covered "
        "calls the collateral is the stock you own; for cash-secured "
        "puts it is the cash held aside. A higher yield usually means "
        "more risk — there is no free lunch."
    ),
    "breakeven": (
        "Breakeven = the stock price at which the strategy as a whole "
        "breaks even at expiration. Below it (covered call) or above "
        "it (CSP) you are net negative on the trade."
    ),
    "annualized_yield": (
        "Annualized yield % = the premium yield scaled to one year, "
        "assuming the trade can be repeated. It is a comparison tool, "
        "NOT a guarantee — premiums change every cycle."
    ),
    "iv": (
        "IV (implied volatility) = the market's guess at how wiggly "
        "the stock will be by expiration, expressed as an annualized %. "
        "High IV makes options more expensive on both sides."
    ),
    "vol_oi_ratio": (
        "Vol/OI ratio = today's volume ÷ open interest at that strike. "
        "Ratios above ~2.0 with meaningful volume are flagged as "
        "unusual — possibly fresh positioning, possibly a hedge. "
        "Treat as a research hint."
    ),
}


# ---------------------------------------------------------------------------
# Public renderers
# ---------------------------------------------------------------------------


def render_tutorial_markdown() -> str:
    """Render the full beginner tutorial as standalone Markdown.

    Used by the Markdown report (when beginner mode is on, default ON)
    and by the web UI's Options Tutorial panel.
    """
    lines: list[str] = []
    lines.append(f"# {TUTORIAL_TITLE}")
    lines.append("")
    lines.append(TUTORIAL_INTRO)
    lines.append("")
    lines.append("> **Education / research only.** This tool never places "
                 "trades and never recommends a specific contract. Treat "
                 "every candidate as something to RESEARCH, not buy.")
    lines.append("")

    lines.append("## Plain-English glossary")
    lines.append("")
    for sec in TUTORIAL_SECTIONS:
        lines.append(f"### {sec['title']}")
        lines.append("")
        lines.append(sec["body"])
        lines.append("")

    lines.append("## Before you run the analyzer")
    lines.append("")
    for item in BEFORE_YOU_RUN:
        lines.append(f"- {item}")
    lines.append("")

    lines.append("## How to read the report")
    lines.append("")
    for item in HOW_TO_READ_THE_REPORT:
        lines.append(f"- {item}")
    lines.append("")

    lines.append("## What NOT to do")
    lines.append("")
    for item in WHAT_NOT_TO_DO:
        lines.append(f"- {item}")
    lines.append("")

    return "\n".join(lines)


def render_checklist_markdown() -> str:
    """Render the Beginner Decision Checklist as a Markdown task list."""
    lines: list[str] = []
    lines.append("## Beginner Decision Checklist")
    lines.append("")
    lines.append(
        "Before treating any candidate as actionable, walk through this "
        "checklist. Do not act unless you can tick every box honestly."
    )
    lines.append("")
    for item in BEGINNER_CHECKLIST:
        lines.append(f"- [ ] {item}")
    lines.append("")
    lines.append(
        "_If any box is unchecked, the answer is to paper-trade and "
        "research more — not to enter a real position._"
    )
    lines.append("")
    return "\n".join(lines)


def action_items_for(section: str) -> list[str]:
    """Return the action items for a given report section.

    Sections: ``general``, ``expected_move``, ``liquidity``,
    ``covered_call``, ``cash_secured_put``, ``unusual_activity``,
    ``data_unavailable``. Unknown sections return an empty list (the
    caller decides whether to add a fallback).
    """
    return list(ACTION_ITEMS.get(section, []))


def metric_hint(name: str) -> str | None:
    """Return the plain-English hint for a metric, or None if unknown."""
    return METRIC_HINTS.get(name)


def render_html_panel() -> str:
    """Render the tutorial panel as static HTML for the web UI.

    Plain HTML, no JS, no external assets. The web app embeds it inside
    a collapsible ``<details>`` so the tutorial is always available but
    not in the user's way once they understand it.
    """
    parts: list[str] = []
    parts.append("<div class=\"options-tutorial\">")
    parts.append(f"<p class=\"intro\">{_html_escape(TUTORIAL_INTRO)}</p>")

    parts.append("<h3>Plain-English glossary</h3>")
    parts.append("<dl class=\"glossary\">")
    for sec in TUTORIAL_SECTIONS:
        parts.append(f"<dt>{_html_escape(sec['title'])}</dt>")
        parts.append(f"<dd>{_html_escape(sec['body'])}</dd>")
    parts.append("</dl>")

    parts.append("<h3>Before you run</h3><ul>")
    for item in BEFORE_YOU_RUN:
        parts.append(f"<li>{_html_escape(item)}</li>")
    parts.append("</ul>")

    parts.append("<h3>How to read the report</h3><ul>")
    for item in HOW_TO_READ_THE_REPORT:
        parts.append(f"<li>{_html_escape(item)}</li>")
    parts.append("</ul>")

    parts.append("<h3>What NOT to do</h3><ul>")
    for item in WHAT_NOT_TO_DO:
        parts.append(f"<li>{_html_escape(item)}</li>")
    parts.append("</ul>")

    parts.append("<h3>Beginner decision checklist</h3><ul>")
    for item in BEGINNER_CHECKLIST:
        parts.append(f"<li>{_html_escape(item)}</li>")
    parts.append("</ul>")

    parts.append("<p class=\"disclaimer\">Education / research only — "
                 "no trades placed, no specific contract recommended.</p>")
    parts.append("</div>")
    return "".join(parts)


def _html_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace("\"", "&quot;")
    )
