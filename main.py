"""Ad-hoc demo of the upstream TradingAgents API.

This is **not** the recommended entry point for new users. Prefer
``python scaffold/run_one_go.py single <TICKER>`` (or ``make single
TICKER=<TICKER>``), which centralizes config, defaults, and safety
rails. This script is kept only as a minimal illustration of how the
upstream ``TradingAgentsGraph.propagate(...)`` call shape looks.

Education / research only — not financial advice. No order placement.
"""

from __future__ import annotations

import os
import sys
from datetime import date

from dotenv import load_dotenv

from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.graph.trading_graph import TradingAgentsGraph

# Load environment variables from .env file
load_dotenv()


def _today_iso() -> str:
    return date.today().isoformat()


def _resolve_trade_date(argv: list[str]) -> str:
    """Use the first CLI arg if it looks like YYYY-MM-DD, else today."""
    if len(argv) >= 2 and len(argv[1]) == 10 and argv[1][4] == "-" and argv[1][7] == "-":
        return argv[1]
    return _today_iso()


def main() -> int:
    config = DEFAULT_CONFIG.copy()
    # Allow callers to swap the model without editing the file.
    config["deep_think_llm"] = os.environ.get(
        "TRADINGAGENTS_DEFAULT_MODEL", "gpt-5.4-mini"
    )
    config["quick_think_llm"] = os.environ.get(
        "TRADINGAGENTS_DEFAULT_MODEL", "gpt-5.4-mini"
    )
    config["max_debate_rounds"] = 1

    config["data_vendors"] = {
        "core_stock_apis": "yfinance",
        "technical_indicators": "yfinance",
        "fundamental_data": "yfinance",
        "news_data": "yfinance",
    }

    ticker = sys.argv[2] if len(sys.argv) >= 3 else "NVDA"
    trade_date = _resolve_trade_date(sys.argv)

    ta = TradingAgentsGraph(debug=True, config=config)
    _, decision = ta.propagate(ticker, trade_date)
    print(decision)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
