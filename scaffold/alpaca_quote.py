"""Quick Alpaca quote CLI.

Fetches the latest NBBO quote for one or more tickers using the
read-only Alpaca client. Loads credentials from `.env` / environment
using the same names the rest of the integration uses
(``ALPACA_API_KEY`` / ``ALPACA_SECRET_KEY``, with
``APCA_API_KEY_ID`` / ``APCA_API_SECRET_KEY`` as fallbacks).

Exits non-zero with a clear stderr message if credentials, config,
or required dependencies are missing. Order placement is NOT
implemented and is impossible via this script.

Usage:
    python scaffold/alpaca_quote.py UNH
    python scaffold/alpaca_quote.py NVDA AAPL TSLA
    python scaffold/alpaca_quote.py --mode live UNH
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def _fail(msg: str, code: int = 2) -> int:
    print(f"[alpaca-quote] {msg}", file=sys.stderr)
    return code


def _load_dotenv_if_available() -> None:
    """Load .env from repo root if python-dotenv is installed.

    Missing python-dotenv is not fatal — the user may have exported
    credentials directly. We just skip silently in that case.
    """
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(REPO_ROOT / ".env")


def _format_quote(symbol: str, payload: dict[str, Any]) -> str:
    """Render the latest-quote payload as a one-block readable string.

    Alpaca returns ``{"symbol": "...", "quote": {"t": ..., "bp": ..., ...}}``.
    Fields used: ``ap``/``as`` (ask price/size), ``bp``/``bs`` (bid
    price/size), ``ax``/``bx`` (exchange codes), ``t`` (timestamp).
    """
    quote = payload.get("quote") if isinstance(payload, dict) else None
    sym = (payload.get("symbol") if isinstance(payload, dict) else None) or symbol
    if not isinstance(quote, dict):
        return f"{sym}: no quote returned (payload={json.dumps(payload, default=str)})"

    ts = quote.get("t", "?")
    bid = quote.get("bp", "?")
    bid_sz = quote.get("bs", "?")
    bid_ex = quote.get("bx", "?")
    ask = quote.get("ap", "?")
    ask_sz = quote.get("as", "?")
    ask_ex = quote.get("ax", "?")

    spread: str
    try:
        if ask not in (None, "?") and bid not in (None, "?"):
            spread = f"{float(ask) - float(bid):.4f}"
        else:
            spread = "?"
    except (TypeError, ValueError):
        spread = "?"

    return (
        f"{sym}\n"
        f"  time:   {ts}\n"
        f"  bid:    {bid} x {bid_sz} ({bid_ex})\n"
        f"  ask:    {ask} x {ask_sz} ({ask_ex})\n"
        f"  spread: {spread}"
    )


def _build_settings(mode: str):
    """Build AlpacaSettings for a quote-only run.

    We don't require ``alpaca.enabled: true`` in any YAML — this CLI is
    a standalone smoke test, so it builds settings directly from the
    requested mode and the environment.
    """
    from tradingagents.dataflows.alpaca import load_alpaca_settings

    return load_alpaca_settings(
        config={
            "alpaca": {
                "enabled": True,
                "mode": mode,
                "use_for_market_data": True,
                "use_for_account_snapshot": False,
                "allow_order_placement": False,
            }
        }
    )


def run(tickers: list[str], mode: str) -> int:
    _load_dotenv_if_available()

    try:
        from tradingagents.dataflows.alpaca import (
            AlpacaAuthError,
            AlpacaClient,
            AlpacaConfigError,
        )
    except ImportError as exc:
        return _fail(
            f"failed to import the tradingagents Alpaca module: {exc}. "
            "Run `pip install -e .` from the repo root.",
            code=3,
        )

    try:
        import requests
    except ImportError:
        return _fail(
            "the `requests` package is required. Run `pip install -e .` "
            "from the repo root.",
            code=3,
        )

    try:
        settings = _build_settings(mode)
    except AlpacaConfigError as exc:
        return _fail(f"config error: {exc}")

    if not settings.has_credentials:
        return _fail(
            "Alpaca credentials missing. Set ALPACA_API_KEY and "
            "ALPACA_SECRET_KEY (or APCA_API_KEY_ID / APCA_API_SECRET_KEY) "
            "in your environment or in a .env file at the repo root."
        )

    client = AlpacaClient(settings)
    rc = 0
    for raw_ticker in tickers:
        ticker = raw_ticker.strip().upper()
        if not ticker:
            continue
        try:
            payload = client.get_latest_quote(ticker)
        except AlpacaAuthError as exc:
            print(_format_error(ticker, str(exc)), file=sys.stderr)
            return 4
        except requests.RequestException as exc:
            print(_format_error(ticker, repr(exc)), file=sys.stderr)
            rc = 1
            continue
        except Exception as exc:  # noqa: BLE001 — top-level CLI surface
            print(_format_error(ticker, repr(exc)), file=sys.stderr)
            rc = 1
            continue
        print(_format_quote(ticker, payload))
    return rc


def _format_error(ticker: str, msg: str) -> str:
    return f"[alpaca-quote] {ticker}: {msg}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch the latest Alpaca NBBO quote for one or more tickers.",
    )
    parser.add_argument(
        "tickers",
        nargs="+",
        help="One or more ticker symbols (case-insensitive), e.g. UNH NVDA AAPL.",
    )
    parser.add_argument(
        "--mode",
        choices=("paper", "live"),
        default="live",
        help=(
            "Which Alpaca trading endpoint to associate with the request. "
            "Market data is served from data.alpaca.markets in either mode, "
            "but the credential set must match the mode (paper key vs live "
            "key). Default: live."
        ),
    )
    args = parser.parse_args(argv)
    return run(args.tickers, args.mode)


if __name__ == "__main__":
    raise SystemExit(main())
