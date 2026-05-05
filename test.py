"""Ad-hoc smoke check of the yfinance dataflow path.

This is a hand-run probe, not part of the test suite. The real tests
live under ``tests/`` and are what CI / ``make test`` execute. Kept
only because the dataflow team occasionally wants a one-shot timing
read on the optimized ``get_stock_stats_indicators_window`` path.

Run:  ``python test.py``
Defaults to today's local date so the file does not go stale.
Override with ``TEST_AS_OF=YYYY-MM-DD python test.py`` if you need a
fixed point-in-time check.
"""

from __future__ import annotations

import os
import time
from datetime import date

from tradingagents.dataflows.y_finance import get_stock_stats_indicators_window


def main() -> int:
    as_of = os.environ.get("TEST_AS_OF") or date.today().isoformat()
    ticker = os.environ.get("TEST_TICKER", "AAPL")
    indicator = os.environ.get("TEST_INDICATOR", "macd")
    lookback = int(os.environ.get("TEST_LOOKBACK", "30"))

    print(f"Probing {indicator} on {ticker} @ {as_of} (lookback={lookback}d):")
    start_time = time.time()
    result = get_stock_stats_indicators_window(ticker, indicator, as_of, lookback)
    elapsed = time.time() - start_time

    print(f"Execution time: {elapsed:.2f} seconds")
    print(f"Result length:  {len(result)} characters")
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
