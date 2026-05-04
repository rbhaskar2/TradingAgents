# TradingAgents one-go convenience targets.
#
# All targets shell out to `scaffold/run_one_go.py` so the underlying
# CLI stays the source of truth. Override flags via TICKER, TICKERS,
# CSV, DEPTH, PROVIDER, MODEL, TRADE_DATE.
#
# Examples:
#   make setup
#   make test
#   make quote TICKERS="UNH NVDA AAPL"
#   make single TICKER=NVDA
#   make multi TICKERS="AAPL MSFT GOOGL" DEPTH=deep
#   make portfolio CSV=~/Downloads/positions.csv
#   make retirement
#   make single-dry TICKER=NVDA

PY ?= python
ONEGO := $(PY) scaffold/run_one_go.py

TICKER     ?= NVDA
TICKERS    ?= NVDA AAPL
CSV        ?=
TRADE_DATE ?= 2026-05-01
DEPTH      ?= lite
PROVIDER   ?= ollama
MODEL      ?= qwen2.5:14b

COMMON_FLAGS := \
	--trade-date $(TRADE_DATE) \
	--depth $(DEPTH) \
	--provider $(PROVIDER) \
	--deep-model $(MODEL) \
	--quick-model $(MODEL)

UI_PORT ?= 8765
UI_HOST ?= 127.0.0.1

.PHONY: help setup test quote single multi portfolio retirement \
	single-dry multi-dry portfolio-dry retirement-dry \
	preflight preflight-net preflight-smoke ui

help:
	@echo "Targets:"
	@echo "  setup          Print macOS setup checklist"
	@echo "  preflight      Local app health check (offline)"
	@echo "  preflight-net  Same, plus probe Ollama + yfinance"
	@echo "  preflight-smoke Same as preflight-net, plus dry-run smoke"
	@echo "  test           Run scaffold unit tests (offline)"
	@echo "  quote          Live Alpaca quote      (TICKERS=...)"
	@echo "  single         Single-ticker report   (TICKER=...)"
	@echo "  multi          Multi-ticker report    (TICKERS=...)"
	@echo "  portfolio      Positions CSV → Word   (CSV=...)"
	@echo "  retirement     Run retirement preset"
	@echo "  ui             Launch local browser UI (loopback only)"
	@echo "  *-dry          Same as above but pass --dry-run"

preflight:
	$(ONEGO) preflight

preflight-net:
	$(ONEGO) preflight --check-network

preflight-smoke:
	$(ONEGO) preflight --check-network --smoke

setup:
	$(ONEGO) setup

test:
	$(ONEGO) test

quote:
	$(ONEGO) quote $(TICKERS)

single:
	$(ONEGO) single $(TICKER) $(COMMON_FLAGS)

multi:
	$(ONEGO) multi $(TICKERS) $(COMMON_FLAGS)

portfolio:
	@if [ -z "$(CSV)" ]; then echo "CSV=<path> is required"; exit 2; fi
	$(ONEGO) portfolio --csv $(CSV) $(COMMON_FLAGS)

retirement:
	$(ONEGO) retirement $(COMMON_FLAGS)

single-dry:
	$(ONEGO) single $(TICKER) $(COMMON_FLAGS) --dry-run

multi-dry:
	$(ONEGO) multi $(TICKERS) $(COMMON_FLAGS) --dry-run

portfolio-dry:
	@if [ -z "$(CSV)" ]; then echo "CSV=<path> is required"; exit 2; fi
	$(ONEGO) portfolio --csv $(CSV) $(COMMON_FLAGS) --dry-run

retirement-dry:
	$(ONEGO) retirement $(COMMON_FLAGS) --dry-run

ui:
	$(ONEGO) ui --host $(UI_HOST) --port $(UI_PORT) --default-trade-date $(TRADE_DATE)
