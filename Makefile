# TradingAgents one-go convenience targets.
#
# All targets shell out to `scaffold/run_one_go.py` so the underlying
# CLI stays the source of truth. Override flags via TICKER, TICKERS,
# CSV, DEPTH, PROVIDER, MODEL, TRADE_DATE.
#
# Examples (illustrative — substitute your own tickers / paths):
#   make setup
#   make test
#   make quote TICKERS="$$YOUR_QUOTE_TICKERS"
#   make single TICKER=$$YOUR_TICKER
#   make multi  TICKERS="$$YOUR_TICKERS" DEPTH=deep
#   make portfolio CSV=$$YOUR_POSITIONS_CSV
#   make retirement
#   make single-dry TICKER=$$YOUR_TICKER
#
# Concrete examples without env vars:
#   make single TICKER=NVDA
#   make multi  TICKERS="AAPL MSFT GOOGL" DEPTH=deep
#   make portfolio CSV=~/Downloads/positions.csv
#
# TRADE_DATE defaults to today's local date (see below) — override with
# TRADE_DATE=YYYY-MM-DD only when you need a back-dated reproducible run.

PY ?= python
ONEGO := $(PY) scaffold/run_one_go.py

TICKER     ?= NVDA
TICKERS    ?= NVDA AAPL
CSV        ?=
# Default trade date follows the wall clock — override with
# `make single TRADE_DATE=2026-04-15` for a back-dated run.
TRADE_DATE ?= $(shell date +%Y-%m-%d)
DEPTH      ?= lite
PROVIDER   ?= ollama
# Default Ollama model. Override per-invocation with `make ... MODEL=<name>`,
# or project-wide with `export TRADINGAGENTS_DEFAULT_MODEL=<name>` (the
# CLI / web UI / language guard all read the same env var).
MODEL      ?= $(or $(TRADINGAGENTS_DEFAULT_MODEL),qwen2.5:14b)

COMMON_FLAGS := \
	--trade-date $(TRADE_DATE) \
	--depth $(DEPTH) \
	--provider $(PROVIDER) \
	--deep-model $(MODEL) \
	--quick-model $(MODEL)

UI_PORT ?= 8765
UI_HOST ?= 127.0.0.1

.PHONY: help setup test quote single multi portfolio retirement \
	retirement-funds options \
	single-dry multi-dry portfolio-dry retirement-dry \
	preflight preflight-net preflight-smoke ui \
	status clean-runs clean-uploads clean-all secret-scan \
	reports-list reports-xlsx reports-clean-unkept \
	reports-clean-uploads reports-clean-logs \
	signals-sync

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
	@echo "  retirement-funds  Deterministic mutual-fund/target-date analyzer (CSV=...)"
	@echo "  options        Deterministic options-chain analyzer (TICKER=..., EXPIRATION=..., STRATEGY=...)"
	@echo "  ui             Launch local browser UI (loopback only)"
	@echo "  *-dry          Same as above but pass --dry-run"
	@echo "  status         Repo + runs/uploads disk usage and counts"
	@echo "  clean-runs     Remove scaffold/runs/* (keep the directory)"
	@echo "  clean-uploads  Remove scaffold/uploads/* (keep the directory)"
	@echo "  clean-all      clean-runs + clean-uploads"
	@echo "  secret-scan    grep staged diff for likely secrets before commit"
	@echo "  reports-list   List discovered report runs (table)"
	@echo "  reports-xlsx   Combine reports into XLSX (XLSX=path; KEPT_ONLY=1)"
	@echo "  reports-clean-unkept   Delete every run NOT marked kept"
	@echo "  reports-clean-uploads  Empty scaffold/uploads"
	@echo "  reports-clean-logs     Empty scaffold/runs/_web_logs"
	@echo "  signals-sync   Import new signals + refresh exports (WITH_BACKTEST=1 also runs backtest)"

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

# Deterministic retirement-fund roster analyzer (no LLM, no network).
# Pass CSV=<path>; optional OUTPUT_DIR. Skip DOCX with NO_DOCX=1.
retirement-funds:
	@if [ -z "$(CSV)" ]; then echo "CSV=<path> is required"; exit 2; fi
	$(ONEGO) retirement-funds --csv $(CSV) \
		$(if $(OUTPUT_DIR),--output-dir $(OUTPUT_DIR),) \
		$(if $(NO_DOCX),--no-docx,)

single-dry:
	$(ONEGO) single $(TICKER) $(COMMON_FLAGS) --dry-run

multi-dry:
	$(ONEGO) multi $(TICKERS) $(COMMON_FLAGS) --dry-run

portfolio-dry:
	@if [ -z "$(CSV)" ]; then echo "CSV=<path> is required"; exit 2; fi
	$(ONEGO) portfolio --csv $(CSV) $(COMMON_FLAGS) --dry-run

retirement-dry:
	$(ONEGO) retirement $(COMMON_FLAGS) --dry-run

# Deterministic options-chain analyzer (no LLM, no network beyond the
# read-only options provider). Pass TICKER=NVDA; optional
# EXPIRATION=2026-06-19 (or 'nearest', the default) and STRATEGY=
# "covered_call,cash_secured_put" to limit the strategies. OUTPUT_DIR
# overrides where the Markdown / JSON reports are written.
EXPIRATION ?= nearest
STRATEGY   ?=
options:
	@if [ -z "$(TICKER)" ]; then echo "TICKER=<symbol> is required"; exit 2; fi
	$(ONEGO) options $(TICKER) --expiration $(EXPIRATION) \
		$(if $(STRATEGY),--strategy $(STRATEGY),) \
		$(if $(OUTPUT_DIR),--output-dir $(OUTPUT_DIR),)

ui:
	$(ONEGO) ui --host $(UI_HOST) --port $(UI_PORT) --default-trade-date $(TRADE_DATE)

# ----- maintenance helpers ---------------------------------------------------
# `status` prints a quick health snapshot: branch, dirty files, runs/uploads
# disk usage, and report counts. Safe to run any time.
status:
	@echo "branch:    $$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo not-a-git-repo)"
	@echo "head:      $$(git log -1 --pretty=format:'%h %s' 2>/dev/null || echo n/a)"
	@echo "dirty:     $$(git status --porcelain 2>/dev/null | wc -l | tr -d ' ') file(s)"
	@echo "runs dir:  $$(du -sh scaffold/runs 2>/dev/null | cut -f1 || echo missing) ($$(find scaffold/runs -type f 2>/dev/null | wc -l | tr -d ' ') file(s))"
	@echo "uploads:   $$(du -sh scaffold/uploads 2>/dev/null | cut -f1 || echo missing) ($$(find scaffold/uploads -type f 2>/dev/null | wc -l | tr -d ' ') file(s))"
	@echo "env file:  $$( [ -f .env ] && echo present || echo missing )"

# Remove generated reports / logs but keep the directory so the web UI's
# uploads/runs paths still exist on next launch.
clean-runs:
	@if [ -d scaffold/runs ]; then \
		find scaffold/runs -mindepth 1 -delete; \
		echo "[clean] scaffold/runs emptied"; \
	else \
		echo "[clean] scaffold/runs missing — nothing to do"; \
	fi

clean-uploads:
	@if [ -d scaffold/uploads ]; then \
		find scaffold/uploads -mindepth 1 -delete; \
		echo "[clean] scaffold/uploads emptied"; \
	else \
		echo "[clean] scaffold/uploads missing — nothing to do"; \
	fi

clean-all: clean-runs clean-uploads

# Best-effort scan of the *staged* diff for things that look like secrets.
# Exits 1 if anything matches so you can wire it into pre-commit if you want.
secret-scan:
	@out=$$(git diff --cached | grep -iE '(api[_-]?key|secret|token|password)\s*[=:]\s*["'\'']?[A-Za-z0-9_\-]{12,}' || true); \
	if [ -n "$$out" ]; then \
		echo "[secret-scan] possible secret in staged diff:"; \
		echo "$$out"; \
		exit 1; \
	else \
		echo "[secret-scan] no obvious secrets in staged diff"; \
	fi

# ----- report library helpers ------------------------------------------------
# Discover, summarize, and tidy the artifacts in scaffold/runs.
# All commands shell out to `run_one_go.py reports`; safe path handling
# is enforced there. Override XLSX with `make reports-xlsx XLSX=/tmp/x.xlsx`.

XLSX       ?= scaffold/runs/reports_summary.xlsx
KEPT_ONLY  ?=

reports-list:
	$(ONEGO) reports list

reports-xlsx:
	$(ONEGO) reports export --xlsx $(XLSX) \
		$(if $(KEPT_ONLY),--kept-only,)

reports-clean-unkept:
	$(ONEGO) reports clean --unkept --yes

reports-clean-uploads:
	$(ONEGO) reports clean --uploads --yes

reports-clean-logs:
	$(ONEGO) reports clean --logs --yes

# ----- signal store + auto-export -------------------------------------------
# `signals-sync` runs the canonical import → export (→ optional backtest)
# pipeline. After every run.py the same hook fires automatically — this
# target is here for ad-hoc CLI use and CI smoke tests. Override with
# WITH_BACKTEST=1 to force the read-only forward-return pass on.

WITH_BACKTEST ?=

.PHONY: signals-sync

signals-sync:
	$(ONEGO) signals sync \
		$(if $(WITH_BACKTEST),--with-backtest,)
