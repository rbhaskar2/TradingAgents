<p align="center">
  <img src="assets/TauricResearch.png" style="width: 60%; height: auto;">
</p>

<div align="center" style="line-height: 1;">
  <a href="https://arxiv.org/abs/2412.20138" target="_blank"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2412.20138-B31B1B?logo=arxiv"/></a>
  <a href="https://discord.com/invite/hk9PGKShPK" target="_blank"><img alt="Discord" src="https://img.shields.io/badge/Discord-TradingResearch-7289da?logo=discord&logoColor=white&color=7289da"/></a>
  <a href="./assets/wechat.png" target="_blank"><img alt="WeChat" src="https://img.shields.io/badge/WeChat-TauricResearch-brightgreen?logo=wechat&logoColor=white"/></a>
  <a href="https://x.com/TauricResearch" target="_blank"><img alt="X Follow" src="https://img.shields.io/badge/X-TauricResearch-white?logo=x&logoColor=white"/></a>
  <br>
  <a href="https://github.com/TauricResearch/" target="_blank"><img alt="Community" src="https://img.shields.io/badge/Join_GitHub_Community-TauricResearch-14C290?logo=discourse"/></a>
</div>

<div align="center">
  <!-- Keep these links. Translations will automatically update with the README. -->
  <a href="https://www.readme-i18n.com/TauricResearch/TradingAgents?lang=de">Deutsch</a> | 
  <a href="https://www.readme-i18n.com/TauricResearch/TradingAgents?lang=es">Español</a> | 
  <a href="https://www.readme-i18n.com/TauricResearch/TradingAgents?lang=fr">français</a> | 
  <a href="https://www.readme-i18n.com/TauricResearch/TradingAgents?lang=ja">日本語</a> | 
  <a href="https://www.readme-i18n.com/TauricResearch/TradingAgents?lang=ko">한국어</a> | 
  <a href="https://www.readme-i18n.com/TauricResearch/TradingAgents?lang=pt">Português</a> | 
  <a href="https://www.readme-i18n.com/TauricResearch/TradingAgents?lang=ru">Русский</a> | 
  <a href="https://www.readme-i18n.com/TauricResearch/TradingAgents?lang=zh">中文</a>
</div>

---

# TradingAgents: Multi-Agents LLM Financial Trading Framework

## Current unified branch: `unified-institutional-app`

This branch consolidates every feature track into one app. It is the recommended
working branch for the local research scaffold. Hard guarantees are unchanged:
loopback-only UI, **no order placement**, no secrets in commits.

```bash
# 1. setup (Mac / Linux, repo root)
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
cp .env.example .env          # then fill in keys via the manager below

# 2. preflight (deps, env, Ollama, yfinance)
python3 scaffold/run_one_go.py preflight

# 3. local browser UI (loopback, no order placement)
python3 scaffold/run_one_go.py ui                       # http://127.0.0.1:8765/
#  → Settings tab has "API keys" and "Data sources" panels.

# 4. API keys — never paste secrets on the CLI
python3 scaffold/run_one_go.py keys list
python3 scaffold/run_one_go.py keys check
python3 scaffold/run_one_go.py keys set OPENAI_API_KEY  # prompts via getpass
python3 scaffold/run_one_go.py keys unset OPENAI_API_KEY

# 5. single / multi / portfolio runs
python3 scaffold/run_one_go.py single  --ticker NVDA --trade-date 2026-05-06
python3 scaffold/run_one_go.py multi   --tickers NVDA,AAPL,MSFT --trade-date 2026-05-06
python3 scaffold/run_one_go.py portfolio --csv path/to/portfolio.csv

# 6. deterministic, no-LLM modes
python3 scaffold/run_one_go.py options          --ticker SPY     # read-only options analyzer
python3 scaffold/run_one_go.py retirement-funds --csv path/to/funds.csv
python3 scaffold/run_one_go.py retirement                        # curated preset

# 6b. CSV auto-detection (one upload, right mode picked for you)
python3 scaffold/run_one_go.py csv inspect --csv path/to/anything.csv          # classify only
python3 scaffold/run_one_go.py csv run     --csv path/to/anything.csv --auto   # classify + run

# 7. report library — list / Excel export / clean
python3 scaffold/run_one_go.py reports list
python3 scaffold/run_one_go.py reports export --out reports.xlsx
python3 scaffold/run_one_go.py reports clean

# 8. scaffold offline tests
python3 scaffold/run_one_go.py test
```

### CSV auto-detection

The web UI and CLI share a single CSV classifier (`scaffold/csv_classifier.py`)
that inspects an uploaded file and routes it to the right mode automatically.
Supported shapes:

| Detected shape                | Recommended mode    | Example columns                                                |
|-------------------------------|---------------------|----------------------------------------------------------------|
| Retirement mutual-fund roster | `retirement-funds`  | Tier, Symbol, Fund Name, Asset Class, 1Y/3Y/5Y/10Y returns     |
| Brokerage / Fidelity positions| `portfolio`         | Symbol, Description, Quantity, Current Value, Cost Basis       |
| Generic ticker list           | `multi` (or single) | Symbol (one column, with or without a header row)              |
| Options watchlist             | `options`           | Symbol, Expiration, Strike, Call/Put                           |
| Saved signal export           | `signals import`    | ticker, trade_date, signal, confidence, horizon                |
| Unsupported / ambiguous       | none — manual pick  | (no Symbol column found, or markers conflict)                  |

Behavior:

- **Web UI**: Pick a CSV. The preview shows `Detected: Retirement mutual-fund
  roster` (or whichever shape it is), the symbols extracted, any rows that
  were excluded (cash, money-market funds, CUSIPs, "Pending Activity"), and a
  one-click *"Use recommended mode"* button. Choose mode `auto` to let the
  classifier decide on submit; if the user picks `portfolio` but the CSV is
  actually a retirement roster, the classifier will still re-route to the
  deterministic `retirement-funds` analyzer rather than running the stock
  TradingAgents graph on a fund roster.
- **CLI**: `python scaffold/run_one_go.py csv inspect --csv FILE` prints a
  human summary; add `--json` for the full classifier dict. `csv run --csv
  FILE --auto` will also run the recommended subcommand in-process. Below
  the confidence threshold (`0.7`) the CLI refuses to auto-run and asks you
  to pick a subcommand explicitly.

Symbol normalization:

- `BRKB`, `BRK B`, `BRK.B` → `BRK-B`
- `ETH/USD`, `BTC/USD` → `ETH-USD` / `BTC-USD`
- 9-digit CUSIPs (`037833100`) → excluded (not a tradeable Yahoo ticker)
- Cash / money-market markers (`SPAXX**`, `FCASH`, `FDRXX`, …) → excluded
- "Pending Activity", "Cash", subtotal rows → excluded

Security:

- 5 MB upload cap (matches `MAX_UPLOAD_BYTES` in the web UI).
- Filenames sanitized, path-traversal-safe; uploads always land inside
  `scaffold/uploads/<timestamp>_<safe-name>.csv`.
- The classifier never logs cell values from the CSV — only column names,
  symbol candidates, and exclusion reasons.
- No `shell=True`, no order placement, no network calls in the classifier.

### Phase-3 institutional controls (read-only research toggles)

Phase-3 modules (backtest, TCA, liquidity, risk, audit, readiness) are wired into
the agent graph and exposed through the `single` / `multi` / `portfolio` runs.
They are read-only by construction (no order placement, no broker writes). To
enable / tune them, set the relevant `PHASE3_*` env vars in `.env` (see
`.env.example` and `SECURITY.md` for the full list and guarantees) — there are
no separate CLI subcommands; the controls activate automatically when the env
vars are present.

## Phase 0 model-risk notes (read this first)

This project is **research / educational software** that orchestrates LLM
agents and a few deterministic numeric helpers. It is **not** a calibrated
quant model. Phase-0 hardening (branch `phase0-quant-hardening`) tightens
several places where the previous code implied more rigor than it
actually had:

- **Options expected-move heuristic.** The expected-move calculation in
  `scaffold/options_analyzer.py` is straddle-implied, not a true
  one-sigma bound. The default coefficient is now `sqrt(2/π) ≈ 0.79788`
  (the mean absolute move under a normal-returns model). The legacy
  `0.85` chat-room rule-of-thumb is selectable as
  `method="rule_of_thumb_85"`. The chosen `method`, `coefficient`, and
  `formula` are emitted in both the JSON sidecar and the Markdown
  report, and the row is explicitly labelled a heuristic. **No IV
  surface, no Greeks, no calibrated model is used.**
- **Options candidate ranking.** Covered-call and cash-secured-put
  candidates are no longer ranked primarily by annualized yield. They
  are ranked by a transparent composite score that weighs liquidity
  (40%), raw premium yield (15%, capped), moneyness (15%), spread
  tightness (10%), DTE preference (10%), and IV context (10%).
  Annualized yield contributes only a small tie-break inside the score
  (max 0.5 points) so it cannot dominate ordering. Short-DTE
  candidates with extreme annualized yield receive an explicit warning
  that the number is misleading. Components are surfaced in
  `score_components` for auditability.
- **Trading-decision confidence is structural.** Confidence in
  `scaffold/trading_decision.py` is now built from structured signals
  only — final-signal strength, structured decision payload,
  structured price availability, structured R:R, agent agreement, data
  freshness, and catalyst uncertainty — and never from the verbosity
  of agent prose. Each contribution is recorded in
  `confidence_components` so a reader can see exactly why a plan
  scored 67 instead of 72.
- **No regex price extraction for sizing.** The trading-decision layer
  no longer mines a "current price" out of free text. Acceptable
  structured sources are caller-supplied price, Alpaca quote, or
  simulation `inputs.last_price`. With no structured price the plan
  is gated to `Needs data` and recommends 0% size.
- **Reward/risk gate actually gates.** When stop/target are derived
  from the default heuristic bracket (no simulation percentile bands,
  no structured zones), the plan gets `risk_reward_status="heuristic"`
  and is demoted to Watchlist by default. Set
  `allow_heuristic_rr_for_trade=true` in YAML to opt in.
- **Simulation seed.** `SIMULATION_DEFAULTS["random_seed"]` defaults to
  `None` (fresh entropy) so consecutive runs produce different bands —
  that variability is the point of a Monte Carlo. For reproducibility
  you can set an explicit integer or `"ticker_date"` (a stable hash of
  the (ticker, trade_date) tuple). `random_seed_source` is recorded in
  the structured output and a caveat is appended to every run. **Do
  not feed simulation heuristic bands into stop/target as if
  calibrated.**
- **Report cleaner is presentation only.** The cleaned Markdown is for
  human consumption; the JSON sidecars (`run.py final_state`,
  `trading_decision` plan, `options_analyzer` payload) remain the
  canonical source of truth. The cleaner now records this in a
  `provenance` block and injects an HTML comment in the cleaned
  Markdown so downstream tooling does not parse the prose as
  structured data.

These changes do **not** add execution / order placement; the codebase
remains read-only research. Limitations that are still in force:

- No options Greeks, no IV surface, no calibrated factor model.
- Monte Carlo paths assume log-normal returns and constant volatility.
- "Annual drift" in the simulation is fixed at 0.0 (no risk-premium
  assumed); annual vol comes from yfinance close-to-close history when
  available, else a fixed 30% heuristic.
- Backtest support is a stub — historical performance is never
  fabricated.

See `tests/test_options_analyzer.py`,
`tests/test_trading_decision.py`,
`tests/test_scaffold_simulation_agent.py`, and
`tests/test_scaffold_report_cleaner.py` for the Phase-0 invariants
exercised on every commit.

## Phase 1 research-grade checks

Phase 1 hardening (branch `phase1-research-hardening`) extends Phase 0
with structured book-keeping so a reader can see *where every number
came from*, *whether it is stale*, and *whether it should change a
decision*. None of this adds execution or order placement — the
codebase remains read-only research.

- **Shared data provenance.** `scaffold/provenance.py` defines a
  `DataProvenance` dataclass with `provider`, `requested_symbol`,
  `actual_symbol`, `timestamp`, `timestamp_status`
  (`fresh|recent|stale|unknown|future`), `fetched_at`, `error`, and
  `fallback_reason`. **We never fabricate vendor timestamps.** When a
  feed does not surface an `as_of`, `timestamp` is `None` and
  `timestamp_status` is `unknown`. The trade plan, options analyzer,
  and retirement-fund analyzer all attach a provenance block.
- **Schema versions.** Each structured payload now declares
  `schema_version`: `trading-decision/v2`, `options-analyzer/v1.1`,
  `retirement-fund-analyzer/v1.1`, `data-provenance/v1`,
  `portfolio-holdings/v1`, `event-calendar/v1`. Bump on incompatible
  shape changes.
- **Confidence decomposition.** The trade plan now exposes
  `confidence_components` as a list of *structured* records — each
  with `name`, `label`, `contribution` (signed integer), `max_weight`,
  `status` (`ok|partial|missing|penalty|unknown`), and `reason`. The
  required components are `signal_strength`, `structured_decision`,
  `price_availability`, `risk_reward_validity`, `agent_agreement`,
  `data_freshness`, `catalyst_uncertainty`, `portfolio_fit`. **No
  text-length contribution.** The component weights are exposed on
  `DecisionConfig` and surfaced in the Markdown card as a Confidence
  Breakdown table.
- **Portfolio holdings ingestion.** `scaffold/holdings.py` accepts an
  optional CSV (`ticker,quantity,price,value,sector`) supplied via
  `DecisionConfig.portfolio_holdings_csv` or the `--holdings-csv`
  CLI flag. The decision layer computes per-ticker and per-sector
  weights and reports `portfolio_fit.status` ∈
  `{unknown, ok, concentration_risk, new_position}`. **No holdings
  → status is `unknown`, never silently zero.** Per-ticker holdings
  are *not* echoed into trade-plan JSON; only sector aggregates and a
  redacted source label are. Loading a holdings CSV from inside the
  repo's `scaffold/` tree is refused.
- **Sector / position concentration.** Defaults: ticker cap 5%,
  sector cap 25% — both configurable on `DecisionConfig`. Sector
  data unavailable → check is skipped and noted; sector data present
  → deterministic threshold compare flags concentration with explicit
  reason strings.
- **Event-calendar awareness.** `scaffold/event_calendar.py` accepts a
  user-supplied events dict (`earnings_date`, `ex_dividend_date`,
  long-form `events:`). Near-date events within `event_window_days`
  trigger a full `catalyst_near_event_penalty`; calendar
  *unavailable* (no provider, no payload) triggers a smaller
  `catalyst_unavailable_penalty` so we don't pretend ignorance is
  safety. **No events are fabricated** — bad dates record
  `date_status="unknown"`.
- **Typed Excel export.** `scaffold/report_library.py` now writes
  `Trade date` as a `date` cell, `Created/Started/Ended (UTC)` as
  `datetime`, `Confidence` / `Duration (s)` / `Total size (bytes)` as
  numbers, paths as strings. New `Schema version` and
  `Data provenance` columns; new `Provenance` worksheet for
  pivot-friendly drift auditing.
- **Markdown reporting.** The trade-plan card now renders a
  Confidence Breakdown table, a Portfolio Fit block (status, sector,
  weight, configured caps), an Event Calendar block (near-dated
  events list with `date_status`), and a Data Provenance table.

What is still **not** in scope (Phase 1 limitations):

- No live event-calendar provider is bundled. Events are only
  recognised when supplied via the `events` argument to
  `build_trade_plan`.
- No correlation-to-holdings calculation — that remains a future
  Phase 2 / 3 concern (returns time-series + sector betas).
- No price-feed `as_of` is fabricated. If your provider does not
  surface a chain timestamp, the plan reports `unknown` rather than
  inventing one.
- Backtest support remains a stub.
- No order placement. `no_orders_placed=True` is asserted in the
  schema and the test suite enforces that order-placement APIs are
  not imported by the decision layer or any Phase 1 module.

The Phase-1 invariants are exercised by
`tests/test_phase1_research_hardening.py` (33 tests covering
provenance, holdings, event calendar, confidence decomposition, typed
Excel export, and the no-live-trading guarantee).

## Institutional research controls (Phase 3)

Phase 3 hardening (branch `phase3-institutional-controls`) adds the
schema and deterministic math an institutional reader would expect to
find next to a research recommendation: a backtesting framework, a
walk-forward scaffold, a transaction-cost / slippage model,
liquidity / capacity checks, a risk-model placeholder, an audit
trail, and a final readiness gate. **None of this introduces order
placement** — the codebase remains read-only research, every
trade plan still asserts `no_orders_placed=True`, and the new
audit block records `execution_disabled=True` as an invariant.

- **Backtesting framework — `scaffold/backtest.py`.** Two modes:
  *event study* (forward returns at horizons 1/5/20 trading rows
  after each historical signal) and *strategy stub* (rule callable
  → equity curve with optional per-fill costs). Outputs declare
  `schema_version`, `assumptions`, `benchmark`, `start_date`,
  `end_date`, and `data_provider`. **No fabricated stats** —
  missing inputs surface as `not_applicable` /
  `insufficient_data`.
- **Walk-forward scaffolding — `scaffold/walk_forward.py`.** Defines
  `WalkForwardWindow`, `WalkForwardReport`, and a deterministic
  `rolling_windows(...)` generator. Because the scaffold does not
  train models, the trade plan attaches a
  `walk_forward.status="not_applicable"` payload by default —
  structured for future use.
- **Transaction-cost + slippage model — `scaffold/tca.py`.**
  Configurable `commission_bps`, `spread_bps`, `slippage_bps`,
  `participation_cap`, plus an overage penalty for participation
  above cap. Inputs: notional or shares (with price), and ADV.
  Reports one-side and round-trip bps and absolute cost. Status
  `insufficient_inputs` when notional/price are missing — never
  fabricates.
- **Liquidity / capacity checks — `scaffold/liquidity.py`.** Three
  sub-checks (`adv_participation`, `spread_penalty`,
  `options_capacity` for options) compose into a
  `LiquidityReport.overall ∈ {ok|warn|block|unknown}`. Missing
  inputs report `unknown` and **block institutional readiness** —
  we do not pretend missing data is safe.
- **Risk-model scaffolding — `scaffold/risk_model.py`.** Stable
  schema for `factor_exposures`, `sector_exposures`,
  `concentration_index` (Herfindahl on sector weights),
  `var_95` / `var_99`, and `stress_scenarios`. Status:
  `placeholder` (default) → `simple_exposure` (sector aggregation
  from a holdings CSV) → `full` (only when both `factor_loadings`
  and `factor_returns` are supplied). We never claim a full risk
  model without factor data.
- **Audit trail — `scaffold/audit_trail.py`.** Every trade plan
  carries an `audit` block with `code_branch`, `code_commit`,
  `code_dirty`, `schema_versions`, `config_hash` (SHA-256 over
  redacted configs, stable across dict ordering),
  `data_provider_order`, `data_freshness` (per-feed), a
  `run_timestamp`, `key_assumptions`, and the
  `execution_disabled=True` invariant. Secrets (`*_api_key`,
  `*_token`, `*_secret`, `*_password`, `*_credential` …) and
  `$HOME`-rooted paths are redacted before hashing or echoing.
- **Institutional readiness gate —
  `scaffold/institutional_readiness.py`.** Aggregates the Phase-3
  payloads into a single label:
  `research_only` (default), `needs_backtest`, `needs_data`,
  `risk_review_required`, `paper_trade_only`, or
  `institutional_ready_candidate`. The promotion to
  `institutional_ready_candidate` requires *all* of: backtest
  status `ok` with non-zero used signals, TCA `ok` and within
  participation cap, liquidity overall ∈ `{ok, warn}` and not
  blocking, risk model status `full`, no stale feeds, and the
  `no_orders_placed`/`execution_disabled` contract intact. Even
  this label is a research candidate — not a green-light to
  trade.
- **Report library and Excel export.** `scaffold/report_library.py`
  surfaces six new columns on the Summary sheet (`Readiness`,
  `Backtest status`, `TCA round-trip (bps)`, `Liquidity overall`,
  `Risk model status`, `Config hash`) and adds dedicated
  `Backtest`, `TCA`, and `Audit` worksheets when at least one run
  produced a Phase-3 payload.
- **Markdown card.** The trade-plan card now renders TCA estimate,
  Liquidity status, Risk model status, Walk-forward status,
  Institutional readiness with per-gate ✅/⛔ marks, and a one-line
  Audit summary (branch / commit / config hash / execution
  disabled / run timestamp).

What is **not** in scope (Phase 3 limitations):

- No bundled live factor model — `risk_model.model_status="full"`
  requires the caller to supply `factor_loadings` and
  `factor_returns`. The default is `placeholder`.
- No survivorship-bias correction in the event study — results
  assume the supplied tickers were investable at the supplied
  dates.
- No multi-day VWAP scheduling, no latency / queue-position
  modelling, no borrow / financing for shorts in the TCA model.
- No bundled benchmark price feed — supply `benchmark_prices` and
  `benchmark_label` to populate the benchmark columns.
- No real broker integration. Order-placement symbols
  (`submit_order`, `place_order`, `OrderRequest`, …) are checked
  to be absent from every Phase-3 module by the test suite.

How to run Phase 3 from a trade plan:

```python
from scaffold.trading_decision import build_trade_plan

plan = build_trade_plan(
    ticker="AAPL", trade_date="2026-05-06", current_price=200.0,
    # TCA / liquidity inputs
    notional=100_000, shares=500, adv=2_000_000, spread_bps=8,
    # Optional event-study inputs
    historical_signals=[{"date": "2024-01-02", "direction": "buy"}],
    historical_prices={"2024-01-02": 100.0, "2024-01-03": 101.0},
    # Optional risk model promotion to "full"
    factor_loadings={"momentum": 0.5}, factor_returns={"momentum": 0.01},
)
print(plan["institutional_readiness"]["label"])
```

To run only the Phase-3 tests:

```bash
python -m pytest tests/test_phase3_institutional_controls.py -q
```

The Phase-3 invariants are exercised by
`tests/test_phase3_institutional_controls.py` (53 tests covering TCA
math and slippage, ADV participation, liquidity blocking, risk-model
states, event-study determinism, walk-forward OOS invariant, audit
secret redaction, config-hash stability, the readiness gate label
ladder, missing-data blocks readiness, and the no-order-placement
guarantee).

## News
- [2026-04] **TradingAgents v0.2.4** released with structured-output agents (Research Manager, Trader, Portfolio Manager), LangGraph checkpoint resume, persistent decision log, DeepSeek/Qwen/GLM/Azure provider support, Docker, and a Windows UTF-8 encoding fix. See [CHANGELOG.md](CHANGELOG.md) for the full list.
- [2026-03] **TradingAgents v0.2.3** released with multi-language support, GPT-5.4 family models, unified model catalog, backtesting date fidelity, and proxy support.
- [2026-03] **TradingAgents v0.2.2** released with GPT-5.4/Gemini 3.1/Claude 4.6 model coverage, five-tier rating scale, OpenAI Responses API, Anthropic effort control, and cross-platform stability.
- [2026-02] **TradingAgents v0.2.0** released with multi-provider LLM support (GPT-5.x, Gemini 3.x, Claude 4.x, Grok 4.x) and improved system architecture.
- [2026-01] **Trading-R1** [Technical Report](https://arxiv.org/abs/2509.11420) released, with [Terminal](https://github.com/TauricResearch/Trading-R1) expected to land soon.

<div align="center">
<a href="https://www.star-history.com/#TauricResearch/TradingAgents&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=TauricResearch/TradingAgents&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=TauricResearch/TradingAgents&type=Date" />
   <img alt="TradingAgents Star History" src="https://api.star-history.com/svg?repos=TauricResearch/TradingAgents&type=Date" style="width: 80%; height: auto;" />
 </picture>
</a>
</div>

> 🎉 **TradingAgents** officially released! We have received numerous inquiries about the work, and we would like to express our thanks for the enthusiasm in our community.
>
> So we decided to fully open-source the framework. Looking forward to building impactful projects with you!

<div align="center">

🚀 [TradingAgents](#tradingagents-framework) | ⚡ [Installation & CLI](#installation-and-cli) | 🎬 [Demo](https://www.youtube.com/watch?v=90gr5lwjIho) | 📦 [Package Usage](#tradingagents-package) | 🤝 [Contributing](#contributing) | 📄 [Citation](#citation)

</div>

## One-go commands (macOS / Linux)

The `unified-one-go-app` branch ships a single entry point,
`scaffold/run_one_go.py`, and a top-level `Makefile`, so the whole
program is runnable with one command. Defaults: **Ollama** as the LLM
provider (no API key needed), **yfinance** as the data source, **Alpaca
read-only** (no order placement, ever).

```bash
# 1. Setup checklist (Python, uv, Ollama, optional API keys)
python scaffold/run_one_go.py setup
# or: make setup

# 2. Pre-flight health check (deps, env, Ollama, yfinance, etc.)
python scaffold/run_one_go.py preflight                # offline
python scaffold/run_one_go.py preflight --check-network # +Ollama+yfinance
python scaffold/run_one_go.py preflight --smoke        # +dry-run smoke
# or: make preflight | make preflight-net | make preflight-smoke
# Add --json for machine-readable output, --strict to fail on warnings.
# API key values are never printed; only whether each key is set.

# 2b. Manage API keys without ever pasting a secret on a shell line.
#     Writes only to .env (chmod 0600), never to the settings YAML.
python scaffold/run_one_go.py keys list                 # who's configured?
python scaffold/run_one_go.py keys set openai           # secure prompt
python scaffold/run_one_go.py keys set alpaca           # both vars
python scaffold/run_one_go.py keys check                # exit 0 if any ready
python scaffold/run_one_go.py keys unset openai         # remove from .env
# The web UI's Settings page also has an "API keys" panel that shows
# present/missing per provider and never echoes a value. If you typed a
# real key into a "variable name" field by mistake, the validator will
# point you at `keys set` instead — without echoing the value back.

# 3. Smoke-test the scaffold offline (no LLM, no network)
make test

# 4. Live Alpaca quote(s) — needs ALPACA_API_KEY / ALPACA_SECRET_KEY in .env
python scaffold/run_one_go.py quote UNH NVDA AAPL
# or: make quote TICKERS="UNH NVDA AAPL"

# 5. Single-ticker report (synthesizes config from flags)
python scaffold/run_one_go.py single NVDA --depth lite
# or: make single TICKER=NVDA

# 6. Multi-ticker batch with all 7 custom-agent roles enabled
python scaffold/run_one_go.py multi AAPL MSFT GOOGL --depth deep
# or: make multi TICKERS="AAPL MSFT GOOGL" DEPTH=deep

# 7. Portfolio CSV → per-ticker reports → bundled Word doc
python scaffold/run_one_go.py portfolio --csv ~/Downloads/positions.csv
# or: make portfolio CSV=~/Downloads/positions.csv

# 8. Curated retirement-fund preset (VTI/VXUS/BND/VOO/QQQ/SCHD/VNQ)
python scaffold/run_one_go.py retirement
# or: make retirement

# 9. Retirement Fund Analyzer — deterministic mutual-fund / target-date
#    roster CSV analysis. NO LLM, NO network, NO orders. Reads a
#    401(k)-style "available investment options" CSV (Symbol, Fund Name,
#    Asset Class, Category, 1Y / 3Y / 5Y / 10Y or LOF returns) and writes
#    Markdown + JSON (+ optional .docx via pandoc).
python scaffold/run_one_go.py retirement-funds --csv ~/Downloads/retirement_plan_funds.csv
# or: make retirement-funds CSV=~/Downloads/retirement_plan_funds.csv

# 10. Options Analyzer — deterministic, read-only options-chain snapshot.
#     NO LLM, NO orders. Pulls expirations + chain from yfinance (with a
#     pluggable provider abstraction for future Alpaca/Polygon backends),
#     computes ATM strike, expected move from the ATM straddle, covered-call
#     and cash-secured-put candidate ranking, put/call ratios, liquidity
#     scoring, and unusual-activity flags. Writes Markdown + JSON.
python scaffold/run_one_go.py options NVDA --expiration nearest \
    --strategy covered_call,cash_secured_put,unusual_activity
# or: make options TICKER=NVDA EXPIRATION=nearest \
#         STRATEGY=covered_call,cash_secured_put
```

Add `--dry-run` (or use the `*-dry` Make targets) to validate config
and library imports without calling the LLM. See the per-subcommand
help with `python scaffold/run_one_go.py <command> --help`.

Custom-agent depth levels:
- `off`   — built-in 4 analysts only (market / social / news / fundamentals).
- `lite`  — adds `valuation` + `simulation` (default).
- `deep`  — adds `options`, `macro`, `valuation`, `congress_trading`,
            `whale_activity`, `insider_trading`, `simulation`.

Provider/model overrides (any subcommand): `--provider openai
--deep-model gpt-5.4-mini --quick-model gpt-5.4-mini`. Credentials are
loaded from `.env` at the repo root. **No automatic order placement;
Alpaca is read-only. Educational use only — not financial advice.**

#### Choosing models

The scaffold can discover available models for you so you don't have
to remember exact model IDs.

**Web UI.** Open <http://127.0.0.1:8765/settings>. Under the
**Models** heading click **Refresh models** — the dropdowns for
*Default deep model*, *Default quick model*, and *Default Ollama
model* populate from the providers you have set up:

* `ollama` — installed local models from
  `127.0.0.1:11434/api/tags` (no key needed).
* `openai`, `anthropic`, `google`, `deepseek`, `openrouter`, `xai` —
  models the provider's `/v1/models` endpoint exposes for the API
  key in your `.env`. Set the key under the **API keys** panel
  first, then click **Refresh models** again.

The run form's *Deep model* / *Quick model* inputs use the same
discovery — switch the *Provider* dropdown and click **Refresh
models** to repopulate. Manual override is always allowed: type a
model name even if discovery is unavailable.

**API keys are never returned** by the discovery endpoints. The
payload only contains the env-var name (e.g. `OPENAI_API_KEY`) and a
boolean `key_present`.

**CLI.** The `models` subcommand provides the same discovery:

```bash
# Every supported provider, table-style:
python scaffold/run_one_go.py models list

# Just one provider:
python scaffold/run_one_go.py models list --provider ollama
python scaffold/run_one_go.py models list --provider openai

# Raw JSON (for scripting):
python scaffold/run_one_go.py models list --provider anthropic --json
```

Discovery is read-only — it never writes to `.env`, and the API key
value is never echoed in stdout, stderr, or the JSON payload.

#### Default Ollama model

The default Ollama model is `qwen2.5:14b`, but every entry point — CLI,
web UI, language guard, preflight, Makefile — reads
`$TRADINGAGENTS_DEFAULT_MODEL` first. Set it once and every default
flips:

```bash
# zsh / bash
export TRADINGAGENTS_DEFAULT_MODEL=qwen2.5:32b

# from now on the CLI, web UI, and `make ...` all use qwen2.5:32b
# unless you pass --deep-model / --quick-model / MODEL=... to override.
ollama pull "$TRADINGAGENTS_DEFAULT_MODEL"
python scaffold/run_one_go.py single NVDA
```

Per-invocation overrides still work (`--deep-model`, `--quick-model`,
`make ... MODEL=<name>`). The fallback when neither the env var nor a
flag is set is `qwen2.5:14b`.

#### Retirement preset

`make retirement` / `python scaffold/run_one_go.py retirement` runs a
curated ETF basket (`VTI VXUS BND VOO QQQ SCHD VNQ`). Override
per-invocation with `--tickers ...`, or globally with
`$TRADINGAGENTS_RETIREMENT_PRESET` (whitespace- or comma-separated):

```bash
# Fidelity-flavoured retirement preset (illustrative — substitute the
# actual ticker set your plan offers).
export TRADINGAGENTS_RETIREMENT_PRESET="FXAIX FSPSX FXNAX FZROX FSKAX"
python scaffold/run_one_go.py retirement
```

If you have a 401(k)-style `retirement_plan_funds.csv` rather than a
ticker list, prefer the dedicated **Retirement Fund Analyzer** —
`python scaffold/run_one_go.py retirement-funds --csv <path>` — which
runs deterministically with no LLM and no network. The web UI also
auto-detects retirement-plan rosters uploaded under "portfolio" mode
and routes them to the analyzer.

#### Trade-date default

The "as-of" date is now resolved at run time from your machine's local
date (`YYYY-MM-DD`). You should not need to pass `--trade-date` for a
normal run — it always defaults to today.

```bash
# Today (no flag needed)
python scaffold/run_one_go.py single NVDA

# Explicit override (back-dated analysis):
python scaffold/run_one_go.py single NVDA --trade-date 2026-04-15

# Same in the web UI: the date field is pre-filled with today's date,
# and you can edit it before submitting. To pre-fill a different
# default for the whole UI session:
python scaffold/run_one_go.py ui --default-trade-date 2026-04-15

# Make targets honour the same convention:
make single TICKER=NVDA                       # today
make single TICKER=NVDA TRADE_DATE=2026-04-15 # override
```

The legacy `2026-05-01` placeholder no longer appears anywhere in the
form, CLI help, or Make defaults. If you see it again, it's stale —
file an issue.

Every `single` / `multi` / `portfolio` / `retirement` run also emits a
**Trading Decision Layer** plan (signal, confidence, entry/stop/target,
reward/risk, position cap, follow-up date) as a JSON sidecar plus an
embedded Markdown card — see [Trading Decision Layer](#trading-decision-layer-read-only-research-planner)
below. Disable with `--no-trade-plan`. Knobs:
`--max-position-pct`, `--max-risk-per-trade-pct`, `--min-reward-risk`,
`--follow-up-days`.

For the full scaffold reference (config schema, custom agents,
simulation knobs, Alpaca details), see [`scaffold/README.md`](scaffold/README.md).

### Retirement Fund Analyzer

A separate, deterministic mode for analyzing 401(k) / 403(b) mutual-fund
rosters (NOT for stock picks). Detects CSVs with these columns:

```
Tier, Symbol, Fund Name, Inception Date, Asset Class, Category,
Currently Owned, 1 Year %, 3 Year %, 5 Year %, 10 Year/LOF %, Returns As Of
```

When such a CSV is uploaded, the app does NOT run the stock
TradingAgents graph. Instead it runs a no-LLM, no-network analyzer
that:

- Compares funds within the same Asset Class + Category.
- Scores 1Y / 3Y / 5Y / 10Y or LOF returns with weighting biased
  toward long-horizon consistency (1Y=10%, 3Y=25%, 5Y=30%, 10Y/LOF=35%).
- Identifies redundant funds in the same category (one Core Hold +
  followers).
- Separates Target-Date funds from core funds (selection by target
  year, not within-roster ranking).
- Flags money-market / stable-value / cash-reserve funds as
  `Cash Only` — never compared against equity or bond funds.
- Labels each fund: `Buy / Core Hold`, `Hold`, `Reduce / Replace`,
  or `Cash Only`.
- Renders Performance, Benchmark / Peer, Allocation, Simplification
  sections. Fees Analyst and Factor Analyst sections render as
  `data unavailable` when the CSV does not include expense ratios or
  return-series data — we never fabricate Morningstar ratings,
  expense ratios, or external benchmarks.

Outputs land under `scaffold/runs/retirement_fund_analyzer_<stem>_<stamp>.{md,json,docx}`.
DOCX is only generated if `pandoc` is on PATH.

CLI (Mac / Linux):

```bash
# Direct subcommand
python scaffold/run_one_go.py retirement-funds \
    --csv ~/Downloads/retirement_plan_funds.csv

# Custom output dir, skip DOCX even if pandoc is installed
python scaffold/run_one_go.py retirement-funds \
    --csv ~/Downloads/retirement_plan_funds.csv \
    --output-dir ~/Downloads/rf_runs --no-docx

# Or via Makefile
make retirement-funds CSV=~/Downloads/retirement_plan_funds.csv
make retirement-funds CSV=~/Downloads/retirement_plan_funds.csv \
    OUTPUT_DIR=~/Downloads/rf_runs NO_DOCX=1
```

Web UI: pick **retirement-funds** from the Mode dropdown, upload the
CSV, click Submit. The CSV preview detects the roster format
automatically and offers a one-click switch to Retirement Fund
Analyzer mode if you uploaded one in another mode.

### Options Analyzer

A deterministic, read-only options-chain analyzer for a single
underlying. **No LLM, no broker, no orders.** The default data provider
is `yfinance`; the module exposes a small `OptionsProvider` protocol so
future Alpaca / Polygon / OPRA integrations can drop in without
touching the calculations or the CLI.

What it computes:

- **Chain summary**: underlying spot price, available expirations,
  selected expiration (earliest on/after the as-of date when
  `--expiration nearest`), days to expiration, total call/put rows.
- **At-the-money snapshot**: strike closest to spot present on both
  sides, with bid/ask/mid/IV/volume/open-interest for each leg.
- **Expected move**: one-sigma move ≈ `0.85 × (ATM call mid + ATM put
  mid)` — the industry rule-of-thumb. Returns
  `data unavailable` when the ATM straddle mid cannot be computed.
- **Put/Call ratio**: chain-level volume and open-interest ratios.
- **Liquidity scorecard**: tight (≤10%) / wide (≥25%) bid/ask spread
  counts, zero-volume / zero-OI rows on each side.
- **Covered-call candidates**: ranked OTM calls. Premium yield =
  premium / underlying; annualized = premium yield × 365 / DTE;
  breakeven = underlying − premium. Strikes <3% OTM trigger an
  opportunity-cost / capped-upside warning.
- **Cash-secured-put candidates**: ranked OTM puts. Premium yield =
  premium / strike (cash collateral). Strikes <3% below spot trigger
  an assignment-risk warning.
- **Unusual-activity flags**: strikes where daily volume ≥ 500
  contracts and volume / OI ≥ 2× — *not* a predictive signal, just a
  research hint.
- **Bid/ask warnings**: each candidate carries per-leg warnings when
  the spread is wide, the OI is below 50, or daily volume is zero.

If the data feed is offline or the ticker has no listed options, the
report renders a `data unavailable` banner and suppresses the
downstream sections rather than fabricating prices.

CLI (Mac / Linux):

```bash
# Default: nearest expiration, all strategies, top-5 candidates per side
python scaffold/run_one_go.py options NVDA

# Specific expiration + a strategy subset
python scaffold/run_one_go.py options NVDA \
    --expiration 2026-06-19 \
    --strategy covered_call,cash_secured_put,unusual_activity

# Custom output dir
python scaffold/run_one_go.py options NVDA \
    --output-dir ~/Downloads/options_runs

# Or via Makefile
make options TICKER=NVDA
make options TICKER=NVDA EXPIRATION=2026-06-19 \
    STRATEGY=covered_call,cash_secured_put
```

Web UI: pick **options** from the Mode dropdown, enter a single ticker,
optionally tweak the **Expiration** field (`nearest` or YYYY-MM-DD),
toggle the **Strategies** checkboxes, and click Submit. Outputs land
under `scaffold/runs/options_analyzer_<ticker>_<stamp>.{md,json}` and
the Markdown can be viewed in the styled report viewer.

Standalone CLI:

```bash
python scaffold/options_analyzer.py --ticker NVDA --expiration nearest \
    --strategies covered_call,cash_secured_put
```

#### Beginner's guide — never traded options before?

> ⚠️ **Options can lose money very quickly.** A short-dated option can
> go to zero in a single day even when nothing dramatic happens to the
> stock. Read the tutorial below before you run the analyzer for real.

The Options Analyzer ships with a **Beginner mode** that is **ON by
default**. It adds:

1. A plain-English options tutorial (calls, puts, strike, expiration,
   premium, bid/ask, open interest, volume, IV / expected move,
   covered calls, cash-secured puts, assignment risk, why options
   can lose money fast) at the top of every report.
2. **Hints** next to each major metric — expected move, put/call
   ratio, liquidity score, bid/ask spread, OI, volume, premium yield,
   breakeven, annualized yield — so you know how to interpret the
   number you are looking at.
3. **Action items** scattered through the relevant sections (e.g.
   "Avoid illiquid contracts with wide spreads", "Check earnings date
   before selling options", "Paper trade first").
4. A final **Beginner Decision Checklist** — eight boxes to tick
   before treating any candidate as actionable.
5. A collapsible **Options Tutorial panel** in the web UI under the
   options form (mode = `options`).

How a beginner should run it on macOS:

```bash
# 1. Switch to the branch with the beginner tutorial
git fetch origin
git checkout options-beginner-tutorial

# 2. Restart the local web UI so the new tutorial panel renders
python scaffold/run_one_go.py ui --host 127.0.0.1 --port 8765
# (or: make ui)

# 3. Browse to http://127.0.0.1:8765
#    - pick mode = "options"
#    - enter ONE ticker you already understand as a stock (e.g. AAPL)
#    - leave Expiration on "nearest" until you're comfortable
#    - leave Beginner mode CHECKED — this gives you the full tutorial
#    - read the Options Tutorial panel BEFORE submitting
#    - click Submit, then open the Markdown report in the Reports list
```

CLI equivalent:

```bash
# Beginner mode is the default — no flag needed.
python scaffold/run_one_go.py options AAPL --expiration nearest

# Power users can opt out with --no-beginner once they don't need
# the tutorial / checklist anymore:
python scaffold/run_one_go.py options AAPL --no-beginner
```

**What the analyzer does NOT do** — it does not place orders, does not
recommend a specific contract, and does not connect to a broker. Every
candidate row is labelled "candidate to review", not "buy". Use the
report as a research artifact. Discuss with someone qualified before
acting. **Paper trade first.**

### Report Library — clean up, keep, and combine reports into Excel

Every run drops a few files under `scaffold/runs/` (Markdown, JSON, an
optional Word doc, plus a trade-plan sidecar when the trading-decision
layer is on). Over time the directory fills up; the **Report Library**
gives you one place to triage, save, and roll those artifacts up into
a single spreadsheet.

Three entry points: a CLI subcommand, Makefile shortcuts, and a
browser page in the local web UI.

#### CLI

```bash
# Newest-first table of every discovered run.
python scaffold/run_one_go.py reports list
# JSON output for scripting.
python scaffold/run_one_go.py reports list --json

# Mark runs as "kept" so cleanup leaves them alone. The run id is
# the primary report path printed by `reports list`.
python scaffold/run_one_go.py reports keep   NVDA_2026-04-15_20260415120000.json
python scaffold/run_one_go.py reports unkeep NVDA_2026-04-15_20260415120000.json

# Combine reports into an Excel workbook with key insights.
python scaffold/run_one_go.py reports export --xlsx ~/reports.xlsx
python scaffold/run_one_go.py reports export --xlsx ~/kept.xlsx --kept-only
python scaffold/run_one_go.py reports export --xlsx ~/two.xlsx --runs \
    NVDA_2026-04-15_20260415120000.json AAPL_2026-04-15_20260415120000.json

# Bulk cleanup. All destructive commands require --yes.
python scaffold/run_one_go.py reports clean --unkept   --yes  # delete every non-kept run
python scaffold/run_one_go.py reports clean --uploads  --yes  # empty scaffold/uploads/
python scaffold/run_one_go.py reports clean --logs     --yes  # empty scaffold/runs/_web_logs/
python scaffold/run_one_go.py reports clean --all      --yes
python scaffold/run_one_go.py reports clean --uploads  --yes --older-than-days 7

# Delete specific runs (kept runs are skipped automatically).
python scaffold/run_one_go.py reports delete NVDA_2026-04-15_20260415120000.json --yes
```

#### Makefile

```bash
make reports-list
make reports-xlsx XLSX=~/reports.xlsx               # all runs
make reports-xlsx XLSX=~/kept.xlsx KEPT_ONLY=1
make reports-clean-unkept     # rm everything not marked kept
make reports-clean-uploads    # rm scaffold/uploads/*
make reports-clean-logs       # rm scaffold/runs/_web_logs/*
```

#### Web UI

`http://127.0.0.1:8765/library` (also linked from the top nav). The
page lists every run with checkboxes for bulk actions:

- **Keep selected** / **Un-keep selected** — toggle the protection flag.
- **Delete selected** — remove every file owned by the selected runs;
  kept runs are skipped automatically. The browser prompts for confirmation.
- **Export selected → Excel** — generate an `.xlsx` for just the
  rows you ticked. **Export all → Excel** ignores the selection.
- **Clean unkept / uploads / logs** — bulk cleanup.

Each row also shows ticker / fund name, mode, trade date, created &
runtime, status, signal + confidence + trade status (when a trade
plan was generated), provider/model, source CSV (for portfolio runs),
and a links column that opens any of the artifacts.

#### Excel layout

The workbook ships four sheets:

| Sheet   | Contents                                                                                  |
|---------|-------------------------------------------------------------------------------------------|
| Summary | One row per run — ticker/fund, mode, trade date, signal, confidence, models, file paths.  |
| Risks   | Bullish / bearish / rationale bullet lists pulled from the trade plan.                    |
| Files   | Every artifact owned by every run (name, kind, size, mtime, relative path).               |
| Runs    | Created/started/ended/duration timing for runtime auditing.                               |

#### Safety

- Every file action is restricted to `scaffold/runs/` or
  `scaffold/uploads/`. Path traversal (`../`, absolute paths,
  backslashes, NUL bytes) is rejected before any filesystem call.
- `.env`, source code, settings, and runs marked **kept** cannot be
  deleted. The UI shows a star (`★`) on kept rows.
- The CLI requires `--yes` for every destructive subcommand, the web
  UI prompts the browser to confirm, and the API endpoints require
  `confirm: true` in the JSON body.

### Settings panel (web UI)

The local web UI ships with a Settings page (`http://127.0.0.1:8765/settings`)
where you can edit the defaults that prefill the run form and seed CLI
flags when omitted. Editable fields:

- Default provider (ollama / openai / anthropic / google / deepseek /
  openrouter / xai), default Ollama / deep / quick model names.
- Default trade-date mode (`today` or an `explicit` YYYY-MM-DD pin).
- Output language and language-guard mode (off / warn / flag /
  translate / fail).
- Default run depth (off / lite / deep).
- Retirement preset (`etf` / `fidelity` / `custom`) plus a custom
  ticker list when `custom` is selected.
- Trading-decision knobs: max position %, max risk per trade %,
  min reward / risk, follow-up days.
- **Data sources** — ordered list of market-data providers, each with
  a `type` (`alpaca` / `yahoo` / `custom`), an `enabled` flag, a
  `priority` integer (smaller = tried first), and the *names* of the
  env vars that hold the keys (`api_key_env_var` /
  `api_secret_env_var`). The settings file never holds raw key
  material; see *Configuring data sources* below.

**Storage.** Settings persist to `~/.tradingagents/config.yaml`
(mode `0o600`, owner-only). Override the path with
`TRADINGAGENTS_SETTINGS_FILE=/abs/path.yaml` or `XDG_CONFIG_HOME`.
The file is **never** allowed to contain API keys, secrets, tokens,
or passwords — the validator rejects any payload with credential-shaped
keys, and the underlying `.env` is not read by the Settings code at all.

**Precedence.** For every field the resolution order is:

1. explicit CLI flag (e.g. `--deep-model`, `--trade-date`)
2. saved settings file
3. environment variable (e.g. `$TRADINGAGENTS_DEFAULT_MODEL`)
4. built-in fallback

So an env var seeds the *initial* default the user sees the first time
they open the Settings page; once they save, the saved value wins until
they hit **Reset to defaults**, which deletes the file.

API endpoints (loopback only):

- `GET  /api/settings` — current settings, schema, fallback, file path.
- `POST /api/settings` — save settings (JSON body, validated).
- `POST /api/settings/reset` — delete the file and return fallbacks.

### Configuring data sources

The scaffold lets you choose, in order, which market-data providers
back the OHLCV / fundamentals feeds. Configuration lives next to the
other UI defaults at `~/.tradingagents/config.yaml`; raw API keys live
in `.env` at the repo root and are referenced by name.

**Default behavior — no configuration required.** If you don't
configure anything, the scaffold tries `alpaca` first and falls back
to `yahoo` (yfinance):

- If `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` (or the
  `APCA_API_KEY_ID` / `APCA_API_SECRET_KEY` aliases) are present in
  your environment, Alpaca is used for read-only OHLCV.
- Otherwise the run falls back to yfinance, which needs no key.

**Adding API keys.** Put them in `.env` at the repo root, for example:

```
ALPACA_API_KEY=PK...
ALPACA_SECRET_KEY=...
```

Settings never reads or writes this file; the keys stay in `.env`.

**Customizing the order or adding placeholders.** Either edit the
table on the Settings page (Web UI → Settings → "Data sources") or
hand-edit `~/.tradingagents/config.yaml`:

```yaml
settings:
  data_sources:
    - name: alpaca
      type: alpaca
      enabled: true
      priority: 10
      api_key_env_var: ALPACA_API_KEY
      api_secret_env_var: ALPACA_SECRET_KEY
    - name: yahoo
      type: yahoo
      enabled: true
      priority: 50
    - name: polygon         # placeholder for a future adapter
      type: custom
      enabled: true
      priority: 5
      api_key_env_var: POLYGON_API_KEY
```

Add a row of `type: custom` for providers like polygon, finnhub,
benzinga, or quiver. The scaffold accepts and reports them, but does
not fabricate an implementation — preflight will mark them as
*not implemented* until an adapter ships, and runtime will skip past
them to the next implemented provider.

**Hard rule.** The settings file rejects any payload that contains
credential-shaped keys (`api_key`, `secret`, `token`, ...) so a real
key cannot accidentally be persisted next to the configuration. Only
`*_env_var` fields — which hold the *names* of env vars — are
permitted.

**Where you see the resolved order.**

- **Preflight:** `python scaffold/preflight.py` (or
  `run_one_go.py preflight`) prints a `data_providers` line showing
  the configured order, which row was chosen, and the fallback reason
  (e.g. *"alpaca credentials missing"*). Key values are never
  printed.
- **Generated YAML:** every run synthesizes a temporary config that
  contains a `data_vendors._resolution` block with the order, the
  chosen provider, and the env-var *names* (no values).
- **Reports:** the per-ticker JSON sidecar inherits the `data_vendors`
  block, so a downstream tool can identify which provider fed the
  numbers.

### Trading Decision Layer (read-only research planner)

The Trading Decision Layer converts each per-ticker run's agent
reports, structured decision payload, and (if available) simulation /
Alpaca snapshot into a compact **research-only** trade plan. It runs
after `TradingAgentsGraph.propagate()` finishes and writes both:

- a JSON sidecar (`<ticker>_<date>_<stamp>_trade_plan.json`), and
- a Markdown card embedded near the top of the run's `.md` report.

**Read-only, no broker, no order placement.** The module imports no
broker SDKs, exposes no `submit_order` / `place_order` / `buy` / `sell`
function, and every plan carries an explicit
`"no_orders_placed": true` flag plus the disclaimer banner. Tests
enforce these invariants statically.

Plan fields:

- `ticker`, `trade_date`, `current_price`, `reference_price_source`
- `signal` ∈ `Strong Buy`, `Buy`, `Watchlist`, `Hold`, `Trim`, `Avoid`
- `confidence` 0–100 (with deterministic scoring + risk-gate penalties)
- `rationale` bullets, `catalyst_summary`, `risk_flags`
- `data_freshness` (`fresh`, `recent`, `stale`, `future`, `unknown`)
- `agent_agreement` (`agree`, `mixed`, `disagree`, `unknown`)
- `entry_zone`, `stop_level`, `target_zone`, `reward_risk_ratio`
- `max_position_pct`, `max_risk_per_trade_pct` (caps scaled by confidence)
- `portfolio_fit` placeholders (current/target weight, sector concentration)
- `follow_up_date`
- `status` ∈ `Trade candidate`, `Watchlist`, `Do not trade`, `Needs data`
- `backtest.status` always `"not_run"` — no historical performance
  is fabricated; the interface stub at
  `scaffold.trading_decision.run_backtest` is a documented placeholder.

Risk-manager rules (deterministic, configurable):

1. Missing current price → `Needs data`, position 0%, risk 0%.
2. Stale data (>14d) → confidence penalty.
3. Bull/bear or risk-team disagreement → confidence penalty.
4. Reward/risk below `min_reward_risk` → demote `Buy`/`Strong Buy` to
   `Watchlist` regardless of LLM verdict.
5. Position size and per-trade risk capped at `max_position_pct`
   (default 3%) and `max_risk_per_trade_pct` (default 0.5%), then
   scaled down linearly with confidence.

CLI (Mac / Linux):

```bash
# Single-ticker run, defaults: 3% position cap, 0.5% risk/trade,
# 1.5 min reward/risk, follow-up in 7 days. Output JSON + MD card.
python scaffold/run_one_go.py single NVDA

# Tighter risk knobs:
python scaffold/run_one_go.py single NVDA \
    --max-position-pct 2.0 \
    --max-risk-per-trade-pct 0.25 \
    --min-reward-risk 2.0 \
    --follow-up-days 5

# Multi-ticker, deep custom-agent depth, decision layer on by default:
python scaffold/run_one_go.py multi NVDA AAPL MSFT --depth deep

# Disable the decision layer for a quick agent-only run:
python scaffold/run_one_go.py single NVDA --no-trade-plan

# Dry-run echoes the merged trading_decision config block:
python scaffold/run_one_go.py single NVDA --dry-run

# Per-ticker JSON sidecars under scaffold/runs/:
ls scaffold/runs/*_trade_plan.json
```

YAML knobs (under a top-level `trading_decision:` block):

```yaml
trading_decision:
  enabled: true
  max_position_pct: 3.0
  max_risk_per_trade_pct: 0.5
  min_reward_risk: 1.5
  confidence_strong_buy: 75
  confidence_buy: 60
  confidence_watchlist: 45
  follow_up_days: 7
  disagreement_penalty: 15
  stale_data_penalty: 10
  default_stop_pct: 0.06
  default_target_multiple: 2.0
```

Web UI: every run that produces `*_trade_plan.json` sidecars surfaces
them in the per-job **Explain calculations** panel, with the signal,
confidence, entry/stop/target, R:R, position/risk caps, follow-up
date, agent agreement, data freshness, rationale bullets, and risk
manager notes. The card shows the same disclaimer banner as the
Markdown.

**Safety reminder.** This is research output, not financial advice.
Verify every input, double-check current prices against your broker,
and never trade based solely on these recommendations. The scaffold
will refuse to place orders even if you ask it to — the read-only
posture is enforced both by the broker integration (Alpaca client
hard-codes `allow_order_placement=False`) and by the absence of any
order-submission code in the decision layer.

### Signal Store and Backtesting

`scaffold/signal_store.py` adds a tiny **read-only** SQLite store that
records every signal emitted by the trading-decision layer. The store
exists so you can:

- See every BUY / HOLD / SELL the agent graph has ever recommended for
  a given ticker, with the model + config hash + report sidecar that
  produced it.
- Run an event-study **backtest** against historical price data
  (default: yfinance, default benchmark: `SPY`) at horizons of 1 / 5 /
  20 / 60 trading rows, with optional flat round-trip TCA in basis
  points.
- Dump the store to CSV / XLSX, or fold the Backtest summary into the
  Report Library Excel workbook.

**No order placement.** The store is descriptive — it never decides
whether to trade and never calls a broker. Every realized return is
historical; the README and the rendered summaries lead with caveats so
nothing in this layer can be mistaken for a forecast.

#### Default location and gitignore

Default DB path: `scaffold/data/signals.db`. Override with the env var
`TRADINGAGENTS_SIGNAL_DB` (e.g. `~/.tradingagents/signals.db` — both
the `scaffold/data/` directory and `~/.tradingagents/` are gitignored).
The DB is also created lazily on first write, so cloning the repo
won't litter your machine until you run a real signal.

To **disable** the auto-append side effect (e.g. for ephemeral test
runs), set `TRADINGAGENTS_SIGNAL_STORE_DISABLED=1`.

#### CLI

```bash
# Inspect the store (table or --json).
python scaffold/run_one_go.py signals list
python scaffold/run_one_go.py signals list --ticker NVDA --limit 20 --json

# Bulk-import every existing trade-plan / payload JSON under runs/.
# Idempotent on (ticker, trade_date, report_primary_path).
python scaffold/run_one_go.py signals import-reports --runs-dir scaffold/runs

# Backtest: forward returns at default horizons (1 / 5 / 20 / 60 rows),
# benchmark-relative against SPY, optional flat TCA bps haircut.
python scaffold/run_one_go.py signals backtest
python scaffold/run_one_go.py signals backtest \
    --horizons 1 5 20 60 --benchmark SPY --tca-bps 5
python scaffold/run_one_go.py signals backtest --no-benchmark

# Air-gapped backtest: feed your own price series (no yfinance call).
# JSON shape: {"<TICKER>": {"yyyy-mm-dd": close, ...}}
python scaffold/run_one_go.py signals backtest \
    --prices-json prices.json --horizons 1 5 20 --json

# Export the whole store.
python scaffold/run_one_go.py signals export --out signals.csv
python scaffold/run_one_go.py signals export --out signals.xlsx
# Or roll the store into a Report Library workbook:
python scaffold/run_one_go.py reports export --xlsx ~/reports.xlsx \
    --with-signals
```

#### Auto-sync — no manual import / export needed

Every analyst run finishes with an automatic **sync** step that imports
any new trade-plan JSONs into the signal store and refreshes a small
set of canonical exports under `scaffold/runs/exports/`:

| File | Always | Notes |
| --- | --- | --- |
| `signals.csv` | yes | flat dump of every stored signal |
| `signals.xlsx` | when `openpyxl` is installed | with `Signals` sheet (and `Backtest *` sheets when backtest ran) |
| `backtest_summary.csv` | only when backtest ran | one row per horizon + meta footer |
| `backtest_summary.xlsx` | when `openpyxl` + backtest | full per-signal / per-horizon detail |
| `last_sync.json` | yes | timestamp + counts (used by the UI) |

The simple workflow:

1. `make single TICKER=NVDA` (or `multi`, or any other run).
2. Open the **Report Library** at <http://127.0.0.1:8765/library> —
   the *Signal store & exports* card shows the latest sync time and
   download links for every export above.
3. To trigger a sync without running the agents, click
   **Sync signals & exports** on that page, run `make signals-sync`,
   or `python scaffold/run_one_go.py signals sync`.

```bash
# Manual sync — same as the post-run hook, but standalone.
python scaffold/run_one_go.py signals sync
# Force the read-only forward-return backtest on:
make signals-sync WITH_BACKTEST=1
# Air-gapped sync for tests / no-network environments:
python scaffold/run_one_go.py signals sync --prices-json prices.json --with-backtest
```

The exports are **idempotent**: re-running on an unchanged `runs_dir`
writes the same content (modulo the `last_sync.json` timestamp) and
the SQLite store's `UNIQUE(ticker, trade_date, report_primary_path)`
index drops duplicate signals on the way in.

**Settings** (`~/.tradingagents/config.yaml`, also editable from the
*Settings* page) control the automation:

| Field | Default | Meaning |
| --- | --- | --- |
| `auto_import_reports` | `true` | run `import-reports` after every analyst run |
| `auto_export_signals` | `true` | refresh `signals.csv` / `.xlsx` after every run + after `signals import-reports` |
| `auto_backtest_after_import` | `false` | also run the read-only backtest pass — off by default to avoid surprise yfinance calls |
| `signal_benchmark` | `SPY` | benchmark for backtest relative returns |
| `signal_horizons` | `[1, 5, 20, 60]` | horizons in trading rows |
| `signal_tca_bps` | `0` | flat round-trip TCA haircut (bps) |

**Protecting an export.** Drop a `<name>.keep` file beside any
canonical export (e.g. `scaffold/runs/exports/signals.csv.keep`) and
sync will refuse to overwrite that file. The whole `scaffold/runs/`
tree is gitignored, so the exports never land in commits.

**Override the exports directory.** Set
`TRADINGAGENTS_EXPORTS_DIR=/path/to/exports` to write the canonical
files anywhere else (CI artifact dir, external drive, etc.).

#### Schema

One row per signal, schema `signal-store/v1`:

`ticker`, `trade_date`, `created_at`, `signal`, `confidence`,
`final_status`, `current_price`, `reference_price_source`, `provider`,
`deep_model`, `quick_model`, `config_hash`, `schema_version`,
`risk_flags`, `strategy`, `mode`, plus the trade-plan / payload report
paths. Unique on `(ticker, trade_date, report_primary_path)` so
re-imports never duplicate.

The schema deliberately does **not** include holdings, balances, API
keys, or free-form private notes — keeping the store distributable.

#### Caveats

Every backtest summary repeats them; they apply equally here:

- Historical, not predictive. Past returns do not imply future
  performance.
- Forward returns are measured in **trading rows of the supplied price
  series**, not calendar days, so weekends/holidays are not
  fabricated.
- TCA, when applied, is a flat round-trip bps haircut and does not
  model market impact, slippage, or liquidity constraints.
- Survivorship and selection biases in the recorded signal universe
  are not corrected.
- Missing prices are reported under `n_skipped_missing_price`, never
  fabricated.

## TradingAgents Framework

TradingAgents is a multi-agent trading framework that mirrors the dynamics of real-world trading firms. By deploying specialized LLM-powered agents: from fundamental analysts, sentiment experts, and technical analysts, to trader, risk management team, the platform collaboratively evaluates market conditions and informs trading decisions. Moreover, these agents engage in dynamic discussions to pinpoint the optimal strategy.

<p align="center">
  <img src="assets/schema.png" style="width: 100%; height: auto;">
</p>

> TradingAgents framework is designed for research purposes. Trading performance may vary based on many factors, including the chosen backbone language models, model temperature, trading periods, the quality of data, and other non-deterministic factors. [It is not intended as financial, investment, or trading advice.](https://tauric.ai/disclaimer/)

Our framework decomposes complex trading tasks into specialized roles. This ensures the system achieves a robust, scalable approach to market analysis and decision-making.

### Analyst Team
- Fundamentals Analyst: Evaluates company financials and performance metrics, identifying intrinsic values and potential red flags.
- Sentiment Analyst: Analyzes social media and public sentiment using sentiment scoring algorithms to gauge short-term market mood.
- News Analyst: Monitors global news and macroeconomic indicators, interpreting the impact of events on market conditions.
- Technical Analyst: Utilizes technical indicators (like MACD and RSI) to detect trading patterns and forecast price movements.

<p align="center">
  <img src="assets/analyst.png" width="100%" style="display: inline-block; margin: 0 2%;">
</p>

### Researcher Team
- Comprises both bullish and bearish researchers who critically assess the insights provided by the Analyst Team. Through structured debates, they balance potential gains against inherent risks.

<p align="center">
  <img src="assets/researcher.png" width="70%" style="display: inline-block; margin: 0 2%;">
</p>

### Trader Agent
- Composes reports from the analysts and researchers to make informed trading decisions. It determines the timing and magnitude of trades based on comprehensive market insights.

<p align="center">
  <img src="assets/trader.png" width="70%" style="display: inline-block; margin: 0 2%;">
</p>

### Risk Management and Portfolio Manager
- Continuously evaluates portfolio risk by assessing market volatility, liquidity, and other risk factors. The risk management team evaluates and adjusts trading strategies, providing assessment reports to the Portfolio Manager for final decision.
- The Portfolio Manager approves/rejects the transaction proposal. If approved, the order will be sent to the simulated exchange and executed.

<p align="center">
  <img src="assets/risk.png" width="70%" style="display: inline-block; margin: 0 2%;">
</p>

## Installation and CLI

### Installation

Clone TradingAgents:
```bash
git clone https://github.com/TauricResearch/TradingAgents.git
cd TradingAgents
```

Create a virtual environment in any of your favorite environment managers:
```bash
conda create -n tradingagents python=3.13
conda activate tradingagents
```

Install the package and its dependencies:
```bash
pip install .
```

### Docker

Alternatively, run with Docker:
```bash
cp .env.example .env  # add your API keys
docker compose run --rm tradingagents
```

For local models with Ollama:
```bash
docker compose --profile ollama run --rm tradingagents-ollama
```

### Required APIs

TradingAgents supports multiple LLM providers. Set the API key for your chosen provider:

```bash
export OPENAI_API_KEY=...          # OpenAI (GPT)
export GOOGLE_API_KEY=...          # Google (Gemini)
export ANTHROPIC_API_KEY=...       # Anthropic (Claude)
export XAI_API_KEY=...             # xAI (Grok)
export DEEPSEEK_API_KEY=...        # DeepSeek
export DASHSCOPE_API_KEY=...       # Qwen (Alibaba DashScope)
export ZHIPU_API_KEY=...           # GLM (Zhipu)
export OPENROUTER_API_KEY=...      # OpenRouter
export ALPHA_VANTAGE_API_KEY=...   # Alpha Vantage
```

For enterprise providers (e.g. Azure OpenAI, AWS Bedrock), copy `.env.enterprise.example` to `.env.enterprise` and fill in your credentials.

For local models, configure Ollama with `llm_provider: "ollama"` in your config.

Alternatively, copy `.env.example` to `.env` and fill in your keys:
```bash
cp .env.example .env
```

### Alpaca live trading credentials (read-only by default)

TradingAgents can pull market data and an account snapshot from
[Alpaca](https://alpaca.markets) so reports reflect your real account
context. **Order placement is intentionally disabled in code** — even
with `allow_order_placement: true` set, the client refuses to submit
orders. Live trading requires a separate human-confirmation flow that
this app does not provide.

#### What you get

- Read-only OHLCV bars from Alpaca's market data API (use as a primary
  or fallback vendor for `get_stock_data`).
- A read-only account snapshot (status, equity, cash, buying power,
  open positions) appended to each run's report.
- A provenance manifest under `alpaca` in the JSON run summary
  recording which mode was used and that order placement is disabled.

#### Setup on macOS

1. Generate API keys at <https://app.alpaca.markets>. Use the **Live
   Trading** dashboard for live keys, or the **Paper Trading**
   dashboard for paper keys. The two are not interchangeable — a paper
   key will not authenticate against the live URL.
2. Add the keys to your `.env` file at the repo root:
   ```bash
   ALPACA_API_KEY=PK...
   ALPACA_SECRET_KEY=...
   # Legacy header names are accepted as fallbacks:
   # APCA_API_KEY_ID=PK...
   # APCA_API_SECRET_KEY=...
   ```
   Or export them in your shell:
   ```bash
   export ALPACA_API_KEY=PK...
   export ALPACA_SECRET_KEY=...
   ```
   On macOS, persist them in `~/.zshrc` (or `~/.bash_profile` for bash):
   ```bash
   echo 'export ALPACA_API_KEY=PK...' >> ~/.zshrc
   echo 'export ALPACA_SECRET_KEY=...' >> ~/.zshrc
   source ~/.zshrc
   ```
3. Copy the example config and run a dry-run to verify wiring:
   ```bash
   python scaffold/run.py --config scaffold/configs/live_with_alpaca.yaml --dry-run
   ```
4. Verify your credentials work read-only without running the full
   agent graph:
   ```python
   from tradingagents.dataflows.alpaca import AlpacaClient, load_alpaca_settings

   settings = load_alpaca_settings({"alpaca": {"enabled": True, "mode": "live"}})
   print(AlpacaClient(settings).verify_connection())
   ```

#### Config flags (under `alpaca:` in your YAML)

| Flag | Default | Meaning |
| --- | --- | --- |
| `enabled` | `false` | Master switch — when false, nothing else takes effect. |
| `mode` | `"paper"` | `"paper"` (paper-api.alpaca.markets) or `"live"` (api.alpaca.markets). |
| `use_for_market_data` | `false` | If true, `alpaca` becomes a vendor option for `get_stock_data`. Add it to `data_vendors.core_stock_apis` (e.g. `"alpaca,yfinance"`) to actually route through it. |
| `use_for_account_snapshot` | `false` | If true, the scaffold appends an account snapshot section + JSON block to each run. |
| `allow_order_placement` | `false` | **MUST stay false.** The client refuses orders even when this is true; flipping it does not enable trading. |
| `trading_base_url` | `null` | Override only for proxies / sandboxes; defaults to the documented URL for the chosen mode. |
| `market_data_base_url` | `null` | Override only for proxies / sandboxes; defaults to `https://data.alpaca.markets`. |

#### Safety contract

- The Alpaca client (`tradingagents/dataflows/alpaca.py`) does not
  expose any method that creates, replaces, or cancels orders. The
  vestigial `submit_order()` always raises `AlpacaOrderPlacementDisabled`.
- Credentials are read from environment variables only and never logged.
- The data-source manifest written to the run JSON records that order
  placement is inactive, regardless of config.

#### Optional: `alpaca-py` SDK

This repo uses `requests` directly for Alpaca to avoid an extra
dependency. If you have `alpaca-py` installed for other tooling, that's
fine — this module does not import it.

### CLI Usage

Launch the interactive CLI:
```bash
tradingagents          # installed command
python -m cli.main     # alternative: run directly from source
```
You will see a screen where you can select your desired tickers, analysis date, LLM provider, research depth, and more.

<p align="center">
  <img src="assets/cli/cli_init.png" width="100%" style="display: inline-block; margin: 0 2%;">
</p>

An interface will appear showing results as they load, letting you track the agent's progress as it runs.

<p align="center">
  <img src="assets/cli/cli_news.png" width="100%" style="display: inline-block; margin: 0 2%;">
</p>

<p align="center">
  <img src="assets/cli/cli_transaction.png" width="100%" style="display: inline-block; margin: 0 2%;">
</p>

## TradingAgents Package

### Implementation Details

We built TradingAgents with LangGraph to ensure flexibility and modularity. The framework supports multiple LLM providers: OpenAI, Google, Anthropic, xAI, DeepSeek, Qwen (Alibaba DashScope), GLM (Zhipu), OpenRouter, Ollama for local models, and Azure OpenAI for enterprise.

### Python Usage

To use TradingAgents inside your code, you can import the `tradingagents` module and initialize a `TradingAgentsGraph()` object. The `.propagate()` function will return a decision. You can run `main.py`, here's also a quick example:

```python
from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.default_config import DEFAULT_CONFIG

ta = TradingAgentsGraph(debug=True, config=DEFAULT_CONFIG.copy())

# forward propagate
_, decision = ta.propagate("NVDA", "2026-01-15")
print(decision)
```

You can also adjust the default configuration to set your own choice of LLMs, debate rounds, etc.

```python
from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.default_config import DEFAULT_CONFIG

config = DEFAULT_CONFIG.copy()
config["llm_provider"] = "openai"        # openai, google, anthropic, xai, deepseek, qwen, glm, openrouter, ollama, azure
config["deep_think_llm"] = "gpt-5.4"     # Model for complex reasoning
config["quick_think_llm"] = "gpt-5.4-mini" # Model for quick tasks
config["max_debate_rounds"] = 2

ta = TradingAgentsGraph(debug=True, config=config)
_, decision = ta.propagate("NVDA", "2026-01-15")
print(decision)
```

See `tradingagents/default_config.py` for all configuration options.

## Persistence and Recovery

TradingAgents persists two kinds of state across runs.

### Decision log

The decision log is always on. Each completed run appends its decision to `~/.tradingagents/memory/trading_memory.md`. On the next run for the same ticker, TradingAgents fetches the realised return (raw and alpha vs SPY), generates a one-paragraph reflection, and injects the most recent same-ticker decisions plus recent cross-ticker lessons into the Portfolio Manager prompt, so each analysis carries forward what worked and what didn't.

Override the path with `TRADINGAGENTS_MEMORY_LOG_PATH`.

### Checkpoint resume

Checkpoint resume is opt-in via `--checkpoint`. When enabled, LangGraph saves state after each node so a crashed or interrupted run resumes from the last successful step instead of starting over. On a resume run you will see `Resuming from step N for <TICKER> on <date>` in the logs; on a new run you will see `Starting fresh`. Checkpoints are cleared automatically on successful completion.

Per-ticker SQLite databases live at `~/.tradingagents/cache/checkpoints/<TICKER>.db` (override the base with `TRADINGAGENTS_CACHE_DIR`). Use `--clear-checkpoints` to reset all of them before a run.

```bash
tradingagents analyze --checkpoint           # enable for this run
tradingagents analyze --clear-checkpoints    # reset before running
```

```python
config = DEFAULT_CONFIG.copy()
config["checkpoint_enabled"] = True
ta = TradingAgentsGraph(config=config)
_, decision = ta.propagate("NVDA", "2026-01-15")
```

## Contributing

We welcome contributions from the community! Whether it's fixing a bug, improving documentation, or suggesting a new feature, your input helps make this project better. If you are interested in this line of research, please consider joining our open-source financial AI research community [Tauric Research](https://tauric.ai/).

Past contributions, including code, design feedback, and bug reports, are credited per release in [`CHANGELOG.md`](CHANGELOG.md).

## Citation

Please reference our work if you find *TradingAgents* provides you with some help :)

```
@misc{xiao2025tradingagentsmultiagentsllmfinancial,
      title={TradingAgents: Multi-Agents LLM Financial Trading Framework}, 
      author={Yijia Xiao and Edward Sun and Di Luo and Wei Wang},
      year={2025},
      eprint={2412.20138},
      archivePrefix={arXiv},
      primaryClass={q-fin.TR},
      url={https://arxiv.org/abs/2412.20138}, 
}
```
