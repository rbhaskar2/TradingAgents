# TradingAgents — Runnable Scaffold

A thin, configurable wrapper around the upstream
[`tradingagents`](https://github.com/TauricResearch/TradingAgents) library.
The scaffold does not reimplement any agent logic — it just makes the
library easy to run from a YAML config and saves a JSON summary per run.

> **Education / research only.** This software is not financial,
> investment, or trading advice and does not place real orders. The
> upstream framework explicitly states that performance varies with
> models, prompts, data quality, and randomness; treat any output as a
> research artifact, not a recommendation.

## What you get

- `configs/default.yaml` — a documented YAML config (tickers, trade
  date, LLM provider, models, debate depth, data vendors).
- `run.py` — loads the YAML, merges it onto the library's
  `DEFAULT_CONFIG`, instantiates `TradingAgentsGraph`, and runs
  `.propagate()` for each ticker.
- `runs/` — JSON output per run (gitignored).
- `web_app.py` — a loopback-only browser UI that wraps `run_one_go.py`
  for one-click runs (see [Local web UI](#local-web-ui-scaffoldweb_apppy)).

The scaffold does **not** wrap the interactive CLI; for that, use the
upstream command directly (`tradingagents` or `python -m cli.main`).

## Setup

From the repo root:

```bash
# 1. Install the upstream package and the scaffold's two extra deps.
pip install -e .
pip install pyyaml python-dotenv

# 2. Provide an LLM API key. Either export it, or copy .env.example to
#    .env and fill it in. The scaffold loads .env automatically.
cp .env.example .env
# then edit .env and set the key for whichever provider you'll use
```

### Installing from `/tmp/tradingagents_alpaca_update.zip`

If you were given a zip update (e.g. from a colleague or a pinned
build), unpack it on top of a fresh checkout and reinstall:

```bash
# From the repo root, after `git clone` or pulling main:
unzip -o /tmp/tradingagents_alpaca_update.zip -d .

# Reinstall the package so the new files are picked up:
pip install -e .
pip install pyyaml python-dotenv requests
```

The `requests` install is a no-op if it is already pulled in by the
upstream package — listing it explicitly here keeps the
`alpaca_quote.py` smoke test usable in minimal environments.

### Alpaca credentials

If you plan to use the Alpaca integration (live data + account snapshot,
or the `alpaca_quote.py` smoke test), add the following to your `.env`
file at the repo root:

```bash
ALPACA_API_KEY=PK...        # from https://app.alpaca.markets
ALPACA_SECRET_KEY=...
# Legacy header-style names are accepted as fallbacks:
# APCA_API_KEY_ID=PK...
# APCA_API_SECRET_KEY=...
```

Order placement is **disabled in code** regardless of which keys you
set — every endpoint exposed here is read-only.

### Required API keys

Set the key matching `llm.provider` in your config. Only one is required.

| Provider     | Env var                |
|--------------|------------------------|
| `openai`     | `OPENAI_API_KEY`       |
| `google`     | `GOOGLE_API_KEY`       |
| `anthropic`  | `ANTHROPIC_API_KEY`    |
| `xai`        | `XAI_API_KEY`          |
| `deepseek`   | `DEEPSEEK_API_KEY`     |
| `dashscope`  | `DASHSCOPE_API_KEY`    |
| `zhipu`      | `ZHIPU_API_KEY`        |
| `openrouter` | `OPENROUTER_API_KEY`   |
| `azure`      | `AZURE_OPENAI_API_KEY` (plus the other vars in `.env.enterprise.example`) |
| `ollama`     | none (local)           |

If you set `data_vendors.*` to `alpha_vantage`, also set
`ALPHA_VANTAGE_API_KEY`. The default (`yfinance`) needs no key.

## Run

```bash
# Sanity-check config and imports without calling any LLM.
python scaffold/run.py --dry-run

# Real run with the default config (NVDA @ today's local date, OpenAI mini
# models). The example YAML now leaves `trade_date: null` so the run
# always tracks the current date — set an explicit YYYY-MM-DD only for
# back-dated reproducible runs.
python scaffold/run.py

# Custom config.
python scaffold/run.py --config scaffold/configs/my_run.yaml
```

Each successful run writes two files under `runs/`, both stamped
`<TICKER>_<DATE>_<UTC_TIMESTAMP>`:

- **`*.json`** — full machine-readable artifact:
  - `decision` / `format` — the short processed signal (e.g. `"Underweight"`),
    same as before. Preserved for any tooling that already reads it.
  - `reports` — the rich text from each agent extracted from
    `final_state`: `market_report`, `sentiment_report`, `news_report`,
    `fundamentals_report`, `investment_plan` (research manager),
    `trader_investment_plan`, `final_trade_decision` (risk judge),
    plus `investment_debate_state` and `risk_debate_state` (bull/bear
    and risk team back-and-forth) and `messages` (the LangGraph message
    trail, JSON-normalized). When `custom_agents.enabled` is set, the
    enabled roles add `options_report`, `macro_report`,
    `valuation_report`, `congress_trading_report`,
    `whale_activity_report`, and/or `insider_trading_report` here too.
  - `custom_agents` — list of `{role, report_key, data_available, provider}`
    entries describing which post-processing roles ran, whether the
    upstream feed returned usable data, and which provider was used.
  - `final_state` — the entire LangGraph `final_state` dict, best-effort
    converted to JSON (pydantic models → `model_dump()`, LangChain
    messages → `{type, name, content}`, anything else → `repr()`). Use
    this when you need a field the `reports` block didn't surface.
- **`*.md`** — human-readable Markdown report with the same content,
  laid out as headed sections so you can read it in any Markdown viewer.
  Open it with your editor, GitHub preview, or `glow` / `mdcat`.

> If `propagate()` ever returns a `final_state` shape the scaffold
> doesn't recognize (e.g. not a dict), the JSON is still written and
> the Markdown report is skipped with a stderr note — the run does not
> fail.

### Reading the report

```bash
# Latest run for NVDA, in your terminal
ls -t scaffold/runs/NVDA_*.md | head -1 | xargs less

# Or open it in your editor
ls -t scaffold/runs/NVDA_*.md | head -1 | xargs ${EDITOR:-open}

# Pull just one section out of the JSON with jq
jq -r '.reports.final_trade_decision' scaffold/runs/NVDA_*.json | tail -1
```

## Editing the config

Open `configs/default.yaml`. Common changes:

- **Symbols / date** — `run.tickers`, `run.trade_date`. The trade date
  is the "as-of" date; data is pulled up to (not beyond) it.
- **Cheaper / faster models** — set both `llm.deep_think_model` and
  `llm.quick_think_model` to a smaller model (e.g. `gpt-5.4-mini`,
  `gemini-3-flash`, `claude-haiku-4-5-20251001`).
- **Local models** — `llm.provider: ollama`, set
  `llm.backend_url: http://localhost:11434`, and pick an Ollama-served
  model name in the two model fields.
- **Drop analysts to speed up** — shrink
  `run.selected_analysts` (e.g. `["market", "fundamentals"]`).
- **Crash recovery** — `checkpoint_enabled: true` makes LangGraph
  persist state after each node so a crashed run can resume.

### Enabling and disabling agents

There are **two layers** of agents in the scaffold:

1. **Built-in analysts** (run inside the upstream LangGraph). Toggle via
   `run.selected_analysts`. Valid entries:
   - `market` — price/technical analyst.
   - `social` — social-media / sentiment analyst (enabled in the
     default config).
   - `news` — news analyst.
   - `fundamentals` — fundamentals analyst.
   Drop any entry from the list to skip that node entirely. Empty list
   is rejected by the upstream graph.

2. **Custom post-processing roles** (run *after* the graph, using the
   same configured LLM). Toggle via `custom_agents.enabled`. Valid
   entries:
   - `options` — derivatives / options analyst (uses the yfinance
     option chain when available).
   - `macro` — macro / sector analyst (uses yfinance ticker metadata).
   - `valuation` — equity-valuation analyst (uses yfinance multiples).
   - `congress_trading` — STOCK Act / congressional buying-trend analyst.
     No zero-key public feed ships with the scaffold; setting
     `QUIVER_API_KEY` or `CAPITOLTRADES_API_KEY` is detected (a future
     PR can wire a real client). Until then this role always renders
     a clearly-labelled "Data unavailable" structural section — it
     never fabricates filings, names, or transaction sizes.
   - `whale_activity` — institutional / large-holder / unusual-volume
     analyst. Default uses yfinance's free institutional-holders +
     volume snapshot; setting `WHALE_WISDOM_API_KEY` or
     `UNUSUAL_WHALES_API_KEY` is detected for future paid clients.
   - `insider_trading` — Form 4 officer/director transactions
     analyst. Default uses yfinance's mirror of Yahoo Finance insider
     data; setting `FINNHUB_API_KEY` or `SEC_API_KEY` is detected.
   - `simulation` — scenario / Monte Carlo price-path analyst. See
     [Simulation agent](#simulation-agent) below for details.
   Each enabled role appends a Markdown section and a `reports.<role>_report`
   entry to the JSON. If a feed has no data for the role on the given
   ticker, the section still renders — clearly tagged with a
   **"Data unavailable"** caveat — and the overall run does not fail.

   ```yaml
   custom_agents:
     enabled:
       - options
       - macro
       - valuation
       - congress_trading
       - whale_activity
       - insider_trading
       - simulation
     # Optional per-role provider hint, recorded on the run output.
     providers:
       congress_trading: "stub"      # or "quiverquant" / "capitoltrades"
       whale_activity: "yfinance"    # or "whalewisdom" / "unusualwhales"
       insider_trading: "yfinance"   # or "finnhub" / "sec_edgar"
   ```

   See `configs/live_with_custom_agents.yaml` for a copy-pastable
   example (the bundled batch config enables `simulation` by default).
   Set `enabled: []` (or omit the block) for behaviour identical to
   earlier scaffold versions.

### Simulation agent

The `simulation` role produces a *scenario research artifact* for each
ticker — bear/base/bull price targets and Monte Carlo percentiles
(p5 / p25 / p50 / p75 / p95) over three horizons (1 week, 1 month,
3 months) — together with a factor-impact breakdown that lists which
upstream reports the simulation could draw on. It is **not a forecast**
and **not a trade recommendation**; the prompt explicitly forbids
buy/sell/hold language.

**How it works.** The numerical bands are computed in pure Python
(`random` + `math`, no extra dependencies):

1. Pull ~6 months of daily closes from yfinance (`history(period="6mo")`)
   and compute the annualized close-to-close volatility (252-day scaling).
2. Run *N* geometric-Brownian-motion paths (`monte_carlo_paths`,
   default 2000) for each horizon's trading-day count
   (`1_week=5`, `1_month=21`, `3_months=63`) with neutral drift.
3. Take percentiles of the terminal-price distribution. Bear / base /
   bull are p10 / p50 / p90 by convention.
4. Ask the configured LLM to write a narrative around those numbers,
   citing each available factor (news, macro, socio-economic,
   technicals, fundamentals, sentiment, idiosyncratic-company-risk)
   from the upstream reports. The LLM is told **not to change** the
   numbers — only to describe them and the uncertainty.

If the volatility input is unavailable (yfinance returns nothing,
fewer than 20 closes, or the user sets `volatility_source: heuristic`)
the simulation falls back to a fixed 30 % annualized vol and labels
the report **"Simulation degraded"** so the conservative bands aren't
mistaken for calibrated estimates.

**Configuration.** Under `custom_agents.simulation`:

```yaml
custom_agents:
  enabled: ["simulation"]    # also accepted in addition to others
  simulation:
    horizons: ["1_week", "1_month", "3_months"]
    monte_carlo_paths: 2000          # 500–10000 is sensible
    volatility_source: "yfinance"    # or "heuristic"
    include_factor_impacts: true
    random_seed: 1729                # any int — fixed for reproducibility
```

**Outputs.** When `simulation` runs you get three artifacts:

- `reports.simulation_report` — the LLM Markdown narrative (in both
  the `*.json` and `*.md` files).
- `reports.simulation_data` — the structured payload (JSON), with
  `inputs`, `horizons.<name>.{scenarios, percentiles}`,
  `factor_impacts`, `caveats`, and `config`. Only present in the
  `*.json`.
- A top-level `simulation` key in the `*.json` mirrors
  `reports.simulation_data` so `jq '.simulation.horizons'` works
  without diving through `reports`.

The Markdown report also includes a compact per-horizon table after
the narrative so the numbers are easy to skim.

**Caveats.** The simulation is a *research illustration*, not a
forecast. Geometric Brownian motion assumes log-normal returns and
constant volatility — real markets have fat tails, regime shifts, and
event-driven jumps that this model does not see. There is no
options-implied vol, no live macro feed, and no calibrated drift. Read
the bands as a *what-if* range, not a probability statement about the
future.

```bash
# Quick batch run with the simulation enabled
python scaffold/run.py --config scaffold/configs/live_with_custom_agents.yaml

# Inspect just the per-horizon percentiles for a written run
ls -t scaffold/runs/NVDA_*.json | head -1 | xargs jq '.simulation.horizons'
```

   **Portfolio-batch guidance.** When running across a multi-symbol
   portfolio (e.g. via `run_portfolio_tradingagents.sh`), enabling
   `congress_trading`, `whale_activity`, and `insider_trading` by
   default is fine: every section degrades to a structural
   "Data unavailable" placeholder if no provider is configured, so a
   batch never breaks on missing keys. Disable a role only if you
   want to shorten the report or save LLM tokens.

## Validating the install

```bash
# Library tests (no network, no API keys required).
python -m pytest tests/ -q

# Smoke check: imports + config merge work end-to-end.
python scaffold/run.py --dry-run
```

### Quote-test (Alpaca credentials smoke test)

`scaffold/alpaca_quote.py` is a tiny, read-only CLI that fetches the
latest NBBO quote for one or more tickers. It uses the same Alpaca
credentials and module the live-data integration uses, so a successful
quote print confirms your credentials, network path, and install all
work:

```bash
# Single ticker
python scaffold/alpaca_quote.py UNH

# Several tickers in one call
python scaffold/alpaca_quote.py NVDA AAPL TSLA

# Force the paper endpoint association (defaults to live)
python scaffold/alpaca_quote.py --mode paper UNH
```

Behaviour:

- Loads `.env` from the repo root automatically when `python-dotenv`
  is installed; otherwise reads the same env vars (`ALPACA_API_KEY` /
  `ALPACA_SECRET_KEY`, with `APCA_API_KEY_ID` / `APCA_API_SECRET_KEY`
  as fallbacks).
- Exits non-zero with a clear stderr message if credentials, config,
  or required dependencies are missing.
- Does **not** place orders. The Alpaca client raises
  `AlpacaOrderPlacementDisabled` if any order-submission code path is
  reached, by design.

## Automated portfolio batch (`portfolio_to_docx.py`)

`scaffold/portfolio_to_docx.py` automates two things at once:

1. **Picking which tickers to analyze** from a Fidelity-style positions
   CSV — skipping cash sweeps (`FCASH`, `SPAXX`, ...), CUSIP-like plan
   IDs, and applying any `--min-value` / `--top-n` / `--include` /
   `--exclude` filters you pass.
2. **Combining the resulting Markdown reports into a single Word
   `.docx`** via `pandoc`.

It calls `scaffold/run.py` once per ticker (one config file per
ticker). A failed ticker is logged but never aborts the batch.

### Install pandoc on macOS

```bash
brew install pandoc
pandoc --version    # confirm 2.x or newer
```

If pandoc is unavailable, the script writes a clear error and (when it
got far enough to assemble reports) drops a combined Markdown file
next to the would-be `.docx` so you can convert it later.

### One-shot run (the Mac default)

```bash
# From the repo root, with .env populated for your LLM provider:
python scaffold/portfolio_to_docx.py \
  --csv ~/Downloads/Portfolio_Positions.csv \
  --base-config scaffold/configs/default.yaml \
  --trade-date "$(date +%Y-%m-%d)" \
  --min-value 1000 \
  --top-n 15 \
  --output-dir scaffold/runs \
  --output-docx scaffold/runs/portfolio.docx
```

What you get under `scaffold/runs/`:

- `portfolio_plan_<UTC>.txt` and `portfolio_plan_<UTC>.csv` — the
  include/exclude decision list with reasons (cash placeholder, CUSIP,
  below `--min-value`, etc.). Inspect this *before* you spend LLM
  tokens on a long batch.
- `configs/<TICKER>_<UTC>.yaml` — per-ticker generated config.
- `<TICKER>_<DATE>_<UTC>.json` and `.md` — the standard scaffold output
  for each successful ticker.
- `portfolio_<UTC>.docx` (or whatever you passed to `--output-docx`) —
  the combined Word document.

### Useful options

| Flag | What it does |
|------|--------------|
| `--csv PATH` | Positions CSV (Fidelity-style header row required). |
| `--base-config PATH` (alias `--config-template`) | Template YAML; per-ticker configs are rendered with `run.tickers` overridden. |
| `--trade-date YYYY-MM-DD` | Override the trade date for this batch. |
| `--min-value FLOAT` | Drop positions with `Current Value` below this. |
| `--min-pct FLOAT` | Drop positions with `Percent of Account` below this. |
| `--top-n INT` | After other filters, keep only the top-N by current value. |
| `--include AAA,BBB` | Restrict to these tickers (case-insensitive). |
| `--exclude AAA,BBB` | Skip these tickers. |
| `--output-dir DIR` | Where to write reports + docx. Default `scaffold/runs`. |
| `--output-docx PATH` | Explicit docx path. Default `<output-dir>/portfolio_<UTC>.docx`. |
| `--dry-run` | Generate the plan + per-ticker configs and call `run.py --dry-run`; no LLM, no docx. |
| `--skip-run` | Skip running `run.py`; only assemble the docx from reports already in `--output-dir`. Useful after a long batch where you only want to refresh the docx. |
| `--no-docx` | Skip the docx step entirely (e.g. CI with no pandoc). |

### Smoke-test the pipeline (no LLM, no network)

```bash
# Dry run from a sample CSV — exercises CSV parsing, plan generation,
# per-ticker config rendering, and a `--dry-run` invocation of run.py.
python scaffold/portfolio_to_docx.py \
  --csv tests/fixtures/sample_positions.csv \
  --dry-run
```

### Refreshing only the docx

If a long batch already wrote `*.md` reports under `scaffold/runs/`,
rebuild just the Word document from them:

```bash
python scaffold/portfolio_to_docx.py \
  --skip-run \
  --include AAPL,NVDA,MSFT \
  --output-dir scaffold/runs \
  --output-docx scaffold/runs/portfolio.docx
```

> **Safety.** This script is read-only end-to-end. It calls
> `scaffold/run.py`, which calls the upstream `tradingagents` library,
> which never places orders. The Alpaca integration shipped with this
> scaffold is read-only by construction. Treat the resulting `.docx`
> as a research artifact, not a recommendation.

## Local web UI (`scaffold/web_app.py`)

A loopback-only browser front-end for the same `run_one_go.py` CLI.
No new Python dependencies — it runs on the standard library
`http.server`.

### What it does

- Form for one-shot runs: enter tickers, upload a positions CSV, pick
  mode (single / multi / portfolio / retirement), depth, provider
  (default `ollama`), trade date (default: today's local date — pass
  `--default-trade-date YYYY-MM-DD` to pre-fill a different one, or
  override the field in the form for a one-off).
- **Model picker**: deep / quick model fields auto-suggest the models
  installed on your local Ollama daemon (queried via the JSON endpoint
  `GET /api/ollama/models`). If Ollama is unreachable, the fields fall
  back to plain text input — type any model name. Default is read from
  `$TRADINGAGENTS_DEFAULT_MODEL` (falls back to `qwen2.5:14b`). Names
  are validated against a strict
  `[A-Za-z0-9_.:/-]{1,96}` pattern before being passed as
  `--deep-model` / `--quick-model` to `run_one_go.py`.
- Submits jobs in a background thread via `subprocess`. The agent code
  itself is never duplicated — every job shells out to
  `python scaffold/run_one_go.py …`.
- Job table with status (queued / running / succeeded / failed /
  cancelled), the exact command, start/end times, and a tail of the
  log. Each queued or running job has a **Cancel** button:
  - **Queued** → marked `cancelled` immediately; the subprocess is
    never spawned.
  - **Running** → the subprocess (and its process group on POSIX) is
    sent `SIGTERM`, then `SIGKILL` after 5 s if it has not exited.
    Status flips to `cancelled` once the read loop drains.
  - Cancellation is thread-safe (per-job lock) and idempotent. Jobs
    that have already finished cannot be cancelled — the API returns
    HTTP 409 and the UI hides the button.
- Reports panel that lists the latest `*.md` / `*.json` / `*.docx`
  files under `scaffold/runs/`. Markdown reports render in the browser;
  JSON / DOCX are downloadable.
- Preflight panel that calls `scaffold/preflight.py --json` on demand,
  optionally with `--check-network`.

### Safety

- Binds **only** to `127.0.0.1` by default. The bind helper rejects any
  non-loopback host, and incoming connections from non-loopback peers
  are refused.
- Never displays environment-variable values — preflight only reports
  whether keys are *set*.
- Validates every ticker against the same path-traversal-safe pattern
  used by `tradingagents.dataflows.utils.safe_ticker_component`.
- Uploaded CSVs are written to `scaffold/uploads/<UTC>_<safe-name>.csv`
  (filenames are sanitized to `[A-Za-z0-9._-]` and capped at 64 chars,
  body capped at 5 MB). Anything else is rejected.
- Inherits the underlying CLI's hard rule: order placement stays off.

### Run it

```bash
# From the repo root, with deps installed:
make ui                                  # http://127.0.0.1:8765
# or:
python scaffold/run_one_go.py ui         # same thing
python scaffold/run_one_go.py ui --port 9000 --default-trade-date 2026-04-15
# or (lets the UI pick today's local date automatically):
python scaffold/run_one_go.py ui --port 9000
python scaffold/web_app.py               # equivalent
```

Then open <http://127.0.0.1:8765> in any browser. Stop with Ctrl-C.

### macOS install / run quick reference

```bash
# Install Python + Ollama once.
brew install python uv ollama
# The default model name is configurable. Either edit
# $TRADINGAGENTS_DEFAULT_MODEL in your shell rc or pull qwen2.5:14b:
ollama pull "${TRADINGAGENTS_DEFAULT_MODEL:-qwen2.5:14b}"
ollama serve &                           # leave running in a separate terminal

# From the repo root:
uv sync                                  # or: pip install -e .
make preflight                           # offline health check
make ui                                  # opens local UI at :8765
```

### Troubleshooting

| Symptom | Likely cause / fix |
|---------|-------------------|
| `refusing to bind 0.0.0.0` | The UI is loopback-only by design. Use `--host 127.0.0.1` (the default). If you really need remote access, tunnel via `ssh -L`. |
| `Address already in use` | Another process owns port `8765`. Pass `--port 9000` (or `UI_PORT=9000 make ui`). |
| Jobs stuck in `running` forever | `run_one_go.py` is waiting on the LLM. Make sure Ollama is running (`ollama serve`) and the model is pulled (`ollama pull "$TRADINGAGENTS_DEFAULT_MODEL"`, defaulting to `qwen2.5:14b`). |
| `portfolio mode requires a CSV upload` | Switch the *Mode* dropdown to *portfolio* and select an actual `.csv`. |
| Reports panel empty | Nothing has been written under `scaffold/runs/` yet. Click *Refresh* after a job succeeds, or run a `--dry-run` first. |
| Browser shows `loopback only` | A non-loopback peer hit the server. Check the URL — must be `http://127.0.0.1:<port>`. |
| Model dropdown is empty / shows "Ollama unreachable" | `ollama serve` is not running, or the daemon is on a non-default host. The deep / quick model fields still accept free-form text — just type the model name. |
| Cancel button does nothing | The job already finished — the API replies with HTTP 409 and the button disappears on the next refresh. For running jobs, there is a 5 s grace period before `SIGKILL`. |

## Maintenance, backup, and cleanup

The scaffold writes to two directories the user owns:

- `scaffold/runs/` — JSON, Markdown, and DOCX reports per run.
- `scaffold/uploads/` — positions CSVs uploaded via the local web UI.

Both are gitignored (see `.gitignore` and `SECURITY.md` at the repo
root). They can grow without bound if you run many tickers, so a few
helper targets exist:

```bash
make status                              # branch, dirty files, runs/uploads usage
make clean-runs                          # empty scaffold/runs/
make clean-uploads                       # empty scaffold/uploads/
make clean-all                           # both
make secret-scan                         # grep staged diff for likely secrets
```

### Daily usage (local Mac)

```bash
ollama serve &                           # if not already running
cd ~/path/to/TradingAgents
git pull --ff-only

make preflight                           # offline health check
make preflight-net                       # adds Ollama + yfinance probes

make ui                                  # browser UI at :8765
# or:
make single TICKER=NVDA
make portfolio CSV=~/Downloads/positions.csv
```

### Backup tips

- Back up `scaffold/runs/` separately if you want to keep historical
  reports — git intentionally does **not** track it.
- Never back up `.env` to a cloud service in plaintext. Use a password
  manager or your OS keychain instead.
- `tests/fixtures/sample_positions.csv` is synthetic; do not replace
  it with your real holdings.

### Troubleshooting commands

```bash
# Is the UI running on the expected port?
lsof -nP -iTCP:8765 -sTCP:LISTEN

# Find the largest report files (e.g. before pruning).
du -ah scaffold/runs | sort -h | tail -20

# Confirm .env is not tracked or staged before pushing.
git ls-files .env || echo "ok — .env not tracked"
git status -- .env

# Smoke-test the web app's argv builder without starting the server.
python -m pytest tests/test_scaffold_web_app.py -q
```

## Caveats

- A real run calls the LLM provider many times (analysts + debate +
  risk team + manager). Cost depends on the chosen models and debate
  rounds. Start with `gpt-5.4-mini` (or a Haiku/Flash equivalent) and
  `max_debate_rounds: 1` until you know what you're paying for.
- yfinance occasionally rate-limits; if you see empty data for a recent
  date, retry, switch to `alpha_vantage`, or pick an earlier date.
- The decision the framework returns is a research artifact. It does
  not place orders and is not a recommendation to trade.
