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

# Real run with the default config (NVDA @ 2024-05-10, OpenAI mini models).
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
    enabled roles add `options_report`, `macro_report`, and/or
    `valuation_report` here too.
  - `custom_agents` — list of `{role, report_key, data_available}`
    entries describing which post-processing roles ran and whether
    yfinance returned usable data for each.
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
   - `simulation` — scenario / Monte Carlo price-path analyst. See
     [Simulation agent](#simulation-agent) below for details.
   Each enabled role appends a Markdown section and a `reports.<role>_report`
   entry to the JSON. If yfinance has no data for the role on the given
   ticker, the section still renders — clearly tagged with a
   **"Data unavailable"** caveat — and the overall run does not fail.

   ```yaml
   custom_agents:
     enabled: ["options", "macro", "valuation", "simulation"]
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

## Caveats

- A real run calls the LLM provider many times (analysts + debate +
  risk team + manager). Cost depends on the chosen models and debate
  rounds. Start with `gpt-5.4-mini` (or a Haiku/Flash equivalent) and
  `max_debate_rounds: 1` until you know what you're paying for.
- yfinance occasionally rate-limits; if you see empty data for a recent
  date, retry, switch to `alpha_vantage`, or pick an earlier date.
- The decision the framework returns is a research artifact. It does
  not place orders and is not a recommendation to trade.
