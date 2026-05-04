# Security & Privacy Notes

This project is **education / research software**. It can call third-party
LLMs and brokerage APIs, write reports that may contain ticker-level
opinions, and accept user uploads (positions CSVs). The notes below
describe the safety guarantees the scaffold makes, what it does *not*
guarantee, and the steps to keep secrets and private data out of git.

## Hard guarantees enforced in code

These are checked by tests in `tests/test_scaffold_web_app.py` and
`tests/test_safe_ticker_component.py` and should not be relaxed:

1. **No order placement.** `scaffold/run_one_go.py` and the Alpaca
   integration (`tradingagents/dataflows/alpaca.py`) hard-code
   `allow_order_placement=False`. Even if Alpaca live keys are present
   in `.env`, the client refuses to submit orders.
2. **Loopback-only web UI.** `scaffold/web_app.py` refuses to bind any
   non-loopback host (`make_server` raises `ValueError`) and per-request
   refuses non-loopback peers. There is no auth layer because there is
   no remote attack surface to authenticate.
3. **No `shell=True`.** Every `subprocess.{run,call,Popen}` invocation
   in the repo passes an `argv` list. User-supplied tickers, file paths,
   provider names, model names, depths, and trade dates are all
   validated against allow-lists / regex whitelists before they reach
   any subprocess argv.
4. **Path traversal blocked.** `safe_report_path` resolves and rejects
   any request that escapes `scaffold/runs/`. Uploaded CSV filenames
   are sanitized via `safe_upload_filename` and stored under
   `scaffold/uploads/<UTC-stamp>_<safe-stem>.csv`.
5. **No env-var values are echoed.** The preflight panel reports only
   the *names* of detected API keys, never the values.

## Things the scaffold does **not** guarantee

- It does not encrypt local report files. Anyone with access to your
  Mac filesystem can read `scaffold/runs/`.
- It does not redact LLM prompts/responses. If you upload a positions
  CSV with private holdings, those tickers and quantities are sent to
  whichever LLM provider you configured.
- It does not rate-limit or audit your LLM API spend. Use provider
  dashboards.
- It does not validate the content of report files for sensitive data
  before bundling them into DOCX outputs.

## Keeping secrets and private data out of git

The repo `.gitignore` already excludes:

- `.env`, `.env.local`, `.env.enterprise`, `.env.*.local`, `*.pem`, `*.key`
- `scaffold/runs/`, `scaffold/uploads/`, `*.log`, `logs/`
- `onego_*.yaml` (transient per-run configs)
- `secrets/`, `credentials.json`
- AI assistant context files (`CLAUDE.md`, `AGENTS.md`, `.claude/`)

Verify before committing:

```bash
# Show staged + unstaged changes
git status
# Audit any new file you're about to commit for secrets
git diff --staged | grep -iE "api_key|secret|token|password" || echo OK
```

## Reporting an issue

If you find a security issue, do **not** open a public GitHub issue.
Instead email the repo maintainer or open a private security advisory
on GitHub. Include reproduction steps and the affected branch.

## Operator checklist

Before sharing or committing:

- [ ] `.env` is **not** staged: `git status -- .env`
- [ ] `scaffold/runs/` and `scaffold/uploads/` are **not** staged
- [ ] No real positions CSV is committed under `tests/fixtures/`
      (the existing `sample_positions.csv` uses synthetic tickers)
- [ ] The Alpaca config is paper-mode unless you intend live data
- [ ] `make preflight` reports OK for the providers you intend to use
- [ ] If running the local UI, you can reach `http://127.0.0.1:8765/`
      from the same Mac but **not** from another device on the LAN
