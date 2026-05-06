"""One-command entry point for the TradingAgents scaffold.

Wraps the existing `scaffold/run.py`, `scaffold/portfolio_to_docx.py`,
and `scaffold/alpaca_quote.py` CLIs behind a single subcommand interface
so the whole app can be exercised with one command.

Subcommands:
  setup              Print a checklist of what to install / configure on macOS.
  quote              Fetch a live Alpaca NBBO quote for one or more tickers.
  single             Run the full agent graph for one ticker.
  multi              Run the full agent graph for several tickers.
  portfolio          Read a Fidelity-like positions CSV and emit a Word doc.
  retirement         Run a curated retirement-fund ticker list as a multi run.
  retirement-funds   Deterministic mutual-fund / target-date roster analysis.
  options            Deterministic read-only options-chain analyzer (no LLM, no orders).
  ui                 Launch the local browser UI (loopback only).
  reports            Report library — list / Excel export / keep / clean.
  test               Run the scaffold unit tests (offline, no LLM, no network).

All subcommands accept ``--dry-run`` (where applicable) and synthesize a
temporary YAML config on the fly so the user does not have to hand-edit
files. Defaults: Ollama as LLM provider (no key required), yfinance for
data, custom agents disabled (``simple`` mode) or all-on (``deep`` mode).

Education / research only — not financial advice. Alpaca is wired in
read-only mode; order placement is disabled in code and config.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

import yaml

# Local helpers shared with scaffold/run.py, scaffold/web_app.py,
# scaffold/preflight.py and scaffold/language_guard.py so the default
# Ollama model and retirement preset have one source of truth.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _defaults import default_ollama_model, default_retirement_preset  # noqa: E402
import settings as user_settings  # noqa: E402


def today_iso() -> str:
    """Today's local date as YYYY-MM-DD.

    Wrapped in a function so callers (and tests) can monkey-patch it
    and so the default is resolved at *call* time, not at module-load
    time.
    """
    return date.today().isoformat()

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = Path(__file__).resolve().parent

# Curated retirement-fund-style tickers. Broad-market US/intl ETFs +
# bond ETF. Override at runtime with --tickers on the `retirement`
# subcommand, or globally with $TRADINGAGENTS_RETIREMENT_PRESET (e.g.
# a Fidelity-flavoured list: "FXAIX FSPSX FXNAX FZROX FSKAX").
# RETIREMENT_PRESET is kept as a constant for backward-compat callers
# that imported it; new code should prefer default_retirement_preset().
RETIREMENT_PRESET = default_retirement_preset()


def _build_yaml(
    *,
    tickers: list[str],
    trade_date: str,
    provider: str,
    deep_model: str,
    quick_model: str,
    backend_url: str | None,
    output_dir: Path,
    custom_roles: list[str],
    use_alpaca_data: bool,
    debug: bool,
    trading_decision: dict | None = None,
    language: str = "English",
    language_guard_mode: str = "warn",
    data_provider_order: list[dict] | None = None,
    chosen_provider: dict | None = None,
) -> dict:
    """Synthesize a YAML config dict from CLI flags.

    ``data_provider_order`` and ``chosen_provider`` come from
    ``settings.resolve_data_provider_order`` /
    ``settings.chosen_data_provider``. When provided they drive the
    ``data_vendors.core_stock_apis`` value and add a redacted
    ``data_vendors._resolution`` block (env-var *names* only, never
    values) so generated reports can echo which provider was used and
    why.
    """
    if data_provider_order is not None:
        core_stock_apis = user_settings.core_stock_apis_string(data_provider_order)
    else:
        core_stock_apis = "alpaca,yfinance" if use_alpaca_data else "yfinance"

    cfg: dict = {
        "run": {
            "tickers": tickers,
            "trade_date": trade_date,
            "selected_analysts": ["market", "social", "news", "fundamentals"],
            "debug": debug,
            "output_dir": str(output_dir),
        },
        "llm": {
            "provider": provider,
            "deep_think_model": deep_model,
            "quick_think_model": quick_model,
        },
        "debate": {"max_debate_rounds": 1, "max_risk_discuss_rounds": 1},
        "data_vendors": {
            "core_stock_apis": core_stock_apis,
            "technical_indicators": "yfinance",
            "fundamental_data": "yfinance",
            "news_data": "yfinance",
        },
        "checkpoint_enabled": False,
        "output_language": language,
        "language_guard": {"mode": language_guard_mode},
        "custom_agents": {"enabled": custom_roles},
    }
    if data_provider_order is not None:
        cfg["data_vendors"]["_resolution"] = {
            "order": [
                {
                    "name": r["name"],
                    "type": r["type"],
                    "enabled": r["enabled"],
                    "priority": r["priority"],
                    "implemented": r["implemented"],
                    "credentials_present": r["credentials_present"],
                    "source": r.get("source", "user"),
                    "api_key_env_var": r.get("api_key_env_var", ""),
                    "api_secret_env_var": r.get("api_secret_env_var", ""),
                }
                for r in data_provider_order
            ],
            "chosen": chosen_provider or {},
        }
    if trading_decision:
        cfg["trading_decision"] = trading_decision
    if backend_url:
        cfg["llm"]["backend_url"] = backend_url
    chosen_type = (chosen_provider or {}).get("used") if chosen_provider else None
    alpaca_in_use = use_alpaca_data or chosen_type == "alpaca"
    if alpaca_in_use:
        cfg["alpaca"] = {
            "enabled": True,
            "mode": "live",
            "use_for_market_data": True,
            "use_for_account_snapshot": True,
            # Hard safety: order placement stays off. The Alpaca client also
            # refuses to submit orders regardless of this flag.
            "allow_order_placement": False,
        }
    return cfg


def _resolve_data_providers() -> tuple[list[dict], dict]:
    """Compute provider order + chosen provider from saved Settings.

    Returns ``(order, chosen)``. Both are safe to embed in generated
    YAML — neither contains secret values, only env-var *names*.
    """
    saved = user_settings.load_settings()
    order = user_settings.resolve_data_provider_order(saved)
    chosen = user_settings.chosen_data_provider(order)
    return order, chosen


def _write_temp_config(cfg: dict) -> Path:
    fd, name = tempfile.mkstemp(prefix="onego_", suffix=".yaml", dir=str(REPO_ROOT))
    os.close(fd)
    path = Path(name)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _exec(cmd: list[str]) -> int:
    print(f"[one-go] $ {' '.join(cmd)}")
    return subprocess.call(cmd)


def _resolve_custom_roles(depth: str) -> list[str]:
    if depth == "off":
        return []
    if depth == "lite":
        return ["valuation", "simulation"]
    if depth == "deep":
        return [
            "options", "macro", "valuation",
            "congress_trading", "whale_activity", "insider_trading",
            "simulation",
        ]
    return []


def _trading_decision_block_from_args(args: argparse.Namespace) -> dict | None:
    """Build a YAML ``trading_decision`` block from CLI flags.

    Returns ``None`` if the user explicitly disabled the layer; otherwise
    returns a dict that the scaffold's run.py merges into its config.
    """
    if getattr(args, "no_trade_plan", False):
        return {"enabled": False}
    block: dict = {"enabled": True}
    for flag, key in (
        ("max_position_pct", "max_position_pct"),
        ("max_risk_per_trade_pct", "max_risk_per_trade_pct"),
        ("min_reward_risk", "min_reward_risk"),
        ("follow_up_days", "follow_up_days"),
        ("holdings_csv", "portfolio_holdings_csv"),
        ("ticker_weight_cap_pct", "ticker_weight_cap_pct"),
        ("sector_weight_cap_pct", "sector_weight_cap_pct"),
    ):
        v = getattr(args, flag, None)
        if v not in (None, ""):
            block[key] = v
    return block


def _add_common_run_flags(p: argparse.ArgumentParser) -> None:
    # Resolve user-saved Settings once at parser-build time; CLI flags
    # the user *explicitly* passes still override these (argparse stores
    # the user value over the default). When no settings file exists the
    # fallback Settings carry env-var-resolved model defaults so the
    # historical $TRADINGAGENTS_DEFAULT_MODEL contract still holds.
    s = user_settings.load_settings()
    p.add_argument("--trade-date", default=None,
                   help="As-of date (YYYY-MM-DD). Default: today's local date "
                        "or the saved Settings explicit date.")
    p.add_argument("--provider", default=s.default_provider,
                   help=f"LLM provider. Default: {s.default_provider}.")
    p.add_argument("--deep-model", default=s.default_deep_model,
                   help=f"Deep-think model name. Default: {s.default_deep_model} "
                        "(override with --deep-model, saved Settings, or "
                        "$TRADINGAGENTS_DEFAULT_MODEL).")
    p.add_argument("--quick-model", default=s.default_quick_model,
                   help=f"Quick-think model name. Default: {s.default_quick_model} "
                        "(override with --quick-model, saved Settings, or "
                        "$TRADINGAGENTS_DEFAULT_MODEL).")
    p.add_argument("--backend-url", default="http://127.0.0.1:11434/v1",
                   help="Override LLM backend URL. Default: local Ollama.")
    p.add_argument("--output-dir", default=str(SCAFFOLD / "runs"),
                   help="Where to write JSON/Markdown reports.")
    p.add_argument("--depth", choices=("off", "lite", "deep"),
                   default=s.default_run_depth,
                   help="Custom-agent depth. off=core 4 only; lite=+valuation"
                        "/simulation; deep=all 7 post-processing roles.")
    p.add_argument("--use-alpaca-data", action="store_true",
                   help="Route core OHLCV through Alpaca (read-only). "
                        "Requires ALPACA_API_KEY/ALPACA_SECRET_KEY in .env.")
    p.add_argument("--dry-run", action="store_true",
                   help="Validate config + imports, do not call the LLM.")
    p.add_argument("--quiet", action="store_true",
                   help="Disable verbose agent streaming.")
    # Trading-decision layer knobs (research only; never places orders).
    p.add_argument("--no-trade-plan", action="store_true",
                   help="Disable the read-only Trading Decision Layer.")
    p.add_argument("--max-position-pct", type=float, default=s.max_position_pct,
                   help=f"Max position size cap (pct). Default {s.max_position_pct}.")
    p.add_argument("--max-risk-per-trade-pct", type=float,
                   default=s.max_risk_per_trade_pct,
                   help=f"Max risk per trade (pct). Default {s.max_risk_per_trade_pct}.")
    p.add_argument("--min-reward-risk", type=float, default=s.min_reward_risk,
                   help=f"Min reward/risk ratio. Default {s.min_reward_risk}.")
    p.add_argument("--follow-up-days", type=int, default=s.follow_up_days,
                   help=f"Days until follow-up review. Default {s.follow_up_days}.")
    # Phase 1: optional holdings CSV for portfolio-fit / concentration
    # checks. The path is recorded into the trading_decision config
    # block but redacted from any output artifact (research only;
    # private holdings stay private).
    p.add_argument("--holdings-csv", default="",
                   help="Optional path to a holdings CSV (ticker,quantity,"
                        "price,value,sector). Used for portfolio_fit and "
                        "concentration checks. The path is never echoed "
                        "into output JSON or the report library.")
    p.add_argument("--ticker-weight-cap-pct", type=float, default=None,
                   help="Per-ticker concentration cap (pct of portfolio). "
                        "Default 5.0.")
    p.add_argument("--sector-weight-cap-pct", type=float, default=None,
                   help="Per-sector concentration cap (pct of portfolio). "
                        "Default 25.0.")
    # English-only language guard. ``warn`` is the safe default — non-English
    # output is flagged in-line but the run still completes. ``translate``
    # routes Chinese passages through the configured Ollama model.
    p.add_argument("--language", default=s.language,
                   help=f"Output language for agent reports. Default: {s.language}.")
    p.add_argument("--language-guard", default=s.language_guard_mode,
                   choices=("off", "warn", "flag", "translate", "fail"),
                   help="How to handle Chinese / non-English output: off (no "
                        "guard), warn (default — log + append warning block), "
                        "flag (silent warning block), translate (Ollama "
                        "translation back to English), fail (abort the run).")


def _run_with_yaml(cfg: dict, dry_run: bool) -> int:
    yaml_path = _write_temp_config(cfg)
    try:
        cmd = [sys.executable, str(SCAFFOLD / "run.py"), "--config", str(yaml_path)]
        if dry_run:
            cmd.append("--dry-run")
        return _exec(cmd)
    finally:
        try:
            yaml_path.unlink()
        except OSError:
            pass


def cmd_setup(_: argparse.Namespace) -> int:
    print("# TradingAgents one-go setup checklist (macOS)\n")
    print("1. Install Python 3.10+ and uv (recommended):")
    print("     brew install python uv\n")
    print("2. From the repo root, install dependencies:")
    print("     uv sync       # or: pip install -e .\n")
    _model = default_ollama_model()
    print("3. Install Ollama for the default local LLM (no API key needed):")
    print(f"     brew install ollama && ollama pull {_model}")
    print("     ollama serve   # in a separate terminal")
    print("     # (Override the default with TRADINGAGENTS_DEFAULT_MODEL=<name>)\n")
    print("4. (Optional) Create .env in the repo root with your keys:")
    print("     OPENAI_API_KEY=sk-...           # only if --provider openai")
    print("     ALPACA_API_KEY=PK...            # only if --use-alpaca-data")
    print("     ALPACA_SECRET_KEY=...           # only if --use-alpaca-data\n")
    print("5. Smoke-test offline:")
    print("     python scaffold/run_one_go.py test\n")
    print("6. Run a single-ticker report:")
    print("     python scaffold/run_one_go.py single NVDA --dry-run")
    print("     python scaffold/run_one_go.py single NVDA\n")
    print("Education / research only — not financial advice. Alpaca is wired")
    print("in READ-ONLY mode and never places orders.")
    return 0


def cmd_quote(args: argparse.Namespace) -> int:
    cmd = [sys.executable, str(SCAFFOLD / "alpaca_quote.py"), "--mode", args.mode]
    cmd.extend(args.tickers)
    return _exec(cmd)


def cmd_single(args: argparse.Namespace) -> int:
    order, chosen = _resolve_data_providers()
    cfg = _build_yaml(
        tickers=[args.ticker.upper()],
        trade_date=args.trade_date,
        provider=args.provider,
        deep_model=args.deep_model,
        quick_model=args.quick_model,
        backend_url=args.backend_url if args.provider == "ollama" else None,
        output_dir=Path(args.output_dir),
        custom_roles=_resolve_custom_roles(args.depth),
        use_alpaca_data=args.use_alpaca_data,
        debug=not args.quiet,
        trading_decision=_trading_decision_block_from_args(args),
        language=getattr(args, "language", "English"),
        language_guard_mode=getattr(args, "language_guard", "warn"),
        data_provider_order=order,
        chosen_provider=chosen,
    )
    return _run_with_yaml(cfg, args.dry_run)


def cmd_multi(args: argparse.Namespace) -> int:
    tickers = [t.strip().upper() for t in args.tickers if t.strip()]
    if not tickers:
        print("[one-go] No tickers provided.", file=sys.stderr)
        return 2
    order, chosen = _resolve_data_providers()
    cfg = _build_yaml(
        tickers=tickers,
        trade_date=args.trade_date,
        provider=args.provider,
        deep_model=args.deep_model,
        quick_model=args.quick_model,
        backend_url=args.backend_url if args.provider == "ollama" else None,
        output_dir=Path(args.output_dir),
        custom_roles=_resolve_custom_roles(args.depth),
        use_alpaca_data=args.use_alpaca_data,
        debug=not args.quiet,
        trading_decision=_trading_decision_block_from_args(args),
        language=getattr(args, "language", "English"),
        language_guard_mode=getattr(args, "language_guard", "warn"),
        data_provider_order=order,
        chosen_provider=chosen,
    )
    return _run_with_yaml(cfg, args.dry_run)


def cmd_portfolio(args: argparse.Namespace) -> int:
    order, chosen = _resolve_data_providers()
    cfg = _build_yaml(
        tickers=["AAPL"],  # placeholder; portfolio_to_docx overrides per ticker
        trade_date=args.trade_date,
        provider=args.provider,
        deep_model=args.deep_model,
        quick_model=args.quick_model,
        backend_url=args.backend_url if args.provider == "ollama" else None,
        output_dir=Path(args.output_dir),
        custom_roles=_resolve_custom_roles(args.depth),
        use_alpaca_data=args.use_alpaca_data,
        debug=not args.quiet,
        trading_decision=_trading_decision_block_from_args(args),
        language=getattr(args, "language", "English"),
        language_guard_mode=getattr(args, "language_guard", "warn"),
        data_provider_order=order,
        chosen_provider=chosen,
    )
    base_yaml = _write_temp_config(cfg)
    try:
        cmd = [
            sys.executable, str(SCAFFOLD / "portfolio_to_docx.py"),
            "--csv", args.csv,
            "--base-config", str(base_yaml),
            "--trade-date", args.trade_date,
            "--output-dir", args.output_dir,
        ]
        if args.output_docx:
            cmd.extend(["--output-docx", args.output_docx])
        if args.min_value is not None:
            cmd.extend(["--min-value", str(args.min_value)])
        if args.top_n is not None:
            cmd.extend(["--top-n", str(args.top_n)])
        if args.dry_run:
            cmd.append("--dry-run")
        return _exec(cmd)
    finally:
        try:
            base_yaml.unlink()
        except OSError:
            pass


def cmd_retirement(args: argparse.Namespace) -> int:
    if args.tickers:
        tickers = [t.strip().upper() for t in args.tickers if t.strip()]
    else:
        tickers = user_settings.resolve_retirement_tickers(
            user_settings.load_settings()
        )
    print(f"[one-go] retirement-fund batch: {tickers}")
    order, chosen = _resolve_data_providers()
    cfg = _build_yaml(
        tickers=tickers,
        trade_date=args.trade_date,
        provider=args.provider,
        deep_model=args.deep_model,
        quick_model=args.quick_model,
        backend_url=args.backend_url if args.provider == "ollama" else None,
        output_dir=Path(args.output_dir),
        # Retirement-fund presets are broad ETFs; macro / valuation /
        # simulation are the relevant roles. Insider/Congress/whale don't
        # apply to ETFs.
        custom_roles=_resolve_custom_roles("lite"),
        use_alpaca_data=args.use_alpaca_data,
        debug=not args.quiet,
        trading_decision=_trading_decision_block_from_args(args),
        language=getattr(args, "language", "English"),
        language_guard_mode=getattr(args, "language_guard", "warn"),
        data_provider_order=order,
        chosen_provider=chosen,
    )
    return _run_with_yaml(cfg, args.dry_run)


def cmd_retirement_funds(args: argparse.Namespace) -> int:
    """Deterministic retirement-fund roster analysis.

    Unlike ``cmd_retirement`` (which runs the stock TradingAgents graph
    on a curated ETF basket), this subcommand runs a no-LLM, no-network
    analyzer over a 401(k)-style mutual-fund roster CSV. The output is
    Markdown + JSON (+ optional .docx if pandoc is available) under
    ``--output-dir``.
    """
    sys.path.insert(0, str(SCAFFOLD))
    import retirement_funds  # type: ignore[import-not-found]

    csv_path = Path(args.csv).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    print(f"[one-go] retirement-funds analyzer on {csv_path}")
    try:
        result = retirement_funds.run_cli(
            csv_path, out_dir,
            docx=not args.no_docx,
            title=args.title,
        )
    except FileNotFoundError as exc:
        print(f"[one-go] {exc}", file=sys.stderr)
        return 2
    print(f"[one-go] markdown: {result['md_path']}")
    print(f"[one-go] json:     {result['json_path']}")
    if result.get("docx_path"):
        print(f"[one-go] docx:     {result['docx_path']}")
    else:
        print("[one-go] docx:     (pandoc unavailable; skipped)")
    print(f"[one-go] summary:  {result['summary']}")
    for w in result.get("warnings", []):
        print(f"[one-go] warn:     {w}")
    return 0


def cmd_options(args: argparse.Namespace) -> int:
    """Deterministic read-only options-chain analyzer.

    Wraps ``scaffold/options_analyzer.run_cli`` directly — no LLM, no
    config YAML, no order placement. Output is Markdown + JSON under
    ``--output-dir``.
    """
    sys.path.insert(0, str(SCAFFOLD))
    import options_analyzer  # type: ignore[import-not-found]

    out_dir = Path(args.output_dir).expanduser().resolve()
    print(f"[one-go] options analyzer on {args.ticker} (expiration="
          f"{args.expiration})")
    try:
        strategies = options_analyzer.validate_strategies(args.strategy)
        result = options_analyzer.run_cli(
            args.ticker, out_dir,
            expiration=args.expiration,
            strategies=strategies,
            top_n=args.top_n,
            title=args.title,
            beginner=not getattr(args, "no_beginner", False),
        )
    except ValueError as exc:
        print(f"[one-go] {exc}", file=sys.stderr)
        return 2
    print(f"[one-go] markdown: {result['md_path']}")
    print(f"[one-go] json:     {result['json_path']}")
    print(f"[one-go] summary:  {result['summary']}")
    for w in result.get("warnings", []):
        print(f"[one-go] warn:     {w}")
    return 0


def cmd_csv(args: argparse.Namespace) -> int:
    """CSV auto-identifier subcommand.

    ``csv inspect --csv FILE`` prints the classifier output as JSON
    (with ``--json``) or as a human-readable summary.

    ``csv run --csv FILE --auto`` classifies the CSV and runs the
    recommended subcommand in-process (retirement-funds analyzer,
    portfolio-to-docx, multi run, etc.). When ``--auto`` is omitted,
    behaves like ``inspect`` (prints what it *would* run).

    The CSV is read once with a hard 5 MB cap; nothing is logged from
    the file contents beyond column names, symbol candidates, and
    exclusion reasons.
    """
    sys.path.insert(0, str(SCAFFOLD))
    import csv_classifier  # type: ignore[import-not-found]

    csv_path = Path(args.csv).expanduser().resolve()
    if not csv_path.exists():
        print(f"[one-go] csv file not found: {csv_path}", file=sys.stderr)
        return 2
    if csv_path.is_dir():
        print(f"[one-go] csv path is a directory: {csv_path}", file=sys.stderr)
        return 2
    try:
        size = csv_path.stat().st_size
    except OSError as exc:
        print(f"[one-go] cannot stat csv: {exc}", file=sys.stderr)
        return 2
    if size > csv_classifier.MAX_BYTES:
        mb = csv_classifier.MAX_BYTES // (1024 * 1024)
        print(f"[one-go] csv exceeds {mb} MB cap", file=sys.stderr)
        return 2
    payload = csv_path.read_bytes()
    result = csv_classifier.classify_csv(payload)

    if args.csv_command == "inspect":
        if getattr(args, "json", False):
            print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
        else:
            _print_classifier_human(result)
        return 0 if result.ok else 1

    # csv_command == "run"
    if getattr(args, "json", False):
        print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    else:
        _print_classifier_human(result)

    if not getattr(args, "auto", False):
        print("[one-go] --auto not set; nothing to run")
        return 0
    if not csv_classifier.is_safe_for_auto_route(result):
        print(
            "[one-go] classifier confidence too low to auto-run "
            f"(csv_type={result.csv_type}, "
            f"confidence={result.confidence:.2f}). Re-run with the "
            "specific subcommand if you want to proceed.",
            file=sys.stderr,
        )
        return 2

    recommended = result.recommended_mode
    print(f"[one-go] auto-routing to: {recommended}")
    if recommended == "retirement-funds":
        ns = argparse.Namespace(
            csv=str(csv_path),
            output_dir=getattr(args, "output_dir", str(SCAFFOLD / "runs")),
            no_docx=getattr(args, "no_docx", False),
            title=getattr(args, "title", None),
        )
        return cmd_retirement_funds(ns)
    if recommended == "portfolio":
        # Re-use cmd_portfolio with sensible defaults derived from the
        # current settings; users who want non-defaults should call
        # ``run_one_go.py portfolio --csv ... `` directly.
        saved = user_settings.load_settings()
        today = today_iso()
        ns = argparse.Namespace(
            csv=str(csv_path),
            output_docx=None,
            min_value=None,
            top_n=None,
            trade_date=user_settings.resolve_trade_date(saved, today),
            depth=saved.default_run_depth,
            provider=saved.default_provider,
            deep_model=saved.default_deep_model,
            quick_model=saved.default_quick_model,
            language=saved.language,
            language_guard=saved.language_guard_mode,
            output_dir=getattr(args, "output_dir", str(SCAFFOLD / "runs")),
            dry_run=getattr(args, "dry_run", False),
            default_trade_date=None,
        )
        return cmd_portfolio(ns)
    if recommended in ("multi", "single") and result.symbols:
        saved = user_settings.load_settings()
        today = today_iso()
        ns = argparse.Namespace(
            tickers=list(result.symbols),
            ticker=result.symbols[0] if recommended == "single" else None,
            trade_date=user_settings.resolve_trade_date(saved, today),
            depth=saved.default_run_depth,
            provider=saved.default_provider,
            deep_model=saved.default_deep_model,
            quick_model=saved.default_quick_model,
            language=saved.language,
            language_guard=saved.language_guard_mode,
            output_dir=getattr(args, "output_dir", str(SCAFFOLD / "runs")),
            dry_run=getattr(args, "dry_run", False),
            default_trade_date=None,
        )
        return cmd_multi(ns) if recommended == "multi" else cmd_single(ns)
    if recommended == "options" and result.symbols:
        ns = argparse.Namespace(
            ticker=result.symbols[0],
            expiration="nearest",
            strategy=None,
            output_dir=getattr(args, "output_dir", str(SCAFFOLD / "runs")),
            top_n=5,
            title=None,
            no_beginner=False,
        )
        return cmd_options(ns)
    print(
        f"[one-go] no auto-runner registered for recommended mode "
        f"{recommended!r}; re-run with the specific subcommand",
        file=sys.stderr,
    )
    return 2


def _print_classifier_human(result) -> None:
    """Concise multi-line summary of a ClassifierResult — no private values."""
    print(f"[one-go] csv_type:        {result.csv_type}")
    print(f"[one-go] confidence:      {result.confidence:.2f}")
    print(f"[one-go] recommended:     {result.recommended_mode}")
    print(f"[one-go] symbol_column:   {result.symbol_column}")
    print(f"[one-go] symbol_count:    {result.symbol_count}")
    print(f"[one-go] row_count:       {result.row_count}")
    if result.symbols:
        preview = ", ".join(result.symbols[:10])
        more = (
            f" (+{result.symbol_count - len(result.symbols[:10])} more)"
            if result.symbol_count > 10 else ""
        )
        print(f"[one-go] symbols:         {preview}{more}")
    if result.recognized_columns:
        print(f"[one-go] recognized:      {', '.join(result.recognized_columns)}")
    if result.missing_columns:
        print(f"[one-go] missing:         {', '.join(result.missing_columns)}")
    if result.excluded_rows:
        print(f"[one-go] excluded_rows:   {len(result.excluded_rows)}")
        for row in result.excluded_rows[:5]:
            print(f"[one-go]   - {row.get('reason', '')}")
    if result.notes:
        for note in result.notes:
            print(f"[one-go] note:           {note}")
    if result.error:
        print(f"[one-go] error:          {result.error}")


def cmd_models(args: argparse.Namespace) -> int:
    """Discover available models for a provider (or all of them).

    Reads keys from process env / repo ``.env`` via the keys-manager
    helpers; never echoes secret values. Output is plain text by
    default; ``--json`` emits the discovery payload verbatim.
    """
    sys.path.insert(0, str(SCAFFOLD))
    import model_discovery  # type: ignore[import-not-found]

    sub = getattr(args, "models_command", None)
    if sub == "list":
        provider = (getattr(args, "provider", None) or "").strip().lower()
        if provider in ("", "all"):
            data = model_discovery.list_all_models()
            if args.json:
                print(json.dumps(data, indent=2))
                return 0
            for prov in data["providers"]:
                row = data["results"].get(prov, {})
                if row.get("ok"):
                    names = [m["name"] for m in row.get("models") or []]
                    print(f"[models] {prov}: {len(names)} model(s)")
                    for n in names:
                        print(f"    {n}")
                elif row.get("implemented") is False:
                    print(f"[models] {prov}: not implemented")
                else:
                    err = row.get("error") or "unavailable"
                    print(f"[models] {prov}: {err}")
            any_ok = any(
                (data["results"].get(p) or {}).get("ok")
                for p in data["providers"]
            )
            return 0 if any_ok else 1
        data = model_discovery.list_models(provider)
        if args.json:
            print(json.dumps(data, indent=2))
            return 0 if data.get("ok") else 1
        if data.get("ok"):
            names = [m["name"] for m in data.get("models") or []]
            print(f"[models] {provider}: {len(names)} model(s)")
            for n in names:
                print(f"    {n}")
            return 0
        if data.get("implemented") is False:
            print(f"[models] {provider}: not implemented", file=sys.stderr)
            return 2
        err = data.get("error") or "unavailable"
        print(f"[models] {provider}: {err}", file=sys.stderr)
        return 1
    print(f"[models] unknown subcommand: {sub}", file=sys.stderr)
    return 2


def cmd_keys(args: argparse.Namespace) -> int:
    """API-key manager — set / unset / list / check.

    All operations target the repo-local ``.env`` (override with
    ``--env-file``); secrets never round-trip back to the terminal and
    never touch the YAML settings file.
    """
    sys.path.insert(0, str(SCAFFOLD))
    import keys_manager  # type: ignore[import-not-found]

    env_path = Path(args.env_file).resolve() if args.env_file else None
    sub = args.keys_command
    if sub == "set":
        return keys_manager.cli_set(args.provider, env_path=env_path)
    if sub == "unset":
        return keys_manager.cli_unset(args.provider, env_path=env_path)
    if sub == "list":
        return keys_manager.cli_list(
            env_path=env_path,
            show_redacted=getattr(args, "show_redacted", False),
            as_json=getattr(args, "json", False),
        )
    if sub == "check":
        return keys_manager.cli_check(
            env_path=env_path, as_json=getattr(args, "json", False),
        )
    if sub == "path":
        return keys_manager.cli_path(env_path=env_path)
    print(f"[keys] unknown subcommand: {sub}", file=sys.stderr)
    return 2


def cmd_preflight(args: argparse.Namespace) -> int:
    # Delegate to scaffold/preflight.py via its argv-style main() so
    # behaviour, exit codes, and JSON shape match the standalone CLI.
    sys.path.insert(0, str(SCAFFOLD))
    import preflight  # type: ignore[import-not-found]

    forwarded: list[str] = []
    if args.json:
        forwarded.append("--json")
    if args.no_color:
        forwarded.append("--no-color")
    if args.check_network:
        forwarded.append("--check-network")
    if args.smoke:
        forwarded.append("--smoke")
    if args.strict:
        forwarded.append("--strict")
    return preflight.main(forwarded)


def cmd_ui(args: argparse.Namespace) -> int:
    # Delegate to scaffold/web_app.py via its argv-style main() so the
    # bind/security checks live in one place.
    sys.path.insert(0, str(SCAFFOLD))
    import web_app  # type: ignore[import-not-found]

    forwarded = [
        "--host", args.host,
        "--port", str(args.port),
        "--default-trade-date", args.default_trade_date,
    ]
    return web_app.main(forwarded)


def cmd_reports(args: argparse.Namespace) -> int:
    """Report library — list / export / clean.

    All paths are resolved relative to ``--runs-dir`` (default
    ``scaffold/runs``); callers cannot reach outside it. Destructive
    actions require ``--yes``.
    """
    sys.path.insert(0, str(SCAFFOLD))
    import report_library as rl  # type: ignore[import-not-found]

    runs_dir = Path(args.runs_dir).resolve()
    uploads_dir = (
        Path(args.uploads_dir).resolve() if getattr(args, "uploads_dir", None)
        else SCAFFOLD / "uploads"
    )
    sub = args.reports_command

    if sub == "list":
        records = rl.discover_runs(runs_dir)
        if args.json:
            print(json.dumps([r.to_dict() for r in records], indent=2,
                             default=str))
            return 0
        if not records:
            print(f"[reports] no reports under {runs_dir}")
            return 0
        # Compact tabular print.
        header = (
            f"{'KEEP':<5}{'TICKER/FUND':<14}{'MODE':<10}{'DATE':<12}"
            f"{'SIGNAL':<8}{'CONF':<6}{'DUR':<8}{'PRIMARY'}"
        )
        print(header)
        print("-" * len(header))
        for r in records:
            label = (r.ticker or r.fund_name or "—")[:13]
            sig = (r.signal or "")[:7]
            conf = (f"{r.confidence:.0f}" if r.confidence is not None
                    else "")[:5]
            dur = (f"{r.duration_seconds:.0f}s" if r.duration_seconds
                   is not None else "")[:7]
            print(
                f"{'★' if r.kept else ' ':<5}{label:<14}"
                f"{(r.mode or '')[:9]:<10}{(r.trade_date or '')[:11]:<12}"
                f"{sig:<8}{conf:<6}{dur:<8}{r.primary_path or ''}"
            )
        return 0

    if sub == "export":
        records = rl.discover_runs(runs_dir)
        if args.kept_only:
            records = [r for r in records if r.kept]
        if args.runs:
            wanted = set(args.runs)
            records = [r for r in records if r.primary_path in wanted]
        if not records:
            print("[reports] nothing to export — no matching reports",
                  file=sys.stderr)
            return 1
        dest = Path(args.xlsx).expanduser()
        if not dest.suffix:
            dest = dest.with_suffix(".xlsx")
        if dest.suffix.lower() != ".xlsx":
            print("[reports] --xlsx must end in .xlsx", file=sys.stderr)
            return 2
        signal_rows = None
        backtest_blob = None
        if getattr(args, "with_signals", False):
            try:
                import signal_store as ss  # type: ignore[import-not-found]

                conn = ss.open_db(
                    Path(args.signal_db).expanduser().resolve()
                    if getattr(args, "signal_db", None) else ss.default_db_path()
                )
                try:
                    signal_rows = ss.list_signals(conn)
                finally:
                    conn.close()
            except Exception as exc:
                print(
                    f"[reports] could not read signal store: {exc!r}",
                    file=sys.stderr,
                )
        try:
            written = rl.export_xlsx(
                records, dest, runs_dir=runs_dir,
                signal_store=signal_rows, backtest=backtest_blob,
            )
        except RuntimeError as exc:
            print(f"[reports] {exc}", file=sys.stderr)
            return 3
        extra = (
            f"; +Signal Store ({len(signal_rows)} row(s))"
            if signal_rows else ""
        )
        print(
            f"[reports] wrote {written} ({len(records)} run(s), "
            f"sheets: Summary, Risks, Files, Runs{extra})"
        )
        return 0

    if sub == "keep":
        rl.mark_kept(runs_dir, args.runs, kept=True)
        print(f"[reports] marked {len(args.runs)} run(s) as kept")
        return 0

    if sub == "unkeep":
        rl.mark_kept(runs_dir, args.runs, kept=False)
        print(f"[reports] cleared 'kept' on {len(args.runs)} run(s)")
        return 0

    if sub == "delete":
        if not args.yes:
            print("[reports] refused — pass --yes to confirm",
                  file=sys.stderr)
            return 2
        result = rl.delete_runs(args.runs, runs_dir)
        print(
            f"[reports] deleted {len(result['deleted'])} file(s); "
            f"skipped {len(result['skipped_kept'])} kept; "
            f"{len(result['errors'])} error(s)"
        )
        return 0 if not result["errors"] else 1

    if sub == "clean":
        if not args.yes:
            print("[reports] refused — pass --yes to confirm",
                  file=sys.stderr)
            return 2
        summary = {"runs": {"deleted": [], "errors": []},
                   "uploads": {"deleted": [], "errors": []},
                   "logs": {"deleted": [], "errors": []}}
        if args.unkept or args.all:
            summary["runs"] = rl.clean_unkept(runs_dir)
        if args.uploads or args.all:
            summary["uploads"] = rl.clean_uploads(
                uploads_dir, older_than_days=args.older_than_days,
            )
        if args.logs or args.all:
            summary["logs"] = rl.clean_web_logs(
                runs_dir, older_than_days=args.older_than_days,
            )
        if not (args.unkept or args.uploads or args.logs or args.all):
            print("[reports] nothing to do — pass at least one of "
                  "--unkept / --uploads / --logs / --all", file=sys.stderr)
            return 2
        for label, payload in summary.items():
            print(
                f"[reports] {label}: {len(payload.get('deleted') or [])} "
                f"removed, {len(payload.get('errors') or [])} error(s)"
            )
        return 0

    print(f"[reports] unknown subcommand: {sub}", file=sys.stderr)
    return 2


def cmd_signals(args: argparse.Namespace) -> int:
    """Signal store + backtest CLI.

    Subcommands:
      list           — print recent signals (table or --json)
      import-reports — walk a runs dir, append every trade_plan / payload
      backtest       — compute forward returns at default horizons (1/5/20/60)
      export         — dump CSV / XLSX
    """
    sys.path.insert(0, str(SCAFFOLD))
    import signal_store as ss  # type: ignore[import-not-found]
    import signal_sync as sync_mod  # type: ignore[import-not-found]

    db_path = (
        Path(args.db).expanduser().resolve() if getattr(args, "db", None)
        else ss.default_db_path()
    )
    sub = args.signals_command

    # ``sync`` does its own DB open/close — handle it before opening the
    # shared connection below.
    if sub == "sync":
        runs_dir = (
            Path(args.runs_dir).expanduser().resolve()
            if getattr(args, "runs_dir", None) else SCAFFOLD / "runs"
        )
        exports_dir = (
            Path(args.exports_dir).expanduser().resolve()
            if getattr(args, "exports_dir", None) else None
        )
        # Settings drive defaults, but explicit CLI flags win.
        saved = user_settings.load_settings()
        opts = sync_mod.options_from_settings(saved)

        do_import = opts.auto_import_reports
        do_export = opts.auto_export_signals
        run_backtest = opts.auto_backtest_after_import
        if getattr(args, "no_import", False):
            do_import = False
        if getattr(args, "no_export", False):
            do_export = False
        if getattr(args, "no_backtest", False):
            run_backtest = False
        if getattr(args, "with_backtest", False):
            run_backtest = True

        benchmark = (
            None if getattr(args, "no_benchmark", False)
            else (getattr(args, "benchmark", None) or opts.benchmark)
        )
        horizons = (
            tuple(int(h) for h in args.horizons)
            if getattr(args, "horizons", None) else opts.horizons
        )
        try:
            tca_bps = float(getattr(args, "tca_bps", None) or opts.tca_bps)
        except (TypeError, ValueError):
            tca_bps = opts.tca_bps

        price_lookup = None
        bench_lookup = None
        if getattr(args, "prices_json", None):
            blob = json.loads(
                Path(args.prices_json).expanduser().read_text(encoding="utf-8")
            )

            def _lookup(t: str):
                return blob.get(t)
            price_lookup = _lookup
            bench_lookup = _lookup

        result = sync_mod.sync(
            runs_dir=runs_dir,
            exports_dir=exports_dir,
            db_path=db_path,
            do_import=do_import,
            do_export=do_export,
            run_backtest=run_backtest,
            benchmark=benchmark,
            horizons=horizons,
            tca_bps=tca_bps,
            price_lookup=price_lookup,
            benchmark_lookup=bench_lookup,
            replace=bool(getattr(args, "replace", False)),
        )
        if getattr(args, "json", False):
            print(json.dumps(result.to_dict(), indent=2, default=str))
        else:
            print(
                f"[signals] sync: imported={result.imported} "
                f"skipped={result.skipped_imports} "
                f"total={result.total_signals} "
                f"exports={len(result.written)} "
                f"protected={len(result.protected)} "
                f"errors={len(result.errors)}"
            )
            print(f"[signals] runs_dir   : {result.runs_dir}")
            print(f"[signals] exports_dir: {result.exports_dir}")
            print(f"[signals] db         : {result.db_path}")
            for w in result.written:
                print(f"[signals]   wrote {w}")
            for kept in result.protected:
                print(f"[signals]   kept (protected) {kept}")
            for err in result.errors:
                print(f"[signals]   ! {err}", file=sys.stderr)
            if result.backtest_ran:
                print(
                    f"[signals] backtest: signals_used="
                    f"{result.backtest_signals_used} "
                    f"missing_price={result.backtest_skipped_missing_price}"
                )
        return 0 if not result.errors else 0

    conn = ss.open_db(db_path)
    try:
        if sub == "list":
            recs = ss.list_signals(
                conn,
                ticker=getattr(args, "ticker", None),
                signal=getattr(args, "signal", None),
                since=getattr(args, "since", None),
                until=getattr(args, "until", None),
                limit=getattr(args, "limit", None),
            )
            if getattr(args, "json", False):
                print(json.dumps(
                    [r.to_dict() for r in recs], indent=2, default=str
                ))
                return 0
            if not recs:
                print(f"[signals] no signals in {db_path}")
                return 0
            header = (
                f"{'ID':<5}{'TICKER':<8}{'TRADE_DATE':<12}"
                f"{'SIGNAL':<10}{'CONF':<6}{'STATUS':<14}"
                f"{'PROVIDER':<10}{'REPORT'}"
            )
            print(header)
            print("-" * len(header))
            for r in recs:
                conf = (
                    f"{r.confidence:.0f}" if r.confidence is not None else ""
                )[:5]
                print(
                    f"{(str(r.id) if r.id else ''):<5}"
                    f"{(r.ticker or '')[:7]:<8}"
                    f"{(r.trade_date or '')[:11]:<12}"
                    f"{(r.signal or '')[:9]:<10}"
                    f"{conf:<6}"
                    f"{(r.final_status or '')[:13]:<14}"
                    f"{(r.provider or '')[:9]:<10}"
                    f"{r.report_primary_path or ''}"
                )
            print(f"\n[signals] {len(recs)} row(s) — db: {db_path}")
            return 0

        if sub == "import-reports":
            runs_dir = Path(args.runs_dir).expanduser().resolve()
            result = ss.import_reports(
                conn, runs_dir, replace=bool(args.replace),
            )
            print(
                f"[signals] scanned={result['scanned']} "
                f"imported={result['imported']} "
                f"skipped={result['skipped']} "
                f"no_signal={result['no_signal']} "
                f"db={db_path}"
            )
            return 0

        if sub == "backtest":
            recs = ss.list_signals(
                conn,
                ticker=getattr(args, "ticker", None),
                signal=getattr(args, "signal", None),
                since=getattr(args, "since", None),
                until=getattr(args, "until", None),
            )
            horizons = (
                [int(h) for h in args.horizons]
                if getattr(args, "horizons", None) else list(ss.DEFAULT_HORIZONS)
            )
            benchmark = (
                None if getattr(args, "no_benchmark", False)
                else (args.benchmark or ss.DEFAULT_BENCHMARK)
            )
            tca_bps = float(getattr(args, "tca_bps", 0.0) or 0.0)
            if getattr(args, "prices_json", None):
                prices_blob = json.loads(
                    Path(args.prices_json).expanduser().read_text(
                        encoding="utf-8"
                    )
                )

                def _lookup(t: str):
                    return prices_blob.get(t)
            else:
                _lookup = ss.yfinance_price_lookup()
            backtest = ss.compute_forward_returns(
                recs,
                _lookup,
                horizons=horizons,
                benchmark=benchmark,
                tca_bps_round_trip=tca_bps,
            )
            if getattr(args, "json", False):
                print(json.dumps(backtest, indent=2, default=str))
                return 0
            print(ss.render_summary_text(backtest))
            if getattr(args, "out_xlsx", None):
                dest = Path(args.out_xlsx).expanduser()
                if not dest.suffix:
                    dest = dest.with_suffix(".xlsx")
                ss.export_xlsx(recs, dest, backtest=backtest)
                print(f"[signals] wrote {dest}")
            return 0

        if sub == "export":
            recs = ss.list_signals(conn)
            if not recs:
                print("[signals] nothing to export — store is empty",
                      file=sys.stderr)
                return 1
            dest = Path(args.out).expanduser()
            ext = dest.suffix.lower()
            if ext == ".csv":
                ss.export_csv(recs, dest)
            elif ext in (".xlsx", ""):
                if not dest.suffix:
                    dest = dest.with_suffix(".xlsx")
                ss.export_xlsx(recs, dest)
            else:
                print(f"[signals] unsupported export extension: {ext}",
                      file=sys.stderr)
                return 2
            print(f"[signals] wrote {dest} ({len(recs)} row(s))")
            return 0

        print(f"[signals] unknown subcommand: {sub}", file=sys.stderr)
        return 2
    finally:
        conn.close()


def cmd_test(_: argparse.Namespace) -> int:
    target = [
        "tests/test_scaffold_custom_agents.py",
        "tests/test_scaffold_simulation_agent.py",
        "tests/test_scaffold_run_paths.py",
        "tests/test_scaffold_alpaca_quote.py",
        "tests/test_alpaca_integration.py",
        "tests/test_portfolio_to_docx.py",
        "tests/test_trading_decision.py",
        "tests/test_signal_store.py",
    ]
    cmd = [sys.executable, "-m", "pytest", *target, "-x", "--tb=short"]
    return _exec(cmd)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_one_go",
        description="One-command entry point for the TradingAgents scaffold.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("setup", help="Print macOS setup checklist.")

    p_quote = sub.add_parser("quote", help="Fetch live Alpaca quotes.")
    p_quote.add_argument("tickers", nargs="+", help="One or more tickers.")
    p_quote.add_argument("--mode", choices=("paper", "live"), default="live")

    p_single = sub.add_parser("single", help="Run agent graph on one ticker.")
    p_single.add_argument("ticker", help="Ticker symbol, e.g. NVDA.")
    _add_common_run_flags(p_single)

    p_multi = sub.add_parser("multi", help="Run agent graph on multiple tickers.")
    p_multi.add_argument("tickers", nargs="+", help="One or more tickers.")
    _add_common_run_flags(p_multi)

    p_port = sub.add_parser("portfolio", help="CSV → per-ticker reports → Word doc.")
    p_port.add_argument("--csv", required=True, help="Path to positions CSV.")
    p_port.add_argument("--output-docx", default=None,
                        help="Path to combined .docx (default: auto-named).")
    p_port.add_argument("--min-value", type=float, default=None,
                        help="Drop positions below this market value.")
    p_port.add_argument("--top-n", type=int, default=None,
                        help="Keep only the top-N positions by value.")
    _add_common_run_flags(p_port)

    p_ret = sub.add_parser("retirement",
                           help="Run a curated retirement-fund ticker list.")
    p_ret.add_argument(
        "--tickers", nargs="*", default=None,
        help="Override the preset. Default is the curated ETF basket "
             f"({default_retirement_preset()}); override globally with "
             "$TRADINGAGENTS_RETIREMENT_PRESET (whitespace- or "
             'comma-separated tickers, e.g. "FXAIX FSPSX FXNAX").',
    )
    _add_common_run_flags(p_ret)

    p_rf = sub.add_parser(
        "retirement-funds",
        help="Deterministic retirement-fund roster CSV analysis (no LLM).",
    )
    p_rf.add_argument("--csv", required=True,
                      help="Path to retirement_plan_funds.csv.")
    p_rf.add_argument("--output-dir", default=str(SCAFFOLD / "runs"),
                      help="Where to write Markdown / JSON / DOCX outputs.")
    p_rf.add_argument("--no-docx", action="store_true",
                      help="Skip the optional Word-doc render even if pandoc "
                           "is installed.")
    p_rf.add_argument("--title", default=None,
                      help="Override the Markdown report title.")

    p_opt = sub.add_parser(
        "options",
        help="Deterministic read-only options-chain analyzer (no LLM, no orders).",
    )
    p_opt.add_argument("ticker", help="Ticker symbol, e.g. NVDA.")
    p_opt.add_argument(
        "--expiration", default="nearest",
        help="'nearest' (default) or YYYY-MM-DD.",
    )
    p_opt.add_argument(
        "--strategy", default=None,
        help="Comma-separated subset of: chain_summary, expected_move, "
             "covered_call, cash_secured_put, unusual_activity. "
             "Default: all.",
    )
    p_opt.add_argument("--output-dir", default=str(SCAFFOLD / "runs"),
                       help="Where to write Markdown / JSON outputs.")
    p_opt.add_argument("--top-n", type=int, default=5,
                       help="Max candidates per strategy. Default: 5.")
    p_opt.add_argument("--title", default=None,
                       help="Override the Markdown report title.")
    p_opt.add_argument("--no-beginner", action="store_true",
                       help="Skip the beginner tutorial / checklist "
                            "content in the Markdown / JSON output. "
                            "Default is ON.")

    p_csv = sub.add_parser(
        "csv",
        help="CSV auto-identifier (inspect / run --auto).",
    )
    csv_sub = p_csv.add_subparsers(dest="csv_command", required=True)
    p_csv_insp = csv_sub.add_parser(
        "inspect",
        help="Classify a CSV (retirement / portfolio / ticker list / options) "
             "and print a summary. Read-only.",
    )
    p_csv_insp.add_argument("--csv", required=True, help="Path to CSV file.")
    p_csv_insp.add_argument("--json", action="store_true",
                            help="Emit the full classifier dict as JSON.")
    p_csv_run = csv_sub.add_parser(
        "run",
        help="Inspect a CSV and (with --auto) run the recommended subcommand.",
    )
    p_csv_run.add_argument("--csv", required=True, help="Path to CSV file.")
    p_csv_run.add_argument("--auto", action="store_true",
                           help="Auto-route to the recommended subcommand.")
    p_csv_run.add_argument("--json", action="store_true",
                           help="Print the classifier dict as JSON before running.")
    p_csv_run.add_argument("--output-dir", default=str(SCAFFOLD / "runs"),
                           help="Where to write outputs. Default: scaffold/runs.")
    p_csv_run.add_argument("--no-docx", action="store_true",
                           help="(retirement-funds) skip DOCX render.")
    p_csv_run.add_argument("--title", default=None,
                           help="(retirement-funds) override report title.")
    p_csv_run.add_argument("--dry-run", action="store_true",
                           help="(portfolio/multi/single) dry-run flag.")

    sub.add_parser("test", help="Run the scaffold unit tests (offline).")

    p_rep = sub.add_parser(
        "reports",
        help="Report library — list / export to Excel / clean / keep.",
    )
    p_rep.add_argument(
        "--runs-dir", default=str(SCAFFOLD / "runs"),
        help="Where to discover reports. Default: scaffold/runs.",
    )
    p_rep.add_argument(
        "--uploads-dir", default=str(SCAFFOLD / "uploads"),
        help="User-upload directory (used by `clean --uploads`). "
             "Default: scaffold/uploads.",
    )
    rep_sub = p_rep.add_subparsers(dest="reports_command", required=True)

    rl_list = rep_sub.add_parser(
        "list", help="List discovered runs newest-first.",
    )
    rl_list.add_argument("--json", action="store_true",
                         help="Emit JSON instead of a table.")

    rl_export = rep_sub.add_parser(
        "export",
        help="Combine reports into an Excel workbook with key insights.",
    )
    rl_export.add_argument("--xlsx", required=True,
                           help="Destination .xlsx path.")
    rl_export.add_argument("--kept-only", action="store_true",
                           help="Only export runs marked as kept.")
    rl_export.add_argument(
        "--runs", nargs="*", default=[],
        help="Optional: subset of run primary paths "
             "(as shown by `reports list`).",
    )
    rl_export.add_argument(
        "--with-signals", action="store_true",
        help="Append a 'Signal Store' sheet from the local signal store.",
    )
    rl_export.add_argument(
        "--signal-db", default=None,
        help="Override the signal-store DB path (default: "
             "$TRADINGAGENTS_SIGNAL_DB or scaffold/data/signals.db).",
    )

    rl_keep = rep_sub.add_parser("keep", help="Mark runs as kept (saved).")
    rl_keep.add_argument("runs", nargs="+",
                         help="Primary paths of runs to keep.")

    rl_unkeep = rep_sub.add_parser(
        "unkeep", help="Clear the 'kept' mark on runs.")
    rl_unkeep.add_argument("runs", nargs="+",
                           help="Primary paths of runs to unkeep.")

    rl_delete = rep_sub.add_parser(
        "delete",
        help="Delete the listed runs (refuses kept runs unless unkept first).",
    )
    rl_delete.add_argument("runs", nargs="+",
                           help="Primary paths of runs to delete.")
    rl_delete.add_argument("--yes", action="store_true",
                           help="Confirm destructive action.")

    rl_clean = rep_sub.add_parser(
        "clean",
        help="Bulk cleanup: unkept reports, uploads, web log files.",
    )
    rl_clean.add_argument("--unkept", action="store_true",
                          help="Delete every report not marked kept.")
    rl_clean.add_argument("--uploads", action="store_true",
                          help="Empty scaffold/uploads (preserves dotfiles).")
    rl_clean.add_argument("--logs", action="store_true",
                          help="Empty scaffold/runs/_web_logs.")
    rl_clean.add_argument("--all", action="store_true",
                          help="Equivalent to --unkept --uploads --logs.")
    rl_clean.add_argument("--older-than-days", type=int, default=0,
                          help="Restrict --uploads/--logs to files older "
                               "than N days. Default: 0 (no restriction).")
    rl_clean.add_argument("--yes", action="store_true",
                          help="Confirm destructive action.")

    p_ui = sub.add_parser(
        "ui",
        help="Launch the local browser UI (loopback only — no order placement).",
    )
    p_ui.add_argument("--host", default="127.0.0.1",
                      help="Host to bind. Must be a loopback address.")
    p_ui.add_argument("--port", type=int, default=8765,
                      help="Port to bind. Default: 8765.")
    p_ui.add_argument("--default-trade-date", default=None,
                      help="Pre-fill the trade-date field. "
                           "Default: today's local date.")

    p_models = sub.add_parser(
        "models",
        help="Discover available models for a provider (Ollama, OpenAI, "
             "Anthropic, Google, …). Read-only — uses .env keys, never "
             "echoes them.",
    )
    models_sub = p_models.add_subparsers(dest="models_command", required=True)
    p_models_list = models_sub.add_parser(
        "list", help="List models for a provider (or all of them).",
    )
    p_models_list.add_argument(
        "--provider", default="all",
        help="Provider name (ollama, openai, anthropic, google, deepseek, "
             "openrouter, xai). Default: all.",
    )
    p_models_list.add_argument(
        "--json", action="store_true",
        help="Emit the raw JSON discovery payload instead of a table.",
    )

    p_keys = sub.add_parser(
        "keys",
        help="Manage API keys in .env safely (set / unset / list / check).",
    )
    p_keys.add_argument(
        "--env-file", default=None,
        help="Path to the .env file. Default: <repo>/.env.",
    )
    keys_sub = p_keys.add_subparsers(dest="keys_command", required=True)

    p_keys_set = keys_sub.add_parser(
        "set", help="Prompt for a provider's keys and write them to .env.",
    )
    p_keys_set.add_argument(
        "provider",
        help="Provider name (e.g. alpaca, openai, anthropic). "
             "Run `keys list` to see all valid names.",
    )

    p_keys_unset = keys_sub.add_parser(
        "unset", help="Remove a provider's env vars from .env.",
    )
    p_keys_unset.add_argument("provider", help="Provider name.")

    p_keys_list = keys_sub.add_parser(
        "list", help="Show which providers have their keys configured.",
    )
    p_keys_list.add_argument(
        "--show-redacted", action="store_true",
        help="Display a redacted suffix (e.g. 'sk…1234') for set keys. "
             "Off by default — even partial display is opt-in.",
    )
    p_keys_list.add_argument(
        "--json", action="store_true",
        help="Emit JSON instead of a human-readable table.",
    )

    p_keys_check = keys_sub.add_parser(
        "check",
        help="Exit non-zero when no provider is fully configured.",
    )
    p_keys_check.add_argument(
        "--json", action="store_true",
        help="Emit JSON instead of a human-readable summary.",
    )

    keys_sub.add_parser(
        "path", help="Print the resolved .env file path and exit.",
    )

    p_sig = sub.add_parser(
        "signals",
        help="Signal store + backtest (list / import / backtest / export).",
    )
    p_sig.add_argument(
        "--db", default=None,
        help="Path to the SQLite signal-store DB. Default: "
             "$TRADINGAGENTS_SIGNAL_DB or scaffold/data/signals.db.",
    )
    sig_sub = p_sig.add_subparsers(dest="signals_command", required=True)

    sig_list = sig_sub.add_parser(
        "list", help="List signals (table or --json).",
    )
    sig_list.add_argument("--ticker", default=None)
    sig_list.add_argument("--signal", default=None,
                          help="Filter by signal label, e.g. BUY / HOLD.")
    sig_list.add_argument("--since", default=None,
                          help="Earliest trade_date (yyyy-mm-dd).")
    sig_list.add_argument("--until", default=None,
                          help="Latest trade_date (yyyy-mm-dd).")
    sig_list.add_argument("--limit", type=int, default=None)
    sig_list.add_argument("--json", action="store_true")

    sig_import = sig_sub.add_parser(
        "import-reports",
        help="Walk a runs dir for trade_plan / payload JSON and append "
             "every signal found.",
    )
    sig_import.add_argument(
        "--runs-dir", default=str(SCAFFOLD / "runs"),
        help="Where to discover reports. Default: scaffold/runs.",
    )
    sig_import.add_argument(
        "--replace", action="store_true",
        help="Update existing rows in place instead of skipping.",
    )

    sig_bt = sig_sub.add_parser(
        "backtest",
        help="Compute forward returns for stored signals at default "
             "horizons (1/5/20/60). Read-only — no order placement.",
    )
    sig_bt.add_argument("--ticker", default=None)
    sig_bt.add_argument("--signal", default=None)
    sig_bt.add_argument("--since", default=None)
    sig_bt.add_argument("--until", default=None)
    sig_bt.add_argument(
        "--horizons", nargs="*", default=None,
        help="Horizons in trading rows. Default: 1 5 20 60.",
    )
    sig_bt.add_argument(
        "--benchmark", default=None,
        help="Benchmark ticker for relative returns. Default: SPY.",
    )
    sig_bt.add_argument(
        "--no-benchmark", action="store_true",
        help="Skip benchmark-relative computation.",
    )
    sig_bt.add_argument(
        "--tca-bps", type=float, default=0.0,
        help="Round-trip transaction cost (bps) to subtract from "
             "every realized return. Default: 0.",
    )
    sig_bt.add_argument(
        "--prices-json", default=None,
        help="Optional path to a JSON file of {ticker: {date: close}}; "
             "used instead of yfinance when offline / for tests.",
    )
    sig_bt.add_argument("--json", action="store_true")
    sig_bt.add_argument(
        "--out-xlsx", default=None,
        help="Optional path to write the Signals + Backtest workbook.",
    )

    sig_export = sig_sub.add_parser(
        "export",
        help="Dump the signal store to CSV (.csv) or XLSX (.xlsx).",
    )
    sig_export.add_argument(
        "--out", required=True,
        help="Destination path (.csv or .xlsx).",
    )

    sig_sync = sig_sub.add_parser(
        "sync",
        help="One-shot import + export (+ optional backtest). "
             "Defaults are driven by saved settings; any flag overrides them.",
    )
    sig_sync.add_argument(
        "--runs-dir", default=None,
        help="Where to discover reports. Default: scaffold/runs.",
    )
    sig_sync.add_argument(
        "--exports-dir", default=None,
        help="Where to write signals.csv/xlsx and backtest_summary.*. "
             "Default: scaffold/runs/exports (or $TRADINGAGENTS_EXPORTS_DIR).",
    )
    sig_sync.add_argument(
        "--no-import", action="store_true",
        help="Skip the import-reports step (export-only sync).",
    )
    sig_sync.add_argument(
        "--no-export", action="store_true",
        help="Skip writing the standard exports.",
    )
    sig_sync.add_argument(
        "--with-backtest", action="store_true",
        help="Force the backtest pass on, regardless of saved settings.",
    )
    sig_sync.add_argument(
        "--no-backtest", action="store_true",
        help="Force the backtest pass off, regardless of saved settings.",
    )
    sig_sync.add_argument(
        "--benchmark", default=None,
        help="Benchmark ticker for relative returns. Default: SPY (from settings).",
    )
    sig_sync.add_argument(
        "--no-benchmark", action="store_true",
        help="Skip benchmark-relative computation.",
    )
    sig_sync.add_argument(
        "--horizons", nargs="*", default=None,
        help="Horizons in trading rows. Default: 1 5 20 60 (from settings).",
    )
    sig_sync.add_argument(
        "--tca-bps", type=float, default=None,
        help="Round-trip transaction cost in bps. Default: from settings.",
    )
    sig_sync.add_argument(
        "--prices-json", default=None,
        help="Optional path to a JSON file of {ticker: {date: close}}; "
             "used instead of yfinance when offline / for tests.",
    )
    sig_sync.add_argument(
        "--replace", action="store_true",
        help="Update existing signal rows in place instead of skipping.",
    )
    sig_sync.add_argument(
        "--json", action="store_true",
        help="Emit the SyncResult as JSON instead of a human summary.",
    )

    p_pre = sub.add_parser(
        "preflight",
        help="Pre-flight health check (deps, env, Ollama, yfinance, etc.).",
    )
    p_pre.add_argument("--json", action="store_true",
                       help="Emit JSON instead of the status board.")
    p_pre.add_argument("--no-color", action="store_true",
                       help="Disable ANSI colours.")
    p_pre.add_argument("--check-network", action="store_true",
                       help="Probe Ollama and yfinance over the network.")
    p_pre.add_argument("--smoke", action="store_true",
                       help="Run a one-go single --dry-run smoke test.")
    p_pre.add_argument("--strict", action="store_true",
                       help="Treat warnings as failures for exit code.")

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # Resolve the deferred defaults *now*, after argparse has run, so
    # ``--trade-date`` / ``--default-trade-date`` track today's local
    # date when the user did not pass an explicit value. Saved Settings
    # with mode=explicit can pre-fill the date instead of today.
    saved = user_settings.load_settings()
    today = today_iso()
    if getattr(args, "trade_date", "OMITTED") is None:
        args.trade_date = user_settings.resolve_trade_date(saved, today)
    if getattr(args, "default_trade_date", "OMITTED") is None:
        args.default_trade_date = user_settings.resolve_trade_date(saved, today)
    handlers = {
        "setup": cmd_setup,
        "quote": cmd_quote,
        "single": cmd_single,
        "multi": cmd_multi,
        "portfolio": cmd_portfolio,
        "retirement": cmd_retirement,
        "retirement-funds": cmd_retirement_funds,
        "options": cmd_options,
        "csv": cmd_csv,
        "test": cmd_test,
        "preflight": cmd_preflight,
        "ui": cmd_ui,
        "reports": cmd_reports,
        "keys": cmd_keys,
        "models": cmd_models,
        "signals": cmd_signals,
    }
    handler = handlers.get(args.command)
    if handler is None:
        print(f"[one-go] unknown command: {args.command}", file=sys.stderr)
        return 2
    return handler(args)


if __name__ == "__main__":
    sys.exit(main())
