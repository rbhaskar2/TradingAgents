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
) -> dict:
    """Synthesize a YAML config dict from CLI flags."""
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
            "core_stock_apis": "alpaca,yfinance" if use_alpaca_data else "yfinance",
            "technical_indicators": "yfinance",
            "fundamental_data": "yfinance",
            "news_data": "yfinance",
        },
        "checkpoint_enabled": False,
        "output_language": language,
        "language_guard": {"mode": language_guard_mode},
        "custom_agents": {"enabled": custom_roles},
    }
    if trading_decision:
        cfg["trading_decision"] = trading_decision
    if backend_url:
        cfg["llm"]["backend_url"] = backend_url
    if use_alpaca_data:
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
    ):
        v = getattr(args, flag, None)
        if v is not None:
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
    )
    return _run_with_yaml(cfg, args.dry_run)


def cmd_multi(args: argparse.Namespace) -> int:
    tickers = [t.strip().upper() for t in args.tickers if t.strip()]
    if not tickers:
        print("[one-go] No tickers provided.", file=sys.stderr)
        return 2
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
    )
    return _run_with_yaml(cfg, args.dry_run)


def cmd_portfolio(args: argparse.Namespace) -> int:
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


def cmd_test(_: argparse.Namespace) -> int:
    target = [
        "tests/test_scaffold_custom_agents.py",
        "tests/test_scaffold_simulation_agent.py",
        "tests/test_scaffold_run_paths.py",
        "tests/test_scaffold_alpaca_quote.py",
        "tests/test_alpaca_integration.py",
        "tests/test_portfolio_to_docx.py",
        "tests/test_trading_decision.py",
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

    sub.add_parser("test", help="Run the scaffold unit tests (offline).")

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
        "test": cmd_test,
        "preflight": cmd_preflight,
        "ui": cmd_ui,
    }
    handler = handlers.get(args.command)
    if handler is None:
        print(f"[one-go] unknown command: {args.command}", file=sys.stderr)
        return 2
    return handler(args)


if __name__ == "__main__":
    sys.exit(main())
