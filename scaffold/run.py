"""Runnable scaffold around the TradingAgents library.

This is a thin wrapper that:
  1. Loads a YAML config (see scaffold/configs/default.yaml).
  2. Merges it onto the library's DEFAULT_CONFIG.
  3. Instantiates TradingAgentsGraph.
  4. Runs `.propagate(ticker, trade_date)` for each requested ticker.
  5. Persists a JSON summary per run under scaffold/runs/.

It is intentionally a *wrapper*: all agent logic lives in the upstream
`tradingagents` package. The scaffold only handles config loading and IO.

Education / research only — not financial advice.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.dataflows.alpaca import (
    AlpacaAuthError,
    AlpacaClient,
    AlpacaConfigError,
    alpaca_data_source_manifest,
    format_account_snapshot,
    load_alpaca_settings,
)
from tradingagents.graph.trading_graph import TradingAgentsGraph

# Local module — post-processing custom roles (options/macro/valuation).
# Imported by relative path so `python scaffold/run.py` works from any cwd.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from custom_agents import (  # noqa: E402  (import-after-sys.path tweak)
    CUSTOM_ROLE_REGISTRY,
    run_custom_agents,
)
from language_guard import (  # noqa: E402
    GuardConfig,
    apply_guard,
)
from report_cleaner import clean_report  # noqa: E402
from trading_decision import (  # noqa: E402
    DecisionConfig,
    build_trade_plan,
    render_markdown_card,
    write_trade_plan,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class RunSpec:
    tickers: list[str]
    trade_date: str
    selected_analysts: list[str]
    debug: bool
    output_dir: Path
    # Post-processing roles run after the LangGraph completes. Empty list
    # means "stay on the four built-in analysts only" — backward-compatible.
    custom_agents: list[str]
    # Optional per-role provider mapping (e.g. {"insider_trading": "finnhub"}).
    # Recorded on the run output so users can audit which source was used.
    custom_agents_providers: dict[str, Any]
    # Simulation-only knobs (horizons, MC path count, vol source, ...).
    # Empty dict → fall back to SIMULATION_DEFAULTS in custom_agents.py.
    simulation_config: dict[str, Any]
    # Trading-decision layer toggle + thresholds. None = use defaults.
    trading_decision_enabled: bool
    trading_decision_config: DecisionConfig
    # English-only language guard configuration. Defaults to ``warn`` mode
    # so non-English output is flagged but never silently corrupts a run.
    language_guard: GuardConfig
    # Report-cleaning post-processing. When True, strips internal/debug
    # sections, de-duplicates repeated headings, repairs broken Markdown
    # tables, and injects a Decision Summary card at the top of the
    # report. The raw, unprocessed Markdown is preserved as a sidecar
    # ``*.raw.md`` file for debugging.
    report_cleaning: bool


def _build_config(yaml_cfg: dict[str, Any]) -> tuple[dict[str, Any], RunSpec]:
    """Merge YAML overrides onto the library's DEFAULT_CONFIG.

    The YAML is grouped (run/llm/debate/...) for human readability; the
    library expects a flat dict, so we flatten while merging.
    """
    cfg = DEFAULT_CONFIG.copy()

    llm = yaml_cfg.get("llm", {})
    if "provider" in llm:
        cfg["llm_provider"] = llm["provider"]
    if "deep_think_model" in llm:
        cfg["deep_think_llm"] = llm["deep_think_model"]
    if "quick_think_model" in llm:
        cfg["quick_think_llm"] = llm["quick_think_model"]
    for key in ("openai_reasoning_effort", "anthropic_effort", "google_thinking_level"):
        if key in llm:
            cfg[key] = llm[key]
    if "backend_url" in llm:
        cfg["backend_url"] = llm["backend_url"]

    debate = yaml_cfg.get("debate", {})
    if "max_debate_rounds" in debate:
        cfg["max_debate_rounds"] = debate["max_debate_rounds"]
    if "max_risk_discuss_rounds" in debate:
        cfg["max_risk_discuss_rounds"] = debate["max_risk_discuss_rounds"]

    if "data_vendors" in yaml_cfg:
        cfg["data_vendors"] = {**cfg.get("data_vendors", {}), **yaml_cfg["data_vendors"]}
    if "checkpoint_enabled" in yaml_cfg:
        cfg["checkpoint_enabled"] = yaml_cfg["checkpoint_enabled"]
    if "output_language" in yaml_cfg:
        cfg["output_language"] = yaml_cfg["output_language"]
    if "alpaca" in yaml_cfg:
        cfg["alpaca"] = {**cfg.get("alpaca", {}), **(yaml_cfg["alpaca"] or {})}

    run = yaml_cfg.get("run", {})
    output_dir = Path(run.get("output_dir", "scaffold/runs"))
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir
    custom_block = yaml_cfg.get("custom_agents", {}) or {}
    custom_enabled_raw = custom_block.get("enabled", []) or []
    # Filter to known roles; warn (don't fail) on unknowns so a typo
    # doesn't kill an otherwise-valid run.
    custom_enabled: list[str] = []
    for role in custom_enabled_raw:
        if role in CUSTOM_ROLE_REGISTRY:
            custom_enabled.append(role)
        else:
            sys.stderr.write(
                f"[scaffold] unknown custom_agents.enabled entry: {role!r} — "
                f"known roles: {sorted(CUSTOM_ROLE_REGISTRY)}\n"
            )
    custom_providers = custom_block.get("providers", {}) or {}
    if not isinstance(custom_providers, dict):
        sys.stderr.write(
            "[scaffold] custom_agents.providers must be a mapping; ignoring.\n"
        )
        custom_providers = {}

    sim_block = custom_block.get("simulation") or {}
    if not isinstance(sim_block, dict):
        sys.stderr.write(
            f"[scaffold] custom_agents.simulation must be a mapping; "
            f"got {type(sim_block).__name__}. Ignoring.\n"
        )
        sim_block = {}

    td_block = yaml_cfg.get("trading_decision") or {}
    if not isinstance(td_block, dict):
        sys.stderr.write(
            f"[scaffold] trading_decision must be a mapping; "
            f"got {type(td_block).__name__}. Ignoring.\n"
        )
        td_block = {}
    td_enabled = bool(td_block.get("enabled", True))
    td_cfg = DecisionConfig.from_yaml_block(td_block)

    lang_block = yaml_cfg.get("language_guard") or {}
    if not isinstance(lang_block, dict):
        sys.stderr.write(
            f"[scaffold] language_guard must be a mapping; "
            f"got {type(lang_block).__name__}. Ignoring.\n"
        )
        lang_block = {}
    # Default the Ollama URL of the guard to whatever the user already
    # configured for the LLM backend, so translation hits the same server
    # the rest of the run is using.
    if "ollama_url" not in lang_block and cfg.get("backend_url"):
        lang_block["ollama_url"] = cfg["backend_url"]
    if "ollama_model" not in lang_block:
        from _defaults import default_ollama_model  # noqa: WPS433
        lang_block["ollama_model"] = (
            cfg.get("quick_think_llm")
            or cfg.get("deep_think_llm")
            or default_ollama_model()
        )
    lang_guard_cfg = GuardConfig.from_env_and_yaml(lang_block)

    # Report cleaner toggle. Default ON — the cleaner is conservative
    # and only adds value (Decision Summary card, dedupe, internal
    # section removal). Users can set ``report_cleaning: false`` in
    # their YAML or pass ``--raw-report`` on the CLI to disable it.
    report_cleaning_enabled = bool(yaml_cfg.get("report_cleaning", True))

    from datetime import date as _date
    spec = RunSpec(
        tickers=list(run.get("tickers", ["NVDA"])),
        trade_date=str(run.get("trade_date") or _date.today().isoformat()),
        selected_analysts=list(
            run.get("selected_analysts", ["market", "social", "news", "fundamentals"])
        ),
        debug=bool(run.get("debug", True)),
        output_dir=output_dir,
        custom_agents=custom_enabled,
        custom_agents_providers=custom_providers,
        simulation_config=dict(sim_block),
        trading_decision_enabled=td_enabled,
        trading_decision_config=td_cfg,
        language_guard=lang_guard_cfg,
        report_cleaning=report_cleaning_enabled,
    )
    return cfg, spec


def _build_custom_llm(cfg: dict[str, Any]) -> Any:
    """Build a langchain-style chat client for post-processing roles.

    Mirrors what `TradingAgentsGraph.__init__` does for the quick-think
    model, so custom roles use the same provider/model/keys the user
    already configured. Cheaper of the two configured models is used —
    these reports are short and don't need deep-think depth.
    """
    from tradingagents.llm_clients import create_llm_client  # lazy: avoid

    # Mirror the per-provider thinking/reasoning kwargs the upstream
    # graph applies, so behaviour is consistent between graph and
    # post-processing roles.
    kwargs: dict[str, Any] = {}
    provider = cfg.get("llm_provider", "").lower()
    if provider == "google" and cfg.get("google_thinking_level"):
        kwargs["thinking_level"] = cfg["google_thinking_level"]
    elif provider == "openai" and cfg.get("openai_reasoning_effort"):
        kwargs["reasoning_effort"] = cfg["openai_reasoning_effort"]
    elif provider == "anthropic" and cfg.get("anthropic_effort"):
        kwargs["effort"] = cfg["anthropic_effort"]

    client = create_llm_client(
        provider=cfg["llm_provider"],
        model=cfg.get("quick_think_llm") or cfg["deep_think_llm"],
        base_url=cfg.get("backend_url"),
        **kwargs,
    )
    return client.get_llm()


def _check_provider_key(provider: str) -> None:
    """Fail fast with a clear message if the chosen provider has no API key.

    Ollama is the one exception — it talks to a local server, no key needed.
    """
    key_for_provider = {
        "openai": "OPENAI_API_KEY",
        "google": "GOOGLE_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "xai": "XAI_API_KEY",
        "deepseek": "DEEPSEEK_API_KEY",
        "dashscope": "DASHSCOPE_API_KEY",
        "zhipu": "ZHIPU_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
        "azure": "AZURE_OPENAI_API_KEY",
    }
    env_var = key_for_provider.get(provider)
    if env_var and not os.environ.get(env_var):
        sys.stderr.write(
            f"[scaffold] {env_var} is not set. Either export it, add it to "
            f".env, or change `llm.provider` in your config.\n"
        )
        sys.exit(2)


def _display_path(path: Path) -> str:
    """Return a path string suitable for log output.

    Prefers ``relative_to(REPO_ROOT)`` so logs stay short for the common
    case where ``output_dir`` lives inside the checkout. Falls back to
    the absolute path when the output directory has been pointed
    elsewhere (e.g. ``/tmp/tradingagents_portfolio_runs`` on macOS, an
    external drive, a CI artifact dir) — earlier versions crashed with
    ``ValueError: ... is not in the subpath of ...`` on the first
    ticker that landed there, tanking the rest of the batch.
    """
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _summarize_decision(decision: Any) -> dict[str, Any]:
    """The library returns either a string verdict or a structured object;
    normalize it so the JSON summary is stable across versions."""
    if isinstance(decision, str):
        return {"format": "text", "decision": decision}
    if hasattr(decision, "model_dump"):
        return {"format": "pydantic", "decision": decision.model_dump()}
    if hasattr(decision, "__dict__"):
        return {"format": "object", "decision": vars(decision)}
    return {"format": "raw", "decision": repr(decision)}


def _to_jsonable(obj: Any, _depth: int = 0) -> Any:
    """Best-effort conversion of arbitrary objects into JSON-friendly types.

    Handles LangChain message objects, pydantic models, dataclasses, and
    deeply nested dict/list structures. Falls back to repr() so the dump
    never blows up on a stray non-serializable value.
    """
    if _depth > 12:
        return repr(obj)
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if hasattr(obj, "model_dump"):
        try:
            return _to_jsonable(obj.model_dump(), _depth + 1)
        except Exception:
            pass
    if hasattr(obj, "to_dict"):
        try:
            return _to_jsonable(obj.to_dict(), _depth + 1)
        except Exception:
            pass
    # LangChain BaseMessage instances expose .content and .type
    if hasattr(obj, "content") and hasattr(obj, "type"):
        try:
            return {
                "type": getattr(obj, "type", None),
                "name": getattr(obj, "name", None),
                "content": _to_jsonable(getattr(obj, "content", None), _depth + 1),
            }
        except Exception:
            pass
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_jsonable(v, _depth + 1) for v in obj]
    if hasattr(obj, "__dict__"):
        try:
            d = vars(obj)
            if d:
                return _to_jsonable(d, _depth + 1)
        except Exception:
            pass
    return repr(obj)


# Keys in the LangGraph final_state that hold human-readable agent reports.
_REPORT_KEYS = (
    "market_report",
    "sentiment_report",
    "news_report",
    "fundamentals_report",
    "investment_plan",
    "trader_investment_plan",
    "final_trade_decision",
)


def _extract_reports(final_state: Any) -> dict[str, Any]:
    """Pull the rich text reports + debate states out of final_state.

    Returns an empty dict if final_state isn't a mapping (defensive — some
    graph variants may return a different shape).
    """
    if not isinstance(final_state, dict):
        return {}

    reports: dict[str, Any] = {}
    for key in _REPORT_KEYS:
        if key in final_state and final_state[key]:
            reports[key] = final_state[key]

    for debate_key in ("investment_debate_state", "risk_debate_state"):
        if debate_key in final_state and final_state[debate_key]:
            reports[debate_key] = _to_jsonable(final_state[debate_key])

    if "messages" in final_state:
        reports["messages"] = _to_jsonable(final_state["messages"])

    return reports


def _maybe_alpaca_snapshot(cfg: dict[str, Any]) -> dict[str, Any] | None:
    """Pull an Alpaca account snapshot if config asks for one.

    Returns None if Alpaca is disabled or the account-snapshot toggle is
    off. Otherwise returns a dict with at least a ``manifest`` and
    optionally ``snapshot_md`` / ``account_snapshot`` / ``positions`` /
    ``error``. Errors never abort the run — they are surfaced in the
    output instead, which matches the rest of the scaffold's
    "be loud, never crash" approach.
    """
    try:
        settings = load_alpaca_settings(cfg)
    except AlpacaConfigError as exc:
        print(f"[scaffold] alpaca config error: {exc}", file=sys.stderr)
        return None
    if not settings.enabled:
        return None
    used_for: list[str] = []
    if settings.use_for_market_data:
        used_for.append("market_data")
    if settings.use_for_account_snapshot:
        used_for.append("account_snapshot")
    manifest = alpaca_data_source_manifest(settings, used_for=used_for)
    block: dict[str, Any] = {"manifest": manifest}

    if not settings.use_for_account_snapshot:
        return block

    if not settings.has_credentials:
        block["error"] = (
            "Alpaca credentials missing. Set ALPACA_API_KEY / "
            "ALPACA_SECRET_KEY (or APCA_API_KEY_ID / APCA_API_SECRET_KEY)."
        )
        print(f"[scaffold] {block['error']}", file=sys.stderr)
        return block

    try:
        client = AlpacaClient(settings)
        summary = client.verify_connection()
        positions = client.get_positions()
    except AlpacaAuthError as exc:
        block["error"] = str(exc)
        print(f"[scaffold] alpaca auth failed: {exc}", file=sys.stderr)
        return block
    except Exception as exc:  # noqa: BLE001 — never let snapshot failure tank the run
        block["error"] = repr(exc)
        print(
            f"[scaffold] alpaca snapshot failed: {exc!r}", file=sys.stderr
        )
        return block

    block["account_snapshot"] = summary
    block["positions"] = positions
    block["snapshot_md"] = format_account_snapshot(summary, positions)
    return block


def _render_simulation_table(sim: dict[str, Any]) -> list[str]:
    """Format the simulation's structured payload as a Markdown table.

    Returns a list of lines (no trailing blank); the caller decides how
    to splice them in. Returns an empty list if the structured payload
    has no usable horizon data so the section stays clean.
    """
    horizons = sim.get("horizons") or {}
    rows: list[tuple[str, dict[str, Any]]] = []
    for name, block in horizons.items():
        if isinstance(block, dict) and block.get("data_available"):
            rows.append((name, block))
    if not rows:
        return []
    out: list[str] = []
    inputs = sim.get("inputs") or {}
    last_price = inputs.get("last_price")
    annual_vol = inputs.get("annual_vol")
    vol_source = inputs.get("vol_source")
    method = sim.get("method", "?")
    out.append(
        f"_Method:_ `{method}` · _Last price:_ `{last_price}` · "
        f"_Annual vol:_ `{annual_vol}` · _Vol source:_ `{vol_source}`"
    )
    out.append("")
    out.append(
        "| Horizon | Days | Bear (p10) | Base (p50) | Bull (p90) | "
        "p5 | p25 | p50 | p75 | p95 |"
    )
    out.append(
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    for name, block in rows:
        sc = block.get("scenarios", {}) or {}
        pc = block.get("percentiles", {}) or {}
        days = block.get("trading_days", "?")
        out.append(
            f"| `{name}` | {days} | {sc.get('bear')} | {sc.get('base')} | "
            f"{sc.get('bull')} | {pc.get('p5')} | {pc.get('p25')} | "
            f"{pc.get('p50')} | {pc.get('p75')} | {pc.get('p95')} |"
        )
    caveats = sim.get("caveats") or []
    if caveats:
        out.append("")
        out.append("**Caveats:**")
        for c in caveats:
            out.append(f"- {c}")
    factors = sim.get("factor_impacts") or {}
    if factors:
        out.append("")
        out.append("**Factor inputs available to the simulation:**")
        for fname, fblock in factors.items():
            if not isinstance(fblock, dict):
                continue
            avail = "✓" if fblock.get("available") else "✗"
            out.append(
                f"- {avail} `{fname}` — {fblock.get('source', 'n/a')}: "
                f"{fblock.get('note', '')}"
            )
    return out


def _render_markdown(
    ticker: str,
    trade_date: str,
    cfg: dict[str, Any],
    selected_analysts: list[str],
    reports: dict[str, Any],
    decision_summary: dict[str, Any],
) -> str:
    """Render a Markdown report from the extracted final_state contents."""
    lines: list[str] = []
    lines.append(f"# TradingAgents report — {ticker} @ {trade_date}")
    lines.append("")
    lines.append(
        "> Education / research only. Not financial advice. Do not trade on this."
    )
    lines.append("")
    lines.append("## Run metadata")
    lines.append("")
    lines.append(f"- Provider: `{cfg.get('llm_provider')}`")
    lines.append(f"- Deep think model: `{cfg.get('deep_think_llm')}`")
    lines.append(f"- Quick think model: `{cfg.get('quick_think_llm')}`")
    lines.append(f"- Analysts: {', '.join(selected_analysts) or '(none)'}")
    custom_titles = [
        title
        for _role, (rk, title) in CUSTOM_ROLE_REGISTRY.items()
        if rk in reports and isinstance(reports[rk], str) and reports[rk].strip()
    ]
    if custom_titles:
        lines.append(f"- Custom roles: {', '.join(custom_titles)}")
    lines.append("")
    lines.append("## Decision (processed signal)")
    lines.append("")
    decision_value = decision_summary.get("decision")
    if isinstance(decision_value, str):
        lines.append(decision_value.strip() or "_(empty)_")
    else:
        lines.append("```json")
        lines.append(json.dumps(decision_value, indent=2, default=str))
        lines.append("```")
    lines.append("")

    section_titles = {
        # Render the trade-plan card up top so a reader sees the
        # actionable summary before scrolling through analyst prose.
        "trading_decision_card": None,  # special-cased below: card is its own H2
        "market_report": "Market analyst report",
        "sentiment_report": "Social sentiment report",
        "news_report": "News report",
        "fundamentals_report": "Fundamentals report",
    }
    # Custom-agent sections sit between the four built-in analyst
    # sections and the bull/bear debate so they read in topic order.
    for _role, (rk, rt) in CUSTOM_ROLE_REGISTRY.items():
        section_titles[rk] = rt
    section_titles.update({
        "investment_plan": "Research manager — investment plan",
        "trader_investment_plan": "Trader — investment plan",
        "final_trade_decision": "Risk judge — final trade decision",
        "alpaca_account_snapshot": "Alpaca account snapshot (read-only)",
    })
    for key, title in section_titles.items():
        if key in reports and isinstance(reports[key], str) and reports[key].strip():
            if title is None:
                # Card already includes its own ``## Trade Plan — ...`` header.
                lines.append(reports[key].strip())
                lines.append("")
                continue
            lines.append(f"## {title}")
            lines.append("")
            lines.append(reports[key].strip())
            lines.append("")
            # Right after the simulation narrative, also emit the
            # structured per-horizon table when we have one. Keeps the
            # numbers easy to scan even if the LLM prose drifts.
            if key == "simulation_report":
                sim_data = reports.get("simulation_data")
                if isinstance(sim_data, dict):
                    lines.extend(_render_simulation_table(sim_data))
                    lines.append("")

    debates = [
        ("investment_debate_state", "Bull/Bear debate"),
        ("risk_debate_state", "Risk team debate"),
    ]
    for key, title in debates:
        debate = reports.get(key)
        if isinstance(debate, dict) and any(debate.values()):
            lines.append(f"## {title}")
            lines.append("")
            for sub_key, sub_val in debate.items():
                if not sub_val:
                    continue
                if isinstance(sub_val, str) and sub_val.strip():
                    lines.append(f"### {sub_key}")
                    lines.append("")
                    lines.append(sub_val.strip())
                    lines.append("")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def run(
    config_path: Path,
    dry_run: bool = False,
    raw_report: bool = False,
) -> int:
    load_dotenv(REPO_ROOT / ".env")
    with open(config_path) as f:
        yaml_cfg = yaml.safe_load(f) or {}

    cfg, spec = _build_config(yaml_cfg)
    # CLI ``--raw-report`` overrides the YAML toggle so users can
    # quickly produce an un-processed report for debugging.
    if raw_report:
        spec.report_cleaning = False

    if dry_run:
        # Validate config and import only — useful for CI.
        print(json.dumps(
            {
                "provider": cfg["llm_provider"],
                "deep_think_llm": cfg["deep_think_llm"],
                "quick_think_llm": cfg["quick_think_llm"],
                "tickers": spec.tickers,
                "trade_date": spec.trade_date,
                "selected_analysts": spec.selected_analysts,
                "custom_agents": spec.custom_agents,
                "custom_agents_providers": spec.custom_agents_providers,
                "simulation_config": spec.simulation_config,
                "data_vendors": cfg["data_vendors"],
                "trading_decision": {
                    "enabled": spec.trading_decision_enabled,
                    "config": spec.trading_decision_config.as_dict(),
                },
                "language_guard": {
                    "mode": spec.language_guard.mode,
                    "ollama_model": spec.language_guard.ollama_model,
                    "ollama_url": spec.language_guard.ollama_url,
                },
            },
            indent=2,
        ))
        return 0

    _check_provider_key(cfg["llm_provider"])
    spec.output_dir.mkdir(parents=True, exist_ok=True)

    graph = TradingAgentsGraph(
        selected_analysts=spec.selected_analysts,
        debug=spec.debug,
        config=cfg,
    )

    rc = 0
    for ticker in spec.tickers:
        print(f"\n[scaffold] === {ticker} @ {spec.trade_date} ===")
        try:
            final_state, decision = graph.propagate(ticker, spec.trade_date)
        except Exception as exc:  # noqa: BLE001 — top-level CLI surface
            print(f"[scaffold] {ticker} failed: {exc}", file=sys.stderr)
            rc = 1
            continue

        stamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        out_json = spec.output_dir / f"{ticker}_{spec.trade_date}_{stamp}.json"
        out_md = spec.output_dir / f"{ticker}_{spec.trade_date}_{stamp}.md"

        decision_summary = _summarize_decision(decision)
        reports = _extract_reports(final_state)

        alpaca_block = _maybe_alpaca_snapshot(cfg)
        if alpaca_block:
            if alpaca_block.get("snapshot_md"):
                reports["alpaca_account_snapshot"] = alpaca_block["snapshot_md"]

        custom_results: list[Any] = []
        if spec.custom_agents:
            try:
                custom_llm = _build_custom_llm(cfg)
                custom_results = run_custom_agents(
                    enabled_roles=spec.custom_agents,
                    ticker=ticker,
                    trade_date=spec.trade_date,
                    llm=custom_llm,
                    base_reports=reports,
                    providers_cfg=spec.custom_agents_providers,
                    simulation_config=spec.simulation_config,
                )
                for res in custom_results:
                    reports[res.report_key] = res.text
                    # Surface the simulation's structured payload as a
                    # sidecar so downstream tools can consume the
                    # numbers without re-parsing the Markdown.
                    if res.role == "simulation" and res.structured is not None:
                        reports["simulation_data"] = res.structured
            except Exception as exc:  # noqa: BLE001
                # Never let a custom-agent failure tank the primary run.
                print(
                    f"[scaffold] custom agents failed for {ticker}: {exc!r}",
                    file=sys.stderr,
                )

        # --- Trading Decision Layer (read-only research planner) ---
        trade_plan: dict[str, Any] | None = None
        if spec.trading_decision_enabled:
            try:
                sim_payload = next(
                    (r.structured for r in custom_results
                     if r.role == "simulation" and r.structured is not None),
                    None,
                )
                trade_plan = build_trade_plan(
                    ticker=ticker,
                    trade_date=spec.trade_date,
                    reports=reports,
                    decision=decision_summary.get("decision"),
                    final_state=final_state,
                    simulation=sim_payload,
                    alpaca=(alpaca_block.get("manifest") if alpaca_block else None),
                    config=spec.trading_decision_config,
                )
                # Embed the compact card into the Markdown report.
                reports["trading_decision_card"] = render_markdown_card(trade_plan)
                # Write a sidecar JSON so downstream tools can parse it.
                td_json = (
                    spec.output_dir
                    / f"{ticker}_{spec.trade_date}_{stamp}_trade_plan.json"
                )
                write_trade_plan(trade_plan, td_json)
                print(f"[scaffold] wrote {_display_path(td_json)}")
            except Exception as exc:  # noqa: BLE001 — never tank a real run
                print(
                    f"[scaffold] trading_decision failed for {ticker}: {exc!r}",
                    file=sys.stderr,
                )

        payload = {
            "ticker": ticker,
            "trade_date": spec.trade_date,
            "provider": cfg["llm_provider"],
            "deep_think_llm": cfg["deep_think_llm"],
            "quick_think_llm": cfg["quick_think_llm"],
            "selected_analysts": spec.selected_analysts,
            "custom_agents": [
                {
                    "role": r.role,
                    "report_key": r.report_key,
                    "data_available": r.data_available,
                    "provider": r.provider,
                }
                for r in custom_results
            ],
            **decision_summary,
            "reports": reports,
            "final_state": _to_jsonable(final_state),
        }
        # Pull the simulation's structured payload up to a top-level
        # `simulation` key for easy downstream consumption (jq, dashboards).
        sim_result = next(
            (r for r in custom_results if r.role == "simulation"), None
        )
        if sim_result is not None and sim_result.structured is not None:
            payload["simulation"] = sim_result.structured
        if alpaca_block:
            payload["alpaca"] = alpaca_block.get("manifest", {})
            if "account_snapshot" in alpaca_block:
                payload["alpaca"]["account_snapshot"] = alpaca_block["account_snapshot"]
            if "positions" in alpaca_block:
                payload["alpaca"]["positions"] = alpaca_block["positions"]
            if "error" in alpaca_block:
                payload["alpaca"]["error"] = alpaca_block["error"]
        if trade_plan is not None:
            payload["trading_decision"] = trade_plan

        # Run the English-only language guard over the full payload
        # before writing anything to disk. ``warn`` is the default and
        # only appends a clearly-labelled warning block when CJK text is
        # found; ``translate`` calls Ollama; ``fail`` aborts the run.
        try:
            payload, guard_diag = apply_guard(
                payload, spec.language_guard, label=f"{ticker}.payload"
            )
        except Exception as exc:  # noqa: BLE001 — guard must be defensive
            print(
                f"[scaffold] language_guard failed for {ticker}: {exc!r}",
                file=sys.stderr,
            )
            guard_diag = []
            if spec.language_guard.mode == "fail":
                rc = 1
                continue
        if guard_diag:
            payload["language_guard"] = {
                "mode": spec.language_guard.mode,
                "sections": guard_diag,
            }
            # Reflect any sanitization back into ``reports`` so the
            # Markdown rendering picks up translated/flagged text.
            if isinstance(payload.get("reports"), dict):
                reports = payload["reports"]

        with open(out_json, "w") as f:
            json.dump(payload, f, indent=2, default=str)
        print(f"[scaffold] wrote {_display_path(out_json)}")

        # Emit a human-readable Markdown report when we have any text.
        if reports:
            md = _render_markdown(
                ticker=ticker,
                trade_date=spec.trade_date,
                cfg=cfg,
                selected_analysts=spec.selected_analysts,
                reports=reports,
                decision_summary=decision_summary,
            )
            if spec.report_cleaning:
                # Preserve the raw rendering as a sidecar so debugging
                # is still possible without re-running the agents.
                raw_md_path = (
                    spec.output_dir
                    / f"{ticker}_{spec.trade_date}_{stamp}.raw.md"
                )
                try:
                    with open(raw_md_path, "w") as f:
                        f.write(md)
                    print(f"[scaffold] wrote {_display_path(raw_md_path)}")
                except OSError as exc:
                    print(
                        f"[scaffold] could not write raw report sidecar: {exc!r}",
                        file=sys.stderr,
                    )
                try:
                    cleaned = clean_report(
                        md,
                        ticker=ticker,
                        trade_date=spec.trade_date,
                        decision=decision_summary.get("decision"),
                        sections={
                            k: v for k, v in reports.items()
                            if isinstance(v, str)
                        },
                        trade_plan=trade_plan,
                    )
                    md = cleaned.markdown
                    if cleaned.diagnostics:
                        for diag in cleaned.diagnostics:
                            print(f"[scaffold] report_cleaner: {diag}")
                except Exception as exc:  # noqa: BLE001 — never tank a run
                    print(
                        f"[scaffold] report_cleaner failed for {ticker}: {exc!r}",
                        file=sys.stderr,
                    )
            with open(out_md, "w") as f:
                f.write(md)
            print(f"[scaffold] wrote {_display_path(out_md)}")
        else:
            print(
                "[scaffold] no rich reports found in final_state; "
                "skipped Markdown report",
                file=sys.stderr,
            )

    # End-of-run auto-sync: import any new trade-plan / payload JSONs
    # into the signal store and refresh standard exports under
    # ``scaffold/runs/exports``. Settings drive whether each step runs;
    # any failure is logged and never tanks the analyst run that just
    # completed.
    try:
        from signal_sync import auto_sync_after_run as _auto_sync  # noqa: E402

        _auto_sync(spec.output_dir)
    except Exception as exc:  # noqa: BLE001 — sync is best-effort
        print(f"[scaffold] signal auto-sync failed: {exc!r}", file=sys.stderr)

    return rc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config",
        default=str(REPO_ROOT / "scaffold" / "configs" / "default.yaml"),
        help="Path to a YAML config (see scaffold/configs/default.yaml).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and library imports, then exit without calling any LLM.",
    )
    parser.add_argument(
        "--raw-report",
        action="store_true",
        help=(
            "Disable the report cleaner. The Markdown report is written "
            "exactly as the upstream renderer produced it (no Decision "
            "Summary card, no dedupe, internal sections kept). Equivalent "
            "to setting ``report_cleaning: false`` in YAML."
        ),
    )
    args = parser.parse_args()
    return run(Path(args.config), dry_run=args.dry_run, raw_report=args.raw_report)


if __name__ == "__main__":
    raise SystemExit(main())
