"""Automate ticker selection from a Fidelity-like positions CSV and bundle the
resulting per-ticker reports into a single Word document.

Pipeline:

  1. Read a positions CSV (Fidelity / generic broker export).
  2. Filter and normalize symbols:
     - Skip cash/money-market placeholders (FCASH, SPAXX, FDRXX, ...).
     - Skip CUSIP-like plan IDs (9-character alphanumerics with at least
       one digit — e.g. employer plan rows).
     - Normalize ``BRKB`` -> ``BRK-B`` (broker style -> yfinance style).
     - Normalize ``ETH/USD`` -> ``ETH-USD`` (crypto pair).
     - Honour optional ``--include`` / ``--exclude`` lists.
     - Honour optional ``--min-value`` / ``--top-n`` filters.
  3. Generate a per-ticker YAML config from a base/template config.
  4. Run ``scaffold/run.py`` once per ticker, isolating failures so a
     bad symbol never aborts the batch.
  5. Combine the resulting Markdown reports into a single Word ``.docx``
     using ``pandoc`` if available; otherwise emit a clear error and
     (optionally) a combined Markdown file as a fallback artifact.

Education / research only. No order placement; the upstream framework
is read-only by design and this script never invokes any trading API.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD_DIR = REPO_ROOT / "scaffold"
DEFAULT_BASE_CONFIG = SCAFFOLD_DIR / "configs" / "default.yaml"
DEFAULT_OUTPUT_DIR = SCAFFOLD_DIR / "runs"

# Common cash / money-market sweep tickers that should never reach the
# graph. Extend as you see new ones in your broker exports.
CASH_PLACEHOLDERS: frozenset[str] = frozenset({
    "FCASH", "SPAXX", "FDRXX", "FZFXX", "FDIC", "CASH", "FZDXX", "FGRXX",
    "FNSXX", "FSIXX", "VMFXX", "VMSXX", "SWVXX", "TFCXX", "MMDA",
    "PENDING ACTIVITY", "CORE", "MMF", "CORE**",
})

# Symbols a typical positions CSV puts in the "symbol" column for a row
# that is *not* an instrument (account header, pending activity, etc.).
NON_INSTRUMENT_LITERALS: frozenset[str] = frozenset({
    "", "--", "N/A", "NA", "NONE", "PENDING", "PENDING ACTIVITY",
})

# Heuristic: 9 alphanumeric characters, with at least one digit, no
# punctuation. Matches typical 401(k) plan / mutual fund CUSIPs that
# show up in employer-plan rows. Real exchange tickers are <=5 letters
# with optional ``.`` or ``-`` suffix.
_CUSIP_LIKE = re.compile(r"^(?=.*\d)[A-Z0-9]{9}$")
_TICKER_OK = re.compile(r"^[A-Z][A-Z0-9]{0,4}([.\-][A-Z0-9]{1,3})?$")

# Specific normalizations we know users hit on Fidelity / generic
# broker exports. Keep this map small — broader normalization belongs
# in upstream library code.
SPECIAL_NORMALIZATIONS: dict[str, str] = {
    "BRKB": "BRK-B",
    "BRKA": "BRK-A",
    "BFB": "BF-B",
    "BFA": "BF-A",
    "RDSA": "SHEL",
    "RDSB": "SHEL",
}


@dataclass
class TickerDecision:
    raw: str
    normalized: str | None
    included: bool
    reason: str
    current_value: float | None = None
    pct_of_account: float | None = None


@dataclass
class PortfolioPlan:
    decisions: list[TickerDecision] = field(default_factory=list)

    @property
    def included(self) -> list[TickerDecision]:
        return [d for d in self.decisions if d.included]

    @property
    def excluded(self) -> list[TickerDecision]:
        return [d for d in self.decisions if not d.included]


# ---------------------------------------------------------------------------
# CSV parsing + ticker normalization
# ---------------------------------------------------------------------------

_SYMBOL_HEADERS = ("symbol", "ticker", "security id", "security symbol")
_VALUE_HEADERS = ("current value", "market value", "value", "total value")
_PCT_HEADERS = ("percent of account", "% of account", "pct of account",
                "weight", "allocation %")


def _pick_header(fieldnames: Iterable[str], candidates: Iterable[str]) -> str | None:
    """Return the first column header (case-insensitive) that matches one
    of ``candidates``. Returns None if no match.
    """
    lowered = {(name or "").strip().lower(): name for name in fieldnames}
    for cand in candidates:
        if cand in lowered:
            return lowered[cand]
    return None


def _parse_money(raw: str | None) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text in {"--", "n/a", "N/A"}:
        return None
    # Strip currency symbols, thousands separators, parens-as-negative.
    negative = text.startswith("(") and text.endswith(")")
    cleaned = re.sub(r"[\s,$£€¥()+]", "", text)
    if cleaned in {"", "-"}:
        return None
    try:
        value = float(cleaned)
    except ValueError:
        return None
    return -value if negative else value


def _parse_percent(raw: str | None) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip().rstrip("%")
    if not text or text in {"--", "n/a", "N/A"}:
        return None
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return None


def normalize_ticker(raw: str) -> tuple[str | None, str]:
    """Normalize a broker symbol into a yfinance-style ticker.

    Returns ``(normalized_or_None, reason)``. When normalization fails
    we still return the reason so the plan output can explain the skip.
    """
    if raw is None:
        return None, "missing"
    candidate = str(raw).strip()
    if not candidate:
        return None, "empty"
    upper = candidate.upper()
    if upper in NON_INSTRUMENT_LITERALS:
        return None, "non-instrument row"
    # Crypto pair normalization (ETH/USD -> ETH-USD).
    if "/" in upper:
        parts = upper.split("/")
        if len(parts) == 2 and all(parts):
            upper = f"{parts[0]}-{parts[1]}"
    # Special-case mappings.
    if upper in SPECIAL_NORMALIZATIONS:
        upper = SPECIAL_NORMALIZATIONS[upper]
    if upper in CASH_PLACEHOLDERS:
        return None, f"cash/money-market placeholder ({upper})"
    if _CUSIP_LIKE.match(upper):
        return None, f"CUSIP-like plan id ({upper})"
    if not _TICKER_OK.match(upper):
        return None, f"unrecognized symbol format ({upper})"
    return upper, "ok"


def parse_positions_csv(
    csv_path: Path,
    *,
    include: set[str] | None = None,
    exclude: set[str] | None = None,
    min_value: float | None = None,
    min_pct: float | None = None,
    top_n: int | None = None,
) -> PortfolioPlan:
    """Parse a positions CSV and return the include/exclude plan."""
    if not csv_path.exists():
        raise FileNotFoundError(f"positions CSV not found: {csv_path}")

    plan = PortfolioPlan()
    include_norm = {t.upper() for t in include} if include else None
    exclude_norm = {t.upper() for t in exclude} if exclude else set()

    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        # Some Fidelity exports prepend a blank line + section header.
        # Skip leading lines until we find one that looks like a header.
        sample_lines: list[str] = []
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            stripped = line.strip()
            if not stripped:
                continue
            lowered = stripped.lower()
            if any(h in lowered for h in _SYMBOL_HEADERS):
                f.seek(pos)
                break
            sample_lines.append(line)
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(
                f"could not find a header row with a 'symbol' column in {csv_path}"
            )
        sym_col = _pick_header(reader.fieldnames, _SYMBOL_HEADERS)
        val_col = _pick_header(reader.fieldnames, _VALUE_HEADERS)
        pct_col = _pick_header(reader.fieldnames, _PCT_HEADERS)
        if sym_col is None:
            raise ValueError(
                f"no symbol-like column found in {csv_path}; "
                f"expected one of {_SYMBOL_HEADERS}"
            )

        for row in reader:
            raw = row.get(sym_col, "")
            current_value = _parse_money(row.get(val_col)) if val_col else None
            pct = _parse_percent(row.get(pct_col)) if pct_col else None
            normalized, reason = normalize_ticker(raw)
            decision = TickerDecision(
                raw=str(raw or "").strip(),
                normalized=normalized,
                included=False,
                reason=reason,
                current_value=current_value,
                pct_of_account=pct,
            )
            if normalized is None:
                plan.decisions.append(decision)
                continue
            if exclude_norm and normalized in exclude_norm:
                decision.reason = "excluded by --exclude"
                plan.decisions.append(decision)
                continue
            if include_norm and normalized not in include_norm:
                decision.reason = "not in --include list"
                plan.decisions.append(decision)
                continue
            if min_value is not None and (current_value or 0) < min_value:
                decision.reason = (
                    f"current value {current_value!r} below --min-value {min_value}"
                )
                plan.decisions.append(decision)
                continue
            if min_pct is not None and (pct or 0) < min_pct:
                decision.reason = (
                    f"pct {pct!r} below --min-pct {min_pct}"
                )
                plan.decisions.append(decision)
                continue
            decision.included = True
            decision.reason = "ok"
            plan.decisions.append(decision)

    # Deduplicate while preserving order: e.g. multiple lots of AAPL.
    seen: set[str] = set()
    deduped: list[TickerDecision] = []
    for d in plan.decisions:
        if d.included:
            assert d.normalized is not None
            if d.normalized in seen:
                d.included = False
                d.reason = "duplicate row (already included)"
            else:
                seen.add(d.normalized)
        deduped.append(d)
    plan.decisions = deduped

    if top_n is not None and top_n > 0:
        # Keep the top_n highest current_value (or pct as fallback).
        keep_sorted = sorted(
            plan.included,
            key=lambda d: (
                d.current_value if d.current_value is not None
                else (d.pct_of_account or 0.0)
            ),
            reverse=True,
        )
        keep_ids = {id(d) for d in keep_sorted[:top_n]}
        for d in plan.decisions:
            if d.included and id(d) not in keep_ids:
                d.included = False
                d.reason = f"dropped: outside --top-n {top_n}"

    return plan


# ---------------------------------------------------------------------------
# Plan output
# ---------------------------------------------------------------------------

def write_plan(plan: PortfolioPlan, txt_path: Path, csv_path: Path) -> None:
    txt_lines = ["TradingAgents portfolio batch — ticker plan", ""]
    txt_lines.append(
        f"Included ({len(plan.included)}):"
    )
    for d in plan.included:
        txt_lines.append(
            f"  + {d.normalized}  (raw={d.raw!r}, value={d.current_value}, "
            f"pct={d.pct_of_account})"
        )
    txt_lines.append("")
    txt_lines.append(f"Excluded ({len(plan.excluded)}):")
    for d in plan.excluded:
        txt_lines.append(
            f"  - {d.raw!r}  -> {d.reason}"
        )
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    txt_path.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "raw_symbol", "normalized", "included", "reason",
            "current_value", "pct_of_account",
        ])
        for d in plan.decisions:
            writer.writerow([
                d.raw,
                d.normalized or "",
                "yes" if d.included else "no",
                d.reason,
                "" if d.current_value is None else d.current_value,
                "" if d.pct_of_account is None else d.pct_of_account,
            ])


# ---------------------------------------------------------------------------
# Per-ticker config + run.py invocation
# ---------------------------------------------------------------------------

def render_ticker_config(
    base_config: dict[str, Any],
    ticker: str,
    trade_date: str,
    output_dir: Path,
) -> dict[str, Any]:
    """Return a deep-copied config dict with run.tickers set to [ticker]."""
    import copy

    cfg = copy.deepcopy(base_config) if base_config else {}
    run_block = cfg.setdefault("run", {})
    run_block["tickers"] = [ticker]
    run_block["trade_date"] = trade_date
    # Use absolute path so run.py writes where we expect regardless of cwd.
    run_block["output_dir"] = str(output_dir)
    return cfg


def build_run_command(config_path: Path, *, python: str | None = None) -> list[str]:
    """Build the argv list for ``scaffold/run.py --config <path>``.

    Factored out so tests can assert on exactly what would be executed.
    """
    py = python or sys.executable or "python"
    return [py, str(SCAFFOLD_DIR / "run.py"), "--config", str(config_path)]


def run_one_ticker(
    config_path: Path,
    *,
    dry_run: bool = False,
    extra_env: dict[str, str] | None = None,
) -> int:
    """Invoke ``scaffold/run.py`` for one config. Returns the process rc.

    Failures are caught by the caller — we propagate the rc but never
    raise, so a single bad ticker can't tank the batch.
    """
    cmd = build_run_command(config_path)
    if dry_run:
        cmd.append("--dry-run")
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    print(f"[portfolio] $ {' '.join(cmd)}", flush=True)
    try:
        result = subprocess.run(cmd, env=env, check=False)
        return result.returncode
    except FileNotFoundError as exc:
        print(f"[portfolio] failed to invoke run.py: {exc}", file=sys.stderr)
        return 127


# ---------------------------------------------------------------------------
# Combining Markdown reports into a Word document
# ---------------------------------------------------------------------------

def find_latest_report_for_ticker(runs_dir: Path, ticker: str) -> Path | None:
    """Return the most recent ``<ticker>_*.md`` under ``runs_dir``, or None."""
    if not runs_dir.exists():
        return None
    candidates = sorted(
        runs_dir.glob(f"{ticker}_*.md"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def assemble_combined_markdown(
    tickers: list[str],
    runs_dir: Path,
    *,
    title: str = "TradingAgents portfolio report",
    include_missing_note: bool = True,
) -> tuple[str, list[str]]:
    """Concatenate per-ticker Markdown into a single document.

    Returns ``(markdown_text, missing_tickers)``. ``missing_tickers`` is
    the subset of ``tickers`` whose latest report could not be found.
    """
    out: list[str] = [f"# {title}", ""]
    out.append(
        "> Education / research only. Not financial advice. "
        "Generated by `scaffold/portfolio_to_docx.py`."
    )
    out.append("")
    out.append(
        f"Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%SZ')}"
    )
    out.append("")
    missing: list[str] = []
    for ticker in tickers:
        report = find_latest_report_for_ticker(runs_dir, ticker)
        if report is None:
            missing.append(ticker)
            if include_missing_note:
                out.append(f"## {ticker}")
                out.append("")
                out.append("_Report not found. The per-ticker run may have failed._")
                out.append("")
            continue
        # Demote per-report H1 to H2 so the combined doc has a single
        # top-level heading. Pandoc handles this fine but the visual
        # hierarchy is cleaner if we do it ourselves.
        text = report.read_text(encoding="utf-8")
        demoted_lines: list[str] = []
        seen_h1 = False
        for line in text.splitlines():
            if not seen_h1 and line.startswith("# "):
                demoted_lines.append("## " + line[2:])
                seen_h1 = True
            elif line.startswith("#"):
                # Demote every other heading by one level.
                demoted_lines.append("#" + line)
            else:
                demoted_lines.append(line)
        out.extend(demoted_lines)
        out.append("")
        out.append("---")
        out.append("")
    return "\n".join(out).rstrip() + "\n", missing


class PandocMissingError(RuntimeError):
    pass


def build_pandoc_command(
    md_path: Path, docx_path: Path, *, pandoc_bin: str = "pandoc"
) -> list[str]:
    """Return the argv list for converting ``md_path`` to ``docx_path``.

    Factored out so tests can assert on the exact command used.
    """
    return [pandoc_bin, "-f", "markdown", "-t", "docx",
            str(md_path), "-o", str(docx_path)]


def render_docx(
    combined_md: str,
    docx_path: Path,
    *,
    fallback_md_path: Path | None = None,
    pandoc_bin: str | None = None,
) -> Path:
    """Render ``combined_md`` to a Word document via pandoc.

    On failure: if ``fallback_md_path`` is provided, write the combined
    Markdown there and raise ``PandocMissingError`` with a clear,
    actionable message. The caller decides whether to abort.
    """
    binary = pandoc_bin or shutil.which("pandoc")
    if not binary:
        msg = (
            "pandoc not found on PATH. Install it and retry:\n"
            "  macOS:    brew install pandoc\n"
            "  Debian:   sudo apt-get install pandoc\n"
            "  Windows:  choco install pandoc\n"
            "Or rerun with --skip-run after generating reports to use the\n"
            "combined-Markdown fallback file."
        )
        if fallback_md_path is not None:
            fallback_md_path.parent.mkdir(parents=True, exist_ok=True)
            fallback_md_path.write_text(combined_md, encoding="utf-8")
            msg += f"\nFallback combined Markdown written to: {fallback_md_path}"
        raise PandocMissingError(msg)
    docx_path.parent.mkdir(parents=True, exist_ok=True)
    # Apply the language guard before pandoc consumes the combined
    # Markdown so any Chinese fragment from upstream agents is either
    # translated or clearly flagged in the resulting Word document.
    try:
        import sys as _sys
        from pathlib import Path as _Path
        _sys.path.insert(0, str(_Path(__file__).resolve().parent))
        from language_guard import GuardConfig, apply_guard

        guard_cfg = GuardConfig.from_env_and_yaml({})
        combined_md, _ = apply_guard(combined_md, guard_cfg, label=docx_path.name)
    except Exception:
        pass
    # Write the combined Markdown to a sibling temp file so pandoc can
    # read it. Using a real file (not stdin) makes the failure mode
    # easy to debug and lets the user inspect the source after the fact.
    md_tmp = docx_path.with_suffix(".combined.md")
    md_tmp.write_text(combined_md, encoding="utf-8")
    cmd = build_pandoc_command(md_tmp, docx_path, pandoc_bin=binary)
    print(f"[portfolio] $ {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        if fallback_md_path is not None:
            fallback_md_path.parent.mkdir(parents=True, exist_ok=True)
            fallback_md_path.write_text(combined_md, encoding="utf-8")
        raise RuntimeError(
            f"pandoc failed (rc={result.returncode}):\n"
            f"stdout: {result.stdout}\nstderr: {result.stderr}"
        )
    return docx_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_csv_arg(value: str | None) -> set[str] | None:
    if not value:
        return None
    return {tok.strip().upper() for tok in value.split(",") if tok.strip()}


def _load_base_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"base config not found: {path}")
    with open(path) as f:
        return yaml.safe_load(f) or {}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--csv", required=False,
        help="Path to a Fidelity-like positions CSV. Required unless "
             "--skip-run is passed and tickers can be discovered from "
             "existing reports via --include.",
    )
    parser.add_argument(
        "--base-config", "--config-template",
        default=str(DEFAULT_BASE_CONFIG),
        help="YAML config used as the template; per-ticker configs are "
             "rendered with run.tickers overridden. Default: "
             f"{DEFAULT_BASE_CONFIG.relative_to(REPO_ROOT)}",
    )
    parser.add_argument(
        "--trade-date",
        default=None,
        help="Override run.trade_date in the per-ticker config "
             "(YYYY-MM-DD). Defaults to the value in --base-config.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for per-ticker JSON/Markdown reports + the "
             "final docx. Default: scaffold/runs",
    )
    parser.add_argument(
        "--output-docx",
        default=None,
        help="Path to the combined .docx. Default: "
             "<output-dir>/portfolio_<UTCSTAMP>.docx",
    )
    parser.add_argument(
        "--min-value", type=float, default=None,
        help="Drop positions whose Current Value < this (in account currency).",
    )
    parser.add_argument(
        "--min-pct", type=float, default=None,
        help="Drop positions whose Percent of Account < this.",
    )
    parser.add_argument(
        "--top-n", type=int, default=None,
        help="After all other filters, keep only the top N by current value.",
    )
    parser.add_argument(
        "--include", default=None,
        help="Comma-separated list of tickers to keep (overrides CSV-only).",
    )
    parser.add_argument(
        "--exclude", default=None,
        help="Comma-separated list of tickers to skip.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Generate plan + per-ticker configs, but only run "
             "`scaffold/run.py --dry-run` (no LLM calls), and skip docx.",
    )
    parser.add_argument(
        "--skip-run", action="store_true",
        help="Skip invoking scaffold/run.py; only compile existing "
             "Markdown reports under --output-dir into the docx.",
    )
    parser.add_argument(
        "--no-docx", action="store_true",
        help="Skip the docx step entirely (useful in CI / pandoc-less envs).",
    )
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    base_cfg_path = Path(args.base_config).expanduser().resolve()
    base_cfg = _load_base_config(base_cfg_path)

    from datetime import date as _date
    trade_date = args.trade_date or str(
        (base_cfg.get("run") or {}).get("trade_date")
        or _date.today().isoformat()
    )

    include = _parse_csv_arg(args.include)
    exclude = _parse_csv_arg(args.exclude)

    if args.csv:
        plan = parse_positions_csv(
            Path(args.csv).expanduser().resolve(),
            include=include,
            exclude=exclude,
            min_value=args.min_value,
            min_pct=args.min_pct,
            top_n=args.top_n,
        )
    else:
        if not include:
            parser.error(
                "--csv is required (or pass --include with explicit tickers)"
            )
        # Synthesize a plan from --include only.
        plan = PortfolioPlan(decisions=[
            TickerDecision(raw=t, normalized=t.upper(), included=True, reason="ok")
            for t in include
        ])

    stamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    plan_txt = output_dir / f"portfolio_plan_{stamp}.txt"
    plan_csv = output_dir / f"portfolio_plan_{stamp}.csv"
    write_plan(plan, plan_txt, plan_csv)
    print(f"[portfolio] wrote plan: {plan_txt}")
    print(f"[portfolio] wrote plan: {plan_csv}")
    print(
        f"[portfolio] {len(plan.included)} included / "
        f"{len(plan.excluded)} excluded"
    )

    tickers = [d.normalized for d in plan.included if d.normalized]
    if not tickers:
        print("[portfolio] no tickers to analyze. Exiting.", file=sys.stderr)
        return 1

    failures: list[tuple[str, int]] = []
    if not args.skip_run:
        configs_dir = output_dir / "configs"
        configs_dir.mkdir(parents=True, exist_ok=True)
        for ticker in tickers:
            cfg = render_ticker_config(base_cfg, ticker, trade_date, output_dir)
            cfg_path = configs_dir / f"{ticker}_{stamp}.yaml"
            with open(cfg_path, "w") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)
            rc = run_one_ticker(cfg_path, dry_run=args.dry_run)
            if rc != 0:
                failures.append((ticker, rc))
                print(
                    f"[portfolio] {ticker} run.py exited with rc={rc} — "
                    "continuing batch.",
                    file=sys.stderr,
                )
    else:
        print("[portfolio] --skip-run: not invoking run.py.")

    if args.dry_run or args.no_docx:
        if failures:
            print(f"[portfolio] {len(failures)} ticker run(s) failed: {failures}",
                  file=sys.stderr)
        return 1 if failures else 0

    docx_path = (
        Path(args.output_docx).expanduser().resolve()
        if args.output_docx
        else output_dir / f"portfolio_{stamp}.docx"
    )
    fallback_md = docx_path.with_suffix(".md")
    combined_md, missing = assemble_combined_markdown(tickers, output_dir)
    try:
        render_docx(combined_md, docx_path, fallback_md_path=fallback_md)
        print(f"[portfolio] wrote {docx_path}")
    except PandocMissingError as exc:
        print(f"[portfolio] {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"[portfolio] docx render failed: {exc}", file=sys.stderr)
        return 3
    if missing:
        print(
            f"[portfolio] note: {len(missing)} ticker(s) had no report "
            f"and were rendered as placeholders: {missing}",
            file=sys.stderr,
        )
    if failures:
        print(
            f"[portfolio] {len(failures)} ticker run(s) failed: {failures}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
