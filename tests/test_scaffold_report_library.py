"""Unit tests for ``scaffold/report_library.py``.

Covers:
  * Run discovery + grouping (agent / options / retirement_funds).
  * JSON metadata extraction (signal, confidence, trade status, models).
  * Runtime calculation from explicit timestamps and from filename + mtime.
  * Keep / delete / clean — kept files are protected from deletion.
  * Path-traversal rejection.
  * Bulk cleanup of uploads + web logs.
  * Excel export (sheets and core columns).
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = REPO_ROOT / "scaffold"
sys.path.insert(0, str(SCAFFOLD))

import report_library as rl  # noqa: E402


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------


def _write(p: Path, body: str | bytes) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(body, bytes):
        p.write_bytes(body)
    else:
        p.write_text(body, encoding="utf-8")
    return p


@pytest.fixture
def runs_dir(tmp_path: Path) -> Path:
    """Three logical runs:

      * NVDA agent run with full JSON + MD + raw + trade plan.
      * Options run.
      * Retirement-fund analyzer run.
    """
    runs = tmp_path / "runs"
    runs.mkdir()

    # --- NVDA agent run with explicit started/ended in the JSON ---
    nvda_payload = {
        "ticker": "NVDA",
        "trade_date": "2026-04-15",
        "provider": "ollama",
        "deep_think_llm": "qwen2.5:14b",
        "quick_think_llm": "qwen2.5:14b",
        "trading_decision": {
            "signal": "BUY",
            "status": "fresh",
            "confidence": 72.5,
            "rationale": ["Strong AI demand", "Beat earnings"],
            "catalyst_summary": ["Robust outlook", "Roadmap"],
            "risk_flags": ["Geopolitical China risk"],
        },
        "decision": "BUY",
    }
    _write(
        runs / "NVDA_2026-04-15_20260415120000.json",
        json.dumps(nvda_payload),
    )
    _write(runs / "NVDA_2026-04-15_20260415120000.md", "# NVDA\n")
    _write(runs / "NVDA_2026-04-15_20260415120000.raw.md", "# raw NVDA\n")
    _write(
        runs / "NVDA_2026-04-15_20260415120000_trade_plan.json",
        json.dumps({
            "ticker": "NVDA",
            "signal": "BUY",
            "status": "fresh",
            "confidence": 70.0,
            "catalyst_summary": ["Earnings beat"],
            "risk_flags": ["China"],
            "rationale": ["Bull thesis"],
        }),
    )

    # --- Options analyzer run ---
    _write(
        runs / "options_AAPL_nearest_20260420090000.json",
        json.dumps({"ticker": "AAPL", "strategy": "covered_call"}),
    )
    _write(runs / "options_AAPL_nearest_20260420090000.md", "# Options AAPL\n")

    # --- Retirement-fund analyzer run ---
    _write(
        runs / "retirement_fund_analyzer_20260418080000.json",
        json.dumps({"summary": {"plan_name": "ACME 401k"}}),
    )
    _write(
        runs / "retirement_fund_analyzer_20260418080000.md",
        "# Retirement\n",
    )

    return runs


# ---------------------------------------------------------------------------
# Discovery + metadata
# ---------------------------------------------------------------------------


def test_discover_groups_files_by_run(runs_dir: Path) -> None:
    records = rl.discover_runs(runs_dir)
    assert len(records) == 3
    kinds = sorted(r.kind for r in records)
    assert kinds == ["agent", "options", "retirement_funds"]


def test_agent_run_metadata_pulled_from_json(runs_dir: Path) -> None:
    records = rl.discover_runs(runs_dir)
    nvda = next(r for r in records if r.kind == "agent")
    assert nvda.ticker == "NVDA"
    assert nvda.trade_date == "2026-04-15"
    assert nvda.provider == "ollama"
    assert nvda.deep_model == "qwen2.5:14b"
    assert nvda.signal == "BUY"
    assert nvda.confidence == 72.5
    assert nvda.trade_status == "fresh"
    assert nvda.bullish and "Robust outlook" in nvda.bullish
    assert nvda.bearish and "Geopolitical China risk" in nvda.bearish
    # Files include all four artifacts (json + md + raw + trade_plan).
    names = sorted(f["name"] for f in nvda.files)
    assert any(n.endswith(".json") for n in names)
    assert any(n.endswith(".md") for n in names)
    assert any(n.endswith(".raw.md") for n in names)
    assert any(n.endswith("_trade_plan.json") for n in names)


def test_retirement_run_picks_fund_name(runs_dir: Path) -> None:
    records = rl.discover_runs(runs_dir)
    rf = next(r for r in records if r.kind == "retirement_funds")
    assert rf.fund_name == "ACME 401k"


def test_runtime_inferred_filename_to_mtime_omitted_when_too_far(
    runs_dir: Path,
) -> None:
    # The fixture timestamps are years ago; mtime is "now". The library
    # must NOT report a multi-year duration. Either it leaves duration
    # blank, or it ties started_at == ended_at via web_jobs metadata.
    records = rl.discover_runs(runs_dir)
    nvda = next(r for r in records if r.kind == "agent")
    assert (
        nvda.duration_seconds is None
        or nvda.duration_seconds <= 6 * 3600
    )


def test_runtime_calculated_from_web_jobs_index(runs_dir: Path) -> None:
    records = rl.discover_runs(runs_dir)
    nvda = next(r for r in records if r.kind == "agent")
    primary = nvda.primary_path
    web_index = {
        primary: {
            "started_at": "2026-04-15T12:00:00Z",
            "ended_at": "2026-04-15T12:01:30Z",
            "status": "succeeded",
            "mode": "single",
            "csv_filename": None,
        }
    }
    records2 = rl.discover_runs(runs_dir, web_jobs_index=web_index)
    nvda2 = next(r for r in records2 if r.kind == "agent")
    assert nvda2.duration_seconds == pytest.approx(90.0, abs=0.5)
    assert nvda2.status == "succeeded"
    assert nvda2.mode == "single"


# ---------------------------------------------------------------------------
# Path safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rel", [
    "../etc/passwd",
    "/etc/passwd",
    "subdir/../../escape.md",
    "with\\backslash.md",
    "with\x00null.md",
    "",
    ".env",
])
def test_safe_resolve_rejects_traversal(runs_dir: Path, rel: str) -> None:
    with pytest.raises(ValueError):
        rl.safe_resolve(rel, runs_dir)


def test_safe_resolve_allows_legit_path(runs_dir: Path) -> None:
    p = rl.safe_resolve("NVDA_2026-04-15_20260415120000.md", runs_dir)
    assert p.exists()


# ---------------------------------------------------------------------------
# Keep state
# ---------------------------------------------------------------------------


def test_keep_state_round_trips(runs_dir: Path) -> None:
    rec = rl.discover_runs(runs_dir)[0]
    assert rec.kept is False
    rl.mark_kept(runs_dir, [rec.primary_path], kept=True)
    assert rl.load_keep_state(runs_dir).get(rec.primary_path) is True
    rec2 = next(r for r in rl.discover_runs(runs_dir)
                if r.primary_path == rec.primary_path)
    assert rec2.kept is True


def test_keep_state_rejects_traversal(runs_dir: Path) -> None:
    with pytest.raises(ValueError):
        rl.mark_kept(runs_dir, ["../escape.md"], kept=True)


# ---------------------------------------------------------------------------
# Delete / clean
# ---------------------------------------------------------------------------


def test_delete_skips_kept_run(runs_dir: Path) -> None:
    records = rl.discover_runs(runs_dir)
    nvda = next(r for r in records if r.kind == "agent")
    rl.mark_kept(runs_dir, [nvda.primary_path], kept=True)
    result = rl.delete_runs([nvda.primary_path], runs_dir)
    assert result["skipped_kept"] == [nvda.primary_path]
    assert result["deleted"] == []
    # The files are still on disk.
    assert (runs_dir / nvda.primary_path).exists()


def test_delete_removes_all_files_in_run(runs_dir: Path) -> None:
    records = rl.discover_runs(runs_dir)
    nvda = next(r for r in records if r.kind == "agent")
    expected = {f["rel"] for f in nvda.files}
    result = rl.delete_runs([nvda.primary_path], runs_dir)
    deleted = set(result["deleted"])
    # Every file the run owned was removed.
    assert expected.issubset(deleted), (expected, deleted)
    # And the agent run is gone from discovery.
    remaining = [r.kind for r in rl.discover_runs(runs_dir)]
    assert "agent" not in remaining


def test_clean_unkept_preserves_kept_runs(runs_dir: Path) -> None:
    records = rl.discover_runs(runs_dir)
    nvda = next(r for r in records if r.kind == "agent")
    rf = next(r for r in records if r.kind == "retirement_funds")
    rl.mark_kept(runs_dir, [rf.primary_path], kept=True)
    rl.clean_unkept(runs_dir)
    remaining_kinds = sorted(r.kind for r in rl.discover_runs(runs_dir))
    assert remaining_kinds == ["retirement_funds"]
    assert not (runs_dir / nvda.primary_path).exists()
    assert (runs_dir / rf.primary_path).exists()


def test_clean_uploads(tmp_path: Path) -> None:
    up = tmp_path / "uploads"
    up.mkdir()
    keep = up / ".gitkeep"
    keep.write_text("")
    f = up / "x.csv"
    f.write_text("a,b\n1,2")
    out = rl.clean_uploads(up)
    assert out["deleted"] == ["x.csv"]
    assert keep.exists() and not f.exists()


def test_clean_web_logs(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    log_dir = runs / rl.WEB_LOGS_SUBDIR
    log_dir.mkdir(parents=True)
    log = log_dir / "job_abc.log"
    log.write_text("hi")
    out = rl.clean_web_logs(runs)
    assert out["deleted"] == ["job_abc.log"]
    assert not log.exists()


def test_clean_uploads_respects_older_than(tmp_path: Path) -> None:
    up = tmp_path / "uploads"
    up.mkdir()
    f = up / "fresh.csv"
    f.write_text("a,b\n")
    # mtime = now → older_than_days=1 should leave it alone.
    out = rl.clean_uploads(up, older_than_days=1)
    assert out["deleted"] == []
    assert f.exists()


# ---------------------------------------------------------------------------
# Excel export
# ---------------------------------------------------------------------------


def test_export_xlsx_writes_expected_sheets(
    runs_dir: Path, tmp_path: Path,
) -> None:
    pytest.importorskip("openpyxl")
    import openpyxl

    records = rl.discover_runs(runs_dir)
    dest = tmp_path / "out.xlsx"
    rl.export_xlsx(records, dest, runs_dir=runs_dir)
    assert dest.exists() and dest.stat().st_size > 1000
    wb = openpyxl.load_workbook(dest, read_only=True)
    assert wb.sheetnames == ["Summary", "Risks", "Files", "Runs", "Provenance"]
    summary = wb["Summary"]
    headers = [c.value for c in next(summary.iter_rows(max_row=1))]
    for col in (
        "Run ID", "Ticker / Fund", "Mode", "Trade date", "Signal",
        "Confidence", "Provider", "Deep model", "Source CSV",
        "Primary report", "Kept",
        "Schema version", "Data provenance",
    ):
        assert col in headers, col
    # Three rows of data.
    rows = list(summary.iter_rows(min_row=2, values_only=True))
    assert len(rows) == 3


def test_export_xlsx_includes_bullets_in_risks_sheet(
    runs_dir: Path, tmp_path: Path,
) -> None:
    pytest.importorskip("openpyxl")
    import openpyxl

    records = rl.discover_runs(runs_dir)
    dest = tmp_path / "out.xlsx"
    rl.export_xlsx(records, dest, runs_dir=runs_dir)
    wb = openpyxl.load_workbook(dest, read_only=True)
    risks = wb["Risks"]
    rows = list(risks.iter_rows(min_row=2, values_only=True))
    nvda_row = next(r for r in rows if r and "NVDA" in (r[1] or ""))
    bullish_text = nvda_row[2] or ""
    bearish_text = nvda_row[3] or ""
    assert "Robust outlook" in bullish_text
    assert "China" in bearish_text


# ---------------------------------------------------------------------------
# Filename runtime tracker — explicit ISO timestamps in the JSON win
# ---------------------------------------------------------------------------


def test_runtime_extraction_from_md_lines(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    _write(
        runs / "AMD_2026-04-15_20260415120000.json",
        json.dumps({
            "ticker": "AMD",
            "trade_date": "2026-04-15",
            "provider": "ollama",
            "deep_think_llm": "x",
            "quick_think_llm": "x",
        }),
    )
    md = (
        "# AMD\n"
        "started: 2026-04-15T12:00:00Z\n"
        "ended: 2026-04-15T12:02:00Z\n"
    )
    _write(runs / "AMD_2026-04-15_20260415120000.md", md)
    rec = rl.discover_runs(runs)[0]
    assert rec.duration_seconds == pytest.approx(120.0, abs=0.5)
