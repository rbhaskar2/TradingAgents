"""Unit tests for ``scaffold/csv_classifier.py``.

Pure-Python, offline. Verifies:
    * retirement-fund roster detection
    * Fidelity/brokerage positions detection
    * generic ticker list (with header and header-less)
    * options watchlist detection
    * unsupported / ambiguous CSVs
    * symbol normalization (BRKB -> BRK-B, ETH/USD -> ETH-USD, CUSIPs)
    * cash / money-market / placeholder exclusion
    * size cap and decode safety
    * web UI endpoint integration (no stale-upload reuse)
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = REPO_ROOT / "scaffold"
sys.path.insert(0, str(SCAFFOLD))

import csv_classifier  # noqa: E402
import web_app  # noqa: E402


# ---------------------------------------------------------------------------
# Sample fixtures (inline so the suite stays self-contained)
# ---------------------------------------------------------------------------


RETIREMENT_CSV = b"""Tier,Symbol,Fund Name,Inception Date,Asset Class,Category,Currently Owned,1 Year %,3 Year %,5 Year %,10 Year/LOF %,Returns As Of
Tier 1,FXAIX,Fidelity 500 Index,1988-02-17,Equity,Large Blend,Yes,12.34,9.87,11.11,12.22,2024-12-31
Tier 1,FSPSX,Fidelity Intl Index,1997-10-01,Equity,Foreign Large Blend,Yes,8.10,4.20,5.10,6.40,2024-12-31
Tier 2,FXNAX,Fidelity US Bond Index,1990-03-08,Fixed Income,Intermediate Core Bond,No,2.50,-1.20,0.50,1.80,2024-12-31
Tier 3,FFIJX,Fidelity Freedom 2055,2011-06-01,Asset Allocation,Target-Date 2055,Yes,11.80,5.10,8.40,9.10,2024-12-31
"""


BROKERAGE_CSV = b"""Symbol,Description,Quantity,Last Price,Current Value,Percent of Account,Cost Basis,Gain/Loss
AAPL,APPLE INC,100,180.00,18000.00,18%,15000,3000
NVDA,NVIDIA CORP,50,900.00,45000.00,45%,20000,25000
BRKB,BERKSHIRE HATHAWAY INC CL B,25,420.00,10500.00,10.5%,9000,1500
MSFT,MICROSOFT CORP,30,420.00,12600.00,12.6%,9000,3600
ETH/USD,ETHEREUM,1.5,3000.00,4500.00,4.5%,2000,2500
FCASH,FIDELITY CASH RESERVES,2000,1.00,2000.00,2%,2000,0
SPAXX,FIDELITY GOVERNMENT MONEY MARKET,500,1.00,500.00,0.5%,500,0
037833100,APPLE INC RET PLAN UNIT,15,1.00,1500.00,1.5%,,
Pending Activity,,,,,,,
"""


TICKER_LIST_CSV = b"""Symbol
AAPL
NVDA
MSFT
GOOGL
"""


HEADERLESS_TICKER_CSV = b"""AAPL
NVDA
MSFT
"""


OPTIONS_CSV = b"""Symbol,Expiration,Strike,Call/Put
AAPL,2026-06-19,200,Call
NVDA,2026-06-19,950,Put
TSLA,2026-09-18,400,Call
"""


SIGNALS_CSV = b"""ticker,trade_date,signal,confidence,horizon
AAPL,2026-04-01,BUY,0.78,20
NVDA,2026-04-01,HOLD,0.55,20
MSFT,2026-04-01,BUY,0.82,5
"""


AMBIGUOUS_CSV = b"""Symbol,Quantity,Asset Class
AAPL,1,Equity
NVDA,3,Equity
"""


UNSUPPORTED_CSV = b"""Date,Account,Note
2026-01-01,Acct1,whatever
2026-01-02,Acct2,no symbol column at all
"""


# Morningstar / Fidelity-style fund-search export. The ticker lives in
# trailing parentheses inside the "Symbol and name" cell; expense ratio
# is split into "Net †" + "Gross ‡". Categories use the Morningstar
# label "Morningstar Category", returns columns are the short "1 Yr" /
# "3 Yr" / "5 Yr" / "10 Yr" / "Life of Fund" form.
SYMBOL_AND_NAME_CSV = (
    "Action,Symbol and name,Asset Class,Morningstar Category,"
    "YTD # (Daily),1 Yr,3 Yr,5 Yr,10 Yr,Life of Fund,Net †,"
    "Gross ‡,Overall\n"
    ",Vanguard Institutional Index Fund Institutional Plus Shares (VIIIX),"
    "Stock,Large Blend,12.34,15.20,9.87,14.10,12.50,10.20,0.02,0.02,5\n"
    ",JPMorgan U.S. Equity Fund Class R6 (JUEMX),"
    "Stock,Large Blend,11.10,14.20,8.50,13.20,11.80,9.10,0.44,0.44,4\n"
    ",Vanguard Target Retirement 2050 Fund (VFIFX),"
    "Asset Allocation,Target-Date 2050,8.30,11.40,6.50,9.80,8.50,7.80,"
    "0.08,0.08,4\n"
).encode("utf-8")


# Same shape but with leading junk lines: a "Plan Name:" header, a blank
# line, and a "Date Downloaded" stamp before the real header row.
SYMBOL_AND_NAME_WITH_PREAMBLE_CSV = (
    "Plan Name: Acme 401k\n\nDate Downloaded: 2026-04-01\n"
    + SYMBOL_AND_NAME_CSV.decode("utf-8")
).encode("utf-8")


# ---------------------------------------------------------------------------
# Format detection
# ---------------------------------------------------------------------------


def test_classify_retirement_csv():
    r = csv_classifier.classify_csv(RETIREMENT_CSV)
    assert r.ok
    assert r.csv_type == "retirement_funds"
    assert r.recommended_mode == "retirement-funds"
    assert r.confidence >= 0.7
    assert "FXAIX" in r.symbols
    assert csv_classifier.is_safe_for_auto_route(r)


def test_classify_brokerage_positions():
    r = csv_classifier.classify_csv(BROKERAGE_CSV)
    assert r.ok
    assert r.csv_type == "brokerage_positions"
    assert r.recommended_mode == "portfolio"
    # Cash + placeholder rows must be excluded.
    assert "FCASH" not in r.symbols
    assert "SPAXX" not in r.symbols
    assert "037833100" not in r.symbols
    # Real tickers survive (and BRKB is normalized).
    assert "AAPL" in r.symbols
    assert "NVDA" in r.symbols
    assert "BRK-B" in r.symbols
    assert "ETH-USD" in r.symbols
    # We logged exclusion reasons but never echoed account values.
    assert any("cash" in (e["reason"].lower()) for e in r.excluded_rows)
    assert any("placeholder" in e["reason"].lower() for e in r.excluded_rows)


def test_classify_ticker_list_with_header():
    r = csv_classifier.classify_csv(TICKER_LIST_CSV)
    assert r.ok
    assert r.csv_type == "ticker_list"
    assert r.recommended_mode == "multi"
    assert r.symbols == ["AAPL", "NVDA", "MSFT", "GOOGL"]


def test_classify_ticker_list_headerless():
    r = csv_classifier.classify_csv(HEADERLESS_TICKER_CSV)
    assert r.ok
    assert r.csv_type == "ticker_list"
    assert r.recommended_mode == "multi"
    assert "AAPL" in r.symbols


def test_classify_options_watchlist():
    r = csv_classifier.classify_csv(OPTIONS_CSV)
    assert r.ok
    assert r.csv_type == "options_watchlist"
    assert r.recommended_mode == "options"
    assert "AAPL" in r.symbols


def test_classify_signals_export():
    r = csv_classifier.classify_csv(SIGNALS_CSV)
    assert r.ok
    assert r.csv_type == "signals_export"
    assert r.recommended_mode == "signals import"


def test_classify_ambiguous_csv():
    r = csv_classifier.classify_csv(AMBIGUOUS_CSV)
    # Symbol column found but no other markers — ambiguous.
    assert not r.ok
    assert r.csv_type == "ambiguous"
    assert r.recommended_mode is None


def test_classify_symbol_and_name_morningstar_export():
    """Morningstar / Fidelity-style 'Symbol and name (TICKER)' fund export
    is classified as a retirement-fund roster, not ambiguous."""
    r = csv_classifier.classify_csv(SYMBOL_AND_NAME_CSV)
    assert r.ok, f"expected ok=True, got error={r.error!r}"
    assert r.csv_type == "retirement_funds"
    assert r.recommended_mode == "retirement-funds"
    assert r.confidence >= 0.7
    # Symbol column is the combined "Symbol and name" header, ticker is
    # extracted from the trailing parenthetical.
    assert r.symbol_column == "Symbol and name"
    assert "VIIIX" in r.symbols
    assert "JUEMX" in r.symbols
    assert "VFIFX" in r.symbols
    assert csv_classifier.is_safe_for_auto_route(r)


def test_classify_symbol_and_name_with_preamble():
    """Leading 'Plan Name:' / blank / 'Date Downloaded' lines must not
    block detection — the header-row scanner skips past them."""
    r = csv_classifier.classify_csv(SYMBOL_AND_NAME_WITH_PREAMBLE_CSV)
    assert r.ok
    assert r.csv_type == "retirement_funds"
    assert "VIIIX" in r.symbols
    assert "JUEMX" in r.symbols


def test_classify_symbol_and_name_extracts_dotted_tickers():
    """Tickers like BRK.B inside the parenthetical survive normalization."""
    csv = (
        "Symbol and name,Asset Class,Morningstar Category,1 Yr,3 Yr,"
        "5 Yr,10 Yr,Life of Fund,Net,Gross\n"
        "Berkshire Hathaway B Class Test Fund (BRK.B),Stock,Large Value,"
        "10.0,9.0,8.0,7.0,6.0,0.05,0.05\n"
    ).encode("utf-8")
    r = csv_classifier.classify_csv(csv)
    assert r.ok
    assert r.csv_type == "retirement_funds"
    assert "BRK-B" in r.symbols  # normalized to Yahoo-style


def test_extract_ticker_from_name_cell():
    extract = csv_classifier.extract_ticker_from_name_cell
    assert extract("Vanguard Institutional Index Fund (VIIIX)") == (
        "VIIIX",
        "Vanguard Institutional Index Fund",
    )
    assert extract("JPMorgan U.S. Equity Fund Class R6 (JUEMX)") == (
        "JUEMX",
        "JPMorgan U.S. Equity Fund Class R6",
    )
    # No parenthetical -> ticker is None, name is the original string.
    t, n = extract("Vanguard Total Stock Market")
    assert t is None
    assert n == "Vanguard Total Stock Market"
    # Empty string.
    assert extract("") == (None, "")
    # Trailing parenthetical that isn't a ticker shape -> rejected.
    t, n = extract("Some Fund (long descriptive parenthetical text here)")
    assert t is None
    assert n == "Some Fund (long descriptive parenthetical text here)"


def test_classify_unsupported_csv():
    r = csv_classifier.classify_csv(UNSUPPORTED_CSV)
    assert not r.ok
    assert r.csv_type == "unsupported"
    assert "Symbol/Ticker" in (r.error or "")


def test_classify_empty_payload():
    r = csv_classifier.classify_csv(b"")
    assert not r.ok
    assert r.csv_type == "unsupported"
    assert "empty" in (r.error or "").lower()


def test_classify_oversize_payload_capped():
    huge = b"Symbol\n" + (b"AAPL\n" * 2_000_000)
    assert len(huge) > csv_classifier.MAX_BYTES
    r = csv_classifier.classify_csv(huge)
    assert not r.ok
    assert "MB" in (r.error or "")


def test_classify_garbage_bytes_does_not_raise():
    r = csv_classifier.classify_csv(b"\x80\x81\x82\xff\xfe")
    # Either unsupported or ambiguous — definitely not a crash.
    assert r.csv_type in ("unsupported", "ambiguous")


# ---------------------------------------------------------------------------
# Symbol normalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("raw,expected", [
    ("AAPL", "AAPL"),
    (" aapl ", "AAPL"),
    ("BRKB", "BRK-B"),
    ("BRK B", "BRK-B"),
    ("BRK.B", "BRK-B"),
    ("ETH/USD", "ETH-USD"),
    ("BTC/USD", "BTC-USD"),
    ("SPAXX**", None),
    ("FCASH", None),
    ("Pending Activity", None),
    ("", None),
    ("--", None),
    ("037833100", None),  # CUSIP
    ("ABC/DEF/GHI", None),  # too many slashes, not a crypto pair
])
def test_normalize_symbol(raw, expected):
    assert csv_classifier.normalize_symbol(raw) == expected


def test_normalize_symbol_path_traversal_safe():
    assert csv_classifier.normalize_symbol("../etc/passwd") is None
    assert csv_classifier.normalize_symbol("..\\windows") is None
    assert csv_classifier.normalize_symbol("ABC\x00") is None


# ---------------------------------------------------------------------------
# Web endpoint integration
# ---------------------------------------------------------------------------


def _multipart(name: str, payload: bytes) -> tuple[str, bytes]:
    """Return (content-type, body) for a single-file multipart upload."""
    boundary = "----testboundary12345"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="csv"; filename="{name}"\r\n'
        f"Content-Type: text/csv\r\n\r\n"
    ).encode("utf-8") + payload + f"\r\n--{boundary}--\r\n".encode("utf-8")
    return f"multipart/form-data; boundary={boundary}", body


def test_preview_endpoint_includes_classification():
    """``preview_csv`` exposes the classifier output so the UI can route."""
    payload = RETIREMENT_CSV
    preview = web_app.preview_csv(payload)
    assert preview["ok"]
    cls = preview["classification"]
    assert cls["csv_type"] == "retirement_funds"
    assert cls["recommended_mode"] == "retirement-funds"


def test_build_job_auto_mode_routes_to_retirement(tmp_path, monkeypatch):
    monkeypatch.setattr(web_app, "UPLOADS_DIR", tmp_path / "uploads")
    form = {
        "mode": "auto",
        "tickers": "",
        "csv": ("retirement_plan_funds.csv", RETIREMENT_CSV),
        "trade_date": "2026-04-01",
    }
    job = web_app.build_job_from_form(form)
    assert job.mode == "retirement-funds"
    assert job.csv_path is not None
    assert "retirement-funds" in job.cmd
    # Filename was sanitized.
    assert job.csv_path.parent == (tmp_path / "uploads").resolve() or \
           job.csv_path.parent.name == "uploads"


def test_build_job_auto_mode_routes_to_portfolio(tmp_path, monkeypatch):
    monkeypatch.setattr(web_app, "UPLOADS_DIR", tmp_path / "uploads")
    form = {
        "mode": "auto",
        "tickers": "",
        "csv": ("positions.csv", BROKERAGE_CSV),
        "trade_date": "2026-04-01",
    }
    job = web_app.build_job_from_form(form)
    assert job.mode == "portfolio"
    assert "portfolio" in job.cmd


def test_build_job_auto_mode_routes_ticker_list(tmp_path, monkeypatch):
    monkeypatch.setattr(web_app, "UPLOADS_DIR", tmp_path / "uploads")
    form = {
        "mode": "auto",
        "tickers": "",
        "csv": ("watchlist.csv", TICKER_LIST_CSV),
        "trade_date": "2026-04-01",
    }
    job = web_app.build_job_from_form(form)
    assert job.mode == "multi"
    assert "AAPL" in job.tickers
    assert job.csv_path is None  # multi mode does not consume the path


def test_build_job_auto_rejects_unsupported(tmp_path, monkeypatch):
    monkeypatch.setattr(web_app, "UPLOADS_DIR", tmp_path / "uploads")
    form = {
        "mode": "auto",
        "tickers": "",
        "csv": ("garbage.csv", UNSUPPORTED_CSV),
        "trade_date": "2026-04-01",
    }
    with pytest.raises(ValueError, match="auto mode"):
        web_app.build_job_from_form(form)


def test_portfolio_mode_redirects_retirement_roster(tmp_path, monkeypatch):
    """When user picks portfolio but uploads a retirement roster, classifier
    bumps the mode to retirement-funds (existing safety net, now classifier-driven)."""
    monkeypatch.setattr(web_app, "UPLOADS_DIR", tmp_path / "uploads")
    form = {
        "mode": "portfolio",
        "tickers": "",
        "csv": ("retirement.csv", RETIREMENT_CSV),
        "trade_date": "2026-04-01",
    }
    job = web_app.build_job_from_form(form)
    assert job.mode == "retirement-funds"


def test_no_stale_upload_reuse(tmp_path, monkeypatch):
    """Each build_job_from_form call must write its own timestamped file —
    a previous upload's path must never be reused."""
    monkeypatch.setattr(web_app, "UPLOADS_DIR", tmp_path / "uploads")
    form_a = {
        "mode": "portfolio",
        "tickers": "",
        "csv": ("a.csv", BROKERAGE_CSV),
        "trade_date": "2026-04-01",
    }
    form_b = {
        "mode": "portfolio",
        "tickers": "",
        "csv": ("b.csv", BROKERAGE_CSV),
        "trade_date": "2026-04-01",
    }
    job_a = web_app.build_job_from_form(form_a)
    job_b = web_app.build_job_from_form(form_b)
    assert job_a.csv_path != job_b.csv_path
    assert job_a.csv_path.name.endswith("_a.csv")
    assert job_b.csv_path.name.endswith("_b.csv")


def test_path_traversal_rejected_in_filename(tmp_path, monkeypatch):
    monkeypatch.setattr(web_app, "UPLOADS_DIR", tmp_path / "uploads")
    form = {
        "mode": "portfolio",
        "tickers": "",
        "csv": ("../../etc/passwd.csv", BROKERAGE_CSV),
        "trade_date": "2026-04-01",
    }
    job = web_app.build_job_from_form(form)
    # safe_upload_filename strips path components.
    assert ".." not in job.csv_path.name
    assert "etc" not in job.csv_path.parent.name
    # File written inside the configured uploads dir, never above it.
    uploads = (tmp_path / "uploads").resolve()
    assert str(job.csv_path.resolve()).startswith(str(uploads))


def test_cash_exclusion_in_extracted_symbols():
    r = csv_classifier.classify_csv(BROKERAGE_CSV)
    excluded_reasons = " ".join(e["reason"].lower() for e in r.excluded_rows)
    # We name cash + placeholder + cusip exclusions explicitly.
    assert "cash" in excluded_reasons
    assert "cusip" in excluded_reasons or "placeholder" in excluded_reasons


def test_no_private_values_in_preview_rows():
    """Preview rows must contain '(omitted)' for non-symbol columns."""
    r = csv_classifier.classify_csv(BROKERAGE_CSV)
    for row in r.preview_rows:
        for col, val in row.items():
            if col.lower() in ("symbol", "ticker"):
                continue
            assert val == "(omitted)", f"Column {col} leaked value {val!r}"


# ---------------------------------------------------------------------------
# CLI smoke test
# ---------------------------------------------------------------------------


def test_cli_csv_inspect(tmp_path, capsys):
    csv_path = tmp_path / "retirement.csv"
    csv_path.write_bytes(RETIREMENT_CSV)
    sys.path.insert(0, str(SCAFFOLD))
    import run_one_go  # noqa: F401
    rc = run_one_go.main(["csv", "inspect", "--csv", str(csv_path), "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    payload = json.loads(out)
    assert payload["csv_type"] == "retirement_funds"
    assert payload["recommended_mode"] == "retirement-funds"


def test_cli_csv_inspect_unsupported(tmp_path, capsys):
    csv_path = tmp_path / "garbage.csv"
    csv_path.write_bytes(UNSUPPORTED_CSV)
    sys.path.insert(0, str(SCAFFOLD))
    import run_one_go  # noqa: F401
    rc = run_one_go.main(["csv", "inspect", "--csv", str(csv_path)])
    out = capsys.readouterr().out
    # Non-zero exit when unsupported.
    assert rc != 0
    assert "csv_type" in out


def test_cli_csv_inspect_symbol_and_name(tmp_path, capsys):
    """`csv inspect --json` on a Morningstar-style 'Symbol and name' CSV
    returns ok=True and recommends the retirement-funds mode."""
    csv_path = tmp_path / "fund_export.csv"
    csv_path.write_bytes(SYMBOL_AND_NAME_CSV)
    sys.path.insert(0, str(SCAFFOLD))
    import run_one_go  # noqa: F401
    rc = run_one_go.main(["csv", "inspect", "--csv", str(csv_path), "--json"])
    out = capsys.readouterr().out
    assert rc == 0, f"expected ok=True, got rc={rc}, out={out!r}"
    payload = json.loads(out)
    assert payload["ok"] is True
    assert payload["csv_type"] == "retirement_funds"
    assert payload["recommended_mode"] == "retirement-funds"
    assert "VIIIX" in payload["symbols"]
    assert "JUEMX" in payload["symbols"]
    assert "VFIFX" in payload["symbols"]


def test_build_job_auto_routes_symbol_and_name_to_retirement(tmp_path, monkeypatch):
    """Auto-mode upload of the Morningstar 'Symbol and name' export
    routes to the retirement-funds analyzer."""
    monkeypatch.setattr(web_app, "UPLOADS_DIR", tmp_path / "uploads")
    form = {
        "mode": "auto",
        "tickers": "",
        "csv": ("morningstar_export.csv", SYMBOL_AND_NAME_CSV),
        "trade_date": "2026-04-01",
    }
    job = web_app.build_job_from_form(form)
    assert job.mode == "retirement-funds"
    assert "retirement-funds" in job.cmd
