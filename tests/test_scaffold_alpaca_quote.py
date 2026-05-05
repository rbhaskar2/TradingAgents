"""Tests for scaffold/alpaca_quote.py.

The CLI itself never touches the network — these tests mock the
``AlpacaClient`` and the ``requests`` exception class so we cover the
full success / failure / missing-credentials surface without needing
real keys.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = REPO_ROOT / "scaffold"

# Make `scaffold/alpaca_quote.py` importable.
sys.path.insert(0, str(SCAFFOLD))

import alpaca_quote  # noqa: E402  — sys.path tweak above


# --- _format_quote ---------------------------------------------------------


def test_format_quote_renders_bid_ask_spread():
    payload = {
        "symbol": "UNH",
        "quote": {
            "t": "2026-05-02T15:30:00Z",
            "bp": 500.0,
            "bs": 1,
            "bx": "V",
            "ap": 500.5,
            "as": 2,
            "ax": "P",
        },
    }
    rendered = alpaca_quote._format_quote("UNH", payload)
    assert "UNH" in rendered
    assert "500.0" in rendered
    assert "500.5" in rendered
    assert "spread: 0.5000" in rendered
    assert "2026-05-02T15:30:00Z" in rendered


def test_format_quote_handles_missing_quote_block():
    rendered = alpaca_quote._format_quote("ZZZ", {"symbol": "ZZZ"})
    assert "no quote returned" in rendered
    assert "ZZZ" in rendered


def test_format_quote_tolerates_non_numeric_prices():
    payload = {"symbol": "X", "quote": {"t": "?", "bp": None, "ap": None}}
    rendered = alpaca_quote._format_quote("X", payload)
    assert "spread: ?" in rendered


# --- _build_settings -------------------------------------------------------


def test_build_settings_uses_requested_mode(monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY", "k")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "s")
    settings = alpaca_quote._build_settings("live")
    assert settings.mode == "live"
    assert settings.has_credentials is True


# --- run() integration -----------------------------------------------------


def _settings_with_creds():
    from tradingagents.dataflows.alpaca import AlpacaSettings, MARKET_DATA_URL, PAPER_TRADING_URL

    return AlpacaSettings(
        enabled=True,
        api_key="k",
        secret_key="s",
        trading_base_url=PAPER_TRADING_URL,
        market_data_base_url=MARKET_DATA_URL,
    )


def test_run_prints_quote_and_returns_zero(capsys, monkeypatch):
    fake_client = MagicMock()
    fake_client.get_latest_quote.return_value = {
        "symbol": "UNH",
        "quote": {
            "t": "2026-05-02T15:30:00Z",
            "bp": 500.0, "bs": 1, "bx": "V",
            "ap": 500.5, "as": 2, "ax": "P",
        },
    }

    monkeypatch.setattr(alpaca_quote, "_build_settings", lambda mode: _settings_with_creds())
    with patch("tradingagents.dataflows.alpaca.AlpacaClient", return_value=fake_client):
        rc = alpaca_quote.run(["unh"], mode="live")
    assert rc == 0
    out = capsys.readouterr().out
    assert "UNH" in out
    assert "500.5" in out
    fake_client.get_latest_quote.assert_called_once_with("UNH")


def test_run_handles_multiple_tickers(capsys, monkeypatch):
    fake_client = MagicMock()
    fake_client.get_latest_quote.side_effect = [
        {"symbol": "AAPL", "quote": {"t": "t1", "bp": 1, "bs": 1, "bx": "X", "ap": 2, "as": 1, "ax": "Y"}},
        {"symbol": "MSFT", "quote": {"t": "t2", "bp": 3, "bs": 1, "bx": "X", "ap": 4, "as": 1, "ax": "Y"}},
    ]

    monkeypatch.setattr(alpaca_quote, "_build_settings", lambda mode: _settings_with_creds())
    with patch("tradingagents.dataflows.alpaca.AlpacaClient", return_value=fake_client):
        rc = alpaca_quote.run(["AAPL", "MSFT"], mode="live")
    assert rc == 0
    out = capsys.readouterr().out
    assert "AAPL" in out and "MSFT" in out
    assert fake_client.get_latest_quote.call_count == 2


def test_run_missing_credentials_returns_nonzero(capsys, monkeypatch):
    from tradingagents.dataflows.alpaca import AlpacaSettings

    monkeypatch.setattr(
        alpaca_quote,
        "_build_settings",
        lambda mode: AlpacaSettings(enabled=True),  # no creds
    )
    rc = alpaca_quote.run(["UNH"], mode="live")
    assert rc != 0
    err = capsys.readouterr().err
    assert "credentials missing" in err.lower()


def test_run_auth_error_returns_nonzero(capsys, monkeypatch):
    from tradingagents.dataflows.alpaca import AlpacaAuthError

    fake_client = MagicMock()
    fake_client.get_latest_quote.side_effect = AlpacaAuthError("bad key")

    monkeypatch.setattr(alpaca_quote, "_build_settings", lambda mode: _settings_with_creds())
    with patch("tradingagents.dataflows.alpaca.AlpacaClient", return_value=fake_client):
        rc = alpaca_quote.run(["UNH"], mode="live")
    assert rc != 0
    err = capsys.readouterr().err
    assert "UNH" in err
    assert "bad key" in err


def test_run_request_exception_marks_failed_but_continues(capsys, monkeypatch):
    import requests

    fake_client = MagicMock()
    fake_client.get_latest_quote.side_effect = [
        requests.ConnectionError("boom"),
        {"symbol": "MSFT", "quote": {"t": "t", "bp": 1, "bs": 1, "bx": "X", "ap": 2, "as": 1, "ax": "Y"}},
    ]

    monkeypatch.setattr(alpaca_quote, "_build_settings", lambda mode: _settings_with_creds())
    with patch("tradingagents.dataflows.alpaca.AlpacaClient", return_value=fake_client):
        rc = alpaca_quote.run(["AAPL", "MSFT"], mode="live")
    assert rc == 1  # non-zero because AAPL failed
    captured = capsys.readouterr()
    assert "AAPL" in captured.err
    assert "MSFT" in captured.out  # second ticker still printed


def test_run_ignores_blank_tickers(capsys, monkeypatch):
    fake_client = MagicMock()
    fake_client.get_latest_quote.return_value = {
        "symbol": "UNH",
        "quote": {"t": "t", "bp": 1, "bs": 1, "bx": "X", "ap": 2, "as": 1, "ax": "Y"},
    }
    monkeypatch.setattr(alpaca_quote, "_build_settings", lambda mode: _settings_with_creds())
    with patch("tradingagents.dataflows.alpaca.AlpacaClient", return_value=fake_client):
        rc = alpaca_quote.run([" ", "UNH", ""], mode="live")
    assert rc == 0
    assert fake_client.get_latest_quote.call_count == 1


# --- main() / argparse -----------------------------------------------------


def test_main_requires_at_least_one_ticker(capsys):
    with pytest.raises(SystemExit) as exc:
        alpaca_quote.main([])
    # argparse exits with code 2 on usage error
    assert exc.value.code == 2


def test_main_passes_mode_through(monkeypatch):
    captured: dict = {}

    def fake_run(tickers, mode):
        captured["tickers"] = tickers
        captured["mode"] = mode
        return 0

    monkeypatch.setattr(alpaca_quote, "run", fake_run)
    rc = alpaca_quote.main(["--mode", "paper", "AAPL"])
    assert rc == 0
    assert captured == {"tickers": ["AAPL"], "mode": "paper"}


def test_main_default_mode_is_live(monkeypatch):
    captured: dict = {}
    monkeypatch.setattr(
        alpaca_quote,
        "run",
        lambda tickers, mode: captured.update({"tickers": tickers, "mode": mode}) or 0,
    )
    alpaca_quote.main(["NVDA"])
    assert captured["mode"] == "live"
