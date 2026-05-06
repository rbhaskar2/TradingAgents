"""Tests for the Alpaca integration.

All HTTP traffic is mocked — these tests must never touch the network
and never need real credentials.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest
import requests

from tradingagents.dataflows import alpaca as alpaca_mod
from tradingagents.dataflows.alpaca import (
    AlpacaAuthError,
    AlpacaClient,
    AlpacaConfigError,
    AlpacaOrderPlacementDisabled,
    AlpacaSettings,
    LIVE_TRADING_URL,
    MARKET_DATA_URL,
    PAPER_TRADING_URL,
    alpaca_data_source_manifest,
    format_account_snapshot,
    get_stock_data_alpaca,
    load_alpaca_settings,
)


# --- load_alpaca_settings ---------------------------------------------------


def test_load_alpaca_settings_defaults_when_block_missing():
    settings = load_alpaca_settings(config={}, env={})
    assert settings.enabled is False
    assert settings.mode == "paper"
    assert settings.trading_base_url == PAPER_TRADING_URL
    assert settings.market_data_base_url == MARKET_DATA_URL
    assert settings.allow_order_placement is False
    assert settings.has_credentials is False


def test_load_alpaca_settings_live_mode_uses_live_url():
    settings = load_alpaca_settings(
        config={"alpaca": {"enabled": True, "mode": "live"}}, env={}
    )
    assert settings.trading_base_url == LIVE_TRADING_URL
    assert settings.mode == "live"


def test_load_alpaca_settings_invalid_mode_raises():
    with pytest.raises(AlpacaConfigError):
        load_alpaca_settings(config={"alpaca": {"mode": "demo"}}, env={})


def test_load_alpaca_settings_prefers_alpaca_env_over_apca():
    env = {
        "ALPACA_API_KEY": "preferred-key",
        "ALPACA_SECRET_KEY": "preferred-secret",
        "APCA_API_KEY_ID": "fallback-key",
        "APCA_API_SECRET_KEY": "fallback-secret",
    }
    settings = load_alpaca_settings(config={}, env=env)
    assert settings.api_key == "preferred-key"
    assert settings.secret_key == "preferred-secret"
    assert settings.credential_source["api_key"] == "ALPACA_API_KEY"
    assert settings.credential_source["secret_key"] == "ALPACA_SECRET_KEY"


def test_load_alpaca_settings_falls_back_to_apca_env():
    env = {
        "APCA_API_KEY_ID": "fallback-key",
        "APCA_API_SECRET_KEY": "fallback-secret",
    }
    settings = load_alpaca_settings(config={}, env=env)
    assert settings.api_key == "fallback-key"
    assert settings.secret_key == "fallback-secret"
    assert settings.credential_source["api_key"] == "APCA_API_KEY_ID"


def test_load_alpaca_settings_url_overrides():
    settings = load_alpaca_settings(
        config={
            "alpaca": {
                "enabled": True,
                "mode": "live",
                "trading_base_url": "https://example.test/trading/",
                "market_data_base_url": "https://example.test/data/",
            }
        },
        env={},
    )
    # Trailing slashes get stripped so path concatenation stays clean.
    assert settings.trading_base_url == "https://example.test/trading"
    assert settings.market_data_base_url == "https://example.test/data"


def test_load_alpaca_settings_null_url_uses_default():
    settings = load_alpaca_settings(
        config={
            "alpaca": {
                "enabled": True,
                "mode": "paper",
                "trading_base_url": None,
                "market_data_base_url": None,
            }
        },
        env={},
    )
    assert settings.trading_base_url == PAPER_TRADING_URL
    assert settings.market_data_base_url == MARKET_DATA_URL


def test_auth_headers_uses_alpaca_header_names():
    settings = AlpacaSettings(api_key="k", secret_key="s")
    headers = settings.auth_headers()
    assert headers == {"APCA-API-KEY-ID": "k", "APCA-API-SECRET-KEY": "s"}


def test_auth_headers_raises_when_missing():
    settings = AlpacaSettings()
    with pytest.raises(AlpacaAuthError):
        settings.auth_headers()


# --- AlpacaClient -----------------------------------------------------------


def _mock_session(*responses):
    """Return a session whose ``.get`` yields the given response mocks in order."""
    session = MagicMock()
    session.get.side_effect = list(responses)
    return session


def _ok(json_payload, status=200):
    resp = MagicMock()
    resp.status_code = status
    resp.content = json.dumps(json_payload).encode()
    resp.json.return_value = json_payload
    resp.raise_for_status.return_value = None
    return resp


def _http_error(status):
    resp = MagicMock()
    resp.status_code = status
    resp.content = b""
    resp.json.return_value = {}

    def _raise():
        raise requests.HTTPError(f"{status} error")

    resp.raise_for_status.side_effect = _raise
    return resp


def _settings_with_creds():
    return AlpacaSettings(
        enabled=True,
        api_key="key",
        secret_key="secret",
        trading_base_url=PAPER_TRADING_URL,
        market_data_base_url=MARKET_DATA_URL,
    )


def test_get_account_hits_trading_url_with_auth_headers():
    session = _mock_session(_ok({"id": "abc", "status": "ACTIVE"}))
    client = AlpacaClient(_settings_with_creds(), session=session)
    acct = client.get_account()
    assert acct["status"] == "ACTIVE"
    args, kwargs = session.get.call_args
    assert args[0] == f"{PAPER_TRADING_URL}/v2/account"
    assert kwargs["headers"] == {
        "APCA-API-KEY-ID": "key",
        "APCA-API-SECRET-KEY": "secret",
    }


def test_get_account_401_raises_alpaca_auth_error():
    session = _mock_session(_http_error(401))
    client = AlpacaClient(_settings_with_creds(), session=session)
    with pytest.raises(AlpacaAuthError):
        client.get_account()


def test_verify_connection_returns_sanitized_summary():
    raw = {
        "account_number": "123",
        "status": "ACTIVE",
        "currency": "USD",
        "buying_power": "1000",
        "cash": "500",
        "equity": "2000",
        "pattern_day_trader": False,
        "trading_blocked": False,
        "account_blocked": False,
        # Field that should NOT appear in summary
        "ssn": "111-22-3333",
    }
    session = _mock_session(_ok(raw))
    client = AlpacaClient(_settings_with_creds(), session=session)
    summary = client.verify_connection()
    assert summary["status"] == "ACTIVE"
    assert summary["mode"] == "paper"
    assert "ssn" not in summary


def test_get_bars_unrolls_pagination():
    page1 = {
        "bars": [
            {"t": "2024-05-09T04:00:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 100}
        ],
        "next_page_token": "tok",
    }
    page2 = {
        "bars": [
            {"t": "2024-05-10T04:00:00Z", "o": 2, "h": 3, "l": 1.5, "c": 2.5, "v": 200}
        ],
        "next_page_token": None,
    }
    session = _mock_session(_ok(page1), _ok(page2))
    client = AlpacaClient(_settings_with_creds(), session=session)
    bars = client.get_bars("AAPL", "2024-05-09", "2024-05-10")
    assert len(bars) == 2
    # First call has no page_token; second includes it
    first_call_params = session.get.call_args_list[0][1]["params"]
    second_call_params = session.get.call_args_list[1][1]["params"]
    assert "page_token" not in first_call_params
    assert second_call_params["page_token"] == "tok"


def test_submit_order_always_raises():
    client = AlpacaClient(_settings_with_creds(), session=_mock_session())
    with pytest.raises(AlpacaOrderPlacementDisabled):
        client.submit_order(symbol="AAPL", qty=1, side="buy")


# --- vendor adapter ---------------------------------------------------------


def test_get_stock_data_alpaca_returns_csv(monkeypatch):
    settings = _settings_with_creds()
    fake_client = MagicMock()
    fake_client.get_bars.return_value = [
        {"t": "2024-05-09T04:00:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 100},
        {"t": "2024-05-10T04:00:00Z", "o": 2, "h": 3, "l": 1.5, "c": 2.5, "v": 200},
    ]
    out = get_stock_data_alpaca(
        "AAPL", "2024-05-09", "2024-05-10", settings=settings, client=fake_client
    )
    assert "AAPL" in out
    assert "source: alpaca" in out
    assert "2024-05-09,1,2,0.5,1.5,100" in out
    assert "2024-05-10,2,3,1.5,2.5,200" in out


def test_get_stock_data_alpaca_no_credentials_returns_message():
    settings = AlpacaSettings(enabled=True)
    out = get_stock_data_alpaca("AAPL", "2024-05-09", "2024-05-10", settings=settings)
    assert "credentials" in out.lower()


def test_get_stock_data_alpaca_no_bars_returns_message():
    settings = _settings_with_creds()
    fake_client = MagicMock()
    fake_client.get_bars.return_value = []
    out = get_stock_data_alpaca(
        "ZZZZ", "2024-05-09", "2024-05-10", settings=settings, client=fake_client
    )
    assert "No Alpaca data found" in out


def test_get_stock_data_alpaca_handles_request_exception():
    settings = _settings_with_creds()
    fake_client = MagicMock()
    fake_client.get_bars.side_effect = requests.ConnectionError("boom")
    out = get_stock_data_alpaca(
        "AAPL", "2024-05-09", "2024-05-10", settings=settings, client=fake_client
    )
    assert "Alpaca data error" in out


# --- formatters / manifest --------------------------------------------------


def test_format_account_snapshot_renders_markdown_with_positions():
    summary = {
        "account_number": "123",
        "status": "ACTIVE",
        "mode": "live",
        "trading_base_url": LIVE_TRADING_URL,
        "equity": "100.00",
    }
    positions = [
        {
            "symbol": "AAPL",
            "qty": "10",
            "side": "long",
            "avg_entry_price": "150",
            "market_value": "1600",
            "unrealized_pl": "100",
        }
    ]
    md = format_account_snapshot(summary, positions)
    assert "# Alpaca account snapshot" in md
    assert "Read-only snapshot" in md
    assert "AAPL" in md
    assert "Mode: `live`" in md


def test_format_account_snapshot_no_positions():
    summary = {"mode": "paper", "trading_base_url": PAPER_TRADING_URL}
    md = format_account_snapshot(summary, [])
    assert "No open positions" in md


def test_alpaca_data_source_manifest_never_includes_credentials():
    settings = AlpacaSettings(
        enabled=True,
        mode="live",
        api_key="topsecret",
        secret_key="alsosecret",
        use_for_market_data=True,
        use_for_account_snapshot=True,
    )
    manifest = alpaca_data_source_manifest(settings, used_for=["market_data"])
    serialized = json.dumps(manifest)
    assert "topsecret" not in serialized
    assert "alsosecret" not in serialized
    assert manifest["order_placement_active"] is False
    assert manifest["used_for"] == ["market_data"]


# --- vendor router integration ---------------------------------------------


def test_alpaca_registered_in_vendor_methods():
    from tradingagents.dataflows.interface import VENDOR_LIST, VENDOR_METHODS

    assert "alpaca" in VENDOR_LIST
    assert "alpaca" in VENDOR_METHODS["get_stock_data"]


def test_default_config_includes_safe_alpaca_block():
    from tradingagents.default_config import DEFAULT_CONFIG

    block = DEFAULT_CONFIG["alpaca"]
    # Safety contract: every flag that could enable live trading defaults False.
    assert block["enabled"] is False
    assert block["allow_order_placement"] is False
    assert block["use_for_market_data"] is False
    assert block["use_for_account_snapshot"] is False
    assert block["mode"] == "paper"
