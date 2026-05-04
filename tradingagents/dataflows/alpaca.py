"""Alpaca integration — read-only data + account snapshot.

This module is designed for SAFETY-FIRST usage:

  * It reads market data and account information from Alpaca via the public
    REST API. Any function that could place, cancel, or modify orders is
    intentionally NOT implemented here. Adding one in the future requires
    flipping ``alpaca.allow_order_placement`` to True in config AND adding
    explicit human confirmation outside the app — by design, this module
    will refuse to submit orders even when called.

  * Credentials are read from environment variables only. Preferred names
    are ``ALPACA_API_KEY`` / ``ALPACA_SECRET_KEY`` (alpaca-py defaults);
    the legacy header names ``APCA_API_KEY_ID`` / ``APCA_API_SECRET_KEY``
    are accepted as fallbacks. Nothing is logged.

  * Trading mode (paper vs live) is selected by config. The ``mode`` value
    determines the trading base URL:
      - paper -> https://paper-api.alpaca.markets
      - live  -> https://api.alpaca.markets

  * Market data uses https://data.alpaca.markets regardless of mode.

  * The implementation uses ``requests`` directly so no extra runtime
    dependency is needed. If ``alpaca-py`` is installed, callers can still
    use it independently — this module does not import it.

Education / research only — not financial advice.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Iterable, Mapping

import requests


# Default base URLs per the Alpaca documentation.
PAPER_TRADING_URL = "https://paper-api.alpaca.markets"
LIVE_TRADING_URL = "https://api.alpaca.markets"
MARKET_DATA_URL = "https://data.alpaca.markets"


class AlpacaConfigError(RuntimeError):
    """Raised when configuration is missing or inconsistent."""


class AlpacaAuthError(RuntimeError):
    """Raised when credentials are missing or rejected by Alpaca."""


class AlpacaOrderPlacementDisabled(RuntimeError):
    """Raised if any order-placement code path is reached.

    The repository never wires order placement; this exception exists so
    that any future caller who accidentally tries to place an order via
    this module fails loudly rather than silently sending it.
    """


@dataclass
class AlpacaSettings:
    """Resolved settings combining config + environment variables.

    Build via :func:`load_alpaca_settings`. Construct directly only in
    tests where you want to bypass env-var resolution.
    """

    enabled: bool = False
    mode: str = "paper"  # "paper" | "live"
    use_for_market_data: bool = False
    use_for_account_snapshot: bool = False
    allow_order_placement: bool = False  # NEVER auto-flipped by code.
    trading_base_url: str = PAPER_TRADING_URL
    market_data_base_url: str = MARKET_DATA_URL
    api_key: str | None = None
    secret_key: str | None = None
    # Where each of api_key / secret_key was sourced from, for debugging.
    credential_source: dict[str, str] = field(default_factory=dict)

    @property
    def has_credentials(self) -> bool:
        return bool(self.api_key and self.secret_key)

    def auth_headers(self) -> dict[str, str]:
        if not self.has_credentials:
            raise AlpacaAuthError(
                "Alpaca credentials missing. Set ALPACA_API_KEY and "
                "ALPACA_SECRET_KEY (or APCA_API_KEY_ID / "
                "APCA_API_SECRET_KEY) in your environment / .env file."
            )
        return {
            "APCA-API-KEY-ID": self.api_key,
            "APCA-API-SECRET-KEY": self.secret_key,
        }


def _resolve_credential(
    primary_env: str,
    fallback_env: str,
    env: Mapping[str, str],
) -> tuple[str | None, str]:
    """Return (value, source-tag) preferring primary env var over fallback."""
    val = env.get(primary_env)
    if val:
        return val, primary_env
    val = env.get(fallback_env)
    if val:
        return val, fallback_env
    return None, "missing"


def load_alpaca_settings(
    config: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> AlpacaSettings:
    """Build an :class:`AlpacaSettings` from config + env vars.

    ``config`` is the flat TradingAgents config dict. The Alpaca block
    lives under the ``"alpaca"`` key; if missing, defaults are used and
    ``enabled`` stays False.

    ``env`` defaults to ``os.environ`` and exists so tests can pass an
    explicit mapping.
    """
    if env is None:
        env = os.environ
    cfg_block: Mapping[str, Any] = {}
    if config is not None:
        raw = config.get("alpaca")
        if isinstance(raw, Mapping):
            cfg_block = raw

    mode = str(cfg_block.get("mode", "paper")).lower()
    if mode not in ("paper", "live"):
        raise AlpacaConfigError(
            f"alpaca.mode must be 'paper' or 'live', got {mode!r}"
        )

    default_trading_url = LIVE_TRADING_URL if mode == "live" else PAPER_TRADING_URL
    raw_trading_url = cfg_block.get("trading_base_url")
    trading_base_url = str(raw_trading_url) if raw_trading_url else default_trading_url
    raw_market_url = cfg_block.get("market_data_base_url")
    market_data_base_url = str(raw_market_url) if raw_market_url else MARKET_DATA_URL

    api_key, key_src = _resolve_credential(
        "ALPACA_API_KEY", "APCA_API_KEY_ID", env
    )
    secret_key, sec_src = _resolve_credential(
        "ALPACA_SECRET_KEY", "APCA_API_SECRET_KEY", env
    )

    return AlpacaSettings(
        enabled=bool(cfg_block.get("enabled", False)),
        mode=mode,
        use_for_market_data=bool(cfg_block.get("use_for_market_data", False)),
        use_for_account_snapshot=bool(
            cfg_block.get("use_for_account_snapshot", False)
        ),
        allow_order_placement=bool(
            cfg_block.get("allow_order_placement", False)
        ),
        trading_base_url=trading_base_url.rstrip("/"),
        market_data_base_url=market_data_base_url.rstrip("/"),
        api_key=api_key,
        secret_key=secret_key,
        credential_source={"api_key": key_src, "secret_key": sec_src},
    )


class AlpacaClient:
    """Thin REST wrapper for Alpaca read-only endpoints.

    The client is intentionally small. It does NOT expose any method that
    creates, replaces, or cancels orders. Callers wanting to add live
    trading must do so in a separate module guarded by both
    ``allow_order_placement`` and an explicit human-confirmation step.
    """

    DEFAULT_TIMEOUT = 15.0

    def __init__(
        self,
        settings: AlpacaSettings | None = None,
        *,
        session: Any | None = None,
        timeout: float | None = None,
    ):
        self.settings = settings or load_alpaca_settings()
        self._session = session or requests.Session()
        self._timeout = timeout if timeout is not None else self.DEFAULT_TIMEOUT

    # ---- internal helpers --------------------------------------------------

    def _get(self, base_url: str, path: str, params: Mapping[str, Any] | None = None) -> Any:
        url = f"{base_url}{path}"
        resp = self._session.get(
            url,
            headers=self.settings.auth_headers(),
            params=dict(params) if params else None,
            timeout=self._timeout,
        )
        if resp.status_code == 401 or resp.status_code == 403:
            raise AlpacaAuthError(
                f"Alpaca auth failed ({resp.status_code}) for {path}. "
                "Check API key / secret and that the key matches the "
                f"selected mode ({self.settings.mode})."
            )
        resp.raise_for_status()
        if not resp.content:
            return {}
        return resp.json()

    # ---- account / positions ----------------------------------------------

    def get_account(self) -> dict[str, Any]:
        """Return the raw account object.

        See https://docs.alpaca.markets/reference/getaccount-1
        """
        return self._get(self.settings.trading_base_url, "/v2/account")

    def get_positions(self) -> list[dict[str, Any]]:
        """Return open positions (may be empty)."""
        data = self._get(self.settings.trading_base_url, "/v2/positions")
        return list(data) if isinstance(data, list) else []

    def verify_connection(self) -> dict[str, Any]:
        """Read-only smoke test: returns sanitized account summary.

        Used by setup scripts and tests to confirm credentials work
        without dumping the full account payload (which contains some
        identifiers worth keeping out of logs).
        """
        acct = self.get_account()
        return {
            "account_number": acct.get("account_number"),
            "status": acct.get("status"),
            "currency": acct.get("currency"),
            "buying_power": acct.get("buying_power"),
            "cash": acct.get("cash"),
            "equity": acct.get("equity"),
            "pattern_day_trader": acct.get("pattern_day_trader"),
            "trading_blocked": acct.get("trading_blocked"),
            "account_blocked": acct.get("account_blocked"),
            "mode": self.settings.mode,
            "trading_base_url": self.settings.trading_base_url,
        }

    # ---- market data ------------------------------------------------------

    def get_latest_quote(self, symbol: str) -> dict[str, Any]:
        """Latest NBBO quote for ``symbol`` (equities)."""
        path = f"/v2/stocks/{symbol.upper()}/quotes/latest"
        return self._get(self.settings.market_data_base_url, path)

    def get_bars(
        self,
        symbol: str,
        start: str,
        end: str,
        timeframe: str = "1Day",
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """Historical OHLCV bars for ``symbol``.

        ``start`` / ``end`` are ISO-8601 dates (YYYY-MM-DD). ``timeframe``
        accepts Alpaca's vocabulary (``1Min``, ``5Min``, ``1Hour``, ``1Day``,
        ...). Pages are unrolled into a single list.
        """
        # Normalize plain YYYY-MM-DD to RFC-3339 timestamps Alpaca expects.
        start_iso = _to_rfc3339(start)
        end_iso = _to_rfc3339(end, end_of_day=True)

        bars: list[dict[str, Any]] = []
        page_token: str | None = None
        path = f"/v2/stocks/{symbol.upper()}/bars"
        while True:
            params: dict[str, Any] = {
                "start": start_iso,
                "end": end_iso,
                "timeframe": timeframe,
                "limit": limit,
                "adjustment": "all",
            }
            if page_token:
                params["page_token"] = page_token
            payload = self._get(self.settings.market_data_base_url, path, params=params)
            page_bars = payload.get("bars") or []
            if isinstance(page_bars, list):
                bars.extend(page_bars)
            page_token = payload.get("next_page_token")
            if not page_token:
                break
        return bars

    # ---- safety guard ------------------------------------------------------

    def submit_order(self, *_args: Any, **_kwargs: Any) -> None:  # pragma: no cover
        """Always raises — order placement is intentionally unsupported.

        Live order placement requires (a) ``allow_order_placement: true``
        in config AND (b) a separate, explicit human-confirmation flow.
        Neither is implemented here. Calling this method is therefore
        treated as a programming error, not a runtime fallthrough.
        """
        raise AlpacaOrderPlacementDisabled(
            "Order placement is intentionally not implemented in this "
            "module. Even with allow_order_placement=true, orders must "
            "go through a separate human-confirmation path."
        )


# ---- helpers -------------------------------------------------------------


def _to_rfc3339(date_str: str, *, end_of_day: bool = False) -> str:
    """Convert YYYY-MM-DD to an RFC-3339 timestamp Alpaca will accept.

    If ``date_str`` already contains a 'T', it is returned unchanged.
    """
    if "T" in date_str:
        return date_str
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    if end_of_day:
        dt = dt + timedelta(hours=23, minutes=59, seconds=59)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def format_account_snapshot(
    summary: Mapping[str, Any],
    positions: Iterable[Mapping[str, Any]] | None = None,
) -> str:
    """Render ``verify_connection()`` output (+ optional positions) as Markdown.

    Used by the scaffold to enrich reports with an account snapshot.
    """
    lines = ["# Alpaca account snapshot"]
    lines.append("")
    lines.append(
        "> Read-only snapshot. Order placement is disabled in this build."
    )
    lines.append("")
    lines.append(f"- Mode: `{summary.get('mode', 'unknown')}`")
    lines.append(f"- Trading base URL: `{summary.get('trading_base_url', 'unknown')}`")
    for label, key in (
        ("Account number", "account_number"),
        ("Status", "status"),
        ("Currency", "currency"),
        ("Equity", "equity"),
        ("Cash", "cash"),
        ("Buying power", "buying_power"),
        ("Pattern day trader", "pattern_day_trader"),
        ("Trading blocked", "trading_blocked"),
        ("Account blocked", "account_blocked"),
    ):
        if key in summary:
            lines.append(f"- {label}: {summary.get(key)}")

    if positions is not None:
        pos_list = list(positions)
        lines.append("")
        lines.append(f"## Open positions ({len(pos_list)})")
        if not pos_list:
            lines.append("")
            lines.append("_No open positions._")
        else:
            lines.append("")
            lines.append("| Symbol | Qty | Side | Avg entry | Market value | Unrealized P/L |")
            lines.append("| --- | --- | --- | --- | --- | --- |")
            for p in pos_list:
                lines.append(
                    "| {symbol} | {qty} | {side} | {entry} | {mv} | {pl} |".format(
                        symbol=p.get("symbol", "?"),
                        qty=p.get("qty", "?"),
                        side=p.get("side", "?"),
                        entry=p.get("avg_entry_price", "?"),
                        mv=p.get("market_value", "?"),
                        pl=p.get("unrealized_pl", "?"),
                    )
                )
    return "\n".join(lines).rstrip() + "\n"


def alpaca_data_source_manifest(
    settings: AlpacaSettings,
    used_for: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Provenance manifest for inclusion in run output.

    Records what Alpaca was used for, in which mode, and that order
    placement is disabled. Never includes credentials.
    """
    used = sorted(set(used_for or []))
    return {
        "provider": "alpaca",
        "enabled": settings.enabled,
        "mode": settings.mode,
        "trading_base_url": settings.trading_base_url,
        "market_data_base_url": settings.market_data_base_url,
        "use_for_market_data": settings.use_for_market_data,
        "use_for_account_snapshot": settings.use_for_account_snapshot,
        "allow_order_placement": settings.allow_order_placement,
        "order_placement_active": False,  # always — see AlpacaClient.submit_order
        "credential_source": dict(settings.credential_source),
        "used_for": used,
    }


# ---- vendor adapter ------------------------------------------------------


def get_stock_data_alpaca(
    symbol: str,
    start_date: str,
    end_date: str,
    *,
    settings: AlpacaSettings | None = None,
    client: AlpacaClient | None = None,
) -> str:
    """Vendor-compatible stock data fetcher backed by Alpaca bars.

    Returns a CSV string in the same shape ``get_YFin_data_online``
    produces, so it can be slotted into ``VENDOR_METHODS`` for the
    ``get_stock_data`` tool. Falls back to a clear error string (rather
    than raising) if Alpaca is misconfigured — that mirrors the yfinance
    handler's "no data found" behavior.
    """
    settings = settings or load_alpaca_settings()
    if not settings.has_credentials:
        return (
            f"Alpaca data unavailable for '{symbol}': credentials are not "
            "configured (set ALPACA_API_KEY / ALPACA_SECRET_KEY)."
        )
    client = client or AlpacaClient(settings)
    try:
        bars = client.get_bars(symbol, start_date, end_date, timeframe="1Day")
    except (AlpacaAuthError, AlpacaConfigError) as exc:
        return f"Alpaca data error for '{symbol}': {exc}"
    except requests.RequestException as exc:
        return f"Alpaca data error for '{symbol}': {exc}"

    if not bars:
        return (
            f"No Alpaca data found for symbol '{symbol}' between "
            f"{start_date} and {end_date}"
        )

    header = (
        f"# Stock data for {symbol.upper()} from {start_date} to {end_date} "
        f"(source: alpaca, mode: {settings.mode})\n"
        f"# Total records: {len(bars)}\n"
        f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    )
    csv_lines = ["Date,Open,High,Low,Close,Volume"]
    for bar in bars:
        # Alpaca returns timestamps like 2024-05-10T04:00:00Z; we keep the
        # date portion only to match yfinance CSV conventions.
        ts = str(bar.get("t", ""))
        date_part = ts.split("T", 1)[0] if ts else ""
        csv_lines.append(
            f"{date_part},{bar.get('o', '')},{bar.get('h', '')},"
            f"{bar.get('l', '')},{bar.get('c', '')},{bar.get('v', '')}"
        )
    return header + "\n".join(csv_lines) + "\n"
