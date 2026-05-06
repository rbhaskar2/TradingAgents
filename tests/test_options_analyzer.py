"""Unit tests for ``scaffold/options_analyzer.py``.

No network, no LLM, no real yfinance import — all chain data is
synthesized inline through a ``MockProvider``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = REPO_ROOT / "scaffold"
sys.path.insert(0, str(SCAFFOLD))

import options_analyzer as oa  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers / mock provider
# ---------------------------------------------------------------------------


def _quote(strike, mid, *, vol=200, oi=1500, iv=0.4, itm=False):
    """Helper: build an OptionQuote with bid/ask straddling the mid."""
    bid = max(0.0, mid - 0.05)
    ask = mid + 0.05
    return oa.OptionQuote(
        strike=float(strike),
        last_price=mid,
        bid=round(bid, 4),
        ask=round(ask, 4),
        mid=round(mid, 4),
        implied_vol=iv,
        volume=vol,
        open_interest=oi,
        in_the_money=itm,
        contract_symbol=None,
    )


class MockProvider:
    """A controllable in-memory provider used by every test in this file."""

    def __init__(
        self,
        *,
        expirations=("2026-05-15", "2026-05-22", "2026-06-19"),
        underlying=500.0,
        calls=None,
        puts=None,
    ):
        self.name = "mock"
        self._expirations = list(expirations)
        self._underlying = underlying
        self._calls = calls if calls is not None else [
            _quote(490, 15.0, vol=400, oi=2000),
            _quote(500, 9.0,  vol=900, oi=3000),
            _quote(510, 4.5,  vol=600, oi=1800),
            _quote(520, 2.0,  vol=300, oi=1200),
            _quote(530, 0.8,  vol=150, oi=600),
        ]
        self._puts = puts if puts is not None else [
            _quote(470, 1.0,  vol=200, oi=1100),
            _quote(480, 2.5,  vol=350, oi=1400),
            _quote(490, 5.5,  vol=500, oi=1900),
            _quote(500, 9.5,  vol=700, oi=2200),
            _quote(510, 15.0, vol=400, oi=1700),
        ]

    def list_expirations(self, ticker):
        return list(self._expirations)

    def get_underlying_price(self, ticker):
        return self._underlying

    def get_chain(self, ticker, expiration):
        return oa.OptionsChain(
            ticker=ticker, expiration=expiration,
            calls=list(self._calls), puts=list(self._puts),
        )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestValidation:
    def test_validate_ticker_uppercases(self):
        assert oa.validate_ticker("nvda") == "NVDA"

    @pytest.mark.parametrize("bad", [
        "", " ", ".", "..", "AB CD", "AB/CD", "AB\\CD", "AB\x00",
        None, 123, "x" * 64,
    ])
    def test_validate_ticker_rejects_garbage(self, bad):
        with pytest.raises(ValueError):
            oa.validate_ticker(bad)

    def test_validate_expiration_nearest(self):
        assert oa.validate_expiration("nearest") == "nearest"
        assert oa.validate_expiration("NEAREST") == "nearest"

    def test_validate_expiration_iso_date(self):
        assert oa.validate_expiration("2026-06-19") == "2026-06-19"

    @pytest.mark.parametrize("bad", [
        "2026/06/19", "06-19-2026", "2026-13-01", "2026-02-30",
        "next-friday", "", None,
    ])
    def test_validate_expiration_rejects_garbage(self, bad):
        with pytest.raises(ValueError):
            oa.validate_expiration(bad)

    def test_validate_strategies_default_is_all(self):
        assert oa.validate_strategies(None) == list(oa.ALLOWED_STRATEGIES)
        assert oa.validate_strategies("") == list(oa.ALLOWED_STRATEGIES)

    def test_validate_strategies_csv(self):
        out = oa.validate_strategies("covered_call,cash_secured_put")
        assert out == ["covered_call", "cash_secured_put"]

    def test_validate_strategies_dashes_normalized(self):
        out = oa.validate_strategies("covered-call,unusual-activity")
        assert out == ["covered_call", "unusual_activity"]

    def test_validate_strategies_rejects_unknown(self):
        with pytest.raises(ValueError):
            oa.validate_strategies("iron_condor,covered_call")


# ---------------------------------------------------------------------------
# Expiration selection
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestPickExpiration:
    def test_nearest_after_as_of(self):
        exps = ["2026-04-01", "2026-05-15", "2026-06-19"]
        assert oa.pick_expiration(exps, "nearest", "2026-05-05") == "2026-05-15"

    def test_nearest_falls_back_to_earliest_when_all_past(self):
        exps = ["2024-01-01", "2024-02-01"]
        # All in the past — should still pick something so the user
        # gets a clear "no future expirations" outcome via warnings.
        assert oa.pick_expiration(exps, "nearest", "2026-05-05") == "2024-01-01"

    def test_explicit_match(self):
        exps = ["2026-05-15", "2026-06-19"]
        assert oa.pick_expiration(exps, "2026-06-19", "2026-05-05") == "2026-06-19"

    def test_explicit_falls_back_to_closest(self):
        exps = ["2026-05-15", "2026-06-19"]
        # 2026-05-30 isn't listed; closest by day-distance is 2026-05-15
        # (15 days away) vs 2026-06-19 (20 days away).
        assert oa.pick_expiration(exps, "2026-05-30", "2026-05-05") == "2026-05-15"

    def test_empty_returns_none(self):
        assert oa.pick_expiration([], "nearest", "2026-05-05") is None


# ---------------------------------------------------------------------------
# Expected move
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestExpectedMove:
    def test_default_method_is_mean_abs_normal(self):
        """Phase-0 hardening: default coefficient is sqrt(2/pi), the
        mean-absolute-move scale under a normal-returns model. The
        legacy hard-coded 0.85 chat-room number is no longer the
        default."""
        import math

        atm_call = _quote(500, 10.0)
        atm_put = _quote(500, 10.0)
        em = oa.expected_move_from_straddle(500.0, atm_call, atm_put, 30)
        assert em is not None
        expected = math.sqrt(2.0 / math.pi) * 20.0
        assert abs(em["expected_move_abs"] - round(expected, 4)) < 1e-3
        assert abs(em["coefficient"] - math.sqrt(2.0 / math.pi)) < 1e-6
        assert em["method"] == "mean_abs_normal"
        # Formula must be in the result for traceability in JSON / MD.
        assert "sqrt(2" in em["formula"]
        assert em["is_heuristic"] is True
        assert em["days_to_expiration"] == 30

    def test_rule_of_thumb_85_method_still_available(self):
        atm_call = _quote(500, 10.0)
        atm_put = _quote(500, 10.0)
        em = oa.expected_move_from_straddle(
            500.0, atm_call, atm_put, 30, method="rule_of_thumb_85",
        )
        assert em is not None
        assert abs(em["expected_move_abs"] - 17.0) < 1e-9
        assert em["coefficient"] == 0.85
        assert em["method"] == "rule_of_thumb_85"
        # Range = 500 ± 17 under the legacy method.
        assert abs(em["lower"] - 483.0) < 1e-9
        assert abs(em["upper"] - 517.0) < 1e-9

    def test_unknown_method_falls_back_to_default(self):
        em = oa.expected_move_from_straddle(
            500.0, _quote(500, 10), _quote(500, 10), 30,
            method="not_a_method",
        )
        assert em is not None
        assert em["method"] == "not_a_method"  # we record what was asked
        # Coefficient came from the default, so the magnitude matches.
        assert abs(em["coefficient"] - oa.EXPECTED_MOVE_COEFF_NORMAL) < 1e-6

    def test_returns_none_when_inputs_missing(self):
        assert oa.expected_move_from_straddle(None, _quote(500, 10), _quote(500, 10), 30) is None
        assert oa.expected_move_from_straddle(500, None, _quote(500, 10), 30) is None
        bad = oa.OptionQuote(strike=500, last_price=None, bid=None, ask=None,
                             mid=None, implied_vol=None, volume=None,
                             open_interest=None)
        assert oa.expected_move_from_straddle(500.0, bad, _quote(500, 10), 30) is None


# ---------------------------------------------------------------------------
# ATM detection
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestAtm:
    def test_finds_common_strike(self):
        chain = oa.OptionsChain(
            ticker="X", expiration="2026-05-15",
            calls=[_quote(490, 15), _quote(500, 9), _quote(510, 4.5)],
            puts=[_quote(490, 5.5), _quote(500, 9.5), _quote(510, 15)],
        )
        strike, c, p = oa.find_atm(chain, 502.0)
        assert strike == 500
        assert c is not None and p is not None
        assert c.strike == 500
        assert p.strike == 500

    def test_underlying_none(self):
        chain = oa.OptionsChain(ticker="X", expiration="X",
                                calls=[_quote(500, 5)], puts=[_quote(500, 5)])
        assert oa.find_atm(chain, None) == (None, None, None)


# ---------------------------------------------------------------------------
# Candidate scoring
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestCoveredCall:
    def test_only_otm_candidates_returned(self):
        chain = oa.OptionsChain(
            ticker="X", expiration="2026-05-15",
            calls=[
                _quote(490, 15), _quote(500, 9),  # ITM / ATM — must drop
                _quote(510, 4.5), _quote(520, 2.0), _quote(530, 0.8),
            ],
            puts=[],
        )
        cc = oa.covered_call_candidates(chain, underlying=500.0,
                                        days_to_expiration=10, top_n=10)
        assert all(c.strike > 500 for c in cc)
        assert {c.strike for c in cc} == {510, 520, 530}

    def test_yield_math(self):
        chain = oa.OptionsChain(
            ticker="X", expiration="2026-05-15",
            calls=[_quote(550, 5.0)], puts=[],
        )
        [cc] = oa.covered_call_candidates(chain, underlying=500.0,
                                          days_to_expiration=30, top_n=5)
        # premium yield = 5 / 500 = 1.0%
        assert abs(cc.premium_yield_pct - 1.0) < 1e-6
        # annualized = 1.0 * 365/30
        assert abs(cc.annualized_yield_pct - 1.0 * 365 / 30) < 1e-2
        # breakeven = 500 - 5 = 495
        assert cc.breakeven == 495.0
        # OTM = (550-500)/500 = 10.0%
        assert abs(cc.distance_otm_pct - 10.0) < 1e-6

    def test_close_otm_warns_about_capped_upside(self):
        chain = oa.OptionsChain(
            ticker="X", expiration="2026-05-15",
            calls=[_quote(505, 4.0)], puts=[],
        )
        [cc] = oa.covered_call_candidates(chain, underlying=500.0,
                                          days_to_expiration=10, top_n=5)
        assert any("OTM" in w and "upside" in w for w in cc.warnings)

    def test_empty_when_no_underlying(self):
        chain = oa.OptionsChain(ticker="X", expiration="X",
                                calls=[_quote(550, 5)], puts=[])
        assert oa.covered_call_candidates(chain, underlying=None,
                                          days_to_expiration=10) == []


@pytest.mark.unit
class TestCandidateRankingPhase0:
    """Phase-0 hardening: annualized yield must NOT be the primary sort
    key. Two candidates where one has a high annualized yield but
    illiquid / wide spreads / very short DTE should NOT outrank a
    well-liquid, sane-DTE candidate just because its annualized yield is
    larger."""

    def test_short_dated_high_yield_does_not_outrank_quality(self):
        # 3-DTE 'lottery' call: tasty premium for the term but illiquid
        # and a wide quoted spread → annualised yield is huge but the
        # contract is junk. Premium 4.0 / 3 DTE / underlying 500 →
        # premium_yield 0.8% → annualised 0.8 * 365/3 ≈ 97%.
        bad = oa.OptionQuote(
            strike=510, last_price=4.0, bid=3.5, ask=4.5, mid=4.0,
            implied_vol=2.5, volume=2, open_interest=5, in_the_money=False,
        )
        # 30-DTE solid covered-call candidate: lower annualised yield
        # (~30%) but excellent liquidity and tight spread.
        good = oa.OptionQuote(
            strike=515, last_price=2.5, bid=2.45, ask=2.55, mid=2.50,
            implied_vol=0.32, volume=900, open_interest=2500,
            in_the_money=False,
        )
        chain_bad = oa.OptionsChain(ticker="X", expiration="X",
                                    calls=[bad], puts=[])
        [bad_cand] = oa.covered_call_candidates(
            chain_bad, underlying=500.0, days_to_expiration=3, top_n=5,
        )
        chain_good = oa.OptionsChain(ticker="X", expiration="X",
                                     calls=[good], puts=[])
        [good_cand] = oa.covered_call_candidates(
            chain_good, underlying=500.0, days_to_expiration=30, top_n=5,
        )
        # The short-dated junk has a higher annualised yield...
        assert bad_cand.annualized_yield_pct > good_cand.annualized_yield_pct
        # ...but the quality candidate must score higher overall.
        assert good_cand.composite_score > bad_cand.composite_score

    def test_short_dated_yield_warning_is_emitted(self):
        # 5-DTE call with very high implied annualized yield → expect
        # the explicit "annualized yield is misleading" warning.
        chain = oa.OptionsChain(
            ticker="X", expiration="X",
            calls=[_quote(550, 10.0, vol=200, oi=500)], puts=[],
        )
        [c] = oa.covered_call_candidates(
            chain, underlying=500.0, days_to_expiration=5, top_n=5,
        )
        assert c.annualized_yield_pct >= 50.0
        assert any("misleading" in w for w in c.warnings)

    def test_score_components_are_recorded(self):
        chain = oa.OptionsChain(
            ticker="X", expiration="X",
            calls=[_quote(515, 2.5, vol=900, oi=2500, iv=0.32)], puts=[],
        )
        [c] = oa.covered_call_candidates(
            chain, underlying=500.0, days_to_expiration=30, top_n=5,
        )
        for k in ("liquidity", "premium_yield", "moneyness",
                  "spread_tightness", "dte_preference",
                  "iv_context", "annualized_tiebreak", "total"):
            assert k in c.score_components, f"missing component: {k}"
        # Composite score is bounded.
        assert 0.0 <= c.composite_score <= 100.0


@pytest.mark.unit
class TestCashSecuredPut:
    def test_only_otm_candidates_returned(self):
        chain = oa.OptionsChain(
            ticker="X", expiration="2026-05-15",
            calls=[],
            puts=[
                _quote(530, 35), _quote(510, 15),  # ITM — drop
                _quote(490, 5.5), _quote(480, 2.5), _quote(470, 1.0),
            ],
        )
        csp = oa.cash_secured_put_candidates(
            chain, underlying=500.0, days_to_expiration=10, top_n=10,
        )
        assert all(p.strike < 500 for p in csp)
        assert {p.strike for p in csp} == {490, 480, 470}

    def test_yield_math_against_strike(self):
        # CSP premium yield is mid/strike (cash collateral),
        # NOT mid/underlying (that would understate the actual yield
        # when the strike is well below spot).
        chain = oa.OptionsChain(
            ticker="X", expiration="2026-05-15",
            calls=[], puts=[_quote(450, 4.5)],
        )
        [csp] = oa.cash_secured_put_candidates(
            chain, underlying=500.0, days_to_expiration=30, top_n=5,
        )
        # 4.5 / 450 = 1.0%
        assert abs(csp.premium_yield_pct - 1.0) < 1e-6
        # breakeven = strike - premium = 445.5
        assert csp.breakeven == 445.5


# ---------------------------------------------------------------------------
# Totals / put-call ratio
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestTotals:
    def test_put_call_ratios(self):
        chain = oa.OptionsChain(
            ticker="X", expiration="2026-05-15",
            calls=[_quote(500, 5, vol=100, oi=200)],
            puts=[_quote(500, 5, vol=300, oi=400)],
        )
        t = oa.compute_totals(chain)
        assert t["put_call_volume_ratio"] == 3.0
        assert t["put_call_oi_ratio"] == 2.0

    def test_zero_calls_no_ratio(self):
        chain = oa.OptionsChain(
            ticker="X", expiration="X",
            calls=[_quote(500, 5, vol=0, oi=0)],
            puts=[_quote(500, 5, vol=10, oi=10)],
        )
        t = oa.compute_totals(chain)
        assert t["put_call_volume_ratio"] is None
        assert t["put_call_oi_ratio"] is None


# ---------------------------------------------------------------------------
# Unusual activity
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestUnusualActivity:
    def test_high_vol_low_oi_flagged(self):
        chain = oa.OptionsChain(
            ticker="X", expiration="X",
            calls=[
                _quote(500, 5, vol=600, oi=10),    # ratio 60 - flagged
                _quote(510, 3, vol=50, oi=10),     # under min volume - skip
                _quote(520, 1, vol=600, oi=600),   # ratio 1 - skip
            ],
            puts=[
                _quote(490, 5, vol=2000, oi=0),    # OI=0, fresh open flow
            ],
        )
        flags = oa.unusual_activity_flags(chain)
        sides = {(f.side, f.strike) for f in flags}
        assert ("call", 500) in sides
        assert ("put", 490) in sides
        # The OI=0 flag has the special infinite-ratio sentinel.
        zero_oi = next(f for f in flags if f.side == "put" and f.strike == 490)
        assert zero_oi.vol_oi_ratio == -1.0


# ---------------------------------------------------------------------------
# Liquidity score / spread warnings
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestLiquidity:
    def test_score_in_range(self):
        q = _quote(500, 5, vol=1000, oi=2000)
        assert 0 <= oa.liquidity_score(q, 30) <= 100

    def test_wide_spread_warns(self):
        # 10/12 mid, 8 bid, 14 ask — spread = 6 / 12 = 50%
        q = oa.OptionQuote(strike=500, last_price=12, bid=8.0, ask=14.0,
                           mid=11.0, implied_vol=0.4, volume=100,
                           open_interest=200)
        warns = oa.spread_warnings(q)
        assert any("wide" in w for w in warns)

    def test_zero_volume_warns(self):
        q = _quote(500, 5, vol=0, oi=200)
        assert any("zero" in w.lower() for w in oa.spread_warnings(q))


# ---------------------------------------------------------------------------
# Orchestrator + rendering
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestAnalyze:
    def test_full_run_with_mock_provider(self):
        result = oa.analyze("nvda", expiration="nearest", as_of="2026-05-05",
                            provider=MockProvider())
        assert result.ticker == "NVDA"
        assert result.selected_expiration == "2026-05-15"
        assert result.underlying_price == 500.0
        assert result.atm_strike == 500
        assert result.expected_move is not None
        assert len(result.covered_calls) > 0
        assert len(result.cash_secured_puts) > 0
        assert result.data_ok is True

    def test_unknown_ticker_data_unavailable(self):
        class Empty:
            name = "empty"

            def list_expirations(self, t):
                return []

            def get_underlying_price(self, t):
                return None

            def get_chain(self, t, e):
                return oa.OptionsChain(ticker=t, expiration=e,
                                       calls=[], puts=[])

        result = oa.analyze("ZZZZ", provider=Empty())
        assert result.data_ok is False
        assert result.selected_expiration is None
        assert result.expected_move is None
        # Markdown surfaces the data-unavailable banner.
        md = oa.render_markdown(result)
        assert "data unavailable" in md.lower()

    def test_strategy_subset(self):
        result = oa.analyze(
            "X", as_of="2026-05-05",
            provider=MockProvider(),
            strategies=["covered_call"],
        )
        assert result.strategies_run == ["covered_call"]
        assert result.expected_move is None  # not requested
        assert result.unusual == []
        assert len(result.covered_calls) > 0
        assert result.cash_secured_puts == []

    def test_explicit_expiration_not_listed_warns(self):
        result = oa.analyze(
            "X", as_of="2026-05-05",
            expiration="2026-05-30",
            provider=MockProvider(),
        )
        assert result.selected_expiration == "2026-05-22"
        assert any("falling back" in w for w in result.warnings)


@pytest.mark.unit
class TestRendering:
    def test_markdown_has_required_sections(self):
        result = oa.analyze("X", as_of="2026-05-05", provider=MockProvider())
        md = oa.render_markdown(result)
        for header in (
            "# Options Analyzer — X",
            "## Summary",
            "## At-the-Money Snapshot",
            "## Expected Move",
            "## Chain Totals",
            "## Liquidity",
            "## Covered-Call Candidates",
            "## Cash-Secured-Put Candidates",
            "## Unusual-Activity Flags",
        ):
            assert header in md, f"missing section: {header}"
        # Compliance footer.
        assert "No trades placed" in md
        assert "research only" in md.lower()

    def test_json_is_strict(self):
        result = oa.analyze("X", as_of="2026-05-05", provider=MockProvider())
        payload = json.loads(oa.render_json(result))
        assert payload["schema"] == "options-analyzer/v1"
        assert payload["ticker"] == "X"
        assert payload["selected_expiration"] == "2026-05-15"
        assert "covered_calls" in payload
        assert "cash_secured_puts" in payload
        # NaN must be scrubbed → None / null.
        assert "NaN" not in oa.render_json(result)


# ---------------------------------------------------------------------------
# CLI helper / file I/O
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRunCli:
    def test_writes_files_and_returns_summary(self, tmp_path: Path):
        out = oa.run_cli(
            "NVDA", tmp_path,
            expiration="nearest",
            strategies=list(oa.ALLOWED_STRATEGIES),
            provider=MockProvider(),
            top_n=3,
        )
        assert out["ok"] is True
        md_path = Path(out["md_path"])
        json_path = Path(out["json_path"])
        assert md_path.exists() and md_path.read_text(encoding="utf-8")
        # JSON must be parseable.
        data = json.loads(json_path.read_text(encoding="utf-8"))
        assert data["ticker"] == "NVDA"
        assert out["summary"]["data_ok"] is True

    def test_no_data_returns_data_unavailable(self, tmp_path: Path):
        class Dead:
            name = "dead"

            def list_expirations(self, t):
                return []

            def get_underlying_price(self, t):
                return None

            def get_chain(self, t, e):
                return oa.OptionsChain(ticker=t, expiration=e,
                                       calls=[], puts=[])

        out = oa.run_cli("ZZZZ", tmp_path, provider=Dead())
        assert out["summary"]["data_ok"] is False
        md = Path(out["md_path"]).read_text(encoding="utf-8")
        assert "data unavailable" in md.lower()


# ---------------------------------------------------------------------------
# CLI integration with run_one_go.py
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRunOneGoIntegration:
    def test_parser_includes_options_subcommand(self):
        sys.path.insert(0, str(SCAFFOLD))
        import run_one_go

        parser = run_one_go.build_parser()
        args = parser.parse_args([
            "options", "NVDA",
            "--expiration", "nearest",
            "--strategy", "covered_call,cash_secured_put",
        ])
        assert args.command == "options"
        assert args.ticker == "NVDA"
        assert args.expiration == "nearest"
        assert args.strategy == "covered_call,cash_secured_put"

    def test_cmd_options_writes_output(self, tmp_path: Path, monkeypatch):
        sys.path.insert(0, str(SCAFFOLD))
        import run_one_go

        # Patch the analyzer's default_provider so cmd_options runs
        # offline through MockProvider.
        import options_analyzer as oa_mod
        monkeypatch.setattr(oa_mod, "default_provider",
                            lambda: MockProvider())

        ns = type("Ns", (), {})()
        ns.ticker = "NVDA"
        ns.expiration = "nearest"
        ns.strategy = "covered_call,unusual_activity"
        ns.output_dir = str(tmp_path)
        ns.top_n = 5
        ns.title = None

        rc = run_one_go.cmd_options(ns)
        assert rc == 0
        md_files = list(tmp_path.glob("options_analyzer_NVDA_*.md"))
        assert md_files, "expected an .md report under output_dir"


# ---------------------------------------------------------------------------
# Web UI integration — pure unit-level (no socket)
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestWebAppIntegration:
    def test_options_in_allowed_modes(self):
        sys.path.insert(0, str(SCAFFOLD))
        import web_app

        assert "options" in web_app._ALLOWED_MODES

    def test_build_command_options_mode(self, tmp_path: Path):
        sys.path.insert(0, str(SCAFFOLD))
        import web_app

        cmd = web_app.build_command(
            {
                "mode": "options",
                "depth": "lite",
                "provider": "ollama",
                "trade_date": "2026-05-05",
                "deep_model": "gpt-oss:20b",
                "quick_model": "gpt-oss:20b",
                "dry_run": False,
                "tickers": ["NVDA"],
                "language": "English",
                "language_guard": "warn",
                "expiration": "2026-06-19",
                "strategies": ["covered_call", "cash_secured_put"],
            },
            csv_path=None,
            output_dir=tmp_path,
        )
        # Sub-command name and ticker land before the flag list.
        assert "options" in cmd
        assert "NVDA" in cmd
        # Expiration and strategy flags are forwarded to run_one_go.
        assert "--expiration" in cmd
        assert "2026-06-19" in cmd
        assert "--strategy" in cmd
        assert "covered_call,cash_secured_put" in cmd

    def test_build_command_options_rejects_multi_ticker(self, tmp_path: Path):
        sys.path.insert(0, str(SCAFFOLD))
        import web_app

        with pytest.raises(ValueError, match="exactly one ticker"):
            web_app.build_command(
                {
                    "mode": "options",
                    "depth": "lite",
                    "provider": "ollama",
                    "trade_date": "2026-05-05",
                    "deep_model": "gpt-oss:20b",
                    "quick_model": "gpt-oss:20b",
                    "dry_run": False,
                    "tickers": ["NVDA", "AAPL"],
                    "language": "English",
                    "language_guard": "warn",
                    "expiration": "nearest",
                    "strategies": [],
                },
                csv_path=None,
                output_dir=tmp_path,
            )

    def test_build_command_options_rejects_bad_expiration(self, tmp_path: Path):
        sys.path.insert(0, str(SCAFFOLD))
        import web_app

        with pytest.raises(ValueError, match="invalid expiration"):
            web_app.build_command(
                {
                    "mode": "options",
                    "depth": "lite",
                    "provider": "ollama",
                    "trade_date": "2026-05-05",
                    "deep_model": "gpt-oss:20b",
                    "quick_model": "gpt-oss:20b",
                    "dry_run": False,
                    "tickers": ["NVDA"],
                    "language": "English",
                    "language_guard": "warn",
                    "expiration": "next-friday",
                    "strategies": [],
                },
                csv_path=None,
                output_dir=tmp_path,
            )

    def test_build_command_options_rejects_bad_strategy(self, tmp_path: Path):
        sys.path.insert(0, str(SCAFFOLD))
        import web_app

        with pytest.raises(ValueError, match="invalid options strategy"):
            web_app.build_command(
                {
                    "mode": "options",
                    "depth": "lite",
                    "provider": "ollama",
                    "trade_date": "2026-05-05",
                    "deep_model": "gpt-oss:20b",
                    "quick_model": "gpt-oss:20b",
                    "dry_run": False,
                    "tickers": ["NVDA"],
                    "language": "English",
                    "language_guard": "warn",
                    "expiration": "nearest",
                    "strategies": ["iron_condor"],
                },
                csv_path=None,
                output_dir=tmp_path,
            )

    def test_index_page_shows_options_mode(self):
        sys.path.insert(0, str(SCAFFOLD))
        import web_app

        # The static template embeds the mode <option>; a smoke check
        # is enough — the value-attribute equality keeps the JS in
        # lockstep with the Python ALLOWED_MODES set.
        assert 'value="options"' in web_app.INDEX_HTML
