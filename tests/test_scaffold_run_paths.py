"""Tests for scaffold/run.py path-display helpers.

These cover the regression where ``output_dir`` pointing outside the
repo (e.g. ``/tmp/tradingagents_portfolio_runs`` on macOS) caused
``Path.relative_to(REPO_ROOT)`` to raise ``ValueError`` and tank the
whole portfolio batch after the first ticker had already finished.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAFFOLD = REPO_ROOT / "scaffold"

sys.path.insert(0, str(SCAFFOLD))

import run as scaffold_run  # noqa: E402  — sys.path tweak above


def test_display_path_uses_relative_when_inside_repo():
    inside = scaffold_run.REPO_ROOT / "scaffold" / "runs" / "AAPL.json"
    assert scaffold_run._display_path(inside) == str(
        Path("scaffold") / "runs" / "AAPL.json"
    )


def test_display_path_falls_back_to_absolute_when_outside_repo(tmp_path):
    outside = tmp_path / "AAPL_2026-05-01_20260502T201904Z.json"
    # tmp_path is guaranteed not to be under REPO_ROOT.
    assert scaffold_run._display_path(outside) == str(outside)


def test_display_path_handles_repo_root_itself():
    # Edge case: the path *is* the repo root.
    assert scaffold_run._display_path(scaffold_run.REPO_ROOT) == "."


def test_display_path_does_not_raise_for_unrelated_absolute_path():
    # The original bug: a string-formatted print crashed with
    # ValueError. Make sure the helper swallows it cleanly.
    weird = Path("/Users/someone/elsewhere/AAPL.json")
    # Must not raise.
    out = scaffold_run._display_path(weird)
    assert out == str(weird)
