"""Repo-hygiene tests for the security/maintenance hardening.

These are intentionally cheap — they read a few text files at the repo
root and assert that the rules documented in ``SECURITY.md`` are
actually in place. They run with the rest of the offline test suite
(no network, no subprocess of the real CLI).
"""
from __future__ import annotations

from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.unit
class TestGitignoreCoversSensitivePaths:
    """Anything that could leak secrets or private portfolio data must be
    matched by the repo's .gitignore."""

    def setup_method(self) -> None:
        self.gi = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")

    @pytest.mark.parametrize("pattern", [
        ".env",
        "scaffold/runs/",
        "scaffold/uploads/",
        "*.log",
        "logs/",
        "secrets/",
        "credentials.json",
        "*.pem",
        "*.key",
        "onego_*.yaml",
        "CLAUDE.md",
    ])
    def test_pattern_present(self, pattern: str) -> None:
        # Each pattern must appear as its own line (allow leading slash
        # variants / trailing comments), not just as substring noise.
        lines = {l.strip() for l in self.gi.splitlines() if l.strip()
                 and not l.lstrip().startswith("#")}
        assert pattern in lines, f"missing .gitignore pattern: {pattern!r}"


@pytest.mark.unit
class TestEnvExampleIsSafe:
    """``.env.example`` must contain only placeholder names — no values."""

    def test_no_values_assigned(self) -> None:
        env = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
        for raw in env.splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            assert "=" in line, f"malformed line in .env.example: {raw!r}"
            key, _, value = line.partition("=")
            value = value.strip().strip('"').strip("'")
            assert value == "", (
                f".env.example must ship empty placeholders only — "
                f"line {raw!r} has a non-empty value."
            )
            assert key.strip().isidentifier() or "_" in key, (
                f"bad env var name in .env.example: {key!r}"
            )


@pytest.mark.unit
class TestMakefileMaintenanceTargets:
    """The maintenance helpers documented in scaffold/README.md must exist
    so users do not need to memorize raw rm commands."""

    def setup_method(self) -> None:
        self.mk = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")

    @pytest.mark.parametrize("target", [
        "status:",
        "clean-runs:",
        "clean-uploads:",
        "clean-all:",
        "secret-scan:",
    ])
    def test_target_declared(self, target: str) -> None:
        assert f"\n{target}" in self.mk, f"Makefile missing target: {target}"

    def test_targets_listed_in_phony(self) -> None:
        # Catch the "I added the rule but forgot .PHONY" mistake. Walk
        # every .PHONY: directive, including its backslash-continued
        # follow-on lines, and union the names declared.
        names: set[str] = set()
        in_phony = False
        for raw in self.mk.splitlines():
            line = raw.rstrip()
            if line.startswith(".PHONY:"):
                tail = line.split(":", 1)[1]
                in_phony = tail.endswith("\\")
                names.update(t for t in tail.rstrip("\\").split() if t)
                continue
            if in_phony:
                in_phony = line.endswith("\\")
                names.update(t for t in line.rstrip("\\").split() if t)
        for required in ("status", "clean-runs", "clean-uploads",
                         "clean-all", "secret-scan"):
            assert required in names, (
                f".PHONY missing target: {required}"
            )


@pytest.mark.unit
class TestSecurityMdExists:
    def test_security_md_lists_hard_guarantees(self) -> None:
        text = (REPO_ROOT / "SECURITY.md").read_text(encoding="utf-8")
        for needle in (
            "127.0.0.1",
            "allow_order_placement=False",
            "shell=True",
            "scaffold/uploads",
            ".env",
        ):
            assert needle in text, f"SECURITY.md missing {needle!r}"


@pytest.mark.unit
class TestNoShellTrueInRepoSubprocess:
    """Defense-in-depth: no production python under scaffold/ or
    tradingagents/ should use shell=True. (Tests are exempt — they may
    legitimately invoke shell helpers in their own context.)"""

    def test_no_shell_true_in_production_code(self) -> None:
        offenders: list[str] = []
        for sub in ("scaffold", "tradingagents", "cli"):
            root = REPO_ROOT / sub
            if not root.exists():
                continue
            for py in root.rglob("*.py"):
                text = py.read_text(encoding="utf-8", errors="replace")
                if "shell=True" in text or "shell = True" in text:
                    offenders.append(str(py.relative_to(REPO_ROOT)))
        assert not offenders, (
            f"shell=True found in production code: {offenders}"
        )
