"""Smoke tests for the AXIOM package installation."""

from importlib.metadata import version

import axiom


def test_package_installation() -> None:
    """Verify that AXIOM imports and has distribution metadata."""
    assert axiom.__name__ == "axiom"
    assert version("axiom-arc")
