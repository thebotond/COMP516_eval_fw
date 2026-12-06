"""Temporary compatibility shims for older third-party research implementations.

The libraries `arfpy==0.1.1` and `ganblr==0.1.3` reference NumPy names
removed in NumPy 2. Do not modify NumPy or installed package source files.
Apply these shims **before importing** the affected library.
"""
from __future__ import annotations

import numpy as np


def prepare_legacy_numpy() -> None:
    """Restore legacy NumPy aliases referenced by the tested packages.

    This is a workaround for obsolete third-party APIs, not an assurance of
    numerical equivalence across all versions. Record it in your experiment
    metadata and remove when dependencies are updated.
    """
    if "in1d" not in np.__dict__:
        np.in1d = np.isin  # type: ignore[attr-defined]
    if "NaN" not in np.__dict__:
        np.NaN = np.nan  # type: ignore[attr-defined]
    if "NINF" not in np.__dict__:
        np.NINF = -np.inf  # type: ignore[attr-defined]
    if "PINF" not in np.__dict__:
        np.PINF = np.inf  # type: ignore[attr-defined]


def get_arf_class():
    """Return the ARF class after applying the NumPy compatibility shim."""
    prepare_legacy_numpy()
    from arfpy.arf import arf

    return arf


def get_ganblrpp_class():
    """Return GANBLR++ with NumPy and pgmpy compatibility shims.

    The old implementation imports deprecated `pgmpy.models.BayesianNetwork`.
    Redirect only this implementation's global alias to the supported
    `DiscreteBayesianNetwork`; do not monkeypatch pgmpy itself.
    """
    import importlib

    prepare_legacy_numpy()
    from pgmpy.models import DiscreteBayesianNetwork

    legacy_ganblr_module = importlib.import_module("ganblr.models.ganblr")
    legacy_ganblr_module.BayesianNetwork = DiscreteBayesianNetwork
    from ganblr.models import GANBLRPP

    return GANBLRPP
