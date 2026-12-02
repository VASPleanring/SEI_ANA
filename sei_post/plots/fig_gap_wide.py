"""Wider first column gaps of the reaction networks (v6.17).

fig_network._col_gaps() filters the YAML network block through NETWORK_STYLE_DEFAULTS, so keys that are not in that
dictionary never reach it. This module wraps _col_gaps() and reads the raw network block:

    col_gap_wide_n    the first n column gaps are at least col_gap_wide_mm wide (0 = off, default)
    col_gap_wide_mm   minimum width (mm) of those gaps

With col_gap_wide_n = 0 the wrapper returns exactly what _col_gaps() returns. Importing this module installs the
wrapper (idempotent). The wrapped function is looked up as a module global by _geometry(), so every network figure
drawn afterwards uses it: Fig3_network_<scope>, the Fig3 pages of the union key figure, and the formation tree
through the same geometry.
"""
from __future__ import annotations

from . import fig_network as _fn

_MM = 1 / 25.4
_ORIGINAL = getattr(_fn, "_col_gaps", None)


def _col_gaps_wide(nL, ncfg, free_in):
    gaps = _ORIGINAL(nL, ncfg, free_in)
    try:
        wn = int(ncfg.get("col_gap_wide_n", 0) or 0)
        wm = float(ncfg.get("col_gap_wide_mm", 0.0) or 0.0)
    except (AttributeError, TypeError, ValueError):
        return gaps
    if wn <= 0 or wm <= 0 or not gaps:
        return gaps
    out = list(gaps)
    for k in range(min(wn, len(out))):
        out[k] = max(out[k], wm * _MM)
    return out


if _ORIGINAL is None:
    print("[gaps] fig_network._col_gaps not found: col_gap_wide_n / col_gap_wide_mm have no effect")
elif not getattr(_fn._col_gaps, "_wide_wrapper", False):
    _col_gaps_wide._wide_wrapper = True
    _fn._col_gaps = _col_gaps_wide
