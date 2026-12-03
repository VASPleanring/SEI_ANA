"""Accumulated MD + kMC clock (v6.24): the only time axis of the paper figures.

t_clock = MD time + sum of the kMC waiting times tau of all kMC steps before that moment (evolution_summary.json,
kmc_events[].tau_ns, inserted after simulator stage s). Plotted on u = log10(1 + t_clock / 1 ps): linear near 0, logarithmic above, so curves start at (0, 0).

Averaging over the trajectories of an electrolyte on the clock:
  * every trajectory is interpolated linearly inside an MD segment and held constant across a kMC waiting time
    (the system sits in the state reached at the end of the previous MD segment) - no ramps across the jump;
    the SEI thickness of every trajectory starts at (0, 0);
  * a trajectory contributes only up to its own end (no extrapolation);
  * the group mean is drawn only where at least max(min_cases, ceil(min_case_frac * n_trajectories)) trajectories
    cover the clock time: the late tail in which one or two long trajectories remain is cut (their curves alone
    are not a group statistic and a drop-out of trajectories shifts the mean);
  * the mean is Gaussian-smoothed along log10 t (clock_smooth decades).
Checks (p3_clock_cases.csv, diagnostics): end of every trajectory on the clock, largest tau, deviation of every
trajectory from the mean of the others (in units of their SD), the trajectories that remain in the cut tail.
Tables: p3_clock_series.csv (quantity, group, u_clock, t_clock_ps, mean, sd, n_cases), p3_clock_cases.csv,
p3_clock_case_curves.csv (SEI thickness of every trajectory on the clock, held values).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .smooth import nan_gauss


from ..clock import clock_info, fwd, hold_interp, inv  # noqa: F401  (one clock for the whole package)


def build_clock_tables(series, results, pc, src, groups):
    """series: [(quantity, group, case, md_times, values)]. Returns (series table, case table, clock maps)."""
    from .tables import _w
    maps, info = {}, {}
    for r in results:
        maps[r["name"]], info[r["name"]] = clock_info(r)
    us = [fwd(maps[c](t)) for _q, _g, c, t, _y in series if c in maps and len(t)]
    if not us:
        return pd.DataFrame(), pd.DataFrame(), maps, pd.DataFrame()
    step, sig = float(pc["clock_step"]), float(pc["clock_smooth"])
    hi = max(np.nanmax(u) for u in us)
    grid = np.arange(0.0, hi + step, step)              # from t = 0 (u = log10(1 + t / 1 ps))
    tgrid = inv(grid)
    ncase = {g: sum(r["group"] == g for r in results) for g in groups}
    rows, cases = [], []
    per = {}
    for q, g, c, t, y in series:
        if c in maps and len(t):
            # linear inside an MD segment, held across a kMC waiting time, no extrapolation
            per.setdefault((q, g), []).append((c, hold_interp(maps[c](t), y, tgrid)))
    for (q, g), cur in per.items():
        Y = np.vstack([y for _c, y in cur])
        n = np.isfinite(Y).sum(0)
        need = max(int(pc["min_cases"]), int(np.ceil(float(pc["min_case_frac"]) * ncase.get(g, len(cur)))))
        with np.errstate(all="ignore"):
            mu = np.where(n >= need, np.nanmean(Y, 0), np.nan)
            sd = np.where(n >= need, np.nanstd(Y, 0, ddof=1) if len(cur) > 1 else 0.0, np.nan)
        mu_s, sd_s = nan_gauss(mu, sig / step), nan_gauss(sd, sig / step)
        mu_s[~np.isfinite(mu)], sd_s[~np.isfinite(mu)] = np.nan, np.nan
        rows += [{"quantity": q, "group": g, "u_clock": u, "t_clock_ps": tt, "mean": a, "sd": b, "n_cases": int(k)}
                 for u, tt, a, b, k in zip(grid, tgrid, mu_s, sd_s, n) if np.isfinite(a)]
        cut = grid[np.isfinite(mu)].max() if np.isfinite(mu).any() else np.nan
        for i, (c, y) in enumerate(cur):            # deviation of each trajectory from the mean of the others
            others = np.delete(Y, i, 0)
            with np.errstate(all="ignore"):
                m_o, s_o = np.nanmean(others, 0), np.nanstd(others, 0, ddof=1)
            ok = np.isfinite(y) & (np.isfinite(others).sum(0) >= 2) & (s_o > 0)
            dev = float(np.nanmedian((y[ok] - m_o[ok]) / s_o[ok])) if ok.any() else np.nan
            tail = bool(np.isfinite(cut) and np.isfinite(y).any() and grid[np.isfinite(y)].max() > cut + step)
            cases.append({"quantity": q, "group": g, "case": c, "deviation_sd": dev, "in_cut_tail": tail,
                          "t_clock_cut_ps": float(inv(cut)) if np.isfinite(cut) else np.nan, **info[c]})
    curves = [{"group": g, "case": c, "u_clock": u, "t_clock_ps": tt, "z_sei_A": v} for (q, g), cur in per.items()
              if q == "SEI thickness" for c, y in cur for u, tt, v in zip(grid, tgrid, y) if np.isfinite(v)]
    S = _w(pd.DataFrame(rows), src, "p3_clock_series.csv")
    C = _w(pd.DataFrame(cases), src, "p3_clock_cases.csv")
    V = _w(pd.DataFrame(curves), src, "p3_clock_case_curves.csv")
    return S, C, maps, V


def fmt_clock(ps):
    """Readable clock time."""
    for f, u in ((1e9, "ms"), (1e6, "\u00b5s"), (1e3, "ns")):
        if ps >= f:
            return f"{ps / f:.3g} {u}"
    return f"{ps:.3g} ps"
