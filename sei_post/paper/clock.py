"""Accumulated MD + kMC clock (v6.24): the only time axis of the paper figures.

t_clock = MD time + sum of the kMC waiting times tau of all kMC steps before that moment (evolution_summary.json,
kmc_events[].tau_ns, inserted after simulator stage s). Plotted as log10(t_clock / ps).

Averaging over the trajectories of an electrolyte on the clock:
  * every trajectory is held constant between its data points (zero-order hold): during a kMC waiting time the
    system sits in the state reached at the end of the previous MD segment - no straight lines across the jump;
  * a trajectory contributes only up to its own end (no extrapolation);
  * the group mean is drawn only where at least max(min_cases, ceil(min_case_frac * n_trajectories)) trajectories
    cover the clock time: the late tail in which one or two long trajectories remain is cut (their curves alone
    are not a group statistic and a drop-out of trajectories shifts the mean);
  * the mean is Gaussian-smoothed along log10 t (clock_smooth decades).
Checks (p3_clock_cases.csv, diagnostics): end of every trajectory on the clock, largest tau, deviation of every
trajectory from the mean of the others (in units of their SD), the trajectories that remain in the cut tail.
Tables: p3_clock_series.csv (quantity, group, log10 t, t_clock_ps, mean, sd, n_cases), p3_clock_cases.csv,
p3_clock_case_curves.csv (SEI thickness of every trajectory on the clock, held values).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .smooth import nan_gauss


def clock_info(r):
    """(f: MD time -> clock ps, info dict) of one trajectory."""
    t = np.asarray(r["frames"].get("t", []), float)
    st = np.asarray(r["frames"].get("stage", np.ones(len(t))), float)
    ok = np.isfinite(t) & np.isfinite(st)
    t, st = t[ok], st[ok].astype(int)
    stages = sorted(set(st.tolist())) or [1]
    starts = np.array([t[st == s].min() if (st == s).any() else 0.0 for s in stages])
    tau = {}
    for e in (r.get("kmc") or {}).get("kmc_events", []) or []:
        try:
            tau[int(e.get("stage"))] = tau.get(int(e.get("stage")), 0.0) + 1000.0 * float(e.get("tau_ns"))
        except (TypeError, ValueError):
            pass
    offs = np.cumsum([0.0] + [tau.get(s, 0.0) for s in stages[:-1]])

    def f(x):
        x = np.asarray(x, float)
        i = np.clip(np.searchsorted(starts, x, side="right") - 1, 0, len(stages) - 1)
        return x + offs[i]
    t_end = float(t.max()) if len(t) else 0.0
    return f, {"n_kmc": len(tau), "tau_total_ps": float(sum(tau.values())),
               "tau_max_ps": float(max(tau.values())) if tau else 0.0, "t_md_end_ps": t_end,
               "t_clock_end_ps": float(f(t_end)) if len(t) else 0.0}


def hold_on_grid(u, y, grid):
    """Zero-order hold of (u, y) on grid; NaN outside [u_first, u_last]."""
    u, y = np.asarray(u, float), np.asarray(y, float)
    ok = np.isfinite(u) & np.isfinite(y)
    u, y = u[ok], y[ok]
    out = np.full(len(grid), np.nan)
    if not len(u):
        return out
    o = np.argsort(u, kind="stable")
    u, y = u[o], y[o]
    i = np.searchsorted(u, grid, side="right") - 1
    m = (i >= 0) & (grid <= u[-1])
    out[m] = y[i[m]]
    return out


def build_clock_tables(series, results, pc, src, groups):
    """series: [(quantity, group, case, md_times, values)]. Returns (series table, case table, clock maps)."""
    from .tables import _w
    maps, info = {}, {}
    for r in results:
        maps[r["name"]], info[r["name"]] = clock_info(r)
    us = [np.log10(np.maximum(maps[c](t), 0.1)) for _q, _g, c, t, _y in series if c in maps and len(t)]
    if not us:
        return pd.DataFrame(), pd.DataFrame(), maps, pd.DataFrame()
    step, sig = float(pc["clock_step"]), float(pc["clock_smooth"])
    lo, hi = min(np.nanmin(u) for u in us), max(np.nanmax(u) for u in us)
    grid = np.arange(np.floor(lo / step) * step, hi + step, step)
    ncase = {g: sum(r["group"] == g for r in results) for g in groups}
    rows, cases = [], []
    per = {}
    for q, g, c, t, y in series:
        if c in maps and len(t):
            per.setdefault((q, g), []).append((c, hold_on_grid(np.log10(np.maximum(maps[c](t), 0.1)), y, grid)))
    for (q, g), cur in per.items():
        Y = np.vstack([y for _c, y in cur])
        n = np.isfinite(Y).sum(0)
        need = max(int(pc["min_cases"]), int(np.ceil(float(pc["min_case_frac"]) * ncase.get(g, len(cur)))))
        with np.errstate(all="ignore"):
            mu = np.where(n >= need, np.nanmean(Y, 0), np.nan)
            sd = np.where(n >= need, np.nanstd(Y, 0, ddof=1) if len(cur) > 1 else 0.0, np.nan)
        mu_s, sd_s = nan_gauss(mu, sig / step), nan_gauss(sd, sig / step)
        mu_s[~np.isfinite(mu)], sd_s[~np.isfinite(mu)] = np.nan, np.nan
        rows += [{"quantity": q, "group": g, "log10_t": u, "t_clock_ps": 10 ** u, "mean": a, "sd": b, "n_cases": int(k)}
                 for u, a, b, k in zip(grid, mu_s, sd_s, n) if np.isfinite(a)]
        cut = grid[np.isfinite(mu)].max() if np.isfinite(mu).any() else np.nan
        for i, (c, y) in enumerate(cur):            # deviation of each trajectory from the mean of the others
            others = np.delete(Y, i, 0)
            with np.errstate(all="ignore"):
                m_o, s_o = np.nanmean(others, 0), np.nanstd(others, 0, ddof=1)
            ok = np.isfinite(y) & (np.isfinite(others).sum(0) >= 2) & (s_o > 0)
            dev = float(np.nanmedian((y[ok] - m_o[ok]) / s_o[ok])) if ok.any() else np.nan
            tail = bool(np.isfinite(cut) and np.isfinite(y).any() and grid[np.isfinite(y)].max() > cut + step)
            cases.append({"quantity": q, "group": g, "case": c, "deviation_sd": dev, "in_cut_tail": tail,
                          "log10_t_cut": cut, **info[c]})
    curves = [{"group": g, "case": c, "log10_t": u, "z_sei_A": v} for (q, g), cur in per.items()
              if q == "SEI thickness" for c, y in cur for u, v in zip(grid, y) if np.isfinite(v)]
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
