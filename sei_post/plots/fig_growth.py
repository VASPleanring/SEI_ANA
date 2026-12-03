"""Fig06A_sei_growth_abc (v6.16): panels a, b, c of Fig06_ensemble_sei_growth as a figure of their own.

Same data and calculations as Fig06 (fig_ensemble.fig06): a SEI thickness vs MD + kMC time (mean +- SD over the cases,
every case starting at (0, 0)), b total mass-density profile of the final window, c inorganic atom share per layer in
the final window. Layout from the YAML key growth_figure.layout: 'row' (1 x 3, 183 mm wide, near-square panels;
default) or 'column' (3 x 1, 89 mm wide); growth_figure.panel_height_mm sets the panel height.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from ..clock import fwd, inv
from . import fig_ensemble as fe
from .common import LAYERS, box_points, final_window, no_data
from .style import FONT, MM, glab, panel_label, save_figure


def fig06abc(src, out, groups, cfg=None):
    gc = {"layout": "row", "panel_height_mm": 58.0, **((cfg or {}).get("growth_figure") or {})}
    lay, pfin = src("layers_timeseries.csv"), src("profiles_final.csv")
    ph = float(gc["panel_height_mm"]) * MM
    if str(gc["layout"]) == "column":
        fig, axes = plt.subplots(3, 1, figsize=(89 * MM, 3 * ph + 0.3), layout="constrained")
    else:
        fig, axes = plt.subplots(1, 3, figsize=(183 * MM, ph + 0.25), layout="constrained")
    a, b, c = axes
    n = len(groups)
    fp = fe._FINAL_PS["v"]
    if lay.empty:
        no_data(a, "no layer data")
        no_data(c, "no layer data")
    else:
        tmax = float(lay["t_ps"].max())
        grid = inv(np.linspace(0.0, fwd(tmax), 80))        # v6.25: equal steps on the clock axis
        for i, g in enumerate(groups):
            curves = [fe._thickness(f.sort_values("t_ps")) for _, f in lay[lay["group"] == g].groupby("case")]
            res = fe._mean_band(curves, grid, sigma=fe.SIG_A * 2, time=True, min_frac=fe.MIN_CASE_FRAC)
            if res is None:
                continue
            m, s, _cnt, _Y = res
            m, s = m.copy(), s.copy()
            m[0], s[0] = 0.0, 0.0
            col = fe._gcol(g, i)
            ok = np.isfinite(m)
            a.plot(grid[ok], m[ok], color=col, lw=1.1, label=glab(g))
            a.fill_between(grid[ok], (m - s)[ok], (m + s)[ok], color=col, alpha=0.18, lw=0)
        a.set_xlabel("MD time (ps)")
        a.set_ylabel("SEI thickness (\u00c5)")
        a.set_ylim(bottom=0)
        a.set_xlim(0, tmax)
        a.margins(x=0)
        pos_base = np.arange(4)
        for i, g in enumerate(groups):
            per_case = []
            for _c, f in final_window(lay[lay["group"] == g], window_ps=fp).groupby("case"):
                row = []
                for L in LAYERS:
                    ii, oo = f[f"{L}_inorg"].mean(), f[f"{L}_org"].mean()
                    row.append(100 * ii / (ii + oo) if ii + oo > 0 else np.nan)
                ii = sum(f[f"{L}_inorg"].mean() for L in LAYERS)
                oo = sum(f[f"{L}_org"].mean() for L in LAYERS)
                row.append(100 * ii / (ii + oo) if ii + oo > 0 else np.nan)
                per_case.append(row)
            data = [np.asarray([r[k] for r in per_case], float) for k in range(4)]
            box_points(c, data, pos_base + fe._off(i, n), fe._gcol(g, i), width=0.16)
        c.set_xticks(pos_base)
        c.set_xticklabels(["Inner", "Middle", "Outer", "Whole SEI"])
        c.set_ylabel(f"Inorganic atom share, last {fp:.0f} ps (%)")
        c.set_ylim(-3, 103)
    if pfin.empty:
        no_data(b, "no final profiles")
    else:
        zt = float(pfin["z_top_A"].median())
        zgrid = np.linspace(-3, (zt if np.isfinite(zt) else 20) + 12, 140)
        for i, g in enumerate(groups):
            curves = [(f.sort_values("z_A")["z_A"].to_numpy(float), f.sort_values("z_A")["rho_total"].to_numpy(float))
                      for _, f in pfin[pfin["group"] == g].groupby("case")]
            res = fe._mean_band(curves, zgrid, sigma=fe.SIG_B)
            if res is None:
                continue
            m, s, _cnt, _ = res
            col = fe._gcol(g, i)
            ok = np.isfinite(m)
            b.plot(m[ok], zgrid[ok], color=col, lw=0.9)
            if len(curves) > 1:
                b.fill_betweenx(zgrid[ok], (m - s)[ok], (m + s)[ok], color=col, alpha=0.2, lw=0)
        b.set_xlabel("Total mass density (g cm$^{-3}$)")
        b.set_ylabel("Height above Li surface (\u00c5)")
        b.set_ylim(bottom=-3)
    for p, l in zip((a, b, c), "abc"):
        panel_label(p, l)
    h_, l_ = a.get_legend_handles_labels()            # v6.17: one legend row above the panels, no case counts
    if h_:
        fig.legend(h_, l_, loc="outside upper center", ncol=len(h_), frameon=False, fontsize=FONT["legend"],
                   handlelength=1.6, columnspacing=1.4)
    save_figure(fig, out, "Fig06A_sei_growth_abc",
                ["Panels a-c of Fig06 as a separate figure (same data and calculations). a: SEI thickness, mean +- SD "
                 "over the cases (Gaussian-smoothed, every case from (0, 0)); b: total mass density of the final window; "
                 "c: inorganic atom share per layer in the final window (box = cases). Time axis: MD + kMC clock."])
