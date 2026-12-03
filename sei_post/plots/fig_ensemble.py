"""Ensemble figures: one panel per analysis of the original sei_analyzer Fig 06-11, rebuilt on the
trajectory tables. Groups are the electrolyte ensembles of the YAML file; error bars / bands are
SEM over independent cases (n in the legend).

Fig06  SEI growth on the MD + kMC clock, inorganic share per layer, final position of the main species (v6.25:
       former Fig06 a, c and Fig07); Fig06S density profile and reaction branching (former Fig06 b, d)
Fig08  layer-resolved inorganic / organic share vs MD time
Fig09  Li+ transport: MSD, D per activity tier and per layer, tier composition, transport modes
Fig10  Li+ coordination: survival functions, residence times by partner, tier by partner
Fig11  energy relaxation, solid SEI units, kMC barriers and reaction energies
Fig12  Li polyhedra order parameters (only ideal-polyhedron references, computed in order.py)
Fig12B 2D (q4, q6) maps of the Li polyhedra of each ensemble
"""
from __future__ import annotations

import numpy as np
from matplotlib.patches import Patch

from ..clock import fwd, inv
from .common import (CAT_COL, CAT_SHORT, FAMILY_COL, GROUP_ORDER, LAYER_COL, LAYER_LABEL, LAYERS,
                     TIER_COL, TIER_LABEL, TIER_POP, Source, box_points, final_window, no_data,
                     quiet, sp_label)
from .style import (FONT, COLORS, figure, glab, group_color, panel_label, plot_group_curve,
                    save_figure, set_style)

_FINAL_PS = {"v": 20.0}          # set in draw() from YAML windows.final_window_ps
TIERS = ("G3", "G2", "G1", "G0")
CATS_HIDE = {"no covalent change"}


def _gcol(g, i):
    return group_color(g, i)


def _off(i, n, width=0.72):
    return (i - (n - 1) / 2) * width / max(n, 1)


def _curves(df, group, x, y, mask=None):
    d = df[df["group"] == group]
    if mask is not None:
        d = d[mask(d)]
    out = []
    for _, c in d.groupby("case"):
        c = c.sort_values(x)
        out.append((c[x].to_numpy(float), c[y].to_numpy(float)))
    return out


def _legend(ax, **kw):
    base = dict(fontsize=FONT["annot"], frameon=False, handlelength=1.2)
    base.update(kw)
    if "bbox_to_anchor" not in kw:              # v6.17: inside the axes, where it covers the least data
        base["loc"] = "best"
    if ax.get_legend_handles_labels()[0]:
        ax.legend(**base)


def _sem(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if v.size == 0:
        return np.nan, np.nan, 0
    return float(v.mean()), (float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0), int(v.size)


# ================================================================== Fig06
def _nan_gauss(y, sigma):
    """Gaussian smoothing over bins that may be NaN: each output is the kernel-weighted mean of the
    finite neighbours (sigma in bins). Bins without neighbours stay NaN."""
    y = np.asarray(y, float)
    x = np.arange(y.size)
    ok = np.isfinite(y)
    out = np.full(y.size, np.nan)
    for i in range(y.size):
        w = np.exp(-0.5 * ((x - i) / sigma) ** 2) * ok
        if w.sum() > 0.05:
            out[i] = np.sum(w * np.where(ok, y, 0.0)) / w.sum()
    return out


def _mean_band(curves, grid, sigma=1.0, time=False, min_frac=0.0):
    """Mean and SD over the cases on a common grid, Gaussian-smoothed. A case contributes only inside
    its own range (no constant extrapolation beyond the end of a trajectory). time=True (v6.25, MD + kMC clock):
    a case is held constant across a kMC jump instead of interpolated, and the mean is drawn only where at least
    max(2, min_frac x cases) cases cover the time (single long cases are not a group statistic)."""
    from ..clock import hold_interp
    rows = []
    for x, y in curves:
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 2:
            continue
        if time:
            rows.append(hold_interp(x[ok], y[ok], grid))
            continue
        xs, ys = x[ok], y[ok]
        order = np.argsort(xs)
        xs, ys = xs[order], ys[order]
        yi = np.full(grid.size, np.nan)
        inside = (grid >= xs[0]) & (grid <= xs[-1])
        yi[inside] = np.interp(grid[inside], xs, ys)
        rows.append(yi)
    if not rows:
        return None
    Y = np.vstack(rows)
    n = np.isfinite(Y).sum(0)
    need = max(2, int(np.ceil(min_frac * len(rows)))) if time else 1   # one case is no group statistic
    with np.errstate(invalid="ignore"):
        mean = np.where(n >= need, np.nanmean(Y, 0), np.nan)
        sd = np.where(n > 1, np.nanstd(Y, 0, ddof=1), np.nan)
    ms = _nan_gauss(mean, sigma)
    ms[~np.isfinite(mean)] = np.nan
    return ms, _nan_gauss(sd, sigma), n, Y


def _thickness(f):
    """SEI thickness curve of one case: the z_top series as before, with a point (t = 0, 0) in front so the
    curve starts at 0 (no SEI before the first frame)."""
    t = f["t_ps"].to_numpy(float)
    zt = f["z_top_A"].to_numpy(float)
    ok = np.isfinite(zt)
    t, zt = t[ok], zt[ok]
    if len(t) == 0 or t[0] > 0:
        return np.r_[0.0, t], np.r_[0.0, zt]
    zt = zt.copy()
    zt[0] = 0.0
    return t, zt


SIG_A, SIG_B = 0.8, 4.0     # smoothing window (Gaussian sigma, grid steps): Fig06a time (smaller), Fig06b height


# ================================================================== Fig06 (v6.25): growth + species position
MIN_CASE_FRAC = 0.5          # time curves: drawn where >= half of the cases (and >= 2) cover the time


def _thickness_panel(a, lay, groups, out=None):
    """SEI thickness on the MD + kMC clock. v6.26: the curves of PaperFig3b (paper step,
    figures/source_data/paper/p3_clock_series.csv: z_SEI from the product fraction phi(z) = 0.5 crossing, every
    case from (0, 0), linear inside an MD segment and held across kMC waiting times, drawn where >= half of the cases
    cover the time, smoothed over 0.05 decades) - one thickness definition in the whole paper. Without the paper
    tables: z_top of the main analysis (top of the SEI products), marked in the notes."""
    import os
    import pandas as pd
    p = os.path.join(out or "", "source_data", "paper", "p3_clock_series.csv")
    c = pd.read_csv(p) if out and os.path.isfile(p) and os.path.getsize(p) > 0 else pd.DataFrame()
    c = c[c["quantity"] == "SEI thickness"] if len(c) else c
    if len(c):
        for i, g in enumerate(groups):
            d = c[c["group"] == g].sort_values("t_clock_ps")
            if d.empty:
                continue
            col = _gcol(g, i)
            a.plot(d["t_clock_ps"], d["mean"], color=col, lw=1.1, label=glab(g))
            a.fill_between(d["t_clock_ps"], d["mean"] - d["sd"].fillna(0), d["mean"] + d["sd"].fillna(0),
                           color=col, alpha=0.18, lw=0)
        tmax = float(c["t_clock_ps"].max())
        a.set_ylabel("SEI thickness $z_\\mathrm{SEI}$ (\u00c5)")
        src_note = "paper"
    else:
        tmax = float(lay["t_ps"].max())
        grid = inv(np.linspace(0.0, fwd(tmax), 160))      # equal steps on the MD + kMC clock axis
        for i, g in enumerate(groups):
            curves = [_thickness(f.sort_values("t_ps")) for _, f in lay[lay["group"] == g].groupby("case")]
            res = _mean_band(curves, grid, sigma=SIG_A * 2, time=True, min_frac=MIN_CASE_FRAC)
            if res is None:
                continue
            m, s, _cnt, _Y = res
            m, s = m.copy(), s.copy()
            m[0], s[0] = 0.0, 0.0
            col = _gcol(g, i)
            ok = np.isfinite(m)
            a.plot(grid[ok], m[ok], color=col, lw=1.1, label=glab(g))
            a.fill_between(grid[ok], (m - s)[ok], (m + s)[ok], color=col, alpha=0.18, lw=0)
        a.set_ylabel("SEI top $z_\\mathrm{top}$ (\u00c5)")
        src_note = "z_top"
    a.set_xlabel("MD time (ps)")                          # converted to the MD + kMC clock axis on saving
    a.set_ylim(bottom=0)
    a.set_xlim(0, tmax)
    return src_note


def _paper(out, name):
    import os
    import pandas as pd
    p = os.path.join(out or "", "source_data", "paper", name)
    return pd.read_csv(p) if out and os.path.isfile(p) and os.path.getsize(p) > 0 else pd.DataFrame()


def _inorganic_share_panel(c, lay, groups, out=None):
    """v6.27: inorganic atom share per SEI zone. With the paper tables (p4c_inorganic_share.csv): the composition
    zones of PaperFig4 (inner / middle / outer from the product composition, whole SEI = below z_SEI) - the zones of
    the paper. Without them: thirds of z_top of the main analysis (flagged in the notes)."""
    n = len(groups)
    pos_base = np.arange(4)
    pz = _paper(out, "p4c_inorganic_share.csv")
    pz = pz[pz["zone_definition"] == "composition"] if len(pz) else pz
    for i, g in enumerate(groups):
        if len(pz):
            d = pz[pz["group"] == g]
            data = [100 * d[d["zone"] == zn]["inorganic_share"].to_numpy(float)
                    for zn in ("inner", "middle", "outer", "whole SEI")]
        else:
            per_case = []
            for _c, f in final_window(lay[lay["group"] == g], window_ps=_FINAL_PS["v"]).groupby("case"):
                row = []
                for L in LAYERS:
                    ii, oo = f[f"{L}_inorg"].mean(), f[f"{L}_org"].mean()
                    row.append(100 * ii / (ii + oo) if ii + oo > 0 else np.nan)
                ii = sum(f[f"{L}_inorg"].mean() for L in LAYERS)
                oo = sum(f[f"{L}_org"].mean() for L in LAYERS)
                row.append(100 * ii / (ii + oo) if ii + oo > 0 else np.nan)
                per_case.append(row)
            data = [np.asarray([r[k] for r in per_case], float) for k in range(4)]
        box_points(c, data, pos_base + _off(i, n), _gcol(g, i), width=0.16, label=glab(g))
    c.set_xticks(pos_base)
    c.set_xticklabels(["Inner", "Middle", "Outer", "Whole SEI"])
    c.set_ylabel(f"Inorganic atom share, last {_FINAL_PS['v']:.0f} ps (%)")
    c.set_ylim(-3, 103)
    return "paper" if len(pz) else "thirds"


def _position_panel(ax, ff, g, top_n=14, zones=None):
    sub = ff[ff["group"] == g]
    if sub.empty:
        no_data(ax, "no cases")
        return
    sei = sub[sub["class"] != "precursor"]
    tot = sei.groupby("species_id")["n_atoms"].sum().sort_values(ascending=False)
    top = list(tot.index[:top_n])
    med = sei[sei["species_id"].isin(top)].groupby("species_id")["z_A"].median().sort_values()
    order = list(med.index)
    zt = float(sub["z_top_A"].median())
    if zones is not None and all(np.isfinite(zones)):   # v6.27: composition zones of the paper (PaperFig4)
        for k, L in enumerate(("inner", "middle", "outer")):
            ax.axvspan(zones[k], zones[k + 1], color=LAYER_COL[L], alpha=0.12, lw=0)
        zt = zones[3]
    elif np.isfinite(zt):
        for k, L in enumerate(("inner", "middle", "outer")):
            ax.axvspan(k * zt / 3, (k + 1) * zt / 3, color=LAYER_COL[L], alpha=0.1, lw=0)
    for y, sid in enumerate(order):
        s_ = sei[sei["species_id"] == sid]
        col = COLORS["class"].get(s_["class"].iloc[0], "#777777")
        box_points(ax, [s_["z_A"].to_numpy(float)], [y], col, width=0.6, vert=False)
    ax.set_yticks(range(len(order)))
    ax.set_ylim(-0.7, len(order) - 0.3)
    labs = [sp_label(s_, *sei[sei["species_id"] == s_][["formula", "charge"]].iloc[0]) for s_ in order]
    ax.set_yticklabels(labs, fontsize=FONT["annot"] - 0.5)
    ax.set_xlabel("Fragment centre height (\u00c5)")
    ax.set_xlim(-2, max(float(sei["z_A"].max()) + 1, zt + 1 if np.isfinite(zt) else 1))
    ax.set_title(f"{glab(g)} (n = {sub['case'].nunique()} cases)", fontsize=FONT["label"], loc="left")
    handles = [Patch(color=COLORS["class"][c], label=c) for c in ("organic", "inorganic", "intermediate", "gas")
               if c in set(sei["class"])]
    ax.legend(handles=handles, fontsize=FONT["annot"] - 0.5, frameon=False, loc="lower right")


def fig06(src, out, groups):
    """Fig06_ensemble_sei_growth (v6.25): a SEI thickness on the MD + kMC clock, b inorganic share per layer
    (final window), c-f final position of the main species, one panel per electrolyte (formerly Fig07)."""
    import matplotlib.pyplot as plt
    from .style import MM
    lay, ff = src("layers_timeseries.csv"), src("final_fragments.csv")
    G4 = groups[:4]
    # JACS double column: 177.8 mm wide, 200 mm high (caption below fits in 232.8 mm)
    fig = plt.figure(figsize=(177.8 * MM, 200 * MM))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.25, 1.25], width_ratios=[1.0, 1.0], hspace=0.38,
                          wspace=0.75, top=0.955, bottom=0.05, left=0.115, right=0.985)
    a, b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    how, how_b = "z_top", "thirds"
    zg = _paper(out, "p4_zones_groups.csv")
    if lay.empty:
        no_data(a, "no layer data")
        no_data(b, "no layer data")
    else:
        how = _thickness_panel(a, lay, groups, out)
        how_b = _inorganic_share_panel(b, lay, groups, out)
    pos = [fig.add_subplot(gs[1 + k // 2, k % 2]) for k in range(4)]
    for k, ax in enumerate(pos):
        if k >= len(G4):
            ax.set_visible(False)
        elif ff.empty:
            no_data(ax, "no final frames")
        else:
            r_ = zg[zg["group"] == G4[k]] if len(zg) else zg
            zones = ([0.0] + [float(r_[c_].iloc[0]) for c_ in ("z1_A", "z2_A", "z_sei_A")]) if len(r_) else None
            _position_panel(ax, ff, G4[k], zones=zones)
    for p, l in zip([a, b] + pos[:len(G4)], "abcdef"):
        panel_label(p, l)
    from matplotlib.lines import Line2D                  # one legend for every electrolyte (a may show fewer)
    h_ = [Line2D([], [], color=_gcol(g, i), lw=1.4, label=glab(g)) for i, g in enumerate(groups)]
    fig.legend(handles=h_, loc="upper center", ncol=len(h_), frameon=False, fontsize=FONT["legend"],
               bbox_to_anchor=(0.5, 0.998))
    note_a = ("a: SEI thickness z_SEI of PaperFig3b (same table, figures/source_data/paper/p3_clock_series.csv): "
              "product fraction phi(z) = 0.5 crossing per 5-ps block, every case from (0, 0), linear inside an MD "
              "segment and held across kMC waiting times, mean +- SD where >= half of the cases (and >= 2) cover "
              "the MD + kMC time, smoothed over 0.05 decades." if how == "paper" else
              "a: SEI top z_top of the main analysis (paper step not run: run it so that a shows z_SEI of "
              "PaperFig3b); every case from (0, 0), held across kMC waiting times, >= half of the cases.")
    save_figure(fig, out, "Fig06_ensemble_sei_growth",
                [note_a,
                 ("b: inorganic atom share per composition zone of the paper (PaperFig4; p4c_inorganic_share.csv, "
                  "final window); whole SEI = below z_SEI; boxes = cases." if how_b == "paper" else
                  "b: inorganic atom share per third of z_top (paper step not run); boxes = cases."),
                 "c-f: final frame of every case of the electrolyte, pooled; boxes: median and quartiles of the heights "
                 "of each fragment (14 most abundant non-precursor species); shaded: composition zones of the paper "
                 "(median z1, z2, z_SEI of the electrolyte, p4_zones_groups.csv; thirds of z_top without them). "
                 "Labels: new ID, formula and the charge of species_ids_lock.csv (YAML charge_overrides win)."])


def fig06s(src, out, groups):
    """Fig06S_ensemble_density_branching: the former Fig06 b (density profile) and d (event branching)."""
    import matplotlib.pyplot as plt
    from .style import MM
    pfin = src("profiles_final.csv")
    ev = src("events.csv")
    if "reversal" in ev.columns and len(ev):
        ev = ev[ev["reversal"].astype(str).str.lower() != "true"]
    fig, (b, d) = plt.subplots(1, 2, figsize=(177.8 * MM, 70 * MM), layout="constrained")
    n = len(groups)
    if pfin.empty:
        no_data(b, "no final profiles")
    else:
        zt = float(pfin["z_top_A"].median())
        zgrid = np.linspace(-3, (zt if np.isfinite(zt) else 20) + 12, 140)
        for i, g in enumerate(groups):
            curves = [(f.sort_values("z_A")["z_A"].to_numpy(float), f.sort_values("z_A")["rho_total"].to_numpy(float))
                      for _, f in pfin[pfin["group"] == g].groupby("case")]
            res = _mean_band(curves, zgrid, sigma=SIG_B)
            if res is None:
                continue
            m, s_, _c, _ = res
            ok = np.isfinite(m)
            b.plot(m[ok], zgrid[ok], color=_gcol(g, i), lw=0.9, label=glab(g))
            if len(curves) > 1:
                b.fill_betweenx(zgrid[ok], (m - s_)[ok], (m + s_)[ok], color=_gcol(g, i), alpha=0.2, lw=0)
        b.set_xlabel("Total mass density (g cm$^{-3}$)")
        b.set_ylabel("Height above Li surface (\u00c5)")
        b.set_ylim(bottom=-3)
        _legend(b, loc="upper right")
    if ev.empty:
        no_data(d, "no reaction events")
    else:
        cats = [k for k in CAT_COL if k in set(ev["category"]) and k not in CATS_HIDE]
        x0 = np.arange(len(cats))
        for i, g in enumerate(groups):
            vals = {}
            for _c, f in ev[ev["group"] == g].groupby("case"):
                for k in cats:
                    vals.setdefault(k, []).append(100 * (f["category"] == k).sum() / len(f) if len(f) else np.nan)
            box_points(d, [np.asarray(vals.get(k, []), float) for k in cats], x0 + _off(i, n), _gcol(g, i),
                       width=0.16, label=glab(g))
        d.set_xticks(x0)
        d.set_xticklabels([CAT_SHORT.get(k, k) for k in cats], rotation=30, ha="right")
        d.set_ylabel("Branching of elementary events (%)")
    for p, l in zip((b, d), "ab"):
        panel_label(p, l)
    save_figure(fig, out, "Fig06S_ensemble_density_branching",
                ["a: total mass density of the final window, mean +- SD over the cases (Gaussian-smoothed).",
                 "b: categories are rule-based (export.event_category); reversed A->B->A pairs (flicker) are excluded; "
                 "counts per case normalised to its own number of elementary events."])


# ================================================================== Fig08
def fig08(src, out, groups):
    lay = src("layers_timeseries.csv")
    fig, axes = figure("double", 1, 3, row_height_in=2.6)
    if lay.empty:
        for p in axes.ravel():
            no_data(p, "no layer data")
        save_figure(fig, out, "Fig08_ensemble_layer_evolution", ["no layer data"])
        return
    for j, L in enumerate(LAYERS):
        ax = axes[0, j]
        for i, g in enumerate(groups):
            curves = []
            for _, f in lay[lay["group"] == g].groupby("case"):
                f = f.sort_values("t_ps")
                ii, oo = f[f"{L}_inorg"].to_numpy(float), f[f"{L}_org"].to_numpy(float)
                with np.errstate(invalid="ignore", divide="ignore"):
                    y = np.where(ii + oo > 0, 100 * ii / (ii + oo), np.nan)
                curves.append((f["t_ps"].to_numpy(float), y))
            plot_group_curve(ax, curves, _gcol(g, i), g, clock=True)
        ax.set_title(f"{LAYER_LABEL[L]} SEI", fontsize=FONT["label"], loc="left")
        ax.set_xlabel("MD time (ps)")
        ax.set_ylim(-2, 128)
        ax.set_yticks([0, 25, 50, 75, 100])
        if j == 0:
            ax.set_ylabel("Inorganic atom share in layer (%)")
        _legend(ax, loc="upper center", ncol=2, fontsize=FONT["annot"] - 0.5)
        panel_label(ax, "abc"[j])
    save_figure(fig, out, "Fig08_ensemble_layer_evolution",
                ["Group curves: binned means over independent cases (n in legend), band = SEM. Each case "
                 "contributes only the time bins its own trajectory covers.",
                 "Inorganic share counts inorganic covalent fragments and Li+ whose first shell is mainly "
                 "inorganic; organic share the rest of the SEI-product atoms in the same layer."])


# ================================================================== Fig09
def fig09(src, out, groups):
    msd, dif, ions, modes = src("msd.csv"), src("diffusion.csv"), src("li_ions.csv"), src("transport_modes.csv")
    fig, axes = figure("double", 2, 3, row_height_in=2.4)
    a, b, c, d, e, f = (axes[i, j] for i in range(2) for j in range(3))
    n = len(groups)
    # (a) MSD of active Li+
    if msd.empty:
        no_data(a, "no transport trajectory")
    else:
        for i, g in enumerate(groups):
            plot_group_curve(a, _curves(msd, g, "lag_ps", "msd_A2", lambda d: d["population"] == "active Li+ (G1-G3)"),
                             _gcol(g, i), g, log_x=True)
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlabel("Lag time (ps)")
        a.set_ylabel("MSD of active Li$^+$ (Å$^2$)")
        _legend(a, loc="upper left")
    # (b) D per tier, (c) D per layer
    if dif.empty:
        no_data(b, "no transport trajectory")
        no_data(c, "no transport trajectory")
    else:
        pops_b = [TIER_POP[t] for t in TIERS]
        for i, g in enumerate(groups):
            data = [dif[(dif["group"] == g) & (dif["population"] == p)]["D_cm2_s"].to_numpy(float) for p in pops_b]
            box_points(b, data, np.arange(len(pops_b)) + _off(i, n), _gcol(g, i), width=0.16,
                       label=glab(g))
        b.set_yscale("log")
        b.set_xticks(range(len(pops_b)))
        b.set_xticklabels(TIERS)
        b.set_ylabel("D per ion, fit window (cm$^2$ s$^{-1}$)")
        _legend(b, loc="upper right")
        pops_c = ["active | inner SEI", "active | middle SEI", "active | outer SEI"]
        for i, g in enumerate(groups):
            data = [dif[(dif["group"] == g) & (dif["population"] == p)]["D_cm2_s"].to_numpy(float) for p in pops_c]
            box_points(c, data, np.arange(3) + _off(i, n), _gcol(g, i), width=0.16, label=glab(g))
        c.set_yscale("log")
        c.set_xticks(range(3))
        c.set_xticklabels(["Inner", "Middle", "Outer"])
        c.set_ylabel("D, active Li$^+$ (cm$^2$ s$^{-1}$)")
        _legend(c, loc="upper right")
    # (d) tier composition of mobile Li+
    if ions.empty:
        no_data(d, "no mobile Li+")
    else:
        x = np.arange(n)
        bottom = np.zeros(n)
        for t in TIERS:
            v = []
            for g in groups:
                shares = [np.mean(c_["tier"] == t) * 100 for _, c_ in ions[ions["group"] == g].groupby("case")]
                v.append(np.mean(shares) if shares else 0.0)
            v = np.asarray(v)
            d.bar(x, v, 0.6, bottom=bottom, color=TIER_COL[t], lw=0, label=TIER_LABEL[t])
            bottom += v
        d.set_xticks(x)
        d.set_xticklabels([glab(g) for g in groups])
        d.set_ylim(0, 100)
        d.set_ylabel("Mobile Li$^+$ at $t_0$ (%)")
        _legend(d, loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2)
    # (e) transport modes of active Li+
    if modes.empty:
        no_data(e, "no transport modes")
    else:
        pop = "active Li+ (G1-G3)"
        m = modes[modes["population"] == pop]
        x = np.arange(n)
        bottom = np.zeros(n)
        for key, col, lab in (("rattle", "#BDBDBD", "rattling (< r_cage)"), ("vehicular", "#4DBBD5", "vehicular"),
                              ("hop", "#DC0000", "hop (shell exchanged)")):
            v = np.array([m[m["group"] == g][key].mean() * 100 if (m["group"] == g).any() else 0 for g in groups])
            e.bar(x, v, 0.6, bottom=bottom, color=col, lw=0, label=lab)
            bottom += v
        e.set_xticks(x)
        e.set_xticklabels([glab(g) for g in groups])
        e.set_ylim(0, 100)
        e.set_ylabel("Windows of active Li$^+$ (%)")
        _legend(e, loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2)
    # (f) D vs inorganic coordination fraction, per ion
    if ions.empty or not np.isfinite(ions["D_cm2_s"]).any():
        no_data(f, "no per-ion diffusion")
    else:
        for i, g in enumerate(groups):
            s = ions[(ions["group"] == g) & (ions["D_cm2_s"] > 0)]
            f.scatter(s["f_inorg"] + np.random.default_rng(i).uniform(-0.02, 0.02, len(s)), s["D_cm2_s"],
                      s=5, color=_gcol(g, i), lw=0, alpha=0.7, label=glab(g))
        f.set_yscale("log")
        f.set_xlabel("Inorganic share of first-shell partners")
        f.set_ylabel("D per ion (cm$^2$ s$^{-1}$)")
        _legend(f, loc="lower right")
    for p, l in zip((a, b, c, d, e, f), "abcdef"):
        panel_label(p, l)
    save_figure(fig, out, "Fig09_ensemble_li_transport",
                ["Each ion: multi-origin MSD averaged over the ions of a population; D = slope/6 in the fit "
                 "window (fit_start/end fractions of the lag range), per ion or per population.",
                 "Tiers G0/G1/G2/G3: G0 = inorganic-coordinated and immobile (pin_inorg_frac, pin_span_A); "
                 "G1/G2/G3 = active Li+ split at the 35th and 75th percentile of their own D (descriptive).",
                 "Modes: rattling if displacement over mode_lag_ps < r_cage_A; hop if the first shell changed "
                 "(Jaccard < shell_keep_jaccard); vehicular otherwise. Fractions are of all lag windows."])


# ================================================================== Fig10
def fig10(src, out, groups):
    res, ions = src("residence.csv"), src("li_ions.csv")
    fig, axes = figure("double", 2, 3, row_height_in=2.4)
    a, b, c, d, e, f = (axes[i, j] for i in range(2) for j in range(3))
    n = len(groups)
    if res.empty:
        for p in (a, b, c, d):
            no_data(p, "no residence data")
    else:
        for p, part, lab in ((a, "inorganic", "inorganic"), (b, "organic", "organic")):
            for i, g in enumerate(groups):
                plot_group_curve(p, _curves(res, g, "t_ps", "survival",
                                            lambda d, part=part: (d["kind"] == "class") & (d["partner"] == part)),
                                 _gcol(g, i), g)
            p.set_xlabel("Lag time (ps)")
            p.set_ylabel(f"Survival of Li$^+$–{lab} contacts")
            p.set_ylim(-0.03, 1.03)
            if p.get_lines():
                _legend(p, loc="upper right")
            else:
                no_data(p, f"no {lab} partner contacts in this data set")
        grp = res[(res["kind"] == "group")].groupby(["group", "case", "partner"])["tau_int_ps"].first().reset_index()
        partners = [p_ for p_ in grp["partner"].value_counts().index][:6]
        for i, g in enumerate(groups):
            data = [grp[(grp["group"] == g) & (grp["partner"] == pn)]["tau_int_ps"].to_numpy(float) for pn in partners]
            box_points(c, data, np.arange(len(partners)) + _off(i, n), _gcol(g, i), width=0.16, label=glab(g))
        c.set_xticks(range(len(partners)))
        c.set_xticklabels(partners, rotation=30, ha="right")
        c.set_ylabel("Integral residence time (ps)")
        c.set_ylim(0, c.get_ylim()[1] * 1.3)
        _legend(c, loc="upper right", ncol=2)
        sp = res[res["kind"] == "species"].groupby(["partner", "case"]).agg(
            tau=("tau_int_ps", "first"), tau_half=("tau_half_ps", "first")).reset_index()
        cnt = sp.groupby("partner")["case"].nunique().sort_values(ascending=False)
        top = [k for k in cnt.index if cnt[k] >= 2][:12] or list(cnt.index[:12])
        g_ = sp[sp["partner"].isin(top)].groupby("partner").agg(
            m=("tau", "mean"), s=("tau", lambda v: v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0),
            h=("tau_half", "mean")).sort_values("m")
        y = np.arange(len(g_))
        d.barh(y, g_["m"], 0.6, xerr=g_["s"], color="#8491B4", error_kw=dict(lw=0.5, capsize=1.2), lw=0)
        d.scatter(g_["h"], y, marker="|", s=18, color="#222222", lw=0.8, label="half-life (C = 0.5)")
        d.set_yticks(y)
        labs = [str(k).split("|") for k in g_.index]
        d.set_yticklabels([sp_label(l[0], l[1], l[3] if len(l) > 3 else "") if len(l) >= 2 else str(k)
                           for l, k in zip(labs, g_.index)], fontsize=FONT["annot"])
        d.set_xlabel("Integral residence time (ps)")
        d.set_xlim(0, d.get_xlim()[1] * 1.15)
        _legend(d, loc="lower right")
    if ions.empty:
        no_data(e, "no Li$^+$ records")
        no_data(f, "no Li$^+$ records")
    else:
        base = ions[ions["partner"] != "none"]
        partners = list(base["partner"].value_counts().index[:6])
        x = np.arange(len(partners))
        bottom = np.zeros(len(partners))
        for t in TIERS:
            v = np.array([np.mean(base[base["partner"] == pn]["tier"] == t) * 100 for pn in partners])
            e.bar(x, v, 0.6, bottom=bottom, color=TIER_COL[t], lw=0, label=TIER_LABEL[t])
            bottom += v
        e.set_xticks(x)
        e.set_xticklabels(partners, rotation=30, ha="right")
        e.set_ylim(0, 100)
        e.set_ylabel("Li$^+$ at $t_0$ (%)")
        _legend(e, loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2)
        layers = ["inner SEI", "middle SEI", "outer SEI", "above SEI"]
        x = np.arange(n)
        bottom = np.zeros(n)
        for L, col in zip(layers, [LAYER_COL["inner"], LAYER_COL["middle"], LAYER_COL["outer"], LAYER_COL["above"]]):
            v = np.array([np.mean([np.mean(c_["layer"] == L) for _, c_ in ions[ions["group"] == g].groupby("case")]) * 100
                          if (ions["group"] == g).any() else 0 for g in groups])
            f.bar(x, v, 0.6, bottom=bottom, color=col, lw=0, label=L)
            bottom += v
        f.set_xticks(x)
        f.set_xticklabels([glab(g) for g in groups])
        f.set_ylim(0, 100)
        f.set_ylabel("Mobile Li$^+$ at $t_0$ (%)")
        _legend(f, loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=4)
    for p, l in zip((a, b, c, d, e, f), "abcdef"):
        panel_label(p, l)
    save_figure(fig, out, "Fig10_ensemble_coordination",
                ["Survival: continuous contact with gaps <= residence_gap_ps bridged; curves per case, binned "
                 "group means.",
                 "Integral residence time = trapezoid integral of the survival curve (+ tail estimate omitted); "
                 "half-life = first lag at which survival <= 0.5. Species with >= 20 contact runs only.",
                 "Partner groups are chemical groups of the anion atom (graph.chem_group); the dominant partner "
                 "of a Li+ is the group of most of its first-shell anions at t0."])


# ================================================================== Fig11
def fig11(src, out, groups, final_frac=0.15):
    ef, mr = src("energy_per_file.csv"), src("md_rounds.csv")
    su, km, ch = src("solid_units.csv"), src("kmc_events.csv"), src("kmc_channels.csv")
    fig, axes = figure("double", 2, 2, row_height_in=2.45)
    a, b, c, d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    if ef.empty:
        no_data(a, "no frame energies")
    else:
        ef = ef.assign(t_mid=0.5 * (ef["t_start_ps"] + ef["t_end_ps"]))
        for i, g in enumerate(groups):
            curves = []
            for _, f in ef[ef["group"] == g].groupby("case"):
                f = f.sort_values("t_mid")
                curves.append((f["t_mid"].to_numpy(float), f["E_mean_eV"].to_numpy(float) - f["E_mean_eV"].iloc[0]))
            plot_group_curve(a, curves, _gcol(g, i), g, clock=True)
            if not mr.empty:
                rc = []
                for _, f in mr[mr["group"] == g].groupby("case"):
                    f = f.dropna(subset=["E_ref_eV", "time_md_ps"]).sort_values("time_md_ps")
                    if len(f):
                        rc.append((f["time_md_ps"].to_numpy(float), f["E_ref_eV"].to_numpy(float) - f["E_ref_eV"].iloc[0]))
                plot_group_curve(a, rc, _gcol(g, i), f"{g}, $E_{{ref}}$", ls="--", clock=True)
        a.axhline(0, color="#999999", lw=0.4)
        a.set_xlabel("MD time (ps)")
        a.set_ylabel("$\\Delta E$ relative to start (eV)")
        _legend(a, loc="lower left")
    if su.empty:
        no_data(b, "no solid units")
    else:
        fams = [col for col in su.columns if col not in ("group", "case", "t_ps", "n_units")]
        x = np.arange(len(groups))
        bottom = np.zeros(len(groups))
        for k, fam in enumerate(fams):
            v = []
            for g in groups:
                vals = []
                for _, f in su[su["group"] == g].groupby("case"):
                    tail = f.sort_values("t_ps").tail(max(1, int(round(final_frac * len(f)))))
                    vals.append(tail[fam].mean() * 100)
                v.append(np.nanmean(vals) if vals else 0.0)
            v = np.asarray(v)
            b.bar(x, v, 0.6, bottom=bottom, color=FAMILY_COL[k % len(FAMILY_COL)], lw=0, label=fam)
            bottom += np.nan_to_num(v)
        b.set_xticks(x)
        b.set_xticklabels([glab(g) for g in groups])
        b.set_ylim(0, 100)
        b.set_ylabel("Solid SEI units, final part (%)")
        _legend(b, loc="upper center", bbox_to_anchor=(0.5, 1.28), ncol=2)
    if km.empty:
        no_data(c, "no kMC events")
        no_data(d, "no kMC events")
    else:
        cats = [k for k in CAT_COL if k in set(km["category"])]
        x0 = np.arange(len(cats))
        n = len(groups)
        for i, g in enumerate(groups):
            data = [km[(km["group"] == g) & (km["category"] == k)]["barrier_eV"].to_numpy(float) for k in cats]
            box_points(c, data, x0 + _off(i, n), _gcol(g, i), width=0.16, label=glab(g))
        c.set_xticks(x0)
        c.set_xticklabels([CAT_SHORT.get(k, k) for k in cats], rotation=30, ha="right")
        c.set_ylabel("Selected kMC barrier (eV)")
        _legend(c, loc="upper right")
        if not ch.empty:
            d.scatter(ch["dE_eV"], ch["barrier_eV"], s=5, color="#C7C7C7", lw=0, label="all valid channels")
        for i, g in enumerate(groups):
            s = km[km["group"] == g]
            d.scatter(s["dE_eV"], s["barrier_eV"], s=16, color=_gcol(g, i), edgecolors="#222222", lw=0.3,
                      label=glab(g), zorder=3)
        d.set_xlabel("Reaction energy $\\Delta E$ (eV)")
        d.set_ylabel("Barrier $E_a$ (eV)")
        _legend(d, loc="upper right")
    for p, l in zip((a, b, c, d), "abcd"):
        panel_label(p, l)
    save_figure(fig, out, "Fig11_ensemble_energy_kmc",
                ["a: frame energies from extxyz headers, per case relative to its first file; dashed: E_ref "
                 "(0 K quench) from evolution_summary.json, relative to its first value.",
                 "b: family shares averaged over the final {:.0f} % of each case's frames.".format(final_frac * 100),
                 "c, d: barrier and dE of the selected channel per kMC event; grey: all valid channels of the same "
                 "stages (neb_paths). Categories: observed covalent change at the stage boundary."])


# ================================================================== Fig12 / 12B
def fig12(src, out, groups):
    obc, opf, refs = src("order_by_composition.csv"), src("order_per_file.csv"), src("order_references.csv")
    fig, axes = figure("double", 2, 2, row_height_in=2.45)
    a, b, c, d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    if obc.empty:
        for p in (a, b, c, d):
            no_data(p, "no Li polyhedra (need >= min_neighbors inorganic anions)")
        save_figure(fig, out, "Fig12_ensemble_li_polyhedra", ["no polyhedra"])
        return
    ref_q6 = {r["name"]: r["q6"] for r in refs.to_dict("records")} if not refs.empty else {}
    ref_lines = [(k, v) for k, v in ref_q6.items()]
    for p, comp, lab in ((a, "Li\u2013F only", "Li\u2013F only"), (b, "Li\u2013O only", "Li\u2013O only"),
                         (c, "mixed F/O", "mixed F and O")):
        for i, g in enumerate(groups):
            plot_group_curve(p, _curves(obc, g, "t_mid_ps", "q6bar_mean", lambda d, cc=comp: d["composition"] == cc),
                             _gcol(g, i), g, clock=True)
        p.set_xlabel("MD time (ps)")
        p.set_ylabel(f"$\\bar q_6$ of {lab} polyhedra")
        if not p.get_lines():
            no_data(p, f"no {lab} polyhedra in these data")
            continue
        for name, v in ref_lines:
            p.axhline(v, color="#999999", lw=0.5, ls=":", label=f"ideal {name.split(' (')[0]} = {v:.3f}")
        _legend(p, loc="upper right", ncol=1)
    if opf.empty:
        no_data(d, "no order data")
    else:
        for i, g in enumerate(groups):
            plot_group_curve(d, _curves(opf, g, "t_mid_ps", "frac_octahedral"), _gcol(g, i), g, clock=True)
        d.set_xlabel("MD time (ps)")
        d.set_ylabel("Octahedral fraction of Li polyhedra")
        d.set_ylim(-0.03, 1.03)
        _legend(d, loc="center right")
    for p, l in zip((a, b, c, d), "abcd"):
        panel_label(p, l)
    save_figure(fig, out, "Fig12_ensemble_li_polyhedra",
                ["Li polyhedra = Li+ with >= min_neighbors inorganic anions (order.li_polyhedra); composition = "
                 "elements of its anions. Dotted lines: ideal-polyhedron q6 references (computed by the same "
                 "routine, not assumed).",
                 "Binned group means over independent cases; SEM bands."])


def fig12b(src, out, groups):
    hist, refs = src("order_hist_final.csv"), src("order_references.csv")
    fig, axes = figure("double", 1, max(1, len(groups)), row_height_in=2.6)
    if hist.empty:
        no_data(axes[0, 0], "no final polyhedra")
        save_figure(fig, out, "Fig12B_order_maps", ["no final polyhedra"])
        return
    for i, g in enumerate(groups):
        ax = axes[0, i]
        h = hist[hist["group"] == g]
        if h.empty:
            no_data(ax, "no polyhedra")
            continue
        q4s, q6s = np.sort(h["q4_center"].unique()), np.sort(h["q6_center"].unique())
        M = np.zeros((q6s.size, q4s.size))
        for r in h.itertuples():
            M[np.searchsorted(q6s, r.q6_center), np.searchsorted(q4s, r.q4_center)] = r.count
        im = ax.pcolormesh(q4s, q6s, np.ma.masked_equal(M / M.sum() * 100, 0), cmap="cividis", shading="nearest",
                           rasterized=True)
        if not refs.empty:
            for r in refs.itertuples():
                ax.plot(r.q4, r.q6, marker="x", color="#DC0000", ms=3.5, mew=0.9)
                ax.annotate(r.name.split(" (")[0], (r.q4, r.q6), xytext=(3, 3), textcoords="offset points",
                            fontsize=FONT["annot"] - 0.5, color="#DC0000")
        ax.set_xlabel(r"$\bar q_4$")
        if i == 0:
            ax.set_ylabel(r"$\bar q_6$")
        ax.set_title(f"{glab(g)}", fontsize=FONT["label"], loc="left")
        x_all = list(q4s) + list(refs["q4"]) if not refs.empty else list(q4s)
        y_all = list(q6s) + list(refs["q6"]) if not refs.empty else list(q6s)
        ax.set_xlim(min(x_all) - 0.08, max(x_all) + 0.08)
        ax.set_ylim(min(y_all) - 0.08, max(y_all) + 0.08)
        cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05)
        cb.set_label("Polyhedra (%)", fontsize=FONT["tick"])
        cb.ax.tick_params(labelsize=FONT["tick"], width=0.4, length=2)
        panel_label(ax, "abcd"[i])
    save_figure(fig, out, "Fig12B_order_maps",
                ["Final window (final_window_ps) of every case, pooled per ensemble. Red crosses: ideal "
                 "octahedron (rock-salt LiF) and tetrahedron (antifluorite Li2O), computed with the same routine."])


# ================================================================== driver
def draw(source, out, cfg=None):
    set_style((cfg or {}).get("dpi", 600))
    quiet()
    import matplotlib.pyplot as plt
    _FINAL_PS["v"] = float(((cfg or {}).get("windows") or {}).get("final_window_ps", 20.0))
    src = Source(source)
    groups = [g for g in GROUP_ORDER if g in set(src("timeseries.csv")["group"])] if len(src("timeseries.csv")) else []
    groups += [g for g in src.groups() if g not in groups]
    if not groups:
        print("[skip] ensemble figures: no groups")
        return
    from .fig_growth import fig06abc                        # v6.16: Fig06 a-c as a figure of their own

    def fig06abc_(s_, o_, g_):
        return fig06abc(s_, o_, g_, cfg)
    import glob
    import os
    for f_ in glob.glob(os.path.join(out, "Fig07_ensemble_species_position*")):   # v6.25: merged into Fig06
        os.remove(f_)
    for fn in (fig06, fig06s, fig06abc_, fig08, fig09, fig10, fig11, fig12, fig12b):
        try:
            fn(src, out, groups)
        except Exception as exc:
            import traceback
            print(f"[FAIL] {fn.__name__}: {exc}\n{traceback.format_exc()}")
        plt.close("all")


def draw_growth(source, out, cfg=None):
    """Redraw Fig06 and Fig06A after the paper step (v6.26): panel a then shows the z_SEI curves of PaperFig3b."""
    set_style((cfg or {}).get("dpi", 600))
    _FINAL_PS["v"] = float(((cfg or {}).get("windows") or {}).get("final_window_ps", 20.0))
    src = Source(source)
    if not len(src("timeseries.csv")):
        return
    groups = [g for g in GROUP_ORDER if g in set(src("timeseries.csv")["group"])]
    groups += [g for g in src.groups() if g not in groups]
    from .fig_growth import fig06abc
    fig06(src, out, groups)
    fig06abc(src, out, groups, cfg)
