"""Figures 3-5 of the manuscript, v6.21, drawn ONLY from figures/source_data/paper/*.csv
(re-plot without re-analysis: python -m sei_post.paper -s <output_dir> --plot-only).

Figures written (paper/; one file per panel in paper/panels/):
  PaperFig3_growth                  v6.21 main Fig 3: a snapshots + SEI-range profiles of the three stages,
                                    b SEI thickness, c remaining EC / anions / metallic Li
  PaperFig3_stage_resolved_growth   full five-panel version (v6.20; paper.fig3_full)
  PaperFig4_stratification          a profiles of the representative electrolyte, b depth order vs reference,
                                    c inorganic share, d anion reduction, e Li coordination
  PaperFig4a_by_electrolyte         v6.21: panel 4a for every electrolyte, common axes (2 x 2)
  PaperFig5_carbonyl_first          v6.21 order: a the two ring-opening paths (scheme), b opening depth pooled over all
                                    trajectories, c openings per trajectory by electrolyte, d opening height by
                                    electrolyte, e final zone of the carbonyl C by path
Design rules: linear time axes with stage I/II/III shading; smoothed group means with +-SD bands; one colour key per
figure; ctx carries groups, stage edges and names, settings, the C3 decision.
"""
from __future__ import annotations

import json
import os
import warnings

import matplotlib.pyplot as plt
import matplotlib.transforms as mtrans
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..clock import fwd, inv
from ..plots.style import MM, glab, group_color, save_figure, set_style
from .analysis import PATH_ACYL, PATH_ALKYL
from .snapshots import CATS
from .zones import ZONES

FS = {"lab": 7.0, "tick": 6.0, "leg": 6.0, "ann": 5.8, "panel": 8.5, "title": 6.5}
LW = 1.1
CAT_COL = {"Li metal": "#8C8C8C", "Li+": "#B7A3D6", "inorganic": "#3E6FB0", "organic": "#D9822B",
           "electrolyte": "#C9C2B0", "gas": "#7A5BA6"}
CAT_SIZE = {"Li metal": 9.0, "Li+": 4.0, "inorganic": 6.0, "organic": 6.0, "electrolyte": 3.0, "gas": 6.0}
CAT_ALPHA = {"Li metal": 0.95, "Li+": 0.9, "inorganic": 0.95, "organic": 0.95, "electrolyte": 0.45, "gas": 0.9}
ZONE_COL = {"Li metal": "#E3E3E3", "inner": "#C9D5EA", "middle": "#EFE3CC", "outer": "#D3EADF", "electrolyte": "#FFFFFF"}
ZONE_SOLID = {"inner": "#3C5488", "middle": "#C4A15A", "outer": "#00A087", "above SEI": "#D0D0D0"}
PATH_COL = {PATH_ACYL: "#C23B2B", PATH_ALKYL: "#2B4C9B", "CO deoxygenation": "#7A5BA6"}
PATH_LAB = {PATH_ACYL: "acyl C\u2013O cleavage", PATH_ALKYL: "alkyl O\u2013C cleavage",
            "CO deoxygenation": "CO deoxygenation"}
SPEC_COL = {"C (carbide)": "#222222", "O2-": "#A23B72", "glycolate": "#E69F00", "F-": "#009E73", "CO3 2-": "#8C564B",
            "alkyl carbonate": "#F0A39A", "anion fragment": "#3C5488"}
SPEC_TEX = {"C (carbide)": "C", "O2-": "O$^{2-}$", "F-": "F$^{-}$", "CO3 2-": "CO$_3^{2-}$",
            "glycolate": "OCH$_2$CH$_2$O", "alkyl carbonate": "ROCO$_2^-$", "anion fragment": "S/N/P frag."}
KEY4 = ["C (carbide)", "O2-", "glycolate", "F-", "CO3 2-", "alkyl carbonate", "anion fragment"]
SHORT = {"LiFSI": "FSI", "LiPF6": "PF$_6$", "LiFSI:LiPF6": "mix", "LiPF6(1M)": "1 M", "all": "all"}
QUANT = ("intact EC", "intact anions", "metallic Li (mobile)")
ENV_LAB = {"z_rel_A": "height above Li surface at the opening (\u00c5)",
           "d_metal_Li_A": "distance to nearest metallic Li at the opening (\u00c5)"}


class Src:
    def __init__(self, path):
        self.path, self.c = path, {}

    def __call__(self, name):
        if name not in self.c:
            p = os.path.join(self.path, name)
            self.c[name] = pd.read_csv(p) if os.path.isfile(p) and os.path.getsize(p) > 2 else pd.DataFrame()
        return self.c[name]


# =========================================================================== helpers
def _ax(ax):
    ax.tick_params(labelsize=FS["tick"], length=2.2, width=0.5, pad=1.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.6)


def _nodata(ax, txt):
    ax.text(0.5, 0.5, txt, ha="center", va="center", transform=ax.transAxes, fontsize=FS["ann"], color="#777777")
    ax.set_xticks([])
    ax.set_yticks([])


def _letter(ax, l, dx=-14):
    ax.annotate(l, xy=(0, 1 + getattr(ax, "_strip_h", 0.0)), xycoords="axes fraction", xytext=(dx, 5), textcoords="offset points",
                fontsize=FS["panel"], fontweight="bold", ha="right", va="bottom", annotation_clip=False)


def _short(g):
    return SHORT.get(g, glab(g))


def _band(ax, d, x, col, ls="-", label=None, lw=LW, alpha=0.18, mean="mean", sd="sd"):
    d = d.sort_values(x)
    if d.empty:
        return
    ax.plot(d[x], d[mean], color=col, lw=lw, ls=ls, label=label)
    if sd in d and d[sd].notna().any():
        ax.fill_between(d[x], d[mean] - d[sd].fillna(0), d[mean] + d[sd].fillna(0), color=col, alpha=alpha, lw=0)


def _violin(ax, data, pos, col, width=0.22, side=None):
    data = np.asarray([v for v in data if np.isfinite(v)], float)
    if len(data) < 2:
        if len(data) == 1:
            ax.plot([pos], data, "o", ms=2.5, color=col)
        return
    vp = ax.violinplot([data], positions=[pos], widths=width, showextrema=False, showmedians=False)
    for b in vp["bodies"]:
        b.set_facecolor(col)
        b.set_edgecolor(col)
        b.set_alpha(0.35)
        b.set_linewidth(0.5)
        if side:
            v = b.get_paths()[0].vertices
            m = v[:, 0].mean()
            v[:, 0] = np.clip(v[:, 0], m, np.inf) if side == "right" else np.clip(v[:, 0], -np.inf, m)
    q1, q2, q3 = np.percentile(data, [25, 50, 75])
    off = (width / 6) * (1 if side == "right" else -1 if side == "left" else 0)
    ax.plot([pos + off] * 2, [q1, q3], color=col, lw=1.6, solid_capstyle="butt")
    ax.plot([pos + off], [q2], "o", ms=2.6, mfc="white", mec=col, mew=0.8)


def group_legend(fig, groups, y=0.995, extra=()):
    h = [Line2D([], [], color=group_color(g, i), lw=1.6, label=glab(g)) for i, g in enumerate(groups)] + list(extra)
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, y), ncol=len(h), frameon=False,
               fontsize=FS["leg"], handlelength=1.8, columnspacing=1.6)


def path_legend(fig, y=0.995):
    h = [Patch(color=PATH_COL[p], alpha=0.75, label=PATH_LAB[p]) for p in (PATH_ACYL, PATH_ALKYL)]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, y), ncol=2, frameon=False, fontsize=FS["leg"],
               handlelength=1.4, columnspacing=2.0)


# =========================================================================== Figure 3
def panel_3a(axs, S, ctx):
    """axs = [snap1, prof1, snap2, prof2, snap3, prof3]."""
    sn, pf = S("p3a_snapshots.csv"), S("p3a_snapshot_profiles.csv")
    p = os.path.join(S.path, "p3a_snapshot_atoms.npz")
    if sn.empty or not os.path.isfile(p):
        for a in axs:
            _nodata(a, "no snapshots")
        return
    A = np.load(p, allow_pickle=False)
    fr = [float(r.z_li_front_abs_A) for r in sn.itertuples()]
    top = [float(r.z_sei_outer_abs_A) for r in sn.itertuples()]
    zlo, zhi = min(fr) - 7, max(top) + 9
    phi_c = float(ctx["pc"]["sei_phi"])
    for a_ in axs[2 * len(sn):]:                         # fewer snapshots than panels: hide the rest
        a_.set_visible(False)
    for k, r in enumerate(sn.itertuples()):
        if 2 * k + 1 >= len(axs):
            break
        a, b = axs[2 * k], axs[2 * k + 1]
        zf = float(r.z_li_front_abs_A)
        zs = float(r.z_sei_A) if np.isfinite(r.z_sei_A) else float(r.z_top_frame_A)
        zsm = getattr(r, "z_sei_smoothed_A", np.nan)
        zs = float(zsm) if np.isfinite(zsm) else zs           # v6.26: the value of the thickness curve (Fig 3b)
        z1 = float(r.z1_A) if np.isfinite(r.z1_A) else zs / 3
        z2 = float(r.z2_A) if np.isfinite(r.z2_A) else 2 * zs / 3
        bands = [("Li metal", zlo, zf), ("inner", zf, zf + z1), ("middle", zf + z1, zf + z2),
                 ("outer", zf + z2, zf + zs), ("electrolyte", zf + zs, zhi)]
        for ax in (a, b):
            for nm, lo, hi in bands:
                if hi > lo:
                    ax.axhspan(lo, hi, color=ZONE_COL[nm], lw=0, zorder=0)
            ax.set_ylim(zlo, zhi)
        if f"pos{k}" in A:
            pos, cat = A[f"pos{k}"], A[f"cat{k}"]
            x = np.mod(pos[:, 0], float(r.Lx_A))
            for ci in sorted(set(cat.tolist()), key=lambda c: (CATS[c] != "electrolyte", c)):
                m = cat == ci
                c = CATS[ci]
                a.scatter(x[m], pos[m, 2], s=CAT_SIZE[c], c=CAT_COL[c], alpha=CAT_ALPHA[c], lw=0.25,
                          edgecolors="#00000055" if c in ("Li metal", "inorganic", "organic") else "none",
                          zorder=2 if c == "electrolyte" else 3, rasterized=True)
        for ax in (a, b):
            ax.axhline(zf, color="#111111", lw=1.0, zorder=4)
            ax.axhline(zf + zs, color="#C23B2B", lw=1.0, ls=(0, (4, 2)), zorder=4)
            for zz in (zf + z1, zf + z2):
                ax.axhline(zz, color="#555555", lw=0.5, ls=":", zorder=4)
        a.set_xlim(0, float(r.Lx_A))
        a.set_xticks([])
        grp = getattr(r, "group", "")
        a.set_title((f"{glab(grp)}: " if (k == 0 and isinstance(grp, str) and grp) else "")
                    + f"{r.label}\nt = {_fmt_clock(np.log10(max(float(r.t_clock_ps), 0.1)))}, SEI {zs:.1f} \u00c5",
                    fontsize=FS["title"], pad=2)
        _ax(a)
        a.set_ylabel("z (\u00c5)" if k == 0 else "", fontsize=FS["lab"])
        if k:
            a.set_yticklabels([])
        _ax(b)
        d = pf[pf["snap"] == k] if len(pf) else pf
        if len(d):
            zz = d["z_A"].to_numpy(float) + zf
            nm = max(d["products_nm3"].max(), d["electrolyte_nm3"].max(), 1e-9)
            b.fill_betweenx(zz, 0, d["electrolyte_nm3"] / nm, color="#BDB5A0", alpha=0.55, lw=0)
            b.fill_betweenx(zz, 0, d["products_nm3"] / nm, color="#3E6FB0", alpha=0.35, lw=0)
            b.plot(d["phi"], zz, color="#111111", lw=1.0)
            b.axvline(phi_c, color="#C23B2B", lw=0.6, ls=":")
        b.set_xlim(0, 1.05)
        b.set_xticks([0, phi_c, 1])
        b.set_xticklabels(["0", f"{phi_c:g}", "1"], fontsize=FS["tick"] - 0.5)
        b.set_yticklabels([])
        b.set_xlabel("\u03c6 (z)", fontsize=FS["lab"] - 0.5, labelpad=1)
        for nm, lo, hi in bands:
            if min(hi, zhi) - max(lo, zlo) > 1.2:
                b.text(0.04, 0.5 * (max(lo, zlo) + min(hi, zhi)), nm, fontsize=FS["ann"] - 0.8, va="center",
                       ha="left", color="#333333", zorder=6,
                       transform=mtrans.blended_transform_factory(b.transAxes, b.transData),
                       bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
    h = [Line2D([], [], ls="", marker="o", ms=3.4, color=CAT_COL[c], label=c) for c in CATS]
    h += [Line2D([], [], color="#111111", lw=1.0, label="Li metal front"),
          Line2D([], [], color="#C23B2B", lw=1.0, ls=(0, (4, 2)), label="SEI outer boundary (\u03c6 < \u03c6$_c$)"),
          Line2D([], [], color="#111111", lw=1.0, label="\u03c6 = product fraction"),
          Patch(color="#3E6FB0", alpha=0.35, label="SEI products"), Patch(color="#BDB5A0", alpha=0.55, label="electrolyte")]
    axs[0].legend(handles=h, fontsize=FS["leg"] - 0.8, frameon=False, loc="upper left", ncol=6,
                  bbox_to_anchor=(0.0, -0.13), handletextpad=0.3, columnspacing=1.0)


def _fmt_clock(v, _p=None):
    p = 10 ** v
    for f, u in ((1e9, "ms"), (1e6, "\u00b5s"), (1e3, "ns")):
        if p >= f * 0.999:
            return f"{p / f:g} {u}"
    return f"{p:g} ps"


def _clock_axis(ax, S, ctx, ylabel=None):
    """MD + kMC time on u = log10(1 + t / 1 ps): starts at t = 0, ticks 0, 10^n ps."""
    c = S("p3_clock_series.csv")
    if len(c):
        hi = float(c["u_clock"].max())
        ax.set_xlim(0.0, hi * 1.01)
        top = int(np.floor(hi))
        step = max(1, int(np.ceil(top / 5)))
        ex = list(range(1 if top >= 3 else 0, top + 1, step))       # 10^0 sits too close to 0 on long axes
        ax.set_xticks([0.0] + [float(fwd(10.0 ** e)) for e in ex])
        ax.set_xticklabels(["0"] + [f"$10^{{{e}}}$" for e in ex])
        ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("MD + kMC time (ps)", fontsize=FS["lab"])
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=FS["lab"])


def _clock_band(ax, S, ctx, quantity, ls="-", alpha=0.18):
    c = S("p3_clock_series.csv")
    d = c[c["quantity"] == quantity] if len(c) else c
    for i, g in enumerate(ctx["groups"]):
        _band(ax, d[d["group"] == g], "u_clock", group_color(g, i), ls=ls, alpha=alpha, label=glab(g))
    return len(d)


def panel_3b(ax, S, ctx):
    _ax(ax)
    _clock_axis(ax, S, ctx, "SEI thickness (\u00c5)")
    if not _clock_band(ax, S, ctx, "SEI thickness"):
        _nodata(ax, "no thickness data")
    ax.set_ylim(bottom=0)


def panel_3c(axs, S, ctx):
    for k, (ax, q) in enumerate(zip(axs, QUANT)):
        _ax(ax)
        _clock_axis(ax, S, ctx, "remaining fraction (/ t = 0)" if k == 0 else None)
        _clock_band(ax, S, ctx, q)
        ax.set_ylim(0, 1.12)
        ax.text(0.97, 0.98, q, transform=ax.transAxes, ha="right", va="top", fontsize=FS["ann"],
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
        if k:
            ax.set_yticklabels([])


def panel_4d(ax, S, ctx):
    _ax(ax)
    _clock_axis(ax, S, ctx, "broken original bonds per anion")
    _clock_band(ax, S, ctx, "broken bonds per FSI", alpha=0.12)
    _clock_band(ax, S, ctx, "broken bonds per PF6", ls=(0, (3, 1.5)), alpha=0.12)
    ax.set_ylim(bottom=0)
    ax.legend(handles=[Line2D([], [], color="#555", lw=LW, label="FSI$^-$"),
                       Line2D([], [], color="#555", lw=LW, ls=(0, (3, 1.5)), label="PF$_6^-$")],
              fontsize=FS["leg"], frameon=False, loc="upper left")


def _zone_edges_group(S, g):
    Z = S("p4_zones_groups.csv")
    if len(Z) and g in set(Z["group"]):
        r = Z[Z["group"] == g].iloc[0]
        return [0.0, float(r["z1_A"]), float(r["z2_A"]), float(r["z_sei_A"])], int(r["n_cases"])
    Z = S("p4_zones.csv")
    z = Z[Z["group"] == g] if len(Z) else Z
    if len(z):
        return [0.0, z["z1_A"].median(), z["z2_A"].median(), z["z_sei_A"].median()], len(z)
    return None, 0


def _group_profile(S, g):
    P = S("p4a_profiles_groups.csv")
    if P.empty or g not in set(P["group"]):
        return None
    return P[P["group"] == g].rename(columns={"density_mean_nm3": "density"})


def _profile_axes(ax, d, e, ymax=None, xmax=None, zone_labels=True, legend=False):
    ym = 0.0
    for sp in KEY4:
        dd = d[d["species"] == sp].sort_values("z_A")
        if len(dd) and dd["density"].max() > 0:
            ax.plot(dd["z_A"], dd["density"], lw=LW, color=SPEC_COL[sp], label=SPEC_TEX[sp])
            ym = max(ym, dd["density"].max())
    ymax = ymax or ym or 1.0
    for sp, col, lab in (("EC", "#BDB5A0", "EC (scaled)"), ("Li metal", "#9E9E9E", "Li metal (scaled)")):
        dd = d[d["species"].isin([sp] if sp == "EC" else ["Li metal", "Li metal_fixed"])]
        dd = dd.groupby("z_A", as_index=False)["density"].sum()
        if len(dd) and dd["density"].max() > 0:
            ax.fill_between(dd["z_A"], 0, dd["density"] / dd["density"].max() * 0.45 * ymax, color=col, alpha=0.35,
                            lw=0, label=lab, zorder=0.5)
    if e and all(np.isfinite(x) for x in e):
        tr = mtrans.blended_transform_factory(ax.transData, ax.transAxes)
        for i, zn in enumerate(ZONES):
            ax.axvspan(e[i], e[i + 1], color=ZONE_COL[zn], alpha=0.55, lw=0, zorder=0)
            if zone_labels:
                ax.text(0.5 * (e[i] + e[i + 1]), 1.01, zn, transform=tr, ha="center", va="bottom", fontsize=FS["ann"],
                        color="#555555")
        ax.axvline(e[3], color="#C23B2B", lw=0.9, ls=(0, (4, 2)))
        ax.set_xlim(-4, xmax if xmax else e[3] + 8)
    elif xmax:
        ax.set_xlim(-4, xmax)
    ax.set_ylim(0, ymax * 1.5 if legend else ymax * 1.12)
    ax.set_xlabel("height above Li surface (\u00c5)", fontsize=FS["lab"])
    ax.set_ylabel("number density (nm$^{-3}$)", fontsize=FS["lab"])
    if legend:
        ax.legend(fontsize=FS["leg"] - 0.5, frameon=False, loc="upper right", ncol=5, columnspacing=0.9,
                  handlelength=1.4)


def panel_4a(ax, S, ctx):
    _ax(ax)
    scope = str(ctx["pc"].get("profile_scope", "group"))
    g = ctx.get("representative_group")
    if scope == "group" and _group_profile(S, g) is not None:
        d = _group_profile(S, g)
        e, n = _zone_edges_group(S, g)
        title = f"{glab(g)}: mean of {int(d['n_cases'].max())} trajectories, last {ctx['pc']['final_window_ps']:g} ps"
    else:
        c = ctx.get("representative")
        P, Z = S("p4a_profiles_cases.csv"), S("p4_zones.csv")
        if P.empty or c not in set(P["case"]):
            _nodata(ax, "no profiles")
            return
        d = P[P["case"] == c].rename(columns={"density_smooth_nm3": "density"})
        z = Z[Z["case"] == c]
        e = [0.0, float(z["z1_A"].iloc[0]), float(z["z2_A"].iloc[0]), float(z["z_sei_A"].iloc[0])] if len(z) else None
        title = f"{c}, last {ctx['pc']['final_window_ps']:g} ps"
    _profile_axes(ax, d, e, legend=True)
    ax.set_title(title, fontsize=FS["ann"], loc="right", pad=10, color="#555555")


def figure_4a_by_group(S, ctx, out):
    """PaperFig4a_by_electrolyte: panel 4a for every electrolyte with common axes."""
    G = [g for g in ctx["groups"] if _group_profile(S, g) is not None]
    if not G:
        return
    prof = {g: _group_profile(S, g) for g in G}
    zed = {g: _zone_edges_group(S, g) for g in G}
    ymax = max(float(prof[g][prof[g]["species"].isin(KEY4)]["density"].max() or 0) for g in G) or 1.0
    xmax = max([e[3] for e, _n in zed.values() if e and np.isfinite(e[3])] or [20.0]) + 8
    nc = 2 if len(G) > 1 else 1
    nr = int(np.ceil(len(G) / nc))
    fig = plt.figure(figsize=(177.8 * MM, (18 + 62 * nr) * MM))
    gs = fig.add_gridspec(nr, nc, hspace=0.55, wspace=0.22, top=1 - 14 / (18 + 62 * nr), bottom=0.08, left=0.08,
                          right=0.98)
    Z = S("p4_zones_groups.csv")
    for k, g in enumerate(G):
        ax = fig.add_subplot(gs[k // nc, k % nc])
        _ax(ax)
        e, n = zed[g]
        _profile_axes(ax, prof[g], e, ymax=ymax, xmax=xmax)
        sd = ""
        if len(Z) and g in set(Z["group"]):
            r = Z[Z["group"] == g].iloc[0]
            if np.isfinite(r.get("z_sei_sd_A", np.nan)):
                sd = f" \u00b1 {r['z_sei_sd_A']:.1f}"
        ax.set_title(f"{glab(g)}   (n = {n}; z$_{{SEI}}$ = {e[3]:.1f}{sd} \u00c5)" if e else glab(g),
                     fontsize=FS["title"] + 0.5, loc="left", pad=10, color=group_color(g, ctx["groups"].index(g)))
        if k % nc:
            ax.set_ylabel("")
        _letter(ax, "abcdefgh"[k])
    h = [Line2D([], [], color=SPEC_COL[s], lw=LW, label=SPEC_TEX[s]) for s in KEY4]
    h += [Patch(color="#BDB5A0", alpha=0.35, label="EC (scaled)"), Patch(color="#9E9E9E", alpha=0.35, label="Li metal (scaled)"),
          Line2D([], [], color="#C23B2B", lw=0.9, ls=(0, (4, 2)), label="SEI outer boundary")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.998), ncol=5, frameon=False, fontsize=FS["leg"],
               handlelength=1.5, columnspacing=1.2)
    save_figure(fig, out, "PaperFig4a_by_electrolyte", [
        "Smoothed number density of the key SEI species in the final window (last final_window_ps of every "
        "trajectory), mean over the trajectories of each electrolyte; common axes. Background: SEI thirds "
        "(median z1, z2, z_SEI over the trajectories of the electrolyte; p4_zones_groups.csv). EC and Li metal "
        "scaled to 45 % of the common maximum. Source: p4a_profiles_groups.csv."])
    plt.close(fig)


def panel_4b(ax, S, ctx):
    M, X = S("p4b_median_heights.csv"), S("p4b_xps_order.csv")
    _ax(ax)
    xo = list(ctx["pc"]["xps_order"])
    if M.empty:
        _nodata(ax, "no species heights")
        return
    G = ctx["groups"]
    for i, g in enumerate(G):
        for j, sp in enumerate(xo):
            v = M[(M["group"] == g) & (M["species"] == sp)]["median_z_A"].dropna().to_numpy(float)
            if not len(v):
                continue
            y = j + (i - (len(G) - 1) / 2) * 0.17
            q = np.percentile(v, [25, 50, 75])
            ax.plot([q[0], q[2]], [y, y], color=group_color(g, i), lw=1.2, solid_capstyle="round")
            ax.plot([q[1]], [y], "o", ms=3.2, color=group_color(g, i), mec="white", mew=0.4)
    ax.set_yticks(range(len(xo)))
    ax.set_yticklabels([SPEC_TEX.get(s, s) for s in xo], fontsize=FS["tick"] + 0.5)
    ax.set_ylim(len(xo) - 0.5, -0.5)
    ax.set_xlabel("median height above Li surface (\u00c5)", fontsize=FS["lab"])
    ax.set_ylabel("reference depth order (inner \u2192 outer)", fontsize=FS["lab"] - 0.5)
    if len(X):
        tcol = "kendall_tau_b" if "kendall_tau_b" in X else "kendall_tau"
        n = int(X["n_species"].max()) if "n_species" in X else len(xo)
        parts = []
        for r in X.itertuples():
            p = getattr(r, "p_value", np.nan)
            parts.append(f"{_short(r.group)} {getattr(r, tcol):.2f}" + (f" (p {p:.2g})" if np.isfinite(p) else ""))
        lines = [";  ".join(parts[i:i + 2]) for i in range(0, len(parts), 2)]
        ax.set_title(f"Kendall \u03c4$_b$ vs reference order (n = {n} species)\n" + "\n".join(lines),
                     fontsize=FS["ann"] - 0.6, pad=3, loc="left", color="#555555")


def panel_4c(ax, S, ctx):
    C = S("p4c_inorganic_share.csv")
    _ax(ax)
    if C.empty:
        _nodata(ax, "no shares")
        return
    C = C[C["zone_definition"] == "thirds of z_sei"]
    zones = list(ZONES) + ["whole SEI"]
    G = ctx["groups"]
    w = 0.8 / max(len(G), 1)
    rng = np.random.default_rng(3)
    for i, g in enumerate(G):
        col = group_color(g, i)
        for j, zn in enumerate(zones):
            v = 100 * C[(C["group"] == g) & (C["zone"] == zn)]["inorganic_share"].dropna().to_numpy(float)
            if not len(v):
                continue
            x = j + (i - (len(G) - 1) / 2) * w
            ax.bar(x, v.mean(), w * 0.85, color=col, alpha=0.30, lw=0)
            ax.errorbar(x, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, color=col, lw=0.8, capsize=1.5)
            ax.scatter(x + rng.uniform(-w * 0.22, w * 0.22, len(v)), v, s=4, color=col, lw=0, zorder=3)
    ax.set_xticks(range(len(zones)))
    ax.set_xticklabels(["inner", "middle", "outer", "whole"], fontsize=FS["tick"])
    ax.set_ylim(0, 105)
    ax.set_ylabel("inorganic atom share (%)", fontsize=FS["lab"])


def panel_4e(ax, S, ctx):
    L = S("p4e_li_coordination.csv")
    _ax(ax)
    if L.empty:
        _nodata(ax, "no Li coordination")
        return
    G = ctx["groups"]
    els = [e for e in ("F", "O", "N", "S", "C") if e in set(L["element"])]
    ecol = {"F": "#009E73", "O": "#A23B72", "N": "#3C5488", "S": "#E6C229", "C": "#6E6E6E"}
    w = 0.8 / max(len(G), 1)
    ticks, labs = [], []
    for j, zn in enumerate(ZONES):
        for i, g in enumerate(G):
            x = j + (i - (len(G) - 1) / 2) * w
            bottom = 0.0
            for el in els:
                v = L[(L["group"] == g) & (L["zone"] == zn) & (L["element"] == el)]["CN"].mean()
                v = 0.0 if not np.isfinite(v) else v
                ax.bar(x, v, w * 0.88, bottom=bottom, color=ecol[el], lw=0)
                bottom += v
            ax.plot([x - w * 0.44, x + w * 0.44], [bottom + 0.06] * 2, color=group_color(g, i), lw=2.2,
                    solid_capstyle="butt")
            ticks.append(x)
            labs.append(_short(g))
        ax.text(j, -0.16, zn, transform=mtrans.blended_transform_factory(ax.transData, ax.transAxes), ha="center",
                va="top", fontsize=FS["tick"])
    ax.set_xticks(ticks)
    ax.set_xticklabels(labs, fontsize=FS["tick"] - 1, rotation=90)
    ax.set_ylabel("Li coordination number", fontsize=FS["lab"])
    ax.legend(handles=[Patch(color=ecol[e], label=f"Li\u2013{e}") for e in els], fontsize=FS["leg"] - 0.5,
              frameon=False, loc="upper left", ncol=len(els), handlelength=1.0, columnspacing=0.8,
              bbox_to_anchor=(0, 1.12))


# =========================================================================== Figure 5
def panel_5a(ax, S, ctx):
    """Scheme: EC, the two ring-opening reactions (reaction type on the arrows) and their first products."""
    from .schemes import scheme_ec
    scheme_ec(ax, FS["ann"] + 0.3, fig5_products(ctx))


def fig5_products(ctx):
    """Species of the Fig 5a scheme (v6.28): IDs from paper.fig5_ids; formula and charge from species_registry.csv,
    i.e. species_ids_lock.csv, so the scheme shows exactly what the lock says."""
    import pandas as pd
    ids = ctx["pc"].get("fig5_ids") or {}
    info = {"EC": {"id": ids.get("EC", ""), "formula": "C3H4O3", "charge": ""},
            "acyl": {"id": ids.get("acyl_open", ""), "formula": "C3H4O3", "charge": ""},
            "alkyl": {"id": ids.get("alkyl_open", ""), "formula": "C3H4O3", "charge": ""}}
    reg = ctx.get("registry_csv")
    if reg and os.path.isfile(reg):
        R = pd.read_csv(reg)
        by = {str(r["id"]): r for _, r in R.iterrows()}
        for role, key in (("EC", "EC"), ("acyl", "acyl_open"), ("alkyl", "alkyl_open")):
            sid = str(ids.get(key, ""))
            if sid in by:
                r = by[sid]
                q = r.get("charge")
                info[role] = {"id": sid, "formula": str(r["formula"]),
                              "charge": "" if (q is None or (isinstance(q, float) and np.isnan(q))) else str(q)}
            elif sid:
                print(f"[paper] Fig 5a: {sid} ({key}) is not in species_registry.csv; formula not checked")
    return info


def panel_5b(ax, S, ctx):
    """Pooled over all trajectories: number of ring openings vs opening height, acyl up / alkyl down."""
    D, Sm = S("p5b_depth_pooled.csv"), S("p5b_depth_summary.csv")
    _ax(ax)
    d = D[D["group"] == "all"] if len(D) else D
    if d.empty or (d["acyl"].sum() + d["alkyl"].sum()) == 0:
        _nodata(ax, "no EC openings")
        return
    w = float((d["z_hi_A"] - d["z_lo_A"]).median())
    e, _n = _zone_edges_group(S, "all")
    zmax = float(d[(d["acyl"] + d["alkyl"]) > 0]["z_hi_A"].max())
    if e and all(np.isfinite(x) for x in e):
        tr = mtrans.blended_transform_factory(ax.transData, ax.transAxes)
        for i, zn in enumerate(ZONES):
            ax.axvspan(e[i], e[i + 1], color=ZONE_COL[zn], alpha=0.6, lw=0, zorder=0)
            ax.text(0.5 * (e[i] + e[i + 1]), 1.01, zn, transform=tr, ha="center", va="bottom", fontsize=FS["ann"] - 0.3,
                    color="#555555")
        ax.axvline(e[3], color="#C23B2B", lw=0.8, ls=(0, (4, 2)))
        zmax = max(zmax, e[3] + 2)
    ax.bar(d["z_mid_A"], d["acyl"], w * 0.92, color=PATH_COL[PATH_ACYL], alpha=0.8, lw=0)
    ax.bar(d["z_mid_A"], -d["alkyl"], w * 0.92, color=PATH_COL[PATH_ALKYL], alpha=0.8, lw=0)
    ax.axhline(0, color="#333333", lw=0.6)
    ym = max(d["acyl"].max(), d["alkyl"].max()) * 1.25
    ax.set_ylim(-ym, ym)
    ax.set_xlim(float(d["z_lo_A"].min()), zmax)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: f"{abs(v):g}"))
    ax.set_xlabel("height above Li surface at the opening (\u00c5)", fontsize=FS["lab"])
    ax.set_ylabel("EC ring openings, all trajectories", fontsize=FS["lab"])
    if len(Sm):
        s = Sm[Sm["group"] == "all"]
        for p, sign in ((PATH_ACYL, 1), (PATH_ALKYL, -1)):
            r = s[s["path"] == p]
            if len(r) and np.isfinite(r["median_z_A"].iloc[0]):
                m = float(r["median_z_A"].iloc[0])
                ax.plot([m], [sign * ym * 0.92], marker="v" if sign > 0 else "^", ms=4.5, color=PATH_COL[p],
                        mec="white", mew=0.4, zorder=5)
                ax.text(m + 0.25 * w + 0.3, sign * ym * 0.92, f"median {m:.1f} \u00c5", ha="left", va="center",
                        fontsize=FS["ann"] - 0.6, color=PATH_COL[p])


def panel_5c(ax, S, ctx):
    C = S("p5a_path_counts_cases.csv")
    _ax(ax)
    if C.empty:
        _nodata(ax, "no EC openings")
        return
    G = [g for g in ctx["groups"] if g in set(C["group"])]
    rng = np.random.default_rng(5)
    for j, g in enumerate(G):
        d = C[C["group"] == g]
        for p, off in ((PATH_ACYL, -0.18), (PATH_ALKYL, 0.18)):
            v = d[p].to_numpy(float)
            ax.bar(j + off, v.mean(), 0.34, color=PATH_COL[p], alpha=0.75, lw=0)
            if len(v) > 1:
                ax.errorbar(j + off, v.mean(), yerr=v.std(ddof=1), color="#333", lw=0.7, capsize=1.5)
            ax.scatter(j + off + rng.uniform(-0.07, 0.07, len(v)), v, s=4, color="#222", lw=0, zorder=3)
    ax.set_xticks(range(len(G)))
    ax.set_xticklabels([glab(g) for g in G], fontsize=FS["tick"])
    ax.set_ylabel("EC ring openings per trajectory", fontsize=FS["lab"])
    ax.set_ylim(0, ax.get_ylim()[1] * 1.08)


def panel_5e(ax, S, ctx):
    """v6.26: when the rings open - EC openings vs MD + kMC time, pooled over all trajectories (acyl up, alkyl
    down), bins of 0.25 decades on u = log10(1 + t / 1 ps); triangles: medians."""
    E = S("p5a_ec_molecules.csv")
    _ax(ax)
    if E.empty or "t_open_clock_ps" not in E:
        _nodata(ax, "no opening times")
        return
    E = E[E["opened"].astype(bool) & E["t_open_clock_ps"].notna()]
    u = fwd(E["t_open_clock_ps"].to_numpy(float))
    hi = float(np.nanmax(u)) if len(u) else 1.0
    bins = np.arange(0.0, hi + 0.25, 0.25)
    ym, meds = 1.0, []
    for p, sign in ((PATH_ACYL, 1), (PATH_ALKYL, -1)):
        v = fwd(E[E["path"] == p]["t_open_clock_ps"].to_numpy(float))
        if not len(v):
            continue
        h, _e = np.histogram(v, bins)
        ax.bar(0.5 * (bins[1:] + bins[:-1]), sign * h, 0.23, color=PATH_COL[p], alpha=0.85, lw=0)
        ym = max(ym, h.max())
        meds.append((float(np.median(v)), sign, p))
    for m, sign, p in meds:
        ax.plot([m], [sign * ym * 1.08], marker="v" if sign > 0 else "^", ms=4.5, color=PATH_COL[p],
                mec="white", mew=0.4, zorder=5)
        ax.text(m + 0.08, sign * ym * 1.08, f"median {inv(m):.3g} ps" if inv(m) < 1e3 else
                f"median {inv(m) / 1e3:.3g} ns" if inv(m) < 1e6 else f"median {inv(m) / 1e6:.3g} \u00b5s",
                ha="left", va="center", fontsize=FS["ann"], color=PATH_COL[p])
    ax.axhline(0, color="#333", lw=0.6)
    ax.set_ylim(-ym * 1.22, ym * 1.22)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v_, _p: f"{abs(v_):g}"))
    top = int(np.floor(hi))
    ex = list(range(1 if top >= 3 else 0, top + 1, max(1, int(np.ceil(top / 6)))))
    ax.set_xlim(0, hi + 0.25)
    ax.set_xticks([0.0] + [float(fwd(10.0 ** e)) for e in ex])
    ax.set_xticklabels(["0"] + [f"$10^{{{e}}}$" for e in ex])
    ax.set_xlabel("MD + kMC time of the opening (ps)", fontsize=FS["lab"])
    ax.set_ylabel("EC ring openings, all trajectories", fontsize=FS["lab"])


def panel_5d(ax, S, ctx):
    E = S("p5a_ec_molecules.csv")
    _ax(ax)
    col = str(ctx["pc"].get("fig5_env_metric", "z_rel_A"))
    if E.empty or "path" not in E or col not in E:
        _nodata(ax, "no openings")
        return
    E = E[E["opened"].astype(bool)]
    G = [g for g in ctx["groups"] if g in set(E["group"])]
    for j, g in enumerate(G):
        for p, side in ((PATH_ACYL, "left"), (PATH_ALKYL, "right")):
            v = E[(E["group"] == g) & (E["path"] == p)][col].to_numpy(float)
            _violin(ax, v, j, PATH_COL[p], width=0.8, side=side)
    if col == "z_rel_A":
        Z = S("p4_zones_groups.csv")
        for j, g in enumerate(G):
            if len(Z) and g in set(Z["group"]):
                r = Z[Z["group"] == g].iloc[0]
                for zz, ls in ((r["z1_A"], ":"), (r["z2_A"], ":"), (r["z_sei_A"], (0, (4, 2)))):
                    if np.isfinite(zz):
                        ax.plot([j - 0.42, j + 0.42], [zz, zz], color="#9A9A9A", lw=0.6, ls=ls, zorder=0)
    ax.set_xticks(range(len(G)))
    ax.set_xticklabels([glab(g) for g in G], fontsize=FS["tick"])
    ax.set_ylabel(ENV_LAB.get(col, col), fontsize=FS["lab"] - 0.3)
    ax.set_ylim(bottom=min(0, np.nanmin(E[col]) if E[col].notna().any() else 0))
    if col == "z_rel_A":
        ax.text(0.99, 0.98, "grey lines: zone edges, dashed: SEI boundary", transform=ax.transAxes, ha="right",
                va="top", fontsize=FS["ann"] - 1, color="#777777")


# =========================================================================== assembly
NOTES = {
    "PaperFig3a": "Snapshots (slab of snapshot_slab_A along y) of the representative trajectory (fresh trajectory of "
                  "paper.snapshot_group with the final z_sei closest to the group median) when its SEI thickness first "
                  "reaches snapshot_growth of its final value, and in the last frame; t = MD + kMC clock. Side panels: "
                  "phi(z) = P/(P+E) of that frame. Source: p3a_snapshots.csv, p3a_snapshot_profiles.csv.",
    "PaperFig3b": "SEI thickness z_sei (phi = sei_phi crossing) per 5-ps block on the accumulated MD + kMC clock; every "
                  "trajectory held constant across kMC waiting times; group mean +- SD drawn only where at least "
                  "max(min_cases, min_case_frac x trajectories) cover the clock time; smoothed over clock_smooth decades. "
                  "Source: p3_clock_series.csv, p3_clock_cases.csv.",
    "PaperFig3c": "Remaining intact EC, intact anions and mobile metallic Li relative to t = 0 on the MD + kMC clock "
                  "(same averaging as b). Source: p3_clock_series.csv.",
    "PaperFig4a": "Smoothed number density of the key species in the final window and the SEI thirds (z_SEI / 3 zones) of "
                  "the representative electrolyte; EC and Li metal scaled. Source: p4a_profiles_*.csv, p4_zones*.csv.",
    "PaperFig4b": "Median height of key species (median and IQR over trajectories); rows in the reference depth order "
                  "(paper.xps_order / xps_reference). Kendall tau_b = rank correlation between the reference order and "
                  "the simulated order of the median heights (+1 identical, -1 reversed); with n = 5 species only "
                  "tau = 1 reaches p < 0.05. Source: p4b_*.csv.",
    "PaperFig4c": "Inorganic atom share per SEI third (inner, middle, outer; whole SEI = below z_SEI): bars = mean, error = SD, dots = trajectories. Source: "
                  "p4c_inorganic_share.csv.",
    "PaperFig4d": "Fraction of original bonds broken per FSI- (solid) and PF6- (dashed) on the MD + kMC clock (same "
                  "averaging as Fig 3b). Source: p3_clock_series.csv.",
    "PaperFig4e": "Li-X coordination numbers of mobile non-metallic Li per zone and electrolyte (coloured bar on top = "
                  "electrolyte). Source: p4e_li_coordination.csv.",
    "PaperFig5a": "EC and the two ring-opening reactions: the reaction type is written on each arrow, the cleaved bond is highlighted in the path colour. The first products are 2D structures of the closed-shell neutral C3H4O3 isomers that keep the bonds of each opening: acyl C\u2013O cleavage gives 2-formyloxyacetaldehyde (ID-004), alkyl O\u2013C cleavage gives ethenyl hydrogen carbonate (ID-005); the open-shell (radical) precursors are not drawn. IDs and formulas from species_ids_lock.csv (via species_registry.csv; paper.fig5_ids).",
    "PaperFig5b": "EC ring openings vs the height of the first broken ring bond above the Li surface at the moment of "
                  "the opening, pooled over all trajectories (acyl up, alkyl down, bins of depth_bin_A); background: "
                  "median SEI thirds of all trajectories; triangles: medians (Cliff's delta and Mann-Whitney p "
                  "of the two height distributions: p5b_depth_summary.csv). Source: p5b_depth_pooled.csv.",
    "PaperFig5c": "EC ring openings per trajectory by electrolyte: bars = mean, error = SD, dots = trajectories "
                  "(totals and acyl-dominant trajectories: p5a_path_counts_groups.csv). Source: p5a_path_counts_*.csv.",
    "SI_PaperFig5d_opening_height": "Opening height (paper.fig5_env_metric) by electrolyte, left half acyl, right half alkyl (median and "
                  "IQR marked); grey lines: SEI-third edges (z_SEI/3, 2 z_SEI/3) of the electrolyte. Source: p5a_ec_molecules.csv.",
    "PaperFig5d": "EC ring openings vs the MD + kMC time of the opening (MD time + kMC waiting times before it), pooled "
                  "over all trajectories, acyl up, alkyl down, bins of 0.25 decades; triangles: medians. Source: "
                  "p5a_ec_molecules.csv (t_open_clock_ps).",
}


def _fig3_core(S, ctx, fig, gs):
    g0 = gs[0, :].subgridspec(1, 6, width_ratios=[2.4, 0.75] * 3, wspace=0.12)
    axa = [fig.add_subplot(g0[0, i]) for i in range(6)]
    panel_3a(axa, S, ctx)
    _letter(axa[0], "a")
    ax = fig.add_subplot(gs[1, 0])
    panel_3b(ax, S, ctx)
    _letter(ax, "b")
    gd = gs[1, 1].subgridspec(1, 3, wspace=0.12)
    axd = [fig.add_subplot(gd[0, i]) for i in range(3)]
    panel_3c(axd, S, ctx)
    _letter(axd[0], "c")


def figure_si_opening_height(S, ctx, out):
    """Supporting information (v6.29): opening height per electrolyte, the former panel d of PaperFig5 - violins of the
    height of the first broken ring bond above the Li surface, acyl left and alkyl right of every electrolyte."""
    fig = plt.figure(figsize=(84.6 * MM, 72 * MM))             # JACS single column
    ax = fig.add_subplot(111)
    panel_5d(ax, S, ctx)
    path_legend(fig, 0.995)
    save_figure(fig, os.path.join(out, "SI"), "SI_PaperFig5d_opening_height",
                [NOTES["SI_PaperFig5d_opening_height"]])
    plt.close(fig)


def _single(stem, fn, size_mm, S, ctx, out, n=None, ratios=None, legend="group"):
    fig = plt.figure(figsize=(size_mm[0] * MM, size_mm[1] * MM))
    if n:
        gs = fig.add_gridspec(1, n, width_ratios=ratios, wspace=0.35 if not ratios else 0.12, top=0.82)
        axs = [fig.add_subplot(gs[0, i]) for i in range(n)]
        fn(axs, S, ctx)
    else:
        fig.subplots_adjust(top=0.82)
        fn(fig.add_subplot(111), S, ctx)
    if legend == "group":
        group_legend(fig, ctx["groups"])
    elif legend == "path":
        path_legend(fig)
    save_figure(fig, out, stem, [NOTES.get(stem, "")])
    plt.close(fig)


def draw_all(src, out, ctx):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.simplefilter("ignore", UserWarning)
        return _draw_all(src, out, ctx)


OBSOLETE_FIGS = ("PaperFig5e", "PaperFig5f", "PaperFig5_carbonyl_first_v620", "PaperFig3_stage_resolved",
                 "PaperFig3_growth_", "PaperFigS_time_axis", "PaperFig3d", "PaperFig3e", "SI_PaperFig_FSI",
                 "SI_PaperFig_PF6", "SI_PaperFig_CO_deox")


def _draw_all(src, out, ctx):
    set_style(600)
    S = Src(src)
    G = ctx["groups"]
    W = 177.8                                              # JACS double column (7 in)
    os.makedirs(out, exist_ok=True)
    for d_ in (out, os.path.join(out, "panels"), os.path.join(out, "SI")):
        for f in os.listdir(d_) if os.path.isdir(d_) else []:
            if f.startswith(OBSOLETE_FIGS):
                os.remove(os.path.join(d_, f))
    # ------------------------------------------------ Figure 3
    fig = plt.figure(figsize=(W * MM, 150 * MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.45, 1], width_ratios=[1, 1.55], hspace=0.5, wspace=0.22,
                          top=0.92, bottom=0.08, left=0.07, right=0.97)
    _fig3_core(S, ctx, fig, gs)
    group_legend(fig, G, 0.995)
    save_figure(fig, out, "PaperFig3_growth", [NOTES[k] for k in NOTES if k.startswith("PaperFig3")])
    plt.close(fig)
    # ------------------------------------------------ Figure 4
    fig = plt.figure(figsize=(W * MM, 175 * MM))
    gs = fig.add_gridspec(2, 3, hspace=0.75, wspace=0.42, top=0.92, bottom=0.10, left=0.08, right=0.98)
    ax = fig.add_subplot(gs[0, 0:2])
    panel_4a(ax, S, ctx)
    _letter(ax, "a")
    ax = fig.add_subplot(gs[0, 2])
    panel_4b(ax, S, ctx)
    _letter(ax, "b", -30)
    for c, fn, l in ((0, panel_4c, "c"), (1, panel_4d, "d"), (2, panel_4e, "e")):
        ax = fig.add_subplot(gs[1, c])
        fn(ax, S, ctx)
        _letter(ax, l)
    group_legend(fig, G, 0.995)
    save_figure(fig, out, "PaperFig4_stratification", [NOTES[k] for k in NOTES if k.startswith("PaperFig4")])
    plt.close(fig)
    figure_4a_by_group(S, ctx, out)
    try:                                                 # SI: CO evolution
        from .figs_co import figure_co_evolution
        figure_co_evolution(S, ctx, out)
    except Exception:
        import traceback
        print(f"[FAIL] SI CO-evolution figure\n{traceback.format_exc()}")
    # ------------------------------------------------ Figure 5 (a scheme | b depth ; c counts | d opening time)
    fig = plt.figure(figsize=(W * MM, 150 * MM))             # JACS double column; <= 232.8 mm with the caption
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], width_ratios=[1.0, 1.0], hspace=0.5, wspace=0.32,
                          top=0.90, bottom=0.08, left=0.08, right=0.98)
    ax = fig.add_subplot(gs[0, 0])
    panel_5a(ax, S, ctx)
    _letter(ax, "a", 0)
    for pos, fn, l in ((gs[0, 1], panel_5b, "b"), (gs[1, 0], panel_5c, "c"), (gs[1, 1], panel_5e, "d")):
        ax = fig.add_subplot(pos)
        fn(ax, S, ctx)
        _letter(ax, l)
    path_legend(fig, 0.995)
    save_figure(fig, out, "PaperFig5_carbonyl_first", [NOTES[k] for k in NOTES if k.startswith("PaperFig5")]
                + [f"C3 decision: {ctx['c3']} ({ctx['c3_reason']})"])
    plt.close(fig)
    try:                                                     # former panel d (opening height): supporting information
        figure_si_opening_height(S, ctx, out)
    except Exception:
        import traceback
        print(f"[FAIL] SI opening height\n{traceback.format_exc()}")
    # ------------------------------------------------ single panels
    one = os.path.join(out, "panels")
    for stem, fn, size, n, rat, leg in (
            ("PaperFig3a", panel_3a, (177.8, 85), 6, [2.4, 0.75] * 3, "group"),
            ("PaperFig3b", panel_3b, (84.6, 65), None, None, "group"),
            ("PaperFig3c", panel_3c, (120, 60), 3, [1, 1, 1], "group"),
            ("PaperFig4a", panel_4a, (120, 70), None, None, None),
            ("PaperFig4b", panel_4b, (84.6, 75), None, None, "group"),
            ("PaperFig4c", panel_4c, (84.6, 62), None, None, "group"),
            ("PaperFig4d", panel_4d, (84.6, 62), None, None, "group"),
            ("PaperFig4e", panel_4e, (120, 68), None, None, "group"),
            ("PaperFig5a", panel_5a, (150, 60), None, None, None),
            ("PaperFig5b", panel_5b, (150, 65), None, None, "path"),
            ("PaperFig5c", panel_5c, (84.6, 62), None, None, "path"),
            ("PaperFig5d", panel_5e, (84.6, 62), None, None, "path")):
        try:
            _single(stem, fn, size, S, ctx, one, n, rat, leg)
        except Exception as exc:
            import traceback
            print(f"[FAIL] {stem}: {exc}\n{traceback.format_exc()}")
            plt.close("all")
    with open(os.path.join(out, "paper_figure_context.json"), "w") as fh:
        json.dump({k: v for k, v in ctx.items() if k in ("groups", "c3", "c3_reason", "representative",
                                                         "representative_group", "registry_csv")},
                  fh, indent=2, default=float)
