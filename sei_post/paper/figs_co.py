"""SI figure SI_PaperFig_CO_evolution (same layout as PaperFig5_carbonyl_first), drawn from pC_*.csv.

  a  scheme: the fates of CO formed from the EC carbonyl, reaction type on the arrows, products as 2D structures
  b  flow of all CO, pooled: CO formed -> first product -> final product (band width = number of CO)
  c  final product of the CO (fragment of its carbonyl C) per electrolyte
  d  final attribution of BOTH atoms of every CO: where the C and the O end up (a deoxygenation gives one carbide C
     and one O2-), pooled and per electrolyte
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path

from ..plots.style import MM, save_figure
from . import figs as F
from .schemes import CO_COL, CO_FINAL, scheme_co

SHORT = {"stays CO": "stays CO", "CO gas (released)": "CO (gas)", "CO (in the SEI)": "CO (in SEI)",
         "CxOy (C\u2013C coupled)": "C$_x$O$_y^{x-}$", "C (carbide)": "C$^{x-}$", "O2- (Li2O)": "O$^{2-}$",
         "CO2 / CO3 (re-oxidised)": "CO$_2$ / CO$_3^{2-}$", "organic (C\u2013H)": "organic (C\u2013H)",
         "anion-derived (F/S/N/P)": "with F/S/N/P", "other": "other"}


def _ribbon(ax, x0, y0a, y0b, x1, y1a, y1b, col, alpha=0.35):
    dx = (x1 - x0) / 2
    v = [(x0, y0a), (x0 + dx, y0a), (x1 - dx, y1a), (x1, y1a), (x1, y1b), (x1 - dx, y1b), (x0 + dx, y0b), (x0, y0b),
         (x0, y0a)]
    c = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4,
         Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(v, c), fc=col, ec="none", alpha=alpha, zorder=1))


def _spread(ys, gap):
    """Label positions (descending y) at least gap apart, as close as possible to ys."""
    out = list(ys)
    for i in range(1, len(out)):
        out[i] = min(out[i], out[i - 1] - gap)
    shift = max(0.0, -0.02 - out[-1]) if out else 0.0
    return [y + shift for y in out]


def panel_flow(ax, S, ctx):
    fl = S("pC_flow.csv")
    d = fl[fl["group"] == "all"] if len(fl) else fl
    ax.axis("off")
    if d.empty:
        F._nodata(ax, "no CO")
        return
    n = float(d["n"].sum())
    firsts = [c for c in ["stays CO"] + CO_FINAL[2:] if c in set(d["first_product"])]
    finals = [c for c in CO_FINAL if c in set(d["final_category"])]
    gap, w, xs = 0.015, 0.05, (0.0, 0.36, 0.72)
    t1 = {c: d[d["first_product"] == c]["n"].sum() for c in firsts}
    t2 = {c: d[d["final_category"] == c]["n"].sum() for c in finals}

    def stack(names, tot):
        y, pos, span = 1.0, {}, 1.0 - gap * (len(names) - 1)
        for c in names:
            h = span * tot[c] / n
            pos[c] = [y, y - h]
            y -= h + gap
        return pos
    p1, p2 = stack(firsts, t1), stack(finals, t2)
    col1 = {c: CO_COL["CO"] if c == "stays CO" else CO_COL.get(c, "#999") for c in firsts}
    ax.add_patch(Rectangle((xs[0], 0.0), w, 1.0, color=CO_COL["CO"], zorder=2))
    y0 = 1.0
    for c in firsts:
        _ribbon(ax, xs[0] + w, y0, y0 - t1[c] / n, xs[1], p1[c][0], p1[c][1], col1[c])
        y0 -= t1[c] / n
        ax.add_patch(Rectangle((xs[1], p1[c][1]), w, p1[c][0] - p1[c][1], color=col1[c], zorder=2))
    oo, ii = {c: p1[c][0] for c in firsts}, {c: p2[c][0] for c in finals}
    for c in firsts:
        for f in finals:
            k = d[(d["first_product"] == c) & (d["final_category"] == f)]["n"].sum()
            if k:
                h1, h2 = (p1[c][0] - p1[c][1]) * k / t1[c], (p2[f][0] - p2[f][1]) * k / t2[f]
                _ribbon(ax, xs[1] + w, oo[c], oo[c] - h1, xs[2], ii[f], ii[f] - h2, CO_COL.get(f, "#999"), 0.3)
                oo[c] -= h1
                ii[f] -= h2
    for f in finals:
        ax.add_patch(Rectangle((xs[2], p2[f][1]), w, p2[f][0] - p2[f][1], color=CO_COL.get(f, "#999"), zorder=2))
    fs = F.FS["ann"] - 1.2
    for names, pos, tot, x, ha in ((firsts, p1, t1, xs[1] + w + 0.008, "left"), (finals, p2, t2, xs[2] + w + 0.008,
                                                                                    "left")):
        ys = _spread([(pos[c][0] + pos[c][1]) / 2 for c in names], 0.075)
        for c, y in zip(names, ys):
            ax.text(x, y, f"{SHORT.get(c, c)} {100 * tot[c] / n:.0f} %", va="center", ha=ha, fontsize=fs, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.8))
    for x, t in ((xs[0], f"CO formed\n(n = {int(n)})"), (xs[1], "first\nproduct"), (xs[2], "final\nproduct")):
        ax.text(x + w / 2, 1.03, t, ha="center", va="bottom", fontsize=F.FS["ann"] - 0.6)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.05, 1.2)


def _stacked(ax, G, get, legend_cats=None):
    for j, (x, g, extra) in enumerate(G):
        b = 0.0
        sh, n = get(g, extra)
        for c in CO_FINAL:
            v = 100 * sh.get(c, 0.0)
            if v > 0:
                ax.bar(x, v, 0.7, bottom=b, color=CO_COL.get(c), lw=0)
            b += v
        ax.text(x, 101, f"{n}", ha="center", va="bottom", fontsize=F.FS["ann"] - 1.3)
    ax.set_ylim(0, 110)
    if legend_cats:
        ax.legend(handles=[Patch(color=CO_COL[c], label=SHORT.get(c, c)) for c in legend_cats], fontsize=F.FS["leg"] - 1.2,
                  frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))


def panel_final(ax, S, ctx):
    fi = S("pC_final.csv")
    F._ax(ax)
    d = fi[fi["atom"] == "C"] if len(fi) else fi
    if d.empty:
        F._nodata(ax, "no CO")
        return
    G = ["all"] + [g for g in ctx["groups"] if g in set(d["group"])]

    def get(g, _e):
        x = d[d["group"] == g]
        return dict(zip(x["final_category"], x["share"])), int(x["n_atoms"].max())
    _stacked(ax, [(j, g, None) for j, g in enumerate(G)], get)
    ax.set_xticks(range(len(G)))
    ax.set_xticklabels(["all"] + [F._short(g) for g in G[1:]], fontsize=F.FS["tick"])
    ax.set_ylabel("final product of the CO (%)", fontsize=F.FS["lab"])


def panel_atoms(ax, S, ctx):
    fi = S("pC_final.csv")
    F._ax(ax)
    if fi.empty:
        F._nodata(ax, "no CO")
        return
    G = ["all"] + [g for g in ctx["groups"] if g in set(fi["group"])]
    pos = [(3 * j + k, g, a) for j, g in enumerate(G) for k, a in enumerate(("C", "O"))]

    def get(g, a):
        x = fi[(fi["group"] == g) & (fi["atom"] == a)]
        return dict(zip(x["final_category"], x["share"])), int(x["n_atoms"].max()) if len(x) else 0
    present = [c for c in CO_FINAL if fi[fi["final_category"] == c]["n"].sum() > 0]
    _stacked(ax, pos, get, present)
    ax.set_xticks([p for p, _g, _a in pos])
    ax.set_xticklabels([a for _p, _g, a in pos], fontsize=F.FS["tick"] - 0.5)
    for j, g in enumerate(G):
        ax.text(3 * j + 0.5, -0.1, "all" if g == "all" else F._short(g), transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=F.FS["tick"] - 0.3)
    ax.set_ylabel("final product of the atom (%)", fontsize=F.FS["lab"])
    ax.set_title("C and O of every CO, followed separately", fontsize=F.FS["ann"], loc="left", color="#555555")


def figure_co_evolution(S, ctx, out):
    if S("pC_co_paths.csv").empty:
        print("[paper] SI CO evolution: no CO formed, figure not drawn")
        return
    fig = plt.figure(figsize=(177.8 * MM, 140 * MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], width_ratios=[1.0, 1.0], hspace=0.42, wspace=0.35,
                          top=0.95, bottom=0.10, left=0.07, right=0.88)
    ax = fig.add_subplot(gs[0, 0])
    scheme_co(ax, F.FS["ann"] - 0.5)
    F._letter(ax, "a", 0)
    for pos, fn, l in ((gs[0, 1], panel_flow, "b"), (gs[1, 0], panel_final, "c"), (gs[1, 1], panel_atoms, "d")):
        a_ = fig.add_subplot(pos)
        fn(a_, S, ctx)
        F._letter(a_, l, 0 if l == "b" else -14)
    save_figure(fig, os.path.join(out, "SI"), "SI_PaperFig_CO_evolution", [
        "Evolution of the CO formed from the EC carbonyl. The fragment of the carbonyl C is followed from CO formation "
        "to the last frame (bond sets rebuilt from the recorded bond changes; states shorter than persist_ps dropped). "
        "a fates of CO, reaction type on the arrows, products as 2D structures; b flow of all CO, pooled; c final "
        "product of the CO (fragment of its C) per electrolyte, n above the bars; d final product of the C and of the "
        "O of every CO, followed separately (a deoxygenation gives one carbide C and one O2-). CO is 'gas' when it ends "
        "above the SEI. Pathways and formulas: pC_pathways.csv, pC_co_paths.csv. Source: pC_*.csv."])
    plt.close(fig)
