"""Supporting-information figures: Li-X pair distribution functions and coordination numbers.

SI_RDF_<ensemble>    g(r) of Li-X in each absolute MD-time window (mean ± SEM over the cases that cover
                     the window), one panel per partner element.
SI_CN_comparison     CN_Li-X(t) of every ensemble, one panel per partner element (binned group means).

The cut-off r_c of every element is the first minimum of the pooled g(r) (rdf_cutoffs.csv), so no
cut-off is chosen by hand. Every curve is the mean of measured g(r) of the cases; nothing is fitted.
"""
from __future__ import annotations

import numpy as np

from .common import GROUP_ORDER, Source, no_data, quiet, safe
from .style import COLORS, FONT, figure, group_color, panel_label, plot_group_curve, save_figure, set_style

ELEMENTS = ["F", "O", "S", "N", "P", "C"]
ELEMENT_LABEL = {"F": "Li\u2013F", "O": "Li\u2013O", "S": "Li\u2013S", "N": "Li\u2013N", "P": "Li\u2013P", "C": "Li\u2013C"}
WINDOW_COL = COLORS["window"]
R_MAX_PLOT = 6.0


def _cut(cut, el):
    row = cut[cut["element"] == el]
    return float(row["r_c_A"].iloc[0]) if len(row) else np.nan


def si_rdf_group(src, out, group, cut):
    rdf, win = src("rdf_profiles.csv"), src("windows.csv")
    d = rdf[rdf["group"] == group]
    fig, axes = figure("double", 2, 3, row_height_in=2.35)
    flat = list(axes.ravel())
    if d.empty:
        no_data(flat[0], "no RDF data")
        save_figure(fig, out, f"SI_RDF_{safe(group)}", [f"no RDF data for {group}"])
        return
    wins = sorted(d["window"].unique())
    for ax, el in zip(flat, ELEMENTS):
        e = d[d["element"] == el]
        if e.empty:
            no_data(ax, f"{ELEMENT_LABEL[el]} absent from this electrolyte")
            ax.set_title(ELEMENT_LABEL[el], fontsize=FONT["label"], loc="left")
            continue
        r_c = _cut(cut, el)
        for k, w in enumerate(wins):
            ew = e[e["window"] == w]
            if ew.empty:
                continue
            Y, r = [], None
            for _, c_ in ew.groupby("case"):
                c_ = c_.sort_values("r_A")
                r = c_["r_A"].to_numpy(float)
                Y.append(c_["g_total"].to_numpy(float))
            Y = np.vstack([y for y in Y if y.size == r.size])
            m = Y.mean(0)
            s = Y.std(0, ddof=1) / np.sqrt(Y.shape[0]) if Y.shape[0] > 1 else np.zeros_like(m)
            sel = (r >= 1.0) & (r <= R_MAX_PLOT)
            col = WINDOW_COL[k % len(WINDOW_COL)]
            t0, t1 = float(ew["t_start_ps"].iloc[0]), float(ew["t_end_ps"].iloc[0])
            ax.plot(r[sel], m[sel], color=col, lw=0.9, label=f"{t0:.0f}\u2013{t1:.0f} ps (n={Y.shape[0]})")
            if Y.shape[0] > 1:
                ax.fill_between(r[sel], (m - s)[sel], (m + s)[sel], color=col, alpha=0.2, lw=0)
        if np.isfinite(r_c):
            ax.axvline(r_c, color="#777777", lw=0.5, ls="--")
            ax.text(r_c + 0.04, 0.03 * ax.get_ylim()[1], f"$r_c$={r_c:.2f} Å", fontsize=FONT["annot"] - 0.5,
                    va="bottom", ha="left", color="#555555", rotation=90)
        ax.set_xlim(1.0, R_MAX_PLOT)
        ax.set_ylim(bottom=0)
        ax.set_title(ELEMENT_LABEL[el], fontsize=FONT["label"], loc="left")
        ax.set_xlabel("Distance $r$ (Å)")
        ax.set_ylabel("$g(r)$")
        ax.legend(fontsize=FONT["annot"] - 0.5, frameon=False, loc="upper right", handlelength=1.0)
    for p, l in zip(flat, "abcdef"):
        panel_label(p, l)
    notes = ["Mean ± SEM over the cases that cover each absolute MD-time window (windows.csv); the window "
             "label gives the time span of the window.",
             "Dashed line: first minimum of the pooled g(r) of all windows and cases (rdf_cutoffs.csv).",
             "g(r) normalised to the ideal gas of the same slab (exact spherical-shell fraction inside the "
             "partner slab), so g -> 1 far from the Li."]
    if not win.empty:
        notes.append("Windows: " + "; ".join(f"{int(r.window)}: {r.start_ps:.0f}\u2013{r.end_ps:.0f} ps "
                                             f"(n={int(r.n_cases)})" for r in win.itertuples()))
    save_figure(fig, out, f"SI_RDF_{safe(group)}", notes)


def _cn_points(ax, curves, color, label):
    """Groups whose cases have one CN value each (pure MD: one trajectory file = one analysis block): mean +- SEM over
    the cases at their mean time, instead of a binned curve (all cases share one time, so no bin range; v6.13)."""
    from .style import glab
    keep = [(x, y) for x, y in curves if np.isfinite(y).any()]
    if not keep:
        print(f"[skip] {label}: no finite data")
        return
    t = np.array([np.nanmean(x) for x, _ in keep], float)
    v = np.array([np.nanmean(y) for _, y in keep], float)
    sem = float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0
    ax.errorbar([float(np.mean(t))], [float(np.mean(v))], yerr=[sem], fmt="o", ms=3, color=color, capsize=1.5,
                lw=0.8, label=f"{glab(label)} (n={len(v)}, one block per case)")


def si_cn(src, out, groups, cut):
    cn = src("cn_per_file.csv")
    fig, axes = figure("double", 2, 3, row_height_in=2.35)
    flat = list(axes.ravel())
    if cn.empty:
        no_data(flat[0], "no coordination data")
        save_figure(fig, out, "SI_CN_comparison", ["no coordination data"])
        return
    for ax, el in zip(flat, ELEMENTS):
        e = cn[cn["element"] == el]
        if e.empty:
            no_data(ax, f"{ELEMENT_LABEL[el]} absent")
        else:
            for i, g in enumerate(groups):
                curves = []
                for _, c_ in e[e["group"] == g].groupby("case"):
                    c_ = c_.sort_values("t_mid_ps")
                    curves.append((c_["t_mid_ps"].to_numpy(float), c_["cn_total"].to_numpy(float)))
                if curves and max(int(np.isfinite(y_).sum()) for _, y_ in curves) < 2:
                    _cn_points(ax, curves, group_color(g, i), g)      # v6.13: one CN value per case (pure MD)
                else:
                    plot_group_curve(ax, curves, group_color(g, i), g, clock=True)
            ax.set_ylim(0, ax.get_ylim()[1] * 1.6)
        r_c = _cut(cut, el)
        ax.set_title(f"{ELEMENT_LABEL[el]}  ($r_c$ = {r_c:.2f} Å)" if np.isfinite(r_c) else ELEMENT_LABEL[el],
                     fontsize=FONT["label"], loc="left")
        ax.set_xlabel("MD time (ps)")
        ax.set_ylabel("Coordination number $CN(t)$")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=FONT["annot"] - 0.5, frameon=False, loc="upper left", handlelength=1.0)
    for p, l in zip(flat, "abcdef"):
        panel_label(p, l)
    save_figure(fig, out, "SI_CN_comparison",
                ["Running coordination number up to the data-derived cut-off r_c of each element, per frame "
                 "analysis block (cn_per_file.csv); binned group means over independent cases, band = SEM."])


def draw(source, out, cfg=None):
    set_style((cfg or {}).get("dpi", 600))
    quiet()
    import matplotlib.pyplot as plt
    import traceback
    src = Source(source)
    cut = src("rdf_cutoffs.csv")
    rdf = src("rdf_profiles.csv")
    groups = [g for g in GROUP_ORDER if g in set(rdf["group"])] if len(rdf) else []
    groups += [g for g in src.groups(rdf) if g not in groups]
    if not groups:
        print("[skip] SI figures: no RDF data")
        return
    legacy = bool((cfg or {}).get("si_legacy_rdf", False))      # replaced by SI_RDF_snapshots (step 'rdf')
    for g in (groups if legacy else []):
        try:
            si_rdf_group(src, out, g, cut)
        except Exception as exc:
            print(f"[FAIL] SI_RDF {g}: {exc}\n{traceback.format_exc()}")
        plt.close("all")
    try:
        si_cn(src, out, groups, cut)
    except Exception as exc:
        print(f"[FAIL] SI_CN: {exc}\n{traceback.format_exc()}")
    plt.close("all")
