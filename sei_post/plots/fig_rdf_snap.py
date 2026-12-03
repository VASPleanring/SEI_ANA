"""Figures of the snapshot RDFs (sei_post.rdf_snap):

SI_RDF_snapshots_g    rows = pairs, columns = electrolytes; g(r) at the four moments (mean +- SD over cases);
                      dotted line: the single first-shell cutoff of the pair used for the coordination numbers
SI_RDF_snapshots_CN   first-shell coordination number at the four moments (mean +- SD over cases)
"""
from __future__ import annotations

import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .style import glab, group_color, ordered_groups, save_figure, set_style, style_axes

MM = 1 / 25.4
MOMENT_COLS = ["#9E9E9E", "#3FA7C9", "#E5A33A", "#C23B2B"]


def figure_rdf(out, cfg, groups_in=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return _fig(out, cfg)


def _fig(out, cfg):
    src = os.path.join(out, "source_data")
    pp, sp = os.path.join(src, "rdf_snapshot_profiles.csv"), os.path.join(src, "rdf_snapshot_summary.csv")
    if not os.path.isfile(pp):
        print("[rdf] no rdf_snapshot_profiles.csv: run the 'rdf' step first")
        return []
    P, S = pd.read_csv(pp), pd.read_csv(sp)
    oc = cfg.get("rdf_snapshots") or {}
    moments = [p.get("label") for p in (oc.get("points") or [])] or list(dict.fromkeys(P["moment"]))
    moments = [m for m in moments if m in set(P["moment"])]
    groups = ordered_groups(sorted(set(P["group"])), cfg.get("group_order") or [])
    pairs = [p for p in (oc.get("pairs") or list(dict.fromkeys(P["pair"]))) if p in set(P["pair"])]
    rcut = S.groupby("pair")["r_cut_pooled_first_min_A"].first().to_dict()
    tcol = "window_mid_clock_ps" if "window_mid_clock_ps" in S else None

    def mlabel(m):                                   # v6.27: moment with its median MD + kMC time over the cases
        if tcol is None:
            return m
        v = S[S["moment"] == m][tcol].median()
        if not np.isfinite(v):
            return m
        tt = (f"{v / 1e6:.3g} \u00b5s" if v >= 1e6 else f"{v / 1e3:.3g} ns" if v >= 1e3 else f"{v:.3g} ps")
        return f"{m} (median {tt})"
    set_style(cfg.get("dpi", 600))
    nr, nc = len(pairs), len(groups)
    fig, ax = plt.subplots(nr, nc, figsize=(177.8 * MM, (22 + 30 * nr) * MM), squeeze=False, sharex=True)
    for i, pr in enumerate(pairs):
        ymax = 0
        for j, g in enumerate(groups):
            A = ax[i, j]
            style_axes(A)
            d = P[(P["pair"] == pr) & (P["group"] == g)]
            for mi, m in enumerate(moments):
                dm = d[d["moment"] == m]
                if dm.empty:
                    continue
                piv = dm.pivot_table(index="r_A", columns="case", values="g")
                mu, sd = piv.mean(1), piv.std(1).fillna(0)
                A.plot(mu.index, mu.values, color=MOMENT_COLS[mi % 4], lw=0.9 if mi else 0.8,
                       ls="--" if mi == 0 else "-", label=mlabel(m))
                A.fill_between(mu.index, (mu - sd).clip(lower=0).values, (mu + sd).values,
                               color=MOMENT_COLS[mi % 4], alpha=0.15, lw=0)
                ymax = max(ymax, float(np.nanmax(mu.values)) if len(mu) else 0)
            if np.isfinite(rcut.get(pr, np.nan)):
                A.axvline(rcut[pr], color="#777777", lw=0.5, ls=":")
            if i == 0:
                A.set_title(glab(g), fontsize=6.5)
            if j == 0:
                A.set_ylabel(f"{pr}  g(r)", fontsize=6)
            if i == nr - 1:
                A.set_xlabel("r (\u00c5)", fontsize=6)
            A.tick_params(labelsize=5)
        for j in range(nc):
            ax[i, j].set_ylim(0, ymax * 1.08 if ymax > 0 else 1)
    ax[0, -1].legend(fontsize=4.8, frameon=False, loc="upper right")
    fig.tight_layout()
    save_figure(fig, out, "SI_RDF_snapshots_g", [
        "g(r) at four moments of every trajectory, each averaged over a window of frames (rdf_snapshots.window_ps); "
        "legend: median MD + kMC time (MD time + kMC waiting times) of the window over the cases (per case: "
        "rdf_snapshot_summary.csv, window_mid_clock_ps); middle = stage end nearest the log-middle of the MD + kMC "
        "time between the end of the initial MD stage and the end; "
        "mean +- SD over the cases of an electrolyte. Centres: mobile Li; slab normalisation (x, y periodic, z open; "
        "only the part of each shell inside the z-range of the neighbour species counts). Dotted: first-shell cutoff "
        "(first minimum of the pooled mean g), the same for all panels of a row. Source data: "
        "rdf_snapshot_profiles.csv."])
    plt.close(fig)
    # coordination numbers
    fig, ax = plt.subplots(1, len(pairs), figsize=(177.8 * MM, 52 * MM), squeeze=False)
    x = np.arange(len(moments))
    for i, pr in enumerate(pairs):
        A = ax[0, i]
        style_axes(A)
        d = S[S["pair"] == pr]
        for j, g in enumerate(groups):
            v = [d[(d["group"] == g) & (d["moment"] == m)]["CN_within_r_cut"].astype(float) for m in moments]
            mu = [float(np.nanmean(t)) if len(t) else np.nan for t in v]
            sd = [float(np.nanstd(t)) if len(t) > 1 else 0.0 for t in v]
            A.errorbar(x + 0.06 * (j - nc / 2), mu, yerr=sd, color=group_color(g, j), marker="o", ms=2.5, lw=0.8,
                       capsize=1.5, label=glab(g))
        A.set_xticks(x)
        A.set_xticklabels([m.split(" (")[0] for m in moments], rotation=40, ha="right", fontsize=4.8)
        rc = rcut.get(pr, np.nan)
        A.set_title(f"{pr}  (r < {rc:.2f} \u00c5)" if np.isfinite(rc) else pr, fontsize=6)
        if i == 0:
            A.set_ylabel("first-shell coordination number", fontsize=6)
        A.tick_params(labelsize=5)
    ax[0, 0].legend(fontsize=4.6, frameon=False)
    fig.tight_layout()
    save_figure(fig, out, "SI_RDF_snapshots_CN", [
        "Number of neighbours per mobile Li within the first-shell cutoff of each pair (one cutoff per pair for all "
        "electrolytes and moments), mean +- SD over cases. Source data: rdf_snapshot_summary.csv."])
    plt.close(fig)
    return ["SI_RDF_snapshots_g", "SI_RDF_snapshots_CN"]
