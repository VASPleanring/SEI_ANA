"""Figures of the Li lattice analysis (sei_post.lattice v6.12), from figures/source_data/lattice_*.csv.

Fig16_li_lattice - what happens to the Li metal anode, from calibrated Steinhardt q6 bond order on 1-ps averages
  a  anode crystal retained: crystalline mobile Li connected to the fixed layers / its median over ref_window_ps
  b  anode crystal front: 95th percentile height of that crystal above the fixed layers
  c  crystalline fraction of mobile Li vs height: reference window (dashed) and last window_ps (solid)
  d  followed anode Li (the mobile Li of the anode crystal in the reference window, by atom index) coordinated
     by F or O (Li+ in the SEI) vs time
  e  fate of the followed anode Li at the end of each case, mean over the cases of a group: crystalline /
     disordered metal / coordinated by F or O / other
  f  mean height of the followed anode Li above the fixed layers vs time; box: largest ordered Li domain found in
     the interphase (LiF / Li2O-like nanocrystallites; 0 = none within the detection limit)
FigS_lattice_validation - calibration threshold and reference structures through the same code.
Mean +- SD over the cases of each electrolyte (one case: the line only).
"""
from __future__ import annotations

import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..clock import fwd, inv
from .fig_ensemble import _mean_band
from .style import glab, group_color, ordered_groups, save_figure, set_style, style_axes

MM = 1 / 25.4
FATE = [("end_crystalline", "crystalline (anode)", "#2B4C9B"), ("end_disordered_metal", "disordered metal", "#8FA6C8"),
        ("end_bound_F_O", "coordinated by F/O", "#C23B2B"), ("end_other", "other", "#D9D9D9")]


def _read(src, name):
    p = os.path.join(src, name)
    return pd.read_csv(p) if os.path.isfile(p) and os.path.getsize(p) > 0 else pd.DataFrame()


def _nodata(ax, txt="no data"):
    ax.text(0.5, 0.5, txt, ha="center", va="center", transform=ax.transAxes, fontsize=6, color="#777777")
    ax.set_xticks([])
    ax.set_yticks([])


def _band(ax, df, groups, col, grid, sigma=1.0, label=True):
    hit = False
    for gi, g in enumerate(groups):
        curves = []
        for _, f in df[df["group"] == g].groupby("case"):
            f = f.sort_values("t_ps")
            curves.append((f["t_ps"].to_numpy(float), f[col].to_numpy(float)))
        res = _mean_band(curves, grid, sigma=sigma) if curves else None
        if res is None:
            continue
        m, s, _n, _ = res
        ok = np.isfinite(m)
        c = group_color(g, gi)
        ax.plot(grid[ok], m[ok], color=c, lw=1.0, label=f"{glab(g)} (n={len(curves)})" if label else None)
        if len(curves) > 1:
            ax.fill_between(grid[ok], (m - s)[ok], (m + s)[ok], color=c, alpha=0.18, lw=0)
        hit = True
    return hit


def figure_lattice(out, cfg, groups_in=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return _figs(out, cfg)


def _figs(out, cfg):
    src = os.path.join(out, "source_data")
    F, P, V = _read(src, "lattice_frames.csv"), _read(src, "lattice_profiles.csv"), _read(src, "lattice_validation.csv")
    FT, S = _read(src, "lattice_fate.csv"), _read(src, "lattice_summary.csv")
    if F.empty:
        print("[lattice] no lattice_frames.csv: run the 'lattice' step first")
        return []
    groups = ordered_groups(sorted(set(F["group"])), cfg.get("group_order") or [])
    oc = cfg.get("lattice") or {}
    w0, w1 = (oc.get("ref_window_ps") or [5.0, 25.0])
    set_style(cfg.get("dpi", 600))
    grid = inv(np.linspace(0, fwd(float(F["t_ps"].max())), 80))   # v6.25: clock axis
    fig, ax = plt.subplots(3, 2, figsize=(177.8 * MM, 165 * MM))
    A = ax[0, 0]
    style_axes(A)
    if not _band(A, F, groups, "anode_crystal_retained", grid):
        _nodata(A)
    A.axhline(1.0, color="#999999", lw=0.5, ls=":")
    A.axvspan(w0, w1, color="#999999", alpha=0.12, lw=0)
    A.set_ylim(bottom=0)
    A.set_ylabel(f"anode crystal retained (/ {w0:g}-{w1:g} ps)", fontsize=6)
    A.set_xlabel("MD time (ps)", fontsize=6)
    A.legend(fontsize=4.6, frameon=False, ncol=2)
    A = ax[0, 1]
    style_axes(A)
    if not _band(A, F, groups, "anode_front_A", grid, label=False):
        _nodata(A)
    A.set_ylabel("anode crystal front above fixed layers (\u00c5)", fontsize=6)
    A.set_xlabel("MD time (ps)", fontsize=6)
    A.set_ylim(bottom=0)
    A = ax[1, 0]
    style_axes(A)
    if P.empty:
        _nodata(A)
    else:
        for gi, g in enumerate(groups):
            for win, ls in (("initial", "--"), ("final", "-")):
                d = P[(P["group"] == g) & (P["window"] == win)]
                if d.empty:
                    continue
                m = d.groupby("z_A")["frac_crystalline"].mean()
                A.plot(m.values, m.index, ls, color=group_color(g, gi), lw=0.9)
        A.plot([], [], "k--", lw=0.8, label=f"{w0:g}-{w1:g} ps")
        A.plot([], [], "k-", lw=0.8, label="last window")
        A.set_xlim(-0.03, 1.03)
        A.set_ylim(top=min(float(P["z_A"].max()), 15.0))
        A.set_xlabel("crystalline fraction of mobile Li", fontsize=6)
        A.set_ylabel("height above fixed layers (\u00c5)", fontsize=6)
        A.legend(fontsize=4.6, frameon=False)
    A = ax[1, 1]
    style_axes(A)
    if FT.empty or not _band(A, FT, groups, "frac_bound_F_O", grid, label=False):
        _nodata(A)
    A.set_ylim(bottom=0)
    A.set_ylabel("followed anode Li coordinated by F/O", fontsize=6)
    A.set_xlabel("MD time (ps)", fontsize=6)
    A = ax[2, 0]
    style_axes(A)
    if S.empty:
        _nodata(A)
    else:
        x = np.arange(len(groups))
        bottom = np.zeros(len(groups))
        for col, lab, c in FATE:
            v = np.array([pd.to_numeric(S[S["group"] == g][col], errors="coerce").mean() for g in groups])
            v = np.nan_to_num(v)
            A.bar(x, v, 0.6, bottom=bottom, color=c, label=lab, lw=0)
            bottom += v
        A.set_xticks(x)
        A.set_xticklabels([f"{glab(g)}\n(n={int((S['group'] == g).sum())})" for g in groups], fontsize=4.8)
        A.set_ylim(0, 1.22)
        A.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        A.set_ylabel("fate of the followed anode Li at the end", fontsize=6)
        A.legend(fontsize=4.4, frameon=False, ncol=4, loc="upper center", handlelength=1.0, columnspacing=0.8)
    A = ax[2, 1]
    style_axes(A)
    if FT.empty or not _band(A, FT, groups, "mean_z_A", grid, label=False):
        _nodata(A)
    A.set_ylabel("mean height of followed anode Li (\u00c5)", fontsize=6)
    A.set_xlabel("MD time (ps)", fontsize=6)
    if not S.empty:
        dom = S.groupby("group")["max_interphase_domain"].max()
        A.text(0.98, 0.04, "largest ordered Li domain in the interphase:\n" +
               "\n".join(f"{glab(g)}: {int(dom.get(g, 0))} Li" for g in groups), transform=A.transAxes,
               ha="right", va="bottom", fontsize=4.4, color="#444444")
    for A_, l in zip(ax.ravel(), "abcdef"):
        A_.tick_params(labelsize=5)
        A_.text(-0.12, 1.02, l, transform=A_.transAxes, fontsize=8, fontweight="bold")
    fig.tight_layout()
    thr = V.groupby("case")["threshold_d6"].first() if not V.empty else pd.Series(dtype=float)
    save_figure(fig, out, "Fig16_li_lattice", [
        f"Steinhardt q6 bond correlations of all Li on positions averaged over {oc.get('avg_frames', 10)} consecutive "
        "frames (thermal vibration removed); first neighbour shell of every Li; x, y periodic, z open. A bond is "
        "coherent when d6 exceeds a threshold calibrated in each cell on the fixed Li and the metal just above them "
        "(real thermal state of the first block) against a random packing of the same density"
        + (f" (thresholds {thr.min():.2f}-{thr.max():.2f})" if len(thr) else "") + ". A Li is crystalline when >= "
        "min_solid_bonds and >= min_solid_frac of its bonds are coherent. Anode crystal = crystalline Li connected to "
        f"the fixed layers. a: relative to its median over {w0:g}-{w1:g} ps (shaded). d-f: the mobile Li of the anode "
        "crystal in that window are followed by atom index; coordinated by F/O = an F or O atom within anion_A; "
        "disordered metal = not crystalline, no F/O, >= metal_min_li Li within metal_li_A. Heights above the top of "
        "the fixed layers. Validation: FigS_lattice_validation. Source data: lattice_frames.csv, lattice_fate.csv, "
        "lattice_profiles.csv, lattice_summary.csv."])
    plt.close(fig)
    if not V.empty:
        tests = list(dict.fromkeys(V["test"]))
        fig, A = plt.subplots(1, 1, figsize=(177.8 * MM, 62 * MM))
        style_axes(A)
        g_mean = V.groupby(["group", "test"])["frac_crystalline"].mean()
        w = 0.8 / max(len(groups), 1)
        for gi, g in enumerate(groups):
            vals = [g_mean.get((g, t), np.nan) for t in tests]
            A.bar(np.arange(len(tests)) + (gi - (len(groups) - 1) / 2) * w, vals, w, color=group_color(g, gi),
                  label=glab(g))
        A.set_xticks(range(len(tests)))
        A.set_xticklabels(tests, rotation=20, ha="right", fontsize=4.8)
        A.set_ylim(0, 1.05)
        A.set_ylabel("classified crystalline", fontsize=6)
        A.legend(fontsize=4.4, frameon=False, ncol=4)
        A.tick_params(labelsize=5)
        fig.tight_layout()
        save_figure(fig, out, "FigS_lattice_validation", [
            "Crystalline fraction found with the in-situ threshold of each case in reference structures (mean over the "
            "cases of a group; thermal displacements sigma_A pooled, except the random packing). In-cell crystal = the "
            "fixed Li layers stacked periodically; slab = the same with free surfaces. Expected: crystals ~1, random "
            "packing ~0; a low value means that kind of order would be missed. Source data: lattice_validation.csv."])
        plt.close(fig)
    return ["Fig16_li_lattice", "FigS_lattice_validation"]
