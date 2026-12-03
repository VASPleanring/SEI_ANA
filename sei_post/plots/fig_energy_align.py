"""Fig17_energy_alignment: how the MD + kMC energies were brought to the basis of the pure MD (sei_post.energy_align).

One panel per pair (MD + kMC case and the pure-MD case started from the same structure): stored energies of both
runs and the MD + kMC energies after the shift, first energy_basis.series_ps; shaded: the window that defines the
shift. Last panel: the shift of every case in meV per atom (pair = measured, group / all pairs = per-atom value of
the measured pairs x atom count, audit = energy_audit.py), with the check-window value of the pairs as a dot.
"""
from __future__ import annotations

import math
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .style import glab, group_color, ordered_groups, save_figure, set_style, style_axes

MM = 1 / 25.4
METHOD_COL = {"pair": "#2B4C9B", "pair (disk)": "#2B4C9B", "group": "#8FA6C8", "all pairs": "#C9D3E3",
              "audit": "#C23B2B"}


def figure_energy_alignment(out_fig, cfg):
    src = os.path.join(cfg["output_dir"], "source_data")
    pa, ps = os.path.join(src, "energy_alignment.csv"), os.path.join(src, "energy_alignment_series.csv")
    if not os.path.isfile(pa):
        return []
    A = pd.read_csv(pa)
    S = pd.read_csv(ps) if os.path.isfile(ps) and os.path.getsize(ps) > 60 else pd.DataFrame()
    shifted = A[~A["method"].isin(["none", "missing"])]
    if shifted.empty:
        print("[energy] no case shifted: Fig17 not drawn")
        return []
    eb = cfg.get("energy_basis") or {}
    W = eb.get("window_ps", [5.0, 50.0])
    pairs = list(dict.fromkeys(S["shifted_case"])) if len(S) else []
    n = len(pairs) + 1
    nc = 3 if n > 4 else 2
    nr = math.ceil(n / nc)
    set_style(cfg.get("dpi", 600))
    fig, ax = plt.subplots(nr, nc, figsize=(177.8 * MM, (10 + 52 * nr) * MM), squeeze=False)
    flat = list(ax.ravel())
    for k, case in enumerate(pairs):
        a_ = flat[k]
        style_axes(a_)
        d = S[S["shifted_case"] == case]
        row = A[A["case"] == case].iloc[0]
        for (c, lab), g in d.groupby(["case", "method"], sort=False):
            g = g.sort_values("t_ps")
            if c == case:
                a_.plot(g["t_ps"], g["energy_stored_eV"], color="#C23B2B", lw=0.6, ls="--", alpha=0.7,
                        label=f"{lab} stored ({row['stored_basis']})")
                a_.plot(g["t_ps"], g["energy_aligned_eV"], color="#C23B2B", lw=0.9,
                        label=f"{lab} shifted {row['applied_shift_eV']:+.1f} eV")
            else:
                a_.plot(g["t_ps"], g["energy_stored_eV"], color="#2B4C9B", lw=0.9, label=f"{lab}: {c}")
        a_.axvspan(W[0], W[1], color="#999999", alpha=0.15, lw=0)
        a_.set_title(f"{glab(row['group'])}: {case}", fontsize=6, loc="left")
        a_.set_xlabel("MD time (ps)", fontsize=6)
        a_.set_ylabel("potential energy (eV)", fontsize=6)
        a_.tick_params(labelsize=5)
        a_.legend(fontsize=4.4, frameon=False, loc="best")
    a_ = flat[len(pairs)]
    style_axes(a_)
    groups = ordered_groups(list(shifted["group"]), cfg.get("group_order") or [])
    sh = shifted.copy()
    sh["g_i"] = sh["group"].map({g: i for i, g in enumerate(groups)})
    sh = sh.sort_values(["g_i", "case"])
    y = np.arange(len(sh))
    a_.barh(y, sh["applied_shift_meV_per_atom"].astype(float),
            color=[METHOD_COL.get(m, "#999999") for m in sh["method"]], height=0.7)
    chk = pd.to_numeric(sh["check_window_shift_eV"], errors="coerce") / pd.to_numeric(sh["n_atoms"], errors="coerce") * 1000
    a_.scatter(chk, y, s=6, color="#111111", zorder=3, label="check window (pairs)")
    a_.set_yticks(y)
    a_.set_yticklabels([f"{c}" for c in sh["case"]], fontsize=3.8)
    for t_, g in zip(a_.get_yticklabels(), sh["group"]):
        t_.set_color(group_color(g, groups.index(g)))
    a_.set_xlabel("shift added (meV / atom)", fontsize=6)
    a_.tick_params(labelsize=5)
    from matplotlib.patches import Patch
    hs, ls = a_.get_legend_handles_labels()
    hs += [Patch(color=c, label=m) for m, c in METHOD_COL.items() if m in set(sh["method"])]
    a_.legend(handles=hs, fontsize=4.4, frameon=False, loc="lower right")
    for a_ in flat[len(pairs) + 1:]:
        a_.set_visible(False)
    fig.tight_layout()
    save_figure(fig, out_fig, "Fig17_energy_alignment", [
        f"Energies brought to the {eb.get('target', 'MACE')} basis. sei_akmc_v3.py (MD + kMC) used MACE + D3, "
        "md_nvt_fast.py (pure MD) MACE without D3; the D3 energy is an offset between the two energy zeros. "
        f"Pair shift = median E(MD + kMC) - median E(pure MD) over {W[0]:g}-{W[1]:g} ps (shaded), both runs from the "
        "same structure at 300 K before the first kMC step; dots: the same over the check window. Cases without a "
        "pure-MD partner: per-atom shift of the pairs of their group x atom count. Barriers and reaction energies "
        "are differences and unchanged. Source data: energy_alignment.csv, energy_alignment_series.csv."])
    plt.close(fig)
    return ["Fig17_energy_alignment"]
