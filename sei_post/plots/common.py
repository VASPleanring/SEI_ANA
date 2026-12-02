"""Helpers shared by the v3 figure modules (fig01 ... fig12, SI).

Every figure reads ONLY the tables in <output_dir>/source_data written by sei_post.export;
species labels (ID, formula, dictionary charge) and class colours come from those tables, i.e.
from the unified species registry.
"""
from __future__ import annotations

import os
import re
import warnings

import numpy as np
import pandas as pd

from .style import COLORS, FONT, glab, ordered_groups, tex_formula

GROUP_ORDER = ["LiFSI", "LiPF6", "LiFSI:LiPF6", "LiPF6(1M)"]
LAYERS = ("inner", "middle", "outer")
LAYER_LABEL = {"inner": "Inner", "middle": "Middle", "outer": "Outer", "whole": "Whole SEI",
               "above": "Above SEI"}
LAYER_COL = {"inner": "#3C5488", "middle": "#B09C85", "outer": "#00A087", "above": "#C9C9C9"}
CLASS_COL = COLORS["class"]
TIER_COL = {"G0": "#9E9E9E", "G1": "#4DBBD5", "G2": "#E69F00", "G3": "#DC0000"}
TIER_LABEL = {"G0": "G0 immobilised (inorganic)", "G1": "G1 low", "G2": "G2 medium", "G3": "G3 high"}
TIER_POP = {"G0": "G0 immobilised inorganic", "G1": "G1 low activity", "G2": "G2 medium activity",
            "G3": "G3 high activity"}
CAT_COL = {"Precursor re-formed": "#BDBDBD", "Anion decomposition": "#3C5488",
           "Gas release": "#7A5BA6", "Solvent (EC) reduction": "#4DBBD5",
           "Inorganic C/O product": "#7E6148", "Inorganic F/O product": "#00A087",
           "Organic coupling": "#D08A3C", "Organic rearrangement": "#E8B7A6",
           "no covalent change": "#DDDDDD"}
CAT_SHORT = {"Precursor re-formed": "re-formed", "Anion decomposition": "anion dec.",
             "Gas release": "gas", "Solvent (EC) reduction": "EC red.",
             "Inorganic C/O product": "inorg. C/O", "Inorganic F/O product": "inorg. F/O",
             "Organic coupling": "coupling", "Organic rearrangement": "org. rearr.",
             "no covalent change": "none"}
FAMILY_COL = ["#D66D75", "#882E55", "#B5509C", "#228848", "#DFC86D", "#D9D9D9"]
GROUP_CHEM_COL = {"fluoride": "#00A087", "oxide/hydroxide": "#882E55", "carbonate/C-oxide": "#7E6148",
                  "S/N/P fragment": "#3C5488", "other inorganic": "#8491B4", "organic product": "#D08A3C",
                  "solvent (intact)": "#A39880", "salt anion (intact)": "#4DBBD5", "gas": "#7A5BA6",
                  "unassigned": "#BBBBBB"}


class Source:
    """Lazy, cached access to source_data/*.csv (empty DataFrame when a table is absent)."""

    def __init__(self, path):
        self.path = path
        self._c = {}

    def __call__(self, name):
        if name not in self._c:
            p = os.path.join(self.path, name)
            self._c[name] = pd.read_csv(p) if os.path.isfile(p) and os.path.getsize(p) > 0 else pd.DataFrame()
        return self._c[name]

    def groups(self, df=None):
        df = self("timeseries.csv") if df is None else df
        return ordered_groups(df["group"], GROUP_ORDER) if len(df) else []


def sp_label(sid, formula, charge="") -> str:
    q = "" if (charge is None or (isinstance(charge, float) and not np.isfinite(charge))) else charge
    return f"{sid} {tex_formula(formula, q)}"


def safe(name) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name))


def case_frame(df, case):
    return df[df["case"] == case] if len(df) else df


def step_times(src, case):
    """MD times at which a stage ended (perturbation / NEB / kMC step happened afterwards)."""
    ef = case_frame(src("energy_per_file.csv"), case)
    if ef.empty:
        return []
    last = ef.groupby("stage")["t_end_ps"].max().sort_index()
    return last.to_numpy(float)[:-1].tolist()


def mark_steps(ax, times, label=True):
    for k, t in enumerate(times):
        ax.axvline(t, color="#B0B0B0", lw=0.4, ls=(0, (3, 2)), zorder=0,
                   label="kMC step" if (label and k == 0) else None)


def no_data(ax, msg):
    ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes, fontsize=FONT["annot"],
            color="#777777")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def final_window(df, t_col="t_ps", window_ps=20.0):
    """Rows of each case within the last window_ps of that case."""
    if df.empty:
        return df
    tmax = df.groupby("case")[t_col].transform("max")
    return df[df[t_col] >= tmax - window_ps]


def mean_sem(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if v.size == 0:
        return np.nan, np.nan, 0
    return float(v.mean()), (float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0), int(v.size)


def box_points(ax, data, positions, color, width=0.6, label=None, vert=True):
    """Box (median, quartiles) + every case as a point. vert=False: boxes along the y axis, with the
    values on x (used for species heights). Works with one value per box."""
    data = [np.asarray([x for x in d if np.isfinite(x)], float) for d in data]
    keep = [i for i, d in enumerate(data) if d.size]
    if not keep:
        return None
    bp = ax.boxplot([data[i] for i in keep], positions=[positions[i] for i in keep], widths=width,
                    vert=vert, patch_artist=True, showfliers=False, manage_ticks=False,
                    medianprops=dict(color="#222222", lw=0.6), whiskerprops=dict(color=color, lw=0.5),
                    capprops=dict(color=color, lw=0.5), boxprops=dict(lw=0.5))
    for b in bp["boxes"]:
        b.set_facecolor(color)
        b.set_alpha(0.35)
        b.set_edgecolor(color)
    rng = np.random.default_rng(0)
    for i in keep:
        jit = rng.uniform(-0.18, 0.18, data[i].size) * width
        if vert:
            ax.scatter(positions[i] + jit, data[i], s=5, color=color, edgecolors="white", linewidths=0.2, zorder=3)
        else:
            ax.scatter(data[i], positions[i] + jit, s=5, color=color, edgecolors="white", linewidths=0.2, zorder=3)
    if label:
        ax.plot([], [], marker="s", ls="", color=color, alpha=0.6, ms=4, label=label)
    return bp


def group_xticks(ax, labels, positions=None, rotation=0):
    positions = np.arange(len(labels)) if positions is None else positions
    ax.set_xticks(positions)
    ax.set_xticklabels([glab(l) for l in labels], rotation=rotation,
                       ha="right" if rotation else "center")


def quiet():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
