"""Fig. 2 | Final reaction products per electrolyte group.

Rows are the most abundant non-precursor species (ID and formula, label colour =
SEI class); columns are groups. Cell values are the group mean of the final
frame count over independent cases; the colour scale is linear from zero.
Called by sei_post.report.make_report (python -m sei_post -i input.yaml).
"""
import os


import pandas as pd
from matplotlib import colormaps

from .style import (glab, COLORS, FONT, figure, method_notes, ordered_groups,
                       read_table, save_figure, set_style, style_axes, tex_formula)

# ------------------------------------------------------------- configuration
STEM = "Fig2_species_heatmap"
GROUP_ORDER = ["LiFSI", "LiPF6", "LiFSI:LiPF6", "LiPF6(1M)"]
SPECIES_FILE = "species_final.csv"
SPECIES_COLS = ["group", "case", "species_id", "formula", "class", "final_count"]
EXCLUDE_CLASSES = ["precursor"]   # intact electrolyte is not a reaction product
TOP_N = 16
CMAP = COLORS["density_cmap"]
VALUE_LABEL = "Final count"
SHOW = False


def build_matrix(df, groups):
    """Per-case final counts -> group means; species ranked by the all-case mean."""
    key = ["species_id", "formula", "class", "charge"]
    per_case = df.pivot_table(index=key, columns=["group", "case"], values="final_count",
                              aggfunc="sum", fill_value=0)
    overall = per_case.mean(axis=1)
    group_mean = {}
    for g in groups:
        cols = per_case.columns.get_level_values("group") == g
        group_mean[g] = per_case.loc[:, cols].mean(axis=1)
    matrix = pd.DataFrame(group_mean)
    matrix["overall"] = overall
    top = matrix.sort_values("overall", ascending=False).head(TOP_N).index
    return matrix.loc[top, groups], top


def _heatmap(ax, mat, index, groups):
    values = mat.to_numpy(float)
    vmax = values.max() if values.size and values.max() > 0 else 1.0
    im = ax.imshow(values, cmap=CMAP, aspect="auto", vmin=0, vmax=vmax)
    # Text colour follows the relative luminance of the cell, not its value alone.
    rgb = colormaps[CMAP](values / vmax)[..., :3]
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            txt = f"{v:.1f}" if v < 10 else f"{v:.0f}"
            colour = "black" if lum[i, j] > 0.5 else "white"
            ax.text(j, i, txt, ha="center", va="center", fontsize=FONT["annot"], color=colour)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([glab(g) for g in groups], fontsize=FONT["tick"])
    ax.set_yticks(range(len(index)))
    labels = [f"{sid}  {tex_formula(form, q)}" for sid, form, _cls, q in index]
    ax.set_yticklabels(labels, fontsize=FONT["tick"])
    for tick, (_sid, _form, cls, _q) in zip(ax.get_yticklabels(), index):
        tick.set_color(COLORS["class"].get(cls, "black"))
    ax.tick_params(length=0)
    style_axes(ax, full_frame=True)
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cbar.set_label(VALUE_LABEL, fontsize=FONT["tick"])
    cbar.ax.tick_params(labelsize=FONT["tick"])
    return im


def draw(source, out, cfg=None):
    cfg = cfg or {}
    set_style(cfg.get("dpi", 600))
    df = read_table(os.path.join(source, SPECIES_FILE), SPECIES_COLS)
    if "charge" not in df.columns:
        df["charge"] = ""
    df["charge"] = df["charge"].fillna("").astype(str)
    df = df[~df["class"].isin(EXCLUDE_CLASSES)]
    if df.empty:
        raise ValueError("[data] no non-precursor species in species_final.csv")
    groups = ordered_groups(df["group"], cfg.get("group_order", GROUP_ORDER))
    matrix, top = build_matrix(df, groups)

    width = "single" if len(groups) <= 2 else "double"
    fig, axs = figure(width, rows=1, cols=1, row_height_in=max(2.0, 0.22 * len(top) + 1.0))
    ax = axs[0, 0]
    index = list(top)
    _heatmap(ax, matrix, index, groups)
    ax.set_xlabel("Electrolyte group (n = independent cases)", fontsize=FONT["tick"])
    notes = method_notes([
        "Cell value: mean over independent cases of the final-frame count of each species.",
        "Label colour follows SEI class (blue: inorganic, salmon: organic, grey: gas).",
    ])
    save_figure(fig, out, STEM, notes, show=SHOW)
