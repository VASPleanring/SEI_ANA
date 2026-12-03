"""Nature-portfolio figure style shared by every SEI figure.

Nature / Nature Communications / Nature Energy artwork rules applied here:
  * sans-serif (Arial, Helvetica; metric-compatible fallbacks), text 5-7 pt, panel letters
    8 pt bold lowercase, editable text in PDF/SVG (TrueType embedding);
  * JACS (ACS Appendix 2): width <= 84.6 mm (single column, 3.33 in) or 105.8-177.8 mm (double column, 4.167-7 in),
    height <= 232.8 mm including the caption; lettering >= 4.5 pt (enforced >= 5 pt); lines >= 0.5 pt;
  * hairline-to-1 pt lines, no frames/shading/3D, colour-blind-safe muted palette;
  * one colour key for the species classes, used by all figures.
set_style() is called once per figure module; rcParams are not changed afterwards.
"""
from __future__ import annotations

import argparse
import os
import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cycler import cycler
from matplotlib import font_manager
from matplotlib.collections import PathCollection
from scipy.signal import savgol_filter

# ------------------------------------------------------------------ colours
# Priority: Nature (NPG 10-colour) > Tol Muted > Okabe-Ito. Hex values are
# defined only in this dictionary; figure scripts refer to them by key.
PALETTE = {
    "nature10": {
        "red": "#E64B35", "blue": "#4DBBD5", "green": "#00A087", "navy": "#3C5488",
        "salmon": "#F39B7F", "slate": "#8491B4", "mint": "#91D1C2", "brown": "#7E6148",
        "sand": "#B09C85", "crimson": "#DC0000",
    },
    "tol_muted": {
        "indigo": "#332288", "cyan": "#88CCEE", "teal": "#44AA99", "green": "#117733",
        "olive": "#999933", "sand": "#DDCC77", "rose": "#CC6677", "wine": "#882255",
        "purple": "#AA4499",
    },
    "okabe_ito": {
        "orange": "#E69F00", "sky": "#56B4E9", "bluish": "#009E73", "yellow": "#F0E442",
        "blue": "#0072B2", "vermillion": "#D55E00", "pink": "#CC79A7", "black": "#000000",
    },
}
_N = PALETTE["nature10"]
COLORS = {
    "group": {"LiFSI": _N["navy"], "LiPF6": _N["red"],
              "LiFSI:LiPF6": _N["green"], "LiPF6(1M)": _N["brown"]},
    "group_fallback": [_N["navy"], _N["red"], _N["green"], _N["brown"], _N["blue"], _N["salmon"]],
    # species classes (= ID prefix P/R/O/I/G); identical in heat maps, networks, galleries
    "class": {"precursor": "#A39880", "intermediate": "#C77CA0", "organic": "#D08A3C",
              "inorganic": "#4C7CAD", "gas": "#7A5BA6"},
    "li_state": {"metal": _N["brown"], "Li+_inorganic": _N["blue"], "Li+_organic": _N["salmon"],
                 "Li+_solvated": _N["sand"], "Li_other": _N["slate"]},
    "window": ["#B9DDE9", "#7CC6DA", "#4DBBD5", "#1D6E86"],   # one hue, light to dark
    "reference": "#4D4D4D",
    "ref_marker": _N["red"],
    "density_cmap": "cividis",
}

# ---------------------------------------------------------------- geometry
MM = 1.0 / 25.4
WIDTH_IN = {"single": 84.6 * MM, "onehalf": 120 * MM, "double": 177.8 * MM}   # JACS: 3.33 in / 7 in
MAX_HEIGHT_IN = 225 * MM
FONT = {"label": 7, "tick": 6, "legend": 6, "annot": 5.5, "panel": 8}
LW = {"main": 1.0, "ref": 0.5, "edge": 0.5, "err": 0.5, "spine": 0.5}
MARKER = {"area": 9, "edge": 0.5, "size": 3.0, "capsize": 1.5}
TICK = {"major": 2.5, "minor": 1.5, "width": 0.5, "minor_width": 0.4}

# ------------------------------------------------------------ data method
SG_WINDOW, SG_POLY = 11, 3      # Savitzky-Golay, applied to means only
OCCLUSION_FRAC = 0.005          # legend moves if >0.5 % of plotted points fall under it
ERROR_STAT = "SEM"              # statistic used for every error bar / band
# Group-mean time curves are averaged on bins over the span covered by the replicates.
# Each replicate contributes only the bins it covers; nothing is interpolated or extrapolated.
TIME_BINS = 60
MIN_REPS_PER_BIN = 2            # bins supported by fewer replicates are not drawn

_SANS = ("Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans")


def _sans_family() -> str:
    for name in _SANS:
        try:
            font_manager.findfont(font_manager.FontProperties(family=name),
                                  fallback_to_default=False)
            return name
        except ValueError:
            continue
    return "DejaVu Sans"


_serif_family = _sans_family          # backwards-compatible name used by the diagnostics


def set_style(dpi: int = 600) -> None:
    """Global rcParams. Call once per script, before any figure is created."""
    family = _sans_family()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [family, "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic",
        "mathtext.bf": "sans:bold", "mathtext.sf": "sans", "mathtext.cal": "sans", "mathtext.tt": "sans",
        "mathtext.default": "regular", "axes.unicode_minus": False,
        "font.size": FONT["tick"],
        "axes.labelsize": FONT["label"],
        "xtick.labelsize": FONT["tick"],
        "ytick.labelsize": FONT["tick"],
        "legend.fontsize": FONT["legend"],
        "axes.linewidth": LW["spine"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": cycler(color=list(_N.values())[:8]),
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.top": False, "ytick.right": False,
        "xtick.major.size": TICK["major"], "ytick.major.size": TICK["major"],
        "xtick.major.width": TICK["width"], "ytick.major.width": TICK["width"],
        "xtick.minor.size": TICK["minor"], "ytick.minor.size": TICK["minor"],
        "xtick.minor.width": TICK["minor_width"], "ytick.minor.width": TICK["minor_width"],
        "lines.linewidth": LW["main"],
        "lines.markersize": MARKER["size"],
        "errorbar.capsize": MARKER["capsize"],
        "legend.frameon": False,
        "legend.borderaxespad": 0.3,
        "legend.labelspacing": 0.25,
        "legend.handletextpad": 0.5,
        "savefig.dpi": dpi,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "axes.titlesize": FONT["label"], "axes.titleweight": "normal", "axes.titlepad": 3,
        "axes.labelpad": 2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
        "legend.handlelength": 1.4, "legend.columnspacing": 1.0,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none",       # keep text editable in vector editors
        "figure.dpi": 150,
    })


# ------------------------------------------------------------- layout
def figure(width: str = "double", rows: int = 1, cols: int = 1,
           row_height_in: float = 2.2, **kw):
    """Figure at journal width; height is clipped to the 12 cm limit."""
    height = rows * row_height_in
    if height > MAX_HEIGHT_IN:
        print(f"[layout] {height:.2f} in exceeds 12 cm; clipped to {MAX_HEIGHT_IN:.2f} in")
        height = MAX_HEIGHT_IN
    fig, axes = plt.subplots(rows, cols, figsize=(WIDTH_IN[width], height),
                             layout="constrained", squeeze=False, **kw)
    return fig, axes


def panel_label(ax, letter: str) -> None:
    """Bold lowercase letter, fixed 14 pt left of / 3 pt above the axes corner (Nature style)."""
    if not letter:
        return
    ax.annotate(letter.lower(), xy=(0, 1), xycoords="axes fraction", xytext=(-14, 3),
                textcoords="offset points", fontsize=FONT["panel"], fontweight="bold",
                ha="right", va="bottom", annotation_clip=False)


def style_axes(ax, full_frame: bool = False) -> None:
    """Heat maps keep a thin frame; everything else keeps the left/bottom spines only."""
    if full_frame:
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(LW["spine"])


def ref_h(ax, y: float) -> None:
    ax.axhline(y, color=COLORS["reference"], lw=LW["ref"], ls="--", zorder=0)


def ref_v(ax, x: float) -> None:
    ax.axvline(x, color=COLORS["reference"], lw=LW["ref"], ls="--", zorder=0)


# ------------------------------------------------------- curves and statistics
def smooth(y):
    """Savitzky-Golay (window=11, polyorder=3, mode='interp'). Returned unchanged
    if shorter than the window or if it contains non-finite values."""
    y = np.asarray(y, float)
    if y.size < SG_WINDOW or not np.all(np.isfinite(y)):
        return y.copy()
    return savgol_filter(y, SG_WINDOW, SG_POLY, mode="interp")


def plot_smoothed(ax, x, y, color, label=None, ls="-", n_raw=20, raw=True):
    """Unsmoothed data as sparse open symbols; smoothed curve as the solid line."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if raw:
        step = max(1, x.size // n_raw)
        ax.scatter(x[::step], y[::step], s=MARKER["area"], facecolors="none",
                   edgecolors=color, linewidths=MARKER["edge"], zorder=2)
    (line,) = ax.plot(x, smooth(y), color=color, lw=LW["main"], ls=ls,
                      label=label if label else "_nolegend_", zorder=3)
    return line


def plot_mean_band(ax, x, Y, color, label=None, ls="-", band=True, raw=True, n_raw=30):
    """Mean and SEM over replicate rows of Y (shape: replicates x x-points).
    Rows must share the same x grid and be complete (no NaN)."""
    Y = np.asarray(Y, float)
    n = Y.shape[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(Y, axis=0)
        sem = np.nanstd(Y, axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(mean)
    line = plot_smoothed(ax, x, mean, color, None, ls, n_raw, raw)
    if band and n > 1:
        ms, ss = smooth(mean), smooth(sem)
        ax.fill_between(x, ms - ss, ms + ss, color=color, alpha=0.2, lw=0, zorder=1)
    line.set_label(f"{label} (n={n})" if label else "_nolegend_")
    return line


def _bin_edges(lo, hi, n_bins, log_x, clock=False):
    if clock:                                           # v6.25: bins equal on the MD + kMC clock axis
        from ..clock import fwd, inv
        return inv(np.linspace(fwd(lo), fwd(hi), n_bins + 1))
    if log_x:
        return np.geomspace(lo, hi, n_bins + 1)
    return np.linspace(lo, hi, n_bins + 1)


def binned_group_stats(curves, log_x=False, edges=None, n_bins=TIME_BINS, clock=False):
    """Group mean and SEM on shared bins.

    Each replicate contributes the mean of its own points inside a bin, so a short
    run fills only the bins it covers and is never extrapolated. Bins reached by
    fewer than min(MIN_REPS_PER_BIN, n_replicates) replicates are dropped.
    Returns (centres, mean, sem, n_per_bin, n_replicates) or None.
    """
    clean = []
    for t, y in curves:
        t = np.asarray(t, float)
        y = np.asarray(y, float)
        ok = np.isfinite(t) & np.isfinite(y)
        if log_x:
            ok &= t > 0
        if ok.any():
            clean.append((t[ok], y[ok]))
    if not clean:
        return None
    if edges is None:
        lo = min(t.min() for t, _ in clean)
        hi = max(t.max() for t, _ in clean)
        if not hi > lo:
            return None
        edges = _bin_edges(0.0 if clock else lo, hi, n_bins, log_x, clock)
    edges = np.asarray(edges, float)
    nb = edges.size - 1
    if log_x:
        centres = np.sqrt(edges[1:] * edges[:-1])
    else:
        centres = 0.5 * (edges[1:] + edges[:-1])

    rep_means = []
    for t, y in clean:
        idx = np.digitize(t, edges) - 1
        idx[t == edges[-1]] = nb - 1              # last bin is closed on the right
        inside = (idx >= 0) & (idx < nb)
        sums = np.bincount(idx[inside], weights=y[inside], minlength=nb)
        cnts = np.bincount(idx[inside], minlength=nb)
        with np.errstate(invalid="ignore", divide="ignore"):
            rep_means.append(np.where(cnts > 0, sums / np.maximum(cnts, 1), np.nan))
    Y = np.vstack(rep_means)

    n = np.isfinite(Y).sum(axis=0)
    has = n > 0
    mean = np.full(nb, np.nan)
    sem = np.zeros(nb)
    mean[has] = np.nanmean(Y[:, has], axis=0)
    dev2 = np.nansum((Y - mean) ** 2, axis=0)
    multi = n > 1
    sem[multi] = np.sqrt(dev2[multi] / (n[multi] - 1)) / np.sqrt(n[multi])

    keep = has & (n >= min(MIN_REPS_PER_BIN, len(clean)))
    return centres[keep], mean[keep], sem[keep], n[keep], len(clean)


def plot_group_curve(ax, curves, color, label, ls="-", log_x=False, band=True, raw=True,
                     edges=None, clock=False):
    """Group curve from replicate (t, y) pairs; legend shows the number of replicates. clock=True: time curves on
    the MD + kMC clock (bins equal on the clock axis)."""
    stats = binned_group_stats(curves, log_x=log_x, edges=edges, clock=clock)
    if stats is None:
        n_pts = sum(int(np.sum(np.isfinite(np.asarray(t, float)) & np.isfinite(np.asarray(y, float))))
                    for t, y in curves)
        print(f"[skip] {label}: no finite data ({len(curves)} curve(s), {n_pts} finite point(s))")
        return None
    x, mean, sem, n, n_cases = stats
    if x.size == 0:
        print(f"[skip] {label}: no bin is covered by enough replicates")
        return None
    line = plot_smoothed(ax, x, mean, color, None, ls, raw=raw)
    if band:
        ms, ss = smooth(mean), smooth(sem)
        multi = n >= 2
        ax.fill_between(x[multi], (ms - ss)[multi], (ms + ss)[multi],
                        color=color, alpha=0.2, lw=0, zorder=1)
    line.set_label(f"{glab(label)} (n={n_cases})" if label else "_nolegend_")
    return line


# ------------------------------------------------------------- legend
def _covers_data(ax, leg) -> bool:
    fig = ax.figure
    fig.canvas.draw()
    bb = leg.get_window_extent(fig.canvas.get_renderer())
    pts = []
    for ln in ax.lines:
        xy = np.asarray(ln.get_xydata(), float)
        if xy.size:
            pts.append(ax.transData.transform(xy))
    for co in ax.collections:
        if isinstance(co, PathCollection) and len(co.get_offsets()):
            pts.append(ax.transData.transform(np.asarray(co.get_offsets(), float)))
    if not pts:
        return False
    P = np.vstack(pts)
    P = P[np.all(np.isfinite(P), axis=1)]
    if P.size == 0:
        return False
    inside = ((P[:, 0] >= bb.x0) & (P[:, 0] <= bb.x1)
              & (P[:, 1] >= bb.y0) & (P[:, 1] <= bb.y1))
    return float(inside.mean()) > OCCLUSION_FRAC


def legend(ax, handles=None, labels=None, name: str = "", **kw):
    """loc='best'. If the box covers more than OCCLUSION_FRAC of the plotted points,
    it is moved to loc='upper right' and the change is reported."""
    base = dict(frameon=False, fontsize=FONT["legend"], borderaxespad=0.3)
    base.update(kw)

    def _make(loc):
        if handles is None:
            return ax.legend(loc=loc, **base)
        if labels is None:
            return ax.legend(handles=handles, loc=loc, **base)
        return ax.legend(handles, labels, loc=loc, **base)

    leg = _make("best")
    if _covers_data(ax, leg):
        leg.remove()
        leg = _make("upper right")
        print(f"[legend] {name or 'axes'}: 'best' covered data; moved to 'upper right'")
    return leg


# ------------------------------------------------------------- data access
def read_table(path: str, required, hint: str = "") -> pd.DataFrame:
    """Read a source-data CSV and fail loudly if the expected columns are absent."""
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"[data] missing '{path}'. Run plotting/export_source_data.py first. {hint}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"[data] '{path}' contains no rows")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"[data] '{os.path.basename(path)}' lacks columns {missing}; "
                         f"expected columns: {list(required)}")
    return df


def ordered_groups(values, order):
    present = list(dict.fromkeys(values))
    return [g for g in order if g in present] + [g for g in present if g not in order]


def glab(text) -> str:
    """Group names with chemical subscripts: 'LiPF6(1M)' -> 'LiPF$_{6}$(1M)'."""
    return re.sub(r"([A-Z][a-z]?)(\d+)", r"\1$_{\2}$", str(text))


def group_color(name: str, index: int = 0) -> str:
    fallback = COLORS["group_fallback"]
    return COLORS["group"].get(name, fallback[index % len(fallback)])


def tex_formula(formula: str, charge="") -> str:
    """'C3H4O3' -> mathtext with subscript digits; optional charge superscript taken from the
    species dictionary (charges are an assignment of the dictionary, not a trajectory observable)."""
    body = re.sub(r"(\d+)", r"_{\1}", str(formula))
    q = ""
    try:
        z = int(float(charge))
        if z:
            q = "^{" + ("" if abs(z) == 1 else str(abs(z))) + ("-" if z < 0 else "+") + "}"
    except (TypeError, ValueError):
        c = str(charge or "").strip()                    # v6.25: text charges of charge_overrides, e.g. 'x-'
        if c and c.lower() not in ("nan", "none", "0"):
            q = "^{" + c.replace("-", "\u2212") + "}"
    return rf"$\mathrm{{{body}}}{q}$"


def cli_args(default_source: str, default_out: str):
    """Common command-line overrides, returned as absolute paths so that a relative
    argument is never resolved against a directory the script has changed into."""
    ap = argparse.ArgumentParser(description="SEI publication figure")
    ap.add_argument("--source", default=default_source, help="source_data directory")
    ap.add_argument("--out", default=default_out, help="figure output directory")
    a = ap.parse_args()
    return os.path.abspath(a.source), os.path.abspath(a.out)


TIME_NOTE = (f"Time curves: group means on {TIME_BINS} shared bins; each replicate "
             "contributes only the bins it covers; bins reached by fewer than "
             f"{MIN_REPS_PER_BIN} replicates are not drawn.")


def method_notes(extra=()):
    """Method lines written next to every figure. Figures with time curves add TIME_NOTE."""
    notes = [f"Error bars and bands: {ERROR_STAT} over independent cases (n in legend).",
             f"Smoothed curves: Savitzky-Golay filter, window={SG_WINDOW}, polyorder={SG_POLY}, "
             "applied to means; open symbols are unsmoothed means."]
    return notes + list(extra)


FORMATS = ["png", "pdf"]           # set from the YAML key 'formats' by report.make_report
STAGE_LINES = []                   # v6.16: reaction-stage boundaries (ps) on the MD-time axes of summary figures
STAGE_NAMES = ("I", "II", "III", "IV", "V", "VI")
LEGEND_CASE_COUNTS = False         # v6.17: '(n=5)' removed from the legends of summary figures
_N_PAT = re.compile(r"\s*\(\s*n\s*=\s*\d+[^)]*\)|,\s*n\s*=\s*\d+")


def _strip_counts(fig):
    """Remove case counts such as ' (n=5)' from every legend of a summary figure."""
    legs = [ax.get_legend() for ax in fig.axes] + list(getattr(fig, "legends", []))
    for leg in legs:
        if leg is None:
            continue
        for t in leg.get_texts():
            s_ = _N_PAT.sub("", t.get_text())
            if s_ != t.get_text():
                t.set_text(s_)


def _stage_lines(fig):
    """Dashed verticals at the stage boundaries and the stage numbers on every linear MD-time axis."""
    for ax in fig.axes:
        if "MD time" not in (ax.get_xlabel() or "") or ax.get_xscale() != "linear":
            continue
        lo, hi = ax.get_xlim()
        b = sorted(float(x) for x in STAGE_LINES)
        if not any(lo < x < hi for x in b):
            continue
        for x in b:
            if lo < x < hi:
                ax.axvline(x, color="#8C8C8C", lw=0.6, ls=(0, (4, 2)), zorder=0.5)
        edges = [0.0] + b + [max(hi, b[-1])]
        for i in range(len(edges) - 1):
            a0, a1 = max(edges[i], lo), min(edges[i + 1], hi)
            if a1 - a0 >= 0.05 * (hi - lo):
                ax.text(0.5 * (a0 + a1), 1.005, STAGE_NAMES[i] if i < len(STAGE_NAMES) else str(i + 1),
                        transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=5.5,
                        color="#7A7A7A", clip_on=False)            # v6.17: above the axes, clear of legends
        ax.set_xlim(lo, hi)


CLOCK_AXES = True                  # v6.25: every 'MD time' axis is drawn on the MD + kMC clock scale


def _clock_axes(fig):
    """Axes labelled with the MD time (data are MD + kMC clock times since v6.25): clock scale (0, 10^n ps)."""
    from ..clock import LABEL, clock_axis
    for ax in fig.axes:
        lab = ax.get_xlabel() or ""
        if "MD time" in lab and ax.get_xscale() == "linear":
            for ln in ax.get_lines():                    # hold the value across a kMC waiting time (no ramp)
                _hold_line(ln)
            hi = ax.get_xlim()[1]
            clock_axis(ax, LABEL, xmax=hi)


def _hold_line(ln, gap_factor=5.0):
    x, y = (np.asarray(v, float) for v in ln.get_data())
    if x.size < 4 or np.any(np.diff(x) < 0):
        return
    from ..clock import fwd
    dx = np.diff(fwd(x))                                 # gaps judged on the clock axis (equal bins stay equal)
    pos = dx[dx > 0]
    if not pos.size:
        return
    big = np.flatnonzero(dx > gap_factor * max(np.median(pos), 1e-12))
    if not big.size:
        return
    xs, ys = list(x), list(y)
    for i in big[::-1]:
        xs.insert(i + 1, x[i + 1])
        ys.insert(i + 1, y[i])
    ln.set_data(xs, ys)


JACS = {"single_mm": 84.6, "double_min_mm": 105.8, "double_mm": 177.8, "max_h_mm": 232.8, "min_font_pt": 5.0,
        "min_line_pt": 0.5}
CHECK_ROWS = []                    # v6.26: one row per saved figure -> figures/figure_size_check.csv


def jacs_fix(fig):
    """ACS / JACS graphics rules (Appendix 2 of the JACS author guidelines): lettering >= 4.5 pt in the published
    size (raised to min_font_pt), lines >= 0.5 pt. Returns (width_mm, height_mm, n_fonts_raised, n_lines_raised)."""
    import matplotlib.text as mtext
    from matplotlib.lines import Line2D
    nf = nl = 0
    for t in fig.findobj(mtext.Text):
        if t.get_visible() and t.get_text().strip() and t.get_fontsize() < JACS["min_font_pt"]:
            t.set_fontsize(JACS["min_font_pt"])
            nf += 1
    for ln in fig.findobj(Line2D):
        lw = ln.get_linewidth()
        if ln.get_visible() and 0 < lw < JACS["min_line_pt"] and ln.get_linestyle() not in ("None", ""):
            ln.set_linewidth(JACS["min_line_pt"])
            nl += 1
    w, h = fig.get_size_inches() * 25.4
    return float(w), float(h), nf, nl


def _size_class(w, h):
    if h > JACS["max_h_mm"] + 0.5:
        return "too tall for one page (JACS <= 232.8 mm incl. caption)"
    if w <= JACS["single_mm"] + 0.5:
        return "single column"
    if JACS["double_min_mm"] - 0.5 <= w <= JACS["double_mm"] + 0.5:
        return "double column"
    return "NOT JACS width (single <= 84.6 mm, double 105.8-177.8 mm)"


def _write_check(out_dir):
    import csv
    root = out_dir
    while os.path.basename(root) not in ("figures", "") and os.path.dirname(root) != root:
        root = os.path.dirname(root)
    root = root if os.path.basename(root) == "figures" else out_dir
    with open(os.path.join(root, "figure_size_check.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["figure", "width_mm", "height_mm", "class", "fonts_raised_to_min",
                                "lines_raised_to_min", "dir"])
        w.writeheader()
        w.writerows(CHECK_ROWS)


def save_figure(fig, out_dir: str, stem: str, notes=(), show: bool = False) -> None:
    """Write the configured formats (PNG / TIFF at 600 dpi; PDF/SVG keep editable text) and the notes."""
    os.makedirs(out_dir, exist_ok=True)
    if CLOCK_AXES:
        _clock_axes(fig)
    w_, h_, nf_, nl_ = jacs_fix(fig)
    CHECK_ROWS.append({"figure": stem, "dir": out_dir, "width_mm": round(w_, 1), "height_mm": round(h_, 1),
                       "class": _size_class(w_, h_), "fonts_raised_to_min": nf_, "lines_raised_to_min": nl_})
    _write_check(out_dir)
    if STAGE_LINES and stem.startswith(("Fig", "SI_")):       # summary figures only (case figures start with the case)
        _stage_lines(fig)
    if not LEGEND_CASE_COUNTS and stem.startswith(("Fig", "SI_")):
        _strip_counts(fig)
    base = os.path.join(out_dir, stem)
    # v6.27: the saved size is the size that counts for JACS. Tight cropping (savefig.bbox) is used unless it would
    # make the figure wider than 7 in / taller than the page (text sticking out): then the canvas itself is saved.
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer()).padded(float(plt.rcParams.get("savefig.pad_inches", 0.03)))
    wi, hi = fig.get_size_inches()
    bb = "tight"
    if tb.width * 25.4 > JACS["double_mm"] + 0.2 or tb.height * 25.4 > JACS["max_h_mm"]:
        bb, ws, hs = Bbox.from_bounds(0, 0, wi, hi), wi * 25.4, hi * 25.4
    else:
        ws, hs = tb.width * 25.4, tb.height * 25.4
    if JACS["single_mm"] + 0.5 < ws < JACS["double_min_mm"]:   # between the two JACS widths -> white margins
        dx = (JACS["double_min_mm"] - ws) / 25.4
        b0 = tb if bb == "tight" else bb
        bb = Bbox.from_bounds(b0.x0 - dx / 2, b0.y0, b0.width + dx, b0.height)
        ws = JACS["double_min_mm"]
    CHECK_ROWS[-1].update(width_mm=round(ws, 1), height_mm=round(hs, 1), **{"class": _size_class(ws, hs)})
    _write_check(out_dir)
    for ext in FORMATS:
        if ext in ("tif", "tiff"):                       # ACS: TIFF, >= 600 dpi for colour figures with text
            fig.savefig(f"{base}.{ext}", dpi=600, pil_kwargs={"compression": "tiff_lzw"}, bbox_inches=bb)
        else:
            fig.savefig(f"{base}.{ext}", dpi=600 if ext == "png" else None, bbox_inches=bb)
    with open(base + "_notes.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(notes) + "\n")
    print(f"[saved] {base}.{{{','.join(FORMATS)}}}")
    if show:
        plt.show()
    plt.close(fig)
