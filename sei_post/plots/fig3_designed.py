"""Fig3_network_designed (v6.27): the key reaction network of the paper, laid out by chemistry.

The species and steps are those of Fig3U_<scope>_key_products (the key species of Fig3_network_<scope>, union of the
cases); only the drawing is different - it is designed for the manuscript:

  * four horizontal lanes by chemistry, each read from left (precursor) to right (final products):
      EC -> organic SEI      species with C and H (EC, ring-opened EC, alkoxides, oligomers)
      C/O inorganics, gases  C and O without H (CO, CO3, C, C2O, C2, C3O ...), C2H4 / CO2 gases
      FSI- -> S / N          species with S or N (FNO4S2, NO4S2, SO2, NS, S, N ...)
      PF6- -> P / F          species with P or F (PF4, PF3, PF2, PF, P, CF3O3P, COP ...)
    columns = number of reaction steps from the initial molecule (as in Fig3), rows inside a lane ordered to
    reduce crossings (barycentre sweeps);
  * arrows: width = net forward events of the step (union of the cases, sqrt scale, legend), colour = median
    MD + kMC time of the step (log scale, viridis: dark = early, yellow = late);
  * product types: every final product (key product of Fig3U: the most abundant species of the last frames) sits on
    a halo in the colour of its type - organic SEI (alkoxides, glycolate), carbonate, carbide / C-O anions,
    S / N anions, P / F species, gas - with the type legend below the network;
  * labels: ID (class colour) and formula with the charge of species_ids_lock.csv; structures or formulas as set
    in its display column.
Size: JACS double column, 177.8 mm wide, height from the lanes (<= 215 mm).
Also drawn stand-alone from the tables of the key figure:
    python -m sei_post.plots.fig3_designed <figures_dir> [scope]
"""
from __future__ import annotations

import os
import re
import sys
from collections import defaultdict

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, PathPatch, Patch, Polygon
from matplotlib.path import Path

MM = 1 / 25.4
W_IN = 177.8 * MM
LANES = [("organic", "EC \u2192 organic SEI"), ("carbon", "C/O inorganics\n& gases"),
         ("sn", "FSI$^{-}$ \u2192 S / N"), ("pf", "PF$_6^{-}$ \u2192 P / F")]
LANE_BG = {"organic": "#FBF3EA", "carbon": "#F1F1F1", "sn": "#EAF5F1", "pf": "#F1EDF7"}
TYPES = [("organic", "organic SEI", "#D08A3C"), ("carbonate", "carbonate", "#3C5488"),
         ("lif", "F$^{-}$ / O$^{2-}$ (LiF, Li$_2$O)", "#C23B2B"),
         ("carbide", "carbide / C\u2013O anion", "#4D4D4D"), ("sn", "S / N anion", "#00A087"),
         ("pf", "P / F species", "#8E6BB8"), ("gas", "gas", "#9AA7B8")]
TYPE_COL = {k: c for k, _l, c in TYPES}
CLASS_COL = {"precursor": "#555555", "intermediate": "#8B4A62", "organic": "#9A5B1E", "inorganic": "#2E4F7F",
             "gas": "#5A4E8C"}
CMAP = plt.get_cmap("viridis")


def _el(formula):
    c = defaultdict(int)
    for e, n in re.findall(r"([A-Z][a-z]?)(\d*)", str(formula)):
        c[e] += int(n) if n else 1
    return c


def lane_of(formula, cls):
    c = _el(formula)
    if cls == "precursor":
        return "pf" if "P" in c else ("sn" if "S" in c else "organic")
    if "P" in c or ("F" in c and "S" not in c and "N" not in c):
        return "pf"
    if "S" in c or "N" in c:
        return "sn"
    if "H" in c and "C" in c and cls != "gas":
        return "organic"
    return "carbon"


def type_of(formula, cls):
    c = _el(formula)
    if cls == "gas":
        return "gas"
    if dict(c) in ({"F": 1}, {"O": 1}):
        return "lif"
    if "P" in c or ("F" in c and "C" not in c):
        return "pf"
    if "S" in c or "N" in c:
        return "sn"
    if "H" in c:
        return "organic"
    if dict(c) == {"C": 1, "O": 3}:
        return "carbonate"
    return "carbide"


def _place_rows(nodes, col, lane, edges, n_rows, sweeps=8):
    """Continuous row position (0 = top row of the lane) of every species: barycentre of its neighbours (weighted by
    the net events, neighbours in other lanes count with their lane offset), then packed one row apart inside each
    (lane, column) cell and clamped to the lane. Alternating left/right sweeps."""
    cells = defaultdict(list)
    for n in nodes:
        cells[(lane[n], col[n])].append(n)
    pos = {}
    for (l_, c), v in cells.items():
        v.sort()
        off = (n_rows[l_] - len(v)) / 2
        for i, n in enumerate(v):
            pos[n] = off + i
    nb = defaultdict(list)
    for (a, b), w in edges.items():
        nb[a].append((b, w))
        nb[b].append((a, w))
    gy = lambda m: LANE_IDX[lane[m]] * 100 + pos[m]
    cols = sorted({c for _l, c in cells})
    for s_ in range(sweeps):
        for c in (cols if s_ % 2 == 0 else cols[::-1]):
            for (l_, cc), v in cells.items():
                if cc != c:
                    continue
                want = {}
                for n in v:
                    xs = [(gy(m), w) for m, w in nb[n] if m != n]
                    if xs:
                        g = sum(x * w for x, w in xs) / sum(w for _x, w in xs) - LANE_IDX[l_] * 100
                        want[n] = float(np.clip(g, 0, n_rows[l_] - 1))
                    else:
                        want[n] = pos[n]
                v.sort(key=lambda n: want[n])
                p = []
                for n in v:
                    p.append(max(want[n], p[-1] + 1) if p else want[n])
                over = p[-1] - (n_rows[l_] - 1) if p else 0
                if over > 0:
                    p = [x - over for x in p]
                    for i in range(1, len(p)):
                        p[i] = max(p[i], p[i - 1] + 1)
                for n, x in zip(v, p):
                    pos[n] = max(0.0, x)
    return cells, pos


LANE_IDX = {k: i for i, (k, _l) in enumerate(LANES)}


def draw_designed(spec, out, stem="Fig3_network_designed", title=None, notes=None):
    """spec: {'nodes': {id: {formula, cls, col, product, label (tex), dep (or None), id_label}},
              'edges': {(a, b): {'n': net events, 't': median clock time (ps)}}}"""
    from .depict import draw_mol
    from .style import save_figure, set_style
    set_style(600)
    nodes, edges = spec["nodes"], spec["edges"]
    lane = {n: lane_of(v["formula"], v["cls"]) for n, v in nodes.items()}
    col = {n: int(v["col"]) for n, v in nodes.items()}
    cells = defaultdict(list)
    for n in nodes:
        cells[(lane[n], col[n])].append(n)
    ncol = max(col.values()) + 1
    rows = {k: max([len(v) for (l_, _c), v in cells.items() if l_ == k] or [0]) for k, _l in LANES}
    cells, rpos = _place_rows(list(nodes), col, lane, {e: d["n"] for e, d in edges.items()},
                              {k: max(rows[k], 1) for k, _l in LANES})
    struct = lambda n: nodes[n].get("dep") is not None and not nodes[n]["dep"].get("text_only")
    row_h = {k: (0.62 if any(struct(n) for (l_, _c), v in cells.items() if l_ == k for n in v) else 0.40)
             for k, _l in LANES}
    lane_h = {k: max(rows[k], 1) * row_h[k] + 0.12 for k, _l in LANES if rows[k]}
    top, bottom_leg = 0.30, 0.95
    H = top + sum(lane_h.values()) + bottom_leg
    H = min(H, 215 * MM)
    scale = (H - top - bottom_leg) / sum(lane_h.values())
    lane_h = {k: v * scale for k, v in lane_h.items()}
    x0, x1 = 0.36, W_IN - 0.06
    pitch = (x1 - x0) / ncol
    cw = min(pitch * 0.86, 1.15)
    fig = plt.figure(figsize=(W_IN, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_IN)
    ax.set_ylim(0, H)
    ax.axis("off")
    if title:
        ax.text(0.06, H - 0.12, title, ha="left", va="center", fontsize=7, fontweight="bold")
    # lanes
    yc, ytop = {}, H - top
    for k, lab in LANES:
        if k not in lane_h:
            continue
        h = lane_h[k]
        ax.add_patch(FancyBboxPatch((0.04, ytop - h + 0.02), W_IN - 0.08, h - 0.04,
                                    boxstyle="round,pad=0,rounding_size=0.04", fc=LANE_BG[k], ec="none", zorder=0))
        ax.text(0.17, ytop - h / 2, lab, rotation=90, ha="center", va="center", fontsize=5.5, color="#444444",
                fontweight="bold", linespacing=1.0)
        n_r = max(rows[k], 1)
        rh = (h - 0.12 * scale) / n_r
        for (l_, c), v in cells.items():
            if l_ != k:
                continue
            for n in v:
                yc[n] = ytop - 0.06 * scale - rh * (rpos[n] + 0.5)
        ytop -= h
    xc = {n: x0 + pitch * (col[n] + 0.5) for n in nodes}
    ch = {n: (row_h[lane[n]] * scale * 0.82) for n in nodes}
    # edges: ports spread over the cell height, thick ones drawn first
    tv = [d["t"] for d in edges.values() if d["t"] and d["t"] > 0]
    lo, hi = (max(min(tv), 0.1), max(tv)) if tv else (1.0, 1e3)
    lo, hi = 10 ** np.floor(np.log10(lo)), 10 ** np.ceil(np.log10(hi))
    norm = mcolors.LogNorm(lo, hi)
    nmax = max(d["n"] for d in edges.values())
    lw_of = lambda n: 0.45 + 3.3 * np.sqrt(n / nmax)
    outs, ins = defaultdict(list), defaultdict(list)
    for (a, b) in edges:
        outs[a].append((yc[b], (a, b)))
        ins[b].append((yc[a], (a, b)))
    po, pi = {}, {}
    for tab, store in ((outs, po), (ins, pi)):
        for n, lst in tab.items():
            lst.sort(key=lambda t: -t[0])
            m = len(lst)
            span = min(0.75 * ch[n], 0.05 * (m - 1))
            for i, (_y, e) in enumerate(lst):
                store[(n, e)] = yc[n] + (span / 2 - (span * i / (m - 1) if m > 1 else 0) if m > 1 else 0)
    hl = 0.045
    for (a, b), d in sorted(edges.items(), key=lambda t: -t[1]["n"]):
        xa, ya = xc[a] + cw / 2, po[(a, (a, b))]
        xb, yb = xc[b] - cw / 2 - hl, pi[(b, (a, b))]
        if xb <= xa:                                        # same column: loop to the right
            xb = xa + 0.05
        dx = max(xb - xa, 0.1)
        colr = CMAP(norm(min(max(d["t"], lo), hi))) if d["t"] else (0.6, 0.6, 0.6, 1)
        lw = lw_of(d["n"])
        p = Path([(xa, ya), (xa + 0.5 * dx, ya), (xb - 0.5 * dx, yb), (xb, yb)],
                 [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])
        ax.add_patch(PathPatch(p, fc="none", ec=colr, lw=lw, alpha=0.9, capstyle="butt", zorder=1,
                               linestyle=(0, (2.5, 1.5)) if d.get("low") else "-"))
        hw = 0.016 + 0.006 * lw
        ax.add_patch(Polygon([(xb, yb - hw), (xb + hl, yb), (xb, yb + hw)], closed=True, fc=colr, ec="none",
                             zorder=1.2))
    # species
    for n, v in nodes.items():
        x, y, h = xc[n], yc[n], ch[n]
        if v.get("product"):
            tc = TYPE_COL[type_of(v["formula"], v["cls"])]
            ax.add_patch(FancyBboxPatch((x - cw / 2, y - h / 2), cw, h, boxstyle="round,pad=0,rounding_size=0.05",
                                        fc=mcolors.to_rgba(tc, 0.22), ec=tc, lw=0.8, zorder=2))
        else:
            ax.add_patch(FancyBboxPatch((x - cw / 2, y - h / 2), cw, h, boxstyle="round,pad=0,rounding_size=0.05",
                                        fc=(1, 1, 1, 0.82), ec="none", zorder=2))
        idc = CLASS_COL.get(v["cls"], "#333333")
        dep = v.get("dep")
        if struct(n):
            draw_mol(ax, dep, x, y + 0.07, cw - 0.04, h - 0.17, lw=0.5, zorder=3)
            ax.text(x, y - h / 2 + 0.075, v["id_label"], ha="center", va="bottom", fontsize=5.0, fontweight="bold",
                    color=idc, zorder=4)
            ax.text(x, y - h / 2 + 0.012, v["label"], ha="center", va="bottom", fontsize=5.0, color="#555555",
                    zorder=4)
        else:
            ax.text(x, y + 0.04, v["label"], ha="center", va="center", fontsize=7.0, fontweight="bold",
                    color="#111111", zorder=4)
            ax.text(x, y - h / 2 + 0.02, v["id_label"], ha="center", va="bottom", fontsize=5.0, fontweight="bold",
                    color=idc, zorder=4)
    # legends: time colour bar, arrow width, product types
    yl = 0.62
    cax = ax.inset_axes([0.40 / W_IN, yl / H, 2.1 / W_IN, 0.07 / H])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=5.0, length=1.5, pad=1, width=0.4)
    cb.ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.text(0.40, yl + 0.13, "median MD + kMC time of the step (ps)", fontsize=5.5, color="#333333", va="bottom")
    xw = 2.85
    ax.text(xw, yl + 0.13, "net events of the step", fontsize=5.5, color="#333333", va="bottom")
    vals = [v for v in (1, 10, 50, 100, 200) if v < 0.8 * nmax][:3] + [int(nmax)]
    for i, v in enumerate(vals):
        xx = xw + i * 0.48
        ax.plot([xx, xx + 0.28], [yl + 0.035] * 2, color="#6F6F6F", lw=lw_of(v), solid_capstyle="butt")
        ax.text(xx + 0.14, yl - 0.05, str(v), ha="center", va="top", fontsize=5.0, color="#444444")
    ax.text(0.40, 0.37, "final products (halo):", fontsize=5.5, color="#333333", va="center")
    xx, yy = 1.45, 0.37
    for k, lab, c in TYPES:
        wl = 0.26 + 0.047 * len(re.sub(r"[${}^_]|\\mathrm", "", lab))
        if xx + wl > W_IN - 0.08:                           # wrap to a second row
            xx, yy = 1.45, yy - 0.13
        ax.add_patch(FancyBboxPatch((xx, yy - 0.04), 0.16, 0.08, boxstyle="round,pad=0,rounding_size=0.02",
                                    fc=mcolors.to_rgba(c, 0.22), ec=c, lw=0.8))
        ax.text(xx + 0.2, yy, lab, fontsize=5.5, va="center", color="#333333")
        xx += wl
    ax.text(0.40, 0.08, "ID colour = species class:", fontsize=5.0, color="#555555", va="center")
    xx = 1.45
    for k, c in CLASS_COL.items():
        ax.text(xx, 0.08, k, fontsize=5.0, color=c, fontweight="bold", va="center")
        xx += 0.12 + 0.05 * len(k)
    save_figure(fig, out, stem, notes or [__doc__.split("\n\n")[1]])
    plt.close(fig)
    return {"W_mm": W_IN / MM, "H_mm": H / MM, "n_nodes": len(nodes), "n_edges": len(edges)}


def spec_from_union(G, reg, dep, t_edge, targets, covr, low=()):
    """Species and steps of the key union figure (fig_network_union.draw_union)."""
    from .depict import label_tex
    layer = {it["key"]: it["layer"] for it in G["items"].values() if it.get("key") is not None}
    nodes = {}
    for n in G["nodes"]:
        nodes[n] = {"formula": reg.formula(n), "cls": reg.cls(n), "col": layer.get(n, 0), "product": n in targets,
                    "label": label_tex(reg, n, covr), "dep": dep.get(n), "id_label": reg.id(n)}
    edges = {e: {"n": v, "t": t_edge.get(e), "low": e in low} for e, v in G["edges"].items()}
    return {"nodes": nodes, "edges": edges}


def _tex_formula(f, q):
    s = re.sub(r"(\d+)", r"_{\1}", f)
    return f"$\\mathrm{{{s}}}$" + (f"$^{{{q.replace('-', chr(8722))}}}$" if q else "")


def spec_from_tables(figdir, scope="all"):
    """Stand-alone: network_union_<scope>_key_nodes/_edges.csv; charges and display from species_registry.csv and
    the lock (formulas only - structures need the registry of a run)."""
    import pandas as pd
    sd = os.path.join(figdir, "source_data")
    N = pd.read_csv(os.path.join(sd, f"network_union_{scope}_key_nodes.csv"))
    E = pd.read_csv(os.path.join(sd, f"network_union_{scope}_key_edges.csv"))
    reg = os.path.join(os.path.dirname(os.path.abspath(figdir)), "species_registry.csv")
    charge = {}
    if os.path.isfile(reg):
        R = pd.read_csv(reg)
        charge = {r.id: ("" if str(r.charge) in ("nan", "0", "") else str(r.charge)) for r in R.itertuples()}
    from ..species_labels import INORGANIC_CHARGE, _counts, charge_text
    nodes = {}
    for r in N.itertuples():
        q0 = charge.get(r.id)
        if q0 is None:                                       # no registry: charges of the small ions only
            q0 = next((v for k, v in INORGANIC_CHARGE.items() if _counts(k) == _counts(r.formula)),
                      "x-" if r._3 == "inorganic" else "")
        q = charge_text(q0)
        nodes[r.id] = {"formula": r.formula, "cls": r._3, "col": int(r.column), "product": bool(r.key_product),
                       "label": _tex_formula(r.formula, q), "dep": None, "id_label": r.id}
    edges = {(r.src_id, r.dst_id): {"n": int(r.net_events), "t": float(r.time_ps_colour)
                                    if str(r.time_ps_colour) != "nan" else None,
                                    "low": bool(r.below_threshold_route_step)} for r in E.itertuples()}
    return {"nodes": nodes, "edges": edges}


if __name__ == "__main__":
    fd = sys.argv[1]
    sc = sys.argv[2] if len(sys.argv) > 2 else "all"
    print(draw_designed(spec_from_tables(fd, sc), fd))
