"""Global (union) reaction networks with reaction time (step 'union', v6.13).

The GLOBAL_SUPERSET_UNION figures of the earlier analysis scripts, rebuilt on the Fig3 framework of this package:
the same species selection (fig_network._select: net flux, per-species strongest inputs and outputs, ancestry
closure so that every drawn species is reached from the initial molecules), the same layered layout
(fig_network._geometry: columns = longest reaction path from a precursor, crossing minimisation, least-squares
vertical placement) and the same structure drawings. Added: the reaction time.

  Fig3U_<scope>_all_species     every species of the union of the cases that has a net forward flux of at least
                                network_union.all.min_net_events (no top-N cut), on a large page
  Fig3U_<scope>_key_products    v6.14 (key.match_fig3: true, default): exactly the species of Fig3_network_<scope>
                                (read from source_data/network_drawn_<scope>.csv, else the same selection), drawn
                                with the reaction time; the main final products framed with their copies (xn).
                                match_fig3: false = v6.13: main products + force_ids and only the routes into them

Time is shown in one colour scale (log MD time, blue = early, red = late), used twice:
  * arrow colour  = median MD time of the elementary events of that step (network_union.time: median | first);
  * time tag      = small pill above each species with the median MD time of the events that form it
                    (initial molecules have none); in the key figure a second tag gives the copies left in the
                    last frame, summed over the cases.
A log-time colour bar at the bottom carries the stage boundaries of the ensemble figures (stage 1-4).
Arrow width = net events (edge_lw_min .. edge_lw_max). Structures: bond width network_union.bond_lw_pt.
Tables: figures/source_data/network_union_<scope>_<figure>_nodes.csv and _edges.csv.
"""
from __future__ import annotations

import csv
import math
import os
import textwrap
from collections import Counter, defaultdict

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, PathPatch, Polygon
from matplotlib.path import Path

from ..clock import ck1
from . import depict as _dp
from . import fig_network as fn
from . import fig_gap_wide  # noqa: F401  v6.17: wider first column gaps for every drawn geometry
from .depict import BOND_IN, display_depiction, draw_mol, label_tex
from .style import COLORS, save_figure, set_style

MM = 1 / 25.4
ROMAN = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII")
TIME_COLS = ["#2B4C9B", "#3FA7C9", "#E5A33A", "#C23B2B"]     # the stage colours of Fig3 style 'stage'
DEFAULTS = {
    "enabled": True,
    "figures": ["all", "key"],
    "scopes": "all",                 # all: one union of every case; groups: also one union per electrolyte group
    "methods": "all",                # all | MD+kMC | MD: which cases enter the union
    "time": "median",                # arrow colour: median | first MD time of the events of a step
    "node_time": True,               # time tag above every formed species
    "time_range_ps": None,           # [t_min, t_max] of the colour scale; None = from the data (2nd-98th pct.)
    "time_colors": TIME_COLS,
    "bond_lw_pt": 1.0,               # bond lines of the drawings (Fig3 v6.12: 0.5)
    "atom_label_bold": True,
    "edge_alpha": 0.85,
    "edge_lw_min": 0.5, "edge_lw_max": 3.4,
    "dashed_low": True,              # route edges below min_net_events dashed (as in Fig3)
    "all": {"style": "tree",                    # v6.16: tree = formation tree (fig_network_tree); layered = v6.15
            "top_n": 999, "min_net_events": 1, "keep_in": 2, "keep_out": 2, "keep_strong_frac": 0.5,
            "extra_hide_ids": ["I2", "I3"],          # v6.15: F- and O2- left out of the all-species figure
            "width_mm": 177.8, "max_height_mm": 215, "structure_scale": 0.9, "gap_y_mm": 5.5,
            "layout_restarts": 24, "col_gap_first_mm": 14, "col_gap_mm": 10, "col_gap_last_mm": 8},
    "key": {"match_fig3": True, "top_products": 10, "include_force_ids": True, "extra_ids": [], "min_net_events": 2,
            "keep_in": 1, "keep_out": 0, "width_mm": 177.8, "max_height_mm": 215, "structure_scale": 1.05,
            "min_structure_scale": 0.7, "fit_page": True, "gap_y_mm": 5.5, "layout_restarts": 64,
            "clear_layout": {"gap_y_mm": 1.8, "compact_gap_mm": 2.2, "legend_h_in": 0.95},   # v6.28: clear variant
            "col_gap_first_mm": 14, "col_gap_mm": 10, "col_gap_last_mm": 8},
}


def union_config(cfg):
    u = dict(DEFAULTS)
    user = dict(cfg.get("network_union") or {})
    for k, v in user.items():
        if isinstance(v, dict) and isinstance(u.get(k), dict):
            u[k] = {**u[k], **v}
        else:
            u[k] = v
    return u


# ----------------------------------------------------------------------------- data
def formation_times(results):
    """Median and first MD time of the events that form each species (species among the products and not among
    the reactants); reversal-flagged events and restart artefacts are left out."""
    ts = defaultdict(list)
    for r in results:
        for ev in r["events"]:
            if ev.get("exclude", False) or ev.get("reversal", False):
                continue
            for k in set(ev["P"]) - set(ev["R"]):
                ts[k].append(ck1(r["name"], ev["t"]))
    return {k: (float(np.median(v)), float(min(v)), len(v)) for k, v in ts.items()}


def edge_cases(results):
    c = defaultdict(set)
    for r in results:
        for ev in r["events"]:
            if ev.get("exclude", False):
                continue
            for ka, kb, _n in ev["tr"]:
                c[(ka, kb)].add(r["name"])
    return c


def final_copies(results):
    fin, cases, initial = Counter(), Counter(), set()
    for r in results:
        ck, C = r.get("count_keys") or [], r.get("counts")
        if C is None or not len(C):
            continue
        initial |= {k for k, c in zip(ck, C[0]) if c > 0}
        for k, c in zip(ck, C[-1]):
            if c > 0:
                fin[k] += int(c)
                cases[k] += 1
    return fin, cases, initial


def _method(r):
    try:
        from ..io import case_mode
        return case_mode(r)
    except Exception:
        return "?"


# ----------------------------------------------------------------------------- time scale
class TimeScale:
    def __init__(self, times, ucfg):
        tr = ucfg.get("time_range_ps")
        v = np.array([t for t in times if t is not None and np.isfinite(t) and t > 0], float)
        if tr:
            lo, hi = float(tr[0]), float(tr[1])
        elif len(v):
            lo, hi = np.percentile(v, 2), np.percentile(v, 98)
        else:
            lo, hi = 0.1, 1000.0
        lo = max(lo, 0.05)
        hi = max(hi, lo * 10)
        self.lo, self.hi = float(lo), float(hi)
        self.norm = mcolors.LogNorm(self.lo, self.hi, clip=True)
        self.cmap = mcolors.LinearSegmentedColormap.from_list("mdtime", list(ucfg.get("time_colors") or TIME_COLS))

    def color(self, t):
        if t is None or not np.isfinite(t):
            return "#9A9A9A"
        return self.cmap(self.norm(max(t, self.lo)))


def _fmt_t(t):
    if t >= 1000:
        return f"{t / 1000:.1f} ns" if t < 10000 else f"{t / 1000:.0f} ns"
    if t >= 10:
        return f"{t:.0f} ps"
    if t >= 1:
        return f"{t:.1f} ps"
    return f"{t:.2f} ps"


# ----------------------------------------------------------------------------- one figure
def _ncfg(cfg, ucfg, which):
    base = dict(cfg.get("network") or {})
    sub = dict(ucfg.get(which) or {})
    f3 = {k: v for k, v in (base.get("fig3_all") or {}).items() if k != "hide_ids"} if which == "key" else {}
    n = {**base, **f3, **sub}                    # v6.16: the key figure takes the Fig3_network_all drawing settings
    n["edge_color"] = "time"                 # reserves the colour-bar strip in _geometry
    n["_colorbar"] = True
    n["legend"] = False
    n["column_labels"] = False
    n["show_title"] = True
    n["panel_label"] = ""
    n["edge_lw_min"] = float(ucfg.get("edge_lw_min", 0.5))
    n["edge_lw_max"] = float(ucfg.get("edge_lw_max", 3.4))
    return n


def _targets(results, reg, ucfg, ncfg_base, hide, gross):
    k = ucfg.get("key") or {}
    tp = fn.top_products(results, reg, int(k.get("top_products", 10) or 0), hide, gross)
    ids = [reg.id(x) for x, _f, _n in tp]
    if k.get("include_force_ids", True):
        ids += [str(x) for x in (ncfg_base.get("force_ids") or [])]
    ids += [str(x) for x in (k.get("extra_ids") or [])]
    present = {x for e in gross for x in e}
    keys = []
    for i in dict.fromkeys(ids):
        kk = reg.key_of.get(i)
        if kk is not None and kk in present and kk not in hide:
            keys.append(kk)
    return keys, tp


def _fig3_species(out, tag, reg, gross, results, ncfg_base, hide, roots, prec):
    """Species keys drawn in Fig3_network_<tag>: from figures/source_data/network_drawn_<tag>.csv when it was written
    in this run or an earlier one, else the same selection as Fig3 (top_n flux species + force_ids + route_targets +
    top_products + their routes from the initial molecules)."""
    import pandas as pd
    p = os.path.join(out, "source_data", f"network_drawn_{tag}.csv")
    if os.path.isfile(p):
        t = pd.read_csv(p, dtype={"id": str})
        keys = {reg.key_of[i] for i in t["id"].astype(str) if i in reg.key_of}
        keys -= set(hide)
        if keys:
            return keys, os.path.basename(p)
    want = [str(x) for x in (ncfg_base.get("force_ids") or [])] + [str(x) for x in (ncfg_base.get("route_targets") or [])]
    force = {reg.key_of[x] for x in want if x in reg.key_of}
    force |= {k for k, _f, _n in fn.top_products(results, reg, int(ncfg_base.get("top_products", 0) or 0), hide, gross)}
    present = {x for e in gross for x in e}
    force &= present
    nodes, _edges, _info = fn._select(gross, {**ncfg_base, "force_keys": force, "_roots": roots,
                                              "top_n": int(ncfg_base.get("top_n", 21))}, prec)
    return set(nodes), "same selection as Fig3 (network_drawn csv not found)"


def _routes_only(edges, targets):
    """Keep only the edges that lie on a path into one of the targets."""
    pred = defaultdict(list)
    for a, b in edges:
        pred[b].append(a)
    anc, stack = set(targets), list(targets)
    while stack:
        b = stack.pop()
        for a in pred[b]:
            if a not in anc:
                anc.add(a)
                stack.append(a)
    return {e: v for e, v in edges.items() if e[1] in anc}


def draw_union(tag, title, which, results, reg, cfg, out, ucfg):
    ncfg_base = dict(cfg.get("network") or {})
    ncfg = _ncfg(cfg, ucfg, which)
    geo3 = None
    if which == "key" and bool((ucfg.get("key") or {}).get("match_fig3", True)) \
            and bool((ucfg.get("key") or {}).get("same_layout", True)):
        geo3 = (getattr(fn, "LAST_GEOM", {}) or {}).get(tag)    # v6.18: Fig3_network_<tag> as drawn in this run
    if geo3:
        ncfg = {**geo3[1], "edge_color": "time", "_colorbar": True, "show_title": True, "panel_label": "",
                "edge_lw_min": float(geo3[1].get("edge_lw_min", 0.45)),
                "edge_lw_max": float(geo3[1].get("edge_lw_max", 3.05))}
    if hasattr(fn, "_apply_style"):
        fn._apply_style(ncfg)
    covr = ncfg.get("charge_overrides") or {}
    gross = fn.aggregate(results)
    gross_all = Counter(gross)
    hide_ids_ = list(ncfg_base.get("hide_ids") or []) + list((ucfg.get(which) or {}).get("extra_hide_ids") or [])
    hide = {reg.key_of[str(x)] for x in hide_ids_ if str(x) in reg.key_of}
    if which == "all" and str((ucfg.get("all") or {}).get("style", "tree")) == "tree":
        from .fig_network_tree import draw_tree          # v6.16: formation tree, no reaction time
        return draw_tree(tag, f"Formation network of all species \u2013 most probable route of each species, union "
                              f"of {len(results)} cases", results, reg, cfg, out, ucfg, hide)
    gross = Counter({e: v for e, v in gross.items() if e[0] not in hide and e[1] not in hide})
    if not gross:
        print(f"[union] {tag}/{which}: no reaction events")
        return None
    prec = {k for k in reg.sp if reg.cls(k) == "precursor"}
    fin, ncases_fin, initial = final_copies(results)
    ncfg["_roots"] = prec | initial
    targets, tp = [], []
    match = which == "key" and bool((ucfg.get("key") or {}).get("match_fig3", True))
    fixed = (getattr(fn, "LAST_DRAWN", {}) or {}).get(tag) if match else None
    if fixed:                                     # v6.16: species AND steps of Fig3_network_<tag> of this run
        drawn = set(fixed[0])
        tpk = {k for k, _f, _n in fn.top_products(results, reg, int(ncfg_base.get("top_products", 10) or 0),
                                                  set(), gross)}
        targets = sorted(tpk & drawn, key=str)
        top_n = 0
        print(f"[union] {tag}/key: {len(drawn)} species, {len(fixed[1])} steps of Fig3_network_{tag} (this run)")
    elif match:                                   # v6.14: the species of Fig3_network_<tag>
        drawn, src_ = _fig3_species(out, tag, reg, gross, results, ncfg_base, hide, prec | initial, prec)
        if not drawn:
            print(f"[union] {tag}/key: no species of Fig3_network_{tag}")
            return None
        gross = Counter({e: v for e, v in gross.items() if e[0] in drawn and e[1] in drawn})
        tpk = {k for k, _f, _n in fn.top_products(results, reg, int(ncfg_base.get("top_products", 10) or 0),
                                                  hide, gross)}
        targets = sorted(tpk & drawn, key=str)
        for kk in ("keep_in", "keep_out", "keep_strong_frac", "min_net_events"):
            if kk in ncfg_base:
                ncfg[kk] = ncfg_base[kk]
        # every Fig3 species enters as an ordinary flux species (events restricted to them); species the thresholds
        # would still drop are forced (two forced species are never joined by _select, so force only those)
        top_n = len(drawn)
        ncfg["force_keys"] = set()
        ncfg["_roots"] = prec | initial
        nodes0, _e0, _i0 = fn._select(gross, {**ncfg, "top_n": top_n}, prec)
        ncfg["force_keys"] = set(drawn) - set(nodes0)
        print(f"[union] {tag}/key: {len(drawn)} species of Fig3_network_{tag} ({src_})"
              + (f"; forced back in: {len(ncfg['force_keys'])}" if ncfg["force_keys"] else ""))
    elif which == "key":
        targets, tp = _targets(results, reg, ucfg, ncfg_base, hide, gross)
        if not targets:
            print(f"[union] {tag}/key: no product with reaction events")
            return None
        ncfg["force_keys"] = set(targets)
        top_n = 0
    else:
        ncfg["force_keys"] = set()
        top_n = int(ncfg.get("top_n", 999))

    tclasses = list(ncfg.get("text_only_classes", ["inorganic", "gas"]) or [])
    sscale = float(geo3[2]) if geo3 else float(ncfg.get("structure_scale", 1.0))
    dep = {}
    for n in {x for e in gross for x in e}:
        try:
            dep[n] = display_depiction(reg, n, ncfg.get("display_smiles"), tclasses, label_tex(reg, n, covr))
            dep[n]["label_w"] = fn._label_est(reg.id(n), label_tex(reg, n, covr))
            dep[n]["bl"] = BOND_IN * sscale
        except Exception as exc:
            print(f"[union] structure of {reg.id(n)} not drawn: {exc}")
            dep[n] = {"xy": np.zeros((1, 2)), "labels": ["?"], "bonds": []}

    restarts = int(ncfg.get("layout_restarts", 24))
    while geo3:                                   # v6.18: same positions as Fig3_network_<tag>
        G = _geometry_from_fig3(geo3[0], dep, match)
        break
    while not geo3:
        G = (_geometry_fixed(gross, reg, ncfg, dep, prec, restarts, fixed) if fixed else
             _geometry_routes(gross, reg, ncfg, top_n, dep, prec, restarts,
                              targets if (which == "key" and not match) else None))
        if G is not None:
            G["info"]["match_fig3"] = match
        if G is None:
            print(f"[union] {tag}/{which}: no edge passes the thresholds")
            return None
        too_wide = G["W"] > G["W_target"] * 1.01 or G["H"] > float(ncfg.get("max_height_mm", 1000)) * MM
        if too_wide and bool(ncfg.get("fit_page", False)) and sscale > float(ncfg.get("min_structure_scale", 0.6)) + 1e-6:
            sscale = round(sscale - 0.05, 3)
            for d_ in dep.values():
                d_["bl"] = BOND_IN * sscale
            continue
        break

    t_edge = fn.main_times(results) if str(ucfg.get("time", "median")) == "median" else fn.first_times(results)
    t_form = formation_times(results)
    ecases = edge_cases(results)
    nodes, edges = G["nodes"], G["edges"]
    ts = TimeScale([t_edge.get(e) for e in edges] + [t_form.get(n, (None,))[0] for n in nodes], ucfg)
    stem = f"Fig3U_{tag}_{'all_species' if which == 'all' else 'key_products'}"
    _render(G, stem, title, which, results, reg, cfg, ncfg, ucfg, dep, covr, prec, ts, t_edge, t_form, fin,
            ncases_fin, set(targets), sscale, out)
    _tables(tag, which, G, reg, t_edge, t_form, fin, ncases_fin, ecases, gross, prec, set(targets), out)
    if which == "key":
        if (ucfg.get("key") or {}).get("clear_figure", True):      # v6.27: the same figure without time / copies /
            uc_ = {**ucfg, "node_time": False, "clear": True}       # product frames / stage and legend texts
            Gc = _relayout_clear(G, (ucfg.get("key") or {}).get("clear_layout") or {})
            print(f"[union] {stem}_clear: {Gc['W'] / MM:.0f} x {Gc['H'] / MM:.0f} mm (clear layout)")
            _render(Gc, stem + "_clear", title.split(" with reaction time")[0], which, results, reg, cfg, ncfg, uc_,
                    dep, covr, prec, ts, t_edge, t_form, {}, ncases_fin, set(), sscale, out)
        if (ucfg.get("key") or {}).get("designed_figure", True):   # v6.27: Fig3_network_designed
            try:
                from .fig3_designed import draw_designed, spec_from_union
                low = G["info"].get("forced_low_edges", set())
                res = draw_designed(spec_from_union(G, reg, dep, t_edge, set(targets), covr, low), out,
                                    "Fig3_network_designed" if tag == "all" else f"Fig3_network_designed_{tag}",
                                    f"Reaction network of the SEI \u2013 key species, union of {len(results)} cases")
                print(f"[union] Fig3_network_designed: {res['n_nodes']} species, {res['n_edges']} steps, "
                      f"{res['W_mm']:.0f} x {res['H_mm']:.0f} mm")
            except Exception:
                import traceback
                print(f"[FAIL] Fig3_network_designed\n{traceback.format_exc()}")
    if which == "all":
        _excluded(tag, G, reg, results, gross_all, hide, ncfg, prec, out)
    n_mined = len({x for e in gross for x in e})
    print(f"[union] {stem}: {len(nodes)} species ({n_mined} with reaction events in this union), {len(edges)} steps, "
          f"{G['nL']} columns, {G['ncross']} crossings, {G['W'] / MM:.0f} x {G['H'] / MM:.0f} mm, structures "
          f"{sscale:.0%}; time scale {_fmt_t(ts.lo)} - {_fmt_t(ts.hi)}")
    return {"stem": stem, "n_nodes": len(nodes), "n_edges": len(edges), "W_mm": G["W"] / MM, "H_mm": G["H"] / MM}


COLORBAR_STRIP_IN = 0.34                          # bottom strip for the time colour bar (key figure on Fig3's layout)


def _geometry_from_fig3(G0, dep, match):
    """Copy of the geometry Fig3_network_<tag> was drawn with (fig_network.LAST_GEOM): identical positions, node
    sizes and column gaps; only a strip for the time colour bar is added at the bottom."""
    G = dict(G0)
    G["info"] = dict(G0["info"])
    G["info"]["match_fig3"] = match
    G["H"] = G0["H"] + COLORBAR_STRIP_IN
    G["legend_h"] = G0["legend_h"] + COLORBAR_STRIP_IN
    for n in G["nodes"]:                          # one-line / two-line label decision as in Fig3
        if n in dep:
            fn._node_dims(dep[n])
    return G


def _geometry_fixed(gross, reg, ncfg, dep, prec, restarts, fixed):
    """fig_network._geometry on exactly the species and steps that Fig3 drew (fig_network.LAST_DRAWN)."""
    nodes, edges, info = fixed
    orig = fn._select

    def sel(g, c, p):
        return sorted(nodes, key=str), dict(edges), dict(info)
    fn._select = sel
    try:
        return fn._geometry(gross, reg, ncfg, len(nodes), dep, prec, restarts)
    finally:
        fn._select = orig


def _geometry_routes(gross, reg, ncfg, top_n, dep, prec, restarts, targets):
    """fig_network._geometry; for the key figure the selection is first reduced to the routes into the targets."""
    if not targets:
        return fn._geometry(gross, reg, ncfg, top_n, dep, prec, restarts)
    orig = fn._select

    def sel(g, c, p):
        nodes, edges, info = orig(g, c, p)
        edges = _routes_only(edges, targets)
        return sorted({x for e in edges for x in e}, key=str), edges, info
    fn._select = sel
    try:
        return fn._geometry(gross, reg, ncfg, top_n, dep, prec, restarts)
    finally:
        fn._select = orig


def _render(G, stem, title, which, results, reg, cfg, ncfg, ucfg, dep, covr, prec, ts, t_edge, t_form, fin,
            ncases_fin, targets, sscale, out):
    nodes, edges, items, dims = G["nodes"], G["edges"], G["items"], G["dims"]
    chains, colw, nL = G["chains"], G["colw"], G["nL"]
    W, H, y = G["W"], G["H"], G["y"]
    LH = G["legend_h"]
    yshift = LH - G["bot"]
    gaps = G.get("gaps") or [G["gx"]] * max(nL - 1, 0)
    colx = [fn.MARGIN + sum(colw[:L]) + sum(gaps[:L]) for L in range(nL)]
    bond_lw = float(ucfg.get("bond_lw_pt", 1.0))
    if which == "key":                         # v6.17: the key figure is drawn like Fig3_network_all
        bond_lw = float(((cfg.get("network") or {}).get("fig3_all") or {}).get("bond_lw_pt", bond_lw))
    old_w = getattr(_dp, "ATOM_LABEL_WEIGHT", None)
    if old_w is not None:
        _dp.ATOM_LABEL_WEIGHT = "bold" if ucfg.get("atom_label_bold", True) else "normal"

    def xl(i):
        it = items[i]
        return colx[it["layer"]] + (0.0 if it["key"] is None else (colw[it["layer"]] - dims[it["key"]][0]) / 2)

    def xr(i):
        it = items[i]
        return colx[it["layer"]] + colw[it["layer"]] - (0.0 if it["key"] is None
                                                        else (colw[it["layer"]] - dims[it["key"]][0]) / 2)
    cy = {i: y[i] + yshift for i in y}

    set_style(cfg.get("dpi", 600))
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.text(fn.MARGIN, H - 0.08, title, ha="left", va="center", fontsize=fn.FS_TITLE + 0.5, fontweight="bold")
    ax.plot([fn.MARGIN, W - fn.MARGIN], [H - 0.19, H - 0.19], color=fn.RULE_COL, lw=0.4, solid_capstyle="butt")

    # ---- ports (as in Fig3)
    out_p, in_p = defaultdict(list), defaultdict(list)
    for e, ids in chains.items():
        out_p[ids[0]].append((cy[ids[1]], e))
        in_p[ids[-1]].append((cy[ids[-2]], e))
    port_out, port_in = {}, {}
    for table, store in ((out_p, port_out), (in_p, port_in)):
        for n, lst in table.items():
            lst.sort(key=lambda t: -t[0])
            m, hh = len(lst), items[n]["h"]
            for k, (_, e) in enumerate(lst):
                off = 0.0 if m == 1 else (0.5 * (m - 1) - k) * min(0.10, 0.60 * hh / (m - 1))
                store[(n, e)] = cy[n] + off

    vmax = max(edges.values())
    lo_, hi_ = float(ncfg["edge_lw_min"]), float(ncfg["edge_lw_max"])
    alpha = float(ucfg.get("edge_alpha", 0.85))
    low = G["info"].get("forced_low_edges", set()) if ucfg.get("dashed_low", True) else set()
    hl = 0.055
    for e in sorted(edges, key=lambda e: edges[e]):
        ids = chains[e]
        lw = lo_ + (hi_ - lo_) * np.log1p(edges[e]) / np.log1p(vmax)
        col = mcolors.to_rgba(ts.color(t_edge.get(e)), alpha)
        verts, codes = [], []
        for s_, (a, b) in enumerate(zip(ids[:-1], ids[1:])):
            last = s_ == len(ids) - 2
            ya = port_out[(a, e)] if s_ == 0 else cy[a]
            yb = port_in[(b, e)] if last else cy[b]
            xa, xb = xr(a), xl(b) - (hl if last else 0.0)
            if s_ == 0:
                verts.append((xa, ya))
                codes.append(Path.MOVETO)
            d = xb - xa
            verts += [(xa + 0.5 * d, ya), (xb - 0.5 * d, yb), (xb, yb)]
            codes += [Path.CURVE4] * 3
            if not last:
                verts.append((xr(b), cy[b]))
                codes.append(Path.LINETO)
        ax.add_patch(PathPatch(Path(verts, codes), fc="none", ec=col, lw=lw, capstyle="butt", zorder=1.3,
                               linestyle=(0, (3, 1.5)) if e in low else "-"))
        tx, ty = xl(ids[-1]), port_in[(ids[-1], e)]
        hw = 0.018 + 0.0055 * lw
        ax.add_patch(Polygon([(tx - hl, ty - hw), (tx, ty), (tx - hl, ty + hw)], closed=True, fc=col, ec="none",
                             zorder=1.4))

    # ---- species
    for n in nodes:
        i = ("n", n)
        nw, nh = dims[n]
        x0, yc = xl(i), cy[i]
        cls = reg.cls(n)
        idcol = fn._dark(COLORS["class"].get(cls, "#333333"), 0.65)
        if n in targets:                                          # key figure: main products framed lightly
            b_ = COLORS["class"].get(cls, "#9A9A9A")
            ax.add_patch(FancyBboxPatch((x0, yc - nh / 2), nw, nh, boxstyle="round,pad=0,rounding_size=0.05",
                                        fc=fn._tint(b_, 0.10), ec=fn._tint(b_, 0.55), lw=0.5, zorder=0.8))
        if dep[n].get("text_only"):
            ax.text(x0 + nw / 2, yc + 0.07, dep[n]["labels"][0], ha="center", va="center",
                    fontsize=fn.FS_TEXTNODE * max(1.0, sscale) ** 0.7, fontweight="bold", color="#111111", zorder=5)
            ax.text(x0 + nw / 2, yc - nh / 2 + 0.05, reg.id(n), ha="center", va="bottom", fontsize=fn.FS_ID,
                    fontweight="bold", color=idcol, zorder=5)
        elif dep[n].get("one_line"):
            wid = 0.60 * fn.FS_ID / 72 * len(reg.id(n))
            xs = x0 + nw / 2 - dep[n]["label_w"] / 2
            ax.text(xs, yc - nh / 2 + 0.035, reg.id(n), ha="left", va="bottom", fontsize=fn.FS_ID,
                    fontweight="bold", color=idcol, zorder=5)
            ax.text(xs + wid + 0.07, yc - nh / 2 + 0.035, label_tex(reg, n, covr), ha="left", va="bottom",
                    fontsize=fn.FS_FORMULA, color=fn.TXT_GREY, zorder=5)
            draw_mol(ax, dep[n], x0 + nw / 2, yc + (fn.STRIP_1 - fn.STRIP_T) / 2, nw - 0.08,
                     nh - fn.STRIP_T - fn.STRIP_1, lw=bond_lw)
        else:
            ax.text(x0 + nw / 2, yc - nh / 2 + 0.115, reg.id(n), ha="center", va="bottom", fontsize=fn.FS_ID,
                    fontweight="bold", color=idcol, zorder=5)
            ax.text(x0 + nw / 2, yc - nh / 2 + 0.02, label_tex(reg, n, covr), ha="center", va="bottom",
                    fontsize=fn.FS_FORMULA, color=fn.TXT_GREY, zorder=5)
            if len(dep[n]["xy"]) == 1:
                draw_mol(ax, dep[n], x0 + nw / 2, yc + 0.08, nw, nh - fn.STRIP_B, lw=bond_lw)
            else:
                draw_mol(ax, dep[n], x0 + nw / 2, yc + (fn.STRIP_B - fn.STRIP_T) / 2, nw - 0.08,
                         nh - fn.STRIP_T - fn.STRIP_B, lw=bond_lw)
        # time tag (median formation time) and, for the products of the key figure, the copies left at the end
        tags = []
        if ucfg.get("node_time", True) and n not in prec and n in t_form:
            tags.append((_fmt_t(t_form[n][0]), ts.color(t_form[n][0]), "white"))
        if which == "key" and n in targets and fin.get(n):
            tags.append((f"\u00d7{fin[n]}", "white", "#333333"))
        _pills(ax, tags, x0 + nw / 2, yc + nh / 2 + 0.005)
    if old_w is not None:
        _dp.ATOM_LABEL_WEIGHT = old_w

    if ucfg.get("clear"):                      # v6.28: the clear variant has a large legend
        _colorbar_big(ax, fig, W, H, LH, ts)
    else:
        _colorbar(ax, fig, W, H, ts, cfg, ucfg, which)
    cap = _caption(stem, which, G, ts, ucfg, len(results))
    save_figure(fig, out, stem, [cap])
    with open(os.path.join(out, f"{stem}_caption.txt"), "w", encoding="utf-8") as fh:
        fh.write(cap + "\n")


def _relayout_clear(G0, lay):
    """Vertical layout of the clear key figure (v6.28). The columns, the order inside every column and the species
    cells are those of Fig3_network_<tag> (G0); only the vertical packing changes: neighbours in a column are
    gap_y_mm apart (least-squares placement as in Fig 3), every empty band taller than compact_gap_mm is closed, and
    a legend strip of legend_h_in is kept below the network."""
    gap_mm = float(lay.get("gap_y_mm", 1.8))
    comp_mm = float(lay.get("compact_gap_mm", 2.2))
    leg = float(lay.get("legend_h_in", 0.95))
    G = dict(G0)
    height = {i: it["h"] for i, it in G0["items"].items()}
    uedges = []
    for e, ids in G0["chains"].items():
        wn = float(G0["edges"][e]) ** 0.5
        uedges += [(p, q, wn) for p, q in zip(ids[:-1], ids[1:])]
    gap = gap_mm * MM
    y = fn._place_y(G0["layers"], uedges, height, gap)
    real = {i for i, it in G0["items"].items() if it["key"] is not None}
    y = _compact_bands(y, height, real, comp_mm * MM)
    top = max(y[i] + height[i] / 2.0 for i in y)
    bot = min(y[i] - height[i] / 2.0 for i in y)
    G.update(y=y, top=top, bot=bot, legend_h=leg, H=(top - bot) + leg + G0["head_h"])
    return G


def _compact_bands(y, height, real, max_gap):
    """Close the empty horizontal bands between species cells taller than max_gap. Routing points of long steps
    (items not in `real`) may lie inside a band: they are remapped linearly into the closed band, so the steps keep
    their order and their smooth course. Items above a band move down by the amount removed."""
    iv = sorted((y[i] - height[i] / 2.0, y[i] + height[i] / 2.0) for i in real)
    if not iv:
        return y
    merged = [list(iv[0])]
    for lo, hi in iv[1:]:
        if lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    bands = [(hi0, lo1) for (_l0, hi0), (lo1, _h1) in zip(merged[:-1], merged[1:]) if lo1 - hi0 > max_gap]
    if not bands:
        return y

    def remap(v):
        shift = 0.0
        for hi0, lo1 in bands:
            if v >= lo1:
                shift += (lo1 - hi0) - max_gap
            elif v > hi0:
                return hi0 - shift + (v - hi0) * max_gap / (lo1 - hi0)
            else:
                break
        return v - shift
    return {i: remap(v) for i, v in y.items()}


def _colorbar_big(ax, fig, W, H, LH, ts):
    """Colour bar and width key of the clear key figure (v6.28): type 7 pt / 6.5 pt, the strip LH inches high."""
    cw = min(3.6, 0.52 * W)
    x0, y0, hb = fn.MARGIN + 0.10, 0.30, 0.10
    cax = ax.inset_axes([x0 / W, y0 / H, cw / W, hb / H])
    sm = plt.cm.ScalarMappable(norm=ts.norm, cmap=ts.cmap)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=6.5, length=2.0, pad=1.5, width=0.5)
    cb.ax.xaxis.set_minor_formatter(plt.NullFormatter())
    cb.ax.xaxis.set_major_formatter(plt.FuncFormatter(
        lambda v, _p: (f"{v / 1000:g} ns" if v >= 1000 else f"{v:g} ps" if v >= 1 else f"{v:g}")))
    ax.text(x0, y0 + hb + 0.17, "MD + kMC time of the step (median, log scale)", ha="left", va="bottom",
            fontsize=7.0, color="#222222")
    xw = x0 + cw + 0.55
    ax.text(xw, y0 + hb + 0.17, "net events of the step", ha="left", va="bottom", fontsize=7.0, color="#222222")
    xs = xw
    for v, lw in (("few", 0.6), ("many", 3.0)):
        ax.plot([xs, xs + 0.34], [y0 + hb / 2] * 2, color="#7A7A7A", lw=lw, solid_capstyle="butt")
        ax.text(xs + 0.40, y0 + hb / 2, v, ha="left", va="center", fontsize=6.5, color="#333333")
        xs += 0.98


def _pills(ax, tags, xc, ybase):
    """Rounded tags centred above a species cell, side by side."""
    if not tags:
        return
    fs = 5.0
    ws = [0.045 + 0.052 * len(t[0]) * fs / 5.0 for t in tags]
    gap = 0.03
    x = xc - (sum(ws) + gap * (len(ws) - 1)) / 2
    h = 0.085
    for (txt, fc, tc), w in zip(tags, ws):
        ec = "#666666" if fc == "white" else "none"
        ax.add_patch(FancyBboxPatch((x, ybase - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc=fc, ec=ec, lw=0.35, zorder=6))
        ax.text(x + w / 2, ybase, txt, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold", zorder=7)
        x += w + gap


def _colorbar(ax, fig, W, H, ts, cfg, ucfg, which):
    cw = min(2.6, 0.45 * W)
    x0, y0, hb = fn.MARGIN + 0.05, 0.13, 0.055
    cax = ax.inset_axes([x0 / W, y0 / H, cw / W, hb / H])
    sm = plt.cm.ScalarMappable(norm=ts.norm, cmap=ts.cmap)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=5.0, length=1.5, pad=1.0, width=0.4)
    cb.ax.xaxis.set_minor_formatter(plt.NullFormatter())
    cb.ax.xaxis.set_major_formatter(plt.FuncFormatter(
        lambda v, _p: (f"{v / 1000:g} ns" if v >= 1000 else f"{v:g} ps" if v >= 1 else f"{v:g}")))
    lab = ("MD + kMC time (log scale): arrow = median time of the step" if str(ucfg.get("time", "median")) == "median"
           else "MD + kMC time (log scale): arrow = first occurrence of the step")
    if ucfg.get("node_time", True):
        lab += "; tag = median time at which the species is formed"
    clear = bool(ucfg.get("clear"))
    ax.text(x0, y0 - 0.115, "MD + kMC time (ps)" if clear else lab, ha="left", va="top", fontsize=5.3,
            color="#333333")
    st = None if clear else cfg.get("_stage_edges")
    if st is not None and len(st) > 2:
        lg = lambda t: (math.log10(max(min(t, ts.hi), ts.lo)) - math.log10(ts.lo)) / (math.log10(ts.hi) - math.log10(ts.lo))
        for t in st[1:-1]:
            if ts.lo < t < ts.hi:
                cax.axvline(t, color="white", lw=0.8)
        first = True
        for k, (a_, b_) in enumerate(zip(st[:-1], st[1:]), start=1):
            fa, fb = lg(max(a_, ts.lo)), lg(min(b_, ts.hi))
            if fb - fa < 0.002 or (fb - fa) * cw < (0.30 if first else 0.10):
                continue
            m = 10 ** (math.log10(ts.lo) + 0.5 * (fa + fb) * (math.log10(ts.hi) - math.log10(ts.lo)))
            rn = ROMAN[k - 1] if k <= len(ROMAN) else str(k)
            cax.text(m, 1.3, f"stage {rn}" if first else rn, transform=cax.get_xaxis_transform(), ha="center",
                     va="bottom", fontsize=4.6, color="#555555")
            first = False
    lo_, hi_ = 0.5, 3.4
    xw = x0 + cw + 0.35
    ax.text(xw, y0 + hb / 2, "net events", ha="left", va="center", fontsize=5.3, color="#444444")
    xs = xw + 0.45
    for v, lw in (("few", 0.6), ("many", 3.0)):
        ax.plot([xs, xs + 0.28], [y0 + hb / 2] * 2, color="#8A8A8A", lw=lw, solid_capstyle="butt")
        ax.text(xs + 0.31, y0 + hb / 2, v, ha="left", va="center", fontsize=5.0, color="#555555")
        xs += 0.62
    if which == "key" and not clear:
        ax.text(xs + 0.05, y0 + hb / 2, "\u00d7n = copies in the last frame (all cases)", ha="left", va="center",
                fontsize=5.0, color="#555555")


def _caption(stem, which, G, ts, ucfg, n_cases):
    info = G["info"]
    what = ("every species with a net forward flux of at least "
            f"{info['min_net']} events (per species the {info['k_in']} strongest inputs and {info['k_out']} "
            "strongest outputs, plus every step above "
            f"{info['frac']:.0%} of the strongest)" if which == "all" else
            "the main final products (most copies in the last frame, framed) and the requested species, with only "
            "the steps that lead to them from the initial molecules")
    if which == "key" and info.get("match_fig3"):
        what = "the species of Fig. 3 (network_all), with the main final products framed"
    return textwrap.fill(
        f"Reaction network of the union of {n_cases} cases: {what}. Layout as in Fig. 3: columns give the longest "
        "reaction path from a precursor; every species is traceable to the initial molecules (route steps below the "
        "event threshold dashed). Structures from the trajectory covalent graph with inferred bond orders and charges "
        "(precursors: textbook structures; inorganic species, gases and network.text_only_ids by formula). Arrow width: net events "
        "n(A\u2192B) \u2212 n(B\u2192A). Colour: MD time on a log scale from "
        f"{_fmt_t(ts.lo)} (blue) to {_fmt_t(ts.hi)} (red); arrows give the "
        f"{'median' if str(ucfg.get('time', 'median')) == 'median' else 'first'} time of the events of the step, the "
        "tag above a species the median time of the events that form it (events undone within the flicker window "
        "excluded). White lines on the colour bar: boundaries of the reaction stages (reaction_stages_ps). "
        f"Shown: {len(G['nodes'])} species, {len(G['edges'])} steps. Source data: "
        f"source_data/network_union_*_{which}_nodes.csv and _edges.csv.", width=110)


def _excluded(tag, G, reg, results, gross_all, hide, ncfg, prec, out):
    """Why each species of the union is (not) in the all-species figure: source_data/network_union_<tag>_all_species_
    accounting.csv and a one-line summary. Reasons: hidden (hide_ids / extra_hide_ids); no transfer event (the species
    only appears without an elementary event that moves heavy atoms into or out of it, e.g. at a restart); net flux
    below min_net_events (every step into and out of it is undone as often as it happens); dropped by the selection
    (only cyclic or precursor-regenerating steps, or no route from the initial molecules)."""
    present = set()
    for r in results:
        ck, C = r.get("count_keys") or [], r.get("counts")
        if C is not None and len(C):
            present |= {k for k, m in zip(ck, np.asarray(C).max(0)) if m > 0}
    min_net = int(ncfg.get("min_net_events", 1))
    best = Counter()
    in_events = set()
    for (a, b), v in gross_all.items():
        if a == b:
            continue
        in_events |= {a, b}
        net = v - gross_all.get((b, a), 0)
        best[a] = max(best[a], net)
        best[b] = max(best[b], net)
    drawn = set(G["nodes"])
    present |= drawn | in_events                    # species seen in counts, in events or drawn
    unt = set(G["info"].get("dropped_untraceable") or [])
    rows, cnt = [], Counter()
    for k in sorted(present, key=lambda k: str(reg.id(k))):
        if k in drawn:
            why = "drawn"
        elif k in hide:
            why = "hidden"
        elif k not in in_events:
            why = "no transfer event"
        elif best[k] < min_net:
            why = f"net flux below {min_net}"
        elif k in unt:
            why = "no route from the initial molecules"
        else:
            why = "only cyclic or precursor-regenerating steps"
        cnt[why] += 1
        rows.append([reg.id(k), reg.formula(k), reg.cls(k), why, int(best[k])])
    sd = os.path.join(out, "source_data")
    os.makedirs(sd, exist_ok=True)
    with open(os.path.join(sd, f"network_union_{tag}_all_species_accounting.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "formula", "class", "status", "largest_net_flux_of_its_steps"])
        w.writerows(rows)
    print(f"[union] {tag}: {len(present)} species in the union; " + ", ".join(f"{v} {k}" for k, v in cnt.most_common())
          + f" (network_union_{tag}_all_species_accounting.csv)")


def _tables(tag, which, G, reg, t_edge, t_form, fin, ncases_fin, ecases, gross, prec, targets, out):
    sd = os.path.join(out, "source_data")
    os.makedirs(sd, exist_ok=True)
    layer = {it["key"]: it["layer"] for it in G["items"].values() if it.get("key") is not None}
    roots = set(prec) | set(G["info"].get("roots") or ())
    seen, _ = fn._reachable(G["edges"], roots)
    with open(os.path.join(sd, f"network_union_{tag}_{which}_nodes.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "formula", "class", "column", "median_formation_t_ps", "first_formation_t_ps",
                    "formation_events", "copies_last_frame_all_cases", "n_cases_last_frame", "key_product",
                    "reachable_from_initial_species"])
        for n in sorted(G["nodes"], key=lambda k: (layer.get(k, 0), reg.id(k))):
            tf = t_form.get(n)
            w.writerow([reg.id(n), reg.formula(n), reg.cls(n), layer.get(n, ""),
                        "" if tf is None else round(tf[0], 3), "" if tf is None else round(tf[1], 3),
                        0 if tf is None else tf[2], fin.get(n, 0), ncases_fin.get(n, 0), n in targets,
                        n in roots or n in seen])
    low = G["info"].get("forced_low_edges", set())
    with open(os.path.join(sd, f"network_union_{tag}_{which}_edges.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["src_id", "dst_id", "net_events", "forward_events", "backward_events", "time_ps_colour",
                    "n_cases", "below_threshold_route_step"])
        for (a, b), v in sorted(G["edges"].items(), key=lambda t: -t[1]):
            t = t_edge.get((a, b))
            w.writerow([reg.id(a), reg.id(b), v, gross.get((a, b), 0), gross.get((b, a), 0),
                        "" if t is None else round(t, 3), len(ecases.get((a, b), ())), (a, b) in low])


# ----------------------------------------------------------------------------- driver
def figure_union(results, reg, cfg, out):
    ucfg = union_config(cfg)
    if not ucfg.get("enabled", True):
        print("[union] network_union.enabled is false")
        return []
    meth = str(ucfg.get("methods", "all"))
    rs = results if meth == "all" else [r for r in results if _method(r) == meth]
    if not rs:
        print(f"[union] no case with method {meth}")
        return []
    scopes = [("all", rs)]
    if str(ucfg.get("scopes", "all")) == "groups":
        by = defaultdict(list)
        for r in rs:
            by[r["group"]].append(r)
        scopes += [(g.replace(":", "-").replace("(", "").replace(")", ""), v) for g, v in by.items()]
    done = []
    for tag, rr in scopes:
        grp = "" if tag == "all" else f", {tag}"
        for which in ucfg.get("figures") or ["all", "key"]:
            if which not in ("all", "key"):
                continue
            title = (f"Reaction network \u2013 all species, union of {len(rr)} cases{grp}" if which == "all" else
                     (f"Reaction network \u2013 key species of Fig. 3 with reaction time, union of {len(rr)} cases{grp}"
                      if (ucfg.get("key") or {}).get("match_fig3", True) else
                      f"Reaction network \u2013 routes to the main products, union of {len(rr)} cases{grp}"))
            try:
                res = draw_union(tag, title, which, rr, reg, cfg, out, ucfg)
            except Exception:
                import traceback
                print(f"[FAIL] union network {tag}/{which}\n{traceback.format_exc()}")
                res = None
            if res:
                done.append(res)
    return done
