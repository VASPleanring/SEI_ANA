"""Fig. 3 | Reaction network of SEI formation, built ONLY from mined trajectory events.

Edge A->B exists iff heavy atoms of species A ended up in species B in an elementary event
detected between consecutive analysed frames. Net flux = n(A->B) - n(B->A) removes
back-and-forth noise. Every node is drawn from the covalent graph that defines its ID, and
the ID / formula / class are those of the unified species registry (user dictionary), i.e.
identical to the heat map, the species key and all source-data tables.

Layout: columns = longest reaction path from a precursor (cycles removed with the
Eades-Lin-Smyth heuristic), dummy lanes for edges spanning several columns, crossing
minimisation (weighted barycentre sweeps, random restarts), least-squares vertical placement
with order and spacing constraints, Bezier edges with horizontal tangents.

Readability: per species the strongest incoming/outgoing net edges, plus every edge above a
fraction of the maximum; the strongest incoming edge of each species is the opaque "main
route". `force_ids` adds named species (and their strongest edges, even below the event
threshold) on top of the top-N species; IDs not found in the mined trajectories are reported,
never drawn. The complete edge list is always in source_data/network_edges.csv.

YAML ``network:`` keys (all optional): top_n, min_top_n, min_net_events, keep_in, keep_out,
keep_strong_frac, edge_labels (backbone|all|none), edge_color (class|mono), node_frame
(key|all|none), width_mm (89|120|183), max_height_mm, panel_label, show_title, force_ids,
scopes (list of groups for SI networks; "all" is always drawn).
"""
from __future__ import annotations

import csv
import os
import random
import re
import textwrap
from collections import Counter, defaultdict

import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, PathPatch, Polygon
from matplotlib.path import Path

from ..clock import ck1
from .depict import BOND_IN, display_depiction, draw_mol, label_tex, mol_extent
from .style import COLORS, glab, save_figure, set_style

MM = 1 / 25.4
LAST_DRAWN = {}            # v6.16: {tag: (species, steps, info)} of the last main figure of a scope (union key figure)
LAST_GEOM = {}             # v6.18: {tag: (geometry, network parameters, structure scale)} as drawn (key figure, old IDs)
CLASS_ORDER = ("precursor", "intermediate", "organic", "inorganic", "gas")
CLASS_LABEL = {"precursor": "Precursor", "intermediate": "Intermediate (R)",
               "organic": "Organic product (O)", "inorganic": "Inorganic product (I)",
               "gas": "Gas (G)"}
MAIN_GREY, SIDE_GREY = "#2B2B2B", "#9A9A9A"
PREC_FC, PREC_EC = "#EFE9DA", "#B5AC96"
RULE_COL, TXT_GREY = "#BDBDBD", "#555555"
FS_MIN, FS_ID, FS_FORMULA, FS_HEAD, FS_PANEL, FS_TITLE = 5.0, 7.0, 6.0, 5.5, 8.0, 7.0
FS_TEXTNODE = 8.5                         # species are the message: large bold labels
LIGHT_EDGE = "#8FA6C8"                    # single light colour of all arrows (edge_color: light)
STRIP_T, STRIP_B = 0.03, 0.25           # bottom strip carries ID + formula
NODE_W, NODE_H = (0.58, 1.20), (0.56, 1.10)
GAP_X, GAP_Y, DUMMY_H, MARGIN, LEGEND_H = (0.32, 0.80), 0.10, 0.05, 0.03, 0.26


# ====================================================================== events
def aggregate(results):
    """gross[(a, b)] = number of elementary events moving heavy atoms of a into b."""
    gross = Counter()
    for r in results:
        for ev in r["events"]:
            if ev.get("exclude", False):            # restart artefact, not chemistry
                continue
            for ka, kb, _n in ev["tr"]:
                gross[(ka, kb)] += 1
    return gross


def main_times(results):
    """Median MD time of all events of each transformation (the time it mainly happens)."""
    ts = defaultdict(list)
    for r in results:
        for ev in r["events"]:
            if ev.get("exclude", False):
                continue
            for ka, kb, _n in ev["tr"]:
                ts[(ka, kb)].append(ck1(r["name"], ev["t"]))
    return {e: float(np.median(v)) for e, v in ts.items()}


def first_times(results):
    """first[(a, b)] = earliest MD time (ps) of an elementary event a -> b in these results.
    Taken per case and then minimised over cases, so the value is the first occurrence."""
    first = {}
    for r in results:
        for ev in r["events"]:
            if ev.get("exclude", False):
                continue
            t = ck1(r["name"], ev["t"])                   # v6.25: MD + kMC clock
            for ka, kb, _n in ev["tr"]:
                k = (ka, kb)
                if t < first.get(k, np.inf):
                    first[k] = t
    return first


# =================================================================== selection
def _select(gross, ncfg, prec):
    top_n = int(ncfg.get("top_n", 24))
    min_net = int(ncfg.get("min_net_events", 2))
    k_in = int(ncfg.get("keep_in", 2))
    k_out = int(ncfg.get("keep_out", 1))
    frac = float(ncfg.get("keep_strong_frac", 0.5))
    force = set(ncfg.get("force_keys") or ())
    net, net_all = {}, {}
    for (a, b), n in gross.items():
        if a == b:
            continue
        v = n - gross.get((b, a), 0)
        if v >= 1:
            net_all[(a, b)] = v
        if v >= min_net:
            net[(a, b)] = v
    info = {"n_net_edges": len(net), "n_recomb": 0, "n_cyclic": 0, "min_net": min_net, "k_in": k_in,
            "k_out": k_out, "frac": frac, "forced_low_edges": set()}
    if not net and not force:
        return [], {}, info
    flux = Counter()
    for (a, b), v in net.items():
        flux[a] += v
        flux[b] += v
    others = [k for k, _ in sorted(flux.items(), key=lambda t: (-t[1], str(t[0]))) if k not in prec][:top_n]
    keep_nodes = {k for k in flux if k in prec} | set(others)
    forced_edges = {}
    for f in sorted(force, key=str):
        for lst, kk in (([(v, e) for e, v in net_all.items() if e[1] == f and e[0] != f], k_in),
                        ([(v, e) for e, v in net_all.items() if e[0] == f and e[1] != f], k_out)):
            # partners already on the figure or requested first, then by strength (v6.17: a step between two
            # requested species, e.g. 51 -> 52, is kept; before, such steps were never forced)
            lst.sort(key=lambda t: (not (set(t[1]) - {f} <= (keep_nodes | force)), -t[0], str(t[1])))
            for v, e in lst[:max(1, kk)]:
                forced_edges[e] = v
    for e, v in forced_edges.items():
        keep_nodes.update(e)
        if e not in net:
            info["forced_low_edges"].add(e)
    net = {**net, **forced_edges}
    cand = {e: v for e, v in net.items() if e[0] in keep_nodes and e[1] in keep_nodes}
    recomb = [e for e in cand if e[1] in prec]          # precursor re-formed: not a forward step
    info["n_recomb"] = len(recomb)
    for e in recomb:
        del cand[e]
    if not cand:
        return [], {}, info
    if k_in > 0 or k_out > 0:
        vmax = max(cand.values())
        inn, out = defaultdict(list), defaultdict(list)
        for e, v in cand.items():
            out[e[0]].append((-v, str(e), e))
            inn[e[1]].append((-v, str(e), e))
        keep = {e for e, v in cand.items() if v >= frac * vmax} | (set(forced_edges) & set(cand))
        for d, k in ((inn, k_in), (out, k_out)):
            for lst in d.values():
                lst.sort()
                keep.update(t[2] for t in lst[:k])
        cand = {e: cand[e] for e in keep}
    fwd, back = _remove_cycles(cand)
    info["n_cyclic"] = len(back)
    roots = set(prec) | set(ncfg.get("_roots") or ())
    fwd = _close_ancestry(fwd, net_all, gross, roots, info, min_net)
    info["roots"] = roots
    drop = [o for o in info.get("orphans", []) if o not in force]
    if drop:                       # no route from the initial molecules without hidden species: not drawn
        fwd = {e: v for e, v in fwd.items() if e[0] not in drop and e[1] not in drop}
        info["dropped_untraceable"] = drop
        seen, nodes_ = _reachable(fwd, roots)
        info["orphans"] = sorted(nodes_ - seen, key=str)
    return sorted({x for e in fwd for x in e}, key=str), fwd, info


def _reachable(edges, prec):
    out = defaultdict(list)
    for a, b in edges:
        out[a].append(b)
    nodes = {x for e in edges for x in e}
    seen = {p for p in prec if p in nodes}
    stack = list(seen)
    while stack:
        a = stack.pop()
        for b in out[a]:
            if b not in seen:
                seen.add(b)
                stack.append(b)
    return seen, nodes


def _close_ancestry(fwd, net_all, gross, prec, info, min_net):
    """Every drawn species must trace back to the initial molecules: a species that cannot be reached
    from a precursor along the drawn edges gets the route from a precursor that maximises the
    smallest net count along the way (net > 0 edges; if none, edges with forward events at all).
    Added edges below min_net_events are dashed. Remaining orphans are reported in info."""
    from .fig_requested import _widest
    fwd = dict(fwd)
    added, rev_only = set(), set()
    pos_net = {e: v for e, v in net_all.items() if v > 0 and e[0] != e[1] and e[1] not in prec}
    pos_gross = {e: v for e, v in gross.items() if v > 0 and e[0] != e[1] and e[1] not in prec}
    orph = []
    for _ in range(30):
        seen, nodes = _reachable(fwd, prec)
        orph = sorted(nodes - seen, key=str)
        if not orph:
            break
        progress = False
        for o in orph:
            best = None
            for table in (pos_net, pos_gross):
                for p in sorted(prec, key=str):
                    path = _widest(table, p, o, set(prec))
                    if not path:
                        continue
                    es = list(zip(path[:-1], path[1:]))
                    cand = (min(table[e] for e in es), -len(es), es, table)
                    if best is None or cand[:2] > best[:2]:
                        best = cand
                if best:
                    break
            if best:
                for e in best[2]:
                    if e not in fwd and (e[1], e[0]) not in fwd:
                        fwd[e] = best[3][e]
                        added.add(e)
                        if best[3] is pos_gross:            # only reversible events: dashed
                            rev_only.add(e)
                        progress = True
        if not progress:
            break
        fwd, _back = _remove_cycles(fwd)
    seen, nodes = _reachable(fwd, prec)
    info["route_edges"] = {e for e in added if e in fwd}
    info["orphans"] = sorted(nodes - seen, key=str)
    info.setdefault("forced_low_edges", set()).update(e for e in info["route_edges"]
                                                      if fwd[e] < min_net or e in rev_only)
    return fwd


def _remove_cycles(edges):
    """Eades-Lin-Smyth feedback-arc heuristic -> (forward edges, removed edges)."""
    nodes = {x for e in edges for x in e}
    succ, pred = defaultdict(dict), defaultdict(dict)
    for (a, b), v in edges.items():
        succ[a][b] = v
        pred[b][a] = v
    rem, s1, s2 = set(nodes), [], []
    while rem:
        changed = True
        while changed:
            changed = False
            for n in sorted(rem, key=str):
                if n not in rem:
                    continue
                if not any(m in rem for m in succ[n]):
                    s2.append(n)
                    rem.discard(n)
                    changed = True
                elif not any(m in rem for m in pred[n]):
                    s1.append(n)
                    rem.discard(n)
                    changed = True
        if rem:
            n = max(sorted(rem, key=str), key=lambda n: sum(v for m, v in succ[n].items() if m in rem)
                    - sum(v for m, v in pred[n].items() if m in rem))
            s1.append(n)
            rem.discard(n)
    rank = {n: i for i, n in enumerate(s1 + s2[::-1])}
    return ({e: v for e, v in edges.items() if rank[e[0]] < rank[e[1]]},
            {e: v for e, v in edges.items() if rank[e[0]] > rank[e[1]]})


# ===================================================================== layout
def _layers(nodes, edges, prec):
    pred, succ = defaultdict(list), defaultdict(list)
    for a, b in edges:
        succ[a].append(b)
        pred[b].append(a)
    indeg = {n: len(pred[n]) for n in nodes}
    queue = sorted([n for n in nodes if indeg[n] == 0], key=str)
    topo = []
    while queue:
        n = queue.pop(0)
        topo.append(n)
        for m in sorted(succ[n], key=str):
            indeg[m] -= 1
            if indeg[m] == 0:
                queue.append(m)
    layer = {}
    for n in topo:
        layer[n] = 0 if (n in prec or not pred[n]) else max(layer[p] for p in pred[n]) + 1
    for n in reversed(topo):                       # pull non-precursor sources next to their targets
        if n not in prec and not pred[n] and succ[n]:
            layer[n] = max(0, min(layer[m] for m in succ[n]) - 1)
    return layer


def _crossings(layers, uedges, pos):
    lay = {i: li for li, L in enumerate(layers) for i in L}
    by = defaultdict(list)
    for a, b, _ in uedges:
        by[lay[a]].append((pos[a], pos[b]))
    c = 0
    for lst in by.values():
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                if (lst[i][0] - lst[j][0]) * (lst[i][1] - lst[j][1]) < 0:
                    c += 1
    return c


def _order_layers(layers, uedges, sweeps=24, restarts=16, seed=1, fixed=()):
    """Barycentre ordering; layers in `fixed` keep their given order (precursors, EC on top)."""
    up, down = defaultdict(list), defaultdict(list)
    for a, b, w in uedges:
        down[a].append((b, w))
        up[b].append((a, w))
    rng = random.Random(seed)
    best, bestc = None, None
    for r in range(restarts):
        cur = [list(L) for L in layers]
        if r > 0:
            for li, L in enumerate(cur):
                if li not in fixed:
                    rng.shuffle(L)
        pos = {i: k for L in cur for k, i in enumerate(L)}
        for s in range(sweeps):
            seq = range(1, len(cur)) if s % 2 == 0 else range(len(cur) - 2, -1, -1)
            nb = up if s % 2 == 0 else down
            for li in seq:
                if li in fixed:
                    continue

                def bary(i):
                    ns = nb[i]
                    return pos[i] if not ns else sum(pos[j] * w for j, w in ns) / sum(w for _, w in ns)
                cur[li].sort(key=lambda i: (bary(i), pos[i]))
                for k, i in enumerate(cur[li]):
                    pos[i] = k
        c = _crossings(cur, uedges, pos)
        if bestc is None or c < bestc:
            best, bestc = cur, c
        if bestc == 0:
            break
    return best, bestc


def _pava_noninc(d):
    blocks = []
    for v in -np.asarray(d, float):
        blocks.append([v, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            m2, c2 = blocks.pop()
            m1, c1 = blocks.pop()
            blocks.append([(m1 * c1 + m2 * c2) / (c1 + c2), c1 + c2])
    out = []
    for m, c in blocks:
        out += [m] * c
    return -np.array(out)


def _place_y(layers, uedges, height, gap, iters=60):
    """Least-squares vertical placement keeping column order and minimum spacing."""
    up, down = defaultdict(list), defaultdict(list)
    for a, b, w in uedges:
        down[a].append((b, w))
        up[b].append((a, w))
    y = {}
    for L in layers:
        t = (sum(height[i] for i in L) + gap * (len(L) - 1)) / 2.0
        for i in L:
            y[i] = t - height[i] / 2.0
            t -= height[i] + gap

    def relax(L, prim, sec, w2):
        d = []
        for i in L:
            num = den = 0.0
            for j, w in prim[i]:
                num, den = num + y[j] * w, den + w
            for j, w in sec[i]:
                num, den = num + y[j] * w * w2, den + w * w2
            d.append(num / den if den > 0 else y[i])
        c = np.cumsum([0.0] + [(height[L[k - 1]] + height[L[k]]) / 2.0 + gap for k in range(1, len(L))])
        u = _pava_noninc(np.asarray(d) + c)
        for k, i in enumerate(L):
            y[i] = float(u[k] - c[k])

    for it in range(iters):
        w2 = 0.35 if it < iters - 6 else 1.0
        for li in range(1, len(layers)):
            relax(layers[li], up, down, w2)
        for li in range(len(layers) - 2, -1, -1):
            relax(layers[li], down, up, w2)
    return y


STRIP_1 = 0.15                          # strip height when ID and formula share one line


def _label_est(sid, tex):
    """Approximate width (inch) of 'ID  formula' on one line."""
    vis = re.sub(r"\$[_^]\{([^}]*)\}\$", lambda m: "\x00" * len(m.group(1)), tex or "")
    small = vis.count("\x00")
    return 0.60 * FS_ID / 72 * len(sid) + 0.07 + 0.56 * FS_FORMULA / 72 * (len(vis) - small + 0.7 * small)


def _node_dims(dep):
    if dep.get("text_only"):
        vis = re.sub(r"[$_^{}]", "", dep["labels"][0] or "")
        up = max(1.0, dep.get("bl", BOND_IN) / BOND_IN)
        return float(np.clip((0.22 + 0.075 * len(vis)) * up, 0.50, 0.95 * up)), 0.46 * up
    if len(dep["xy"]) == 1 or not dep["bonds"]:
        return 0.58, 0.58
    _, w, h = mol_extent(dep, dep.get("bl", BOND_IN))
    up = max(1.0, dep.get("bl", BOND_IN) / BOND_IN)
    NODE_W_, NODE_H_ = (NODE_W[0], NODE_W[1] * up), (NODE_H[0], NODE_H[1] * up)
    w0 = w + 0.24
    lw = dep.get("label_w", 9.0) + 0.10
    if lw <= NODE_W_[1] and lw <= 1.35 * max(w0, NODE_W_[0]):
        dep["one_line"] = True
        return (float(np.clip(max(w0, lw), *NODE_W_)), float(np.clip(h + STRIP_T + STRIP_1 + 0.10, NODE_H_[0] - 0.12,
                                                                       NODE_H_[1])))
    dep["one_line"] = False
    return (float(np.clip(w0, *NODE_W_)), float(np.clip(h + STRIP_T + STRIP_B + 0.10, *NODE_H_)))


def _bez(p0, p1, p2, p3, t=0.5):
    p0, p1, p2, p3 = map(np.asarray, (p0, p1, p2, p3))
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


def _tint(col, f):
    return tuple(1 - (1 - np.array(mcolors.to_rgb(col))) * f)


def _dark(col, f=0.75):
    return tuple(np.array(mcolors.to_rgb(col)) * f)


def _compact_y(y, height, gap, max_gap):
    """Close empty horizontal bands: the least-squares placement has no anchor for the absolute height, so
    sub-networks that are not connected (e.g. the EC, FSI- and PF6- branches) drift apart and leave tall empty bands.
    Every band covered by no species (and no edge lane) that is taller than max_gap is shrunk to max_gap; the order
    inside every column is unchanged (v6.13)."""
    iv = sorted((y[i] - height[i] / 2.0, y[i] + height[i] / 2.0) for i in y)
    if not iv:
        return y
    merged = [list(iv[0])]
    for lo, hi in iv[1:]:
        if lo <= merged[-1][1] + gap:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    shifts = []                                     # (band top, amount every item above it moves down)
    for (lo0, hi0), (lo1, hi1) in zip(merged[:-1], merged[1:]):
        empty = lo1 - hi0
        if empty > max_gap:
            shifts.append((lo1, empty - max_gap))
    if not shifts:
        return y
    out = {}
    for i, v in y.items():
        out[i] = v - sum(a for edge, a in shifts if v - height[i] / 2.0 >= edge - 1e-9)
    return out


def _geometry(gross, reg, ncfg, top_n, dep, prec, restarts):
    nodes, edges, info = _select(gross, {**ncfg, "top_n": top_n}, prec)
    if not edges:
        return None
    layer = _layers(nodes, edges, prec)
    nL = max(layer.values()) + 1
    dims = {n: _node_dims(dep[n]) for n in nodes}
    items = {("n", n): {"key": n, "layer": layer[n], "h": dims[n][1]} for n in nodes}
    uedges, chains = [], {}
    wn = {e: float(v) ** 0.5 for e, v in edges.items()}
    for e in edges:
        a, b = e
        ids = [("n", a)]
        for L in range(layer[a] + 1, layer[b]):
            items[("d", e, L)] = {"key": None, "layer": L, "h": DUMMY_H}
            ids.append(("d", e, L))
        ids.append(("n", b))
        chains[e] = ids
        uedges += [(p, q, wn[e]) for p, q in zip(ids[:-1], ids[1:])]
    layers = [[] for _ in range(nL)]
    for i, it in items.items():
        layers[it["layer"]].append(i)

    porder = [str(x) for x in (ncfg.get("precursor_order") or ["P1", "P2", "P3"])]

    def sort_key(i):
        k = items[i]["key"]
        if k is None:
            return (9, 0, str(i))
        if items[i]["layer"] == 0 and reg.id(k) in porder:
            return (-1, porder.index(reg.id(k)), reg.id(k))
        m = re.search(r"(\d+)", reg.id(k))
        return (CLASS_ORDER.index(reg.cls(k)) if reg.cls(k) in CLASS_ORDER else 9,
                int(m.group(1)) if m else 0, reg.id(k))
    for L in layers:
        L.sort(key=sort_key)
    layers, ncross = _order_layers(layers, uedges, restarts=restarts, fixed=(0,))
    height = {i: it["h"] for i, it in items.items()}
    y = _place_y(layers, uedges, height, float(ncfg.get("gap_y_mm", 2.5)) * MM)
    if ncfg.get("compact_y", True):                  # v6.13: close the empty bands between drifting sub-networks
        y = _compact_y(y, height, float(ncfg.get("gap_y_mm", 2.5)) * MM,
                       float(ncfg.get("compact_gap_mm", 2.0 * float(ncfg.get("gap_y_mm", 2.5)))) * MM)
    colw = []
    for L in range(nL):
        ws = [dims[items[i]["key"]][0] for i in layers[L] if items[i]["key"] is not None]
        colw.append(max(ws) if ws else 0.22)
    top = max(y[i] + height[i] / 2 for i in y)
    bot = min(y[i] - height[i] / 2 for i in y)
    W_target = float(ncfg.get("width_mm", 177.8)) * MM
    gaps = _col_gaps(nL, ncfg, W_target - 2 * MARGIN - sum(colw))
    gx = float(np.mean(gaps)) if gaps else 0.0
    W = 2 * MARGIN + sum(colw) + sum(gaps)
    has_head = bool(ncfg.get("show_title", True) or ncfg.get("panel_label", "a"))
    head_h = (0.26 if ncfg.get("column_labels", False) else 0.08) + (0.22 if has_head else 0.0)
    if ncfg.get("legend", False):
        legend_h = LEGEND_H if W > 6.3 else 2 * LEGEND_H - 0.06
    else:
        legend_h = 0.36 if (ncfg.get("_colorbar", True) and ncfg.get("edge_color") == "time") else 0.06
    H = (top - bot) + legend_h + head_h
    return dict(nodes=nodes, edges=edges, info=info, items=items, chains=chains, layers=layers,
                y=y, dims=dims, colw=colw, gx=gx, gaps=gaps, nL=nL, W=W, H=H, top=top, bot=bot, head_h=head_h,
                legend_h=legend_h, ncross=ncross, W_target=W_target)


NETWORK_STYLE_DEFAULTS = {
    # structure drawings
    "structure_scale": 1.0,        # bond length of every drawing = 0.15 in x structure_scale (1.4 = 40 % larger)
    "min_structure_scale": 0.6,    # fit_page: the drawings may shrink down to this scale before top_n is reduced
    "fit_page": True,              # True: shrink drawings / drop species until width_mm x max_height_mm is met
    "node_min_w_mm": 18.7, "node_max_w_mm": 30.5,   # width of a species cell (drawing + label), mm
    "node_min_h_mm": 25.2, "node_max_h_mm": 30.9,   # height of a species cell, mm
    # "node_min_w_mm": 14.7, "node_max_w_mm": 30.5,   # width of a species cell (drawing + label), mm
    # "node_min_h_mm": 14.2, "node_max_h_mm": 27.9,   # height of a species cell, mm
    "atom_label_pt_min": 5.0, "atom_label_pt_max": 6.5,   # element labels inside the drawings, pt
    "id_pt": 7.0, "formula_pt": 6.0, "textnode_pt": 8.5,  # ID, formula, formula-only nodes (inorganic, gas), pt
    # spacing
    "col_gap_mode": "fixed",       # fixed: gaps below; auto: v6.8 behaviour (one gap filling width_mm)
    "col_gap_first_mm": 16.0,      # precursor column (P1 / P2 / P3) -> step 1
    "col_gap_mm": 9.0,             # gaps between the following columns
    "col_gap_last_mm": 5.0,        # gaps before the last col_gap_last_n columns
    "col_gap_last_n": 2,
    # arrows
    "edge_lw_min": 0.45, "edge_lw_max": 3.05,       # line width (pt) of the weakest / strongest net flux
}


def _apply_style(ncfg):
    """network.* drawing parameters of the YAML -> the module constants used by the layout and the drawing code
    (defaults reproduce v6.8). Called at the start of every network figure."""
    global NODE_W, NODE_H, FS_ID, FS_FORMULA, FS_TEXTNODE
    from . import depict as _dp
    o = {**NETWORK_STYLE_DEFAULTS, **{k: v for k, v in ncfg.items() if k in NETWORK_STYLE_DEFAULTS}}
    NODE_W = (float(o["node_min_w_mm"]) * MM, float(o["node_max_w_mm"]) * MM)
    NODE_H = (float(o["node_min_h_mm"]) * MM, float(o["node_max_h_mm"]) * MM)
    FS_ID, FS_FORMULA, FS_TEXTNODE = float(o["id_pt"]), float(o["formula_pt"]), float(o["textnode_pt"])
    _dp.FS_MIN, _dp.FS_MAX = float(o["atom_label_pt_min"]), float(o["atom_label_pt_max"])
    return o


def _col_gaps(nL, ncfg, free_in):
    """Horizontal gaps between the nL columns (inch). fixed: col_gap_first_mm after the precursor column,
    col_gap_last_mm before the last col_gap_last_n columns, col_gap_mm elsewhere. auto: one gap that fills the page
    width, clipped to 0.32-0.80 in (v6.8)."""
    n = max(nL - 1, 0)
    if n == 0:
        return []
    o = {**NETWORK_STYLE_DEFAULTS, **{k: v for k, v in ncfg.items() if k in NETWORK_STYLE_DEFAULTS}}
    if str(o["col_gap_mode"]) == "auto":
        return [float(np.clip(free_in / n, *GAP_X))] * n
    g = [float(o["col_gap_mm"])] * n
    for k in range(max(1, n - int(o["col_gap_last_n"])), n):
        g[k] = float(o["col_gap_last_mm"])
    g[0] = float(o["col_gap_first_mm"])
    return [x * MM for x in g]


def _time_cmap():
    """Earliest first occurrence = blue, latest = red (matplotlib coolwarm: blue -> grey -> red)."""
    return plt.get_cmap("coolwarm")


def _caption(tag, title, G):
    info = G["info"]
    st = info.get("stage_edges")
    colour = (f"Arrow colour gives the reaction stage, i.e. the quarter of the MD time axis "
              f"[0, {st[-1]:.0f} ps] (time windows of the ensemble figures) in which the reaction mainly occurs "
              f"(median time of its events): "
              f"1 = 0\u2013{st[1]:.0f} ps (blue) ... {len(st) - 1} = after {st[-2]:.0f} ps (red)."
              if info.get("ecol_mode") == "time" and st is not None else
              "Arrow colour encodes the class of the product.")
    return textwrap.fill(
        f"Reaction network of SEI formation ({title}). Each structure is a species defined by its "
        "covalent connectivity in the trajectory (all bonds drawn as single lines; charges, where shown, "
        "are those assigned in the species dictionary); species ID and formula below each structure, "
        "identical to all other figures and tables. Bond orders and charges of the drawings are "
        "inferred from connectivity, H positions and the dictionary charge (precursors: textbook "
        "structures); inorganic species and gases are given by formula. An arrow A\u2192B means that heavy atoms of A were found in B in an "
        "elementary event detected between consecutive analysed frames; the number is the net count "
        f"n(A\u2192B) \u2212 n(B\u2192A) (edges with net count \u2265 {info['min_net']}, except edges added for "
        "requested species), and the line width scales with log(1 + net count). " + colour + " Opaque arrows mark the main route into each species (its strongest "
        "incoming edge); thinner semi-transparent arrows show other net fluxes. Columns (left to right) give the length "
        f"of the longest reaction path from a precursor. Shown are {len(G['nodes'])} species and "
        f"{len(G['edges'])} of {info['n_net_edges']} net edges (per species the {info['k_in']} strongest "
        f"incoming and {info['k_out']} strongest outgoing edges, plus every edge \u2265 {info['frac']:.0%} "
        f"of the maximum); {info['n_recomb'] + info['n_cyclic']} edges that regenerate a precursor or "
        f"close a cycle are not drawn. Complete edge list: source_data/network_edges.csv (scope {tag}).",
        width=110)


# ===================================================================== figure
def figure_network(tag, title, results, reg, cfg, out, _forced=None, _canvas=None):
    """Draw one network figure; returns the species keys drawn.

    With network.forced_layout = 'separate' (default) the requested species (force_ids) are drawn
    in their own figure Fig3b_network_requested_<tag> (each with its strongest inputs and outputs),
    so the main network Fig3_network_<tag> shows the net-flux backbone and fits the page.
    `_forced` is internal: it carries the requested keys of one Fig3b page."""
    ncfg = dict(cfg.get("network", {}) or {})
    _sty = _apply_style(ncfg)
    ncfg.setdefault("structure_scale", _sty["structure_scale"])
    ncfg.setdefault("min_structure_scale", _sty["min_structure_scale"])
    gross = aggregate(results)
    hide = {reg.key_of[x] for x in (ncfg.get("hide_ids") or []) if x in reg.key_of}
    if hide:                                              # network.hide_ids: never drawn
        gross = Counter({e: v for e, v in gross.items() if e[0] not in hide and e[1] not in hide})
    covr = ncfg.get("charge_overrides") or {}
    if _forced is not None:
        fk = _forced["keys"]
        gross = Counter({e: v for e, v in gross.items() if e[0] in fk or e[1] in fk})
    if not gross:
        print(f"[network] {tag}: no reaction events")
        return []
    top_n = int(ncfg.get("top_n", 24))
    min_n = int(ncfg.get("min_top_n", 8))
    max_h = float(ncfg.get("max_height_mm", 180)) * MM
    elab = str(ncfg.get("edge_labels", "backbone"))
    ecol_mode = str(ncfg.get("edge_color", "class"))
    nframe = str(ncfg.get("node_frame", "key"))
    panel = str(ncfg.get("panel_label", "a") or "")
    show_title = bool(ncfg.get("show_title", True))
    prec = {k for k in reg.sp if reg.cls(k) == "precursor"}
    # species present in the first frame of a trajectory: the initial molecules every other species
    # must descend from (precursors plus anything else in the starting structure)
    initial = set()
    for r in results:
        ck, C = r.get("count_keys") or [], r.get("counts")
        if C is not None and len(C):
            initial |= {k for k, c in zip(ck, C[0]) if c > 0}
    ncfg["_roots"] = prec | initial

    dep = {}
    tclasses = list(ncfg.get("text_only_classes", ["inorganic", "gas"]) or [])
    if ncfg.get("text_only_all"):                       # compact style: formulas only, precursors drawn
        tclasses = ["intermediate", "organic", "inorganic", "gas"]
    sscale = float(ncfg.get("structure_scale", 1.0))
    for n in {x for e in gross for x in e}:
        try:
            dep[n] = display_depiction(reg, n, ncfg.get("display_smiles"), tclasses, label_tex(reg, n, covr))
            dep[n]["label_w"] = _label_est(reg.id(n), label_tex(reg, n, covr))
            dep[n]["bl"] = BOND_IN * sscale
        except Exception as exc:
            print(f"[network] structure of {reg.id(n)} not drawn: {exc}")
            dep[n] = {"xy": np.zeros((1, 2)), "labels": ["?"], "bonds": []}

    # ---- requested species: resolve IDs against what was really mined in THIS scope
    force_keys, forced_rows = set(), []
    in_net = {x for e in gross for x in e}
    layout = str(ncfg.get("forced_layout", "separate"))
    want = [str(x).strip() for x in (ncfg.get("force_ids") or [])]
    want += [str(x).strip() for x in (ncfg.get("route_targets") or [])]
    if _forced is None and int(ncfg.get("top_products", 0) or 0) > 0:
        tp = top_products(results, reg, int(ncfg["top_products"]), hide, gross)
        _write_products(tag, tp, reg, out)
        want += [reg.id(k) for k, _f, _n in tp]
    hidden_ids = {str(x) for x in (ncfg.get("hide_ids") or [])}
    want = [x for x in dict.fromkeys(want) if x not in hidden_ids]
    for fid in ([] if _forced is not None else want):
        k, note = reg.key_of.get(fid), ""
        if k is None and fid in reg.dict_alias:
            k = reg.dict_alias[fid]
            note = f"same graph+formula as {reg.id(k)} in the dictionary; drawn as {reg.id(k)}"
        if k is None:
            if fid in reg.dict_rows:
                forced_rows.append([fid, reg.dict_rows[fid].get("Chemical_Formula", ""), "not_mined",
                                    "in the dictionary, but not found in the mined trajectories: not drawn"])
            else:
                forced_rows.append([fid, "", "id_unknown",
                                    "neither in the dictionary nor assigned to a mined species: not drawn"])
        elif k not in in_net:
            forced_rows.append([fid, reg.formula(k), "mined_no_events",
                                "found in the trajectories but in no transformation event of this scope: not drawn"])
        else:
            force_keys.add(k)
            if note:
                forced_rows.append([fid, reg.formula(k), "alias", note])
    if _forced is not None:
        force_keys = set(_forced["keys"])
        keep = int(_forced["keep"])
        ncfg_l = {**ncfg, "panel_label": "b" if panel else "", "show_title": show_title,
                  "force_keys": force_keys, "keep_in": keep, "keep_out": keep}
        used = 0
        G = _geometry(gross, reg, ncfg_l, used, dep, prec, restarts=8)
        if G is None:
            return []
        if (G["H"] > max_h or G["W"] > G["W_target"] * 1.01) and not _forced.get("force_draw"):
            return None                                   # caller reduces keep or splits the page
        if _forced.get("probe"):
            return G
    else:
        main_force = set() if (layout in ("separate", "combined") and force_keys) else force_keys
        ncfg_l = {**ncfg, "panel_label": panel, "show_title": show_title, "force_keys": main_force}
        if _canvas is not None:
            ncfg_l.update(_canvas.get("ncfg", {}))
        G, used = None, (_canvas or {}).get("top_n", top_n)
        while True:
            G = _geometry(gross, reg, ncfg_l, used, dep, prec, restarts=8)
            if G is None:
                print(f"[network] {tag}: no edge passes the thresholds")
                break
            too_big = (G["H"] > max_h or G["W"] > G["W_target"] * 1.01) and bool(ncfg.get("fit_page", True))
            if too_big and used <= min_n and _canvas is None \
                    and (G["W"] > G["W_target"] * 1.01 or G["H"] > max_h) \
                    and sscale > float(ncfg.get("min_structure_scale", 0.6)) + 1e-6:
                sscale = round(sscale - 0.05, 2)               # v6.18: page width or height; finer steps
                for d_ in dep.values():
                    d_["bl"] = BOND_IN * sscale
                continue
            if not too_big or used <= min_n or _canvas is not None:
                break
            used -= 2
        if _canvas is not None and _canvas.get("probe"):
            return {"G": G, "top_n": used}
        if sscale != float(ncfg.get("structure_scale", 1.0)) and _canvas is None:
            print(f"[network] {tag}: structures drawn at {sscale:.0%} to fit the page width")
        if used != top_n and _canvas is None:
            print(f"[network] {tag}: top_n reduced {top_n} -> {used} to fit "
                  f"{G['W_target'] / MM if G else 183:.0f} x {max_h / MM:.0f} mm")
        if not (ncfg.get("styles") or []) and _canvas is None and not ncfg.get("stem_suffix"):
            for f in os.listdir(out):                      # outputs of styles no longer requested
                if f.startswith(f"Fig3_network_{tag}_style_"):
                    os.remove(os.path.join(out, f))
        if layout not in ("combined", "separate") and _canvas is None:
            stale = re.compile(rf"^Fig3(b_network_requested|_network)_{re.escape(tag)}_p\d+(_caption|_notes)?\.\w+$"
                               rf"|^Fig3b_network_requested_{re.escape(tag)}(_caption|_notes)?\.\w+$")
            for f in os.listdir(out):                      # pages of earlier panel-b layouts
                if stale.match(f):
                    os.remove(os.path.join(out, f))
        if layout == "combined" and force_keys and _canvas is None:
            _requested_edges(tag, gross, reg, force_keys, results, out)
            return _combined(tag, title, results, reg, cfg, out, force_keys, used, forced_rows)
        if layout == "separate" and force_keys and _canvas is None:
            _requested_edges(tag, gross, reg, force_keys, results, out)
            drawn_forced = _forced_pages(tag, title, results, reg, cfg, out, force_keys,
                                         int(ncfg.get("forced_keep", 3)))
            for k in sorted(force_keys, key=lambda k: reg.id(k)):
                ok = k in drawn_forced
                forced_rows.append([reg.id(k), reg.formula(k), "drawn" if ok else "mined_not_drawn",
                                    f"Fig3b_network_requested_{tag}{drawn_forced[k]}" if ok else
                                    "only cyclic or precursor-regenerating net edges: not drawn"])
            _write_forced(tag, forced_rows, out)
            force_keys = set()
        if G is None:
            return []
    G = _geometry(gross, reg, ncfg_l, used, dep, prec, restarts=int(ncfg.get("layout_restarts", 24)))
    if G is None:
        return []
    nodes, edges, items, dims = G["nodes"], G["edges"], G["items"], G["dims"]
    if _forced is None and _canvas is None and not ncfg.get("stem_suffix"):
        LAST_DRAWN[tag] = (list(nodes), dict(edges), dict(G["info"]))
        LAST_GEOM[tag] = (G, dict(ncfg), sscale)
        miss_ = sorted((reg.id(k) for k in force_keys if k not in set(nodes)), key=str)
        if miss_:
            print(f"[network] {tag}: requested species NOT drawn: {', '.join(miss_)} "
                  f"(status in source_data/network_forced_{tag}.csv)")
    chains, colw, gx, nL = G["chains"], G["colw"], G["gx"], G["nL"]
    W, H, y, LH = G["W"], G["H"], G["y"], G["legend_h"]
    yshift = LH - G["bot"]
    gaps_ = G.get("gaps") or [gx] * max(nL - 1, 0)
    colx = [MARGIN + sum(colw[:L]) + sum(gaps_[:L]) for L in range(nL)]

    def xl(i):
        it = items[i]
        return colx[it["layer"]] + (0.0 if it["key"] is None else (colw[it["layer"]] - dims[it["key"]][0]) / 2)

    def xr(i):
        it = items[i]
        return colx[it["layer"]] + colw[it["layer"]] - (0.0 if it["key"] is None
                                                        else (colw[it["layer"]] - dims[it["key"]][0]) / 2)
    cy = {i: y[i] + yshift for i in y}

    t_first = (main_times(results) if str(ncfg.get("stage_time", "median")) == "median"
               else first_times(results))
    st_edges = cfg.get("_stage_edges")
    if st_edges is None:
        tend = [max((f["t_end"] for f in r.get("files", [])), default=0.0) for r in results]
        st_edges = np.linspace(0.0, max(tend) if tend and max(tend) > 0 else 1.0,
                               int((cfg.get("windows") or {}).get("n_windows", 4)) + 1)
    st_edges = np.asarray(st_edges, float)
    n_st = len(st_edges) - 1
    st_map = mcolors.LinearSegmentedColormap.from_list(
        "stages", ["#2B4C9B", "#3FA7C9", "#E5A33A", "#C23B2B"])       # blue, cyan, amber, red
    st_cols = [st_map(x) for x in np.linspace(0.0, 1.0, n_st)]

    def stage_of(e):
        t = t_first.get(e)
        if t is None:
            return n_st
        return int(np.clip(np.searchsorted(st_edges[1:-1], t, side="right") + 1, 1, n_st))

    def ecol(e):
        if ecol_mode == "light":
            return LIGHT_EDGE
        if ecol_mode == "mono":
            return MAIN_GREY
        if ecol_mode == "time":
            return st_cols[stage_of(e) - 1]
        return COLORS["class"].get(reg.cls(e[1]), SIDE_GREY)

    t_vals = [t_first[e] for e in edges if e in t_first]
    t_lo, t_hi = (min(t_vals), max(t_vals)) if t_vals else (0.0, 1.0)
    if t_hi <= t_lo:
        t_hi = t_lo + 1.0

    def _time_norm(e):
        return float(np.clip((t_first.get(e, t_lo) - t_lo) / (t_hi - t_lo), 0.0, 1.0))

    set_style(cfg.get("dpi", 600))
    if _canvas is not None:
        fig = _canvas["fig"]
        ax = fig.add_axes(_canvas["rect"])
    else:
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    if panel or show_title:
        x0 = MARGIN
        plab = ncfg_l.get("panel_label", panel)
        if plab:
            ax.text(x0, H - 0.08, plab, ha="left", va="center", fontsize=FS_PANEL, fontweight="bold")
            x0 += 0.16
        if show_title:
            head = (f"Requested species: inputs and outputs \u2013 {glab(title)}" if _forced is not None
                    else f"Reaction network \u2013 {glab(title)}")
            ax.text(x0, H - 0.08, head, ha="left", va="center", fontsize=FS_TITLE)
        ax.plot([MARGIN, W - MARGIN], [H - 0.19, H - 0.19], color=RULE_COL, lw=0.4, solid_capstyle="butt")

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
                off = 0.0 if m == 1 else (0.5 * (m - 1) - k) * min(float(ncfg.get("port_gap_in", 0.10)), float(ncfg.get("port_frac", 0.60)) * hh / (m - 1))
                store[(n, e)] = cy[n] + off

    inn = defaultdict(list)
    for e, v in edges.items():
        inn[e[1]].append((-v, str(e), e))
    main = {sorted(lst)[0][2] for lst in inn.values()}
    vmax = max(edges.values())
    hl = 0.050

    light = ecol_mode == "light"

    def lw_of(v):
        if light:                                         # width carries the event count
            lo_, hi_ = float(ncfg.get("edge_lw_min", 0.45)), float(ncfg.get("edge_lw_max", 3.05))
            return lo_ + (hi_ - lo_) * np.log1p(v) / np.log1p(vmax)
        return 0.40 + 0.95 * np.log1p(v) / np.log1p(vmax)

    for e in sorted(edges, key=lambda e: (e in main, edges[e])):
        ids, is_main, base = chains[e], e in main, ecol(e)
        if light:
            col = mcolors.to_rgba(base, float(ncfg.get("edge_alpha", 0.45)))
            lw = lw_of(edges[e])
        else:
            a_main, a_side = ncfg.get("stage_alpha", (1.0, 0.50))
            col = mcolors.to_rgba(base, a_main if is_main else a_side)
            lw = lw_of(edges[e]) * (1.0 if is_main else 0.80)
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
        z = 1.5 if is_main else 1.2
        ax.add_patch(PathPatch(Path(verts, codes), fc="none", ec=col, lw=lw, capstyle="butt", zorder=z,
                               linestyle=(0, (3, 1.5)) if e in G["info"]["forced_low_edges"] else "-"))
        tx, ty = xl(ids[-1]), port_in[(ids[-1], e)]
        hw = 0.016 + 0.0050 * lw
        ax.add_patch(Polygon([(tx - hl, ty - hw), (tx, ty), (tx - hl, ty + hw)], closed=True, fc=col,
                             ec="none", zorder=z + 0.1))
        if elab == "all" or (elab == "backbone" and is_main):
            mid = _bez(*verts[-4:])
            ax.text(mid[0], mid[1], str(edges[e]), ha="center", va="center", fontsize=FS_MIN - (0.5 if light else 0),
                    color="#8A8A8A" if light else _dark(base, 0.8), zorder=2.5,
                    path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])

    outdeg = Counter(e[0] for e in edges)
    for n in nodes:
        i = ("n", n)
        nw, nh = dims[n]
        x0, yc = xl(i), cy[i]
        cls = reg.cls(n)
        terminal = cls != "precursor" and outdeg[n] == 0
        framed = nframe != "none" and (nframe == "all" or (nframe == "key" and (cls == "precursor" or terminal))
                                       or n in force_keys)
        if framed:
            if cls == "precursor":
                fc, ec = PREC_FC, PREC_EC
            else:
                b_ = COLORS["class"].get(cls, SIDE_GREY)
                fc, ec = (_tint(b_, 0.14), _tint(b_, 0.60)) if (terminal or nframe == "all") else ("white", _tint(b_, 0.75))
            ax.add_patch(FancyBboxPatch((x0, yc - nh / 2), nw, nh, boxstyle="round,pad=0,rounding_size=0.05",
                                        fc=fc, ec=ec, lw=0.5, zorder=3,
                                        linestyle=(0, (2.5, 1.5)) if n in force_keys else "-"))
        idcol = _dark(COLORS["class"].get(cls, "#333333"), 0.65)
        if dep[n].get("text_only"):                     # formula as the node, ID underneath
            ax.text(x0 + nw / 2, yc + 0.07, dep[n]["labels"][0], ha="center", va="center",
                    fontsize=FS_TEXTNODE * max(1.0, sscale) ** 0.7, fontweight="bold", color="#111111", zorder=5)
            ax.text(x0 + nw / 2, yc - nh / 2 + 0.05, reg.id(n), ha="center", va="bottom", fontsize=FS_ID,
                    fontweight="bold", color=idcol, zorder=5)
            continue
        if dep[n].get("one_line"):
            wid = 0.60 * FS_ID / 72 * len(reg.id(n))
            xs = x0 + nw / 2 - dep[n]["label_w"] / 2
            ax.text(xs, yc - nh / 2 + 0.035, reg.id(n), ha="left", va="bottom", fontsize=FS_ID,
                    fontweight="bold", color=idcol, zorder=5)
            ax.text(xs + wid + 0.07, yc - nh / 2 + 0.035, label_tex(reg, n, covr), ha="left", va="bottom",
                    fontsize=FS_FORMULA, color=TXT_GREY, zorder=5)
            draw_mol(ax, dep[n], x0 + nw / 2, yc + (STRIP_1 - STRIP_T) / 2, nw - 0.08, nh - STRIP_T - STRIP_1)
            continue
        ax.text(x0 + nw / 2, yc - nh / 2 + 0.115, reg.id(n), ha="center", va="bottom", fontsize=FS_ID,
                fontweight="bold", color=idcol, zorder=5)
        ax.text(x0 + nw / 2, yc - nh / 2 + 0.02, label_tex(reg, n, covr), ha="center", va="bottom",
                fontsize=FS_FORMULA, color=TXT_GREY, zorder=5)
        if len(dep[n]["xy"]) == 1:
            draw_mol(ax, dep[n], x0 + nw / 2, yc + 0.08, nw, nh - STRIP_B)
        else:
            draw_mol(ax, dep[n], x0 + nw / 2, yc + (STRIP_B - STRIP_T) / 2, nw - 0.08, nh - STRIP_T - STRIP_B)

    if ncfg_l.get("column_labels", False):
        has_prec = any(items[i]["key"] in prec for i in items if items[i]["layer"] == 0)
        for L in range(nL):
            lab = ("Precursors" if has_prec else "Step 0") if L == 0 else f"Step {L}"
            ax.text(colx[L] + colw[L] / 2, H - G["head_h"] + 0.10, lab, ha="center", va="center",
                    fontsize=FS_HEAD, color=TXT_GREY)

    if ncfg_l.get("legend", False):
        handles = [Line2D([], [], color="#6B6B6B", lw=1.4, label="Main route"),
                   Line2D([], [], color=mcolors.to_rgba("#6B6B6B", 0.45), lw=0.8, label="Other net flux")]
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 0.0), ncol=len(handles),
                  fontsize=FS_HEAD, frameon=False, handletextpad=0.4, columnspacing=1.3, handlelength=1.6,
                  borderaxespad=0.0)

    if ecol_mode == "time" and edges and ncfg_l.get("_colorbar", True):
        cw = min(1.9, 0.45 * W)
        cax = ax.inset_axes([(W - MARGIN - cw) / W, 0.07 / H, cw / W, 0.07 / H])
        cmap = mcolors.ListedColormap(st_cols)
        norm = mcolors.BoundaryNorm(np.arange(0.5, n_st + 1.0), n_st)
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
        cb.set_ticks(range(1, n_st + 1))
        cb.set_ticklabels([str(i) for i in range(1, n_st + 1)])
        cb.set_label("Reaction stage (main occurrence)" if str(ncfg.get("stage_time", "median")) == "median"
                     else "Reaction stage (first occurrence)", fontsize=FS_HEAD, labelpad=1.5)
        cb.ax.tick_params(labelsize=FS_HEAD, length=0, pad=1.5)
        cb.outline.set_linewidth(0.4)

    low = G["info"]["forced_low_edges"]
    if _forced is None and layout != "separate":
        for k in sorted(force_keys, key=lambda k: reg.id(k)):
            if k in nodes:
                nb = [e for e in edges if k in e]
                forced_rows.append([reg.id(k), reg.formula(k), "drawn",
                                    f"{len(nb)} edge(s)" + (" (incl. edges below min_net_events, dashed)"
                                                             if any(e in low for e in nb) else "")])
            else:
                forced_rows.append([reg.id(k), reg.formula(k), "mined_not_drawn",
                                    "only cyclic or precursor-regenerating net edges: not drawn"])
    stem = (f"Fig3b_network_requested_{tag}{_forced['suffix']}" if _forced is not None
            else f"Fig3_network_{tag}{ncfg.get('stem_suffix', '')}")
    G["info"]["ecol_mode"] = ecol_mode
    G["info"]["stage_edges"] = st_edges if ecol_mode == "time" else None
    _write_drawn(tag + (_forced["suffix"] + "_requested" if _forced is not None else ""), nodes, edges, items,
                 prec, reg, G["info"], out)
    cap = _caption(tag, title, G)
    if _canvas is not None:
        _canvas.setdefault("captions", []).append(cap)
        _canvas.setdefault("drawn", set()).update(nodes)
        return list(nodes)
    if _forced is not None:
        cap = ("Requested species (network.force_ids) with their strongest net inputs and outputs "
               f"(up to {_forced['keep']} each; dashed: below min_net_events). " + cap)
    save_figure(fig, out, stem, [cap])
    with open(os.path.join(out, f"{stem}_caption.txt"), "w", encoding="utf-8") as fh:
        fh.write(cap + "\n")
    if _forced is None and layout != "separate" and ncfg.get("force_ids"):
        _write_forced(tag, forced_rows, out)
    msg = (f"[network] {tag}: {len(nodes)} species, {len(edges)} edges, {nL} columns, "
           f"{G['ncross']} crossings, {W / MM:.0f} x {H / MM:.0f} mm")
    if _forced is not None:
        msg = msg.replace(f"[network] {tag}:", f"[network] {tag} requested{_forced['suffix']}:")
    if H > max_h + 1e-6:
        msg += f" (taller than {max_h / MM:.0f} mm even with top_n={used})"
    if W > G["W_target"] + 1e-6:
        msg += f" (wider than {G['W_target'] / MM:.0f} mm: lower top_n or keep_in)"
    print(msg)
    return nodes


def _write_forced(tag, forced_rows, out):
    os.makedirs(os.path.join(out, "source_data"), exist_ok=True)
    with open(os.path.join(out, "source_data", f"network_forced_{tag}.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "formula", "status", "note"])
        w.writerows(forced_rows)
    for r in forced_rows:
        if r[2] not in ("not_mined", "id_unknown"):          # global status is printed by report
            print(f"[network] {tag}: requested {r[0]:>6} {r[2]:<16} {r[3]}")


def _forced_pages(tag, title, results, reg, cfg, out, keys, keep0):
    """Draw Fig3b pages. Each page must fit the page size: first fewer partners per species
    (keep0 -> 1), then fewer species per page. Returns {key: page suffix ('' for one page)}."""
    keys = sorted(keys, key=lambda k: reg.id(k))
    pages, todo = [], [keys]
    while todo:
        chunk = todo.pop(0)
        for keep in range(max(1, keep0), 0, -1):
            res = figure_network(tag, title, results, reg, cfg, out,
                                 _forced={"keys": set(chunk), "keep": keep, "suffix": "", "probe": True})
            if res is not None:
                pages.append((chunk, keep))
                break
        else:
            if len(chunk) > 1:
                h = len(chunk) // 2
                todo[:0] = [chunk[:h], chunk[h:]]
            else:
                pages.append((chunk, 1))                     # one species that does not fit: draw anyway
    stale = re.compile(rf"^Fig3b_network_requested_{re.escape(tag)}(_p\d+)?(_caption|_notes)?\.\w+$")
    for f in os.listdir(out):                              # pages of an earlier run of this scope
        if stale.match(f):
            os.remove(os.path.join(out, f))
    drawn = {}
    for i, (chunk, keep) in enumerate(pages, 1):
        suffix = f"_p{i}" if len(pages) > 1 else ""
        res = figure_network(tag, title, results, reg, cfg, out,
                             _forced={"keys": set(chunk), "keep": keep, "suffix": suffix, "force_draw": True})
        for k in (res or []):
            if k in chunk:
                drawn[k] = suffix
    return drawn


def _requested_edges(tag, gross, reg, keys, results, out):
    """source_data/network_requested_edges_<tag>.csv: every transformation into or out of a requested
    species in this scope, with gross counts both ways, net flux and first MD time."""
    first = first_times(results)
    rows = []
    for k in sorted(keys, key=lambda k: reg.id(k)):
        for (a, b), n in sorted(gross.items(), key=lambda t: -t[1]):
            if a == b or k not in (a, b):
                continue
            other = b if a == k else a
            rows.append([reg.id(k), "out" if a == k else "in", reg.id(other), reg.formula(other), n,
                         gross.get((b, a), 0), n - gross.get((b, a), 0), first.get((a, b), np.nan)])
    os.makedirs(os.path.join(out, "source_data"), exist_ok=True)
    with open(os.path.join(out, "source_data", f"network_requested_edges_{tag}.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["requested_id", "direction", "partner_id", "partner_formula", "gross_events",
                    "gross_reverse_events", "net_events", "first_t_ps"])
        w.writerows(rows)


def _combined(tag, title, results, reg, cfg, out, force_keys, used, forced_rows):
    """One figure Fig3_network_<tag>: panel a = net-flux backbone, panel b = requested species with
    their strongest inputs and outputs. Requested species that do not fit under panel a (page
    height network.combined_max_height_mm) continue on Fig3_network_<tag>_p2, _p3 ..."""
    ncfg = dict(cfg.get("network", {}) or {})
    keep0 = int(ncfg.get("forced_keep", 3))
    h_page = float(ncfg.get("combined_max_height_mm", 240)) * MM
    h_one = float(ncfg.get("max_height_mm", 180)) * MM
    mp = figure_network(tag, title, results, reg, cfg, out,
                        _canvas={"probe": True, "top_n": used, "ncfg": {"_colorbar": False}})
    if not mp or mp.get("G") is None:
        return []
    Gm = mp["G"]

    def probe(chunk, keep):
        return figure_network(tag, title, results, reg, cfg, out,
                              _forced={"keys": set(chunk), "keep": keep, "suffix": "", "probe": True,
                                       "force_draw": True})

    def fits(G, limit):
        return G is not None and G["H"] <= limit and G["W"] <= G["W_target"] * 1.01

    keys = sorted(force_keys, key=lambda k: reg.id(k))
    pages, cur, cur_keep, limit = [], [], keep0, h_page - Gm["H"]
    for k in keys:
        placed = False
        for keep in range(min(cur_keep, keep0) if cur else keep0, 0, -1):
            G = probe(cur + [k], keep)
            if fits(G, limit):
                cur, cur_keep, placed = cur + [k], keep, True
                break
        if placed:
            continue
        if cur or not pages and limit < h_one:          # close this page; start a full-height page
            pages.append((cur, cur_keep))
            cur, limit = [], h_one
            for keep in range(keep0, 0, -1):
                G = probe([k], keep)
                if fits(G, limit):
                    cur, cur_keep = [k], keep
                    break
            else:
                cur, cur_keep = [k], 1
        else:
            cur, cur_keep = [k], 1                         # does not fit even alone: draw anyway
    if cur:
        pages.append((cur, cur_keep))

    stale = re.compile(rf"^Fig3b?_network_(requested_)?{re.escape(tag)}(_p\d+)?(_caption|_notes)?\.\w+$")
    for f in os.listdir(out):
        if stale.match(f):
            os.remove(os.path.join(out, f))
    drawn, page_of = set(), {}
    for pi, (chunk, keep) in enumerate(pages, 1):
        Gb = probe(chunk, keep) if chunk else None
        first = pi == 1
        Wa, Ha = (Gm["W"], Gm["H"]) if first else (0.0, 0.0)
        Wb, Hb = (Gb["W"], Gb["H"]) if Gb is not None else (0.0, 0.0)
        Wt, Ht = max(Wa, Wb), Ha + Hb
        if Ht <= 0:
            continue
        set_style(cfg.get("dpi", 600))
        fig = plt.figure(figsize=(Wt, Ht))
        canvas = {"fig": fig}
        if first:
            canvas.update(rect=[0, Hb / Ht, Wa / Wt, Ha / Ht], top_n=used,
                          ncfg={"_colorbar": Gb is None})
            drawn |= set(figure_network(tag, title, results, reg, cfg, out, _canvas=canvas) or [])
        if Gb is not None:
            canvas_b = {"fig": fig, "rect": [0, 0, Wb / Wt, Hb / Ht]}
            got = figure_network(tag, title, results, reg, cfg, out, _canvas=canvas_b,
                                 _forced={"keys": set(chunk), "keep": keep, "suffix": "", "force_draw": True})
            for k in (got or []):
                if k in chunk:
                    page_of[k] = pi
            canvas.setdefault("captions", []).extend(canvas_b.get("captions", []))
        stem = f"Fig3_network_{tag}" + ("" if first else f"_p{pi}")
        caps = canvas.get("captions", [])
        cap = ((("a, " if first else "") + caps[0]) if caps else "")
        if Gb is not None and len(caps) > (1 if first else 0):
            cap += ("\n\nb, " if first else "b (continued), ") + \
                f"requested species (network.force_ids) with up to {keep} strongest net inputs and outputs each."
        save_figure(fig, out, stem, [cap])
        with open(os.path.join(out, f"{stem}_caption.txt"), "w", encoding="utf-8") as fh:
            fh.write(cap + "\n")
        print(f"[network] {tag}: {stem} {Wt / MM:.0f} x {Ht / MM:.0f} mm"
              + (f" (panel b: {', '.join(reg.id(k) for k in chunk)})" if chunk else ""))
    for k in keys:
        if k in page_of:
            forced_rows.append([reg.id(k), reg.formula(k), "drawn",
                                f"Fig3_network_{tag}" + ("" if page_of[k] == 1 else f"_p{page_of[k]}") + ", panel b"])
        else:
            forced_rows.append([reg.id(k), reg.formula(k), "mined_not_drawn",
                                "only cyclic or precursor-regenerating net edges: not drawn"])
    _write_forced(tag, forced_rows, out)
    return sorted(drawn | set(page_of))


def _write_drawn(tag, nodes, edges, items, prec, reg, info, out):
    """source_data/network_drawn_<tag>.csv: every drawn species, its column, drawn in/out edges and
    whether it can be reached from a precursor along drawn edges (must be True for all)."""
    roots = set(prec) | set(info.get("roots") or ())
    seen, _ = _reachable(edges, roots)
    layer = {it["key"]: it["layer"] for it in items.values() if it.get("key") is not None}
    route = info.get("route_edges", set())
    rows = []
    for n in sorted(nodes, key=lambda k: (layer.get(k, 0), reg.id(k))):
        ins = [e for e in edges if e[1] == n]
        rows.append([reg.id(n), reg.formula(n), reg.cls(n), layer.get(n, ""), len(ins),
                     sum(1 for e in edges if e[0] == n), n in roots or n in seen, n in roots and n not in prec,
                     sum(1 for e in ins if e in route)])
    os.makedirs(os.path.join(out, "source_data"), exist_ok=True)
    with open(os.path.join(out, "source_data", f"network_drawn_{tag}.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "formula", "class", "column", "n_in", "n_out", "reachable_from_initial_species",
                    "initial_non_precursor", "n_in_edges_added_as_route"])
        w.writerows(rows)
    bad = [r[0] for r in rows if not r[6]]
    if bad:
        print(f"[network] {tag}: {len(bad)} drawn species without a route from a precursor: {', '.join(bad)}")


def top_products(results, reg, n, hide=(), gross=None):
    """The n main final products: species not present at the start, ranked by the copies left in the
    last frame summed over cases (ties: net accumulation over all events). Returns [(key, final, cases)]."""
    final, cases, initial = Counter(), Counter(), set()
    for r in results:
        ck, C = r.get("count_keys") or [], r.get("counts")
        if C is None or not len(C):
            continue
        initial |= {k for k, c in zip(ck, C[0]) if c > 0}
        for k, c in zip(ck, C[-1]):
            if c > 0:
                final[k] += int(c)
                cases[k] += 1
    acc = Counter()
    for (a, b), v in (gross or {}).items():
        if a != b:
            acc[b] += v
            acc[a] -= v
    cand = [k for k in final if k not in initial and k not in hide and reg.cls(k) != "precursor"]
    cand.sort(key=lambda k: (-final[k], -acc[k], reg.id(k)))
    return [(k, final[k], cases[k]) for k in cand[:n]]


def _write_products(tag, tp, reg, out):
    os.makedirs(os.path.join(out, "source_data"), exist_ok=True)
    with open(os.path.join(out, "source_data", f"network_top_products_{tag}.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "id", "formula", "class", "copies_in_last_frame_summed_over_cases", "n_cases"])
        for i, (k, f, c) in enumerate(tp, 1):
            w.writerow([i, reg.id(k), reg.formula(k), reg.cls(k), f, c])
