"""Five designs of the same all-case reaction network, for choosing the one that reads best.

Every design uses the same species selection as Fig3_network_all (top_n flux species, force_ids, route_targets,
top_products, hide_ids, ancestry closure: every drawn species traceable to the initial molecules), the same
labels (ID + formula, charge_overrides) and the same drawings; only the frame differs.

  A_layered   left-to-right layered flow with structures (= Fig3_network_all)
  B_lanes     time x chemistry matrix: rows = chemical family (precursor, radical intermediate, organic product,
              inorganic product, gas), columns = initial + reaction stages 1-4 (median time at which the species
              is formed); arrows between cells
  C_radial    precursors in the centre, products on rings by number of steps from the initial molecules
  D_sankey    flux ribbons: bar height = net events through a species, ribbon width = net events of a step
  E_routes    route atlas: one row per product, linear route from an initial molecule (fig_routes)
Outputs: figures/Fig3_design_<X>.{png,pdf}
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, PathPatch, Rectangle
from matplotlib.path import Path

from ..clock import ck1
from .depict import BOND_IN, display_depiction, draw_mol, label_tex
from .fig_network import _select, aggregate, top_products
from .style import COLORS, save_figure, set_style

MM = 1 / 25.4
EDGE = "#8FA6C8"
FAMILY = [("precursor", "Precursors"), ("intermediate", "Radical intermediates"), ("organic", "Organic products"),
          ("inorganic", "Inorganic products"), ("gas", "Gases")]


# --------------------------------------------------------------------------- shared selection and drawing
def selection(results, reg, cfg):
    ncfg = dict(cfg.get("network") or {})
    gross = aggregate(results)
    hide = {reg.key_of[x] for x in (ncfg.get("hide_ids") or []) if x in reg.key_of}
    gross = Counter({e: v for e, v in gross.items() if e[0] not in hide and e[1] not in hide})
    prec = {k for k in reg.sp if reg.cls(k) == "precursor"}
    initial = set()
    for r in results:
        ck, C = r.get("count_keys") or [], r.get("counts")
        if C is not None and len(C):
            initial |= {k for k, c in zip(ck, C[0]) if c > 0}
    want = [str(x) for x in (ncfg.get("force_ids") or [])] + [str(x) for x in (ncfg.get("route_targets") or [])]
    prods = top_products(results, reg, int(ncfg.get("top_products", 10) or 0), hide, gross)
    want += [reg.id(k) for k, _f, _n in prods]
    present = {x for e in gross for x in e}
    keys = {reg.key_of[x] for x in want if x in reg.key_of and reg.key_of[x] in present
            and x not in set(ncfg.get("hide_ids") or [])}
    nodes, edges, info = _select(gross, {**ncfg, "force_keys": keys, "_roots": prec | initial}, prec)
    ft = defaultdict(list)                                # when each species is formed (median event time)
    for r in results:
        for ev in r["events"]:
            if ev.get("exclude", False):
                continue
            for k in set(ev["P"]) - set(ev["R"]):
                ft[k].append(ck1(r["name"], ev["t"]))
    t_form = {k: float(np.median(v)) for k, v in ft.items()}
    return {"nodes": list(nodes), "edges": dict(edges), "prec": prec, "roots": prec | initial, "info": info,
            "products": {k for k, _f, _n in prods}, "forced": keys, "t_form": t_form, "ncfg": ncfg}


def _covr(ncfg):
    return ncfg.get("charge_overrides") or {}


def _idcol(reg, n):
    return tuple(np.array(mcolors.to_rgb(COLORS["class"].get(reg.cls(n), "#555555"))) * 0.65)


def icon(ax, reg, n, ncfg, cx, cy, w, h, emph=False, scale=1.0, backing=True, bg="white"):
    """Species icon: structure (or formula for inorganic species and gases) with ID + formula below."""
    covr = _covr(ncfg)
    if backing:
        _backing(ax, cx, cy, w, h, bg)
    lab = label_tex(reg, n, covr)
    dep = display_depiction(reg, n, ncfg.get("display_smiles"), ncfg.get("text_only_classes", ["inorganic", "gas"]), lab)
    fs_id = (7.0 if emph else 6.0) * scale
    if dep.get("text_only"):
        ax.text(cx, cy + 0.05 * scale, lab, ha="center", va="center", fontsize=(9.0 if emph else 7.5) * scale,
                fontweight="bold", color="#111111", zorder=5)
        ax.text(cx, cy - h / 2 + 0.02, reg.id(n), ha="center", va="bottom", fontsize=fs_id, fontweight="bold",
                color=_idcol(reg, n), zorder=5)
        return
    dep["bl"] = BOND_IN * 0.85 * scale
    draw_mol(ax, dep, cx, cy + 0.07 * scale, w - 0.04, h - 0.18 * scale)
    ax.text(cx, cy - h / 2 + 0.02, reg.id(n), ha="right", va="bottom", fontsize=fs_id, fontweight="bold",
            color=_idcol(reg, n), zorder=5)
    ax.text(cx + 0.03, cy - h / 2 + 0.02, lab, ha="left", va="bottom", fontsize=fs_id - 1.0, color="#555555", zorder=5)


def _backing(ax, cx, cy, w, h, fc="white"):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=fc, ec="none", zorder=3))


def _clip(p_from, c, w, h, pad=0.02):
    """Point on the border of the box (centre c, w x h) on the way from c towards p_from."""
    dx, dy = p_from[0] - c[0], p_from[1] - c[1]
    if dx == 0 and dy == 0:
        return c
    t = min((w / 2 + pad) / abs(dx) if dx else np.inf, (h / 2 + pad) / abs(dy) if dy else np.inf)
    return (c[0] + dx * t, c[1] + dy * t)


def _lw(v, vmax, lo=0.4, hi=2.6):
    return lo + (hi - lo) * math.log1p(v) / math.log1p(max(vmax, 1))


def _curve(ax, p0, p1, lw, bend=0.0, alpha=0.40, color=EDGE, arrow=True, z=1.2):
    (x0, y0), (x1, y1) = p0, p1
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    dx, dy = x1 - x0, y1 - y0
    cx, cy = mx - dy * bend, my + dx * bend
    path = Path([(x0, y0), (cx, cy), (x1, y1)], [Path.MOVETO, Path.CURVE3, Path.CURVE3])
    ax.add_patch(PathPatch(path, fc="none", ec=mcolors.to_rgba(color, alpha), lw=lw, zorder=z, capstyle="round"))
    if arrow:
        ax.add_patch(FancyArrowPatch(((cx + 3 * x1) / 4, (cy + 3 * y1) / 4), (x1, y1), arrowstyle="-|>",
                                     mutation_scale=4 + 1.5 * lw, color=mcolors.to_rgba(color, min(1, alpha + 0.2)),
                                     lw=0, zorder=z + 0.1))


def _stage(t, edges):
    if t is None or not np.isfinite(t):
        return len(edges) - 1
    return int(np.clip(np.searchsorted(edges[1:-1], t, side="right") + 1, 1, len(edges) - 1))


def _depth(nodes, edges, roots):
    """Steps from the initial molecules along drawn edges (BFS)."""
    out = defaultdict(list)
    for a, b in edges:
        out[a].append(b)
    d = {n: 0 for n in nodes if n in roots}
    frontier = list(d)
    while frontier:
        nxt = []
        for a in frontier:
            for b in out[a]:
                if b not in d:
                    d[b] = d[a] + 1
                    nxt.append(b)
        frontier = nxt
    m = max(d.values(), default=0)
    return {n: d.get(n, m + 1) for n in nodes}


def _layers_longest(nodes, edges):
    indeg = Counter(b for a, b in edges)
    lay = {n: 0 for n in nodes}
    order = [n for n in nodes if indeg[n] == 0]
    out = defaultdict(list)
    for a, b in edges:
        out[a].append(b)
    seen = 0
    while order and seen < 10 * len(nodes):
        a = order.pop()
        seen += 1
        for b in out[a]:
            lay[b] = max(lay[b], lay[a] + 1)
            indeg[b] -= 1
            if indeg[b] == 0:
                order.append(b)
    return lay


# --------------------------------------------------------------------------- B: time x chemistry lanes
def design_lanes(sel, reg, cfg, out, stem="Fig3_design_B_lanes"):
    nodes, edges, ncfg = sel["nodes"], sel["edges"], sel["ncfg"]
    st_edges = np.asarray(cfg.get("_stage_edges") or [0, 1, 2, 3, 4], float)
    ncol = len(st_edges)                                    # initial + stages
    fam_of = {k: i for i, (k, _) in enumerate(FAMILY)}
    cell = defaultdict(list)
    for n in nodes:
        r = fam_of.get(reg.cls(n), 2)
        c = 0 if (n in sel["roots"]) else _stage(sel["t_form"].get(n), st_edges)
        cell[(r, c)].append(n)
    W = float(ncfg.get("width_mm", 177.8)) * MM
    lab_w, top = 0.95, 0.42
    cw = (W - lab_w - 0.05) / ncol
    nw, nh = min(0.66, cw / 2 - 0.04), 0.62
    per = max(1, int(cw // (nw + 0.04)))
    rows_h = []
    for r in range(len(FAMILY)):
        m = max((math.ceil(len(cell[(r, c)]) / per) for c in range(ncol)), default=0)
        rows_h.append(max(0.35, m * (nh + 0.06) + 0.10) if m else 0.0)
    H = top + sum(rows_h) + 0.15
    set_style(cfg.get("dpi", 600))
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    pos, bgc = {}, {}
    y = H - top
    for r, (fam, flab) in enumerate(FAMILY):
        h = rows_h[r]
        if h == 0:
            continue
        rowbg = "#F6F7F9" if r % 2 == 0 else "white"
        ax.add_patch(Rectangle((0.02, y - h), W - 0.04, h, fc=rowbg, ec="none", zorder=0))
        ax.text(0.06, y - h / 2, flab, ha="left", va="center", fontsize=6.5, fontweight="bold", color="#444444")
        for c in range(ncol):
            members = sorted(cell[(r, c)], key=lambda k: reg.id(k))
            for i, n in enumerate(members):
                rr, cc = divmod(i, per)
                x = lab_w + c * cw + (cc + 0.5) * (cw / per)
                yy = y - 0.08 - (rr + 0.5) * (nh + 0.06)
                pos[n] = (x, yy)
                bgc[n] = rowbg
        y -= h
    for c in range(ncol):
        x = lab_w + c * cw
        txt = "initial" if c == 0 else f"stage {c}\n{st_edges[c - 1]:.0f}\u2013{st_edges[c]:.0f} ps"
        ax.text(x + cw / 2, H - 0.20, txt, ha="center", va="center", fontsize=6, color="#444444")
        if c:
            ax.plot([x, x], [0.1, H - top + 0.05], color="#E2E5EA", lw=0.6, zorder=0.5)
    vmax = max(edges.values(), default=1)
    for (a, b), v in sorted(edges.items(), key=lambda t: t[1]):
        if a in pos and b in pos:
            x0, x1 = pos[a][0], pos[b][0]
            bend = 0.30 if abs(x1 - x0) < 0.2 else 0.10
            _curve(ax, _clip(pos[b], pos[a], nw, nh), _clip(pos[a], pos[b], nw, nh), _lw(v, vmax), bend=bend,
                   alpha=0.35)
    for n, (x, yy) in pos.items():
        icon(ax, reg, n, ncfg, x, yy, nw, nh, emph=n in sel["products"] or n in sel["forced"], bg=bgc[n])
    save_figure(fig, out, stem, ["Design B: rows = chemical family, columns = reaction stage in which a species is "
                                 "formed (median time of its creating events); arrows: net events (width)."])
    plt.close(fig)
    return stem


# --------------------------------------------------------------------------- C: radial
def design_radial(sel, reg, cfg, out, stem="Fig3_design_C_radial"):
    nodes, edges, ncfg = sel["nodes"], sel["edges"], sel["ncfg"]
    dep = _depth(nodes, edges, sel["roots"])
    rings = defaultdict(list)
    for n in nodes:
        rings[dep[n]].append(n)
    W = float(ncfg.get("width_mm", 177.8)) * MM
    node_w, node_h = 0.62, 0.60
    radius = {}
    prev = None
    for d in sorted(rings):
        need = len(rings[d]) * (node_w + 0.12) / (2 * math.pi)
        r = 0.0 if (d == 0 and len(rings[d]) == 1) else max(need, 0.9 if d == 0 else 0.0)
        if prev is not None:
            r = max(r, prev + 1.0)
        radius[d] = r
        prev = r
    R = max(radius.values()) + 0.45
    S = W                                                 # v6.26: the page width is fixed (JACS <= 177.8 mm)
    k = (S / 2 - 0.45) / max(R - 0.45, 1e-6)              # spread (or compress) the rings over the page
    radius = {d: r * k for d, r in radius.items()}
    set_style(cfg.get("dpi", 600))
    fig = plt.figure(figsize=(S, S))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-S / 2, S / 2)
    ax.set_ylim(-S / 2, S / 2)
    ax.axis("off")
    ang = {}
    pre = sorted(rings[0], key=lambda k: reg.id(k))
    for i, n in enumerate(pre):
        ang[n] = math.pi / 2 + 2 * math.pi * i / max(1, len(pre))
    parents = defaultdict(list)
    for a, b in edges:
        parents[b].append(a)
    for d in sorted(rings):
        if d == 0:
            continue
        pref = {}
        for n in rings[d]:
            ps = [ang[p] for p in parents[n] if p in ang]
            pref[n] = math.atan2(np.mean(np.sin(ps)), np.mean(np.cos(ps))) if ps else 0.0
        order = sorted(rings[d], key=lambda k: pref[k])
        k = len(order)
        step = 2 * math.pi / max(k, 1)
        off = np.mean([((pref[n] - i * step + math.pi) % (2 * math.pi)) - math.pi for i, n in enumerate(order)])
        for i, n in enumerate(order):
            ang[n] = off + i * step
    pos = {n: (radius[dep[n]] * math.cos(ang[n]), radius[dep[n]] * math.sin(ang[n])) for n in nodes}
    for d in sorted(rings):
        if d:
            ax.add_patch(plt.Circle((0, 0), radius[d], fill=False, ec="#E6E8EC", lw=0.6, zorder=0))
            ax.text(0, radius[d] + 0.02, f"{d} step{'s' if d > 1 else ''}", ha="center", va="bottom", fontsize=5,
                    color="#AAAAAA", zorder=0.5)
    vmax = max(edges.values(), default=1)
    for (a, b), v in sorted(edges.items(), key=lambda t: t[1]):
        if a in pos and b in pos:
            _curve(ax, _clip(pos[b], pos[a], node_w, node_h), _clip(pos[a], pos[b], node_w, node_h),
                   _lw(v, vmax), bend=0.12, alpha=0.35)
    for n, (x, y) in pos.items():
        icon(ax, reg, n, ncfg, x, y, node_w, node_h, emph=n in sel["products"] or n in sel["forced"])
    save_figure(fig, out, stem, ["Design C: precursors in the centre; rings = number of steps from the initial "
                                 "molecules along drawn edges; arrows: net events (width)."])
    plt.close(fig)
    return stem


# --------------------------------------------------------------------------- D: Sankey
def design_sankey(sel, reg, cfg, out, stem="Fig3_design_D_sankey"):
    nodes, edges, ncfg = sel["nodes"], sel["edges"], sel["ncfg"]
    lay = _layers_longest(nodes, edges)
    ncol = max(lay.values(), default=0) + 1
    tin, tout = Counter(), Counter()
    for (a, b), v in edges.items():
        tout[a] += v
        tin[b] += v
    thr = {n: max(tin[n], tout[n], 1) for n in nodes}
    W = float(ncfg.get("width_mm", 177.8)) * MM
    H = float(ncfg.get("max_height_mm", 215)) * MM * 0.85
    gap, top, bot = 0.07, 0.25, 0.15
    cols = defaultdict(list)
    for n in nodes:
        cols[lay[n]].append(n)
    tot = max(sum(thr[n] for n in cols[c]) for c in cols)
    nmax = max(len(cols[c]) for c in cols)
    scale = (H - top - bot - gap * (nmax - 1)) / max(tot, 1)
    hmin = 0.05
    bar_w = 0.07
    xs = {c: 0.15 + c * (W - 1.45) / max(ncol - 1, 1) for c in range(ncol)}
    ypos = {}
    for c in range(ncol):                               # order by parents' position (barycentre)
        if c:
            cols[c].sort(key=lambda n: np.mean([ypos[a][0] for a, b in edges if b == n and a in ypos] or [0]),
                         reverse=True)
        else:
            cols[c].sort(key=lambda n: reg.id(n))
        y = H - top
        for n in cols[c]:
            h = max(hmin, thr[n] * scale)
            ypos[n] = (y - h / 2, h)
            y -= h + gap
    set_style(cfg.get("dpi", 600))
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    slot_out, slot_in = {}, {}
    for a in nodes:                                   # out-slots: targets from top to bottom
        acc = 0.0
        for (x_, b) in sorted([e for e in edges if e[0] == a and e[1] in ypos], key=lambda e: -ypos[e[1]][0]):
            w_ = edges[(x_, b)] * scale * (ypos[a][1] / max(thr[a] * scale, ypos[a][1]))
            slot_out[(a, b)] = (ypos[a][0] + ypos[a][1] / 2 - acc, w_)
            acc += w_
    for b in nodes:                                   # in-slots: sources from top to bottom
        acc = 0.0
        for (a, y_) in sorted([e for e in edges if e[1] == b and e[0] in ypos], key=lambda e: -ypos[e[0]][0]):
            w_ = edges[(a, y_)] * scale * (ypos[b][1] / max(thr[b] * scale, ypos[b][1]))
            slot_in[(a, b)] = (ypos[b][0] + ypos[b][1] / 2 - acc, w_)
            acc += w_
    for (a, b), v in sorted(edges.items(), key=lambda t: -t[1]):
        if (a, b) not in slot_out or (a, b) not in slot_in:
            continue
        a_top, wa = slot_out[(a, b)]
        b_top, wb = slot_in[(a, b)]
        x0, x1 = xs[lay[a]] + bar_w, xs[lay[b]]
        dx = (x1 - x0) / 2
        verts = [(x0, a_top), (x0 + dx, a_top), (x1 - dx, b_top), (x1, b_top), (x1, b_top - wb),
                 (x1 - dx, b_top - wb), (x0 + dx, a_top - wa), (x0, a_top - wa), (x0, a_top)]
        codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO, Path.CURVE4, Path.CURVE4,
                 Path.CURVE4, Path.CLOSEPOLY]
        col = COLORS["class"].get(reg.cls(a), "#999999")
        ax.add_patch(PathPatch(Path(verts, codes), fc=mcolors.to_rgba(col, 0.28), ec="none", zorder=1))
    covr = _covr(ncfg)
    for n, (y, h) in ypos.items():
        c = lay[n]
        col = COLORS["class"].get(reg.cls(n), "#999999")
        ax.add_patch(Rectangle((xs[c], y - h / 2), bar_w, h, fc=mcolors.to_rgba(col, 0.9), ec="none", zorder=2))
        x = xs[c] + bar_w + 0.04
        emph = n in sel["products"] or n in sel["forced"]
        fs = 7.0 if emph else 6.0
        ax.text(x, y, reg.id(n), ha="left", va="center", fontsize=fs, fontweight="bold", color=_idcol(reg, n),
                zorder=3, bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.3))
        ax.text(x + 0.60 * fs / 72 * len(reg.id(n)) + 0.06, y, label_tex(reg, n, covr), ha="left", va="center",
                fontsize=fs - 0.6, color="#333333", zorder=3, bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.3))
    save_figure(fig, out, stem, ["Design D (Sankey): bar height = net events through a species, ribbon width = net "
                                 "events of a step, ribbon colour = class of the source species."])
    plt.close(fig)
    return stem


def figure_designs(results, reg, cfg, out, which=("A", "B", "C", "D", "E")):
    """Write the requested designs; A (layered) and E (routes) reuse the existing figures."""
    from .fig_network import figure_network
    from .fig_routes import figure_routes
    done = []
    sel = selection(results, reg, cfg)
    if "A" in which:
        cA = {**cfg, "network": {**(cfg.get("network") or {}), "stem_suffix": "", "styles": []}}
        from .fig_network_design_a import figure_design_a          # v6.23: taller page, organic structures
        figure_design_a(results, reg, cfg, out)
        import glob
        import os
        import shutil
        for f in glob.glob(os.path.join(out, "Fig3_network_all__designA*")):
            shutil.move(f, f.replace("Fig3_network_all__designA", "Fig3_design_A_layered"))
        done.append("Fig3_design_A_layered")
    if "B" in which:
        done.append(design_lanes(sel, reg, cfg, out))
    if "C" in which:
        done.append(design_radial(sel, reg, cfg, out))
    if "D" in which:
        done.append(design_sankey(sel, reg, cfg, out))
    if "E" in which:
        figure_routes(results, reg, cfg, out, stem="Fig3_design_E_routes")
        done.append("Fig3_design_E_routes")
    print(f"[designs] {len(sel['nodes'])} species, {len(sel['edges'])} steps; written: {', '.join(done)}")
    return done
