"""All-species reaction network as a formation tree (Fig3U_<scope>_all_species_pN; network_union.all.style: tree).

For a supporting-information figure that must show every species without overlap:
  * main route   every species is attached to exactly one parent: the last step of its most probable formation route
                 from the initial molecules, i.e. the route whose weakest step carries the most net forward events
                 (widest path over the net-flux graph n(A->B) - n(B->A) > 0; reversal-flagged events and restart
                 artefacts excluded; same definition as the route atlas and requested_species_routes.csv);
  * layout       a tidy tree per initial molecule: columns = steps from the initial molecule, one row per species, a
                 parent centred on its children, so no two species overlap. Branches are packed into panels of at
                 most the page height; a branch taller than a panel is cut at its node, which is repeated (grey) at the
                 left of the panels where its sub-branches continue;
  * pages        v6.17: panels are placed side by side on pages of page_mm (default 183 x 247 mm, the A4 text area of
                 most journals); every page is one figure file Fig3U_<scope>_all_species_p1, _p2, ...;
  * links        main-route steps as solid elbow connectors (width = net events of the step, number = net events);
                 further strong formation steps (>= alt_frac x the main step, at most max_alt per species) as thin
                 dashed links between species of the same panel, so the figure remains a network;
  * nodes        ID (class colour) + formula; structures are in the species atlas FigS1b (same IDs).
No reaction time is drawn. Tables: figures/source_data/network_union_<scope>_all_tree_nodes.csv, _tree_links.csv and
network_union_<scope>_all_species_accounting.csv (why a species is or is not in the figure).
"""
from __future__ import annotations

import csv
import heapq
import math
import os
import re
from collections import Counter, defaultdict

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, PathPatch
from matplotlib.path import Path

from .depict import label_tex
from .style import COLORS, save_figure, set_style

MM = 1 / 25.4
DEFAULTS = {"min_net_events": 1, "page_mm": [177.8, 215], "row_mm": 5.0, "col_gap_mm": 8.0, "panel_gap_mm": 7.0,
            "id_pt": 7.5, "formula_pt": 6.5, "number_pt": 4.8, "edge_numbers": True, "alt_frac": 0.6, "max_alt": 1,
            "edge_color": "#5E7FA8", "alt_color": "#B0B0B0", "edge_lw_min": 0.6, "edge_lw_max": 2.8}
ROOT_ORDER = ("P1", "P2", "P3")
HEAD_IN, FOOT_IN = 0.34, 0.36


def _net_forward(results, hide):
    fwd = Counter()
    for r in results:
        for ev in r["events"]:
            if ev.get("exclude", False) or ev.get("reversal", False):
                continue
            for ka, kb, _n in ev["tr"]:
                if ka != kb and ka not in hide and kb not in hide:
                    fwd[(ka, kb)] += 1
    net = {}
    for (a, b), v in fwd.items():
        d = v - fwd.get((b, a), 0)
        if d > 0:
            net[(a, b)] = d
    return net, fwd


def _widest_tree(net, roots, min_net):
    """Multi-source widest-path tree: parent[b] = a for the route maximising the weakest step (ties: fewer steps)."""
    out = defaultdict(list)
    for (a, b), v in net.items():
        if v >= min_net and b not in roots:
            out[a].append((b, v))
    best = {r: (math.inf, 0) for r in roots}
    parent, root_of = {}, {r: r for r in roots}
    pq = [(-math.inf, 0, str(r), r) for r in roots]
    heapq.heapify(pq)
    while pq:
        nb, st, _s, a = heapq.heappop(pq)
        if (-nb, st) != best.get(a):
            continue
        for b, v in sorted(out.get(a, []), key=lambda t: str(t[0])):
            cand = (min(-nb, v), st + 1)
            old = best.get(b)
            if old is None or cand[0] > old[0] or (cand[0] == old[0] and cand[1] < old[1]):
                best[b] = cand
                parent[b] = a
                root_of[b] = root_of[a]
                heapq.heappush(pq, (-cand[0], cand[1], str(b), b))
    return parent, best, root_of


def _text_w(sid, tex, o):
    vis = re.sub(r"\$[_^]\{([^}]*)\}\$", lambda m: "\x00" * len(m.group(1)), tex or "")
    small = vis.count("\x00")
    return (0.58 * o["id_pt"] / 72 * len(sid) + 0.06
            + 0.56 * o["formula_pt"] / 72 * (len(vis) - small + 0.7 * small))


def draw_tree(tag, title, results, reg, cfg, out, ucfg, hide):
    o = {**DEFAULTS, **{k: v for k, v in (ucfg.get("all") or {}).items() if k in DEFAULTS}}
    covr = (cfg.get("network") or {}).get("charge_overrides") or {}
    prec = {k for k in reg.sp if reg.cls(k) == "precursor"}
    initial = set()
    for r in results:
        ck, C = r.get("count_keys") or [], r.get("counts")
        if C is not None and len(C):
            initial |= {k for k, c in zip(ck, C[0]) if c > 0}
    roots = {k for k in (prec | initial) if k not in hide}
    net, fwd = _net_forward(results, hide)
    min_net = int(o["min_net_events"])
    parent, best, root_of = _widest_tree(net, roots, min_net)
    if not parent:
        print(f"[tree] {tag}: no formation step")
        return None
    nodes = set(parent) | {r for r in roots if any(p == r for p in parent.values())}
    kids = defaultdict(list)
    for b, a in parent.items():
        kids[a].append(b)
    size = {}

    def sub(n):
        if n not in size:
            size[n] = 1 + sum(sub(c) for c in kids.get(n, []))
        return size[n]

    for a in kids:
        kids[a].sort(key=lambda c: (-net[(a, c)], -sub(c), str(reg.id(c))))
    oldid = getattr(reg, "old_ids", None) or {}
    order = sorted([r for r in nodes if r in roots],
                   key=lambda r: (ROOT_ORDER.index(oldid.get(r, reg.id(r))) if oldid.get(r, reg.id(r)) in ROOT_ORDER
                                  else 9, -sub(r), str(reg.id(r))))
    depth = {}

    def setd(n, d):
        depth[n] = d
        for c in kids.get(n, []):
            setd(c, d + 1)
    for r in order:
        setd(r, 0)
    lv = {}

    def leaves(n):
        if n not in lv:
            lv[n] = 1 if not kids.get(n) else sum(leaves(c) for c in kids[n])
        return lv[n]
    pw, ph = float(o["page_mm"][0]) * MM, float(o["page_mm"][1]) * MM
    row_in = float(o["row_mm"]) * MM
    max_rows = max(8, int((ph - HEAD_IN - FOOT_IN) / row_in))
    # ---- units: (anchor, node, stub)
    units = []

    def unitise(anchor, n):
        if leaves(n) <= max_rows or not kids.get(n):
            units.append((anchor, n, False))
        else:
            units.append((anchor, n, True))
            for c in kids[n]:
                unitise(n, c)
    for r in order:
        for c in kids.get(r, []):
            unitise(r, c)
    panels, cur, used = [], [], 0
    for u in units:
        nrow = 1 if u[2] else leaves(u[1])
        if cur and used + nrow > max_rows:
            panels.append(cur)
            cur, used = [], 0
        cur.append(u)
        used += nrow
    if cur:
        panels.append(cur)
    stubs = {u[1] for u in units if u[2]}
    lab = {n: (str(reg.id(n)), label_tex(reg, n, covr)) for n in nodes}
    tw = {n: _text_w(*lab[n], o) + (0.12 if n in stubs else 0.0) for n in nodes}
    # ---- panel-local geometry (x from 0, rows from 0)
    pg = []
    pos, panel_of, unit_anchor = {}, {}, {}
    for pi, pan in enumerate(panels):
        members = {}
        for anc, c, stub in pan:
            stack = [(c, 1)]
            while stack:
                m, d = stack.pop()
                members[m] = d
                unit_anchor[m] = anc if m == c else None
                if not stub:
                    stack += [(x, d + 1) for x in kids.get(m, [])]
        ancs = list(dict.fromkeys(anc for anc, _c, _s in pan))
        nd = max(members.values()) + 1
        colw = [max([tw[m] for m, d in members.items() if d == k] +
                    ([_text_w(*lab[a], o) for a in ancs] if k == 0 else [0.3])) for k in range(nd)]
        gap = float(o["col_gap_mm"]) * MM
        colx = [sum(colw[:k]) + k * gap for k in range(nd)]
        ylocal, nxt = {}, [0]

        def place(n, stub):
            ch = [] if stub else kids.get(n, [])
            if not ch:
                ylocal[n] = nxt[0]
                nxt[0] += 1
            else:
                for c in ch:
                    place(c, False)
                ylocal[n] = 0.5 * (ylocal[ch[0]] + ylocal[ch[-1]])
        anc_rows = defaultdict(list)
        for anc, c, stub in pan:
            place(c, stub)
            anc_rows[anc].append(ylocal[c])
        for m, d in members.items():
            pos[m] = (colx[d], ylocal[m])
            panel_of[m] = pi
        for anc in ancs:
            pos[(anc, pi)] = (colx[0], 0.5 * (min(anc_rows[anc]) + max(anc_rows[anc])))
        pg.append({"w": colx[-1] + colw[-1], "rows": nxt[0]})
    # ---- pages: panels side by side within the page width
    pages, cur_p, wsum = [], [], 0.0
    for pi, g in enumerate(pg):
        add = g["w"] + (float(o["panel_gap_mm"]) * MM if cur_p else 0.0)
        if cur_p and wsum + add > pw - 0.2:
            pages.append(cur_p)
            cur_p, wsum = [], 0.0
            add = g["w"]
        cur_p.append(pi)
        wsum += add
    if cur_p:
        pages.append(cur_p)
    page_of_panel, x0_panel = {}, {}
    for k, pl in enumerate(pages):
        x = 0.10
        for pi in pl:
            page_of_panel[pi], x0_panel[pi] = k, x
            x += pg[pi]["w"] + float(o["panel_gap_mm"]) * MM
    vmax = max(net[(parent[b], b)] for b in parent)
    lo_, hi_ = float(o["edge_lw_min"]), float(o["edge_lw_max"])

    def lw_of(v):
        return lo_ + (hi_ - lo_) * math.log1p(v) / math.log1p(vmax)
    stem0 = f"Fig3U_{tag}_all_species"
    if os.path.isdir(out):                               # earlier single-page or longer outputs
        for f in os.listdir(out):
            if re.match(rf"^{re.escape(stem0)}(_p\d+)?(_notes)?\.\w+$", f):
                os.remove(os.path.join(out, f))
    link_rows, stems = [], []
    set_style(cfg.get("dpi", 600))
    for k, pl in enumerate(pages):
        nrows = max(pg[pi]["rows"] for pi in pl)
        H = HEAD_IN + nrows * row_in + FOOT_IN
        W = pw
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W)
        ax.set_ylim(0, H)
        ax.axis("off")
        ax.text(0.10, H - 0.13, title + (f"  ({k + 1}/{len(pages)})" if len(pages) > 1 else ""), ha="left",
                va="center", fontsize=8, fontweight="bold")

        def XY(n):
            pi = n[1] if isinstance(n, tuple) else panel_of[n]
            x, row = pos[n]
            return x0_panel[pi] + x, H - HEAD_IN - (row + 0.5) * row_in

        def anchor(n, side):
            x, y = XY(n)
            w_ = _text_w(*lab[n[0]], o) if isinstance(n, tuple) else tw[n]
            return (x + w_ + 0.03 if side == "out" else x - 0.03, y)
        on_page = {n for n in pos if page_of_panel[(n[1] if isinstance(n, tuple) else panel_of[n])] == k}
        for b, a in sorted(parent.items(), key=lambda t: net[(t[1], t[0])]):
            if b not in on_page:
                continue
            src = (a, panel_of[b]) if unit_anchor.get(b) is not None else a
            (x0, y0), (x1, y1) = anchor(src, "out"), anchor(b, "in")
            xm = x0 + 0.45 * (x1 - x0)
            v = net[(a, b)]
            ax.add_patch(PathPatch(Path([(x0, y0), (xm, y0), (xm, y1), (x1 - 0.04, y1)],
                                        [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO]), fc="none",
                                   ec=o["edge_color"], lw=lw_of(v), capstyle="butt", joinstyle="round", zorder=1.5))
            ax.add_patch(FancyArrowPatch((x1 - 0.07, y1), (x1, y1), arrowstyle="-|>", mutation_scale=4 + lw_of(v),
                                         color=o["edge_color"], lw=0, zorder=1.6))
            if o["edge_numbers"]:
                ax.text(x1 - 0.08, y1 + 0.014, str(v), ha="right", va="bottom", fontsize=o["number_pt"],
                        color="#6F6F6F", zorder=3)
            tin = sum(w for (p, q), w in net.items() if q == b and w >= min_net)
            link_rows.append([reg.id(a), reg.id(b), "main route", v, fwd.get((a, b), 0), fwd.get((b, a), 0),
                              round(v / tin, 3) if tin else "", best[b][0], best[b][1], k + 1])
        alt_n = Counter()
        for (a, b), v in sorted(net.items(), key=lambda t: -t[1]):
            if b not in parent or b not in on_page or a == parent.get(b) or v < min_net or alt_n[b] >= int(o["max_alt"]):
                continue
            if v < float(o["alt_frac"]) * net[(parent[b], b)]:
                continue
            src = a if (a in pos and panel_of.get(a) == panel_of[b]) else (a, panel_of[b])
            if src not in pos or pos[src][0] >= pos[b][0]:
                continue
            (x0, y0), (x1, y1) = anchor(src, "out"), anchor(b, "in")
            ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), connectionstyle="arc3,rad=-0.12", arrowstyle="-|>",
                                         mutation_scale=4, color=o["alt_color"], lw=0.55, ls=(0, (2.5, 1.5)),
                                         zorder=1.2))
            alt_n[b] += 1
            link_rows.append([reg.id(a), reg.id(b), "further route", v, fwd.get((a, b), 0), fwd.get((b, a), 0), "",
                              "", "", k + 1])
        for n in on_page:
            kk = n[0] if isinstance(n, tuple) else n
            sid, tex = lab[kk]
            rep_ = isinstance(n, tuple) and kk not in roots
            col = "#9A9A9A" if rep_ else tuple(np.array(mcolors.to_rgb(COLORS["class"].get(reg.cls(kk), "#555"))) * 0.7)
            x, y = XY(n)
            ax.text(x, y, sid, ha="left", va="center", fontsize=o["id_pt"], fontweight="bold", color=col, zorder=4,
                    bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))
            ax.text(x + 0.58 * o["id_pt"] / 72 * len(sid) + 0.06, y, tex, ha="left", va="center",
                    fontsize=o["formula_pt"], color="#9A9A9A" if rep_ else "#333333", zorder=4,
                    bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))
            if not isinstance(n, tuple) and kk in stubs:
                ax.text(x + tw[kk] - 0.10, y, "\u2192", ha="left", va="center", fontsize=7, color="#9A9A9A", zorder=4)
        yl, xx = 0.17, 0.10

        def put(txt, x):
            ax.text(x, yl, txt, va="center", fontsize=5.6, color="#444444")
            return x + 0.036 * len(txt) + 0.18
        ax.plot([xx, xx + 0.28], [yl, yl], color=o["edge_color"], lw=1.6)
        xx = put("most probable formation step (number, width: net events)", xx + 0.32)
        ax.plot([xx, xx + 0.28], [yl, yl], color=o["alt_color"], lw=0.6, ls=(0, (2.5, 1.5)))
        xx = put(f"further step (\u2265 {float(o['alt_frac']):.0%} of the main one)", xx + 0.32)
        for c, name in (("precursor", "P"), ("intermediate", "R"), ("organic", "O"), ("inorganic", "I"), ("gas", "G")):
            ax.text(xx, yl, name, va="center", fontsize=6.2, fontweight="bold",
                    color=tuple(np.array(mcolors.to_rgb(COLORS["class"][c])) * 0.7))
            xx += 0.15
        put("ID colour = class; grey + \u2192: branch continued", xx + 0.02)
        stem = stem0 + (f"_p{k + 1}" if len(pages) > 1 else "")
        save_figure(fig, out, stem, [
            f"Formation tree of every species of the union of {len(results)} cases with a net forward flux of at least "
            f"{min_net} event(s), page {k + 1} of {len(pages)}: each species is attached to the last step of its most "
            "probable formation route from the initial molecules (route whose weakest step has the most net forward "
            "events; events undone within the flicker window and restart artefacts excluded). Columns: steps from the "
            "initial molecule; a branch taller than a panel continues in further panels, its node repeated in grey at "
            "their left. Solid: main-route steps (number and width: net events); dashed: further formation steps with "
            f">= {float(o['alt_frac']):.0%} of the main step's net events. Structures: species atlas FigS1b. Source "
            f"data: network_union_{tag}_all_tree_nodes.csv, _tree_links.csv, _all_species_accounting.csv."])
        stems.append(stem)
    sd = os.path.join(out, "source_data")
    os.makedirs(sd, exist_ok=True)
    with open(os.path.join(sd, f"network_union_{tag}_all_tree_nodes.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "formula", "class", "initial_molecule", "steps_from_it", "parent_id", "page", "panel",
                    "route_bottleneck_net_events", "branch_continued_in_other_panels"])
        for n in sorted(nodes, key=lambda k: (depth.get(k, 0), str(reg.id(k)))):
            pi = panel_of.get(n)
            w.writerow([reg.id(n), reg.formula(n), reg.cls(n), reg.id(root_of.get(n, n)), depth.get(n, 0),
                        reg.id(parent[n]) if n in parent else "", page_of_panel[pi] + 1 if pi is not None else "",
                        pi + 1 if pi is not None else "", best[n][0] if n in parent else "", n in stubs])
    with open(os.path.join(sd, f"network_union_{tag}_all_tree_links.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["src_id", "dst_id", "kind", "net_events", "forward_events", "backward_events",
                    "share_of_net_formation", "route_bottleneck", "route_steps", "page"])
        w.writerows(link_rows)
    _accounting(tag, nodes, results, reg, fwd, net, hide, min_net, out)
    print(f"[tree] {stem0}: {len(nodes)} species, {len(parent)} main-route steps, "
          f"{sum(1 for r in link_rows if r[2] == 'further route')} further steps, {len(panels)} panel(s) on "
          f"{len(pages)} page(s) of {pw / MM:.0f} x {ph / MM:.0f} mm: {', '.join(stems)}")
    return {"stem": stems[0], "n_nodes": len(nodes), "n_edges": len(link_rows), "W_mm": pw / MM, "H_mm": ph / MM,
            "pages": len(pages)}


def _accounting(tag, nodes, results, reg, fwd, net, hide, min_net, out):
    present = set()
    for r in results:
        ck, C = r.get("count_keys") or [], r.get("counts")
        if C is not None and len(C):
            present |= {k for k, m in zip(ck, np.asarray(C).max(0)) if m > 0}
    in_ev = {x for e in fwd for x in e}
    present |= set(nodes) | in_ev
    best = Counter()
    for (a, b), v in net.items():
        best[a] = max(best[a], v)
        best[b] = max(best[b], v)
    rows, cnt = [], Counter()
    for k in sorted(present, key=lambda k: str(reg.id(k))):
        if k in nodes:
            why = "drawn"
        elif k in hide:
            why = "hidden"
        elif k not in in_ev:
            why = "no transfer event"
        elif best[k] < min_net:
            why = f"net flux below {min_net}"
        else:
            why = "no net route from the initial molecules"
        cnt[why] += 1
        rows.append([reg.id(k), reg.formula(k), reg.cls(k), why, int(best[k])])
    sd = os.path.join(out, "source_data")
    with open(os.path.join(sd, f"network_union_{tag}_all_species_accounting.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "formula", "class", "status", "largest_net_flux_of_its_steps"])
        w.writerows(rows)
    print(f"[tree] {tag}: {len(present)} species in the union; " + ", ".join(f"{v} {k}" for k, v in cnt.most_common()))
