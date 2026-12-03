"""Route atlas (design E): for every target product the route from an initial molecule that carries the most
net forward events at its weakest step (same definition as requested_species_routes.csv and the network
ancestry closure), written as the sequence of COMPLETE elementary reactions: for every step A -> B of the route
the most frequent reaction equation that transfers atoms from A to B (e.g. A + C -> B + D), with its count and
the number of cases. Species on the route are bold; co-reactants and co-products are shown normally.

Targets = network.route_targets + network.force_ids + the network.top_products main final products
(hidden IDs left out). Every arrow carries the net forward event count of that step; long routes wrap.
Output: figures/Fig3_network_all_style_routes[_pN] and source_data/network_routes_all.csv.
"""
from __future__ import annotations

import csv
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

from .depict import BOND_IN, display_depiction, draw_mol, label_tex
from .fig_network import top_products
from .fig_requested import _net_forward, _widest
from .style import COLORS, MM, save_figure, set_style

NODE_W, NODE_H, ARROW_W, ROW_H = 0.70, 0.60, 0.42, 0.70     # inch
LIGHT = "#8FA6C8"


def _route(net, roots, k):
    best = None
    for p in sorted(roots, key=str):
        path = _widest(net, p, k, set(roots))
        if not path:
            continue
        es = list(zip(path[:-1], path[1:]))
        cand = (min(net[e] for e in es), -len(es), path)
        if best is None or cand[:2] > best[:2]:
            best = cand
    return best


def _step_reactions(results, reg, hide=()):
    """{(a, b): [(R ids, P ids, count, n_cases), ...]} most frequent first, from events not flagged as reversal."""
    from collections import Counter, defaultdict
    cnt, cases = defaultdict(Counter), defaultdict(lambda: defaultdict(set))
    for r in results:
        for ev in r["events"]:
            if ev.get("exclude", False) or ev.get("reversal", False):
                continue
            sig = (tuple(sorted(ev["R"], key=reg.id)), tuple(sorted(ev["P"], key=reg.id)))
            for ka, kb, _n in ev["tr"]:
                if ka != kb:
                    cnt[(ka, kb)][sig] += 1
                    cases[(ka, kb)][sig].add(r["name"])
    return {e: [(R, P, n, len(cases[e][(R, P)])) for (R, P), n in c.most_common()] for e, c in cnt.items()}


def _draw_species(ax, reg, n, ncfg, x, yc, emph, covr, tclasses):
    if ncfg.get("routes_uniform", True):                    # v6.16: route species and co-reactants drawn alike
        emph = True
    lab = label_tex(reg, n, covr)
    dep = display_depiction(reg, n, ncfg.get("display_smiles"), tclasses, lab)
    idcol = tuple(np.array(plt.matplotlib.colors.to_rgb(COLORS["class"].get(reg.cls(n), "#555"))) * 0.65)
    if dep.get("text_only"):
        ax.text(x + NODE_W / 2, yc + 0.07, lab, fontsize=8.0 if emph else 6.8, fontweight="bold" if emph else "normal",
                ha="center", va="center", color="#111111" if emph else "#444444")
    else:
        dep["bl"] = BOND_IN * (0.75 if emph else 0.62)
        draw_mol(ax, dep, x + NODE_W / 2, yc + 0.09, NODE_W - 0.04, NODE_H - 0.20)
    ax.text(x + NODE_W / 2, yc - NODE_H / 2 + 0.02, reg.id(n), fontsize=6.8 if emph else 5.6,
            fontweight="bold" if emph else "normal", color=idcol if emph else "#777777", ha="center", va="bottom")


def figure_routes(results, reg, cfg, out, tag="all", stem=None):
    ncfg = cfg.get("network") or {}
    covr = ncfg.get("charge_overrides") or {}
    tclasses = ncfg.get("text_only_classes", ["inorganic", "gas"]) or []
    hide = {reg.key_of[x] for x in (ncfg.get("hide_ids") or []) if x in reg.key_of}
    net = {e: v for e, v in _net_forward(results).items() if e[0] not in hide and e[1] not in hide}
    roots = {k for k in reg.sp if reg.cls(k) == "precursor"}
    for r in results:
        ck, C = r.get("count_keys") or [], r.get("counts")
        if C is not None and len(C):
            roots |= {k for k, c in zip(ck, C[0]) if c > 0}
    ids = [str(x) for x in (ncfg.get("route_targets") or [])] + [str(x) for x in (ncfg.get("force_ids") or [])]
    targets = [reg.key_of[x] for x in dict.fromkeys(ids) if x in reg.key_of]
    targets += [k for k, _f, _n in top_products(results, reg, int(ncfg.get("top_products", 10) or 0), hide)]
    targets = [k for k in dict.fromkeys(targets) if k not in hide and k not in roots]
    steps_rx = _step_reactions(results, reg)
    blocks, table = [], []
    for k in targets:
        b = _route(net, roots, k)
        if b is None:
            table.append([reg.id(k), "", "", "", 0, 0])
            continue
        path = b[2]
        rx = []
        for a, c in zip(path[:-1], path[1:]):
            opts = steps_rx.get((a, c)) or []
            R, P, n, nc = opts[0] if opts else ((a,), (c,), net[(a, c)], 0)
            rx.append((a, c, R, P, n, nc, net[(a, c)]))
            table.append([reg.id(k), reg.id(a) + " -> " + reg.id(c),
                          " + ".join(reg.id(x) for x in R) + " -> " + " + ".join(reg.id(x) for x in P),
                          n, nc, net[(a, c)]])
        blocks.append((k, path, rx))
    os.makedirs(os.path.join(out, "source_data"), exist_ok=True)
    with open(os.path.join(out, "source_data", f"network_routes_{tag}.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["target", "route_step", "most_frequent_reaction", "events_of_this_reaction", "n_cases",
                    "net_forward_events_of_the_step"])
        w.writerows(table)
    if not blocks:
        print(f"[routes] {tag}: no route from the initial species to any target")
        return []
    W = float(ncfg.get("width_mm", 177.8)) * MM
    Hmax = float(ncfg.get("max_height_mm", 215)) * MM
    rows = []                                          # (block, step index or -1 for the title)
    for bi, (k, path, rx) in enumerate(blocks):
        rows.append((bi, -1))
        rows += [(bi, si) for si in range(len(rx))]
    pages, cur, h = [], [], 0.30
    for row in rows:
        dh = 0.26 if row[1] < 0 else ROW_H
        if cur and h + dh > Hmax:                     # v6.27: page break also inside a route (JACS height)
            pages.append(cur)
            cur, h = [], 0.30
        cur.append(row)
        h += dh
    if cur:
        pages.append(cur)
    stem = stem or f"Fig3_network_{tag}_style_routes"
    set_style(cfg.get("dpi", 600))
    for pi, page in enumerate(pages, 1):
        H = 0.30 + sum(0.26 if r[1] < 0 else ROW_H for r in page)
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W)
        ax.set_ylim(0, H)
        ax.axis("off")
        ax.text(0.04, H - 0.14, "Formation routes of the main products from the initial molecules: every step as its "
                "most frequent complete reaction (n: events of this reaction, cases)", fontsize=6.5, va="center")
        y = H - 0.30
        for bi, si in page:
            k, path, rx = blocks[bi]
            if si < 0:
                idcol = tuple(np.array(plt.matplotlib.colors.to_rgb(COLORS["class"].get(reg.cls(k), "#555"))) * 0.65)
                ax.plot([0.04, W - 0.04], [y - 0.02, y - 0.02], color="#E2E5EA", lw=0.6)
                ax.text(0.06, y - 0.13, f"{reg.id(k)}  ", fontsize=7.5, fontweight="bold", color=idcol, va="center")
                route_txt = " \u2192 ".join(reg.id(x) for x in path)       # no backslash inside an f-string (Python < 3.12)
                ax.text(0.06 + 0.075 * len(reg.id(k)) + 0.08, y - 0.13, label_tex(reg, k, covr) +
                        "   route: " + route_txt, fontsize=6, color="#444444",
                        va="center")
                y -= 0.26
                continue
            a, c, R, P, n, nc, netv = rx[si]
            yc = y - ROW_H / 2
            on_route = set(path)
            items = [("s", x) for x in R] + [("arrow", None)] + [("s", x) for x in P]
            widths = [NODE_W if t == "s" else ARROW_W for t, _ in items]
            plus = 0.14
            tot = sum(widths) + plus * (len(R) - 1 + len(P) - 1)
            scale = min(1.0, (W - 0.45) / tot)
            x = 0.40
            ax.text(0.10, yc + 0.05, f"{si + 1}", fontsize=7, color="#8A8A8A", ha="center", va="center")
            prev = None
            for (t, n_), wd in zip(items, widths):
                wd *= scale
                if t == "arrow":
                    ax.add_patch(FancyArrowPatch((x + 0.04, yc + 0.07), (x + wd - 0.04, yc + 0.07),
                                                 arrowstyle="-|>", mutation_scale=7, color=LIGHT, lw=1.3))
                    ax.text(x + wd / 2, yc + 0.15, f"n={n}" + (f", {nc} case{'s' if nc != 1 else ''}" if nc else ""),
                            fontsize=4.8, color="#8A8A8A", ha="center", va="bottom")
                    x += wd
                    prev = "arrow"
                    continue
                if prev == "s":
                    ax.text(x + plus * scale / 2, yc + 0.07, "+", fontsize=8, color="#666666", ha="center",
                            va="center")
                    x += plus * scale
                _draw_species(ax, reg, n_, ncfg, x, yc, n_ in on_route, covr, tclasses)
                x += wd
                prev = "s"
            y -= ROW_H
        s_ = stem + (f"_p{pi}" if len(pages) > 1 else "")
        save_figure(fig, out, s_, ["Route atlas: for every target product the route from an initial molecule whose "
                                   "weakest step has the most net forward events; each step is shown as its most "
                                   "frequent complete elementary reaction (reversal-flagged events excluded); bold = "
                                   "species on the route. Source data: source_data/network_routes_" + tag + ".csv."])
        plt.close(fig)
    print(f"[routes] {tag}: {len(blocks)} product route(s) as complete reactions on {len(pages)} page(s)")
    return [b[0] for b in blocks]
