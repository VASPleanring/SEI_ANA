"""Evolution of the requested species (network.force_ids): how much of each is present over MD time
in every electrolyte, which elementary transformations create and consume it, and how long it lives.

Everything comes from the per-case analysis (species counts per frame and the event list):
* abundance: number of copies per frame, averaged over the cases of a group on a common time grid
  (cases that have ended do not contribute; cases without the species contribute zeros);
* pathways: every event that creates (species among products, not reactants) or consumes it,
  written with dictionary IDs; events at restart jumps (kind 'round_jump') are left out; events
  flagged as reversal (A->B undone by B->A within events.flicker_window_ps) are counted separately,
  so reversible flicker cannot pose as a dominant route;
* lifetime: lengths of the uninterrupted runs of frames in which at least one copy is present.

Outputs: figures/Fig13_requested_species_evolution[_pN], source_data/requested_species_summary.csv,
requested_species_pathways.csv, requested_species_timeseries.csv, requested_species_lifetimes.csv.
"""
from __future__ import annotations

import csv
import os
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

import heapq

from ..clock import fwd, inv
from ..clock import ck, ck1
from .depict import mined_smiles
from .style import glab, group_color, ordered_groups, save_figure, set_style, style_axes

MM = 1 / 25.4
ROWS_PER_PAGE = 4
TOP_PATHS = 5


def _resolve(reg, fid):
    k = reg.key_of.get(fid)
    if k is not None:
        return k, "FOUND", ""
    if fid in (getattr(reg, "dict_alias", {}) or {}):
        k = reg.dict_alias[fid]
        return k, "ALIAS", f"shown as {reg.id(k)} (same heavy-atom graph and formula)"
    if fid in (getattr(reg, "dict_rows", {}) or {}):
        return None, "NOT_FOUND", "in the dictionary, not found in the trajectories"
    return None, "NOT_IN_DICTIONARY", "not in the species dictionary"


def _ids(keys, reg):
    return " + ".join(sorted(reg.id(k) for k in keys))


def _runs(mask):
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def _collect(results, reg, k):
    series, paths, life = [], {}, []
    for r in results:
        t = ck(r["name"], np.asarray(r["frames"].get("t", []), float))     # v6.25: MD + kMC clock
        keys = list(r.get("count_keys") or [])
        c = (np.asarray(r["counts"][:, keys.index(k)], float) if k in keys and len(t)
             else np.zeros(len(t)))
        series.append((r["group"], r["name"], t, c))
        if len(t) > 1:
            dt = float(np.median(np.diff(t)))
            for a, b in _runs(c > 0):
                life.append((r["group"], r["name"], float(t[a]), float(t[b]), b - a + 1, (b - a + 1) * dt))
        for ev in r["events"]:
            if ev.get("exclude", False):
                continue
            R, P = list(ev["R"]), list(ev["P"])
            if k in P and k not in R:
                d = "formation"
            elif k in R and k not in P:
                d = "consumption"
            else:
                continue
            key = (d, _ids(R, reg) + " \u2192 " + _ids(P, reg))
            e = paths.setdefault(key, {"n": 0, "n_rev": 0, "cases": set(), "t": [], "kind": Counter()})
            e["n"] += 1
            e["n_rev"] += int(bool(ev.get("reversal", False)))
            e["cases"].add(r["name"])
            e["t"].append(ck1(r["name"], ev["t"]))
            e["kind"][ev.get("kind", "md")] += 1
    return series, paths, life


def _net_forward(results):
    """Net count of forward events per transformation A->B over all cases: events flagged as
    reversal (undone within the flicker window) and events at restart jumps are left out."""
    fwd = Counter()
    for r in results:
        for ev in r["events"]:
            if ev.get("exclude", False) or ev.get("reversal", False):
                continue
            for ka, kb, _n in ev["tr"]:
                if ka != kb:
                    fwd[(ka, kb)] += 1
    net = {}
    for (a, b), v in fwd.items():
        d = v - fwd.get((b, a), 0)
        if d > 0:
            net[(a, b)] = d
    return net


def _widest(net, src, dst, avoid):
    """Path src -> dst maximising the smallest net count along the path (ties: fewer steps)."""
    out = {}
    for (a, b), v in net.items():
        out.setdefault(a, []).append((b, v))
    best = {src: (np.inf, 0)}
    prev = {}
    pq = [(-np.inf, 0, src)]
    while pq:
        nb, steps, a = heapq.heappop(pq)
        nb = -nb
        if a == dst:
            break
        if (nb, steps) != best.get(a):
            continue
        for b, v in out.get(a, []):
            if b in avoid and b != dst:
                continue
            cand = (min(nb, v), steps + 1)
            old = best.get(b)
            if old is None or cand[0] > old[0] or (cand[0] == old[0] and cand[1] < old[1]):
                best[b] = cand
                prev[b] = a
                heapq.heappush(pq, (-cand[0], cand[1], b))
    if dst not in prev:
        return None
    path = [dst]
    while path[-1] != src:
        path.append(prev[path[-1]])
    return path[::-1]


def _routes(results, reg, k):
    net = _net_forward(results)
    prec = sorted((x for x in reg.sp if reg.cls(x) == "precursor"), key=lambda x: reg.id(x))
    rows = []
    for p in prec:
        path = _widest(net, p, k, set(prec))
        if not path:
            continue
        steps = [net[(a, b)] for a, b in zip(path[:-1], path[1:])]
        txt = reg.id(path[0]) + "".join(f" \u2192({n}) {reg.id(b)}" for n, b in zip(steps, path[1:]))
        rows.append((reg.id(p), txt, int(min(steps)), len(steps)))
    rows.sort(key=lambda r: (-r[2], r[3]))
    return rows


def _group_mean(series, groups, n_bins=60):
    tmax = max((s[2][-1] for s in series if len(s[2])), default=0.0)
    if tmax <= 0:
        return None, {}
    edges = inv(np.linspace(0, fwd(tmax), n_bins + 1))  # v6.25: clock axis
    mid = 0.5 * (edges[1:] + edges[:-1])
    out = {}
    for g in groups:
        rows = []
        for gg, _, t, c in series:
            if gg != g or not len(t):
                continue
            idx = np.digitize(t, edges) - 1
            v = np.full(n_bins, np.nan)
            for b in range(n_bins):
                m = idx == b
                if m.any():
                    v[b] = c[m].mean()
            rows.append(v)
        if rows:
            A = np.vstack(rows)
            with np.errstate(all="ignore"):
                out[g] = (np.nanmean(A, 0), np.sum(np.isfinite(A), 0))
    return mid, out


def _bars(ax, items, color, title):
    style_axes(ax)
    ax.set_title(title, fontsize=6, loc="left", pad=2)
    if not items:
        ax.text(0.5, 0.5, "no event", ha="center", va="center", fontsize=5.5, color="#777777",
                transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
        return
    labels = [lab for lab, _ in items]
    n = np.array([e["n"] for _, e in items], float)
    rev = np.array([e["n_rev"] for _, e in items], float)
    y = np.arange(len(items))[::-1] + (max(len(items), TOP_PATHS) - len(items))
    ax.barh(y, n - rev, color=color, height=0.62, lw=0)
    ax.barh(y, rev, left=n - rev, color=color, alpha=0.30, height=0.62, lw=0)
    for yy, nn, e in zip(y, n, (e for _, e in items)):
        ax.text(nn, yy, f" {int(nn)}  ({len(e['cases'])} case{'s' if len(e['cases']) != 1 else ''})",
                va="center", ha="left", fontsize=4.8, color="#333333")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=4.8)
    ax.set_ylim(-0.6, max(len(items), TOP_PATHS) - 0.4)
    ax.set_xlim(0, n.max() * 1.55)
    ax.tick_params(axis="x", labelsize=5)
    ax.set_xlabel("events", fontsize=5.5, labelpad=1)


def figure_requested(results, reg, cfg, out):
    ids = [str(x).strip() for x in ((cfg.get("network") or {}).get("force_ids") or [])]
    if not ids:
        return []
    src = os.path.join(out, "source_data")
    os.makedirs(src, exist_ok=True)
    groups = ordered_groups(sorted({r["group"] for r in results}), cfg.get("group_order") or [])
    summ, prow, trow, lrow, panels, rrow = [], [], [], [], [], []
    for fid in ids:
        k, status, note = _resolve(reg, fid)
        if k is None:
            summ.append([fid, "", status, note] + [""] * 16)
            panels.append((fid, None, status, note, None, None, None, []))
            continue
        series, paths, life = _collect(results, reg, k)
        routes = _routes(results, reg, k)
        rrow += [[fid, p, txt, b, n] for p, txt, b, n in routes]
        present = [s for s in series if (s[3] > 0).any()]
        first = min((float(s[2][np.argmax(s[3] > 0)]) for s in present), default=np.nan)
        tot_t = sum(float(s[2][-1] - s[2][0]) for s in series if len(s[2]) > 1)
        dur = np.array([x[5] for x in life], float)
        frac = float(dur.sum() / tot_t) if tot_t > 0 else np.nan
        final = sum(int(s[3][-1]) for s in series if len(s[3]))
        form = sorted(((lab, e) for (d, lab), e in paths.items() if d == "formation"), key=lambda t: -t[1]["n"])
        cons = sorted(((lab, e) for (d, lab), e in paths.items() if d == "consumption"), key=lambda t: -t[1]["n"])
        n_f = sum(e["n"] for _, e in form)
        n_c = sum(e["n"] for _, e in cons)
        n_rev = sum(e["n_rev"] for e in paths.values())

        def top_fwd(lst):
            fwd = [(lab, e) for lab, e in lst if e["n"] - e["n_rev"] > 0]
            fwd.sort(key=lambda t: -(t[1]["n"] - t[1]["n_rev"]))
            return f"{fwd[0][0]} ({fwd[0][1]['n'] - fwd[0][1]['n_rev']})" if fwd else ""
        summ.append([fid, reg.formula(k), status, note, len(present), len(life),
                     round(float(np.median(dur)), 3) if len(dur) else "", round(float(dur.max()), 3) if len(dur) else "",
                     round(first, 2) if np.isfinite(first) else "", round(frac, 4) if np.isfinite(frac) else "",
                     final, n_f, n_c, round(100 * n_rev / max(n_f + n_c, 1), 1), top_fwd(form), top_fwd(cons),
                     (getattr(reg, "h_match", {}) or {}).get(k, ""), mined_smiles(reg, k),
                     (reg.dict_rows.get(reg.id(k)) or {}).get("Connectivity_SMILES", ""),
                     (routes[0][1] if routes else "")])
        for (d, lab), e in sorted(paths.items(), key=lambda t: (t[0][0], -t[1]["n"])):
            prow.append([fid, d, lab, e["n"], e["n_rev"], e["n"] - e["n_rev"], len(e["cases"]),
                         round(min(e["t"]), 2), round(float(np.median(e["t"])), 2),
                         ";".join(f"{a}:{b}" for a, b in sorted(e["kind"].items())), ";".join(sorted(e["cases"]))])
        mid, gm = _group_mean(series, groups)
        if mid is not None:
            for g, (m, n) in gm.items():
                for x, v, nn in zip(mid, m, n):
                    trow.append([fid, g, round(float(x), 2), "" if not np.isfinite(v) else round(float(v), 4), int(nn)])
        lrow += [[fid, *x[:4], x[4], round(x[5], 3)] for x in life]
        panels.append((fid, k, status, note, (mid, gm), form[:TOP_PATHS], cons[:TOP_PATHS], routes))

    def wcsv(name, head, rows):
        with open(os.path.join(src, name), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(head)
            w.writerows(rows)
    wcsv("requested_species_summary.csv",
         ["id", "formula", "status", "note", "n_cases_present", "n_occurrences", "median_lifetime_ps",
          "max_lifetime_ps", "first_seen_ps", "fraction_of_md_time_present", "final_count_sum",
          "formation_events", "consumption_events", "pct_events_flagged_reversal",
          "main_net_formation (events not reversed)", "main_net_consumption (events not reversed)",
          "h_match", "mined_smiles (bond orders and charges inferred)", "dictionary_smiles",
          "strongest_route_from_a_precursor"], summ)
    wcsv("requested_species_routes.csv",
         ["id", "from_precursor", "route (net forward events per step)", "bottleneck_events", "n_steps"], rrow)
    wcsv("requested_species_pathways.csv",
         ["id", "direction", "reaction", "events", "events_flagged_reversal", "events_not_reversed",
          "n_cases", "first_t_ps", "median_t_ps", "kinds", "cases"], prow)
    wcsv("requested_species_timeseries.csv", ["id", "group", "t_ps", "mean_count", "n_cases_with_data"], trow)
    wcsv("requested_species_lifetimes.csv",
         ["id", "group", "case", "start_ps", "end_ps", "n_frames", "duration_ps"], lrow)

    set_style(cfg.get("dpi", 600))
    pages = [panels[i:i + ROWS_PER_PAGE] for i in range(0, len(panels), ROWS_PER_PAGE)]
    stems = []
    for pi, page in enumerate(pages, 1):
        Hp = 18 + 42 * len(page)
        fig = plt.figure(figsize=(177.8 * MM, Hp * MM))
        gs = fig.add_gridspec(len(page), 3, width_ratios=[1.0, 1.05, 1.05], left=0.06, right=0.97,
                              top=1 - 15 / Hp, bottom=0.04, hspace=1.05, wspace=0.95)
        for ri, (fid, k, status, note, ts, form, cons, routes) in enumerate(page):
            ax = fig.add_subplot(gs[ri, 0])
            style_axes(ax)
            head = fid if k is None else f"{reg.id(k) if status == 'ALIAS' else fid}  {reg.tex(k)}"
            ax.set_title(head + ("" if status == "FOUND" else f"  [{status}]"), fontsize=6.5, loc="left",
                         pad=2, fontweight="bold")
            if k is None:
                ax.text(0.02, 0.5, note, fontsize=5.5, transform=ax.transAxes, color="#777777")
                ax.axis("off")
                for c in (1, 2):
                    fig.add_subplot(gs[ri, c]).axis("off")
                continue
            mid, gm = ts
            for gi, (g, (m, n)) in enumerate(gm.items()):
                ax.plot(mid, m, color=group_color(g, gi), lw=0.9, label=glab(g))
            ax.set_xlabel("MD time (ps)", fontsize=5.5, labelpad=1)
            ax.set_ylabel("copies per case", fontsize=5.5, labelpad=1)
            ax.tick_params(labelsize=5)
            ax.set_ylim(bottom=0)
            if ri == 0:
                ax.legend(fontsize=4.8, frameon=False, loc="upper left", handlelength=1.2, ncol=2,
                          borderaxespad=0.1, columnspacing=0.8)
            if routes:
                txt = "; ".join(f"from {p}: {t}" for p, t, _, _ in routes[:2])
                ax.text(0.0, -0.62, "strongest net route " + txt, transform=ax.transAxes, fontsize=4.8,
                        color="#333333", ha="left", va="top")
            _bars(fig.add_subplot(gs[ri, 1]), form, "#3B6FB6", "formed by")
            _bars(fig.add_subplot(gs[ri, 2]), cons, "#B5523B", "consumed by")
        fig.text(0.01, 1 - 2.5 / Hp,
                 "Requested species: abundance over MD time (mean over the cases of each electrolyte) and the "
                 "elementary events that form and consume them\n(light part of a bar: events undone by the "
                 "reverse event within the flicker window)", fontsize=5.5, va="top")
        stem = "Fig13_requested_species_evolution" + (f"_p{pi}" if len(pages) > 1 else "")
        cap = ("Requested species (network.force_ids). Left: copies per case, averaged over the cases of each "
               "electrolyte on a common MD-time grid. Middle/right: elementary transformations that create / "
               "consume the species, with dictionary IDs; bar length = events, light part = events flagged as "
               "reversal (undone within events.flicker_window_ps); events at restart jumps excluded. "
               "Source data: requested_species_*.csv.")
        save_figure(fig, out, stem, [cap])
        plt.close(fig)
        stems.append(stem)
    for row in summ:
        st = f"{row[2]:<10}"
        if row[2] in ("FOUND", "ALIAS"):
            print(f"[requested] {row[0]:>5} {st} cases {row[4]}, occurrences {row[5]}, median life {row[6]} ps, "
                  f"first {row[8]} ps, reversal {row[13]} %; net formation: {row[14] or '-'}; "
                  f"net consumption: {row[15] or '-'}")
            print(f"[requested] {row[0]:>5} route  {row[19] or 'no net route from a precursor'}")
            if "differ" in str(row[16]):
                print(f"[requested] {row[0]:>5} H positions in the trajectory differ from the dictionary SMILES: "
                      f"mined {row[17]}  dictionary {row[18]}")
        else:
            print(f"[requested] {row[0]:>5} {st} {row[3]}")
    return stems
