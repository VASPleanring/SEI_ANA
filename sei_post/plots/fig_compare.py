"""Pure MLFF-MD versus MD + kMC (step 'compare').

Pairs of groups (compare.pairs: [[MD+kMC group, MD group], ...]; default: every group whose cases are all pure MD
is paired with the MD+kMC group of the same name without an 'MD' token, e.g. 'LiFSI-MD' <-> 'LiFSI').
Per pair, on the MD-time axis (kMC jumps are not on the MD clock, so the comparison is at equal MD effort):
  a  SEI top z_top                     b  atoms in inorganic SEI products
  c  cumulative reaction events (events flagged as reversal excluded)
  d  copies of the main final products in the last frame (summed over the cases of the group, per case)
Outputs: Fig15_md_vs_mdkmc, source_data/compare_md_mdkmc.csv
"""
from __future__ import annotations

import csv
import os
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

from ..clock import ck, ck1, fwd, inv
from ..io import case_mode
from .fig_ensemble import _mean_band
from .style import glab, save_figure, set_style, style_axes

MM = 1 / 25.4
COL = {"MD+kMC": "#2B4C9B", "MD": "#C23B2B"}


def _strip(g):
    """Group name without an 'MD' token: 'LiFSI_MD', 'LiFSI-MD', 'LiFSI (MD)', 'MD LiFSI' -> 'LiFSI'."""
    toks = [t for t in re.split(r"[\s_\-()]+", g) if t and t.upper() != "MD"]
    return "".join(toks).lower()


def pairs_of(results, cfg):
    mode = {}
    for r in results:
        mode.setdefault(r["group"], set()).add(case_mode(r))
    md = [g for g, m in mode.items() if m == {"MD"}]
    ref = [g for g, m in mode.items() if "MD+kMC" in m]
    want = (cfg.get("compare") or {}).get("pairs")
    if want:
        return [(a, b) for a, b in want if a in mode and b in mode], mode
    out = []
    for g in md:
        base = _strip(g)
        hit = [h for h in ref if _strip(h) == base]
        if hit:
            out.append((hit[0], g))
    return out, mode


def _series(rs, key):
    cur = []
    for r in rs:
        fr = r["frames"]
        t = ck(r["name"], np.asarray(fr["t"], float))   # v6.25: MD + kMC clock
        if key == "inorganic":
            y = sum(np.asarray(fr[k], float) for k in ("inner_inorg", "middle_inorg", "outer_inorg") if k in fr)
        elif key == "events":
            te = np.sort([ck1(r["name"], ev["t"]) for ev in r["events"]
                          if not ev.get("reversal") and not ev.get("exclude")])
            y = np.searchsorted(te, t, side="right").astype(float)
        else:
            y = np.asarray(fr[key], float)
        cur.append((t, y))
    return cur


def figure_compare(results, reg, cfg, out):
    pairs, mode = pairs_of(results, cfg)
    print("[compare] modes: " + ", ".join(f"{g}: {'/'.join(sorted(m))}" for g, m in sorted(mode.items())))
    if not pairs:
        has_ref = any("MD+kMC" in m for m in mode.values())
        print("[compare] no MD / MD+kMC pair: " + ("this run has no MD+kMC group (list e.g. LiFSI next to LiFSI_MD, "
              "or set compare.pairs)" if not has_ref else "name an MD group e.g. 'LiFSI-MD', or set compare.pairs"))
        for f in [os.path.join(out, "source_data", "compare_md_mdkmc.csv")] + \
                [os.path.join(out, f"Fig15_md_vs_mdkmc.{x}") for x in ("png", "pdf", "svg")] + \
                [os.path.join(out, "Fig15_md_vs_mdkmc_notes.txt")]:
            if os.path.isfile(f):                       # results of an earlier run must not look current
                os.remove(f)
        return []
    by = {}
    for r in results:
        by.setdefault(r["group"], []).append(r)
    set_style(cfg.get("dpi", 600))
    fig, ax = plt.subplots(len(pairs), 4, figsize=(177.8 * MM, (14 + 46 * len(pairs)) * MM), squeeze=False)
    rows = []
    for i, (gk, gm) in enumerate(pairs):
        tmax = max(float(np.max(ck(r["name"], r["frames"]["t"]))) for g in (gk, gm) for r in by[g])
        grid = inv(np.linspace(0, fwd(tmax), 80))
        for j, (key, lab) in enumerate((("z_top", "SEI top z$_{top}$ (\u00c5)"),
                                        ("inorganic", "atoms in inorganic products"),
                                        ("events", "cumulative reaction events"))):
            A = ax[i, j]
            style_axes(A)
            for g, m in ((gk, "MD+kMC"), (gm, "MD")):
                res = _mean_band(_series(by[g], key), grid, sigma=1.0)
                if res is None:
                    continue
                mu, sd, _n, _ = res
                ok = np.isfinite(mu)
                A.plot(grid[ok], mu[ok], color=COL[m], lw=1.0, label=f"{glab(g)} ({m}, n={len(by[g])})")
                A.fill_between(grid[ok], (mu - sd)[ok], (mu + sd)[ok], color=COL[m], alpha=0.15, lw=0)
            A.set_xlim(0, tmax)
            A.set_ylabel(lab, fontsize=6)
            A.set_xlabel("MD time (ps)", fontsize=6)
            A.tick_params(labelsize=5)
            if j == 0:
                A.legend(fontsize=4.6, frameon=False)
        A = ax[i, 3]
        style_axes(A)
        fin = {}
        for g in (gk, gm):
            c = Counter()
            for r in by[g]:
                for k, n in zip(r["count_keys"], r["counts"][-1]):
                    if n > 0 and reg.cls(k) != "precursor":
                        c[k] += n / len(by[g])
            fin[g] = c
        top = [k for k, _ in (fin[gk] + fin[gm]).most_common(8)]
        y = np.arange(len(top))
        A.barh(y - 0.2, [fin[gk][k] for k in top], height=0.38, color=COL["MD+kMC"], label="MD+kMC")
        A.barh(y + 0.2, [fin[gm][k] for k in top], height=0.38, color=COL["MD"], label="MD")
        A.set_yticks(y)
        A.set_yticklabels([f"{reg.id(k)} {reg.tex(k)}" for k in top], fontsize=4.8)
        A.invert_yaxis()
        A.set_xlabel("copies per case, last frame", fontsize=6)
        A.tick_params(labelsize=5)
        A.legend(fontsize=4.6, frameon=False)
        for g, m in ((gk, "MD+kMC"), (gm, "MD")):
            for r in by[g]:
                fr = r["frames"]
                t = float(np.max(ck(r["name"], fr["t"])))
                n_ev = sum(1 for ev in r["events"] if not ev.get("reversal") and not ev.get("exclude"))
                inorg = sum(float(np.asarray(fr[k])[-1]) for k in ("inner_inorg", "middle_inorg", "outer_inorg") if k in fr)
                rows.append([g, m, r["name"], round(t, 1), round(float(np.asarray(fr["z_top"])[-1]), 2), inorg, n_ev,
                             round(n_ev / max(t, 1e-9) * 1000, 2)])
    fig.tight_layout()
    save_figure(fig, out, "Fig15_md_vs_mdkmc", [
        "Pure MLFF-MD versus MD + kMC on the MD-time axis (kMC jumps are not on the MD clock: equal MD effort). "
        "Mean +- SD over cases; d: copies per case in the last frame. Source data: compare_md_mdkmc.csv."])
    plt.close(fig)
    os.makedirs(os.path.join(out, "source_data"), exist_ok=True)
    with open(os.path.join(out, "source_data", "compare_md_mdkmc.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "method", "case", "md_time_ps", "final_z_top_A", "final_inorganic_atoms",
                    "reaction_events", "events_per_ns"])
        w.writerows(rows)
    print(f"[compare] {len(pairs)} pair(s): " + ", ".join(f"{a} vs {b}" for a, b in pairs))
    return ["Fig15_md_vs_mdkmc"]
