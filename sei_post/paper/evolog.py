"""Reaction-evolution logs (figures/paper_logs/). Nothing is summarised away: every elementary event of the main
analysis and every bond change of the precursor atoms is written out, with its time, stage, kind and environment.

Per case (paper_logs/<case>/):
  reaction_events.tsv     every elementary covalent event of the main analysis: MD time, MD + kMC clock,
                          simulator stage / round, kind (md | stage_boundary = kMC step | round_boundary | round_jump),
                          reversal / exclude flags, reactants -> products (species_registry IDs when available),
                          height, Li around the reacting atoms
  bond_changes.tsv.gz     every formed / broken bond of an atom of a precursor molecule (track.py)
  ec_molecules.tsv        one row per EC of the first frame (opening, path, opening height and zone, CO, deoxygenation,
                          final location of its atoms)
  anion_molecules.tsv     one row per FSI- / PF6-
  kmc_steps.tsv           every kMC step with the covalent change across it
  sei_boundary.tsv        z_sei of every block next to z_top of the main analysis
  co_evolution.tsv        every state of every CO formed from the EC carbonyl (MD time, clock, formula, category)
  timeline.md             events per decade of the MD + kMC clock (top reactions, EC openings by path, CO
                          conversions, SEI thickness)
Global: evolution_summary.md, ec_by_electrolyte.tsv, co_evolution.md, decisions.log (appended every run),
run_manifest.json.
"""
from __future__ import annotations

import csv
import gzip
import json
import os
import time
from collections import Counter

import numpy as np
import pandas as pd


from .track import KIND_NAME


def load_ids(output_dir):
    p = os.path.join(output_dir, "species_registry.csv")
    if not os.path.isfile(p):
        return {}
    with open(p, newline="", encoding="utf-8") as fh:
        # v6.25: the charge of the registry (network.charge_overrides included, e.g. 'x-') is part of the label
        return {r["key"]: r["id"] + (f"({r['charge']})" if str(r.get("charge") or "").strip() not in ("", "nan", "0")
                                     else "") for r in csv.DictReader(fh) if r.get("key")}


def _side(keys, ids):
    c = Counter(keys)
    return " + ".join((f"{n} " if n > 1 else "") + (f"{ids[k]}[{k.split('#')[0]}]" if k in ids else k.split("#")[0])
                      for k, n in sorted(c.items()))


def write_case_logs(r, P, ec, an, clock, ids, out, sei_rows=None, si=None):
    """clock: MD time -> accumulated MD + kMC clock (ps) of this case."""
    d = os.path.join(out, r["name"])
    os.makedirs(d, exist_ok=True)
    if si is not None and len(si):                       # v6.23: states of every CO of this case
        si[si["case"] == r["name"]].sort_values(["mol", "t_md_ps"]).to_csv(os.path.join(d, "co_evolution.tsv"),
                                                                          sep="\t", index=False)
    rn = lambda t: f"{float(clock(t)):.6g}" if np.isfinite(t) else ""
    if sei_rows:
        t_f = np.asarray(r["frames"].get("t", []), float)
        zt_f = np.asarray(r["frames"].get("z_top", np.full(len(t_f), np.nan)), float)
        with open(os.path.join(d, "sei_boundary.tsv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, delimiter="\t", lineterminator="\n")
            w.writerow(["t_block_ps", "t_clock_ps", "z_sei_A", "z_top_main_A"])
            for t, z in sei_rows:
                j = int(np.argmin(np.abs(t_f - t))) if len(t_f) else -1
                w.writerow([f"{t:.2f}", rn(t), f"{z:.3f}", f"{zt_f[j]:.3f}" if j >= 0 and np.isfinite(zt_f[j]) else ""])
    with open(os.path.join(d, "reaction_events.tsv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["t_ps", "t_clock_ps", "sim_stage", "round", "kind", "reversal", "excluded", "reactants",
                    "products", "z_rel_A", "n_li_ion", "n_li_metal", "n_atoms"])
        for ev in sorted(r["events"], key=lambda e: e["t"]):
            w.writerow([f"{ev['t']:.4f}", rn(ev["t"]), ev.get("stage"), ev.get("round"), ev.get("kind"),
                        int(bool(ev.get("reversal"))), int(bool(ev.get("exclude"))), _side(ev["R"], ids),
                        _side(ev["P"], ids), f"{ev.get('z_rel', np.nan):.2f}", ev.get("n_li_ion", ""),
                        ev.get("n_li_metal", ""), ev.get("n_atoms", "")])
    if P is not None:
        N, sym, org = P["N"], P["symbols"], P["origin"]
        lab = {}
        for m in P["molecules"]:
            for k, l in m["bonds"]:
                lab[int(k)] = (f"{m['type']}#{m['mol']}", l)
        ch, env = P["changes"], P["env"]
        with gzip.open(os.path.join(d, "bond_changes.tsv.gz"), "wt", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, delimiter="\t", lineterminator="\n")
            w.writerow(["t_ps", "t_clock_ps", "sim_stage", "round", "kind", "change", "atom_a", "el_a", "origin_a",
                        "atom_b", "el_b", "origin_b", "original_bond_of", "bond", "z_rel_A", "n_metal_Li",
                        "d_metal_Li_A", "n_Li_at_Oc"])
            for i in np.argsort(ch["t"], kind="stable"):
                k = int(ch["key"][i])
                a, b = k // N, k % N
                mol, bl = lab.get(k, ("", ""))
                e = env[i] if i < len(env) else [np.nan] * 4
                w.writerow([f"{ch['t'][i]:.4f}", rn(float(ch["t"][i])), int(ch["stage"][i]), int(ch["round"][i]),
                            KIND_NAME.get(int(ch["kind"][i]), "?"), "formed" if ch["sign"][i] > 0 else "broken",
                            a, sym[a], org[a], b, sym[b], org[b], mol, bl] +
                           ["" if not np.isfinite(x) else f"{x:.3f}" for x in e])
    if ec is not None and len(ec):
        ec.to_csv(os.path.join(d, "ec_molecules.tsv"), sep="\t", index=False)
    if an is not None and len(an):
        an.to_csv(os.path.join(d, "anion_molecules.tsv"), sep="\t", index=False)
    fr = r["frames"]
    t, st = np.asarray(fr.get("t", []), float), np.asarray(fr.get("stage", []), float)
    ends = {}
    for s, tt in zip(st, t):
        if np.isfinite(s):
            ends[int(s)] = max(ends.get(int(s), -np.inf), tt)
    kev = (r.get("kmc") or {}).get("kmc_events", []) or []
    with open(os.path.join(d, "kmc_steps.tsv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["sim_stage", "event", "t_md_ps", "t_clock_ps", "barrier_eV", "dE_eV", "tau_ns", "p_unseen",
                    "covalent_change_across_the_step"])
        for e in kev:
            s = e.get("stage")
            tm = ends.get(int(s), np.nan) if s is not None else np.nan
            evs = [x for x in r["events"] if x.get("kind") == "stage_boundary" and s is not None
                   and int(x.get("stage", -1)) == int(s) + 1]
            w.writerow([s, e.get("event"), f"{tm:.3f}" if np.isfinite(tm) else "", rn(tm - 1e-6) if np.isfinite(tm) else "",
                        e.get("barrier_eV"), e.get("dE_eV"), e.get("tau_ns"), e.get("p_unseen"),
                        " | ".join(f"{_side(x['R'], ids)} -> {_side(x['P'], ids)}" for x in evs) or "none"])
    # timeline: events per decade of the MD + kMC clock
    L = [f"# Reaction evolution of {r['name']} ({r['group']})", "",
         "Grouped by decades of the accumulated MD + kMC clock (MD time + kMC waiting times).", ""]
    evs = sorted(r["events"], key=lambda e: e["t"])
    if evs:
        u = np.log10(np.maximum([float(clock(e["t"])) for e in evs], 0.1))
        zs = dict(sei_rows or [])
        for dec in range(int(np.floor(u.min())), int(np.floor(u.max())) + 1):
            sel = [e for e, x in zip(evs, u) if dec <= x < dec + 1]
            if not sel:
                continue
            L.append(f"## clock 10^{dec}-10^{dec + 1} ps: {len(sel)} events "
                     f"({sum(e.get('kind') == 'stage_boundary' for e in sel)} across kMC steps)")
            top = Counter(f"{_side(e['R'], ids)} -> {_side(e['P'], ids)}" for e in sel).most_common(5)
            L += [f"- {k} ({n}x)" for k, n in top]
            if ec is not None and len(ec) and "t_open" in ec:
                o = ec[ec["opened"].astype(bool)] if "opened" in ec else ec
                ou = np.log10(np.maximum(clock(o["t_open"].to_numpy(float)), 0.1))
                oo = o[(ou >= dec) & (ou < dec + 1)]
                if len(oo):
                    L.append("- EC openings: " + ", ".join(f"{k} {v}" for k, v in Counter(oo["path"]).items()))
            if si is not None and len(si):
                sd = si[(si["case"] == r["name"]) & (si["state"] > 0)]
                su = np.log10(np.maximum(sd["t_clock_ps"].to_numpy(float), 0.1))
                sd = sd[(su >= dec) & (su < dec + 1)]
                if len(sd):
                    L.append("- CO conversions: " + ", ".join(f"{c} {n}" for c, n in Counter(sd["category"]).items()))
            tz = [t for t in zs if dec <= np.log10(max(float(clock(t)), 0.1)) < dec + 1]
            if tz:
                L.append(f"- SEI thickness at the end of this decade: {zs[max(tz)]:.2f} \u00c5")
            L.append("")
    with open(os.path.join(d, "timeline.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def write_global(results, D, cfg, pc, out, c3, extra=()):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "decisions.log"), "a", encoding="utf-8") as fh:
        fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        for x in list(D.get("decisions", [])) + list(extra):
            fh.write(x + "\n")
        fh.write(f"[C3] {c3[0]}: {c3[1]}\n")
    cp = D.get("co_pathways", pd.DataFrame())
    if len(cp):
        Ls = ["# Evolution of the CO formed from the EC carbonyl", "",
              "Pathway = sequence of product categories of the carbonyl-C fragment after CO formation "
              "(source_data/paper/pC_*.csv; per CO: paper_logs/<case>/co_evolution.tsv).", ""]
        for g, d in cp.groupby("group", sort=False):
            Ls += [f"## {g}", "", "| pathway | n | share |", "|---|---|---|"]
            Ls += [f"| {x.pathway} | {int(x.n)} | {x.share:.2f} |" for x in d.itertuples()]
            Ls.append("")
        with open(os.path.join(out, "co_evolution.md"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(Ls) + "\n")
    L = ["# Reaction evolution, summary per electrolyte", ""]
    paths = D.get("paths", pd.DataFrame())
    pg = D.get("paths_group", pd.DataFrame())
    if len(pg):
        pg.to_csv(os.path.join(out, "ec_by_electrolyte.tsv"), sep="\t", index=False)
    ds = D.get("depth_sum", pd.DataFrame())
    for g in sorted({r["group"] for r in results}):
        rs = [r for r in results if r["group"] == g]
        L.append(f"## {g} ({len(rs)} cases)")
        n_ev = sum(len(r["events"]) for r in rs)
        n_rev = sum(1 for r in rs for e in r["events"] if e.get("reversal"))
        L.append(f"- elementary events: {n_ev} ({n_rev} reversals)")
        if len(paths):
            p = paths[paths["group"] == g]
            if len(p):
                L.append("- EC openings: " + ", ".join(f"{c} {int(p[c].sum())}" for c in p.columns
                                                         if c in ("carbonyl (acyl C-O)", "ethylene (alkyl O-C)", "mixed"))
                         + f"; acyl-dominant trajectories {int(p['acyl_dominant'].sum())}/{len(p)}")
        if len(ds):
            s = ds[(ds["group"] == g) & ds["path"].isin(["carbonyl (acyl C-O)", "ethylene (alkyl O-C)"])]
            if len(s):
                L.append("- opening height (median): " + ", ".join(f"{r.path} {r.median_z_A:.1f} A" for r in s.itertuples()))
        z = D.get("zones", pd.DataFrame())
        if len(z) and "z1_A" in z:
            zz = z[z["group"] == g]
            if len(zz):
                L.append(f"- zones (median over cases): inner < {zz['z1_A'].median():.1f} \u00c5 < middle < "
                         f"{zz['z2_A'].median():.1f} \u00c5 < outer < {zz['z_sei_A'].median():.1f} \u00c5 (z_sei); "
                         f"z_top of the main analysis {zz['z_top_main_A'].median():.1f} \u00c5")
        ro = D.get("roles", pd.DataFrame())
        if len(ro):
            pre = ro[(ro["group"] == g) & ro["preformed_SEI"]]
            if len(pre):
                L.append(f"- starts with a pre-formed SEI: {', '.join(pre['case'])}")
        L.append("")
    L += ["## Numbers quoted in the text", "```", json.dumps(D.get("numbers", {}), indent=1, default=float), "```"]
    with open(os.path.join(out, "evolution_summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    man = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "paper_settings": pc,
           "config_path": cfg.get("config_path"), "output_dir": cfg.get("output_dir"),
           "cases": [{"group": r["group"], "name": r["name"], "root": r["root"],
                      "md_files": [os.path.basename(str(f[2])) for f in r.get("md_files", [])]} for r in results]}
    try:
        from .settings import FIG_VERSION, VERSION
        from .. import __version__ as sv
        man["versions"] = {"sei_post": sv, "paper_cache": VERSION, "paper_figures": FIG_VERSION}
    except Exception:
        pass
    with open(os.path.join(out, "run_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(man, fh, indent=1, default=str)
