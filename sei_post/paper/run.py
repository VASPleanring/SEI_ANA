"""Orchestration of the paper step: atom pass -> tables (MD + kMC clock) -> CO evolution -> snapshots -> DFT inputs / C3 -> figures ->
logs -> diagnostics. Called from report.make_report (step 'paper') or from python -m sei_post.paper."""
from __future__ import annotations

import os
import traceback

import numpy as np
import pandas as pd

from .settings import paper_config

OBSOLETE = ("p3_stage_metrics.csv", "p3_stage_metrics_cases.csv", "p3c_stage_definition.csv", "p3_stage_edges_groups.csv",
            "p3b_thickness_cases.csv", "p3b_thickness_groups.csv", "p3d_inventory_cases.csv", "p3d_inventory_groups.csv",
            "p4d_reduction_extent_groups.csv", "p3x_axis.csv", "p3x_axis_stages.csv", "p3x_axis_maps.csv",
            "p3x_stable_drift.csv", "pC_phase.csv", "p3e_kmc_barriers.csv", "p3e_kmc_waiting.csv", "p5b_path_rates.csv",
            "p3c_flux.csv", "p3d_inventory.csv", "p4a_profiles.csv", "p4d_reduction_extent.csv", "p5a_path_counts.csv",
            "p5b_path_flux.csv", "p5f_path_product_zones.csv", "p5e_dft.csv", "p5e_dft_summary.csv")


def _groups(results, cfg):
    present = list(dict.fromkeys(r["group"] for r in results))
    order = list(cfg.get("group_order") or [])
    return [g for g in order if g in present] + [g for g in present if g not in order]


def smooth_blocks(z, n=5):
    """Running median of n blocks, then running mean of n blocks (edges: shorter windows)."""
    z = np.asarray(z, float)
    h = n // 2
    med = np.array([np.nanmedian(z[max(0, i - h):i + h + 1]) for i in range(len(z))])
    return np.array([np.nanmean(med[max(0, i - h):i + h + 1]) for i in range(len(z))])


def first_sustained(z, level, hold):
    """First index from which z stays >= level for the next `hold` blocks (or to the end)."""
    ok = np.asarray(z) >= level
    for i in np.flatnonzero(ok):
        if ok[i:i + hold].all():
            return int(i)
    return None


def representative(D, tracks, pc, groups, group=None):
    if pc.get("representative_case") and pc["representative_case"] in tracks:
        return pc["representative_case"], "set by paper.representative_case"
    g = group or pc.get("representative_group") or (groups[0] if groups else None)
    z = D.get("zones", pd.DataFrame())
    if not len(z):
        return next(iter(tracks), None), "first case (no zones)"
    sub = z[z["group"] == g] if g in set(z["group"]) else z
    sub = sub[sub["z_sei_A"].notna()]
    ro = D.get("roles", pd.DataFrame())
    if len(ro):                                          # v6.21: prefer a fresh trajectory that covers the run
        fresh = set(ro[~ro["preformed_SEI"]]["case"])
        if len(sub[sub["case"].isin(fresh)]):
            sub = sub[sub["case"].isin(fresh)]
    if not len(sub):
        return str(z["case"].iloc[0]), "first case"
    med = sub["z_sei_A"].median()
    i = (sub["z_sei_A"] - med).abs().idxmin()
    return str(sub.loc[i, "case"]), f"fresh case of {g} with z_sei closest to the group median ({med:.1f} A)"


def run_paper(results, cfg, figdir, rebuild=False):
    pc = paper_config(cfg)
    if not pc.get("enabled", True):
        print("[paper] paper.enabled is false")
        return None
    from .dft import decide_c3, path_summary, prepare, read_results
    from .diagnostics import run_diagnostics
    from .evolog import load_ids, write_case_logs, write_global
    from .figs import draw_all
    from .snapshots import make_snapshots
    from .tables import build_tables
    from .track import case_for, run_tracks
    src = os.path.join(figdir, "source_data", "paper")
    out = os.path.join(figdir, "paper")
    logs = os.path.join(figdir, "paper_logs")
    diag = os.path.join(figdir, "paper_diagnostics")
    for d in (src, out, logs, diag):
        os.makedirs(d, exist_ok=True)
    for f in OBSOLETE:
        p = os.path.join(src, f)
        if os.path.isfile(p):
            os.remove(p)
    groups = _groups(results, cfg)
    if results and not any("reversal" in e for r in results for e in r["events"][:1]):
        try:
            from ..events_qc import mark_reversals, rejudge_boundaries
            rejudge_boundaries(results, cfg)
            mark_reversals(results, cfg)
        except Exception:
            print("[paper] reversal flags not set (events_qc unavailable)")
    tracks = run_tracks(results, cfg, rebuild)
    if not tracks:
        print("[paper] no atom-level pass result: nothing to draw")
        return None
    D = build_tables(results, tracks, cfg, pc, src, groups)
    if pc.get("co_evolution", True):
        try:
            from .co_evolution import build_co_tables
            build_co_tables(results, tracks, D, pc, src, groups)
        except Exception:
            print(f"[FAIL] CO evolution\n{traceback.format_exc()}")
    import json
    with open(os.path.join(src, "numbers.json"), "w", encoding="utf-8") as fh:
        json.dump(D["numbers"], fh, indent=2, default=float)
    rep, why = representative(D, tracks, pc, groups)
    sgrp = pc.get("snapshot_group")
    srep, swhy = representative(D, tracks, pc, groups, group=sgrp if sgrp in groups else None)
    extra = [f"[representative] Fig 4a: {rep}: {why}", f"[representative] Fig 3a snapshots: {srep}: {swhy}"]
    by = {r["name"]: r for r in results}
    clocks = D.get("clock_maps") or {}
    if srep in by:
        try:
            zs = np.array(D.get("zsei_t", {}).get(srep) or [], float)
            targets, zval = [], {}
            if len(zs):
                # v6.26: the per-block z_sei is noisy (one block can reach 90 % long before the layer does). The
                # criterion uses the smoothed series (running median of 5 blocks, then mean of 5), the final value
                # is the median of its last 20 %, and the fraction must hold for snapshot_hold_ps afterwards.
                zsm = smooth_blocks(zs[:, 1])
                nfin = max(5, int(round(0.2 * len(zsm))))
                zf = float(np.nanmedian(zsm[-nfin:]))
                hold = max(1, int(round(float(pc.get("snapshot_hold_ps", 50.0)) / max(np.median(np.diff(zs[:, 0])), 1e-9))))
                for f in pc.get("snapshot_growth") or []:
                    k = first_sustained(zsm, float(f) * zf, hold)
                    if k is not None:
                        lab = f"SEI at {100 * float(f):.0f} % of its final thickness"
                        targets.append((zs[k, 0], lab, f"first 5-ps block whose smoothed z_sei stays >= {float(f):g} x "
                                                         f"final ({zf:.1f} A) for {hold} blocks"))
                        zval[lab] = float(zsm[k])
                zval["final state"] = zf
            targets.append((float(tracks[srep]["t_end"]), "final state", "last frame"))
            sn = make_snapshots(case_for(by[srep]), targets, cfg, out, src, tracks.get(srep), pc, clocks.get(srep))
            if len(sn):
                sn["z_sei_smoothed_A"] = [zval.get(x, np.nan) for x in sn["label"]]   # the value of the curve
                sn.to_csv(os.path.join(src, "p3a_snapshots.csv"), index=False)
                extra += [f"[snapshots] {r.label}: MD {r.t_ps:.1f} ps, clock {r.t_clock_ps:.4g} ps, smoothed z_sei "
                          f"{r.z_sei_smoothed_A:.1f} A ({r.selection})" for r in sn.itertuples()]
        except Exception:
            print(f"[FAIL] snapshots\n{traceback.format_exc()}")
    dft = read_results(pc, cfg.get("config_path"))
    if dft is not None:
        dft.to_csv(os.path.join(src, "dft_profiles.csv"), index=False)
        pd.DataFrame(path_summary(dft)).to_csv(os.path.join(src, "dft_summary.csv"), index=False)
    man = os.path.join(out, "dft_inputs", "manifest.csv")
    if rebuild or not os.path.isfile(man):
        try:
            prepare(D.get("ec"), {r["name"]: case_for(r) for r in results}, cfg, pc, out)
        except Exception:
            print(f"[FAIL] DFT inputs\n{traceback.format_exc()}")
    c3 = decide_c3(pc, dft)
    print(f"[paper] C3 (CO deoxygenation / Li2O origin): {c3[0]} - {c3[1]}")
    ctx = {"groups": groups, "pc": pc, "representative": rep,
           "registry_csv": os.path.join(os.path.dirname(os.path.abspath(figdir)), "species_registry.csv"),
           "representative_group": pc.get("representative_group") or (by[rep]["group"] if rep in by else None),
           "c3": c3[0], "c3_reason": c3[1], "dft": dft}
    try:
        draw_all(src, out, ctx)
    except Exception:
        print(f"[FAIL] paper figures\n{traceback.format_exc()}")
    if pc.get("logs", True):
        ids = load_ids(cfg["output_dir"])
        ec, an = D.get("ec", pd.DataFrame()), D.get("anion_mol", pd.DataFrame())
        for r in results:
            try:
                write_case_logs(r, tracks.get(r["name"]),
                                ec[ec["case"] == r["name"]] if len(ec) else None,
                                an[an["case"] == r["name"]] if len(an) else None,
                                clocks.get(r["name"], lambda x: x), ids, logs, D.get("zsei_t", {}).get(r["name"]),
                                D.get("co_states"))
            except Exception:
                print(f"[FAIL] log {r['name']}\n{traceback.format_exc()}")
        write_global(results, D, cfg, pc, logs, c3, extra)
    if pc.get("diagnostics", True):
        try:
            run_diagnostics(results, tracks, D, pc, c3, diag, figdir)
        except Exception:
            print(f"[FAIL] diagnostics\n{traceback.format_exc()}")
    print(f"[paper] figures: {out}; tables: {src}; logs: {logs}; diagnostics: {diag}")
    try:                                                 # v6.26: Fig06 a with the z_SEI curves of PaperFig3b
        from ..plots.fig_ensemble import draw_growth
        main_src = os.path.join(os.path.dirname(os.path.abspath(figdir)), "source_data")
        if os.path.isdir(main_src):
            draw_growth(main_src, figdir, cfg)
    except Exception:
        print(f"[FAIL] Fig06 redraw after the paper step\n{traceback.format_exc()}")
    return D
