"""Diagnostics of the paper step (figures/paper_diagnostics/): every check the figures rely on, with a verdict.

Checks (OK / WARN / FAIL, one row each in paper_checks.csv, explained in paper_diagnostics.md):
  tracking, ec_count_t0, time_monotonic     atom pass complete and consistent with the main analysis
  path_sensitivity[...]                     acyl / alkyl counts for every persistence threshold / coincidence window
  reversible_breaks                         ring-bond breaks healed within persist_ps (bond flicker)
  opening_vs_events, opening_kind           openings vs main-analysis EC consumption; share at restarts
  li_surface                                z_surf drift (the height reference of Figs 3-5)
  zones, sei_vs_ztop, case_roles, time_panel_cases, env_metric
  clock_kmc[...]         kMC waiting times of every trajectory (the MD + kMC clock); WARN without tau
  clock_tail[...]        clock time after which fewer than max(min_cases, min_case_frac x trajectories) cover a
                         group (curves cut there) and the trajectories that continue alone
  clock_outlier[...]     trajectories whose SEI thickness deviates from the mean of the others by more than
                         case_outlier_sd standard deviations (median over the clock range they share)
  depth_order[...]       v6.21 (was xps_order): rank agreement with the reference order, tau_b, p and n
  panel_discrimination   v6.21: effect size of every candidate Fig 5 panel (p5_discrimination.csv); WARN = weak
  fig4_by_electrolyte    v6.21: mean profiles available for every electrolyte
  co_rebuild, co_final   v6.23: CO evolution (bond sets rebuilt from the recorded changes; final products)
  dft_c3, snapshots
Run alone: python -m sei_post.paper -i <yaml> --diagnose-only (uses the caches).
"""
from __future__ import annotations

import os
from collections import Counter

import numpy as np
import pandas as pd

from . import analysis as A


def _row(name, status, detail):
    return {"check": name, "status": status, "detail": detail}


def run_diagnostics(results, tracks, D, pc, c3, out, figdir=None):
    from ..graph import PRECURSOR_KEYS
    os.makedirs(out, exist_ok=True)
    rows, sens = [], []
    by = {r["name"]: r for r in results}
    for name, P in tracks.items():
        r = by.get(name)
        stop = [n for n in P.get("notes", []) if "tracking stopped" in n]
        rows.append(_row(f"tracking[{name}]", "WARN" if stop else "OK", "; ".join(stop) or
                         f"tracked to {P['t_end']:.1f} ps, {len(P['changes'])} bond changes"))
        if r is not None and np.asarray(r.get("counts")).size:
            ix = [i for i, k in enumerate(r["count_keys"]) if PRECURSOR_KEYS.get(k) == "EC"]
            n0 = int(np.asarray(r["counts"])[0, ix].sum()) if ix else 0
            n1 = sum(1 for m in P["molecules"] if m["type"] == "EC")
            rows.append(_row(f"ec_count_t0[{name}]", "OK" if n0 == n1 else "WARN",
                             f"main analysis {n0}, atom pass {n1}"))
    for r in results:
        t = np.asarray(r["frames"].get("t", []), float)
        bad = int(np.sum(np.diff(t) <= 0)) if len(t) > 1 else 0
        if bad:
            rows.append(_row(f"time_monotonic[{r['name']}]", "WARN", f"{bad} non-increasing time steps"))
    # ---------------------------------------------------------------- path sensitivity
    jumps = {r["name"]: A.jump_set(r) for r in results}
    for ps in pc["persist_sensitivity"]:
        for cw in sorted({float(pc["coincide_ps"]), 2 * float(pc["coincide_ps"])}):
            cnt = Counter()
            for name, P in tracks.items():
                g = by[name]["group"] if name in by else P["group"]
                for x in A.ec_events(P, pc, jumps.get(name, set()), persist=ps, coincide=cw):
                    if x.get("opened"):
                        cnt[("all", x["path"])] += 1
                        cnt[(g, x["path"])] += 1
            for g in sorted({k[0] for k in cnt}):
                sens.append({"group": g, "persist_ps": ps, "coincide_ps": cw,
                             **{p: cnt.get((g, p), 0) for p in A.PATHS}})
    S = pd.DataFrame(sens)
    S.to_csv(os.path.join(out, "path_sensitivity.csv"), index=False)
    for g in (sorted(set(S["group"]) - {"all"}) if len(S) else []):
        sg = S[S["group"] == g]
        mj = (sg[A.PATH_ACYL] > sg[A.PATH_ALKYL]).unique()
        rows.append(_row(f"path_sensitivity[{g}]", "OK" if len(mj) == 1 else "WARN",
                         "majority path " + ("unchanged" if len(mj) == 1 else "CHANGES") + " with persist_ps / coincide_ps"))
    if len(S):
        S = S[S["group"] == "all"].drop(columns="group")
        maj = (S[A.PATH_ACYL] > S[A.PATH_ALKYL]).unique()
        rows.append(_row("path_sensitivity", "OK" if len(maj) == 1 else "WARN",
                         "majority path " + ("unchanged" if len(maj) == 1 else "CHANGES") + " over persist_ps "
                         f"{list(pc['persist_sensitivity'])}: " + "; ".join(
                             f"{r.persist_ps:g}/{r.coincide_ps:g} ps: {r[A.PATH_ACYL]}:{r[A.PATH_ALKYL]}:{r[A.PATH_MIXED]}"
                             for _, r in S.iterrows())))
    nsh = nlo = 0
    for P in tracks.values():
        a, b = A.reversible_excursions(P, pc)
        nsh, nlo = nsh + a, nlo + b
    rows.append(_row("reversible_breaks", "OK" if nsh <= 3 * max(nlo, 1) else "WARN",
                     f"{nsh} ring-bond breaks healed within {pc['persist_ps']} ps, {nlo} persistent"))
    ec = D.get("ec", pd.DataFrame())
    for r in results:
        if r["name"] not in tracks:
            continue
        cons = 0
        for ev in r["events"]:
            if ev.get("reversal") or ev.get("exclude"):
                continue
            nr = sum(1 for k in ev["R"] if PRECURSOR_KEYS.get(k) == "EC")
            npr = sum(1 for k in ev["P"] if PRECURSOR_KEYS.get(k) == "EC")
            cons += nr - npr
        n_op = int(ec[(ec["case"] == r["name"]) & ec["opened"].astype(bool)].shape[0]) if len(ec) else 0
        st = "OK" if abs(cons - n_op) <= max(2, 0.2 * max(n_op, 1)) else "WARN"
        rows.append(_row(f"opening_vs_events[{r['name']}]", st,
                         f"atom pass: {n_op} EC opened; main analysis: net {cons} EC consumed"))
    if len(ec) and "kind" in ec:
        k = Counter(ec[ec["opened"].astype(bool)]["kind"].dropna())
        n = sum(k.values())
        rj = k.get("round_jump", 0)
        rows.append(_row("opening_kind", "OK" if rj <= 0.05 * max(n, 1) else "WARN",
                         ", ".join(f"{a} {b}" for a, b in k.items()) + " (round_jump = restart artefact)"))
    zs_rows = []
    for name, P in tracks.items():
        sm = pd.DataFrame(P["samples"])
        if len(sm):
            zs_rows.append(sm.assign(case=name)[["case", "t", "z_surf", "n_li_metal"]])
            drift = float(sm["z_surf"].iloc[-1] - sm["z_surf"].iloc[0])
            n0, n1 = int(sm["n_li_metal"].iloc[0]), int(sm["n_li_metal"].iloc[-1])
            consumed = n1 < 0.9 * n0
            # v6.22: a surface that recedes while metallic Li is consumed is the anode corrosion itself (heights stay
            # relative to the moving surface); only an unexplained drift is a warning
            ok = abs(drift) < 3.0 or (drift < 0 and consumed)
            rows.append(_row(f"li_surface[{name}]", "OK" if ok else "WARN",
                             f"z_surf drift {drift:+.2f} A, metallic Li {n0} -> {n1}"
                             + (" (anode consumed: surface recedes; heights are relative to the moving surface)"
                                if drift < -3.0 and consumed else "")))
    ZS = pd.concat(zs_rows) if zs_rows else pd.DataFrame()
    z = D.get("zones", pd.DataFrame())
    for _, x in z.iterrows():
        ok = str(x.get("method", "")).startswith("composition") and x.get("z1_A", np.nan) < x.get("z2_A", np.nan) \
            < x.get("z_sei_A", np.nan)
        rows.append(_row(f"zones[{x['case']}]", "OK" if ok else "WARN",
                         f"{x.get('method')}: z1 {x.get('z1_A', np.nan):.2f}, z2 {x.get('z2_A', np.nan):.2f}, "
                         f"z_sei {x.get('z_sei_A', np.nan):.2f} A (z_top main {x.get('z_top_main_A', np.nan):.2f} A)"))
    if len(z):
        for g, zz in z.groupby("group"):
            dd = (zz["z_sei_A"] - zz["z_top_main_A"]).median()
            rows.append(_row(f"sei_vs_ztop[{g}]", "OK" if abs(dd) <= 3.0 else "WARN",
                             f"median z_sei - z_top(main) = {dd:+.2f} A"))
    ro = D.get("roles", pd.DataFrame())
    if len(ro):
        pre = ro[ro["preformed_SEI"]]
        rows.append(_row("case_roles", "OK" if not len(pre) else "WARN",
                         (f"{len(pre)} case(s) start with a pre-formed SEI: " + ", ".join(
                             f"{a} ({b}, {c:.1f} A)" for a, b, c in zip(pre["case"], pre["group"],
                                                                         pre["z_sei_first_block_A"]))
                          ) if len(pre) else "all fresh"))
    if len(ec) and "n_metal_Li" in ec:
        v = ec[ec["opened"].astype(bool)]["n_metal_Li"].dropna()
        if len(v):
            rows.append(_row("env_metric", "OK" if v.nunique() > 3 else "WARN",
                             f"n_metal_Li within {pc['env_r_metal_A']} A takes {v.nunique()} distinct values "
                             f"(Fig 5d uses {pc['fig5_env_metric']})"))
    # ---------------------------------------------------------------- MD + kMC clock
    cc = D.get("clock_cases", pd.DataFrame())
    if len(cc):
        th = cc[cc["quantity"] == "SEI thickness"]
        for x in th.itertuples():
            rows.append(_row(f"clock_kmc[{x.case}]", "OK" if x.n_kmc > 0 else "WARN",
                             f"{int(x.n_kmc)} kMC steps, sum tau {x.tau_total_ps / 1e3:.4g} ns, max tau "
                             f"{x.tau_max_ps / 1e3:.4g} ns; MD end {x.t_md_end_ps:.0f} ps -> clock "
                             f"{x.t_clock_end_ps / 1e3:.4g} ns"))
        for g, d in th.groupby("group", sort=False):
            tail = d[d["in_cut_tail"]]
            cut = d["t_clock_cut_ps"].iloc[0]
            rows.append(_row(f"clock_tail[{g}]", "OK" if not len(tail) else "WARN",
                             f"group curves end at MD + kMC time {cut / 1e3:.4g} ns (fewer trajectories after)"
                             + ("; continued alone (cut): " + ", ".join(
                                 f"{a} (to {b / 1e3:.4g} ns)" for a, b in zip(tail["case"], tail["t_clock_end_ps"]))
                                if len(tail) else "")))
            lim = float(pc["case_outlier_sd"])
            out_ = d[d["deviation_sd"].abs() > lim]
            rows.append(_row(f"clock_outlier[{g}]", "OK" if not len(out_) else "WARN",
                             "deviation from the mean of the other trajectories (SD units): " + ", ".join(
                                 f"{a} {b:+.1f}" for a, b in zip(d["case"], d["deviation_sd"]))
                             + (f"; beyond {lim:g} SD: " + ", ".join(out_["case"]) if len(out_) else "")))
    cpth = D.get("co_paths", pd.DataFrame())
    if len(cpth):
        mism = cpth[cpth["final_formula"].astype(str) != cpth["final_formula_rebuilt"].astype(str)]
        rows.append(_row("co_rebuild", "OK" if len(mism) <= 0.05 * len(cpth) else "WARN",
                         f"{len(cpth)} CO followed; rebuilt final formula differs from the last frame for {len(mism)} "
                         f"(bonds between unrecorded atoms); {int(cpth['approx'].sum())} pathways touch atoms of "
                         "fragments present in the first frame that are not EC / FSI / PF6 (approx)"))
        gas = float((cpth["final_category"] == "CO gas (released)").mean())
        rows.append(_row("co_final", "OK", f"final products: " + ", ".join(
            f"{k} {v}" for k, v in cpth["final_category"].value_counts().items()) + f"; CO gas share {gas:.2f}"))
    for _, x in D.get("xps", pd.DataFrame()).iterrows():
        p = x.get("p_value", np.nan)
        rows.append(_row(f"depth_order[{x['group']}]", "OK" if x["identical"] else "WARN",
                         f"simulated {x['simulated_order_inner_to_outer']} / reference {x['xps_order_inner_to_outer']}"
                         f" / tau_b {x['kendall_tau_b']:.2f}, p {p:.3g}, n {int(x['n_species'])}, discordant pairs "
                         f"{int(x['n_discordant_pairs'])} (n = 5: only tau = 1 gives p < 0.05)"))
    disc = D.get("disc", pd.DataFrame())
    if len(disc):
        weak = []
        for _, r in disc.iterrows():
            v = abs(r["value"]) if np.isfinite(r["value"]) else np.nan
            thr = 0.147 if r["statistic"] == "Cliff delta" else (0.1 if r["statistic"] == "Cramer V" else None)
            if thr is not None and (not np.isfinite(v) or v < thr):
                weak.append(f"{r['panel']} ({r['comparison']}: {r['statistic']} {r['value']:.2f})")
        rows.append(_row("panel_discrimination", "OK" if not weak else "WARN",
                         ("every Fig 5 panel separates its categories (Cramer V >= 0.1, |Cliff delta| >= 0.147)"
                          if not weak else "weak: " + "; ".join(weak)) + " (p5_discrimination.csv)"))
    pg = D.get("profiles_group", pd.DataFrame())
    gs = sorted(set(pg["group"])) if len(pg) else []
    want = sorted({r["group"] for r in results})
    rows.append(_row("fig4_by_electrolyte", "OK" if set(want) <= set(gs) else "WARN",
                     f"mean profiles for {len(gs)} of {len(want)} electrolytes"))
    rows.append(_row("dft_c3", "OK" if c3[0] == "verified" else "WARN", f"{c3[0]}: {c3[1]}"))
    snap = os.path.join(figdir or "", "source_data", "paper", "p3a_snapshots.csv")
    rows.append(_row("snapshots", "OK" if os.path.isfile(snap) else "WARN", snap))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(out, "paper_checks.csv"), index=False)
    _report(R, S, disc, out, pc)
    _figure(S, ZS, ec, D, out)
    n = Counter(R["status"])
    print(f"[diagnostics] {n.get('OK', 0)} OK, {n.get('WARN', 0)} WARN, {n.get('FAIL', 0)} FAIL -> {out}")
    return R


def _md(df):
    if df is None or not len(df):
        return "none"
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join((f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v)) for v in r) + " |")
    return "\n".join(out)


def _report(R, S, disc, out, pc):
    L = ["# Diagnostics of the paper step", "", "| check | status | detail |", "|---|---|---|"]
    for _, r in R.iterrows():
        L.append(f"| {r['check']} | {r['status']} | {str(r['detail']).replace('|', '/')} |")
    L += ["", "## Discrimination of the Fig 5 panels", "", _md(disc), "",
          "Cramer V: 0.1 weak, 0.3 moderate, 0.5 strong; Cliff delta: |0.147| small, |0.33| medium, |0.474| large.", "",
          "## Path counts vs persistence threshold", "", _md(S), "",
          f"Definitions: persist_ps = {pc['persist_ps']} ps, coincide_ps = {pc['coincide_ps']} ps; see "
          "sei_post/paper/analysis.py; clock: docs/TIME_CLOCK.md."]
    with open(os.path.join(out, "paper_diagnostics.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def _figure(S, ZS, ec, D, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(1, 4, figsize=(9.6, 2.2))
    if len(S):
        s0 = S[S["coincide_ps"] == S["coincide_ps"].min()]
        x = np.arange(len(s0))
        ax[0].bar(x - 0.2, s0[A.PATH_ACYL], 0.4, color="#C23B2B", label="acyl")
        ax[0].bar(x + 0.2, s0[A.PATH_ALKYL], 0.4, color="#2B4C9B", label="alkyl")
        ax[0].set_xticks(x)
        ax[0].set_xticklabels([f"{v:g}" for v in s0["persist_ps"]], fontsize=6)
        ax[0].set_xlabel("persist_ps", fontsize=6)
        ax[0].set_ylabel("ring openings", fontsize=6)
        ax[0].legend(fontsize=5, frameon=False)
    if len(ZS):
        for c, d in ZS.groupby("case"):
            ax[1].plot(d["t"], d["z_surf"] - d["z_surf"].iloc[0], lw=0.5)
        ax[1].set_xlabel("MD time (ps)", fontsize=6)
        ax[1].set_ylabel("z_surf drift (A)", fontsize=6)
    if len(ec) and "kind" in ec:
        k = Counter(ec[ec["opened"].astype(bool)]["kind"].dropna())
        ax[2].bar(range(len(k)), list(k.values()), color="#8FA6C8")
        ax[2].set_xticks(range(len(k)))
        ax[2].set_xticklabels(list(k), fontsize=5, rotation=20)
        ax[2].set_ylabel("ring openings by kind", fontsize=6)
    cv = D.get("clock_case_curves", pd.DataFrame())
    if len(cv):
        a = ax[3]
        cols = {}
        for (g, c), d in cv.groupby(["group", "case"], sort=False):
            cols.setdefault(g, f"C{len(cols)}")
            a.plot(d["u_clock"], d["z_sei_A"], lw=0.5, color=cols[g], label=g if g not in a.get_legend_handles_labels()[1]
                   else None)
        a.set_xlabel("log10(1 + MD + kMC time / ps)", fontsize=6)
        a.set_ylabel("z_sei (A), every trajectory", fontsize=6)
        a.legend(fontsize=4.5, frameon=False)
    for a in ax:
        a.tick_params(labelsize=5)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "FigD_paper_checks.png"), dpi=300)
    fig.savefig(os.path.join(out, "FigD_paper_checks.pdf"))
    plt.close(fig)
