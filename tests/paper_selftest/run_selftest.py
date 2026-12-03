"""Self-test of sei_post.paper on synthetic trajectories with KNOWN events (no physics, geometry only).

  python tests/paper_selftest/run_selftest.py [workdir]

gen.py writes 4 small cases (LiFSI x2, LiPF6, LiFSI:LiPF6), each with two simulator stages and one kMC step, in
which chosen EC ring bonds are broken at chosen times (acyl C-O or alkyl O-C), one carbonyl C becomes CO, is moved to
the Li surface and deoxygenated, and one F leaves an anion. fake_main.py builds a minimal stand-in of the main
analysis; the paper step then runs end to end and the detected events are compared with the plan:
  ring openings: acyl 14, alkyl 6, mixed 0 (LiFSI 7:3, LiPF6 3:1, mix 4:2); two openings across the kMC step;
  CO formed 4, deoxygenated 4; inner O2- and C originate from the EC carbonyl.
v6.24: MD + kMC clock tables, CO evolution (C and O), the new figures (PaperFig3_growth, PaperFig4a_by_electrolyte, five-panel Fig 5),
depth / discrimination tables, stage logs and diagnostics. PASS / FAIL per check; exit code 1 on any FAIL.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("SEI_POST_PARENT", os.path.abspath(os.path.join(HERE, "..", ".."))))
sys.path.insert(0, HERE)


def main():
    work = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "paper_selftest_work")
    data = os.path.join(work, "data")
    if not os.path.isdir(data):
        subprocess.check_call([sys.executable, os.path.join(HERE, "gen.py"), data])
    from fake_main import CFG, analyse
    results = [analyse(f"{data}/FSI_1", "LiFSI"), analyse(f"{data}/FSI_2", "LiFSI"),
               analyse(f"{data}/PF6_1", "LiPF6"), analyse(f"{data}/MIX_1", "LiFSI:LiPF6")]
    cfg = dict(CFG)
    cfg.update(output_dir=os.path.join(work, "out"), config_path=os.path.join(work, "x.yaml"))
    cfg["paper"] = {"persist_ps": 0.5, "workers": 1, "final_window_ps": 10.0}
    from sei_post.paper.run import run_paper
    figdir = os.path.join(cfg["output_dir"], "figures")
    D = run_paper(results, cfg, figdir, rebuild=True)
    n = D["numbers"]
    RO = n.get("ring_opening", {})
    ro = RO.get("all", {})
    g = lambda grp, k: RO.get(grp, {}).get(k)
    checks = [("acyl openings == 14", ro.get("acyl_total") == 14),
              ("alkyl openings == 6", ro.get("alkyl_total") == 6),
              ("mixed == 0", ro.get("mixed_total") == 0),
              ("acyl dominant in 4/4", ro.get("trajectories_acyl_dominant") == 4),
              ("CO formed == 4", ro.get("CO_formed") == 4),
              ("CO deoxygenated == 4", ro.get("CO_deoxygenated") == 4),
              ("LiFSI acyl:alkyl = 7:3", (g("LiFSI", "acyl_total"), g("LiFSI", "alkyl_total")) == (7, 3)),
              ("LiPF6 acyl:alkyl = 3:1", (g("LiPF6", "acyl_total"), g("LiPF6", "alkyl_total")) == (3, 1)),
              ("LiFSI:LiPF6 acyl:alkyl = 4:2", (g("LiFSI:LiPF6", "acyl_total"), g("LiFSI:LiPF6", "alkyl_total")) == (4, 2)),
              ("inner O2- from EC:Oc", set(n.get("inner_O2-_origin", {})) == {"EC:Oc"}),
              ("inner C from EC:Cc", set(n.get("inner_C_origin", {})) == {"EC:Cc"})]
    ec = D["ec"]
    k = ec[ec["opened"]]["kind"].value_counts().to_dict()
    checks.append(("SI/SI_PaperFig5d_opening_height.png written", os.path.isfile(os.path.join(figdir, "paper", "SI", "SI_PaperFig5d_opening_height.png"))))
    checks.append(("2 openings across the kMC step", k.get("stage_boundary", 0) == 2))
    checks.append(("every opened EC has an opening zone", ec[ec["opened"]]["zone_open"].notna().all()))
    paper = os.path.join(figdir, "paper")
    for f in ("PaperFig3_growth.png", "PaperFig4_stratification.png", "PaperFig4a_by_electrolyte.png",
              "PaperFig5_carbonyl_first.png", "SI/SI_PaperFig_CO_evolution.png"):
        checks.append((f"{f} written", os.path.isfile(os.path.join(paper, f))))
    for f in ("PaperFig3a.png", "PaperFig3b.png", "PaperFig3c.png", "PaperFig5a.png", "PaperFig5b.png"):
        checks.append((f"panels/{f} written", os.path.isfile(os.path.join(paper, "panels", f))))
    checks.append(("no stage figures", not any("stage" in f or "_cycle" in f or "_phase" in f
                                                for f in os.listdir(paper))))
    co = n.get("co_evolution", {})
    checks.append(("CO evolution: 4 CO followed", co.get("n_CO") == 4))
    checks.append(("CO evolution: all C end as carbide C", co.get("final", {}) == {"C (carbide)": 4}))
    checks.append(("CO evolution: all O end as O2- (O counted too)", co.get("final_O", {}) == {"O2- (Li2O)": 4}))
    checks.append(("CO evolution: pathway CO -> C (carbide)", co.get("top_pathways", {}).get("CO \u2192 C (carbide)") == 4))
    import pandas as pd
    src = os.path.join(figdir, "source_data", "paper")
    cs = pd.read_csv(os.path.join(src, "p3_clock_series.csv"))
    th = cs[cs["quantity"] == "SEI thickness"]
    checks.append(("clock: LiFSI (2 trajectories) has a group curve", "LiFSI" in set(th["group"])))
    checks.append(("clock: single-trajectory groups have no group curve", not ({"LiPF6", "LiFSI:LiPF6"} & set(th["group"]))))
    cc = pd.read_csv(os.path.join(src, "p3_clock_cases.csv"))
    fs1 = cc[(cc["case"] == "FSI_1") & (cc["quantity"] == "SEI thickness")]
    checks.append(("clock: kMC tau 3.2 ns added (FSI_1 ends at MD end + 3200 ps)",
                   len(fs1) and abs(fs1["t_clock_end_ps"].iloc[0] - fs1["t_md_end_ps"].iloc[0] - 3200.0) < 1.0))
    checks.append(("clock: curves start at t = 0", th["u_clock"].min() == 0.0))
    checks.append(("Fig 5e: opening times on the clock", "t_open_clock_ps" in pd.read_csv(os.path.join(src, "p5a_ec_molecules.csv"))))
    sn = pd.read_csv(os.path.join(src, "p3a_snapshots.csv"))
    checks.append(("snapshots carry the clock time", "t_clock_ps" in sn and sn["t_clock_ps"].notna().all()))
    for t in ("p0_case_roles.csv", "p3_clock_series.csv", "p3_clock_cases.csv", "p3_clock_case_curves.csv",
              "p4_zones_groups.csv", "p4b_xps_order.csv", "p5b_depth_pooled.csv", "p5b_depth_summary.csv",
              "p5_discrimination.csv", "pC_co_states.csv", "pC_co_paths.csv", "pC_atoms.csv", "pC_pathways.csv",
              "pC_flow.csv", "pC_final.csv"):
        checks.append((f"{t} written", os.path.isfile(os.path.join(src, t))))
    a = pd.read_csv(os.path.join(src, "p5b_depth_pooled.csv"))
    a = a[a["group"] == "all"]
    checks.append(("pooled depth counts = 14 acyl / 6 alkyl", (int(a["acyl"].sum()), int(a["alkyl"].sum())) == (14, 6)))
    xp = pd.read_csv(os.path.join(src, "p4b_xps_order.csv"))
    checks.append(("depth order table has tau_b, p, n", {"kendall_tau_b", "p_value", "n_species"} <= set(xp.columns)))
    logs = os.path.join(figdir, "paper_logs")
    for f in ("FSI_1/sei_boundary.tsv", "FSI_1/bond_changes.tsv.gz", "FSI_1/timeline.md",
              "FSI_1/reaction_events.tsv", "FSI_1/ec_molecules.tsv", "decisions.log",
              "evolution_summary.md", "ec_by_electrolyte.tsv", "run_manifest.json", "FSI_1/co_evolution.tsv",
              "co_evolution.md"):
        checks.append((f"log {f}", os.path.isfile(os.path.join(logs, f))))
    diag = os.path.join(figdir, "paper_diagnostics")
    for f in ("paper_checks.csv", "paper_diagnostics.md", "path_sensitivity.csv",
              "FigD_paper_checks.png"):
        checks.append((f"diagnostics {f}", os.path.isfile(os.path.join(diag, f))))
    ck = pd.read_csv(os.path.join(diag, "paper_checks.csv"))
    for c in ("panel_discrimination", "fig4_by_electrolyte", "co_rebuild", "clock_kmc[FSI_1]", "clock_tail[LiFSI]",
              "clock_outlier[LiFSI]"):
        checks.append((f"check {c} present", c in set(ck["check"])))
    checks.append(("no FAIL in diagnostics", not (ck["status"] == "FAIL").any()))
    bad = 0
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        bad += not ok
    print(f"{len(checks) - bad}/{len(checks)} PASS")
    print(json.dumps(ro, default=float))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
