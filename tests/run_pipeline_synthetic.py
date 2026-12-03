"""End-to-end test of the whole sei_post pipeline on synthetic trajectories (geometry only, no physics).

    python tests/run_pipeline_synthetic.py [work_dir]

Writes 4 synthetic cases (tests/paper_selftest/gen.py), runs `python -m sei_post` twice (the second run from the
caches, the situation in which v6.24 lost every class and 2D structure), then checks: species classes stable between
the runs, organic species drawn as structures, the old IDs of the lock binding, YAML IDs and charge overrides
resolved, MD + kMC clock in the tables (kMC tau added), the merged Fig06, the paper figures and no FAIL line.
"""
import csv
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
YAML = """output_dir: out
workers: 2
formats: [png]
group_order: [LiFSI, LiPF6, "LiFSI:LiPF6"]
groups:
  LiFSI: [data/FSI_1, data/FSI_2]
  LiPF6: [data/PF6_1]
  "LiFSI:LiPF6": [data/MIX_1]
network:
  force_ids: [O2]
  charge_overrides: {I2: x-}
  text_only_classes: [inorganic, gas]
species_ids: {enabled: true, prefix: "ID-", pad: 3, compact: true}
paper: {with_all: true, workers: 1, final_window_ps: 10.0}
"""


def run(work, args):
    env = {**os.environ, "PYTHONPATH": ROOT + os.pathsep + os.environ.get("PYTHONPATH", "")}
    p = subprocess.run([sys.executable, "-m", "sei_post", "-i", "t.yaml"] + args, cwd=work, env=env,
                       capture_output=True, text=True)
    return p.stdout + p.stderr


def rows(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main():
    work = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "pipeline_test")
    os.makedirs(work, exist_ok=True)
    env = {**os.environ, "SEI_POST_PARENT": ROOT}
    subprocess.run([sys.executable, os.path.join(ROOT, "tests", "paper_selftest", "gen.py"),
                    os.path.join(work, "data")], env=env, check=True, capture_output=True)
    with open(os.path.join(work, "t.yaml"), "w") as fh:
        fh.write(YAML)
    log1 = run(work, [])
    reg1 = {r["key"]: r["class"] for r in rows(os.path.join(work, "out", "species_registry.csv"))}
    log2 = run(work, ["--only", "network,paper"])
    reg2 = rows(os.path.join(work, "out", "species_registry.csv"))
    fig = os.path.join(work, "out", "figures")
    dep = rows(os.path.join(fig, "Fig3_network_all_depiction_check.csv"))
    cc = rows(os.path.join(fig, "source_data", "paper", "p3_clock_cases.csv"))
    ov = rows(os.path.join(work, "out", "cases_overview.csv"))
    yr = rows(os.path.join(work, "out", "source_data", "yaml_id_resolution.csv"))
    checks = [
        ("classes identical in the cached rerun", {r["key"]: r["class"] for r in reg2} == reg1),
        ("no species 'inorganic' because of an ID-... old ID",
         all(r["class"] == "precursor" for r in reg2 if r["old_id"].startswith("P"))),
        ("organic / precursor species drawn as structures",
         all(r["drawn_as_text"] == "False" for r in dep if r["class"] in ("organic", "precursor", "intermediate"))),
        ("YAML force_ids O2 resolved through the lock", any(r["yaml_id"] == "O2" and r["resolved_by"] == "lock"
                                                            for r in yr)),
        ("charge override I2 in the registry", any(r["old_id"] == "I2" and r["charge"] == "x-" for r in reg2)),
        ("clock: MD + kMC time = MD time + tau (3.2 ns)",
         all(abs(float(r["md_kmc_time_ps"]) - float(r["md_time_ps"]) - 3200.0) < 1.0 for r in ov)),
        ("paper clock table", len(cc) > 0),
        ("merged Fig06 written", os.path.isfile(os.path.join(fig, "Fig06_ensemble_sei_growth.png"))),
        ("Fig07 no longer written", not os.path.isfile(os.path.join(fig, "Fig07_ensemble_species_position.png"))),
        ("PaperFig3_growth written", os.path.isfile(os.path.join(fig, "paper", "PaperFig3_growth.png"))),
        ("lock: charge and display filled", all(r.get("charge") not in (None,) and r.get("display") in
                                               ("structure", "formula") for r in rows(os.path.join(work,
                                                                                                    "species_ids_lock.csv")))),
        ("F- labelled with its charge", any(r["formula"] == "F" and r["charge"] == "-1" for r in reg2)),
        ("C3O-like H-free small species drawn as formula",
         all(r["drawn_as_text"] == "True" for r in dep if r["key"].split("#")[0] in ("CO", "C", "O", "F", "CO3"))),
        ("JACS widths of all figures", all("NOT JACS" not in r["class"]
                                           for r in rows(os.path.join(fig, "figure_size_check.csv"))
                                           if not r["figure"].startswith(("Fig3U_all_all", "FigS1b")))),
        ("Fig06 a from the PaperFig3b table", "PaperFig3b (same table" in
         open(os.path.join(fig, "Fig06_ensemble_sei_growth_notes.txt")).read()),
        ("Fig3_network_designed written", os.path.isfile(os.path.join(fig, "Fig3_network_designed.png"))),
        ("Fig3U key products clear variant written",
         os.path.isfile(os.path.join(fig, "Fig3U_all_key_products_clear.png"))),
        ("RDF windows carry the MD + kMC time", "window_mid_clock_ps" in
         open(os.path.join(fig, "source_data", "rdf_snapshot_summary.csv")).readline()),
        ("SEI zones are thirds of z_sei (paper p4_zones.csv)", all(
            str(r["method"]).startswith("thirds") and abs(float(r["z1_A"]) - float(r["z_sei_A"]) / 3) < 1e-3
            for r in rows(os.path.join(fig, "source_data", "paper", "p4_zones.csv")) if r.get("z1_A") not in ("", None))),
        ("Fig 5a scheme: first products drawn (paper figure written)",
         os.path.isfile(os.path.join(fig, "paper", "panels", "PaperFig5a.png"))),
        ("SI opening-height figure written", os.path.isfile(os.path.join(fig, "paper", "SI", "SI_PaperFig5d_opening_height.png"))),
        ("no FAIL in the logs", "[FAIL]" not in log1 + log2 and "Traceback" not in log1 + log2),
    ]
    bad = 0
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        bad += not ok
    print(f"{len(checks) - bad}/{len(checks)} PASS")
    if bad:
        print(log1[-3000:], log2[-3000:])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
