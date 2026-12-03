"""Assemble the unified species registry, the source-data tables, every figure and SUMMARY.md.

Order matters: the registry (with the user's species dictionary) is built first, and EVERY
table and figure afterwards takes its IDs, formulas, charges and classes from it.
"""
from __future__ import annotations

import csv
import os
import traceback
from collections import defaultdict

import numpy as np
import pandas as pd

from .clock import ck1
from .export import export_all
from .registry import HAS_RDKIT, Registry

FIG_STEPS = ("cases", "species", "network", "ensemble", "si", "rdf", "order", "compare", "lattice", "union", "paper")


def _write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def _tag(g):
    return g.replace(":", "-").replace("(", "").replace(")", "")


def _run(name, fn, *a):
    try:
        return fn(*a)
    except Exception:
        print(f"[FAIL] figure step '{name}'\n{traceback.format_exc()}")
        return None


def _stage_edges(results, cfg):
    """Reaction stages on the MD + kMC clock (v6.25): the MD-time edges below, each mapped to the clock (median over
    the cases), because every time stamp of the figures is a clock time."""
    from .clock import ck_global
    e = _stage_edges_md(results, cfg)
    out = []
    for x in e:
        v = ck_global(x)
        if not out or v > out[-1]:
            out.append(v)
    return out if len(out) >= 2 else e


def _stage_edges_md(results, cfg):
    """Reaction stages = the n_windows time windows [0, W] of the ensemble figures, from ALL cases."""
    st_ = cfg.get("reaction_stages_ps")
    if st_:                                              # v6.14: explicit stages, default 0-120 ps, 0.12-1 ns, > 1 ns
        tend_ = max((max((f["t_end"] for f in r.get("files", [])), default=0.0) for r in results), default=0.0)
        e_ = []
        for x in st_:
            v = float(x) if x is not None else max(tend_, (e_[-1] if e_ else 0.0) + 1.0)
            if not e_ or v > e_[-1]:
                e_.append(v)
        if len(e_) >= 2:
            return e_
    wc = cfg.get("windows") or {}
    tend = sorted((max((f["t_end"] for f in r.get("files", [])), default=0.0) for r in results), reverse=True)
    if wc.get("end_ps"):
        w_end = float(wc["end_ps"])
    else:
        w_end = float(tend[min(int(wc.get("min_final_cases", 4)), len(tend)) - 1]) if tend else 1.0
    return list(np.linspace(0.0, w_end, int(wc.get("n_windows", 4)) + 1))


def make_report(results, cfg, steps=FIG_STEPS):
    out = cfg["output_dir"]
    figdir = os.path.join(out, "figures")
    src = os.path.join(out, "source_data")
    os.makedirs(figdir, exist_ok=True)
    from .plots import style as _style
    _style.FORMATS[:] = list(cfg.get("formats") or ["png", "pdf"])
    from .plots import depict as _depict                 # v6.13: bond width / label weight of every 2D structure
    _ncfg_ = cfg.get("network") or {}
    _depict.BOND_LW = float(_ncfg_.get("bond_lw_pt", 0.9))
    _depict.ATOM_LABEL_WEIGHT = "bold" if _ncfg_.get("atom_label_bold", True) else "normal"
    _style.STAGE_LINES[:] = ([float(x) for x in (cfg.get("reaction_stages_ps") or [])[1:] if x is not None
                              and float(x) > 0] if cfg.get("stage_lines", False) else [])    # v6.25: off
    seen_, uniq_ = set(), []
    for r in results:                                   # one result per case path, whatever the caller passed
        key_ = (r["group"], r["name"], os.path.normpath(str(r.get("root", ""))))
        if key_ in seen_:
            print(f"[FAIL] duplicated case result {r['group']}:{r['name']} left out")
            continue
        seen_.add(key_)
        uniq_.append(r)
    results = uniq_
    from .clock import register as _register_clock     # v6.25: MD + kMC clock of every case (time stamps)
    _register_clock(results)
    from .energy_align import align_energies             # one energy basis for all cases (D3 removed from MD+kMC)
    align_energies(results, cfg)
    from .plots.fig_energy_align import figure_energy_alignment
    _run("energy alignment figure", figure_energy_alignment, figdir, cfg)
    groups = defaultdict(list)
    for r in results:
        groups[r["group"]].append(r)
    names = ([g for g in cfg["group_order"] if g in groups] +
             sorted(g for g in groups if g not in cfg["group_order"]))

    # ---- 1. one species registry for everything
    reg = Registry(results, cfg)
    from .species_renumber import renumber_species        # v6.14: species 1, 2, 3, ...; old IDs kept
    renumber_species(reg, cfg, out)
    reg.export(os.path.join(out, "species_registry.csv"))
    print(f"[info] {len(reg.ids)} distinct species; depiction backend: "
          f"{'RDKit' if HAS_RDKIT else 'projected 3D geometry'}")
    reg_rows = {k: {"id": reg.id(k), "formula": reg.formula(k), "class": reg.cls(k),
                    "charge": reg.charge(k)} for k in reg.ids}

    rows = []
    for g in names:
        for r in groups[g]:
            f, k = r["frames"], r["kmc"]
            rows.append([g, r["name"], len(r["md_files"]), len(f.get("t", [])),
                         round(float(f["t"][-1]), 1) if len(f.get("t", [])) else 0,
                         round(ck1(r["name"], f["t"][-1]), 1) if len(f.get("t", [])) else 0,
                         len(r["events"]), len(k["kmc_events"]), len(k["channels"]),
                         "yes" if r.get("transport") else "no", round(r.get("wall_s", 0))])
    _write_csv(os.path.join(out, "cases_overview.csv"),
               ["group", "case", "n_md_files", "n_frames", "md_time_ps", "md_kmc_time_ps", "n_reaction_events",
                "n_kmc_events", "n_neb_channels", "transport_traj", "analysis_wall_s"], rows)

    # ---- 2. source data (every number of every figure)
    from .events_qc import mark_reversals, rejudge_boundaries, write_event_qc
    rejudge_boundaries(results, cfg)                     # restart jumps from the stored statistics
    ev_rows, ev_lags = mark_reversals(results, cfg)      # flag A->B->A pairs before export
    export_all(results, reg_rows, src, cfg)
    n_rev, n_ev = write_event_qc(ev_rows, ev_lags, src)
    print(f"[events] {n_rev} of {n_ev} events ({100 * n_rev / max(n_ev, 1):.1f} %) are reversed within the "
          "flicker window; flagged in events.csv, excluded from branching (Fig06d)")

    # ---- 3. figures (every panel reads source_data/*.csv only)
    from .plots.fig_network import figure_network
    from .plots.fig_gallery import figure_gallery, heatmap_keys
    shown = []
    from .io import case_mode
    case_dirs, case_modes, idx_rows = {}, {}, []
    for r in results:                              # case figure folder = last three levels of the case path
        parts = [x for x in os.path.normpath(r["root"]).split(os.sep) if x]
        name = "__".join(parts[-3:])
        if not r["name"].endswith(parts[-1]):      # case given as a single trajectory file
            name += "__" + r["name"]
        base_, k_ = name, 2
        while name in case_dirs.values():           # never two cases in one folder
            name, k_ = f"{base_}__{k_}", k_ + 1
        case_dirs[r["name"]], case_modes[r["name"]] = name, case_mode(r)
        idx_rows.append([r["group"], r["name"], case_modes[r["name"]], r["root"], os.path.join("cases", name)])
    os.makedirs(os.path.join(figdir, "source_data"), exist_ok=True)
    with open(os.path.join(figdir, "source_data", "cases_index.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["group", "case", "method", "case_path", "figure_folder"])
        wr.writerows(idx_rows)
    if "cases" in steps:
        from .plots import fig_case
        _run("cases", fig_case.draw, src, figdir, {**cfg, "_case_dirs": case_dirs, "_case_modes": case_modes})
    forced = [str(x).strip() for x in ((cfg.get("network") or {}).get("force_ids") or [])]
    if forced:
        from .species_dictionary import requested_status
        req = requested_status(reg, forced)
        _write_csv(os.path.join(src, "requested_species_status.csv"), ["id", "formula", "status", "detail"], req)
        print("[requested species] status over all cases:")
        for r in req:
            print(f"  {r[0]:>6}  {r[2]:<18} {r[1]:<12} {r[3]}")
        miss = [r[0] for r in req if r[2] != "FOUND"]
        if miss:
            print("[requested species] NOT FOUND in the trajectories: " + ", ".join(miss))
    if "network" in steps:
        cfg = {**cfg, "_stage_edges": _stage_edges(results, cfg)}
        print("[network] reaction stages (MD + kMC ps): " + ", ".join(
            f"{i + 1}: {a:.0f}-{b:.0f}" for i, (a, b) in enumerate(zip(cfg["_stage_edges"][:-1], cfg["_stage_edges"][1:]))))
        f3_ = dict((cfg.get("network") or {}).get("fig3_all") or {})      # v6.16: settings of Fig3_network_all only
        n3_ = {**(cfg.get("network") or {}), **{k: v for k, v in f3_.items() if k != "hide_ids"}}
        n3_["hide_ids"] = list((cfg.get("network") or {}).get("hide_ids") or []) + list(f3_.get("hide_ids") or [])
        from .plots import fig_gap_wide  # noqa: F401  v6.17: wider first four column gaps (wraps _col_gaps)
        _bl_ = _depict.BOND_LW
        if f3_.get("bond_lw_pt"):                        # v6.17: bond width of Fig3_network_all only
            _depict.BOND_LW = float(f3_["bond_lw_pt"])
        _pg_ = str(n3_.get("page", "free")).lower()             # v6.18: A4 page presets of Fig3_network_all
        if _pg_ in ("a4_landscape", "a4_portrait"):
            n3_["width_mm"], n3_["max_height_mm"] = (247.0, 183.0) if _pg_ == "a4_landscape" else (183.0, 247.0)
        if f3_.get("atom_label_bold") is not None:
            _depict.ATOM_LABEL_WEIGHT = "bold" if f3_.get("atom_label_bold") else "normal"
        shown += _run("network all", figure_network, "all", f3_.get("title", "all cases"),
                      results, reg, {**cfg, "network": n3_}, figdir) or []
        if f3_.get("old_id_figure", True):                      # v6.18: the same figure with the dictionary IDs
            from .plots.fig_network_oldid import draw_oldid
            _run("network all (old IDs)", draw_oldid, results, reg, {**cfg, "network": n3_}, figdir)
        _depict.BOND_LW = _bl_
        # five designs of the same network (network.designs: A layered, B lanes, C radial, D Sankey, E routes)
        dz = (cfg.get("network") or {}).get("designs") or []
        if dz:
            from .plots.fig_network_designs import figure_designs
            _run("network designs", figure_designs, results, reg, cfg, figdir, tuple(dz))
        # the same content in other styles (network.styles): stage colours, formulas only, route atlas
        styles = {"stage": {"edge_color": "time", "stem_suffix": "_style_stage", "stage_time": "median",
                            "structure_scale": 1.35, "min_structure_scale": 1.35, "stage_alpha": (0.55, 0.35),
                            "edge_labels": "none"},
                  "compact": {"text_only_all": True, "stem_suffix": "_style_compact"}}
        for st in (cfg.get("network") or {}).get("styles") or []:
            if st in styles:
                cs = {**cfg, "network": {**(cfg.get("network") or {}), **styles[st]}}
                _run(f"network all ({st})", figure_network, "all", f"key cases (n = {len(results)})",
                     results, reg, cs, figdir)
            elif st == "routes":
                from .plots.fig_routes import figure_routes
                _run("network all (routes)", figure_routes, results, reg, cfg, figdir)
        scopes = (cfg.get("network") or {}).get("scopes", "groups")
        scope_list = names if scopes == "groups" else [g for g in (scopes or []) if g in groups]
        si = {**cfg, "network": {**cfg.get("network", {}), "panel_label": ""}}
        for g in scope_list:
            shown += _run(f"network {g}", figure_network, _tag(g), f"key cases, {g} (n = {len(groups[g])})",
                          groups[g], reg, si, figdir) or []
        from .plots.fig_requested import figure_requested
        _run("requested species evolution", figure_requested, results, reg, cfg, figdir)
    if "species" in steps:
        top = int((cfg.get("species") or {}).get("heatmap_top_n", 16))
        from .plots import fig_species
        _run("species heat map", fig_species.draw, src, figdir, cfg)
        _run("species key", figure_gallery, shown + heatmap_keys(reg, src, top), reg, figdir, cfg)
        _run("all mined species", figure_gallery, list(reg.sp), reg, figdir, cfg, None,
             "FigS1b_all_mined_species", 72)
    if "ensemble" in steps:
        from .plots import fig_ensemble
        _run("ensemble", fig_ensemble.draw, src, figdir, cfg)
    if "si" in steps:
        from .plots import fig_si
        _run("SI", fig_si.draw, src, figdir, cfg)
    if "compare" in steps:
        from .plots.fig_compare import figure_compare
        _run("MD vs MD+kMC", figure_compare, results, reg, cfg, figdir)
    if "rdf" in steps and (cfg.get("rdf_snapshots") or {}).get("enabled", True):
        from .plots.fig_rdf_snap import figure_rdf
        from .rdf_snap import run_rdf
        try:
            run_rdf(results, cfg, figdir)
            _run("RDF snapshots", figure_rdf, figdir, cfg, names)
        except Exception:
            print("[fail] RDF snapshots")
            traceback.print_exc()
    legacy_ = bool((cfg.get("order_bop") or {}).get("legacy", False))
    if "order" in steps and (cfg.get("order_bop") or {}).get("enabled", True) and not legacy_:
        print("[order] Fig14 (polyhedron classification of 4-8 Li shells) is replaced by the step 'lattice' "
              "(Fig16); set order_bop.legacy: true to draw it as well")
    if "order" in steps and (cfg.get("order_bop") or {}).get("enabled", True) and legacy_:
        from .order_bop import run_order
        from .plots.fig_order import figure_order
        co = {**cfg, "_stage_edges": _stage_edges(results, cfg)}
        try:
            run_order(results, co, figdir)
            _run("order figures", figure_order, figdir, co, names)
        except Exception:
            print("[fail] order analysis")
            traceback.print_exc()

    if "lattice" in steps and (cfg.get("lattice") or {}).get("enabled", True):
        from .lattice import run_lattice
        from .plots.fig_lattice import figure_lattice
        try:
            run_lattice(results, cfg, figdir)
            _run("lattice figures", figure_lattice, figdir, cfg, names)
        except Exception:
            print("[fail] lattice analysis")
            traceback.print_exc()

    if ("union" in steps or "network" in steps) and (cfg.get("network_union") or {}).get("enabled", True):
        from .plots.fig_network_union import figure_union      # v6.13: union networks with reaction time
        cu_ = {**cfg, "_stage_edges": cfg.get("_stage_edges") or _stage_edges(results, cfg)}
        _run("union networks", figure_union, results, reg, cu_, figdir)

    if "paper" in steps and (tuple(steps) != tuple(FIG_STEPS) or (cfg.get("paper") or {}).get("with_all", False)):
        try:                                             # v6.19: Figures 3-5 of the manuscript (sei_post/paper)
            from .paper.run import run_paper
            run_paper(results, cfg, figdir)
        except Exception:
            print("[fail] paper step")
            traceback.print_exc()
    elif "paper" in steps:
        print("[paper] not run in a full run (paper.with_all: false); use --only paper or python -m sei_post.paper")

    _summary(names, groups, src, out, reg)


# ------------------------------------------------------------------------ summary
def _fmt(v):
    v = [float(x) for x in v if x is not None and np.isfinite(x)]
    if not v:
        return "n/a"
    if len(v) == 1:
        return f"{v[0]:.3g} (n=1)"
    return f"{np.mean(v):.3g} \u00b1 {np.std(v, ddof=1) / np.sqrt(len(v)):.2g} (n={len(v)})"


def _read(src, name):
    p = os.path.join(src, name)
    return pd.read_csv(p) if os.path.isfile(p) else pd.DataFrame()


def _summary(names, groups, src, out, reg):
    L = ["# SEI post-processing summary", "",
         "Values: mean \u00b1 SEM over independent cases (n = cases). Every number comes from "
         "source_data/*.csv; species IDs from species_registry.csv.", ""]
    ts, dif, ch = _read(src, "timeseries.csv"), _read(src, "diffusion.csv"), _read(src, "kmc_channels.csv")
    L += ["| group | MD time (ps) | precursor atoms left (%) | inorganic atoms (final) | "
          "organic atoms (final) | D, Li+ all (cm2 s-1) | alpha | selected NEB barrier (eV) |",
          "|---|---|---|---|---|---|---|---|"]
    for g in names:
        t_end, prec, inorg, org = [], [], [], []
        if not ts.empty:
            for _, d in ts[ts["group"] == g].groupby("case"):
                d = d.sort_values("t_ps")
                t_end.append(d["t_ps"].iloc[-1])
                p0 = d["n_precursor"].iloc[0]
                prec.append(100 * d["n_precursor"].iloc[-1] / p0 if p0 > 0 else np.nan)
                inorg.append(d["n_inorganic"].iloc[-1])
                org.append(d["n_organic"].iloc[-1])
        dd = dif[(dif["group"] == g) & (dif["population"] == "Li+ all")] if not dif.empty else dif
        bb = ch[(ch["group"] == g) & (ch["selected"] == 1)] if not ch.empty else ch
        L.append(f"| {g} | {_fmt(t_end)} | {_fmt(prec)} | {_fmt(inorg)} | {_fmt(org)} | "
                 f"{_fmt(dd['D_cm2_s']) if len(dd) else 'n/a'} | {_fmt(dd['alpha']) if len(dd) else 'n/a'} | "
                 f"{_fmt(bb.groupby('case')['barrier_eV'].median()) if len(bb) else 'n/a'} |")
    cut, win = _read(src, "rdf_cutoffs.csv"), _read(src, "windows.csv")
    if not cut.empty:
        L += ["", "First-shell cut-offs (first minimum of g(r) pooled over all windows and cases): " +
              ", ".join(f"Li\u2013{r.element} {r.r_c_A:.2f} \u00c5" for r in cut.itertuples())]
    if not win.empty:
        L += ["", "Time windows: " + "; ".join(f"{int(r.window)}: {r.start_ps:.0f}\u2013{r.end_ps:.0f} ps "
                                                 f"(n={int(r.n_cases)})" for r in win.itertuples())]
    rep = getattr(reg, "dict_report", None)
    if rep:
        st = pd.Series([r["status"] for r in rep["rows"]]).value_counts().to_dict()
        L += ["", f"Species dictionary: {st}. New rows: "
              f"{', '.join(r['Code_ID'] for r in rep['new_rows']) or 'none'} "
              f"(written to {os.path.basename(rep['updated_path']) if rep['updated_path'] else '-'}); "
              f"details in source_data/species_dictionary_match.csv and species_dictionary_check.txt."]
    L += ["", "Notes: D is an apparent diffusion coefficient from the fit window of one transport "
          "trajectory per case; alpha < 1 means sub-diffusive motion on that time scale. "
          "Perturbation/NEB/kMC steps are structural jumps without MD time; kMC time is reported "
          "separately (Fig11). Group curves are means on shared time bins; replicas are never "
          "extrapolated beyond their own length."]
    with open(os.path.join(out, "SUMMARY.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
