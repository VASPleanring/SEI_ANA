"""Command line of the paper step.

  python -m sei_post.paper -i sei_batch_input.yaml               full paper step from the per-case caches of the main
                                                                  analysis (run python -m sei_post -i ... first)
  python -m sei_post.paper -i sei_batch_input.yaml --rebuild      redo the atom-level pass and the DFT exports
  python -m sei_post.paper -s <output_dir> [-i yaml] --plot-only  redraw Figures 3-5 from source_data/paper only
  python -m sei_post.paper -i sei_batch_input.yaml --diagnose-only  checks only (atom pass from its cache)
The same step runs inside the main program with: python -m sei_post -i sei_batch_input.yaml --only paper
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys


def load_results(cfg):
    from ..io import build_cases
    cases, missing = build_cases(cfg)
    for m in missing:
        print(f"[skip] no trajectories under {m}")
    cache = os.path.join(cfg["output_dir"], "cache")
    out = []
    for c in cases:
        p = os.path.join(cache, f"{c['name']}.pkl")
        if not os.path.isfile(p):
            print(f"[missing] {c['name']}: no cache {p} (run python -m sei_post -i <yaml> first)")
            continue
        with open(p, "rb") as fh:
            r = pickle.load(fh)
        if os.path.normpath(str(r.get("root", ""))) != os.path.normpath(c["root"]):
            print(f"[FAIL] cache {p} belongs to {r.get('root')}, not {c['root']}")
            continue
        r["name"], r["group"] = c["name"], c["group"]
        out.append(r)
    try:
        from ..energy_align import align_energies
        align_energies(out, cfg)
    except Exception:
        pass
    return out


def _cfg(path):
    from ..config import load_config
    cfg = load_config(path)
    if not cfg.get("paper"):
        try:
            import yaml
            data = yaml.safe_load(open(path, encoding="utf-8")) or {}
            if isinstance(data.get("paper"), dict):
                cfg["paper"] = data["paper"]
        except Exception:
            pass
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sei_post.paper")
    ap.add_argument("-i", "--input", help="YAML of the main analysis")
    ap.add_argument("-s", "--sei-output", help="output_dir of the main analysis (for --plot-only)")
    ap.add_argument("--rebuild", action="store_true", help="redo the atom-level pass")
    ap.add_argument("--plot-only", action="store_true", help="redraw from source_data/paper")
    ap.add_argument("--diagnose-only", action="store_true", help="checks only")
    a = ap.parse_args(argv)
    if a.plot_only:
        base = a.sei_output
        if not base and a.input:
            base = _cfg(a.input)["output_dir"]
        if not base:
            ap.error("--plot-only needs -s <output_dir> or -i <yaml>")
        figdir = os.path.join(base, "figures")
        ctxp = os.path.join(figdir, "paper", "paper_figure_context.json")
        if not os.path.isfile(ctxp):
            sys.exit(f"[error] {ctxp} not found: run the paper step once")
        ctx = json.load(open(ctxp))
        from .settings import paper_config
        cfg = _cfg(a.input) if a.input else {}
        ctx["pc"] = paper_config(cfg)
        from .dft import read_results
        ctx["dft"] = read_results(ctx["pc"], cfg.get("config_path"))
        from .figs import draw_all
        draw_all(os.path.join(figdir, "source_data", "paper"), os.path.join(figdir, "paper"), ctx)
        return 0
    if not a.input:
        ap.error("-i <yaml> required")
    cfg = _cfg(a.input)
    results = load_results(cfg)
    if not results:
        sys.exit("[error] no analysed case")
    figdir = os.path.join(cfg["output_dir"], "figures")
    if a.diagnose_only:
        from ..events_qc import mark_reversals, rejudge_boundaries
        rejudge_boundaries(results, cfg)
        mark_reversals(results, cfg)
        from .dft import decide_c3, read_results
        from .diagnostics import run_diagnostics
        from .run import _groups
        from .settings import paper_config
        from .tables import build_tables
        from .track import run_tracks
        pc = paper_config(cfg)
        tracks = run_tracks(results, cfg)
        D = build_tables(results, tracks, cfg, pc, os.path.join(figdir, "source_data", "paper"), _groups(results, cfg))
        run_diagnostics(results, tracks, D, pc, decide_c3(pc, read_results(pc, cfg.get("config_path"))),
                        os.path.join(figdir, "paper_diagnostics"), figdir)
        return 0
    from .run import run_paper
    run_paper(results, cfg, figdir, rebuild=a.rebuild)
    return 0


if __name__ == "__main__":
    sys.exit(main())
