"""Command line entry:
    python -m sei_post -i sei_batch_input.yaml [-j 8] [--only network,species,ensemble,si] [--rebuild]
Per-case analysis is cached (output_dir/cache); figures-only re-runs take seconds."""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

from .case_analysis import analyze_case
from .config import load_config
from .io import build_cases

from .report import FIG_STEPS as STEPS


def _run(case, cfg, cache, rebuild):
    t = time.time()
    p = analyze_case(case, cfg, cache, rebuild)
    return case["name"], p, time.time() - t


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sei_post")
    ap.add_argument("-i", "--input", required=True, help="YAML with 'groups:' -> case directories")
    ap.add_argument("-o", "--output", default=None)
    ap.add_argument("-j", "--workers", type=int, default=None)
    ap.add_argument("--stride", type=int, default=None, help="analyse every n-th frame")
    ap.add_argument("--only", default="all", help="comma list of: " + ",".join(STEPS))
    ap.add_argument("--rebuild", action="store_true", help="ignore per-case caches")
    a = ap.parse_args(argv)

    cfg = load_config(a.input)
    if a.output:
        cfg["output_dir"] = a.output
    if a.workers:
        cfg["workers"] = a.workers
    if a.stride:
        cfg["frame_stride"] = a.stride
    steps = STEPS if a.only == "all" else tuple(s.strip() for s in a.only.split(","))
    out = cfg["output_dir"]
    cache = os.path.join(out, "cache")
    os.makedirs(out, exist_ok=True)

    cases, missing = build_cases(cfg)
    for m in missing:
        print(f"[skip] no trajectories/stage_*_md_*.extxyz under {m}")
    print(f"[info] {len(cases)} cases, workers={cfg['workers']}, frame_stride={cfg['frame_stride']}")
    for c in cases:
        print(f"[case] {c['group']:<14} {c['name']:<40} {c.get('mode', '?'):<7} {c['root']}")
    names_ = [c["name"] for c in cases]
    dup = sorted({n for n in names_ if names_.count(n) > 1})
    if dup:
        print(f"[error] case names are not unique: {dup}")
        return 1

    paths = {}
    if cfg["workers"] > 1 and len(cases) > 1:
        with ProcessPoolExecutor(max_workers=min(cfg["workers"], len(cases))) as ex:
            futs = {ex.submit(_run, c, cfg, cache, a.rebuild): c["name"] for c in cases}
            for f in as_completed(futs):
                try:
                    name, p, dt = f.result()
                    paths[name] = p
                    print(f"[done] {name}  ({dt:.0f} s)")
                except Exception:
                    print(f"[FAIL] {futs[f]}\n{traceback.format_exc()}")
    else:
        for c in cases:
            try:
                name, p, dt = _run(c, cfg, cache, a.rebuild)
                paths[name] = p
                print(f"[done] {name}  ({dt:.0f} s)")
            except Exception:
                print(f"[FAIL] {c['name']}\n{traceback.format_exc()}")
    if not paths:
        print("[error] no case analysed")
        return 1

    from .report import make_report
    results = []
    for c in cases:
        if c["name"] not in paths:
            print(f"[missing] {c['group']}: {c['name']} was not analysed ({c['root']})")
            continue
        with open(paths[c["name"]], "rb") as fh:
            r = pickle.load(fh)
        if os.path.normpath(str(r.get("root", ""))) != os.path.normpath(c["root"]):
            print(f"[FAIL] cache {paths[c['name']]} belongs to {r.get('root')}, not to {c['root']}: "
                  "case left out (run again with --rebuild)")
            continue
        r["name"], r["group"] = c["name"], c["group"]       # the YAML decides name and group, not the cache
        results.append(r)
    print(f"[info] {len(results)} of {len(cases)} case(s) in the report: "
          + ", ".join(f"{r['group']}:{r['name']}" for r in results))
    if len(results) != len(cases):
        print(f"[WARNING] only {len(results)} of {len(cases)} case(s) reach the figures and tables; "
              "see the [FAIL] / [missing] lines above")
    make_report(results, cfg, steps)
    print(f"[ok] outputs in {os.path.abspath(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
