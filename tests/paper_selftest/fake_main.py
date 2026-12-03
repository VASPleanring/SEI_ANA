"""Minimal stand-in for case_analysis results (test only)."""
import json, os, sys
from collections import Counter
import numpy as np
sys.path.insert(0, os.environ.get("SEI_POST_PARENT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))))
from sei_post.graph import BondModel, BondTracker, majority_filter
from sei_post.io import iter_frames, frame_time, discover_case
from sei_post.paper.chem import Partitioner, LiEnv, CLS
from sei_post.paper.snapshots import _z_top
from gen import CUT

CFG = {"bond_cutoffs": CUT, "li_coord_cutoffs": {"F": 2.40, "O": 2.45, "N": 2.40, "S": 2.70},
       "li_metal_cutoff": 3.25, "li_metal_min_neighbors": 3, "bond_hysteresis": {"enabled": True, "on_scale": 1.0,
       "off_scale": 1.12}, "bond_filter_half_window": 2, "frame_stride": 1, "dump_fs": 100.0, "workers": 1,
       "windows": {"final_window_ps": 10.0}, "reaction_stages_ps": [0, 4, 30, None],
       "group_order": ["LiFSI", "LiPF6", "LiFSI:LiPF6"]}


def analyse(root, group):
    case = discover_case(root, group)
    sym = None
    rows, counts, events, files = [], [], [], []
    prev = None; prev_stage = None; tracker = None; species = {}
    for stage, rnd, path in case["md_files"]:
        frs = list(iter_frames(path))
        if sym is None:
            sym = np.asarray(frs[0]["symbols"]); bm = BondModel(frs[0]["symbols"], CUT); part = Partitioner(sym)
            env = LiEnv(sym, CFG); tracker = BondTracker(bm)
        raw = [tracker.step(f["pos"], f["cell"]) for f in frs]
        filt = majority_filter(raw, 2)
        for k, f in enumerate(frs):
            t = frame_time(f["info"])
            g, fk, a2f = part(filt[k])
            for kk in fk:
                if kk not in species:
                    d = dict(part.species[kk]); d["first_t"] = t; d["n_atoms"] = len(d["elems"]); species[kk] = d
            fcls = np.array([CLS[part.species[x]["cls"]] for x in fk], np.int8)
            ca = np.full(len(sym), -1, np.int8); ca[a2f >= 0] = fcls[a2f[a2f >= 0]]
            st, met, zs, _, _ = env.state(f["pos"], f["cell"], f["move"], ca)
            relz = f["pos"][:, 2] - zs
            zt = _z_top(relz, sym, ca, st, env.li)
            rows.append({"t": t, "stage": stage, "round": rnd, "z_surf": zs, "z_top": zt, "energy": -1000.0,
                         "li_metal": int((st == 1).sum()), "li_metal_fixed": int((st == 0).sum())})
            counts.append(Counter(fk))
            cur = {tuple(a.tolist()): kk for a, kk in zip(g, fk)}
            if prev is not None:
                pk, pa2f = prev
                R = [v for tp, v in pk.items() if cur.get(tp) != v]
                P = [v for tp, v in cur.items() if pk.get(tp) != v]
                if R or P:
                    tr = []
                    for tp, v in pk.items():
                        if cur.get(tp) != v:
                            for b in set(a2f[list(tp)].tolist()):
                                if b >= 0:
                                    tr.append((v, fk[b], 1))
                    kind = "md" if k > 0 else ("stage_boundary" if stage != prev_stage else "round_boundary")
                    events.append({"t": t, "stage": stage, "round": rnd, "kind": kind, "R": tuple(sorted(R)),
                                   "P": tuple(sorted(P)), "tr": [x for x in tr if x[0] != x[1]], "z_rel": 5.0,
                                   "n_li_ion": 0, "n_li_metal": 0, "n_atoms": 10})
            prev = (cur, a2f); prev_stage = stage
        files.append({"stage": stage, "round": rnd, "t_start": frame_time(frs[0]["info"]),
                      "t_end": frame_time(frs[-1]["info"]), "file": os.path.basename(path), "n_frames": len(frs)})
    keys = sorted(set().union(*counts))
    M = np.array([[c.get(k, 0) for k in keys] for c in counts], np.int32)
    frames = {c: np.array([r[c] for r in rows], float) for c in rows[0]}
    ev = json.load(open(os.path.join(root, "evolution_summary.json")))
    kmc = {"kmc_events": [{"stage": e["stage"], "event": e["event_idx"], "barrier_eV": e["barrier_eV"],
                           "dE_eV": e["delta_E_rxn_eV"], "tau_ns": e["tau_ns"], "p_unseen": e["p_unseen"]}
                          for e in ev["timeline"] if e["type"] == "kmc_event"], "md_rounds": [], "channels": []}
    ch = json.load(open(os.path.join(root, "neb_paths", "stage_1_channels.json")))
    kmc["channels"] = [{"stage": 1, "barrier_eV": c["barrier_eV"], "dE_eV": c["delta_E_rxn_eV"],
                        "selected": c["selected"]} for c in ch["channels"]]
    for e in events:
        e["reversal"] = False
    return {"name": os.path.basename(root), "group": group, "root": os.path.abspath(root), "frames": frames,
            "counts": M, "count_keys": keys, "species": species, "events": events, "kmc": kmc, "files": files,
            "boundaries": [], "md_files": [(s, r, os.path.basename(p)) for s, r, p in case["md_files"]]}
