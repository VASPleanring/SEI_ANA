"""Radial distribution functions at defined moments of every trajectory (step 'rdf').

Moments (rdf_snapshots.points; each averaged over window_ps of frames, not a single frame):
  initial configuration      first window_ps of the trajectory
  end of the first MD stage  last window_ps of stage 1 (MD+kMC); pure MD: the window ending at t_ps (120 ps)
  middle                     v6.27 (clock_middle: true): last window_ps of the stage whose end lies nearest (on the
                             log MD + kMC time axis) to the geometric middle between the end of the first MD stage
                             and the end of the trajectory; stage_end_near: the stage end nearest an MD time;
                             pure MD: the window centred on t_ps
  final                      last window_ps of the trajectory
Every window is reported with its MD time and its MD + kMC time (window_mid_clock_ps); the figure legend gives the
median MD + kMC time of each moment over the cases.
g(r) of centre-neighbour pairs (default centres: mobile Li; fixed Li are neighbours only) with the slab
normalisation used everywhere in the package: x, y periodic, z open; the ideal-gas reference counts only the
part of each spherical shell inside the z-range occupied by the neighbour species (Archimedes' hat-box).
The running coordination number n(r) = cumulative neighbours per centre is normalisation-free. For comparisons the
first-shell cutoff of each pair is ONE value: the first minimum of the pooled mean g(r) (all cases, all moments).
Outputs: source_data/rdf_snapshot_profiles.csv, rdf_snapshot_summary.csv; figures SI_RDF_snapshots_g,
SI_RDF_snapshots_CN.
"""
from __future__ import annotations

import csv
import hashlib
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.spatial import cKDTree

DEFAULTS = {"enabled": True, "window_ps": 5.0, "frame_stride": 2, "r_max": 8.0, "dr": 0.05,
            "pairs": ["Li-F", "Li-O", "Li-Li", "Li-C", "Li-S", "Li-P"], "centres": "mobile",
            "points": [{"label": "initial", "at": "start"},
                       {"label": "end of the initial MD stage", "stage_end": 1, "t_ps": 120.0},
                       {"label": "middle", "clock_middle": True, "t_ps": 1000.0},
                       {"label": "final", "at": "end"}],
            "workers": None}
VERSION = "rdfsnap-2"


def _windows(r, oc):
    """[(label, t0, t1)] for one case from its file table."""
    files = r.get("files") or []
    if not files:
        return []
    t_first = min(f["t_start"] for f in files)
    t_last = max(f["t_end"] for f in files)
    stages = sorted({f["stage"] for f in files})
    multi = len(stages) > 1
    w = float(oc["window_ps"])
    out = []
    for p in oc["points"]:
        lab = p.get("label", "?")
        if p.get("at") == "start":
            t0, t1 = t_first, t_first + w
        elif p.get("at") == "end":
            t0, t1 = t_last - w, t_last
        elif "stage_end" in p and multi:
            te = max((f["t_end"] for f in files if f["stage"] == int(p["stage_end"])), default=None)
            if te is None:
                continue
            t0, t1 = te - w, te
        elif p.get("clock_middle") and multi:
            from .clock import ck1
            ends = {s: max(f["t_end"] for f in files if f["stage"] == s) for s in stages}
            c1, cN = ck1(r["name"], ends[stages[0]]), ck1(r["name"], ends[stages[-1]])
            mid = np.sqrt(max(c1, 1e-3) * max(cN, 1e-3))
            s = min(ends, key=lambda k: abs(np.log10(max(ck1(r["name"], ends[k]), 1e-3)) - np.log10(mid)))
            t0, t1 = ends[s] - w, ends[s]
        elif "stage_end_near" in p and multi:
            ends = {s: max(f["t_end"] for f in files if f["stage"] == s) for s in stages}
            s = min(ends, key=lambda k: abs(ends[k] - float(p["stage_end_near"])))
            t0, t1 = ends[s] - w, ends[s]
        elif "t_ps" in p:
            tc = float(p["t_ps"])
            if tc > t_last:                       # pure MD shorter than the requested moment: its middle
                tc = 0.5 * (t_first + t_last)
                p = {k: v for k, v in p.items() if k != "stage_end"}
            if "stage_end" in p:
                t0, t1 = tc - w, tc
            else:
                t0, t1 = tc - w / 2, tc + w / 2
        else:
            continue
        if t1 <= t_first or t0 >= t_last:
            continue
        out.append((lab, max(t0, t_first), min(t1, t_last)))
    return out


def _pairs(oc):
    return [tuple(p.split("-")) for p in oc["pairs"]]


def _frame_rdf(sym, pos, cell, move, pairs, edges):
    Lx, Ly = cell[0, 0], cell[1, 1]
    rmax = edges[-1]
    rc = 0.5 * (edges[1:] + edges[:-1])
    dr = edges[1] - edges[0]
    sym = np.asarray(sym)
    zmin = pos[:, 2].min()
    bs = [Lx, Ly, pos[:, 2].max() - zmin + 2 * rmax + 5]
    Q = pos.copy()
    Q[:, 0] %= Lx
    Q[:, 1] %= Ly
    Q[:, 2] -= zmin - rmax
    res = {}
    for a, b in pairs:
        ca = np.flatnonzero(sym == a)
        if move is not None and a == "Li":
            ca = ca[move[ca]]
        nb = np.flatnonzero(sym == b)
        if len(ca) == 0 or len(nb) == 0:
            continue
        tree = cKDTree(Q[nb], boxsize=bs)
        lst = tree.query_ball_point(Q[ca], rmax)
        d = []
        for i, js in zip(ca, lst):
            if not js:
                continue
            v = Q[nb[js]] - Q[i]
            v[:, 0] -= Lx * np.round(v[:, 0] / Lx)
            v[:, 1] -= Ly * np.round(v[:, 1] / Ly)
            rr = np.linalg.norm(v, axis=1)
            d.append(rr[rr > 1e-6])
        h = np.histogram(np.concatenate(d) if d else np.zeros(0), bins=edges)[0].astype(float)
        zlo, zhi = float(pos[nb, 2].min()) - 1.0, float(pos[nb, 2].max()) + 1.0
        rho = len(nb) / (Lx * Ly * (zhi - zlo))
        z = pos[ca, 2][:, None]
        frac = np.clip(np.minimum(z + rc, zhi) - np.maximum(z - rc, zlo), 0, None) / (2 * rc)
        ideal = rho * 4 * np.pi * rc ** 2 * dr * frac.sum(0)
        res[f"{a}-{b}"] = (h, ideal, len(ca))
    return res


def run_case(case, files, wins, cfg):
    from .io import iter_frames
    oc = {**DEFAULTS, **(cfg.get("rdf_snapshots") or {})}
    edges = np.arange(0, float(oc["r_max"]) + 1e-9, float(oc["dr"]))
    pairs = _pairs(oc)
    paths = {os.path.basename(p): p for _, _, p in case["md_files"]}
    acc = {lab: {} for lab, _, _ in wins}
    nfr = {lab: 0 for lab, _, _ in wins}
    for f in files:
        p = paths.get(f["file"])
        if p is None:
            continue
        hit = [(lab, t0, t1) for lab, t0, t1 in wins if f["t_end"] >= t0 and f["t_start"] <= t1]
        if not hit:
            continue
        n = max(int(f.get("n_frames") or f.get("n") or 1), 1)
        times = np.linspace(f["t_start"], f["t_end"], n) if n > 1 else np.array([f["t_end"]])
        for k, fr in enumerate(iter_frames(p, 1)):
            if k >= n:
                break
            t = times[k]
            labs = [lab for lab, t0, t1 in hit if t0 <= t <= t1]
            if not labs or (k % int(oc["frame_stride"])):
                continue
            mv = fr.get("move") if oc["centres"] == "mobile" else None
            res = _frame_rdf(fr["symbols"], fr["pos"], fr["cell"], mv, pairs, edges)
            for lab in labs:
                nfr[lab] += 1
                for key, (h, ideal, nc) in res.items():
                    H, I, N = acc[lab].get(key, (0.0, 0.0, 0))
                    acc[lab][key] = (H + h, I + ideal, N + nc)
    return {"edges": edges, "acc": acc, "n_frames": nfr, "windows": wins}


def _job(args):
    case, files, wins, cfg, path = args
    t0 = time.time()
    res = run_case(case, files, wins, cfg)
    with open(path, "wb") as fh:
        pickle.dump(res, fh)
    return case["name"], time.time() - t0


def _first_min(r, g):
    """First minimum after the first peak of a lightly smoothed g(r)."""
    if not np.isfinite(g).any() or np.nanmax(g) <= 0:
        return np.nan, np.nan, np.nan
    gs = np.convolve(np.nan_to_num(g), np.ones(5) / 5, mode="same")
    ip = int(np.argmax(gs > 0.5 * np.nanmax(gs)))
    ip = ip + int(np.argmax(gs[ip:ip + int(1.0 / (r[1] - r[0]))]))
    im = ip + int(np.argmin(gs[ip:ip + int(2.0 / (r[1] - r[0]))]))
    return float(r[ip]), float(g[ip]), float(r[im])


def run_rdf(results, cfg, out):
    from .io import discover_case
    oc = {**DEFAULTS, **(cfg.get("rdf_snapshots") or {})}
    cdir = os.path.join(cfg["output_dir"], "cache_rdf")
    os.makedirs(cdir, exist_ok=True)
    jobs, paths = [], {}
    for r in results:
        case = discover_case(r["root"], r["group"])
        case["name"] = r["name"]
        wins = _windows(r, oc)
        sig = hashlib.sha1(repr((VERSION, sorted((k, repr(v)) for k, v in oc.items()), wins,
                                 case["md_files"])).encode()).hexdigest()[:12]
        p = os.path.join(cdir, f"{r['name']}_{sig}.pkl")
        paths[r["name"]] = (r, p)
        if not os.path.isfile(p):
            files = [{k: f[k] for k in ("stage", "round", "t_start", "t_end", "file", "n_frames") if k in f}
                     for f in r.get("files", [])]
            jobs.append((case, files, wins, cfg, p))
    if jobs:
        nw = int(oc.get("workers") or cfg.get("workers", 4))
        print(f"[rdf] {len(jobs)} case(s): {', '.join(p_.get('label', '?') for p_ in oc['points'])} "
              f"(windows of {oc['window_ps']} ps)")
        with ProcessPoolExecutor(max_workers=max(1, min(nw, len(jobs)))) as ex:
            for fut in as_completed([ex.submit(_job, j) for j in jobs]):
                name, dt = fut.result()
                print(f"[rdf] done {name} ({dt:.0f} s)")
    prof, per = [], []
    pooled = {}
    for name, (r, p) in paths.items():
        with open(p, "rb") as fh:
            res = pickle.load(fh)
        e = res["edges"]
        rc = 0.5 * (e[1:] + e[:-1])
        for lab, t0, t1 in res["windows"]:
            for key, (H, I, N) in res["acc"].get(lab, {}).items():
                g = np.where(I > 0, H / np.where(I > 0, I, 1), np.nan)
                cn = np.cumsum(H) / max(N, 1)
                per.append((r["group"], name, lab, key, t0, t1, res["n_frames"][lab], N, rc, g, cn))
                pooled.setdefault(key, []).append(g)
    rcut = {}
    for key, gs in pooled.items():
        m = np.nanmean(np.vstack(gs), 0)
        rcut[key] = _first_min(rc, m)[2]
    src = os.path.join(out, "source_data")
    os.makedirs(src, exist_ok=True)
    summ = []
    from .clock import ck1
    for grp, name, lab, key, t0, t1, nf, N, r_, g, cn in per:
        rp, gp, _ = _first_min(r_, g)
        k = int(np.searchsorted(r_, rcut[key])) if np.isfinite(rcut[key]) else -1
        summ.append([grp, name, lab, key, round(t0, 2), round(t1, 2), round(ck1(name, 0.5 * (t0 + t1)), 2),
                     nf, round(N / max(nf, 1), 1),
                     rp, round(gp, 3) if np.isfinite(gp) else "", rcut[key],
                     round(float(cn[k]), 3) if k >= 0 else ""])
        for x, y, c in zip(r_, g, cn):
            prof.append([grp, name, lab, key, round(float(x), 3), round(float(y), 4) if np.isfinite(y) else "",
                         round(float(c), 4)])
    with open(os.path.join(src, "rdf_snapshot_profiles.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "case", "moment", "pair", "r_A", "g", "n_r"])
        w.writerows(prof)
    with open(os.path.join(src, "rdf_snapshot_summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "case", "moment", "pair", "window_start_md_ps", "window_end_md_ps",
                    "window_mid_clock_ps", "n_frames",
                    "centres_per_frame", "r_first_peak_A", "g_first_peak", "r_cut_pooled_first_min_A",
                    "CN_within_r_cut"])
        w.writerows(summ)
    print("[rdf] first-shell cutoffs (first minimum of the pooled mean g): " +
          ", ".join(f"{k} {v:.2f} A" for k, v in rcut.items() if np.isfinite(v)))
    return rcut
