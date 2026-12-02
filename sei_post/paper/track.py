"""Atom-level pass over the trajectories of one case (step 'paper').

The main analysis (case_analysis.py) keeps species and events but not atom indices. Figures 3-5 need atom-level
information (which bond of EC broke first, where the carbonyl C and O ended up, where an O2- came from, the Li
coordination per height), so this pass reads the same trajectory files again with THE SAME bond definition:
two-threshold bonds (bond_hysteresis) + majority filter (bond_filter_half_window), same frame_stride, abandoned
restart branches removed, same MD-time bookkeeping.

What is stored (cache_paper/<case>_<signature>.pkl):
  origin / role       label of every atom from the first frame (chem.initial_labels)
  molecules           every precursor molecule (EC, FSI-, PF6-) with its atoms, roles and original bonds
  changes             EVERY change of a covalent bond that involves an atom of a precursor molecule: time, bond key,
                      +1 formed / -1 broken, simulator stage and round, kind (md | stage_boundary | round_boundary).
                      This is the complete bond-level reaction log of the precursor atoms (evolog writes it out).
  env                 for every broken ORIGINAL bond of a precursor and every broken bond of an EC carbonyl C: height
                      of the bond midpoint above the Li surface, metallic Li within env_r_metal_A, distance to the
                      nearest metallic Li, Li around the carbonyl O
  samples             every sample_ps: intact fraction, broken-bond fraction and released F of every precursor type
  blocks              per block_ps: number of fragments of every motif vs height (fragment centre), atoms of every
                      class vs height, Li states vs height, Li-X coordination sums vs height, number of frames
  final               last frame: formula, class, motif and height of every atom, all bond keys, Li surface
Nothing is interpolated; frames where the atom count changes end the tracking of the case (noted).
The cache format is unchanged since v6.19 (VERSION paper-1.0): v6.20 / v6.21 reuse existing caches.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from .chem import CLASSES, CLS, LI_STATES, MOTIFS, LiEnv, Partitioner, initial_labels, mid_point, motif_of
from .settings import VERSION, paper_config

KIND = {"md": 0, "stage_boundary": 1, "round_boundary": 2}
KIND_NAME = {v: k for k, v in KIND.items()}


def signature(case, cfg, pc):
    keys = ("frame_stride", "dump_fs", "bond_filter_half_window", "bond_cutoffs", "bond_hysteresis",
            "li_coord_cutoffs", "li_metal_cutoff", "li_metal_min_neighbors")
    h = hashlib.md5(VERSION.encode())
    h.update(json.dumps({k: cfg.get(k) for k in keys}, sort_keys=True, default=str).encode())
    h.update(json.dumps({k: pc.get(k) for k in ("frame_stride", "sample_ps", "block_ps", "z_range_A", "dz_A",
                                                "env_r_metal_A", "env_d_max_A", "li_cn_extra")},
                        sort_keys=True, default=str).encode())
    for _s, _r, p in case["md_files"]:
        if os.path.exists(p):
            st = os.stat(p)
            h.update(f"{p}:{st.st_size}:{int(st.st_mtime)}".encode())
    return h.hexdigest()[:12]


class PaperPass:
    def __init__(self, case, cfg, pc):
        self.case, self.cfg, self.pc = case, cfg, pc
        z0, z1 = pc["z_range_A"]
        self.zbins = np.arange(float(z0), float(z1) + 1e-9, float(pc["dz_A"]))
        self.nz = len(self.zbins) - 1
        self.notes = []

    def _setup(self, fr, keys):
        from ..graph import BondModel
        self.sym = np.asarray(fr["symbols"])
        self.N = len(self.sym)
        self.bm = BondModel(fr["symbols"], self.cfg["bond_cutoffs"])
        self.part = Partitioner(self.sym)
        self.env = LiEnv(self.sym, self.cfg, self.pc.get("li_cn_extra"))
        self.area = float(fr["cell"][0, 0] * fr["cell"][1, 1])
        groups, fkeys, a2f = self.part(keys)
        self.origin, self.role, self.mols = initial_labels(self.sym, fr["tags"], groups, fkeys, self.part.species,
                                                           keys, self.N)
        watched = np.zeros(self.N, bool)
        orig = []
        mol_of_key = {}
        for m in self.mols:
            heavy = [a for a in m["atoms"] if self.sym[a] != "H"]
            watched[heavy] = True
            for k, lab in m["bonds"]:
                orig.append(k)
                mol_of_key[k] = (m["mol"], lab)
        self.watched = watched
        self.orig_keys = np.array(sorted(orig), np.int64)
        self.orig_info = mol_of_key
        self.cc = {m["roles"]["Cc"]: m["mol"] for m in self.mols if m["type"] == "EC"}
        self.oc_of = {m["mol"]: m["roles"]["Oc"] for m in self.mols if m["type"] == "EC"}
        self.cc_mask = np.zeros(self.N, bool)
        self.cc_mask[list(self.cc)] = True
        self.mol_bond_idx = defaultdict(list)
        for i, k in enumerate(self.orig_keys):
            self.mol_bond_idx[mol_of_key[int(k)][0]].append(i)
        self.f_atoms = {m["mol"]: [a for a in m["atoms"] if self.sym[a] == "F"] for m in self.mols}
        print(f"[paper] {self.case['name']}: {sum(m['type'] == 'EC' for m in self.mols)} EC, "
              f"{sum(m['type'] == 'FSI' for m in self.mols)} FSI-, {sum(m['type'] == 'PF6' for m in self.mols)} "
              f"PF6- at t0; {int(watched.sum())} watched heavy atoms, {len(self.orig_keys)} original bonds")

    def _changes(self, fr, fk, t, stage, rnd, kind):
        N = self.N
        wk = fk[self.watched[fk // N] | self.watched[fk % N]]
        if self.prev_w is None:
            self.prev_w = wk
            return
        lost = np.setdiff1d(self.prev_w, wk, assume_unique=True)
        gained = np.setdiff1d(wk, self.prev_w, assume_unique=True)
        self.prev_w = wk
        if not len(lost) and not len(gained):
            return
        envs = {}
        need = [k for k in lost.tolist() if k in self.orig_info or self.cc_mask[k // N] or self.cc_mask[k % N]]
        if need:
            envs = self._env(fr, need)
        for k in lost.tolist():
            self.ch.append((t, k, -1, stage, rnd, KIND[kind]))
            self.ch_env.append(envs.get(k, (np.nan, np.nan, np.nan, np.nan)))
        for k in gained.tolist():
            self.ch.append((t, k, 1, stage, rnd, KIND[kind]))
            self.ch_env.append((np.nan, np.nan, np.nan, np.nan))

    def _env(self, fr, keys):
        from ..graph import cross_pairs
        pos, cell = fr["pos"], fr["cell"]
        Lx, Ly = cell[0, 0], cell[1, 1]
        met, _fixed, z_surf, _ia, _ib = self.env.metallic(pos, cell, fr["move"])
        pm = pos[self.env.li[met]]
        N = self.N
        a = np.array([k // N for k in keys])
        b = np.array([k % N for k in keys])
        mid = mid_point(pos[a].copy(), pos[b].copy(), Lx, Ly)
        r = float(self.pc["env_r_metal_A"])
        nmet = np.zeros(len(keys))
        dmin = np.full(len(keys), np.nan)
        if len(pm):
            ia, _ib, d = cross_pairs(mid, pm, Lx, Ly, float(self.pc["env_d_max_A"]))
            if len(ia):
                nmet = np.bincount(ia[d <= r], minlength=len(keys)).astype(float)
                order = np.lexsort((d, ia))
                first = np.r_[True, np.diff(ia[order]) != 0]
                dmin[ia[order][first]] = d[order][first]
        out = {}
        for n, k in enumerate(keys):
            nli_o = np.nan
            mol = self.cc.get(int(a[n])) if self.cc_mask[a[n]] else self.cc.get(int(b[n]))
            if mol is None and int(k) in self.orig_info:
                m_ = self.orig_info[int(k)][0]
                mol = m_ if m_ in self.oc_of else None
            if mol is not None:
                o = self.oc_of[mol]
                ia2, _x, _d2 = cross_pairs(pos[[o]], pos[self.env.li], Lx, Ly,
                                           float(self.cfg["li_coord_cutoffs"].get("O", 2.45)))
                nli_o = float(len(ia2))
            out[int(k)] = (float(mid[n, 2] - z_surf), float(nmet[n]), float(dmin[n]), nli_o)
        return out

    def _state(self, fr, fk):
        pos, cell = fr["pos"], fr["cell"]
        groups, fkeys, a2f = self.part(fk)
        sp = self.part.species
        fcls = np.array([CLS[sp[k]["cls"]] for k in fkeys], np.int8)
        cls_atom = np.full(self.N, -1, np.int8)
        nz_ = a2f >= 0
        cls_atom[nz_] = fcls[a2f[nz_]]
        st, met, z_surf, ia, ib = self.env.state(pos, cell, fr["move"], cls_atom)
        return groups, fkeys, a2f, cls_atom, st, met, z_surf

    def _sample(self, fr, fk, t):
        pos, cell = fr["pos"], fr["cell"]
        groups, fkeys, a2f, cls_atom, st, met, z_surf = self._state(fr, fk)
        present = np.isin(self.orig_keys, fk)
        ffree = np.zeros(self.N, bool)
        for gi, atoms in enumerate(groups):
            if len(atoms) == 1 and self.sym[atoms[0]] == "F":
                ffree[atoms[0]] = True
        row = {"t": t}
        for mt in ("EC", "FSI", "PF6"):
            ms = [m for m in self.mols if m["type"] == mt]
            if not ms:
                continue
            fr_b = np.array([1.0 - present[self.mol_bond_idx[m["mol"]]].mean() for m in ms])
            row[f"{mt}_n"] = len(ms)
            row[f"{mt}_intact"] = float(np.mean(fr_b == 0))
            row[f"{mt}_broken_frac"] = float(fr_b.mean())
            fa = [a for m in ms for a in self.f_atoms[m["mol"]]]
            row[f"{mt}_F_released"] = float(ffree[fa].mean()) if fa else np.nan
        row["z_surf"] = z_surf
        row["n_li_metal"] = int(met.sum())
        self.samples.append(row)
        b = int(t // float(self.pc["block_ps"]))
        B = self.blocks.get(b)
        if B is None:
            nz = self.nz
            B = {"motif": np.zeros((len(MOTIFS), nz)), "cls": np.zeros((5, nz)), "li": np.zeros((len(LI_STATES), nz)),
                 "li_cn": np.zeros((len(self.env.cn_el), nz)), "li_n": np.zeros(nz), "n": 0, "t": []}
            self.blocks[b] = B
        zb = self.zbins
        cz = np.array([pos[a, 2].mean() for a in groups]) - z_surf
        mi = np.array([MOTIFS.index(self._motif(k)) for k in fkeys], int)
        for m in np.unique(mi):
            B["motif"][m] += np.histogram(cz[mi == m], zb)[0]
        relz = pos[:, 2] - z_surf
        li = self.env.li
        nonli = self.sym != "Li"
        rows = [(nonli & (cls_atom == CLS["inorganic"]), relz), (nonli & (cls_atom == CLS["organic"]), relz),
                (nonli & (cls_atom == CLS["precursor"]), relz), (nonli & (cls_atom == CLS["gas"]), relz)]
        for i, (m, z) in enumerate(rows):
            B["cls"][i] += np.histogram(z[m], zb)[0]
        lz = relz[li]
        B["cls"][0] += np.histogram(lz[st == 2], zb)[0]
        B["cls"][1] += np.histogram(lz[st == 3], zb)[0]
        B["cls"][4] += np.histogram(lz, zb)[0]
        for s in range(len(LI_STATES)):
            B["li"][s] += np.histogram(lz[st == s], zb)[0]
        sel = np.flatnonzero(st >= 2)
        cn = self.env.coordination(pos, cell, sel)
        idx = np.digitize(lz[sel], zb) - 1
        ok = (idx >= 0) & (idx < self.nz)
        for k in range(cn.shape[1]):
            B["li_cn"][k] += np.bincount(idx[ok], weights=cn[ok, k], minlength=self.nz)
        B["li_n"] += np.bincount(idx[ok], minlength=self.nz)
        B["n"] += 1
        B["t"].append(t)

    def _motif(self, k):
        m = self._mcache.get(k)
        if m is None:
            m = motif_of(k, self.part.species[k])
            self._mcache[k] = m
        return m

    def run(self):
        from ..graph import BondTracker, majority_filter
        from ..io import drop_abandoned_branches, frame_time, iter_frames
        cfg, pc = self.cfg, self.pc
        hy = dict(cfg.get("bond_hysteresis") or {})
        self.ch, self.ch_env, self.samples, self.blocks, self._mcache = [], [], [], {}, {}
        self.prev_w = None
        t_off, prev_stage, tracker, started = 0.0, None, None, False
        next_sample, last = -1e9, None
        t0 = time.time()
        stride = int(pc["frame_stride"])
        for stage, rnd, path in self.case["md_files"]:
            frames, nd = drop_abandoned_branches(list(iter_frames(path, stride)))
            if nd:
                self.notes.append(f"{os.path.basename(path)}: {nd} frame(s) of an abandoned restart branch not used")
            if not frames:
                continue
            if started and len(frames[0]["symbols"]) != self.N:
                self.notes.append(f"{os.path.basename(path)}: atom count {len(frames[0]['symbols'])} != {self.N}: "
                                  "atom tracking stopped here")
                print(f"[paper] {self.case['name']}: atom count changes in {os.path.basename(path)}; tracking stops")
                break
            if not started:
                from ..graph import BondModel
                self.bm = BondModel(frames[0]["symbols"], cfg["bond_cutoffs"])
            if hy.get("enabled", True):
                if tracker is None:
                    tracker = BondTracker(self.bm, hy.get("on_scale", 1.0), hy.get("off_scale", 1.12))
                raw = [tracker.step(f["pos"], f["cell"]) for f in frames]
            else:
                raw = [self.bm.bonds(f["pos"], f["cell"]) for f in frames]
            filt = majority_filter(raw, int(cfg.get("bond_filter_half_window", 2)))
            tl = []
            for k, f in enumerate(frames):
                tt = frame_time(f["info"])
                tl.append(tt if tt is not None else (k + 1) * float(cfg.get("dump_fs", 100.0)) * stride / 1000.0)
            off = 0.0 if (t_off > 0 and tl[0] >= t_off - 1e-6) else t_off
            for k, f in enumerate(frames):
                t = off + tl[k]
                fk = np.asarray(filt[k], np.int64)
                if not started:
                    self._setup(f, fk)
                    started = True
                kind = "md" if k > 0 else ("stage_boundary" if (prev_stage is not None and stage != prev_stage)
                                           else "round_boundary")
                self._changes(f, fk, t, stage, rnd, kind)
                if t >= next_sample - 1e-9:
                    self._sample(f, fk, t)
                    next_sample = t + float(pc["sample_ps"])
                last = (f, fk, t)
                prev_stage = stage
            t_off = off + tl[-1]
            del frames, raw, filt
        if last is None:
            return None
        return self._pack(last, time.time() - t0)

    def _pack(self, last, wall):
        f, fk, t = last
        groups, fkeys, a2f, cls_atom, st, _met, z_surf = self._state(f, fk)
        sp = self.part.species
        formula = np.array([""] * self.N, dtype=object)
        motif = np.array([""] * self.N, dtype=object)
        fcls = np.array([""] * self.N, dtype=object)
        for atoms, k in zip(groups, fkeys):
            formula[atoms] = sp[k]["formula"]
            motif[atoms] = self._motif(k)
            fcls[atoms] = sp[k]["cls"]
        li = self.env.li
        formula[li] = "Li"
        motif[li] = np.array([LI_STATES[s] for s in st], dtype=object)
        dt = [("t", "f8"), ("key", "i8"), ("sign", "i1"), ("stage", "i4"), ("round", "i4"), ("kind", "i1")]
        ch = np.array(self.ch, dtype=dt) if self.ch else np.zeros(0, dtype=dt)
        env = np.array(self.ch_env, float).reshape(-1, 4)
        bk = sorted(self.blocks)
        blocks = {"index": np.array(bk), "block_ps": float(self.pc["block_ps"]),
                  "n": np.array([self.blocks[b]["n"] for b in bk]),
                  "t_mean": np.array([np.mean(self.blocks[b]["t"]) if self.blocks[b]["t"] else np.nan for b in bk]),
                  "motif": np.array([self.blocks[b]["motif"] for b in bk]),
                  "cls": np.array([self.blocks[b]["cls"] for b in bk]),
                  "li": np.array([self.blocks[b]["li"] for b in bk]),
                  "li_cn": np.array([self.blocks[b]["li_cn"] for b in bk]),
                  "li_n": np.array([self.blocks[b]["li_n"] for b in bk])}
        return {"version": VERSION, "name": self.case["name"], "group": self.case["group"], "root": self.case["root"],
                "N": self.N, "symbols": self.sym, "origin": self.origin, "role": self.role, "molecules": self.mols,
                "orig_keys": self.orig_keys, "changes": ch, "env": env,
                "env_cols": ["z_rel_A", "n_metal_Li", "d_metal_Li_A", "n_Li_at_Oc"],
                "samples": self.samples, "blocks": blocks, "zbins": self.zbins, "motifs": MOTIFS,
                "classes": list(CLASSES) + ["Li all"], "li_states": LI_STATES, "cn_elements": self.env.cn_el,
                "area_A2": self.area,
                "final": {"t": t, "z_surf": z_surf, "zrel": f["pos"][:, 2] - z_surf, "formula": formula,
                          "motif": motif, "cls": fcls, "keys": fk, "li_state": st},
                "t_end": t, "notes": self.notes, "wall_s": wall}


def _job(args):
    case, cfg, pc, path = args
    t0 = time.time()
    res = PaperPass(case, cfg, pc).run()
    if res is None:
        raise RuntimeError(f"{case['name']}: no frames")
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(res, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    return case["name"], time.time() - t0


def case_for(r):
    """Case dict (file list) of an analysed result, restricted to the files the main analysis used."""
    from ..io import discover_case
    case = discover_case(r["root"], r["group"])
    case["name"], case["group"] = r["name"], r["group"]
    if r.get("md_files"):
        names = {os.path.basename(str(x[2])) for x in r["md_files"]}
        case["md_files"] = [x for x in case["md_files"] if os.path.basename(x[2]) in names] or case["md_files"]
    return case


def run_tracks(results, cfg, rebuild=False):
    """Run (or load from cache) the atom-level pass of every case. Returns {case name: pass result}."""
    pc = paper_config(cfg)
    cdir = os.path.join(cfg["output_dir"], "cache_paper")
    os.makedirs(cdir, exist_ok=True)
    jobs, paths = [], {}
    for r in results:
        case = case_for(r)
        p = os.path.join(cdir, f"{r['name']}_{signature(case, cfg, pc)}.pkl")
        paths[r["name"]] = p
        if rebuild or not os.path.isfile(p):
            jobs.append((case, cfg, pc, p))
    if jobs:
        nw = max(1, min(int(pc["workers"]), len(jobs)))
        print(f"[paper] atom-level pass of {len(jobs)} case(s), {nw} worker(s) (cache: {cdir})")
        if nw > 1:
            with ProcessPoolExecutor(max_workers=nw) as ex:
                futs = {ex.submit(_job, j): j[0]["name"] for j in jobs}
                for fu in as_completed(futs):
                    try:
                        n, dt = fu.result()
                        print(f"[paper] done {n} ({dt:.0f} s)")
                    except Exception:
                        print(f"[FAIL] paper pass {futs[fu]}\n{traceback.format_exc()}")
        else:
            for j in jobs:
                try:
                    n, dt = _job(j)
                    print(f"[paper] done {n} ({dt:.0f} s)")
                except Exception:
                    print(f"[FAIL] paper pass {j[0]['name']}\n{traceback.format_exc()}")
    out = {}
    for name, p in paths.items():
        if os.path.isfile(p):
            with open(p, "rb") as fh:
                out[name] = pickle.load(fh)
    return out
