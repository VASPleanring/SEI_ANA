"""One streaming pass over all MD trajectories of one case.

Everything stored here is computed from atomic coordinates read from the
trajectory files; there are no templates, no synthetic peaks, no extrapolation.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import time
from collections import Counter, defaultdict

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .graph import (mic, ATOMIC_MASS, BondModel, BondTracker, chem_group, classify, cross_pairs, majority_filter,
                    self_pairs, species_key, unwrap_coords)
from .io import drop_abandoned_branches, frame_energy, frame_time, iter_frames
from .kmc import read_kmc_records
from .order import li_polyhedra

VERSION = "sei_post-6.0.0"
CLASSES = ("precursor", "organic", "inorganic", "gas")
CLS = {c: i for i, c in enumerate(CLASSES)}
LI_STATES = ("metal_fixed", "metal", "Li+_inorganic", "Li+_organic", "Li+_solvated", "Li_other")

_TRAPZ = getattr(np, "trapezoid", None) or np.trapz


def case_signature(case, cfg) -> str:
    h = hashlib.md5(VERSION.encode())
    keys = ("frame_stride", "dump_fs", "bond_filter_half_window", "bond_cutoffs", "bond_hysteresis",
            "round_jump",
            "li_coord_cutoffs", "li_metal_cutoff", "li_metal_min_neighbors",
            "profile", "rdf", "order", "transport", "layers", "event_li_cutoffs")
    h.update(json.dumps({k: cfg[k] for k in keys}, sort_keys=True).encode())
    paths = [f[2] for f in case["md_files"]] + [case.get("transport") or "", case.get("evolution") or ""]
    if case.get("mode") == "MD":
        h.update(b"md-files-v2")                      # v6.11: pure-MD file selection and branch removal
    if case.get("mode") == "MD" and not case.get("transport"):
        h.update(("md-transport-1" + repr(sorted((cfg.get("transport_md") or {}).items()))).encode())
    for p in paths:
        if p and os.path.exists(p):
            st = os.stat(p)
            h.update(f"{p}:{st.st_size}:{int(st.st_mtime)}".encode())
    return h.hexdigest()


class CaseAnalyzer:
    def __init__(self, case, cfg):
        self.case, self.cfg = case, cfg
        self.sym = None
        self.N = 0
        self.species = {}
        self.memo = {}
        self.rows, self.counts, self.events, self.files = [], [], [], []
        p = cfg["profile"]
        self.zbins = np.arange(p["z_min"], p["z_max"] + 1e-9, p["dz"])
        r = cfg["rdf"]
        self.r_edges = np.arange(0.0, r["r_max"] + 1e-9, r["dr"])
        self.r_c = 0.5 * (self.r_edges[1:] + self.r_edges[:-1])
        self.area = None

    # ------------------------------------------------------------ setup
    def _setup(self, fr):
        cfg = self.cfg
        self.sym = np.asarray(fr["symbols"])
        self.N = len(self.sym)
        self.bm = BondModel(fr["symbols"], cfg["bond_cutoffs"])
        self.li = np.where(self.sym == "Li")[0]
        lc = cfg["li_coord_cutoffs"]
        self.anions = np.where(np.isin(self.sym, list(lc)))[0]
        self.an_cut = np.array([lc[s] for s in self.sym[self.anions]]) if len(self.anions) else np.zeros(0)
        self.an_cut_max = float(self.an_cut.max()) if len(self.an_cut) else 2.5
        self.heavy = (self.sym != "H") & (self.sym != "Li")
        self.rdf_idx = {e: np.where(self.sym == e)[0] for e in cfg["rdf"]["elements"]}
        self.area = float(fr["cell"][0, 0] * fr["cell"][1, 1])
        self.mass = np.array([ATOMIC_MASS.get(s, 12.0) for s in self.sym])
        self.an_el = self.sym[self.anions]

    def _new_acc(self, stage, rnd):
        nz, nr = len(self.zbins) - 1, len(self.r_c)
        return {"stage": stage, "round": rnd, "n": 0, "prof_n": 0,
                "prof_cls": np.zeros((4, nz)), "prof_li": np.zeros((len(LI_STATES), nz)),
                "prof_mass": np.zeros((5, nz)),       # 4 covalent classes (non-Li) + all Li, amu
                "prof_li_tag": np.zeros((2, nz)),     # mobile non-metallic Li: anode-origin, salt
                "z_top": [],
                "rdf_h": {e: np.zeros((4, nr)) for e in self.rdf_idx},
                "rdf_ideal": {e: np.zeros(nr) for e in self.rdf_idx},
                "rdf_nli": {e: 0 for e in self.rdf_idx}, "rdf_frames": 0,
                "order": defaultdict(list), "order_frames": 0}

    # ------------------------------------------------------------ partition
    def _partition(self, pos, cell, keys, t):
        N = self.N
        i, j = keys // N, keys % N
        g = csr_matrix((np.ones(len(keys), np.int8), (i, j)), shape=(N, N))
        _, lab = connected_components(g, directed=False)
        nm = self.bm.nonmetal
        order = nm[np.argsort(lab[nm], kind="stable")]
        groups = np.split(order, np.flatnonzero(np.diff(lab[order])) + 1)
        elab = lab[i]
        eo = np.argsort(elab, kind="stable")
        u, st = np.unique(elab[eo], return_index=True)
        en = np.append(st[1:], len(eo))
        espan = {int(a): (int(b), int(c)) for a, b, c in zip(u, st, en)}
        Lx, Ly = cell[0, 0], cell[1, 1]
        fkeys, tuples = [], []
        a2f = np.full(N, -1, np.int32)
        for fi, atoms in enumerate(groups):
            s, e = espan.get(int(lab[atoms[0]]), (0, 0))
            ek = keys[eo[s:e]]
            tp = tuple(atoms.tolist())
            mk = (tp, ek.tobytes())
            sk = self.memo.get(mk)
            if sk is None:
                loc = {a: k for k, a in enumerate(tp)}
                elems = [str(self.sym[a]) for a in tp]
                ledges = [(loc[int(x) // N], loc[int(x) % N]) for x in ek]
                sk = species_key(elems, ledges)
                if len(self.memo) > 300000:
                    self.memo.clear()
                self.memo[mk] = sk
                if sk not in self.species:
                    self.species[sk] = {
                        "formula": sk.split("#")[0], "elems": elems, "edges": ledges,
                        "coords": unwrap_coords(pos[atoms], ledges, Lx, Ly),
                        "cls": classify(sk, elems, ledges), "first_t": t,
                        "n_atoms": len(tp)}
                elif t is not None and self.species[sk]["first_t"] is None:
                    self.species[sk]["first_t"] = t
            fkeys.append(sk)
            tuples.append(tp)
            a2f[atoms] = fi
        return groups, tuples, fkeys, a2f

    # ------------------------------------------------------------ Li environment
    def _li_env(self, pos, cell, move, cls_atom):
        cfg = self.cfg
        Lx, Ly = cell[0, 0], cell[1, 1]
        li = self.li
        nli = len(li)
        pl = pos[li]
        a, b, _ = self_pairs(pl, Lx, Ly, cfg["li_metal_cutoff"])
        nll = np.bincount(a, minlength=nli) + np.bincount(b, minlength=nli)
        ia, ib, d = cross_pairs(pl, pos[self.anions], Lx, Ly, self.an_cut_max)
        m = d <= self.an_cut[ib] if len(ib) else np.zeros(0, bool)
        ia, ib = ia[m], ib[m]
        nan = np.bincount(ia, minlength=nli)
        fixed = ~move[li]
        metallic = fixed | ((nll >= cfg["li_metal_min_neighbors"]) & (nan == 0))
        acls = cls_atom[self.anions[ib]].astype(int) if len(ib) else np.zeros(0, int)
        cnt = np.zeros((nli, 4), int)
        ok = acls >= 0
        np.add.at(cnt, (ia[ok], acls[ok]), 1)
        stack = np.stack([cnt[:, CLS["inorganic"]],
                          cnt[:, CLS["organic"]] + cnt[:, CLS["gas"]],
                          cnt[:, CLS["precursor"]]], 1)
        state = np.full(nli, 5, np.int8)
        has = nan > 0
        state[has] = 2 + np.argmax(stack[has], axis=1)   # tie -> inorganic first
        state[metallic & ~fixed] = 1
        state[fixed] = 0
        z_surf = float(np.percentile(pl[metallic, 2], 95)) if metallic.any() else float(pl[:, 2].min())
        m2 = (acls == CLS["inorganic"]) & ~metallic[ia]
        max_cluster, n_li_inorg = 0, 0
        if m2.any():
            na = len(self.anions)
            g = csr_matrix((np.ones(int(m2.sum()), np.int8), (ia[m2], nli + ib[m2])),
                           shape=(nli + na, nli + na))
            _, lab = connected_components(g, directed=False)
            inv = np.unique(np.concatenate([ia[m2], nli + ib[m2]]))
            max_cluster = int(np.bincount(lab[inv]).max())
            n_li_inorg = int(len(np.unique(ia[m2])))
        # Li+ first-shell motif among INORGANIC partners (element of the partner atom)
        hasF = np.zeros(nli, bool)
        hasO = np.zeros(nli, bool)
        if m2.any():
            el = self.an_el[ib[m2]]
            hasF[ia[m2][el == "F"]] = True
            hasO[ia[m2][el == "O"]] = True
        motif = (int((hasF & ~hasO).sum()), int((hasO & ~hasF).sum()), int((hasF & hasO).sum()))
        return {"ia": ia, "ib": ib, "acls": acls, "metallic": metallic, "fixed": fixed,
                "state": state, "z_surf": z_surf, "max_cluster": max_cluster,
                "n_li_inorg": n_li_inorg, "motif": motif}

    # ------------------------------------------------------------ RDF
    def _rdf(self, acc, pos, cell, li_plus, cls_atom):
        if len(li_plus) == 0:
            return
        Lx, Ly = cell[0, 0], cell[1, 1]
        rmax = self.r_edges[-1]
        pl = pos[li_plus]
        rc, dr = self.r_c, self.r_edges[1] - self.r_edges[0]
        for el, xi in self.rdf_idx.items():
            if len(xi) == 0:
                continue
            px = pos[xi]
            _, ib, d = cross_pairs(pl, px, Lx, Ly, rmax)
            c = cls_atom[xi[ib]]
            for ci in range(4):
                acc["rdf_h"][el][ci] += np.histogram(d[c == ci], bins=self.r_edges)[0]
            # exact ideal-gas normalisation for a slab: fraction of each spherical
            # shell lying inside the z-range occupied by X atoms (Archimedes).
            zlo, zhi = float(px[:, 2].min()) - 1.0, float(px[:, 2].max()) + 1.0
            rho = len(xi) / (Lx * Ly * (zhi - zlo))
            z = pl[:, 2][:, None]
            lo = np.maximum(z - rc[None, :], zlo)
            hi = np.minimum(z + rc[None, :], zhi)
            frac = np.clip(hi - lo, 0.0, None) / (2.0 * rc[None, :])
            acc["rdf_ideal"][el] += rho * 4.0 * np.pi * rc ** 2 * dr * frac.sum(0)
            acc["rdf_nli"][el] += len(pl)
        acc["rdf_frames"] += 1

    # ------------------------------------------------------------ reactions
    def _mine(self, prev, cur, t, stage, rnd, kind, pos, cell, z_surf, env):
        ck = dict(zip(cur["tuples"], cur["keys"]))
        pk = dict(zip(prev["tuples"], prev["keys"]))
        chp = [a for a, (tp, k) in enumerate(zip(prev["tuples"], prev["keys"])) if ck.get(tp) != k]
        if not chp:
            return
        chc = [b for b, (tp, k) in enumerate(zip(cur["tuples"], cur["keys"])) if pk.get(tp) != k]
        parent = {}

        def find(x):
            while parent.setdefault(x, x) != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x, y):
            parent[find(x)] = find(y)

        for a in chp:
            find(("p", a))
            for b in np.unique(cur["a2f"][list(prev["tuples"][a])]):
                if b >= 0:
                    union(("p", a), ("c", int(b)))
        for b in chc:
            find(("c", b))
            for a in np.unique(prev["a2f"][list(cur["tuples"][b])]):
                if a >= 0:
                    union(("c", b), ("p", int(a)))
        comps = defaultdict(lambda: ([], []))
        for node in list(parent):
            r = find(node)
            comps[r][0 if node[0] == "p" else 1].append(node[1])
        for ps, cs in comps.values():
            R = Counter(prev["keys"][a] for a in ps)
            P = Counter(cur["keys"][b] for b in cs)
            com = R & P
            Rn, Pn = R - com, P - com
            if not Rn and not Pn:
                continue
            tr = []
            for a in ps:
                atoms = np.array(prev["tuples"][a])
                hv = atoms[self.heavy[atoms]]
                use = hv if len(hv) else atoms
                for b, n in Counter(cur["a2f"][use].tolist()).items():
                    ka, kb = prev["keys"][a], cur["keys"][b]
                    if ka != kb:
                        tr.append((ka, kb, int(n)))
            pat = np.concatenate([np.array(cur["tuples"][b]) for b in cs])
            n_ion = n_met = 0
            if len(self.li):
                lc = self.cfg["event_li_cutoffs"]
                li_i, _, d = cross_pairs(pos[self.li], pos[pat], cell[0, 0], cell[1, 1],
                                         max(lc["ion"], lc["metal"]))
                met = env["metallic"][li_i]
                n_ion = int(len(np.unique(li_i[(d <= lc["ion"]) & ~met])))
                n_met = int(len(np.unique(li_i[(d <= lc["metal"]) & met])))
            self.events.append({
                "t": t, "stage": stage, "round": rnd, "kind": kind,
                "R": tuple(sorted(Rn.elements())), "P": tuple(sorted(Pn.elements())),
                "tr": tr, "z_rel": float(pos[pat, 2].mean() - z_surf),
                "n_li_ion": n_ion, "n_li_metal": n_met, "n_atoms": int(len(pat))})

    # ------------------------------------------------------------ one frame
    def _frame(self, fr, keys, t, stage, rnd, acc, k):
        pos, cell = fr["pos"], fr["cell"]
        groups, tuples, fkeys, a2f = self._partition(pos, cell, keys, t)
        fcls = np.array([CLS[self.species[x]["cls"]] for x in fkeys], np.int8)
        cls_atom = np.full(self.N, -1, np.int8)
        nz = a2f >= 0
        cls_atom[nz] = fcls[a2f[nz]]
        env = self._li_env(pos, cell, fr["move"], cls_atom)
        zs = env["z_surf"]
        nb = np.bincount(cls_atom[cls_atom >= 0], minlength=4)
        ls = np.bincount(env["state"], minlength=len(LI_STATES))
        row = {"t": t, "stage": stage, "round": rnd, "energy": frame_energy(fr["info"]),
               "z_surf": zs, "n_frag": len(fkeys), "max_cluster": env["max_cluster"],
               "n_li_inorg": env["n_li_inorg"], "li_motif_F": env["motif"][0],
               "li_motif_O": env["motif"][1], "li_motif_FO": env["motif"][2]}
        row.update(self._layers(pos, zs, cls_atom, env, fr["tags"], fr["move"]))
        for c, i in CLS.items():
            row["atoms_" + c] = int(nb[i])
        for i, s in enumerate(LI_STATES):
            row["li_" + s] = int(ls[i])
        self.rows.append(row)
        self.counts.append(Counter(fkeys))
        relz = pos[:, 2] - zs
        for i in range(4):
            acc["prof_cls"][i] += np.histogram(relz[cls_atom == i], self.zbins)[0]
        lrel = relz[self.li]
        for s in range(len(LI_STATES)):
            acc["prof_li"][s] += np.histogram(lrel[env["state"] == s], self.zbins)[0]
        nonli = self.sym != "Li"
        for i in range(4):
            m = nonli & (cls_atom == i)
            acc["prof_mass"][i] += np.histogram(relz[m], self.zbins, weights=self.mass[m])[0]
        acc["prof_mass"][4] += np.histogram(lrel, self.zbins, weights=self.mass[self.li])[0]
        mob = fr["move"][self.li] & ~env["metallic"]
        tg = fr["tags"][self.li]
        acc["prof_li_tag"][0] += np.histogram(lrel[mob & (tg == 1)], self.zbins)[0]
        acc["prof_li_tag"][1] += np.histogram(lrel[mob & (tg != 1)], self.zbins)[0]
        acc["z_top"].append(row["z_top"])
        acc["prof_n"] += 1
        acc["n"] += 1
        if k % self.cfg["rdf"]["frame_stride"] == 0:
            self._rdf(acc, pos, cell, self.li[~env["metallic"]], cls_atom)
        if k % self.cfg["order"]["frame_stride"] == 0:
            m = (env["acls"] == CLS["inorganic"]) & ~env["metallic"][env["ia"]]
            res = li_polyhedra(pos, cell, self.li, self.anions, env["ia"][m], env["ib"][m],
                               self.cfg["order"], self.an_el)
            for key, v in res.items():
                acc["order"][key].append(v)
            acc["order_frames"] += 1
        self._last = (pos, fkeys, groups, zs, env)
        return {"tuples": tuples, "keys": fkeys, "a2f": a2f}

    # ------------------------------------------------------------ SEI layers
    def _layers(self, pos, zs, cls_atom, env, tags, move):
        """SEI top = given percentile of the heights of SEI-product atoms (organic or inorganic
        covalent fragments, plus Li+ coordinated mainly by them) above the Li surface. Inner,
        middle, outer = thirds of [0, z_top]; atoms below the surface count as inner."""
        lc = self.cfg["layers"]
        relz = pos[:, 2] - zs
        st = env["state"]
        lz = relz[self.li]
        inorg = np.concatenate([relz[(cls_atom == CLS["inorganic"]) & (self.sym != "Li")], lz[st == 2]])
        org = np.concatenate([relz[(cls_atom == CLS["organic"]) & (self.sym != "Li")], lz[st == 3]])
        prod = np.concatenate([inorg, org])
        prod = prod[prod > -2.0]
        out = {"z_top": np.nan}
        if prod.size >= lc["min_product_atoms"]:
            zt = float(max(np.percentile(prod, lc["z_top_percentile"]), 1e-6))
            out["z_top"] = zt
            b = (-np.inf, zt / 3.0, 2.0 * zt / 3.0, zt)
            for name, arr in (("inorg", inorg), ("org", org)):
                for k, lay in enumerate(("inner", "middle", "outer")):
                    out[f"{lay}_{name}"] = int(((arr >= b[k]) & (arr < b[k + 1])).sum())
        prec = relz[(cls_atom == CLS["precursor"]) & self.heavy]
        out["d_min_prec"] = float(prec.min()) if prec.size else np.nan
        mob = move[self.li] & ~env["metallic"]
        an = lz[mob & (tags[self.li] == 1)]
        out["anode_li_front"] = float(np.percentile(an, 90)) if an.size else np.nan
        out["n_li_anode_mobile"] = int(an.size)
        return out

    # ------------------------------------------------------------ main pass
    def run(self):
        cfg = self.cfg
        hy = dict(cfg.get("bond_hysteresis") or {})
        rj = dict(cfg.get("round_jump") or {})
        t_off, prev, prev_stage = 0.0, None, None
        prev_pos, prev_cell, prev_file = None, None, None
        tracker = None
        self.boundaries = []
        t_start = time.time()
        for stage, rnd, path in self.case["md_files"]:
            frames, n_drop_ = drop_abandoned_branches(list(iter_frames(path, cfg["frame_stride"])))
            if n_drop_:
                self.dropped = getattr(self, "dropped", 0) + n_drop_
                print(f"[frames] {self.case['name']}: {os.path.basename(path)}: {n_drop_} frame(s) of an abandoned "
                      "restart branch not used (MD time ran backwards)")
            if not frames:
                continue
            if self.sym is None or len(frames[0]["symbols"]) != self.N:
                self._setup(frames[0])
                prev, prev_pos, tracker = None, None, None
            if hy.get("enabled", True):
                if tracker is None:
                    tracker = BondTracker(self.bm, hy.get("on_scale", 1.0), hy.get("off_scale", 1.12))
                raw = [tracker.step(f["pos"], f["cell"]) for f in frames]
            else:
                raw = [self.bm.bonds(f["pos"], f["cell"]) for f in frames]
            filt = majority_filter(raw, cfg["bond_filter_half_window"])
            jump = False
            if prev_pos is not None and stage == prev_stage and len(frames[0]["pos"]) == len(prev_pos):
                jump = self._boundary(prev_pos, prev_cell, frames, prev_file, path, stage, rj)
            tl = []
            for k, f in enumerate(frames):
                tt = frame_time(f["info"])
                tl.append(tt if tt is not None else (k + 1) * cfg["dump_fs"] * cfg["frame_stride"] / 1000.0)
            # header times are per file (sei_akmc_v3); if a file carries cumulative times
            # instead, do not add the running offset a second time
            off = 0.0 if (t_off > 0 and tl[0] >= t_off - 1e-6) else t_off
            acc = self._new_acc(stage, rnd)
            for k, f in enumerate(frames):
                t = off + tl[k]
                st = self._frame(f, filt[k], t, stage, rnd, acc, k)
                if prev is not None:
                    if k > 0:
                        kind = "md"
                    elif stage != prev_stage:
                        kind = "stage_boundary"
                    else:
                        kind = "round_jump" if jump else "round_boundary"
                    self._mine(prev, st, t, stage, rnd, kind, f["pos"], f["cell"], self._last[3],
                               self._last[4])
                prev, prev_stage = st, stage
            acc["t_start"], acc["t_end"] = off + tl[0], off + tl[-1]
            acc["order"] = {kk: (np.concatenate(v) if v else np.zeros(0)) for kk, v in acc["order"].items()}
            zt = np.asarray(acc.pop("z_top"), float)
            acc["z_top_mean"] = float(np.nanmean(zt)) if np.isfinite(zt).any() else np.nan
            acc["n_frames"] = len(frames)
            acc["file"] = os.path.basename(path)
            self.files.append(acc)
            t_off = off + tl[-1]
            prev_pos, prev_cell, prev_file = frames[-1]["pos"].copy(), frames[-1]["cell"], path
            del frames, raw, filt
        transport = self.run_transport()
        return self._pack(transport, read_kmc_records(self.case), time.time() - t_start)

    def _boundary(self, p0, cell0, frames, f0, f1, stage, rj):
        """Continuity of a round restart (last frame of round k -> first frame of round k+1),
        judged against the frame-to-frame displacements inside round k+1 itself. The restart is
        a jump when its median OR its 99th-percentile atomic displacement exceeds `factor` times
        the largest value seen between consecutive frames of the new file. Events at a jump are
        labelled 'round_jump' and are kept out of the network and branching statistics."""
        Lx, Ly = cell0[0, 0], cell0[1, 1]

        def stats(a, b):
            d = mic(b - a, Lx, Ly)
            r = np.sqrt((d ** 2).sum(1))
            return float(np.median(r)), float(np.percentile(r, 99))
        med_b, p99_b = stats(p0, frames[0]["pos"])
        pairs = [stats(frames[k]["pos"], frames[k + 1]["pos"])
                 for k in range(min(len(frames) - 1, int(rj.get("baseline_pairs", 40))))]
        fac = float(rj.get("factor", 1.25))
        note = ""
        if pairs:
            med_max = max(x[0] for x in pairs)
            p99_max = max(x[1] for x in pairs)
            self._bl = (med_max, p99_max)
        elif getattr(self, "_bl", None) is not None:   # single-frame file: previous round's baseline
            med_max, p99_max = self._bl
            note = " (single-frame file; baseline of the previous round)"
        else:
            med_max = p99_max = np.nan
        if np.isfinite(med_max):
            jump = bool(med_b > fac * med_max or p99_b > fac * p99_max)
            verdict = ("jump" if jump else "continuous") + note
        else:
            jump, verdict = False, "no_baseline (single-frame file)"
        self.boundaries.append({"stage": stage, "from_file": os.path.basename(f0),
                                "to_file": os.path.basename(f1), "median_A": med_b, "p99_A": p99_b,
                                "infile_median_max_A": med_max, "infile_p99_max_A": p99_max,
                                "n_frames_to_file": len(frames), "verdict": verdict})
        return jump

    # ------------------------------------------------------------ transport
    def _md_transport_frames(self):
        """Pure MD: the last transport_md.window_ps of the MD trajectory (same length as the transport runs of
        the MD+kMC cases), x and y unwrapped by accumulating minimum-image steps between consecutive frames."""
        from collections import deque
        tm = {"window_ps": 20.0, **(self.cfg.get("transport_md") or {})}
        win = float(tm["window_ps"])
        buf, off, last = deque(), 0.0, None
        dtf = self.cfg.get("dump_fs", 100) / 1000.0
        k = 0
        for _s, _r, p in self.case["md_files"]:
            for fr in drop_abandoned_branches(list(iter_frames(p, 1)))[0]:
                t = frame_time(fr["info"])
                t = (k * dtf) if t is None else t + off
                if last is not None and t <= last:          # time restarted in a new file
                    off += last - t + dtf
                    t = last + dtf
                last = t
                k += 1
                buf.append((t, fr))
                while buf and t - buf[0][0] > win:
                    buf.popleft()
        if len(buf) < 20:
            return []
        out, prev, acc = [], None, None
        for t, fr in buf:
            pos = fr["pos"].astype(float)
            Lx, Ly = fr["cell"][0, 0], fr["cell"][1, 1]
            if prev is None:
                acc = pos.copy()
            else:
                d = pos - prev
                d[:, 0] -= Lx * np.round(d[:, 0] / Lx)
                d[:, 1] -= Ly * np.round(d[:, 1] / Ly)
                acc = acc + d
            prev = pos
            fr = dict(fr)
            fr["pos"] = acc.copy()
            fr["info"] = {**fr["info"], "time_ps": f"{t - buf[0][0]:.4f}"}
            out.append(fr)
        return out

    def run_transport(self):
        """Li+ transport from transport_unwrapped.extxyz (unwrapped coordinates written by the
        simulator). Populations are defined at t0 or from each ion's own trajectory; every
        curve is a direct multi-origin average - no rescaling, no extrapolation."""
        path = self.case.get("transport")
        tc = self.cfg["transport"]
        if path:
            source = iter_frames(path, tc["frame_stride"])
        elif self.case.get("mode") == "MD" and (self.cfg.get("transport_md") or {}).get("enabled", True):
            source = self._md_transport_frames()          # pure MD: last window of the trajectory itself
            if not source:
                return None
        else:
            return None
        P, pairs, times, t0 = [], [], [], None
        for k, fr in enumerate(source):
            if self.sym is None or len(fr["symbols"]) != self.N:
                self._setup(fr)
            pos, cell = fr["pos"], fr["cell"]
            Lx, Ly = cell[0, 0], cell[1, 1]
            if t0 is None:
                _, _, fkeys, a2f = self._partition(pos, cell, self.bm.bonds(pos, cell), None)
                fcls = np.array([CLS[self.species[x]["cls"]] for x in fkeys], np.int8)
                cls_atom = np.full(self.N, -1, np.int8)
                cls_atom[a2f >= 0] = fcls[a2f[a2f >= 0]]
                env = self._li_env(pos, cell, fr["move"], cls_atom)
                lay = self._layers(pos, env["z_surf"], cls_atom, env, fr["tags"], fr["move"])
                an_key = [fkeys[a2f[a]] if a2f[a] >= 0 else "" for a in self.anions]
                an_grp = [chem_group(k_, self.species[k_]["cls"]) if k_ else "unassigned" for k_ in an_key]
                t0 = {"state": env["state"].copy(), "fixed": env["fixed"].copy(),
                      "z_rel": pos[self.li, 2] - env["z_surf"], "z_top": lay["z_top"],
                      "tag": fr["tags"][self.li].copy(), "an_cls": cls_atom[self.anions].copy(),
                      "an_key": an_key, "an_grp": np.array(an_grp, dtype=object)}
            ia, ib, d = cross_pairs(pos[self.li], pos[self.anions], Lx, Ly, self.an_cut_max)
            m = d <= self.an_cut[ib] if len(ib) else np.zeros(0, bool)
            pairs.append(ia[m].astype(np.int64) * len(self.anions) + ib[m])
            P.append(pos[self.li].copy())   # file stores unwrapped coordinates
            tt = frame_time(fr["info"])
            times.append(tt if tt is not None else float(k))
        if len(P) < 20:
            return None
        P, times = np.array(P), np.array(times)
        dt = float(np.median(np.diff(times)))
        T, nli = P.shape[0], P.shape[1]
        na = len(self.anions)
        mob = ~t0["fixed"]
        st, tag, zr = t0["state"], t0["tag"], t0["z_rel"]
        base = mob & (st >= 2)

        # ---- per-ion descriptors from the ion's own trajectory
        n_tot = np.zeros(nli)
        n_ino = np.zeros(nli)
        inorg_an = t0["an_cls"] == CLS["inorganic"]
        for arr in pairs:
            li_i, an_i = np.divmod(arr, na)
            n_tot += np.bincount(li_i, minlength=nli)
            n_ino += np.bincount(li_i[inorg_an[an_i]], minlength=nli)
        f_inorg = np.divide(n_ino, n_tot, out=np.zeros(nli), where=n_tot > 0)
        span = np.max(np.linalg.norm(P - P[0][None], axis=2), axis=0)
        # layer at t0 (thirds of the SEI thickness of the first transport frame)
        zt = t0["z_top"]
        layer = np.full(nli, "above SEI", dtype=object)
        if np.isfinite(zt):
            layer[zr < zt] = "outer SEI"
            layer[zr < 2 * zt / 3] = "middle SEI"
            layer[zr < zt / 3] = "inner SEI"
        # dominant partner group at t0
        li0, an0 = np.divmod(pairs[0], na)
        partner = np.full(nli, "none", dtype=object)
        for i in np.unique(li0):
            g, c = np.unique(t0["an_grp"][an0[li0 == i]], return_counts=True)
            partner[i] = g[np.argmax(c)]

        maxlag = max(3, int(T * tc["max_lag_frac"]))
        lags = np.unique(np.round(np.logspace(0, np.log10(maxlag), 60)).astype(int))
        msd = np.zeros((len(lags), nli, 3))
        for i, L in enumerate(lags):
            dd = P[L:] - P[:-L]
            msd[i] = np.mean(dd * dd, axis=0)
        tl = lags * dt
        tot = msd.sum(2)
        fit = (tl >= tc["fit_start_frac"] * tl[-1]) & (tl <= tc["fit_end_frac"] * tl[-1])
        if fit.sum() < 3:
            fit = tl >= 0.2 * tl[-1]
        D_ion = np.polyfit(tl[fit], tot[fit], 1)[0] / 6.0 * 1e-4      # cm2/s, per ion

        # ---- immobilised inorganic Li (G0) and activity tiers of the remaining (active) Li+
        g0 = base & (f_inorg >= tc["pin_inorg_frac"]) & (span < tc["pin_span_A"])
        active = base & ~g0
        tier = np.full(nli, "", dtype=object)
        tier[g0] = "G0"
        if active.sum() >= 3:
            q1, q2 = np.quantile(D_ion[active], tc["tier_quantiles"])
            tier[active & (D_ion <= q1)] = "G1"
            tier[active & (D_ion > q1) & (D_ion <= q2)] = "G2"
            tier[active & (D_ion > q2)] = "G3"
        elif active.any():
            tier[active] = "G2"

        pops = {"Li+ all": base, "active Li+ (G1-G3)": active,
                "G0 immobilised inorganic": g0, "G1 low activity": tier == "G1",
                "G2 medium activity": tier == "G2", "G3 high activity": tier == "G3",
                "Li+ inorganic-coord.": base & (st == 2), "Li+ organic-coord.": base & (st == 3),
                "Li+ solvated": base & (st == 4),
                "Li+ anode-origin": base & (tag == 1), "Li+ salt-origin": base & (tag != 1),
                "metallic (mobile)": mob & (st == 1)}
        for lay in ("inner SEI", "middle SEI", "outer SEI", "above SEI"):
            pops[f"all | {lay}"] = base & (layer == lay)
            pops[f"active | {lay}"] = active & (layer == lay)
        for g in sorted(set(partner[base].tolist()) - {"none"}):
            pops[f"partner | {g}"] = base & (partner == g)
        pres = {}
        for name, m in pops.items():
            if m.sum() == 0:
                continue
            curve = msd[:, m, :].mean(1)
            pres[name] = {"n": int(m.sum()), "msd": curve, **_fit_msd(tl, curve, tc)}

        # ---- transport modes over a lag tau: rattling (dr < r_cage), hop (shell exchanged,
        #      Jaccard < shell_keep_jaccard), vehicular (moved with its shell)
        L = max(1, int(round(tc["mode_lag_ps"] / dt)))
        shells = []
        for arr in pairs:
            li_i, an_i = np.divmod(arr, na)
            o = np.argsort(li_i, kind="stable")
            li_i, an_i = li_i[o], an_i[o]
            u, s_, c_ = np.unique(li_i, return_index=True, return_counts=True)
            d_ = {int(a): frozenset(an_i[b:b + n].tolist()) for a, b, n in zip(u, s_, c_)}
            shells.append(d_)
        mode = np.zeros((nli, 3))          # rattle, hop, vehicular counts
        dr2 = np.zeros((nli, 2))           # sum dr^2 of hop / vehicular windows
        empty = frozenset()
        step = max(1, L // 4)
        for f in range(0, T - L, step):
            dr = np.linalg.norm(P[f + L] - P[f], axis=1)
            a_, b_ = shells[f], shells[f + L]
            for i in np.flatnonzero(base):
                if dr[i] < tc["r_cage_A"]:
                    mode[i, 0] += 1
                    continue
                s0, s1 = a_.get(i, empty), b_.get(i, empty)
                un = len(s0 | s1)
                jac = len(s0 & s1) / un if un else 1.0
                j = 1 if jac < tc["shell_keep_jaccard"] else 2
                mode[i, j] += 1
                dr2[i, j - 1] += dr[i] ** 2
        modes = {}
        for name, m in pops.items():
            if m.sum() == 0 or name.startswith("metallic"):
                continue
            c = mode[m].sum(0)
            n_win = c.sum()
            if n_win == 0:
                continue
            fl = dr2[m].sum(0)
            modes[name] = {"rattle": c[0] / n_win, "hop": c[1] / n_win, "vehicular": c[2] / n_win,
                           "hop_rate_ps": c[1] / (n_win * L * dt),
                           "hop_flux_share": fl[0] / fl.sum() if fl.sum() > 0 else np.nan,
                           "n_windows": int(n_win)}

        # ---- first-shell residence: continuous contact, gaps <= residence_gap_ps bridged
        gap = max(0, int(round(tc["residence_gap_ps"] / dt)))
        frames_of = defaultdict(list)
        for f, arr in enumerate(pairs):
            for p in arr.tolist():
                frames_of[p].append(f)
        runs = {"class": defaultdict(list), "group": defaultdict(list), "species": defaultdict(list)}
        for p, fl in frames_of.items():
            li_i, an = divmod(p, na)
            if t0["fixed"][li_i]:
                continue
            c = int(t0["an_cls"][an])
            f = np.array(fl)
            br = np.flatnonzero(np.diff(f) > gap + 1)
            s = np.r_[f[0], f[br + 1]]
            e = np.r_[f[br], f[-1]]
            Ls = (e - s + 1).tolist()
            runs["class"][CLASSES[c] if c >= 0 else "unassigned"].extend(Ls)
            runs["group"][t0["an_grp"][an]].extend(Ls)
            if t0["an_key"][an]:
                runs["species"][t0["an_key"][an]].extend(Ls)
        ks = np.r_[0, np.unique(np.round(np.logspace(0, np.log10(maxlag), 50)).astype(int))]

        def surv(Ls):
            Ls = np.array(Ls)
            C = np.array([np.clip(Ls - kk, 0, None).sum() / Ls.sum() for kk in ks])
            half = np.flatnonzero(C <= 0.5)
            return {"t": ks * dt, "C": C, "tau_int_ps": float(_TRAPZ(C, ks * dt)),
                    "tau_half_ps": float(ks[half[0]] * dt) if half.size else np.nan,
                    "decayed_below_1e": bool(C[-1] < np.exp(-1)), "n_runs": int(len(Ls))}

        res = {kind: {name: surv(Ls) for name, Ls in d.items()
                      if kind != "species" or len(Ls) >= tc["min_runs_species"]}
               for kind, d in runs.items()}
        ions = {"state": st, "tag": tag, "z_rel": zr, "layer": layer, "partner": partner,
                "f_inorg": f_inorg, "span_A": span, "D_ion": D_ion, "tier": tier, "base": base,
                "msd_last_A2": tot[-1]}
        return {"dt_ps": dt, "n_frames": T, "duration_ps": float(times[-1] - times[0]),
                "lags_ps": tl, "pops": pres, "residence": res["class"],
                "residence_group": res["group"], "residence_species": res["species"],
                "modes": modes, "mode_lag_ps": L * dt, "ions": ions, "z_top0": zt}

    # ------------------------------------------------------------ pack
    def _pack(self, transport, kmc, wall):
        keys = sorted(set().union(*self.counts)) if self.counts else []
        kidx = {k: i for i, k in enumerate(keys)}
        M = np.zeros((len(self.counts), len(keys)), np.int32)
        for r, c in enumerate(self.counts):
            for k, v in c.items():
                M[r, kidx[k]] = v
        cols = sorted(set().union(*[set(r) for r in self.rows])) if self.rows else []
        frames = {c: np.array([r.get(c, np.nan) if r.get(c) is not None else np.nan for r in self.rows], float)
                  for c in cols}
        final = None
        if self.rows:
            pos, fkeys, groups, zs, env = self._last
            final = {"frag_keys": fkeys,
                     "frag_zrel": np.array([pos[g, 2].mean() - zs for g in groups]),
                     "frag_natoms": np.array([len(g) for g in groups]),
                     "li_state": env["state"].copy(), "li_zrel": pos[self.li, 2] - zs,
                     "z_top": self.rows[-1].get("z_top", np.nan)}
        return {"version": VERSION, "name": self.case["name"], "group": self.case["group"],
                "root": self.case["root"], "area_A2": self.area, "frames": frames,
                "count_keys": keys, "counts": M, "species": self.species,
                "events": self.events, "files": self.files, "final": final,
                "zbins": self.zbins, "r_c": self.r_c, "transport": transport,
                "kmc": kmc, "wall_s": wall,
                "md_files": [(s, r, os.path.basename(p)) for s, r, p in self.case["md_files"]],
                "boundaries": getattr(self, "boundaries", []), "dropped_frames": getattr(self, "dropped", 0)}


def _fit_msd(t, curve, tc):
    tot = curve.sum(1)
    xy = curve[:, 0] + curve[:, 1]
    z = curve[:, 2]
    tmax = t[-1]
    m = (t >= tc["fit_start_frac"] * tmax) & (t <= tc["fit_end_frac"] * tmax)
    if m.sum() < 3:
        m = t >= 0.2 * tmax
    out = {"fit_window_ps": (float(t[m][0]), float(t[m][-1]))}
    for name, y, dim in (("D", tot, 6.0), ("Dxy", xy, 4.0), ("Dz", z, 2.0)):
        out[name] = float(np.polyfit(t[m], y[m], 1)[0] / dim * 1e-4)  # A^2/ps -> cm^2/s
    ok = m & (tot > 0)
    out["alpha"] = float(np.polyfit(np.log(t[ok]), np.log(tot[ok]), 1)[0]) if ok.sum() >= 3 else np.nan
    return out


def analyze_case(case, cfg, cache_dir, rebuild=False) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    sig = case_signature(case, cfg)
    path = os.path.join(cache_dir, f"{case['name']}.pkl")
    if not rebuild and os.path.isfile(path):
        try:
            with open(path, "rb") as fh:
                head = pickle.load(fh)
            if head.get("signature") == sig and \
                    os.path.normpath(str(head.get("root", ""))) == os.path.normpath(case["root"]):
                return path
        except Exception:
            pass
    res = CaseAnalyzer(case, cfg).run()
    res["signature"] = sig
    tmp = f"{path}.{os.getpid()}.tmp"                 # one temporary file per worker process
    with open(tmp, "wb") as fh:
        pickle.dump(res, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    return path
