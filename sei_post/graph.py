"""Covalent connectivity, species identity and chemical class.

Species identity = Hill formula + Weisfeiler-Lehman hash of the element-labelled
covalent graph (H included). Two fragments get the same key only if their
connectivity is identical (up to WL resolution), i.e. the ID used in every table
and figure is tied to ONE graph, from which its 2D depiction is also drawn.
"""
from __future__ import annotations

import hashlib
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

GAS_FORMULAS = {"H2", "CO", "CO2", "C2H4", "CH4", "H2O", "HF", "C2H2", "C2H6", "O2"}


# ------------------------------------------------------------------ formula/hash
def hill_formula(elems) -> str:
    c = Counter(elems)
    parts = []
    if "C" in c:
        for e in ("C", "H"):
            if e in c:
                n = c.pop(e)
                parts.append(e + (str(n) if n > 1 else ""))
    for e in sorted(c):
        parts.append(e + (str(c[e]) if c[e] > 1 else ""))
    return "".join(parts)


def _h(s: str) -> str:
    return hashlib.md5(s.encode()).hexdigest()[:12]


def wl_hash(elems, edges, iters: int = 4) -> str:
    n = len(elems)
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    labels = list(elems)
    hist = list(labels)
    for _ in range(iters):
        labels = [_h(labels[i] + "|" + ",".join(sorted(labels[j] for j in adj[i])))
                  for i in range(n)]
        hist.extend(labels)
    return _h(";".join(sorted(hist)))


def species_key(elems, edges) -> str:
    return f"{hill_formula(elems)}#{wl_hash(elems, edges)}"


def ring_count(n_atoms: int, edges) -> int:
    return max(0, len(edges) - n_atoms + 1)


# Reference connectivities of the electrolyte precursors (chemical definitions).
REFERENCE_SPECIES = {
    "EC": (["C", "O", "O", "O", "C", "C", "H", "H", "H", "H"],
           [(0, 1), (0, 2), (0, 3), (2, 4), (3, 5), (4, 5), (4, 6), (4, 7), (5, 8), (5, 9)]),
    "FSI": (["N", "S", "S", "O", "O", "O", "O", "F", "F"],
            [(0, 1), (0, 2), (1, 3), (1, 4), (1, 7), (2, 5), (2, 6), (2, 8)]),
    "PF6": (["P"] + ["F"] * 6, [(0, k) for k in range(1, 7)]),
}
PRECURSOR_KEYS = {species_key(*v): name for name, v in REFERENCE_SPECIES.items()}


def classify(key: str, elems, edges) -> str:
    """precursor | gas | organic (>=1 C-H bond) | inorganic (no C-H bond).
    No formal charge is assigned: the MLFF trajectory carries no charge information."""
    if key in PRECURSOR_KEYS:
        return "precursor"
    if key.split("#")[0] in GAS_FORMULAS:
        return "gas"
    for a, b in edges:
        if {elems[a], elems[b]} == {"C", "H"}:
            return "organic"
    return "inorganic"


# ------------------------------------------------------------------ geometry
def mic(d: np.ndarray, Lx: float, Ly: float) -> np.ndarray:
    d[:, 0] -= Lx * np.round(d[:, 0] / Lx)
    d[:, 1] -= Ly * np.round(d[:, 1] / Ly)
    return d


def _zbox(zs, rmax):
    z0 = float(np.min(zs)) - 0.5
    return z0, float(np.max(zs)) - z0 + 2.0 * rmax + 1.0


def _wrap(p, Lx, Ly, z0):
    q = np.array(p, dtype=float, copy=True)
    q[:, 0] = np.mod(q[:, 0], Lx)
    q[:, 1] = np.mod(q[:, 1], Ly)
    q[q[:, 0] >= Lx, 0] = 0.0
    q[q[:, 1] >= Ly, 1] = 0.0
    q[:, 2] -= z0
    return q


_E = (np.zeros(0, int), np.zeros(0, int), np.zeros(0))


def self_pairs(p, Lx, Ly, rmax):
    """All pairs i<j within rmax; periodic in x,y, open in z (slab)."""
    if len(p) < 2:
        return _E
    z0, Lz = _zbox(p[:, 2], rmax)
    q = _wrap(p, Lx, Ly, z0)
    pr = cKDTree(q, boxsize=[Lx, Ly, Lz]).query_pairs(rmax, output_type="ndarray")
    if len(pr) == 0:
        return _E
    d = mic(q[pr[:, 1]] - q[pr[:, 0]], Lx, Ly)
    return pr[:, 0], pr[:, 1], np.linalg.norm(d, axis=1)


def cross_pairs(pa, pb, Lx, Ly, rmax):
    if len(pa) == 0 or len(pb) == 0:
        return _E
    z0, Lz = _zbox(np.concatenate([pa[:, 2], pb[:, 2]]), rmax)
    ta = cKDTree(_wrap(pa, Lx, Ly, z0), boxsize=[Lx, Ly, Lz])
    tb = cKDTree(_wrap(pb, Lx, Ly, z0), boxsize=[Lx, Ly, Lz])
    sm = ta.sparse_distance_matrix(tb, rmax, output_type="ndarray")
    if len(sm) == 0:
        return _E
    return sm["i"].astype(int), sm["j"].astype(int), sm["v"].astype(float)


def unwrap_coords(p, edges, Lx, Ly):
    n = len(p)
    out = np.array(p, dtype=float, copy=True)
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    seen = np.zeros(n, bool)
    for root in range(n):
        if seen[root]:
            continue
        seen[root] = True
        stack = [root]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if not seen[v]:
                    d = mic((p[v] - out[u])[None, :].copy(), Lx, Ly)[0]
                    out[v] = out[u] + d
                    seen[v] = True
                    stack.append(v)
    return out - out.mean(0)


# ------------------------------------------------------------------ bonds
class BondModel:
    """Distance-criterion covalent bonds between non-Li atoms. Monovalent atoms
    (H, F) keep only their best bond (smallest d/d_cut) - removes H/F bridges."""

    def __init__(self, symbols, cutoffs: dict):
        self.sym = np.asarray(symbols)
        self.N = len(symbols)
        els = sorted(set(symbols))
        eid = {e: i for i, e in enumerate(els)}
        self.e = np.array([eid[s] for s in symbols])
        self.cut = np.zeros((len(els), len(els)))
        for k, v in cutoffs.items():
            a, b = k.split("-")
            if a in eid and b in eid:
                self.cut[eid[a], eid[b]] = self.cut[eid[b], eid[a]] = float(v)
        self.rmax = float(self.cut.max()) if self.cut.max() > 0 else 2.0
        self.nonmetal = np.where(self.sym != "Li")[0]
        self.mono = np.isin(self.sym, ["H", "F"])

    def bonds(self, pos, cell) -> np.ndarray:
        Lx, Ly = cell[0, 0], cell[1, 1]
        sub = self.nonmetal
        a, b, d = self_pairs(pos[sub], Lx, Ly, self.rmax)
        i, j = sub[a], sub[b]
        c = self.cut[self.e[i], self.e[j]]
        m = (c > 0) & (d <= c) & (d > 0.3)
        i, j, d, c = i[m], j[m], d[m], c[m]
        if len(i):
            keep = np.zeros(len(i), bool)
            used = np.zeros(self.N, bool)
            mono = self.mono
            for k in np.argsort(d / c):
                ii, jj = i[k], j[k]
                if (mono[ii] and used[ii]) or (mono[jj] and used[jj]):
                    continue
                keep[k] = True
                if mono[ii]:
                    used[ii] = True
                if mono[jj]:
                    used[jj] = True
            i, j = i[keep], j[keep]
        lo, hi = np.minimum(i, j), np.maximum(i, j)
        return np.unique(lo.astype(np.int64) * self.N + hi)


class BondTracker:
    """Hysteresis (two-threshold) bond detection along a trajectory.

    A pair becomes bonded when d <= on_scale * d_cut and stays bonded until d > off_scale * d_cut,
    so a bond whose length oscillates around d_cut is no longer created and broken frame after
    frame. Monovalent atoms (H, F) keep a single partner; the current partner is kept as long as
    that bond survives the hysteresis, so H/F transfer is counted only when the old bond is
    really broken. on_scale = off_scale = 1 reproduces BondModel.bonds exactly.
    """

    def __init__(self, bm, on_scale=1.0, off_scale=1.12):
        self.bm = bm
        self.on, self.off = float(on_scale), float(max(off_scale, on_scale))
        self.reset()

    def reset(self):
        self.state = np.zeros(0, np.int64)

    def step(self, pos, cell):
        bm, N = self.bm, self.bm.N
        Lx, Ly = cell[0, 0], cell[1, 1]
        sub = bm.nonmetal
        a, b, d = self_pairs(pos[sub], Lx, Ly, bm.rmax * self.off)
        i, j = sub[a], sub[b]
        c = bm.cut[bm.e[i], bm.e[j]]
        m = (c > 0) & (d > 0.3) & (d <= c * self.off)
        i, j, r = i[m], j[m], d[m] / c[m]
        lo, hi = np.minimum(i, j), np.maximum(i, j)
        key = lo.astype(np.int64) * N + hi
        old = np.isin(key, self.state)
        ok = (r <= self.on) | (old & (r <= self.off))
        lo, hi, r, key, old = lo[ok], hi[ok], r[ok], key[ok], old[ok]
        if len(key):
            keep = np.ones(len(key), bool)
            mono = bm.mono
            if mono[lo].any() or mono[hi].any():
                keep[:] = False
                used = np.zeros(N, bool)
                for k in np.lexsort((r, ~old)):          # surviving bonds first, then shortest
                    ii, jj = lo[k], hi[k]
                    if (mono[ii] and used[ii]) or (mono[jj] and used[jj]):
                        continue
                    keep[k] = True
                    if mono[ii]:
                        used[ii] = True
                    if mono[jj]:
                        used[jj] = True
            key = key[keep]
        self.state = np.unique(key)
        return self.state


def majority_filter(key_list, w: int):
    """Bond present at frame k iff present in >50 % of frames [k-w, k+w]
    (removes thermal flicker of distance-based bonds; same idea as the
    persistent-bond criterion of the MD driver)."""
    if w <= 0:
        return list(key_list)
    out = []
    n = len(key_list)
    for k in range(n):
        win = key_list[max(0, k - w): min(n, k + w + 1)]
        if len(win) == 1:
            out.append(win[0])
            continue
        u, c = np.unique(np.concatenate(win), return_counts=True)
        out.append(u[2 * c > len(win)])
    return out


# ------------------------------------------------------------------ chemical groups
# Used for coordination partners (residence, conditional diffusion) and for the
# "solid unit" families. Pure formula/class rules - written out so they can be quoted
# in a Methods section; no species is assigned by name or by a template.
ATOMIC_MASS = {"H": 1.008, "Li": 6.941, "B": 10.81, "C": 12.011, "N": 14.007, "O": 15.999,
               "F": 18.998, "Si": 28.085, "P": 30.974, "S": 32.06, "Cl": 35.45}
CHEM_GROUPS = ("fluoride", "oxide/hydroxide", "carbonate/C-oxide", "S/N/P fragment",
               "other inorganic", "organic product", "solvent (intact)", "salt anion (intact)", "gas")
SOLID_FAMILIES = ("LiF", "Li$_x$O", "carbonate / C$_x$O$_y$", "S/N/P inorganic",
                  "oligomer (\u22654 C)", "solvent fragment (\u22643 C)")


def _elements(formula: str):
    import re
    out = {}
    for e, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        out[e] = out.get(e, 0) + (int(n) if n else 1)
    return out


def chem_group(key: str, cls: str) -> str:
    """Chemical group of a fragment from its covalent class and formula only.
    inorganic: F -> fluoride; only O/H -> oxide/hydroxide; contains S, N or P -> S/N/P
    fragment; C with O (and/or H, F) -> carbonate/C-oxide; otherwise other inorganic."""
    f = key.split("#")[0]
    el = set(_elements(f))
    if cls == "precursor":
        return "solvent (intact)" if "C" in el else "salt anion (intact)"
    if cls == "gas":
        return "gas"
    if cls == "organic":
        return "organic product"
    if f == "F":
        return "fluoride"
    if el <= {"O", "H"}:
        return "oxide/hydroxide"
    if el & {"S", "N", "P"}:
        return "S/N/P fragment"
    if "C" in el:
        return "carbonate/C-oxide"
    return "other inorganic"


def solid_family(key: str, cls: str):
    """Solid-SEI unit family (None for precursors and gases). Organic fragments are split by
    carbon count: >= 4 C 'oligomer', <= 3 C 'solvent fragment'."""
    if cls in ("precursor", "gas"):
        return None
    g = chem_group(key, cls)
    if g == "fluoride":
        return SOLID_FAMILIES[0]
    if g == "oxide/hydroxide":
        return SOLID_FAMILIES[1]
    if g == "carbonate/C-oxide":
        return SOLID_FAMILIES[2]
    if g in ("S/N/P fragment", "other inorganic"):
        return SOLID_FAMILIES[3]
    nc = _elements(key.split("#")[0]).get("C", 0)
    return SOLID_FAMILIES[4] if nc >= 4 else SOLID_FAMILIES[5]
