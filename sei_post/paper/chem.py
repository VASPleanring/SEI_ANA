"""Chemical definitions of sei_post.paper, built ONLY on the definitions of the main analysis.

* Fragments: connected components of the covalent bond graph of the non-Li atoms, identity = graph.species_key,
  class = graph.classify (identical to case_analysis.CaseAnalyzer._partition).
* Metallic Li / Li surface / Li state: identical to case_analysis.CaseAnalyzer._li_env (li_metal_cutoff,
  li_metal_min_neighbors, li_coord_cutoffs; fixed Li are metallic; z_surf = 95th percentile of metallic Li heights).
* Atom origins: every atom is labelled from the FIRST analysed frame: the precursor molecule it belongs to and its
  role in it (EC: Cc carbonyl C, Oc carbonyl O, Or ring O, Ca ring CH2 carbon, H; FSI: N, S, O, F; PF6: P, F), Li by
  its tag (1 = anode, else salt), anything else 'other:<formula>'. Atom indices are constant along the trajectory,
  so the label of an atom says where it came from at every later time.
* Motifs: rule-based families of fragments used in Figures 4 and 5 (formula + graph; written out in MOTIF_RULES).
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from ..graph import PRECURSOR_KEYS, classify, cross_pairs, hill_formula, self_pairs, species_key

PRECURSOR_NAME = {"EC": "EC", "FSI": "FSI-", "PF6": "PF6-"}
MOTIFS = ("EC", "FSI-", "PF6-", "C (carbide)", "O2-", "F-", "CO3 2-", "glycolate", "alkyl carbonate", "CO", "CO2",
          "C2H4", "anion fragment", "other inorganic", "other organic", "other gas")
MOTIF_RULES = {
    "C (carbide)": "fragment of carbon atoms only (C, C2, ...): Li carbide / atomic C",
    "O2-": "single O without covalent bonds (Li2O-like)",
    "F-": "single F without covalent bonds (LiF-like)",
    "CO3 2-": "formula CO3, the C bonded to three O",
    "glycolate": "C2H4O2 with O-CH2-CH2-O connectivity (ethylene glycolate / ethylene dioxide)",
    "alkyl carbonate": "organic fragment with a C bonded to three O and no H (ROCO2-, LEDC-like)",
    "anion fragment": "carbon-free fragment containing S, N or P (salt decomposition products)",
    "CO / CO2 / C2H4": "by formula",
}
FEATURE_OF = {"EC": "electrolyte", "FSI-": "electrolyte", "PF6-": "electrolyte", "CO": "gas", "CO2": "gas",
              "C2H4": "gas", "other gas": "gas"}
LI_STATES = ("metal_fixed", "metal", "Li+_inorganic", "Li+_organic", "Li+_solvated", "Li_other")
CLASSES = ("precursor", "organic", "inorganic", "gas")
CLS = {c: i for i, c in enumerate(CLASSES)}


class Partitioner:
    """Fragments of one frame (copy of CaseAnalyzer._partition without the per-run bookkeeping)."""

    def __init__(self, sym):
        self.sym = np.asarray(sym)
        self.N = len(self.sym)
        self.nonmetal = np.where(self.sym != "Li")[0]
        self.memo = {}
        self.species = {}

    def __call__(self, keys):
        N = self.N
        keys = np.asarray(keys, np.int64)
        i, j = keys // N, keys % N
        g = csr_matrix((np.ones(len(keys), np.int8), (i, j)), shape=(N, N))
        _, lab = connected_components(g, directed=False)
        nm = self.nonmetal
        order = nm[np.argsort(lab[nm], kind="stable")]
        groups = np.split(order, np.flatnonzero(np.diff(lab[order])) + 1) if len(order) else []
        elab = lab[i]
        eo = np.argsort(elab, kind="stable")
        u, st = np.unique(elab[eo], return_index=True)
        en = np.append(st[1:], len(eo))
        espan = {int(a): (int(b), int(c)) for a, b, c in zip(u, st, en)}
        fkeys = []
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
                if len(self.memo) > 200000:
                    self.memo.clear()
                self.memo[mk] = sk
                if sk not in self.species:
                    self.species[sk] = {"formula": sk.split("#")[0], "elems": elems, "edges": ledges,
                                        "cls": classify(sk, elems, ledges)}
            fkeys.append(sk)
            a2f[atoms] = fi
        return groups, fkeys, a2f


def _adj(n, edges):
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    return adj


def motif_of(key, info):
    """Motif family of a fragment (rules in MOTIF_RULES)."""
    if key in PRECURSOR_KEYS:
        return PRECURSOR_NAME.get(PRECURSOR_KEYS[key], "EC")
    f = info["formula"]
    elems, edges = info["elems"], info["edges"]
    els = set(elems)
    if els <= {"C"}:
        return "C (carbide)"
    if f == "O":
        return "O2-"
    if f == "F":
        return "F-"
    if f in ("CO", "CO2", "C2H4"):
        return f
    adj = _adj(len(elems), edges)
    c3o = [k for k, e in enumerate(elems) if e == "C" and sum(elems[j] == "O" for j in adj[k]) == 3
           and not any(elems[j] == "H" for j in adj[k])]
    if f == "CO3" and c3o:
        return "CO3 2-"
    if f == "C2H4O2":
        cs = [k for k, e in enumerate(elems) if e == "C"]
        ok = all(sum(elems[j] == "H" for j in adj[c]) == 2 and sum(elems[j] == "O" for j in adj[c]) == 1
                 for c in cs) and any(elems[j] == "C" for j in adj[cs[0]])
        if ok:
            return "glycolate"
    cls = info["cls"]
    if cls == "organic" and c3o:
        return "alkyl carbonate"
    if "C" not in els and els & {"S", "N", "P"}:
        return "anion fragment"
    if cls == "gas":
        return "other gas"
    if cls == "organic":
        return "other organic"
    return "other inorganic"


def feature_of(motif):
    return FEATURE_OF.get(motif, motif)


def ec_roles(tp, elems, edges):
    """Role of every atom of one EC fragment: Cc, Oc, Or (two), Ca (two, Ca[i] bonded to Or[i]), H."""
    adj = _adj(len(elems), edges)
    cc = [k for k, e in enumerate(elems) if e == "C" and not any(elems[j] == "H" for j in adj[k])]
    if len(cc) != 1:
        return None
    cc = cc[0]
    os_ = [j for j in adj[cc] if elems[j] == "O"]
    oc = [j for j in os_ if len(adj[j]) == 1]
    orr = [j for j in os_ if len(adj[j]) == 2]
    if len(oc) != 1 or len(orr) != 2:
        return None
    ca = []
    for o in orr:
        c = [j for j in adj[o] if j != cc and elems[j] == "C"]
        if len(c) != 1:
            return None
        ca.append(c[0])
    hs = [k for k, e in enumerate(elems) if e == "H"]
    g = lambda k: int(tp[k])
    return {"Cc": g(cc), "Oc": g(oc[0]), "Or": [g(orr[0]), g(orr[1])], "Ca": [g(ca[0]), g(ca[1])],
            "H": [g(h) for h in hs]}


def bond_label(mtype, roles_of_atom, a, b, sym):
    """Readable label of an original bond of a precursor molecule."""
    ra, rb = roles_of_atom.get(a, sym[a]), roles_of_atom.get(b, sym[b])
    if mtype == "EC":
        s = {ra, rb}
        if s == {"Cc", "Oc"}:
            return "C=O (carbonyl)"
        if s == {"Cc", "Or"}:
            return "acyl C-O (Cc-Or)"
        if s == {"Or", "Ca"}:
            return "alkyl O-C (Or-CH2)"
        if s == {"Ca"}:
            return "C-C (CH2-CH2)"
        if s == {"Ca", "H"}:
            return "C-H"
    e = sorted([str(sym[a]), str(sym[b])])
    return f"{e[0]}-{e[1]}"


def initial_labels(sym, tags, groups, fkeys, species, keys, N):
    """Origin label and role of every atom, and the list of precursor molecules with their original bonds."""
    sym = np.asarray(sym)
    origin = np.array(["other"] * N, dtype=object)
    role = np.array([""] * N, dtype=object)
    li = np.flatnonzero(sym == "Li")
    origin[li] = np.where(np.asarray(tags)[li] == 1, "Li:anode", "Li:salt")
    role[li] = "Li"
    keys = np.asarray(keys, np.int64)
    lo, hi = keys // N, keys % N
    mols = []
    for atoms, k in zip(groups, fkeys):
        info = species[k]
        name = PRECURSOR_KEYS.get(k)
        tp = tuple(int(a) for a in atoms)
        if name is None:
            origin[list(tp)] = "other:" + info["formula"]
            role[list(tp)] = sym[list(tp)]
            continue
        roles_of = {}
        if name == "EC":
            r = ec_roles(tp, info["elems"], info["edges"])
            if r is None:
                origin[list(tp)] = "other:" + info["formula"]
                continue
            roles_of[r["Cc"]] = "Cc"
            roles_of[r["Oc"]] = "Oc"
            for a in r["Or"]:
                roles_of[a] = "Or"
            for a in r["Ca"]:
                roles_of[a] = "Ca"
            for a in r["H"]:
                roles_of[a] = "H"
        else:
            r = {}
            for a in tp:
                roles_of[a] = str(sym[a])
        mtype = {"EC": "EC", "FSI": "FSI", "PF6": "PF6"}[name]
        for a in tp:
            origin[a] = f"{mtype}:{roles_of[a]}"
            role[a] = roles_of[a]
        s = set(tp)
        m = np.isin(lo, list(s)) & np.isin(hi, list(s))
        bonds = [(int(x), bond_label(mtype, roles_of, int(x) // N, int(x) % N, sym)) for x in keys[m]]
        mols.append({"mol": len(mols), "type": mtype, "atoms": list(tp), "roles": r if mtype == "EC" else {},
                     "bonds": bonds})
    return origin, role, mols


class LiEnv:
    """Metallic Li, Li surface and Li state, identical to CaseAnalyzer._li_env."""

    def __init__(self, sym, cfg, extra_cn=None):
        self.sym = np.asarray(sym)
        self.cfg = cfg
        self.li = np.flatnonzero(self.sym == "Li")
        lc = dict(cfg["li_coord_cutoffs"])
        self.anions = np.flatnonzero(np.isin(self.sym, list(lc)))
        self.an_cut = np.array([lc[s] for s in self.sym[self.anions]]) if len(self.anions) else np.zeros(0)
        self.an_max = float(self.an_cut.max()) if len(self.an_cut) else 2.5
        self.an_el = self.sym[self.anions]
        ex = dict(extra_cn or {})
        self.cn_el = list(lc) + [e for e in ex if e not in lc]
        self.cn_cut = {**lc, **ex}

    def metallic(self, pos, cell, move):
        cfg, li = self.cfg, self.li
        Lx, Ly = cell[0, 0], cell[1, 1]
        nli = len(li)
        pl = pos[li]
        a, b, _ = self_pairs(pl, Lx, Ly, cfg["li_metal_cutoff"])
        nll = np.bincount(a, minlength=nli) + np.bincount(b, minlength=nli)
        ia, ib, d = cross_pairs(pl, pos[self.anions], Lx, Ly, self.an_max)
        m = d <= self.an_cut[ib] if len(ib) else np.zeros(0, bool)
        ia, ib = ia[m], ib[m]
        nan = np.bincount(ia, minlength=nli)
        fixed = ~np.asarray(move, bool)[li]
        met = fixed | ((nll >= cfg["li_metal_min_neighbors"]) & (nan == 0))
        z_surf = float(np.percentile(pl[met, 2], 95)) if met.any() else float(pl[:, 2].min())
        return met, fixed, z_surf, ia, ib

    def state(self, pos, cell, move, cls_atom):
        """(state per Li, metallic, z_surf, Li-anion pairs ia/ib) as in CaseAnalyzer._li_env."""
        met, fixed, z_surf, ia, ib = self.metallic(pos, cell, move)
        nli = len(self.li)
        acls = cls_atom[self.anions[ib]].astype(int) if len(ib) else np.zeros(0, int)
        cnt = np.zeros((nli, 4), int)
        ok = acls >= 0
        np.add.at(cnt, (ia[ok], acls[ok]), 1)
        stack = np.stack([cnt[:, CLS["inorganic"]], cnt[:, CLS["organic"]] + cnt[:, CLS["gas"]],
                          cnt[:, CLS["precursor"]]], 1)
        nan = np.bincount(ia, minlength=nli)
        st = np.full(nli, 5, np.int8)
        has = nan > 0
        st[has] = 2 + np.argmax(stack[has], axis=1)
        st[met & ~fixed] = 1
        st[fixed] = 0
        return st, met, z_surf, ia, ib

    def coordination(self, pos, cell, sel):
        """Coordination numbers of the Li in `sel` (local Li indices) by element: (len(sel), len(cn_el))."""
        Lx, Ly = cell[0, 0], cell[1, 1]
        out = np.zeros((len(sel), len(self.cn_el)))
        if not len(sel):
            return out
        for k, el in enumerate(self.cn_el):
            xi = np.flatnonzero(self.sym == el)
            if not len(xi):
                continue
            ia, _ib, _d = cross_pairs(pos[self.li[sel]], pos[xi], Lx, Ly, float(self.cn_cut[el]))
            out[:, k] = np.bincount(ia, minlength=len(sel))
        return out


def mid_point(pa, pb, Lx, Ly):
    d = pb - pa
    d[..., 0] -= Lx * np.round(d[..., 0] / Lx)
    d[..., 1] -= Ly * np.round(d[..., 1] / Ly)
    return pa + 0.5 * d


def formula_counter(f):
    import re
    c = Counter()
    for e, n in re.findall(r"([A-Z][a-z]?)(\d*)", str(f)):
        c[e] += int(n) if n else 1
    return c


def hill(elems):
    return hill_formula(elems)
