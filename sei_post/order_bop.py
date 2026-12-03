"""Steinhardt bond-orientational order of the Li-rich SEI interphase (design: STEINHARDT_DESIGN.md).

v6.6 (interphase-aware, after the v6.5 run gave empty results): in these cells the Li metal is a thin slab
(three fixed bcc layers + a few mobile ones) and the inorganic anions (F-, O2-) are dilute and isolated inside
a Li-rich interphase, so anion-anion (fcc sublattice) shells never form. Local order is measured where it can
exist:
  1. anion-centred Li shells: every F/O without a covalent bond, Li within shell_rc_A; (q4, q6, w4, w6) of the
     shell compared with ideal polyhedra of the SAME coordination number (CN 4: tetrahedron / square;
     CN 5: trigonal bipyramid / square pyramid; CN 6: octahedron (rock-salt LiF) / trigonal prism;
     CN 7: capped octahedron / pentagonal bipyramid; CN 8: cube (antifluorite Li2O) / square antiprism)
     and with random shells of that CN (disordered), all with thermal displacements;
  2. Li sublattice across the interface: SANN shells of ALL Li (fixed atoms are neighbours but not counted),
     qbar4/qbar6/wbar6 against bcc/fcc/hcp/disordered references, profiled against height above the Li surface;
  3. medium-range orientational coherence: two anions are linked when their shells share a Li; a link is
     coherent when d6 of the two shells > coherence_d6; coherent domains = connected anions (union-find).
The earlier description below (sublattices) is kept for the generic machinery.

Site sets (per analysed frame)
  F   inorganic F: F atoms without any covalent bond (fluoride, LiF anion sublattice; ideal fcc)
  O   inorganic O: O atoms without any covalent bond (oxide, Li2O anion sublattice; ideal fcc)
  Li  metallic Li: Li with no F/O within li_anion_A and >= li_min_li Li within li_li_A
      (internal control: bulk Li metal must come out bcc)

Neighbours: SANN (van Meel et al. 2012) inside the site set; x, y periodic, z open.
Order parameters: q_l (l = 4, 6, 8); Lechner-Dellago averaged qbar_l; wbar_4, wbar_6 (third-order invariants).
Classification: (qbar4, qbar6, wbar6) against reference distributions computed with the same code from
fcc, hcp, bcc lattices with Gaussian thermal displacements and a disordered (random sequential addition)
reference; nearest reference by Mahalanobis distance, 'unassigned' beyond the chi2(3) 99.7 % radius.
Solid-like bonds: d6(i, j) > d6_threshold; solid-like site: >= xi solid bonds; crystalline clusters:
connected solid-like sites (union-find). Sensitivity grid: xi 6/7/8 x d6 0.65/0.70/0.75.
"""
from __future__ import annotations

import gzip
import hashlib
import math
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.spatial import cKDTree

from .order import _ylm

LS = (4, 6, 8)
CLASSES = ("fcc", "hcp", "bcc", "disordered")
CRYSTAL = ("fcc", "hcp", "bcc")
SETS = ("F", "O", "Li")
NN_DIST = {"F": 2.85, "O": 3.26, "Li": 3.04}        # nearest-neighbour distance of the ideal phases (A)
CHI2_997_3 = 14.16                                   # chi2 quantile, 3 dof, 0.997
DEFAULTS = {"dt_ps": 10.0, "min_sites": 6, "d6_threshold": 0.70, "xi": 7, "thermal_sigma_A": [0.10, 0.15],
            "li_anion_A": 2.6, "li_li_A": 3.4, "li_min_li": 8, "k_max": 24,
            # complete shell: own SANN neighbours >= min_nn[set] and >= neighbor_complete_frac of the
            # neighbours too (qbar averages over the neighbours, so the second layer below a surface counts)
            "min_nn": {"F": 10, "O": 10, "Li": 12}, "neighbor_complete_frac": 0.8,
            # v6.6 interphase analysis
            "shell_rc_A": 2.6, "shell_rc_sensitivity": [2.4, 2.8], "shell_sigma_A": [0.10, 0.20],
            "li_min_nn": 8, "coherence_d6": 0.70, "coherence_sensitivity": [0.6, 0.8],
            "cluster_min": 10, "write_sites": True, "workers": None}
VERSION = "bop-3"


# --------------------------------------------------------------------------- Wigner 3j
def _w3j(l, m1, m2, m3):
    """Wigner 3j symbol (l l l; m1 m2 m3), Racah formula."""
    if m1 + m2 + m3 != 0 or max(abs(m1), abs(m2), abs(m3)) > l:
        return 0.0
    f = math.factorial
    tri = f(l) ** 3 / f(3 * l + 1)
    pre = f(l + m1) * f(l - m1) * f(l + m2) * f(l - m2) * f(l + m3) * f(l - m3)
    s = 0.0
    for k in range(0, 3 * l + 1):
        a = (k + m1, k - m2, l - k, l - k - m1, l - k + m2)
        if min(a) < 0:
            continue
        s += (-1) ** k / (f(k) * f(a[0]) * f(a[1]) * f(a[2]) * f(a[3]) * f(a[4]))
    return (-1) ** (m3 % 2) * math.sqrt(tri * pre) * s


_W3J = {}


def _w3j_table(l):
    if l not in _W3J:
        rows = [(m1, m2, -m1 - m2, _w3j(l, m1, m2, -m1 - m2)) for m1 in range(-l, l + 1)
                for m2 in range(-l, l + 1) if abs(m1 + m2) <= l]
        _W3J[l] = np.array([(a + l, b + l, c + l) for a, b, c, _ in rows], int), np.array([w for *_, w in rows])
    return _W3J[l]


def wl(l, q):
    """Normalised third-order invariant of qlm rows q (n, 2l+1)."""
    idx, w = _w3j_table(l)
    t = q[:, idx[:, 0]] * q[:, idx[:, 1]] * q[:, idx[:, 2]]
    num = np.real(t @ w)
    den = np.sum(np.abs(q) ** 2, axis=1) ** 1.5
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


# --------------------------------------------------------------------------- neighbours
def sann(P, box, periodic, k_max=24, rmax=6.0):
    """SANN neighbours. P (n, 3); box (3,); periodic (3,) bool. Returns (i, j, vec) pair arrays."""
    n = len(P)
    if n < 2:
        return np.zeros(0, int), np.zeros(0, int), np.zeros((0, 3))
    Q = P.copy()
    bs = np.array(box, float).copy()
    for d in range(3):
        if periodic[d]:
            Q[:, d] = np.mod(Q[:, d], bs[d])
        else:
            lo = Q[:, d].min()
            Q[:, d] = Q[:, d] - lo + rmax
            bs[d] = Q[:, d].max() + 2 * rmax + 1.0
    tree = cKDTree(Q, boxsize=bs)
    k = min(n, k_max + 1)
    dist, idx = tree.query(Q, k=k, distance_upper_bound=rmax)
    dist, idx = dist[:, 1:], idx[:, 1:]                # drop self
    kk = dist.shape[1]
    nn = np.isfinite(dist).sum(1)
    m_sel = nn.copy()
    if kk >= 4:                                        # smallest m >= 3 with sum_{j<m} r_j / (m - 2) < r_m
        cs = np.cumsum(np.where(np.isfinite(dist), dist, 0.0), axis=1)
        ms = np.arange(3, kk)
        R = cs[:, ms - 1] / (ms - 2)
        cond = (R < dist[:, ms]) & (ms[None, :] < nn[:, None])
        has = cond.any(1)
        m_sel = np.where(has, ms[np.argmax(cond, axis=1)], nn)
    ii = np.repeat(np.arange(n), m_sel)
    jj = np.concatenate([idx[i_row, :m_sel[i_row]] for i_row in range(n)]) if n else np.zeros(0, int)
    v = P[jj] - P[ii]
    for d in range(3):
        if periodic[d]:
            v[:, d] -= box[d] * np.round(v[:, d] / box[d])
    return ii, jj.astype(int), v


# --------------------------------------------------------------------------- order parameters
def _mean_rows(vals, ii, n):
    out = np.zeros((n, vals.shape[0]), complex)
    cnt = np.bincount(ii, minlength=n).astype(float)
    for m in range(vals.shape[0]):
        out[:, m] = (np.bincount(ii, weights=vals[m].real, minlength=n)
                     + 1j * np.bincount(ii, weights=vals[m].imag, minlength=n))
    return out / np.where(cnt > 0, cnt, 1)[:, None], cnt


def _qnorm(l, q):
    return np.sqrt(4 * np.pi / (2 * l + 1) * np.sum(np.abs(q) ** 2, axis=1))


def features(P, box, periodic, k_max=24, rmax=6.0):
    """Per-site q_l, qbar_l, wbar_4/6, neighbour count, and the q6 vectors for solid-like bonds."""
    n = len(P)
    ii, jj, v = sann(P, box, periodic, k_max, rmax)
    out = {"nn": np.bincount(ii, minlength=n), "ii": ii, "jj": jj}
    for l in LS:
        y = _ylm(l, v) if len(v) else np.zeros((2 * l + 1, 0), complex)
        q, cnt = _mean_rows(y, ii, n)
        qb = q.copy()                                  # Lechner-Dellago: average over i and its neighbours
        for m in range(2 * l + 1):
            qb[:, m] = q[:, m] + (np.bincount(ii, weights=q[jj, m].real, minlength=n)
                                  + 1j * np.bincount(ii, weights=q[jj, m].imag, minlength=n))
        qb /= (cnt + 1)[:, None]
        out[f"q{l}"] = _qnorm(l, q)
        out[f"qb{l}"] = _qnorm(l, qb)
        if l in (4, 6):
            out[f"wb{l}"] = wl(l, qb)
        if l == 6:
            out["q6vec"] = q
    return out


def shell_complete(fe, oc, set_name):
    """Own neighbour count >= min_nn[set] and >= neighbor_complete_frac of the neighbours also complete."""
    mn = oc["min_nn"]
    mn = int(mn.get(set_name, 10)) if isinstance(mn, dict) else int(mn)
    own = fe["nn"] >= mn
    ii, jj = fe["ii"], fe["jj"]
    good = np.bincount(ii, weights=own[jj].astype(float), minlength=len(own))
    frac = good / np.maximum(fe["nn"], 1)
    return own & (frac >= float(oc.get("neighbor_complete_frac", 0.8)))


def solid_bonds(f, d6_thr):
    """d6 of every neighbour pair and the number of solid-like bonds per site."""
    q = f["q6vec"]
    ii, jj = f["ii"], f["jj"]
    if not len(ii):
        return np.zeros(0), np.zeros(len(q), int)
    num = np.real(np.sum(q[ii] * np.conj(q[jj]), axis=1))
    den = np.linalg.norm(q[ii], axis=1) * np.linalg.norm(q[jj], axis=1)
    d6 = np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)
    return d6, np.bincount(ii[d6 > d6_thr], minlength=len(q))


def clusters(solid, ii, jj, d6, d6_thr):
    """Union-find of solid-like sites joined by solid-like bonds; returns cluster label per site (-1 = none)."""
    n = len(solid)
    par = np.arange(n)

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for a, b in zip(ii[(d6 > d6_thr)], jj[(d6 > d6_thr)]):
        if solid[a] and solid[b]:
            ra, rb = find(a), find(b)
            if ra != rb:
                par[ra] = rb
    lab = np.array([find(a) if solid[a] else -1 for a in range(n)])
    return lab


# --------------------------------------------------------------------------- references
def _lattice(kind, d, reps, rng):
    if kind == "fcc":
        a = d * math.sqrt(2)
        basis = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]])
        cell = np.array([a, a, a])
    elif kind == "bcc":
        a = 2 * d / math.sqrt(3)
        basis = np.array([[0, 0, 0], [.5, .5, .5]])
        cell = np.array([a, a, a])
    elif kind == "hcp":
        a, c = d, d * math.sqrt(8 / 3)
        basis = np.array([[0, 0, 0], [.5, .5, 0], [.5, 5 / 6, .5], [0, 1 / 3, .5]])
        cell = np.array([a, a * math.sqrt(3), c])
    else:
        raise ValueError(kind)
    g = np.array([[i, j, k] for i in range(reps[0]) for j in range(reps[1]) for k in range(reps[2])])
    P = ((g[:, None, :] + basis[None, :, :]).reshape(-1, 3)) * cell
    return P, cell * np.array(reps)


def _disordered(d, n_target, rng, density):
    """Disordered reference: random points pushed apart until no pair is closer than 0.85 d."""
    L = (n_target / density) ** (1 / 3)
    P = rng.uniform(0, L, (n_target, 3))
    dmin = 0.85 * d
    for _ in range(200):
        t = cKDTree(P, boxsize=L)
        pr = t.query_pairs(dmin, output_type="ndarray")
        if not len(pr):
            break
        v = P[pr[:, 1]] - P[pr[:, 0]]
        v -= L * np.round(v / L)
        r = np.linalg.norm(v, axis=1)[:, None]
        push = 0.5 * (dmin - r) * v / np.maximum(r, 1e-9)
        dp = np.zeros_like(P)
        np.add.at(dp, pr[:, 1], push)
        np.add.at(dp, pr[:, 0], -push)
        P = np.mod(P + dp + rng.normal(0, 0.01 * d, P.shape), L)
    return P, np.array([L, L, L])


def reference_samples(set_name, sigma, seed=0):
    """{class: feature matrix (n, 3) of (qbar4, qbar6, wbar6)} for one site set; sigma: one value or a
    list of thermal displacements (A) whose samples are pooled."""
    d = NN_DIST[set_name]
    rng = np.random.default_rng(seed)
    sigmas = list(sigma) if isinstance(sigma, (list, tuple)) else [sigma]
    out = {}
    for kind, reps in (("fcc", (5, 5, 5)), ("bcc", (6, 6, 6)), ("hcp", (6, 4, 4))):
        xs = []
        for sg in sigmas:
            P, box = _lattice(kind, d, reps, rng)
            P = P + rng.normal(0, sg, P.shape)
            f = features(P, box, (True, True, True), rmax=1.9 * d)
            xs.append(np.c_[f["qb4"], f["qb6"], f["wb6"]])
        out[kind] = np.vstack(xs)
    P, box = _disordered(d, 500, rng, density=4 / (d * math.sqrt(2)) ** 3 * 0.85)
    f = features(P, box, (True, True, True), rmax=1.9 * d)
    out["disordered"] = np.c_[f["qb4"], f["qb6"], f["wb6"]]
    return out


def reference_model(sigma):
    """Mean and covariance of every reference class for every site set."""
    model = {}
    for s in SETS:
        smp = reference_samples(s, sigma, seed=1)
        model[s] = {c: (x[np.isfinite(x).all(1)].mean(0), np.cov(x[np.isfinite(x).all(1)].T)
                        + 1e-6 * np.eye(3)) for c, x in smp.items()}
    return model


def classify(X, model_set):
    """Nearest reference by Mahalanobis distance; 'unassigned' beyond chi2(3) 99.7 %."""
    names = list(model_set)
    D = np.full((len(X), len(names)), np.inf)
    for k, c in enumerate(names):
        mu, cov = model_set[c]
        inv = np.linalg.inv(cov)
        dx = X - mu
        D[:, k] = np.einsum("ij,jk,ik->i", dx, inv, dx)
    ok = np.isfinite(X).all(1)
    best = np.argmin(np.where(np.isfinite(D), D, np.inf), axis=1)
    lab = np.array([names[b] for b in best], dtype=object)
    lab[~ok] = "unassigned"
    lab[ok & (D[np.arange(len(X)), best] > CHI2_997_3)] = "unassigned"
    return lab


def self_test(model, sigma):
    """Classify fresh reference samples (other seed): rows (set, true, predicted, fraction)."""
    rows = []
    for s in SETS:
        smp = reference_samples(s, sigma, seed=7)
        for c, x in smp.items():
            lab = classify(x, model[s])
            for p in CLASSES + ("unassigned",):
                rows.append([s, c, p, float(np.mean(lab == p))])
    return rows


# --------------------------------------------------------------------------- polyhedra (anion-centred shells)
def _norm(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=1)[:, None]


def _ring(n, z, rot=0.0):
    a = rot + 2 * np.pi * np.arange(n) / n
    r = np.sqrt(max(1 - z * z, 0))
    return np.c_[r * np.cos(a), r * np.sin(a), np.full(n, z)]


POLYHEDRA = {
    4: {"tetrahedral": [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)],
        "square planar": [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]},
    5: {"trigonal bipyramid": np.r_[[(0, 0, 1), (0, 0, -1)], _ring(3, 0.0)],
        "square pyramid": np.r_[[(0, 0, 1)], _ring(4, -0.2)]},
    6: {"octahedral (rock-salt-like)": [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)],
        "trigonal prism": np.r_[_ring(3, 0.6), _ring(3, -0.6)]},
    7: {"capped octahedron": [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
                              (0.577, 0.577, 0.577)],
        "pentagonal bipyramid": np.r_[[(0, 0, 1), (0, 0, -1)], _ring(5, 0.0)]},
    8: {"cubic (antifluorite-like)": [(x, y, z) for x in (1, -1) for y in (1, -1) for z in (1, -1)],
        "square antiprism": np.r_[_ring(4, 0.55), _ring(4, -0.55, np.pi / 4)]},
}
ORDERED_GROUP = {"octahedral (rock-salt-like)": "octahedral", "cubic (antifluorite-like)": "cubic",
                 "tetrahedral": "tetrahedral"}
SHELL_GROUPS = ("octahedral", "cubic", "tetrahedral", "other polyhedra", "disordered", "low CN (<4)", "high CN (>8)",
                "unassigned")


def shell_features(vecs):
    """q4, q6, w4, w6 of one shell (rows = neighbour vectors) and its q6m vector."""
    out = []
    q6m = None
    for l in (4, 6):
        q = _ylm(l, vecs).mean(axis=1)[None, :]
        out.append(float(_qnorm(l, q)[0]))
        out.append(float(wl(l, q)[0]))
        if l == 6:
            q6m = q[0]
    return np.array([out[0], out[2], out[1], out[3]]), q6m        # q4, q6, w4, w6


def _random_shell(cn, rng, min_angle_deg=50.0):
    cmax = np.cos(np.radians(min_angle_deg))
    for _ in range(2000):
        v = []
        while len(v) < cn:
            x = rng.normal(size=3)
            x /= np.linalg.norm(x)
            if all(np.dot(x, y) < cmax for y in v):
                v.append(x)
            elif len(v) and rng.random() < 0.002:
                v = []
        return np.array(v)
    return _norm(rng.normal(size=(cn, 3)))


def polyhedra_samples(sigmas, r0=2.0, n=240, seed=0):
    """{cn: {class: features (n, 4)}} with thermal displacements (A) pooled over sigmas."""
    rng = np.random.default_rng(seed)
    sig = list(sigmas) if isinstance(sigmas, (list, tuple)) else [sigmas]
    out = {}
    for cn, polys in POLYHEDRA.items():
        out[cn] = {}
        for name, verts in list(polys.items()) + [("disordered", None)]:
            X = []
            for k in range(n):
                sg = sig[k % len(sig)]
                base = _random_shell(cn, rng) if verts is None else _norm(verts)
                R = _rotation(rng)
                v = base @ R.T * r0 + rng.normal(0, sg, (cn, 3))
                X.append(shell_features(v)[0])
            out[cn][name] = np.array(X)
    return out


def _rotation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)], [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])


def polyhedra_model(sigmas):
    smp = polyhedra_samples(sigmas, seed=11)
    return {cn: {c: (x.mean(0), np.cov(x.T) + 1e-6 * np.eye(4)) for c, x in d.items()} for cn, d in smp.items()}


CHI2_997_4 = 16.25


def shell_order(x, cn, pmodel):
    """(label, S): nearest reference shell of the same CN by Mahalanobis distance ('unassigned' beyond the
    chi2(4) 99.7 % radius) and the ordering index S = (d2_dis - d2_ideal) / (d2_dis + d2_ideal) in [-1, 1],
    > 0 when the shell is closer to its best ideal polyhedron than to a random shell of the same CN."""
    if cn < 4:
        return "low CN (<4)", np.nan
    if cn > 8:
        return "high CN (>8)", np.nan
    d2 = {}
    for c, (mu, cov) in pmodel[cn].items():
        dx = x - mu
        d2[c] = float(dx @ np.linalg.inv(cov) @ dx)
    best = min(d2, key=d2.get)
    ideal = min(v for c, v in d2.items() if c != "disordered")
    S = (d2["disordered"] - ideal) / (d2["disordered"] + ideal) if (d2["disordered"] + ideal) > 0 else 0.0
    return (best if d2[best] <= CHI2_997_4 else "unassigned"), float(S)


def classify_shell(x, cn, pmodel):
    return shell_order(x, cn, pmodel)[0]


def shell_group(label):
    if label in ORDERED_GROUP:
        return ORDERED_GROUP[label]
    if label in ("disordered", "low CN (<4)", "high CN (>8)", "unassigned"):
        return label
    return "other polyhedra"


def polyhedra_self_test(pmodel, sigmas):
    rows = []
    smp = polyhedra_samples(sigmas, seed=29, n=120)
    for cn, d in smp.items():
        for c, X in d.items():
            lab = [classify_shell(x, cn, pmodel) for x in X]
            rows.append([f"CN{cn}", c, float(np.mean([l == c for l in lab])),
                         float(np.mean([l == "unassigned" for l in lab]))])
    return rows


# --------------------------------------------------------------------------- per case
def _anions(sym, bonds):
    N = len(sym)
    lo, hi = bonds // N, bonds % N
    deg = np.bincount(lo, minlength=N) + np.bincount(hi, minlength=N)
    sym = np.asarray(sym)
    return {"F": np.flatnonzero((sym == "F") & (deg == 0)), "O": np.flatnonzero((sym == "O") & (deg == 0))}


def _mic_xy(d, Lx, Ly):
    d[..., 0] -= Lx * np.round(d[..., 0] / Lx)
    d[..., 1] -= Ly * np.round(d[..., 1] / Ly)
    return d


def _layer(zrel, th):
    if zrel < 0:
        return "anode"
    if not np.isfinite(th):
        return "interphase"
    return "inner" if zrel < th else ("middle" if zrel < 2 * th else ("outer" if zrel <= 3 * th else "electrolyte"))


def analyse_frame(sym, pos, cell, move, bonds, zs, zt, oc, lmodel, pmodel):
    """One frame: anion shells, Li sublattice and coherent domains. Returns (shell_rows, li_rows, dom_rows,
    shell_sites, li_sites)."""
    sym = np.asarray(sym)
    Lx, Ly = cell[0, 0], cell[1, 1]
    li = np.flatnonzero(sym == "Li")
    an = _anions(sym, bonds)
    th = (zt - zs) / 3 if np.isfinite(zt - zs) and zt > zs else np.nan
    shell_sites, sens = [], {}
    bad = {s: np.zeros(90) for s in an}                    # Li-X-Li angle histogram, 2 degree bins
    # ---- 1. anion-centred Li shells
    for s, idx in an.items():
        if not len(idx) or not len(li):
            continue
        d = _mic_xy(pos[li][None, :, :] - pos[idx][:, None, :], Lx, Ly)
        r = np.linalg.norm(d, axis=2)
        for rc in sorted({oc["shell_rc_A"], *oc.get("shell_rc_sensitivity", [])}):
            inside = r < rc
            for a_i, a in enumerate(idx):
                vec = d[a_i][inside[a_i]]
                cn = len(vec)
                if rc == oc["shell_rc_A"] and cn >= 2:
                    u = vec / np.linalg.norm(vec, axis=1)[:, None]
                    c = np.clip(u @ u.T, -1, 1)[np.triu_indices(cn, 1)]
                    bad[s] += np.histogram(np.degrees(np.arccos(c)), bins=90, range=(0, 180))[0]
                if cn >= 4 and cn <= 8:
                    x, q6m = shell_features(vec)
                else:
                    x, q6m = np.full(4, np.nan), None
                lab, S = shell_order(x, cn, pmodel)
                if rc == oc["shell_rc_A"]:
                    zrel = pos[a, 2] - zs
                    shell_sites.append([s, int(a), round(float(zrel), 2), _layer(zrel, th), cn,
                                        *[round(float(v), 4) for v in x], lab, shell_group(lab),
                                        round(S, 3) if S == S else np.nan,
                                        frozenset(li[inside[a_i]].tolist()), q6m])
                else:
                    sens.setdefault((s, rc), []).append(shell_group(lab))
    # ---- 3. coherent domains among anion shells sharing a Li
    dom = {}
    n_s = len(shell_sites)
    links = []
    for i in range(n_s):
        for j in range(i + 1, n_s):
            if shell_sites[i][-1] is None or shell_sites[j][-1] is None:
                continue
            if shell_sites[i][-2] & shell_sites[j][-2]:
                qi, qj = shell_sites[i][-1], shell_sites[j][-1]
                den = np.linalg.norm(qi) * np.linalg.norm(qj)
                links.append((i, j, float(np.real(np.vdot(qj, qi)) / den) if den > 0 else 0.0))
    for thr in sorted({oc["coherence_d6"], *oc.get("coherence_sensitivity", [])}):
        par = list(range(n_s))

        def find(a):
            while par[a] != a:
                par[a] = par[par[a]]
                a = par[a]
            return a
        for i, j, d6 in links:
            if d6 > thr:
                ri, rj = find(i), find(j)
                if ri != rj:
                    par[ri] = rj
        sizes = collections_counter(find(i) for i in range(n_s))
        dom[thr] = (max(sizes.values()) if sizes else 0, sum(v for v in sizes.values() if v >= 2))
    d6_vals = [l[2] for l in links]
    # ---- 2. Li sublattice (all Li; fixed are neighbours, not counted)
    li_rows, li_sites = [], []
    if len(li) >= oc["min_sites"]:
        fe = features(pos[li], (Lx, Ly, 1.0), (True, True, False), oc["k_max"], 1.9 * NN_DIST["Li"])
        X = np.c_[fe["qb4"], fe["qb6"], fe["wb6"]]
        lab = classify(X, lmodel)
        comp = fe["nn"] >= oc["li_min_nn"]
        lab[~comp] = "incomplete_shell"
        mob = move[li] if move is not None else np.ones(len(li), bool)
        zrel = pos[li, 2] - zs
        for k in np.flatnonzero(mob):
            li_sites.append([round(float(zrel[k]), 2), round(float(fe["qb4"][k]), 4), round(float(fe["qb6"][k]), 4),
                             round(float(fe["wb6"][k]), 4), int(fe["nn"][k]), lab[k]])
        zone = np.where(zrel < -1.5, "anode", np.where(zrel <= 3.0, "surface", "interphase"))
        for z_ in ("anode", "surface", "interphase", "all", "fixed layers (in cell)"):
            m = (~mob) if z_ == "fixed layers (in cell)" else (mob & ((zone == z_) if z_ != "all" else True))
            if not m.any():
                continue
            mc = m & comp
            li_rows.append([z_, int(m.sum()), int(mc.sum())] +
                           [float(np.mean(lab[mc] == c)) if mc.any() else np.nan for c in CLASSES] +
                           [float(np.mean(lab[mc] == "unassigned")) if mc.any() else np.nan,
                            float(np.nanmean(fe["qb6"][m]))])
    # ---- frame rows of the shells
    shell_rows = []
    for s in ("F", "O"):
        ss = [x for x in shell_sites if x[0] == s]
        for L in ("all", "anode", "inner", "middle", "outer"):
            sl = ss if L == "all" else [x for x in ss if x[3] == L]
            if not sl:
                continue
            g = [x[10] for x in sl]
            Sv = np.array([x[11] for x in sl], float)
            n4 = sum(1 for x in sl if 4 <= x[4] <= 8)
            fr = [g.count(k) / len(g) for k in SHELL_GROUPS]
            ordered = sum(g.count(k) for k in ("octahedral", "cubic", "tetrahedral", "other polyhedra"))
            shell_rows.append([s, L, len(sl), n4, float(np.mean([x[4] for x in sl])), ordered / len(g)] + fr +
                              [float(np.nanmean(Sv)) if np.isfinite(Sv).any() else np.nan,
                               float(np.mean(Sv[np.isfinite(Sv)] > 0)) if np.isfinite(Sv).any() else np.nan])
    sens_rows = [[s, rc, len(v), sum(1 for k in v if k in ("octahedral", "cubic", "tetrahedral", "other polyhedra")) / len(v)]
                 for (s, rc), v in sens.items() if v]
    dom_row = [len(shell_sites), len(links), float(np.mean(d6_vals)) if d6_vals else np.nan,
               dom[oc["coherence_d6"]][0], dom[oc["coherence_d6"]][1]] + \
              [dom[t][0] for t in sorted(dom)]
    sites = [x[:12] for x in shell_sites]
    return shell_rows, li_rows, dom_row, sorted(dom), sites, li_sites, sens_rows, d6_vals, bad


def strained_bcc_control(sym, pos, cell, move, oc, lmodel, rng_seed=0):
    """Positive control in the strain of THIS cell: the fixed Li layers (in-plane positions and interlayer
    spacing as found) are stacked periodically along z into a bulk and analysed with the same code.
    Returns (n, fraction bcc, mean qbar6) or None when fewer than 2 fixed layers exist."""
    sym = np.asarray(sym)
    fx = np.flatnonzero((sym == "Li") & (~move if move is not None else np.zeros(len(sym), bool)))
    if len(fx) < 20:
        return None
    z = pos[fx, 2]
    zl = np.unique(np.round(z / 0.3) * 0.3)
    layers = [fx[np.abs(z - zz) < 0.3] for zz in zl]
    layers = [L for L in layers if len(L) >= 5]
    if len(layers) < 2:
        return None
    dz = float(np.median(np.diff([pos[L, 2].mean() for L in layers])))
    A, B = pos[layers[0]][:, :2], pos[layers[1]][:, :2]
    P = []
    for k in range(10):
        xy = A if k % 2 == 0 else B
        P.append(np.c_[xy, np.full(len(xy), k * dz)])
    P = np.vstack(P)
    rng = np.random.default_rng(rng_seed)
    P = P + rng.normal(0, 0.10, P.shape)
    fe = features(P, (cell[0, 0], cell[1, 1], 10 * dz), (True, True, True), oc["k_max"], 1.9 * NN_DIST["Li"])
    lab = classify(np.c_[fe["qb4"], fe["qb6"], fe["wb6"]], lmodel)
    return len(P), float(np.mean(lab == "bcc")), float(np.mean(fe["qb6"])), round(dz, 3)


def collections_counter(it):
    from collections import Counter
    return Counter(it)


def run_case(case, frames_meta, cfg, models):
    from .graph import BondModel
    from .io import frame_time, iter_frames
    oc = {**DEFAULTS, **(cfg.get("order_bop") or {})}
    lmodel, pmodel = models
    stride_fr = max(1, int(round(oc["dt_ps"] / (cfg.get("dump_fs", 100) * 1e-3))))
    t_c, zs_c, zt_c = frames_meta
    out = {"shell": [], "li": [], "dom": [], "dom_thr": None, "shell_sites": [], "li_sites": [], "sens": [], "d6": [],
           "bad": [], "control": []}
    bm = None
    t_off, gidx, off = 0.0, 0, 0.0
    for stage, rnd, path in case["md_files"]:
        tl = []
        for k, f in enumerate(iter_frames(path, 1)):
            tt = frame_time(f["info"])
            tt = tt if tt is not None else (k + 1) * cfg.get("dump_fs", 100) / 1000.0
            if k == 0:
                off = 0.0 if (t_off > 0 and tt >= t_off - 1e-6) else t_off
            tl.append(tt)
            if gidx % stride_fr == 0:
                t = off + tt
                sym, pos, cell = f["symbols"], f["pos"], f["cell"]
                if bm is None or bm.N != len(sym):
                    bm = BondModel(sym, cfg["bond_cutoffs"])
                j = int(np.clip(np.searchsorted(t_c, t), 0, len(t_c) - 1)) if len(t_c) else 0
                zs = float(zs_c[j]) if len(zs_c) else 0.0
                zt = float(zt_c[j]) if len(zt_c) else np.nan
                sr, lr, dr, thr, ss, ls, sens, d6, bad = analyse_frame(sym, pos, cell, f.get("move"),
                                                                        bm.bonds(pos, cell), zs, zt, oc, lmodel, pmodel)
                for s_, h_ in bad.items():
                    out["bad"].append([t, stage, s_] + h_.astype(int).tolist())
                if not out["control"]:
                    c_ = strained_bcc_control(sym, pos, cell, f.get("move"), oc, lmodel)
                    if c_:
                        out["control"].append([t] + list(c_))
                out["shell"] += [[t, stage] + x for x in sr]
                out["li"] += [[t, stage] + x for x in lr]
                out["dom"].append([t, stage] + dr)
                out["dom_thr"] = thr
                out["sens"] += [[t] + x for x in sens]
                if oc["write_sites"]:
                    out["shell_sites"] += [[round(t, 2)] + x for x in ss]
                    out["li_sites"] += [[round(t, 2)] + x for x in ls]
                out["d6"] += [(round(t, 2), round(v, 3)) for v in d6]
            gidx += 1
        if tl:
            t_off = off + tl[-1]
    return out


def _sig(case, cfg):
    oc = {**DEFAULTS, **(cfg.get("order_bop") or {})}
    h = hashlib.sha1(repr((VERSION, sorted((k, repr(v)) for k, v in oc.items()), case["md_files"],
                           cfg.get("bond_cutoffs"))).encode())
    return h.hexdigest()[:12]


def _job(args):
    case, meta, cfg, models, path = args
    t0 = time.time()
    res = run_case(case, meta, cfg, models)
    with open(path, "wb") as fh:
        pickle.dump(res, fh)
    return case["name"], time.time() - t0


def run_order(results, cfg, out):
    """Run (or load) the order analysis of every case; write the tables; return the merged result."""
    from .io import discover_case
    oc = {**DEFAULTS, **(cfg.get("order_bop") or {})}
    lmodel = reference_model(oc["thermal_sigma_A"])["Li"]
    pmodel = polyhedra_model(oc["shell_sigma_A"])
    cdir = os.path.join(cfg["output_dir"], "cache_order")
    os.makedirs(cdir, exist_ok=True)
    jobs, paths = [], {}
    for r in results:
        case = discover_case(r["root"], r["group"])
        case["name"] = r["name"]
        p = os.path.join(cdir, f"{r['name']}_{_sig(case, cfg)}.pkl")
        paths[r["name"]] = (r, p)
        if not os.path.isfile(p):
            fr = r["frames"]
            meta = (np.asarray(fr["t"], float), np.asarray(fr["z_surf"], float), np.asarray(fr["z_top"], float))
            jobs.append((case, meta, cfg, (lmodel, pmodel), p))
    if jobs:
        nw = int(oc.get("workers") or cfg.get("workers", 4))
        print(f"[order] {len(jobs)} case(s) to analyse (one frame every {oc['dt_ps']} ps), {nw} worker(s)")
        with ProcessPoolExecutor(max_workers=max(1, min(nw, len(jobs)))) as ex:
            for fut in as_completed([ex.submit(_job, j) for j in jobs]):
                name, dt = fut.result()
                print(f"[order] done {name} ({dt:.0f} s)")
    m = {k: [] for k in ("shell", "li", "dom", "shell_sites", "li_sites", "sens", "d6", "bad", "control")}
    thr = None
    for name, (r, p) in paths.items():
        with open(p, "rb") as fh:
            res = pickle.load(fh)
        for k in m:
            m[k] += [[r["group"], name] + list(x) for x in res.get(k, [])]
        thr = res.get("dom_thr") or thr
    _export(m, thr or [oc["coherence_d6"]], lmodel, pmodel, oc, out)
    return m


def _export(m, thr, lmodel, pmodel, oc, out):
    import csv
    src = os.path.join(out, "source_data")
    os.makedirs(src, exist_ok=True)

    def w(name, head, rows, gz=False):
        op = gzip.open if gz else open
        from .clock import clock_rows                    # v6.25: time stamps on the MD + kMC clock
        with op(os.path.join(src, name + (".gz" if gz else "")), "wt", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(head)
            wr.writerows(clock_rows(head, rows))
    w("order_shells.csv", ["group", "case", "t_ps", "stage", "anion", "layer", "n_anions", "n_cn4to8", "mean_cn",
                           "ordered_fraction"] + [f"frac_{g.split(' (')[0].replace(' ', '_')}" for g in SHELL_GROUPS] +
      ["mean_order_index_S", "frac_S_positive"], m["shell"])
    w("order_li_sublattice.csv", ["group", "case", "t_ps", "stage", "zone", "n_mobile_li", "n_complete_shell"] +
      [f"frac_{c}" for c in CLASSES] + ["frac_unassigned", "mean_qb6"], m["li"])
    w("order_domains.csv", ["group", "case", "t_ps", "stage", "n_anion_shells", "n_shared_li_links", "mean_d6",
                            "largest_coherent_domain", "anions_in_domains"] +
      [f"largest_domain_d6_{t:.2f}" for t in thr], m["dom"])
    w("order_shell_sensitivity.csv", ["group", "case", "t_ps", "anion", "shell_rc_A", "n", "ordered_fraction"], m["sens"])
    if m["shell_sites"]:
        w("order_shell_sites.csv", ["group", "case", "t_ps", "anion", "atom", "z_rel_A", "layer", "cn", "q4", "q6",
                                    "w4", "w6", "class", "class_group", "order_index_S"], m["shell_sites"], gz=True)
    if m["li_sites"]:
        w("order_li_sites.csv", ["group", "case", "t_ps", "z_rel_A", "qb4", "qb6", "wb6", "n_neigh", "class"],
          m["li_sites"], gz=True)
    w("order_d6_links.csv", ["group", "case", "t_ps", "d6"], m["d6"], gz=True)
    w("order_bond_angles.csv", ["group", "case", "t_ps", "stage", "anion"] + [f"deg_{2 * i + 1}" for i in range(90)],
      m["bad"], gz=True)
    w("order_bcc_control.csv", ["group", "case", "t_ps", "n_sites", "fraction_bcc", "mean_qb6", "layer_spacing_A"],
      m["control"])
    if m["control"]:
        fb = [x[4] for x in m["control"]]
        print(f"[order] strained-bcc control (fixed layers stacked in the cell strain): fraction bcc median "
              f"{np.median(fb):.2f}, min {np.min(fb):.2f} over {len(fb)} case(s)")
    ref = []
    for cn, d in pmodel.items():
        for c, (mu, cov) in d.items():
            ref.append([f"CN{cn}", c, *np.round(mu, 5), *np.round(np.sqrt(np.diag(cov)), 5)])
    for c, (mu, cov) in lmodel.items():
        ref.append(["Li sublattice", c, *np.round(mu, 5), np.nan, *np.round(np.sqrt(np.diag(cov)), 5), np.nan])
    w("order_reference_distributions.csv", ["set", "class", "mean_q4", "mean_q6", "mean_w4", "mean_w6",
                                            "sd_q4", "sd_q6", "sd_w4", "sd_w6"], ref)
    st = polyhedra_self_test(pmodel, oc["shell_sigma_A"])
    lsm = reference_samples("Li", oc["thermal_sigma_A"], seed=7)
    lst = [["Li", c, c, float(np.mean(classify(x, lmodel) == c))] for c, x in lsm.items()]
    w("order_reference_selftest.csv", ["set", "true_class", "fraction_correct", "fraction_unassigned"],
      st + [["Li sublattice", c, f, np.nan] for s, c, p, f in lst if c == p])
    acc = [f"{a}-{b.split(' (')[0]} {c:.2f}" for a, b, c, _ in st]
    print("[order] polyhedra self-test (fraction classified correctly): " + ", ".join(acc))
