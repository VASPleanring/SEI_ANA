"""Li lattice order of the anode and of the interphase (step 'lattice'), from Steinhardt q6 bond correlations.

v6.12 (after the first real run, where the anode crystal 'vanished' within ~100 ps in every case):
  * time-averaged positions: q6 is computed on the positions averaged over avg_frames consecutive frames (default
    10 = 1 ps; minimum image in x, y). Li at 300 K vibrates ~0.25 A per direction, more than the 0.10-0.15 A of the
    v6.10 reference, so ordered metal was counted as disordered. Averaging removes the vibration, not diffusion;
  * in-situ calibration: the d6 threshold separates bonds among the Li of the fixed layers and the calib_height_A
    above them in the first analysed block (real thermal data of this cell) from a random packing of the same
    density; the stacked-layer reference of v6.10 is kept as a validation;
  * normalisation to the thermalised state: 'retained' = anode crystal / its median over ref_window_ps
    (default 5-25 ps), not / the 0 K first frame;
  * fate of the anode Li (Lagrangian, by atom index): the mobile Li of the anode crystal in the reference window are
    followed; at every time each is crystalline (in the anode crystal), disordered metal (no F/O within anion_A,
    >= metal_min_li Li within metal_li_A), bound to F/O (Li+ in the SEI: an F or O within anion_A) or other.
    This says where the consumed metal went;
  * <d6> and mean height of the followed anode Li (the electrolyte Li+ are no longer mixed in).

Method: first neighbour shell of every Li (1.25 x median of its 4 nearest distances: first and second shells of bcc
metal, the fcc Li sublattice of LiF and the simple-cubic Li sublattice of Li2O); coherent bond: d6 > threshold;
crystalline Li: >= min_solid_bonds coherent bonds and >= min_solid_frac of its bonds; anode crystal = crystalline Li
connected to the fixed layers by coherent bonds; interphase domains = crystalline clusters not connected to it.
Outputs (figures/source_data): lattice_frames.csv, lattice_profiles.csv, lattice_validation.csv, lattice_fate.csv,
lattice_summary.csv; figures Fig16_li_lattice, FigS_lattice_validation (plots/fig_lattice.py).
"""
from __future__ import annotations

import csv
import hashlib
import math
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.spatial import cKDTree

from .order import _ylm

DEFAULTS = {"enabled": True, "dt_ps": 10.0, "avg_frames": 10, "rmax_A": 4.2, "k_max": 20,
            "sigma_A": [0.10, 0.15], "calib_height_A": 3.5, "ref_window_ps": [5.0, 25.0],
            "min_solid_bonds": 3, "min_solid_frac": 0.5, "min_cluster": 6, "anion_A": 2.6,
            "metal_li_A": 3.4, "metal_min_li": 6, "profile_dz_A": 1.0, "window_ps": 50.0, "workers": None}
VERSION = "lattice-2"
L6 = 6


# --------------------------------------------------------------------------- neighbours and q6
def sann(P, box, periodic, k_max=20, rmax=4.2):
    """SANN neighbours (van Meel 2012). Returns (i, j, vec) of the directed neighbour pairs."""
    n = len(P)
    if n < 2:
        return np.zeros(0, int), np.zeros(0, int), np.zeros((0, 3))
    Q = np.array(P, float).copy()
    bs = np.array(box, float).copy()
    for d in range(3):
        if periodic[d]:
            Q[:, d] = np.mod(Q[:, d], bs[d])
            Q[Q[:, d] >= bs[d], d] = 0.0
        else:
            Q[:, d] = Q[:, d] - Q[:, d].min() + rmax
            bs[d] = Q[:, d].max() + 2 * rmax + 1.0
    tree = cKDTree(Q, boxsize=bs)
    k = min(n, k_max + 1)
    dist, idx = tree.query(Q, k=k, distance_upper_bound=rmax)
    dist, idx = dist[:, 1:], idx[:, 1:]
    nn = np.isfinite(dist).sum(1)
    m_sel = nn.copy()
    kk = dist.shape[1]
    if kk >= 4:
        cs = np.cumsum(np.where(np.isfinite(dist), dist, 0.0), axis=1)
        ms = np.arange(3, kk)
        R = cs[:, ms - 1] / (ms - 2)
        cond = (R < dist[:, ms]) & (ms[None, :] < nn[:, None])
        m_sel = np.where(cond.any(1), ms[np.argmax(cond, axis=1)], nn)
    ii = np.repeat(np.arange(n), m_sel)
    jj = np.concatenate([idx[r, :m_sel[r]] for r in range(n)]).astype(int) if n else np.zeros(0, int)
    v = np.asarray(P, float)[jj] - np.asarray(P, float)[ii]
    for d in range(3):
        if periodic[d]:
            v[:, d] -= box[d] * np.round(v[:, d] / box[d])
    return ii, jj, v


def adaptive_shell(P, box, periodic, k_max=20, rmax=4.2, factor=1.25):
    """First neighbour shell of every site: neighbours closer than factor x the median of its 4 nearest
    distances. The factor lies between the first and second shells of bcc (8 + 6 at 1.155 x), fcc (12; next at
    1.41 x) and simple cubic (6; next at 1.41 x), so the Li sublattices of Li metal, LiF and Li2O all get their
    proper first shell; SANN mixes shells for simple cubic and misses the Li2O sublattice."""
    n = len(P)
    if n < 2:
        return np.zeros(0, int), np.zeros(0, int), np.zeros((0, 3))
    Q = np.array(P, float).copy()
    bs = np.array(box, float).copy()
    for d in range(3):
        if periodic[d]:
            Q[:, d] = np.mod(Q[:, d], bs[d])
            Q[Q[:, d] >= bs[d], d] = 0.0
        else:
            Q[:, d] = Q[:, d] - Q[:, d].min() + rmax
            bs[d] = Q[:, d].max() + 2 * rmax + 1.0
    k = min(n, k_max + 1)
    dist, idx = cKDTree(Q, boxsize=bs).query(Q, k=k, distance_upper_bound=rmax)
    dist, idx = dist[:, 1:], idx[:, 1:]
    ref = np.nanmedian(np.where(np.isfinite(dist[:, :4]), dist[:, :4], np.nan), axis=1)
    keep = np.isfinite(dist) & (dist <= factor * ref[:, None])
    keep[:, :3] |= np.isfinite(dist[:, :3])                # at least 3 neighbours when present
    ii = np.repeat(np.arange(n), keep.shape[1])[keep.ravel()]
    jj = idx[keep].astype(int)
    v = np.asarray(P, float)[jj] - np.asarray(P, float)[ii]
    for d in range(3):
        if periodic[d]:
            v[:, d] -= box[d] * np.round(v[:, d] / box[d])
    return ii, jj, v


def bond_order(P, box, periodic, k_max=20, rmax=4.2, method="adaptive"):
    """Symmetric neighbour pairs (a < b), their d6 and length, and the neighbour count of every site."""
    n = len(P)
    ii, jj, v = (sann if method == "sann" else adaptive_shell)(P, box, periodic, k_max, rmax)
    if not len(ii):
        z = np.zeros(0)
        return np.zeros(0, int), np.zeros(0, int), z, z, np.zeros(n, int)
    y = _ylm(L6, v)                                       # (13, n_pairs)
    cnt = np.bincount(ii, minlength=n).astype(float)
    q = np.zeros((n, 2 * L6 + 1), complex)
    for m in range(2 * L6 + 1):
        q[:, m] = (np.bincount(ii, weights=y[m].real, minlength=n)
                   + 1j * np.bincount(ii, weights=y[m].imag, minlength=n))
    q /= np.where(cnt > 0, cnt, 1)[:, None]
    a, b = np.minimum(ii, jj), np.maximum(ii, jj)
    key = np.unique(a.astype(np.int64) * n + b)
    a, b = key // n, key % n
    num = np.real(np.sum(q[a] * np.conj(q[b]), axis=1))
    den = np.linalg.norm(q[a], axis=1) * np.linalg.norm(q[b], axis=1)
    d6 = np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)
    dv = np.asarray(P, float)[b] - np.asarray(P, float)[a]
    for d in range(3):
        if periodic[d]:
            dv[:, d] -= box[d] * np.round(dv[:, d] / box[d])
    nb = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    return a.astype(int), b.astype(int), d6, np.linalg.norm(dv, axis=1), nb


def crystalline(n, a, b, d6, nb, thr, min_bonds, min_frac):
    sb = d6 > thr
    ns = np.bincount(a[sb], minlength=n) + np.bincount(b[sb], minlength=n)
    frac = ns / np.maximum(nb, 1)
    return (ns >= min_bonds) & (frac >= min_frac), sb


def clusters(mask, a, b, sb):
    """Union-find of crystalline sites joined by coherent bonds; label per site (-1 = not crystalline)."""
    n = len(mask)
    par = np.arange(n)

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for i, j in zip(a[sb], b[sb]):
        if mask[i] and mask[j]:
            ri, rj = find(i), find(j)
            if ri != rj:
                par[ri] = rj
    return np.array([find(i) if mask[i] else -1 for i in range(n)])


# --------------------------------------------------------------------------- references (calibration, validation)
def _layers(z, tol=0.3):
    order = np.argsort(z)
    groups, cur = [], [order[0]]
    for i in order[1:]:
        if z[i] - z[cur[-1]] <= tol:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)
    return [np.array(g) for g in groups]


def in_cell_crystal(P_fixed, cell_xy, n_stack=10):
    """Bulk crystal in the strain of this cell from the fixed Li layers: in-plane positions of the layers and their
    spacing, repeated along z with the stacking period found (AB or ABC). None when fewer than 2 layers of >= 5 Li."""
    if len(P_fixed) < 10:
        return None
    lay = [g for g in _layers(P_fixed[:, 2]) if len(g) >= 5]
    if len(lay) < 2:
        return None
    zs = [float(P_fixed[g, 2].mean()) for g in lay]
    dz = float(np.median(np.diff(zs)))
    xy = [P_fixed[g, :2] for g in lay]
    Lx, Ly = cell_xy
    period = 2
    if len(xy) >= 3:
        d = xy[2][:, None, :] - xy[0][None, :, :]
        d[..., 0] -= Lx * np.round(d[..., 0] / Lx)
        d[..., 1] -= Ly * np.round(d[..., 1] / Ly)
        period = 2 if float(np.mean(np.min(np.linalg.norm(d, axis=2), axis=1))) < 0.3 else 3
    n_stack = n_stack - n_stack % period
    P = np.vstack([np.c_[xy[k % period], np.full(len(xy[k % period]), k * dz)] for k in range(n_stack)])
    return P, np.array([Lx, Ly, n_stack * dz]), dz, period


def _lattice(kind, d, reps):
    if kind == "fcc":
        a = d * math.sqrt(2)
        basis = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]])
    elif kind == "sc":
        a = d
        basis = np.array([[0, 0, 0]])
    elif kind == "bcc":
        a = 2 * d / math.sqrt(3)
        basis = np.array([[0, 0, 0], [.5, .5, .5]])
    else:
        raise ValueError(kind)
    g = np.array([[i, j, k] for i in range(reps) for j in range(reps) for k in range(reps)])
    return ((g[:, None, :] + basis[None]).reshape(-1, 3)) * a, np.full(3, a * reps)


def random_packing(n, density, dmin, rng):
    L = (n / density) ** (1 / 3)
    P = rng.uniform(0, L, (n, 3))
    for _ in range(300):
        pr = cKDTree(P, boxsize=L).query_pairs(dmin, output_type="ndarray")
        if not len(pr):
            break
        v = P[pr[:, 1]] - P[pr[:, 0]]
        v -= L * np.round(v / L)
        r = np.linalg.norm(v, axis=1)[:, None]
        push = 0.5 * (dmin - r) * v / np.maximum(r, 1e-9)
        dp = np.zeros_like(P)
        np.add.at(dp, pr[:, 1], push)
        np.add.at(dp, pr[:, 0], -push)
        P = np.mod(P + dp + rng.normal(0, 0.01 * dmin, P.shape), L)
    return P, np.array([L, L, L])


def calibrate(ref, oc, rng):
    """d6 threshold = the value that best separates coherent bonds of the in-cell crystal (thermal displacements
    sigma_A, pooled) from bonds of a random packing at the same density (equal-error point, clipped to 0.5-0.85)."""
    P0, box, dz, _period = ref
    sig = oc["sigma_A"] if isinstance(oc["sigma_A"], (list, tuple)) else [oc["sigma_A"]]
    d_cry = []
    for s in sig:
        _, _, d6, _, _ = bond_order(P0 + rng.normal(0, s, P0.shape), box, (True, True, True), oc["k_max"], oc["rmax_A"])
        d_cry.append(d6)
    d_cry = np.concatenate(d_cry)
    _, _, _, lens, _ = bond_order(P0, box, (True, True, True), oc["k_max"], oc["rmax_A"])
    dnn = float(np.min(lens)) if len(lens) else 3.0
    Pd, bd = random_packing(max(300, len(P0)), len(P0) / np.prod(box), 0.85 * dnn, rng)
    _, _, d_dis, _, _ = bond_order(Pd, bd, (True, True, True), oc["k_max"], oc["rmax_A"])
    grid = np.linspace(0.3, 0.95, 66)
    err = np.array([np.mean(d_cry <= t) + np.mean(d_dis > t) for t in grid])
    near = grid[err <= err.min() + 0.01]                   # every threshold that separates about as well
    thr = float(np.clip(0.5 * (near.min() + near.max()), 0.5, 0.85))
    return thr, dnn, (Pd, bd)


def validation(ref, thr, dnn, disordered, oc, rng):
    """Crystalline fraction through the same code and threshold: in-cell crystal (periodic; and a slab with free
    surfaces, per layer), random packing, LiF Li sublattice (fcc, d = 2.85 A), Li2O Li sublattice (sc, d = 2.31 A)."""
    P0, box, dz, period = ref
    rows = []

    def frac(P, bx, per, label, sigma):
        a, b, d6, _, nb = bond_order(P, bx, per, oc["k_max"], oc["rmax_A"])
        m, _ = crystalline(len(P), a, b, d6, nb, thr, oc["min_solid_bonds"], oc["min_solid_frac"])
        rows.append([label, sigma, len(P), float(np.mean(m))])
        return m
    for s in oc["sigma_A"]:
        frac(P0 + rng.normal(0, s, P0.shape), box, (True, True, True), "in-cell crystal, bulk", s)
        n_l = int(round(box[2] / dz))
        keep = P0[:, 2] < (8 - 0.5) * dz if n_l >= 8 else np.ones(len(P0), bool)
        Ps = P0[keep] + rng.normal(0, s, (int(keep.sum()), 3))
        m = frac(Ps, box, (True, True, False), "in-cell crystal, slab (all layers)", s)
        top = P0[keep][:, 2] > P0[keep][:, 2].max() - 0.5 * dz
        rows.append(["in-cell crystal, slab top layer", s, int(top.sum()), float(np.mean(m[top]))])
        for kind, d, label in (("fcc", 2.85, "LiF Li sublattice (fcc, 2.85 A)"), ("sc", 2.31, "Li2O Li sublattice (sc, 2.31 A)")):
            P, bx = _lattice(kind, d, 6 if kind == "sc" else 4)
            frac(P + rng.normal(0, s, P.shape), bx, (True, True, True), label, s)
    Pd, bd = disordered
    frac(Pd, bd, (True, True, True), "random packing (same density)", 0.0)
    return rows


# --------------------------------------------------------------------------- one block of frames
def _mic_xy(d, Lx, Ly):
    d[..., 0] -= Lx * np.round(d[..., 0] / Lx)
    d[..., 1] -= Ly * np.round(d[..., 1] / Ly)
    return d


def average_block(frames):
    """Mean positions over consecutive frames (minimum image in x and y relative to the first frame)."""
    f0 = frames[0]
    if len(frames) == 1:
        return f0["pos"].copy()
    Lx, Ly = f0["cell"][0, 0], f0["cell"][1, 1]
    acc = np.zeros_like(f0["pos"], dtype=float)
    for f in frames:
        acc += _mic_xy(np.asarray(f["pos"], float) - f0["pos"], Lx, Ly)
    return f0["pos"] + acc / len(frames)


def analyse_block(sym, pos, cell, move, thr, oc, z0, track=None):
    """One time-averaged block. track: global indices of the followed anode Li (or None)."""
    sym = np.asarray(sym)
    li = np.flatnonzero(sym == "Li")
    P = pos[li]
    Lx, Ly = cell[0, 0], cell[1, 1]
    fixed = ~np.asarray(move, bool)[li] if move is not None else np.zeros(len(li), bool)
    a, b, d6, lens, nb = bond_order(P, (Lx, Ly, 1.0), (True, True, False), oc["k_max"], oc["rmax_A"])
    cr, sb = crystalline(len(P), a, b, d6, nb, thr, oc["min_solid_bonds"], oc["min_solid_frac"])
    lab = clusters(cr, a, b, sb)
    anode_labels = set(lab[fixed & (lab >= 0)].tolist())
    in_anode = np.isin(lab, list(anode_labels)) if anode_labels else np.zeros(len(P), bool)
    mob = ~fixed
    z = P[:, 2] - z0
    front = float(np.percentile(z[in_anode], 95)) if in_anode.any() else np.nan
    det = []
    for L_ in sorted(set(lab[(lab >= 0) & ~in_anode].tolist())):
        members = np.flatnonzero(lab == L_)
        if len(members) < oc["min_cluster"]:
            continue
        inside = np.isin(a, members) & np.isin(b, members) & sb
        det.append((len(members), float(np.median(lens[inside])) if inside.any() else np.nan, members))
    det.sort(key=lambda x: -x[0])
    an = np.flatnonzero(np.isin(sym, ["F", "O"]))
    row = dict(n_li=len(P), n_mobile=int(mob.sum()), n_cryst_mobile=int((cr & mob).sum()),
               n_anode_crystal_mobile=int((in_anode & mob).sum()), anode_front_A=front,
               n_detached_domains=len(det), largest_detached=det[0][0] if det else 0,
               largest_detached_nn_A=det[0][1] if det else np.nan)
    fate = None
    if track is not None and len(track):
        loc = np.searchsorted(li, track)                      # positions of the followed Li inside 'li'
        n_an = np.zeros(len(track), int)
        if len(an):
            d = _mic_xy(pos[an][None, :, :] - P[loc][:, None, :], Lx, Ly)
            n_an = (np.linalg.norm(d, axis=2) < oc["anion_A"]).sum(1)
        dl = _mic_xy(P[None, :, :] - P[loc][:, None, :], Lx, Ly)
        n_li = (np.linalg.norm(dl, axis=2) < oc["metal_li_A"]).sum(1) - 1
        c_ = in_anode[loc]
        ox = ~c_ & (n_an > 0)
        met = ~c_ & ~ox & (n_li >= oc["metal_min_li"])
        oth = ~c_ & ~ox & ~met
        on = np.isin(a, loc) | np.isin(b, loc)
        fate = dict(n_followed=len(track), frac_crystalline=float(c_.mean()), frac_disordered_metal=float(met.mean()),
                    frac_bound_F_O=float(ox.mean()), frac_other=float(oth.mean()), mean_z_A=float(z[loc].mean()),
                    d6_followed=float(np.mean(d6[on])) if on.any() else np.nan)
    return row, z[mob], cr[mob], li[in_anode & mob], fate


# --------------------------------------------------------------------------- per case
def _blocks(case, dt_ps, n_avg, dump_fs):
    """(t, averaged positions, first frame of the block) every dt_ps, blocks of n_avg frames inside one file."""
    from .io import drop_abandoned_branches, frame_time, iter_frames
    t_off, next_t = 0.0, 0.0
    for _s, _r, path in case["md_files"]:
        frs, _ = drop_abandoned_branches(list(iter_frames(path, 1)))
        tl = []
        for k, f in enumerate(frs):
            tt = frame_time(f["info"])
            tl.append(tt if tt is not None else (k + 1) * dump_fs / 1000.0)
        if not tl:
            continue
        off = 0.0 if (t_off > 0 and tl[0] >= t_off - 1e-6) else t_off
        for k, tt in enumerate(tl):
            t = off + tt
            if t >= next_t - 1e-6:
                blk = frs[k:k + max(1, n_avg)]
                if len(blk) < n_avg:                       # end of a file: the last n_avg frames, never a lone frame
                    blk = frs[max(0, len(frs) - n_avg):]
                yield t, average_block(blk), blk[0]
                next_t = t + dt_ps
        t_off = off + tl[-1]


def calibrate_in_situ(P, fixed, z0, cell, oc, rng):
    """Threshold from this cell: bonds among the fixed Li and the mobile Li up to calib_height_A above them (the
    metal of the first block, real thermal state) against a random packing of the same density."""
    Lx, Ly = cell[0, 0], cell[1, 1]
    m = fixed | ((P[:, 2] > z0) & (P[:, 2] <= z0 + oc["calib_height_A"]))
    a, b, d6, lens, nb = bond_order(P, (Lx, Ly, 1.0), (True, True, False), oc["k_max"], oc["rmax_A"])
    pos_b = m[a] & m[b]
    if pos_b.sum() < 30:
        return None
    d_cry = d6[pos_b]
    dnn = float(np.median(lens[pos_b]))
    zl = P[m, 2]
    dens = m.sum() / (Lx * Ly * max(zl.max() - zl.min() + dnn, dnn))
    Pd, bd = random_packing(max(300, int(m.sum())), dens, 0.85 * dnn, rng)
    _, _, d_dis, _, _ = bond_order(Pd, bd, (True, True, True), oc["k_max"], oc["rmax_A"])
    grid = np.linspace(0.3, 0.95, 66)
    err = np.array([np.mean(d_cry <= t) + np.mean(d_dis > t) for t in grid])
    near = grid[err <= err.min() + 0.01]
    thr = float(np.clip(0.5 * (near.min() + near.max()), 0.4, 0.85))
    return thr, dnn, float(err.min()), int(pos_b.sum()), (Pd, bd)


def run_case(case, cfg):
    oc = {**DEFAULTS, **(cfg.get("lattice") or {})}
    rng = np.random.default_rng(7)
    frames, prof, val, meta, fate_rows = [], [], [], {}, []
    thr, z0, track = None, 0.0, None
    blocks = []
    for t, pos, f in _blocks(case, float(oc["dt_ps"]), int(oc["avg_frames"]), float(cfg.get("dump_fs", 100.0))):
        sym, cell, move = np.asarray(f["symbols"]), f["cell"], f.get("move")
        li = np.flatnonzero(sym == "Li")
        fixed_li = ~np.asarray(move, bool)[li] if move is not None else np.zeros(len(li), bool)
        if thr is None:
            fx = li[fixed_li]
            z0 = float(pos[fx, 2].max()) if len(fx) else float(np.percentile(pos[li, 2], 5))
            ref = in_cell_crystal(pos[fx], (cell[0, 0], cell[1, 1])) if len(fx) else None
            cal = calibrate_in_situ(pos[li], fixed_li, z0, cell, oc, rng)
            if cal is not None:
                thr, dnn, err, nb_, dis = cal
                meta["calibration"] = (f"in situ: fixed Li + mobile Li up to {oc['calib_height_A']} A above them, "
                                       f"{nb_} bonds, block of {oc['avg_frames']} frames; separation error {err:.3f}")
            if ref is None:
                P_, bx_ = _lattice("bcc", 3.04, 5)
                ref = (P_, bx_, 3.04 / math.sqrt(3), 2)
                meta["reference"] = "ideal bcc (no fixed Li layers found)"
            else:
                meta["reference"] = f"fixed Li layers stacked in this cell (period {ref[3]}, spacing {ref[2]:.3f} A)"
            if cal is None:
                thr, dnn, dis = calibrate(ref, oc, rng)
                meta["calibration"] = "stacked fixed layers (too few bonds for the in-situ calibration)"
            val = validation(ref, thr, dnn, dis, oc, rng)
            meta.update(threshold_d6=thr, nn_A=dnn)
        row, zm, cm, anode_idx, _ = analyse_block(sym, pos, cell, move, thr, oc, z0)
        blocks.append((t, sym, pos, cell, move))
        frames.append({"t_ps": t, **row})
        prof.append((t, zm, cm))
        w0, w1 = oc["ref_window_ps"]
        if track is None and w0 <= t <= w1 + oc["dt_ps"]:
            track = anode_idx                                  # the anode Li followed from now on
            meta["followed_from_ps"] = t
            meta["n_followed"] = int(len(track))
    if not frames:
        return {"frames": [], "profiles": [], "validation": val, "meta": meta, "fate": []}
    if track is None:                                         # short run: follow the first block
        track = analyse_block(*blocks[0][1:], thr, oc, z0)[3]
        meta["followed_from_ps"], meta["n_followed"] = blocks[0][0], int(len(track))
    for t, sym, pos, cell, move in blocks:
        if t < meta["followed_from_ps"] - 1e-9:
            continue
        fate = analyse_block(sym, pos, cell, move, thr, oc, z0, track)[4]
        if fate:
            fate_rows.append({"t_ps": t, **fate})
    w0, w1 = oc["ref_window_ps"]
    ref_n = [f["n_anode_crystal_mobile"] for f in frames if w0 <= f["t_ps"] <= w1]
    meta["anode_crystal_ref"] = float(np.median(ref_n)) if ref_n else float(frames[0]["n_anode_crystal_mobile"])
    meta["ref_definition"] = f"median over {w0:g}-{w1:g} ps" if ref_n else "first block (run too short)"
    t_end = frames[-1]["t_ps"]
    w = float(oc["window_ps"])
    dzb = float(oc["profile_dz_A"])
    pr = []
    for label, sel in (("initial", lambda t: w0 <= t <= max(w1, w0 + w)), ("final", lambda t: t >= t_end - w)):
        zz = np.concatenate([zm for t, zm, cm in prof if sel(t)] or [np.zeros(0)])
        cc = np.concatenate([cm for t, zm, cm in prof if sel(t)] or [np.zeros(0, bool)])
        nfr = sum(1 for t, *_ in prof if sel(t))
        if not len(zz):
            continue
        edges = np.arange(np.floor(zz.min()), np.ceil(zz.max()) + dzb, dzb)
        idx = np.digitize(zz, edges) - 1
        for k in range(len(edges) - 1):
            m = idx == k
            if m.any():
                pr.append([label, round(0.5 * (edges[k] + edges[k + 1]), 2), float(m.sum()) / nfr,
                           float(np.mean(cc[m])), nfr])
    meta["z0_definition"] = "heights above the top of the fixed Li layers"
    return {"frames": frames, "profiles": pr, "validation": val, "meta": meta, "fate": fate_rows}


def _job(args):
    case, cfg, path = args
    t0 = time.time()
    res = run_case(case, cfg)
    with open(path, "wb") as fh:
        pickle.dump(res, fh)
    return case["name"], time.time() - t0


FCOLS = ["t_ps", "n_li", "n_mobile", "n_cryst_mobile", "n_anode_crystal_mobile", "anode_front_A",
         "n_detached_domains", "largest_detached", "largest_detached_nn_A"]
FATE_COLS = ["t_ps", "n_followed", "frac_crystalline", "frac_disordered_metal", "frac_bound_F_O", "frac_other",
             "mean_z_A", "d6_followed"]


def run_lattice(results, cfg, out):
    from .io import discover_case
    oc = {**DEFAULTS, **(cfg.get("lattice") or {})}
    cdir = os.path.join(cfg["output_dir"], "cache_lattice")
    os.makedirs(cdir, exist_ok=True)
    jobs, paths = [], {}
    for r in results:
        case = discover_case(r["root"], r["group"])
        case["name"] = r["name"]
        sig = hashlib.sha1(repr((VERSION, sorted((k, repr(v)) for k, v in oc.items()), case["md_files"],
                                 [os.path.getsize(p) for *_x, p in case["md_files"] if os.path.isfile(p)])).encode()
                           ).hexdigest()[:12]
        p = os.path.join(cdir, f"{r['name']}_{sig}.pkl")
        paths[r["name"]] = (r, p)
        if not os.path.isfile(p):
            jobs.append((case, cfg, p))
    if jobs:
        nw = int(oc.get("workers") or cfg.get("workers", 4))
        print(f"[lattice] {len(jobs)} case(s): Li q6 bond order every {oc['dt_ps']} ps on {oc['avg_frames']}-frame "
              f"averages, {nw} worker(s)")
        with ProcessPoolExecutor(max_workers=max(1, min(nw, len(jobs)))) as ex:
            for fut in as_completed([ex.submit(_job, j) for j in jobs]):
                name, dt = fut.result()
                print(f"[lattice] done {name} ({dt:.0f} s)")
    src = os.path.join(out, "source_data")
    os.makedirs(src, exist_ok=True)
    F, Pr, V, FT, S = [], [], [], [], []
    for name, (r, p) in paths.items():
        with open(p, "rb") as fh:
            res = pickle.load(fh)
        m = res["meta"]
        nref = m.get("anode_crystal_ref") or np.nan
        for fr in res["frames"]:
            F.append([r["group"], name] + [fr[c] for c in FCOLS] + [fr["n_anode_crystal_mobile"] / nref if nref else np.nan])
        Pr += [[r["group"], name] + list(x) for x in res["profiles"]]
        V += [[r["group"], name, m.get("reference", ""), m.get("threshold_d6", np.nan)] + list(x) for x in res["validation"]]
        FT += [[r["group"], name] + [x[c] for c in FATE_COLS] for x in res.get("fate", [])]
        if res["frames"]:
            f1 = res["frames"][-1]
            fe = res["fate"][-1] if res.get("fate") else {}
            t_ref = m.get("followed_from_ps", 0.0)
            dt_ns = max((f1["t_ps"] - t_ref) / 1000.0, 1e-9)
            S.append([r["group"], name, round(f1["t_ps"], 1), round(nref, 1), f1["n_anode_crystal_mobile"],
                      round(f1["n_anode_crystal_mobile"] / nref, 3) if nref else "",
                      round((nref - f1["n_anode_crystal_mobile"]) / dt_ns, 1) if nref else "",
                      round(f1["anode_front_A"], 2) if f1["anode_front_A"] == f1["anode_front_A"] else "",
                      max(x["largest_detached"] for x in res["frames"]), f1["largest_detached"],
                      m.get("n_followed", ""), *(round(fe.get(k, np.nan), 3) for k in
                                                 ("frac_crystalline", "frac_disordered_metal", "frac_bound_F_O",
                                                  "frac_other", "mean_z_A", "d6_followed")),
                      round(m.get("threshold_d6", np.nan), 3)])
            print(f"[lattice] {name}: threshold {m.get('threshold_d6', float('nan')):.2f} ({m.get('calibration', '')}); "
                  f"anode crystal {nref:.0f} ({m.get('ref_definition', '')}) -> {f1['n_anode_crystal_mobile']}; "
                  f"followed anode Li at the end: crystalline {fe.get('frac_crystalline', float('nan')):.2f}, "
                  f"disordered metal {fe.get('frac_disordered_metal', float('nan')):.2f}, "
                  f"bound to F/O {fe.get('frac_bound_F_O', float('nan')):.2f}")

    def w(name, head, rows):
        from .clock import clock_rows                    # v6.25: time stamps on the MD + kMC clock
        with open(os.path.join(src, name), "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(head)
            wr.writerows(clock_rows(head, rows))
    w("lattice_frames.csv", ["group", "case"] + FCOLS + ["anode_crystal_retained"], F)
    w("lattice_profiles.csv", ["group", "case", "window", "z_A", "mobile_li_per_frame", "frac_crystalline",
                               "n_frames"], Pr)
    w("lattice_validation.csv", ["group", "case", "reference", "threshold_d6", "test", "sigma_A", "n_sites",
                                 "frac_crystalline"], V)
    w("lattice_fate.csv", ["group", "case"] + FATE_COLS, FT)
    w("lattice_summary.csv", ["group", "case", "t_end_ps", "anode_cryst_ref", "anode_cryst_end", "retained",
                              "loss_Li_per_ns", "front_end_A", "max_interphase_domain", "interphase_domain_end",
                              "n_followed", "end_crystalline", "end_disordered_metal", "end_bound_F_O", "end_other",
                              "end_mean_z_A", "end_d6_followed", "threshold_d6"], S)
    return paths
