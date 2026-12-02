"""Height profiles of a time window, the SEI boundary and the composition-defined chemical zones (Fig 3a, 4a-4e).

Window profiles are sums of the block profiles of track.py whose mean time lies in the window, divided by the number
of sampled frames, so a profile is a time average over the window (number density = count / (area x dz x frames)).

SEI boundary (v6.20): phi(z) = P / (P + E), P = atoms of inorganic and organic fragments + Li+ coordinated mainly by
them, E = intact electrolyte, gases, solvated Li+. z_sei = first height above the Li surface from which phi stays
below sei_phi over sei_persist_A.

Chemical zones: the SEI [0, z_sei] is cut into n_zones contiguous zones so that the composition inside each zone is as
uniform as possible: the composition of a height bin is the vector of fractions of the zone_features (motif families
of chem.py), each bin weighted by its number of fragments; the cut minimises the weighted within-zone sum of squared
deviations (exact dynamic programming, minimum width zone_min_width_A). Atoms below z = 0 belong to the inner zone.

Product composition (v6.21, stage rule): the composition of the SEI products inside [0, z_sei] (fraction of every
product feature, electrolyte and gas excluded); its distance to the final composition (total variation distance,
0 = identical, 1 = disjoint) measures whether the chemistry of the interphase still changes.
"""
from __future__ import annotations

import numpy as np

from .chem import MOTIFS, feature_of

ZONES = ("inner", "middle", "outer")
NON_PRODUCT = ("electrolyte", "gas")


def window_blocks(P, t0, t1):
    B = P["blocks"]
    tm = np.asarray(B["t_mean"], float)
    return np.flatnonzero(np.isfinite(tm) & (tm >= t0) & (tm <= t1) & (np.asarray(B["n"]) > 0))


def window_profile(P, t0, t1):
    """Time-averaged profiles over [t0, t1]: dict motif (n_motif, nz), cls (5, nz), li (6, nz), li_cn (nel, nz),
    li_n (nz), frames, z centres. Counts per frame (not densities)."""
    B = P["blocks"]
    idx = window_blocks(P, t0, t1)
    n = float(np.sum(np.asarray(B["n"])[idx])) if len(idx) else 0.0
    zb = np.asarray(P["zbins"], float)
    out = {"z": 0.5 * (zb[1:] + zb[:-1]), "dz": float(zb[1] - zb[0]), "frames": n}
    for k in ("motif", "cls", "li", "li_cn"):
        a = np.asarray(B[k])[idx].sum(0) if len(idx) else np.zeros(np.asarray(B[k]).shape[1:])
        out[k] = a / n if n else a
    a = np.asarray(B["li_n"])[idx].sum(0) if len(idx) else np.zeros(len(out["z"]))
    out["li_n"] = a / n if n else a
    out["li_cn_raw"] = np.asarray(B["li_cn"])[idx].sum(0) if len(idx) else np.zeros_like(out["li_cn"])
    out["li_n_raw"] = a
    return out


def features(prof, names):
    """(nz, n_features) fragment counts per frame of the zone features."""
    F = np.zeros((len(prof["z"]), len(names)))
    for mi, m in enumerate(MOTIFS):
        f = feature_of(m)
        if f in names:
            F[:, names.index(f)] += prof["motif"][mi]
    return F


def product_composition(prof, z_sei, names):
    """Fraction of every product feature inside [0, z_sei] (electrolyte / gas excluded); None without products."""
    if not np.isfinite(z_sei) or z_sei <= 0:
        return None
    feat = [n for n in names if n not in NON_PRODUCT]
    z = prof["z"]
    sel = (z >= 0) & (z <= z_sei)
    v = features(prof, feat)[sel].sum(0)
    s = v.sum()
    return v / s if s > 0 else None


def tv_distance(p, q):
    if p is None or q is None:
        return np.nan
    return float(0.5 * np.abs(np.asarray(p) - np.asarray(q)).sum())


def segment(X, k, min_bins):
    """Exact DP: cut rows of X (bins x features, counts) into k contiguous segments minimising the weighted
    within-segment SSE of the row compositions. Returns the start index of segments 2..k (len k-1) or None."""
    n = X.shape[0]
    if n < k * max(min_bins, 1):
        return None
    w = X.sum(1)
    Fr = np.divide(X, w[:, None], out=np.zeros_like(X), where=w[:, None] > 0)
    Sw = np.r_[0.0, np.cumsum(w)]
    Swf = np.vstack([np.zeros(X.shape[1]), np.cumsum(w[:, None] * Fr, 0)])
    Swff = np.r_[0.0, np.cumsum(w * (Fr ** 2).sum(1))]

    def cost(i, j):
        ww = Sw[j] - Sw[i]
        if ww <= 0:
            return 0.0
        v = Swf[j] - Swf[i]
        return float(Swff[j] - Swff[i] - (v @ v) / ww)
    INF = np.inf
    D = np.full((k + 1, n + 1), INF)
    arg = np.zeros((k + 1, n + 1), int)
    D[0, 0] = 0.0
    for s in range(1, k + 1):
        for j in range(s * min_bins, n + 1):
            best, bi = INF, -1
            for i in range((s - 1) * min_bins, j - min_bins + 1):
                if D[s - 1, i] == INF:
                    continue
                c = D[s - 1, i] + cost(i, j)
                if c < best:
                    best, bi = c, i
            D[s, j], arg[s, j] = best, bi
    if not np.isfinite(D[k, n]):
        return None
    cuts, j = [], n
    for s in range(k, 0, -1):
        i = arg[s, j]
        cuts.append(i)
        j = i
    return sorted(cuts)[1:]


def chemical_zones(prof, z_top, pc):
    """Zone boundaries [0, z1, z2, z_top] (n_zones = 3) from the composition of the window profile."""
    names = list(pc["zone_features"])
    z = prof["z"]
    k = int(pc["n_zones"])
    if not np.isfinite(z_top) or z_top <= 0:
        return None, "no SEI top"
    sel = np.flatnonzero((z >= 0) & (z <= z_top))
    if len(sel) < k:
        return None, "SEI thinner than the bins"
    X = features(prof, names)[sel]
    mb = max(1, int(round(float(pc["zone_min_width_A"]) / prof["dz"])))
    cuts = segment(X, k, mb)
    if cuts is None:
        e = list(np.linspace(0, z_top, k + 1))
        return e, "thirds (too few bins for the composition cut)"
    zb = z[sel] - prof["dz"] / 2
    return [0.0] + [float(zb[c]) for c in cuts] + [float(z_top)], "composition (DP)"


def zone_of(z, edges):
    if edges is None or z is None or not np.isfinite(z):
        return "n/a"
    if z < edges[1]:
        return ZONES[0]
    for i in range(1, len(edges) - 1):
        if z < edges[i + 1]:
            return ZONES[min(i, len(ZONES) - 1)]
    return "above SEI"


def median_height(counts, z):
    c = np.asarray(counts, float)
    if c.sum() <= 0:
        return np.nan
    cs = np.cumsum(c) / c.sum()
    return float(np.interp(0.5, cs, z))


def phi_profile(prof, sigma_A):
    from .smooth import gauss_z
    cls, li, dz = prof["cls"], prof["li"], prof["dz"]
    P = gauss_z(cls[0] + cls[1], dz, sigma_A)
    E = gauss_z(cls[2] + cls[3] + li[4], dz, sigma_A)
    M = gauss_z(li[0] + li[1], dz, sigma_A)
    with np.errstate(all="ignore"):
        phi = np.where(P + E > 1e-3, P / (P + E), np.nan)
    return phi, P, E, M


def sei_boundary(prof, pc):
    """SEI outer boundary z_sei. Returns (z_sei, phi, P, E, M)."""
    phi, P, E, M = phi_profile(prof, float(pc["smooth_A"]))
    z = prof["z"]
    dz = prof["dz"]
    w = max(1, int(round(float(pc["sei_persist_A"]) / dz)))
    thr = float(pc["sei_phi"])
    below = ~(phi >= thr)
    start = np.flatnonzero(z >= 0)
    z_sei = np.nan
    if len(start):
        i0 = start[0]
        if P[i0:].sum() <= 0:
            return 0.0, phi, P, E, M
        for i in range(i0, len(z) - w + 1):
            if below[i:i + w].all():
                z_sei = float(z[i] - dz / 2)
                break
        if not np.isfinite(z_sei):
            z_sei = float(z[-1])
    return max(z_sei, 0.0), phi, P, E, M
