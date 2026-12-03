"""Height profiles of a time window, the SEI boundary and the SEI zones (Fig 3a, 4a-4e, 5b-d).

Window profiles are sums of the block profiles of track.py whose mean time lies in the window, divided by the number
of sampled frames, so a profile is a time average over the window (number density = count / (area x dz x frames)).

SEI boundary (v6.20): phi(z) = P / (P + E), P = atoms of inorganic and organic fragments + Li+ coordinated mainly by
them, E = intact electrolyte, gases, solvated Li+. z_sei = first height above the Li surface from which phi stays
below sei_phi over sei_persist_A.

SEI zones (v6.28): three equal zones of the SEI thickness z_sei (inner, middle, outer), see sei_zones. The earlier
composition-defined zones (dynamic programming on the product composition) are removed.
"""
from __future__ import annotations

import numpy as np

from .chem import MOTIFS, feature_of

ZONES = ("inner", "middle", "outer")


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


def sei_zones(z_sei):
    """SEI zones (v6.28): the SEI [0, z_sei] in three equal zones inner / middle / outer, boundaries
    [0, z_sei/3, 2 z_sei/3, z_sei]. The same zones are used in every paper figure and in the global Fig 06."""
    if not np.isfinite(z_sei) or z_sei <= 0:
        return None, "no SEI"
    return [0.0, float(z_sei) / 3.0, 2.0 * float(z_sei) / 3.0, float(z_sei)], "thirds of z_sei"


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
