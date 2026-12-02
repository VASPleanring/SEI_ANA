"""Steinhardt q4/q6 (and Lechner-Dellago averaged q4bar/q6bar) of the anion
polyhedron around every Li+ that is coordinated by >= N anions belonging to
INORGANIC fragments. Reference values are computed (not assumed) from ideal
polyhedra with exactly the same routine."""
from __future__ import annotations

import numpy as np

try:
    from scipy.special import sph_harm_y as _sph
    _NEW = True
except ImportError:  # scipy < 1.15
    from scipy.special import sph_harm as _sph
    _NEW = False

from .graph import mic, self_pairs


def _ylm(l, v):
    r = np.linalg.norm(v, axis=1)
    th = np.arccos(np.clip(v[:, 2] / r, -1.0, 1.0))
    ph = np.arctan2(v[:, 1], v[:, 0])
    m = np.arange(-l, l + 1)[:, None]
    if _NEW:
        return _sph(l, m, th[None, :], ph[None, :])
    return _sph(m, l, ph[None, :], th[None, :])


def qlm(l, v):
    return _ylm(l, np.asarray(v, float)).mean(axis=1)


def ql(l, q):
    q = np.atleast_2d(q)
    return np.sqrt(4.0 * np.pi / (2 * l + 1) * np.sum(np.abs(q) ** 2, axis=-1))


def _ref(vecs):
    v = np.asarray(vecs, float)
    return float(ql(4, qlm(4, v))[0]), float(ql(6, qlm(6, v))[0])


REFERENCES = {
    "octahedral (rock-salt LiF)": _ref([(1, 0, 0), (-1, 0, 0), (0, 1, 0),
                                        (0, -1, 0), (0, 0, 1), (0, 0, -1)]),
    "tetrahedral (antifluorite Li$_2$O)": _ref([(1, 1, 1), (1, -1, -1),
                                               (-1, 1, -1), (-1, -1, 1)]),
}
REF_NAMES = list(REFERENCES)


COMP_NAMES = ("Li\u2013F only", "Li\u2013O only", "mixed F/O", "other")


def li_polyhedra(pos, cell, li, anions, ia, ib, ocfg, an_el=None):
    """ia/ib: local indices (into li / anions) of Li-anion(inorganic) contacts.
    an_el: element of every anion (same order as `anions`); gives the composition label
    'comp' of each polyhedron: 0 F only, 1 O only, 2 F and O, 3 anything else."""
    empty = {k: np.zeros(0) for k in ("q4", "q6", "q4b", "q6b", "ncoord", "cls", "comp")}
    if len(ia) == 0:
        return empty
    Lx, Ly = cell[0, 0], cell[1, 1]
    o = np.argsort(ia, kind="stable")
    ia, ib = ia[o], ib[o]
    u, start, cnt = np.unique(ia, return_index=True, return_counts=True)
    sel = cnt >= ocfg["min_neighbors"]
    if not sel.any():
        return empty
    Q4, Q6, comp = [], [], []
    for c, s, n in zip(u[sel], start[sel], cnt[sel]):
        v = mic(pos[anions[ib[s:s + n]]] - pos[li[c]], Lx, Ly)
        Q4.append(qlm(4, v))
        Q6.append(qlm(6, v))
        if an_el is None:
            comp.append(3)
        else:
            es = set(np.asarray(an_el)[ib[s:s + n]].tolist())
            comp.append(0 if es == {"F"} else 1 if es == {"O"} else 2 if es == {"F", "O"} else 3)
    Q4, Q6 = np.array(Q4), np.array(Q6)
    centres = u[sel]
    a, b, _ = self_pairs(pos[li[centres]], Lx, Ly, ocfg["li_li_cutoff"])
    S4, S6, nn = Q4.copy(), Q6.copy(), np.ones(len(centres))
    np.add.at(S4, a, Q4[b]); np.add.at(S4, b, Q4[a])
    np.add.at(S6, a, Q6[b]); np.add.at(S6, b, Q6[a])
    np.add.at(nn, a, 1); np.add.at(nn, b, 1)
    q4, q6 = ql(4, Q4), ql(6, Q6)
    refs = np.array([REFERENCES[k] for k in REF_NAMES])
    dist = np.sqrt((q4[:, None] - refs[None, :, 0]) ** 2 + (q6[:, None] - refs[None, :, 1]) ** 2)
    lab = np.where(dist.min(1) <= ocfg["match_tol"], dist.argmin(1), -1)
    return {"q4": q4, "q6": q6, "q4b": ql(4, S4 / nn[:, None]),
            "q6b": ql(6, S6 / nn[:, None]), "ncoord": cnt[sel].astype(float),
            "cls": lab.astype(float), "comp": np.asarray(comp, float)}
