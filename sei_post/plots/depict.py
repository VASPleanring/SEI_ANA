"""Vector 2D depiction of a species, drawn from the SAME covalent graph that defines its ID.

Connectivity only: every bond is drawn as a single line, no charges or bond orders (they are
not observables of an MLFF trajectory). Skeletal carbons are unlabelled; hetero atoms and
terminal carbons carry their explicit hydrogen counts. Coordinates come from RDKit's 2D
depiction when RDKit is installed, otherwise from the principal-plane projection of the
species' real representative geometry.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

import numpy as np

from .. import registry as _reg

BOND_IN = 0.15              # target bond length (inch) in every depiction
DOUBLE_GAP = 0.020          # half distance (inch) between the two lines of a double bond

# Drawing templates for species whose identity is fixed (precursors): the textbook structure,
# with bond orders and formal charges, replaces the connectivity-only depiction. Keyed by
# dictionary ID; extend or override with network.display_smiles in the YAML.
DISPLAY_SMILES = {
    "P1": "O=C1OCCO1",                       # ethylene carbonate (EC)
    "P2": "O=S(=O)(F)[N-]S(=O)(=O)F",        # FSI-
    "P3": "F[P-](F)(F)(F)(F)F",              # PF6-
}
TEXT_ONLY_CLASSES = ("inorganic", "gas")    # drawn as formula only (network.text_only_classes)
FS_MIN, FS_MAX, FS_SINGLE = 5.0, 6.5, 7.0
BOND_LW = 0.5               # bond line width (pt) of every drawing; network.bond_lw_pt (v6.13)
ATOM_LABEL_WEIGHT = "normal"  # element labels inside the drawings; network.atom_label_bold (v6.13)
TEXT_ONLY_IDS = set()       # species drawn as formula only, by ID (network.text_only_ids; v6.14)

_VAL = {"C": (4,), "N": (3,), "O": (2,), "S": (2, 4, 6), "P": (3, 5), "F": (1,), "Cl": (1,), "Br": (1,),
        "I": (1,), "B": (3,), "Si": (4,), "Se": (2,)}
_CHARGE_PREF = {"O": 0, "N": 1, "S": 2, "F": 3, "C": 4}


def infer_bonding(syms, bonds, hcount, charge=None):
    """Bond orders and formal charges from connectivity + H counts (+ total charge if known).

    Each atom gets the smallest standard valence that holds its bonds (S and P take their
    expanded valence when a neighbour can share a double bond, e.g. S=O). Remaining valences of
    neighbouring atoms are paired into double (or triple) bonds, starting from the atoms with the
    fewest choices. Unpaired valences become negative charges (O, N, S first, up to the total
    charge when it is known) and the rest radical sites; an unpaired carbon is always drawn as a
    radical (the total charge of the species is given by its formula label). Returns (orders, q, radical) with
    orders {(i, j): 1|2|3}, q[i] formal charge, radical[i] bool."""
    n = len(syms)
    nb = defaultdict(set)
    for i, j in bonds:
        nb[i].add(j)
        nb[j].add(i)
    used = [len(nb[i]) + hcount.get(i, 0) for i in range(n)]
    unsat, q = [0] * n, [0] * n
    for i in range(n):
        opts = _VAL.get(syms[i])
        if not opts:
            continue
        ok = [v for v in opts if v >= used[i]]
        if not ok:
            q[i] = -1 if syms[i] in ("P", "B", "Al") else +1      # PF6-, BF4-, oxonium
            continue
        unsat[i] = ok[0]
    for i in range(n):                                         # expanded valence for S/P with terminal O
        opts = _VAL.get(syms[i], ())
        if unsat[i] and len(opts) > 1:
            free_nb = sum(1 for j in nb[i] if _VAL.get(syms[j]) and min(_VAL[syms[j]]) - used[j] > 0)
            ok = [v for v in opts if v >= used[i]]
            unsat[i] = min(ok[-1], used[i] + free_nb) if free_nb else ok[0]
    unsat = [max(0, unsat[i] - used[i]) if _VAL.get(syms[i]) and q[i] == 0 else 0 for i in range(n)]
    orders = {tuple(sorted(b)): 1 for b in bonds}
    while True:
        cand = [(i, j) for (i, j) in orders if unsat[i] > 0 and unsat[j] > 0 and orders[(i, j)] < 3]
        if not cand:
            break

        def choices(a):
            return sum(1 for b in nb[a] if unsat[b] > 0)
        cand.sort(key=lambda e: (min(choices(e[0]), choices(e[1])),
                                 -(syms[e[0]] == "O") - (syms[e[1]] == "O"),     # C=O, S=O first
                                 max(choices(e[0]), choices(e[1])),
                                 -(syms[e[0]] != "C") - (syms[e[1]] != "C"), e))
        i, j = cand[0]
        orders[(i, j)] += 1
        unsat[i] -= 1
        unsat[j] -= 1
    radical = [False] * n
    left = sorted((i for i in range(n) if unsat[i] > 0), key=lambda i: (_CHARGE_PREF.get(syms[i], 5), i))
    try:
        qtot = int(str(charge).replace("+", "")) if str(charge).strip() not in ("", "None") else None
    except ValueError:
        qtot = None
    budget = None if qtot is None else max(0, -qtot - sum(-x for x in q if x < 0))
    for i in left:
        if syms[i] == "C":                       # unpaired carbon: radical site, never a drawn carbanion
            radical[i] = True
        elif budget is None:
            q[i] -= unsat[i]
        elif budget > 0:
            take = min(unsat[i], budget)
            q[i] -= take
            budget -= take
            radical[i] = unsat[i] > take
        else:
            radical[i] = True
    return orders, q, radical


def _qlabel(qi):
    if qi == 0:
        return ""
    sign = "-" if qi < 0 else "+"
    return f"$^{{{sign}}}$" if abs(qi) == 1 else f"$^{{{abs(qi)}{sign}}}$"


def depiction(reg, k):
    s = reg.sp[k]
    elems, edges = s["elems"], s["edges"]
    heavy = [i for i, e in enumerate(elems) if e != "H"] or list(range(len(elems)))
    hs = set(heavy)
    idx = {a: i for i, a in enumerate(heavy)}
    hcount, bonds = Counter(), set()
    for a, b in edges:
        if a in hs and b in hs:
            bonds.add((min(idx[a], idx[b]), max(idx[a], idx[b])))
        elif a in hs:
            hcount[idx[a]] += 1
        elif b in hs:
            hcount[idx[b]] += 1
    deg = Counter()
    for i, j in bonds:
        deg[i] += 1
        deg[j] += 1
    xy = None
    if _reg.HAS_RDKIT and any(e != "H" for e in elems):
        try:
            m = _reg._mol(elems, edges)
            conf = m.GetConformer()
            xy = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y]
                           for i in range(m.GetNumAtoms())])
            if len(xy) != len(heavy):
                xy = None
        except Exception:
            xy = None
    if xy is None:
        P = np.asarray(s["coords"], float)[heavy]
        P = P - P.mean(0)
        if len(P) >= 2:
            _, _, vt = np.linalg.svd(P, full_matrices=False)
            xy = P @ vt[:2].T
        else:
            xy = np.zeros((1, 2))
    syms = [elems[a] for a in heavy]
    try:
        charge = reg.charge(k) if hasattr(reg, "charge") else None
    except Exception:
        charge = None
    orders, q, rad = infer_bonding(syms, bonds, dict(hcount), charge)
    labels = []
    for a in heavy:
        i = idx[a]
        sym, nh = elems[a], hcount[i]
        if sym == "C" and deg[i] >= 2 and q[i] == 0 and not rad[i]:
            labels.append(None)
            continue
        h = "" if nh == 0 or sym == "H" else ("H" if nh == 1 else f"H$_{{{nh}}}$")
        labels.append(sym + h + _qlabel(q[i]) + ("\u2022" if rad[i] else ""))
    return {"xy": np.asarray(xy, float), "labels": labels, "bonds": sorted(bonds), "orders": orders}


def _label_width(lab):
    """Visible width of a label in em: 'CH$_{2}$' -> C, H full width, subscript 2 at 0.6."""
    if not lab:
        return 0.0
    scripts = re.findall(r"\$[_^]\{([^}]*)\}\$", lab)
    main = re.sub(r"\$[_^]\{[^}]*\}\$", "", lab)
    subs = sum(len(m.replace("\\bullet", "*")) for m in scripts)
    dots = main.count("\u2022")
    return 0.62 * (len(main) - dots) + 0.40 * (subs + dots)


def _trim(lab, u, fs):
    """Distance from the atom centre to the edge of its label box along direction u (inch):
    bonds stop at the label instead of running through multi-character labels."""
    if not lab:
        return 0.0
    a = 0.5 * _label_width(lab) * fs / 72.0 + 0.012      # half width
    b = 0.36 * fs / 72.0 + 0.010                          # half height
    ux, uy = abs(u[0]) + 1e-9, abs(u[1]) + 1e-9
    return float(min(a / ux, b / uy))


def mol_extent(dep, bl_t=BOND_IN):
    """(scale in inch/unit, width, height) of the drawing at the target bond length."""
    xy, bonds = dep["xy"], dep["bonds"]
    if len(xy) == 1 or not bonds:
        return 1.0, 0.18 * (len(xy) - 1), 0.0
    bl = float(np.median([np.hypot(*(xy[i] - xy[j])) for i, j in bonds])) or 1.5
    s = bl_t / bl
    return s, float(np.ptp(xy[:, 0]) * s), float(np.ptp(xy[:, 1]) * s)


def draw_mol(ax, dep, cx, cy, aw, ah, col="#111111", lw=None, zorder=4):
    """Draw centred at (cx, cy) inside a box aw x ah (data units = inches). lw None: BOND_LW."""
    lw = BOND_LW if lw is None else lw
    xy, labels, bonds = dep["xy"], dep["labels"], dep["bonds"]
    if len(xy) == 1 or not bonds:
        pts = [(cx, cy)] if len(xy) == 1 else [(cx + (i - (len(xy) - 1) / 2) * 0.18, cy)
                                               for i in range(len(xy))]
        for (x, y), lab in zip(pts, labels):
            ax.text(x, y, lab or "C", ha="center", va="center", fontsize=FS_SINGLE, color=col,
                    zorder=zorder + 1)
        return
    s, w, h = mol_extent(dep, dep.get("bl", BOND_IN))
    s *= min(1.0, (aw - 0.04) / max(w, 1e-6), (ah - 0.02) / max(h, 1e-6))
    bl = float(np.median([np.hypot(*(xy[i] - xy[j])) for i, j in bonds])) or 1.5
    fs = float(np.clip(s * bl * 72 * 0.5, FS_MIN, FS_MAX))
    c0 = (xy.min(0) + xy.max(0)) / 2.0
    P = (xy - c0) * s + np.array([cx, cy])
    for i, j in bonds:
        p, q = P[i].copy(), P[j].copy()
        v = q - p
        L = float(np.hypot(*v)) or 1e-9
        u = v / L
        p = p + u * min(_trim(labels[i], u, fs), 0.45 * L)
        q = q - u * min(_trim(labels[j], u, fs), 0.45 * L)
        order = (dep.get("orders") or {}).get((i, j), 1)
        if order >= 2:
            nrm = np.array([-u[1], u[0]]) * DOUBLE_GAP
            offs = (-nrm, nrm) if order == 2 else (-1.6 * nrm, 0 * nrm, 1.6 * nrm)
            for o in offs:
                ax.plot([p[0] + o[0], q[0] + o[0]], [p[1] + o[1], q[1] + o[1]], color=col, lw=lw,
                        solid_capstyle="butt", zorder=zorder)
            continue
        ax.plot([p[0], q[0]], [p[1], q[1]], color=col, lw=lw, solid_capstyle="round", zorder=zorder)
    for (x, y), lab in zip(P, labels):
        if lab:
            ax.text(x, y, lab, ha="center", va="center", fontsize=fs, color=col, zorder=zorder + 1,
                    fontweight=ATOM_LABEL_WEIGHT)


def depiction_from_smiles(smi):
    """Textbook 2D depiction of a SMILES (RDKit CoordGen): heavy atoms, bond orders, charges."""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    m = Chem.MolFromSmiles(smi)
    if m is None:
        raise ValueError(f"unparsable display SMILES {smi!r}")
    m = Chem.RemoveHs(m)
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(m)
    c = m.GetConformer()
    xy = np.array([[c.GetAtomPosition(i).x, c.GetAtomPosition(i).y] for i in range(m.GetNumAtoms())])
    labels = []
    for a in m.GetAtoms():
        sym, nh, q = a.GetSymbol(), a.GetTotalNumHs(), a.GetFormalCharge()
        if sym == "C" and a.GetDegree() >= 2 and q == 0:
            labels.append(None)
            continue
        h = "" if nh == 0 else ("H" if nh == 1 else f"H$_{{{nh}}}$")
        qs = "" if q == 0 else ("$^{-}$" if q == -1 else "$^{+}$" if q == 1 else f"$^{{{abs(q)}{'-' if q < 0 else '+'}}}$")
        labels.append(sym + h + qs)
    bonds, orders = [], {}
    for b in m.GetBonds():
        i, j = sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
        bonds.append((i, j))
        orders[(i, j)] = int(round(b.GetBondTypeAsDouble()))
    return {"xy": xy, "labels": labels, "bonds": sorted(bonds), "orders": orders}


def text_depiction(label):
    """Formula-only node (no structure)."""
    return {"xy": np.zeros((1, 2)), "labels": [label], "bonds": [], "text_only": True}


def display_depiction(reg, k, display_smiles=None, text_only_classes=TEXT_ONLY_CLASSES, label=None):
    """Depiction used in figures: template SMILES for fixed species (by ID), formula only for the
    listed classes, otherwise the connectivity of the mined graph."""
    tmpl = dict(DISPLAY_SMILES)
    tmpl.update(display_smiles or {})
    sid = reg.id(k)
    osid = (getattr(reg, "old_ids", None) or {}).get(k, sid)      # v6.14: built-in templates use the old IDs
    hit = sid if sid in tmpl else (osid if osid in tmpl else None)
    if hit is not None and _reg.HAS_RDKIT:
        try:
            return depiction_from_smiles(tmpl[hit])
        except Exception:
            pass
    if sid in TEXT_ONLY_IDS:                             # YAML text_only_ids / by_formula first
        return text_depiction(label or reg.tex(k))
    disp = reg.display(k) if hasattr(reg, "display") else ""
    if disp == "formula":                                # v6.26: display column of species_ids_lock.csv
        return text_depiction(label or reg.tex(k))
    if disp == "structure":
        return depiction(reg, k)
    if reg.cls(k) in tuple(text_only_classes or ()):
        return text_depiction(label or reg.tex(k))
    return depiction(reg, k)


def mined_smiles(reg, k):
    """SMILES of the mined fragment with the bond orders and charges inferred for the drawing
    (H positions as found in the trajectory)."""
    if not _reg.HAS_RDKIT:
        return ""
    from rdkit import Chem
    s = reg.sp[k]
    elems, edges = s["elems"], s["edges"]
    heavy = [i for i, e in enumerate(elems) if e != "H"]
    idx = {a: i for i, a in enumerate(heavy)}
    hc, bonds = Counter(), set()
    for a, b in edges:
        if a in idx and b in idx:
            bonds.add((min(idx[a], idx[b]), max(idx[a], idx[b])))
        elif a in idx:
            hc[idx[a]] += 1
        elif b in idx:
            hc[idx[b]] += 1
    try:
        charge = reg.charge(k)
    except Exception:
        charge = None
    orders, q, rad = infer_bonding([elems[a] for a in heavy], sorted(bonds), dict(hc), charge)
    m = Chem.RWMol()
    for i, a in enumerate(heavy):
        at = Chem.Atom(elems[a])
        at.SetFormalCharge(int(q[i]))
        at.SetNumExplicitHs(int(hc[i]))
        at.SetNoImplicit(True)
        at.SetNumRadicalElectrons(1 if rad[i] else 0)
        m.AddAtom(at)
    bt = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
    for (i, j), o in orders.items():
        m.AddBond(i, j, bt.get(o, Chem.BondType.SINGLE))
    try:
        mol = m.GetMol()
        Chem.SanitizeMol(mol, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        return Chem.MolToSmiles(mol)
    except Exception:
        return ""


def label_tex(reg, k, charge_overrides=None):
    """Formula label of a species; network.charge_overrides {ID: charge text} replaces the
    dictionary charge, e.g. {I7: 'x-'} gives C^(x-) for a carbon whose charge is not defined."""
    tex = reg.tex(k)
    ov = (charge_overrides or {}).get(reg.id(k))
    if ov is None:
        return tex
    base = re.sub(r"\$\^\{[^}]*\}\$$", "", tex)
    ov = str(ov).replace("-", "\u2212") if str(ov) not in ("", "0") else ""
    return base + (f"$^{{{ov}}}$" if ov else "")
