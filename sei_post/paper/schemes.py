"""Reaction schemes with 2D structures (Fig 5a and the SI CO-evolution figure), drawn with matplotlib only (no RDKit).
Every scheme: the reactant on the left, one arrow per reaction path with the reaction type written on the arrow (path
colour); the first products of Fig 5a are given by formula, charge and ID. Charges are shown only for textbook species (glycolate,
carbonate, F-, O2-); fragments of an MLFF trajectory carry no charge information.
"""
from __future__ import annotations

import re

import numpy as np

from .analysis import PATH_ACYL, PATH_ALKYL

COL = {PATH_ACYL: "#C23B2B", PATH_ALKYL: "#2B4C9B"}
# categories of the CO evolution (co_evolution.py); one colour each, shared by all CO panels
CO_CAT = ["CO", "CxOy (C\u2013C coupled)", "C (carbide)", "O2- (Li2O)", "CO2 / CO3 (re-oxidised)",
          "organic (C\u2013H)", "anion-derived (F/S/N/P)", "other"]
CO_FINAL = ["CO gas (released)", "CO (in the SEI)"] + CO_CAT[1:]
CO_COL = {"CO": "#E5A33A", "CO gas (released)": "#F2C14E", "CO (in the SEI)": "#C98A1B",
          "CxOy (C\u2013C coupled)": "#7E6148", "C (carbide)": "#333333", "O2- (Li2O)": "#A23B72", "CO2 / CO3 (re-oxidised)": "#3C5488",
          "organic (C\u2013H)": "#D08A3C", "anion-derived (F/S/N/P)": "#00A087", "other": "#BDBDBD"}


def _M(atoms, bonds, name="", charge=""):
    return {"atoms": atoms, "bonds": bonds, "name": name, "charge": charge}


# atoms: (label, x, y) ('' = skeletal carbon); bonds: (i, j, order[, tag])
MOL = {
    "EC": _M([("", 0, 0.5), ("O", 0, 1.45), ("O", -0.8, -0.05), ("O", 0.8, -0.05), ("", -0.5, -0.95), ("", 0.5, -0.95)],
             [(0, 1, 2), (0, 2, 1), (0, 3, 1, "acyl"), (2, 4, 1, "alkyl"), (3, 5, 1), (4, 5, 1)], "EC"),
    "glycolate": _M([("$^{-}$O", -1.3, 0.3), ("", -0.45, -0.2), ("", 0.45, 0.3), ("O$^{-}$", 1.3, -0.2)],
                    [(0, 1, 1), (1, 2, 1), (2, 3, 1)], "glycolate (OCH$_2$CH$_2$O)"),
    "CO": _M([("C", -0.45, 0), ("O", 0.45, 0)], [(0, 1, 3, "CO")], "CO"),
    "COg": _M([("C", -0.45, 0), ("O", 0.45, 0)], [(0, 1, 3)], "CO (g), released"),
    "C2H4": _M([("H$_2$C", -0.6, 0), ("CH$_2$", 0.6, 0)], [(0, 1, 2)], "C$_2$H$_4$"),
    "CO3": _M([("", 0, 0), ("O", 0, 0.95), ("O$^{-}$", -0.85, -0.5), ("O$^{-}$", 0.85, -0.5)],
              [(0, 1, 2), (0, 2, 1), (0, 3, 1)], "CO$_3^{2-}$ / ROCO$_2^{-}$"),
    "CO2": _M([("O", -0.9, 0), ("C", 0, 0), ("O", 0.9, 0)], [(0, 1, 2), (1, 2, 2)], "CO$_2$"),
    "C2O2": _M([("O", -1.35, 0), ("C", -0.45, 0), ("C", 0.45, 0), ("O", 1.35, 0)], [(0, 1, 2), (1, 2, 1), (2, 3, 2)],
               "C$_x$O$_y$ (OCCO, C$_3$O$_2$ ...)"),
    "ketone": _M([("R", -0.9, -0.4), ("", 0, 0.1), ("O", 0, 1.05), ("R\u2032", 0.9, -0.4)],
                 [(0, 1, 1), (1, 2, 2), (1, 3, 1)], "C=O in organics"),
    "SO2F": _M([("S", 0, 0), ("O", 0, 1.0), ("F", -1.0, 0), ("C", 1.0, 0)], [(0, 1, 2), (0, 2, 1), (0, 3, 1)],
               "C bound to S/N/P/F"),
    "F-": _M([("F$^{-}$", 0, 0)], [], "\u2192 LiF"),
    # v6.27: first (primary) products of the two ring openings - ring-opened EC radical anions
    # v6.27: formulas with the charges used in the paper (C is C^x- in the simulation)
    "CO_gf": _M([("CO", 0, 0)], [], "released (gas)"),
    "Cx_f": _M([("C$^{x-}$", 0, 0)], [], "carbide (Li$_2$C$_2$)"),
    "O2_f": _M([("O$^{2-}$", 0, 0)], [], "\u2192 Li$_2$O"),
    "CxOy_f": _M([("C$_x$O$_y^{x-}$", 0, 0)], [], "C$_2$O$_2^{x-}$, C$_2$O$^{x-}$, C$_3$O ..."),
    "CO2_f": _M([("CO$_2$", 0, 0)], [], ""),
    "CO3_fn": _M([("CO$_3^{2-}$", 0, 0)], [], ""),
    "org_f": _M([("R\u2013C(=O)\u2013R\u2032", 0, 0)], [], "C=O in organics"),
    "O2-": _M([("O$^{2-}$", 0, 0)], [], "\u2192 Li$_2$O"),
    "C": _M([("C", 0, 0)], [], "\u2192 carbide C / Li$_2$C$_2$"),
    "CO_f": _M([("CO", 0, 0)], [], ""),
}


def _size(m):
    xy = np.array([[a[1], a[2]] for a in m["atoms"]], float)
    return np.ptp(xy[:, 0]), np.ptp(xy[:, 1])


def _plain(t):
    import re
    return re.sub(r"[$^_{}\\]", "", t or "")


def draw_mol(ax, m, cx, cy, s, fs=6.2, hl=None, name=True, zorder=3):
    """Draw molecule m centred at (cx, cy) (data units = inches); bond length s; hl = {bond tag: colour}."""
    hl = hl or {}
    xy = np.array([[a[1], a[2]] for a in m["atoms"]], float)
    c0 = (xy.min(0) + xy.max(0)) / 2
    P = (xy - c0) * s + np.array([cx, cy])
    lab = [a[0] for a in m["atoms"]]
    cw = 0.55 * fs / 72
    for b in m["bonds"]:
        i, j, order = b[0], b[1], b[2]
        tag = b[3] if len(b) > 3 else None
        col = hl.get(tag, "#222222")
        lw = (2.0 if order == 1 else 1.3) if tag in hl else 0.8
        p, q = P[i].copy(), P[j].copy()
        v = q - p
        L = np.hypot(*v) or 1e-9
        u = v / L
        ri = (0.5 * cw * max(len(_plain(lab[i])), 1) + 0.012) if lab[i] else 0.0
        rj = (0.5 * cw * max(len(_plain(lab[j])), 1) + 0.012) if lab[j] else 0.0
        ri, rj = min(ri, 0.45 * L), min(rj, 0.45 * L)
        p, q = p + u * ri, q - u * rj
        nrm = np.array([-u[1], u[0]]) * 0.022
        offs = [0] if order == 1 else ([-1, 1] if order == 2 else [-1.7, 0, 1.7])
        for o in offs:
            ax.plot([p[0] + o * nrm[0], q[0] + o * nrm[0]], [p[1] + o * nrm[1], q[1] + o * nrm[1]], color=col, lw=lw,
                    solid_capstyle="butt", zorder=zorder)
    for (x, y), l in zip(P, lab):
        if l:
            ax.text(x, y, l, ha="center", va="center", fontsize=fs, color="#111111", zorder=zorder + 1)
    w, h = mol_wh(m, s, fs, name=False)
    if m.get("charge"):
        ax.text(cx + w / 2 + 0.01, cy + h / 2, m["charge"], fontsize=fs, ha="left", va="top", zorder=zorder + 1)
    if name and m.get("name"):
        ax.text(cx, cy - h / 2 - 0.03, m["name"], ha="center", va="top", fontsize=fs - 1.0, color="#555555")


def mol_wh(m, s, fs, name=True):
    """(width, height) in inches of the structure (+ its name below)."""
    w, h = _size(m)
    cw = 0.55 * fs / 72
    lab = max((len(_plain(a[0])) for a in m["atoms"]), default=1)
    w, h = w * s + cw * lab + 0.03, h * s + 1.4 * fs / 72
    if name and m.get("name"):
        w = max(w, 0.55 * (fs - 1) / 72 * len(_plain(m["name"])) + 0.04)
        h += 1.3 * (fs - 1) / 72
    return w, h


def _rows_layout(ax, rows, fs, bond_in):
    """rows: [(reactant key or None, arrow text, colour, [product keys], hl)]; None = same reactant as the row above
    (drawn once, joined to its rows by a branch). Units: inches, xlim/ylim = axes size."""
    fig = ax.figure
    bb = ax.get_position()
    W, H = bb.width * fig.get_figwidth(), bb.height * fig.get_figheight()
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    cw = 0.55 * fs / 72
    for s in np.linspace(bond_in, 0.45 * bond_in, 12):
        rw = max(mol_wh(MOL[r[0]], s, fs)[0] for r in rows if r[0])
        aw = max(max(len(x) for x in r[1].split("\n")) * cw * 0.92 for r in rows) + 0.12
        pw = max(sum(mol_wh(MOL[p], s, fs)[0] for p in r[3]) + 0.16 * (len(r[3]) - 1) for r in rows)
        need = rw + 0.12 + aw + 0.08 + pw
        rh = [max([mol_wh(MOL[p], s, fs)[1] for p in r[3]] + ([mol_wh(MOL[r[0]], s, fs)[1]] if r[0] else [0.2])) for r in rows]
        if need <= W and sum(rh) + 0.08 * (len(rows) - 1) <= H:
            break
    gap = max((H - sum(rh)) / max(len(rows), 1), 0.04)
    ys, y = [], H - gap / 2
    for h in rh:
        ys.append(y - h / 2)
        y -= h + gap
    x0 = max(0.02, (W - need) / 2)
    blocks, cur = [], None
    for k, r in enumerate(rows):
        if r[0]:
            cur = [k]
            blocks.append(cur)
        else:
            cur.append(k)
    for blk in blocks:
        r0 = rows[blk[0]]
        yc = float(np.mean([ys[k] for k in blk]))
        mw, mh = mol_wh(MOL[r0[0]], s, fs)
        draw_mol(ax, MOL[r0[0]], x0 + rw / 2, yc + 0.5 * (1.3 * (fs - 1) / 72), s, fs, r0[4])
        xb = x0 + rw / 2 + mw / 2 + 0.04
        xa = x0 + rw + 0.12
        if len(blk) > 1:
            ax.plot([xb, xa - 0.04], [yc, yc], color="#777777", lw=0.8)
            ax.plot([xa - 0.04] * 2, [min(ys[k] for k in blk), max(ys[k] for k in blk)], color="#777777", lw=0.8)
        for k in blk:
            _t, txt, col, prods, _hl = rows[k]
            y = ys[k]
            start = xa - 0.04 if len(blk) > 1 else xb
            ax.annotate("", xy=(xa + aw, y), xytext=(start, y),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2, shrinkA=0, shrinkB=0, mutation_scale=7))
            ax.text(xa + aw / 2, y + 0.025, txt, ha="center", va="bottom", fontsize=fs - 0.5, color=col,
                    fontweight="bold", linespacing=1.0)
            x = xa + aw + 0.08
            for j, p in enumerate(prods):
                pw_, ph_ = mol_wh(MOL[p], s, fs)
                draw_mol(ax, MOL[p], x + pw_ / 2, y + 0.5 * (1.3 * (fs - 1) / 72), s, fs)
                x += pw_
                if j < len(prods) - 1:
                    ax.text(x + 0.08, y + 0.5 * (1.3 * (fs - 1) / 72), "+", ha="center", va="center", fontsize=fs + 1)
                    x += 0.16


def _with_id(key, sid, alias=None):
    """Copy of MOL[key] whose name carries the species ID of this run (registered as MOL[alias])."""
    m = dict(MOL[key])
    if sid:
        m["name"] = (m.get("name") + "\n" if m.get("name") else "") + str(sid)
    MOL[alias or key + "#id"] = m
    return alias or key + "#id"


def _formula_tex(formula):
    """'C3H4O3' -> C$_{3}$H$_{4}$O$_{3}$ (mathtext)."""
    return "".join(el + (f"$_{{{n}}}$" if n and n != "1" else "") for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula))


def _charge_tex(q):
    """Charge of species_ids_lock.csv ('x-', '-', '2-', '2+', '') as superscript mathtext; '' when neutral."""
    from ..species_labels import charge_text, normalize_charge
    t = charge_text(normalize_charge(q))
    return f"$^{{{t.replace('-', chr(0x2212))}}}$" if t else ""


def formula_product(formula, charge, sid):
    """A product drawn by formula, charge and ID only (no structure): the open-chain first products of Fig 5a."""
    key = f"prod:{sid or formula}"
    MOL[key] = {"atoms": [(_formula_tex(formula), 0, 0)], "bonds": [], "name": str(sid or ""),
                "charge": _charge_tex(charge)}
    return key


# ---- v6.30: the first products of the two ring openings as 2D structures.
# Both are closed-shell, neutral C3H4O3 isomers (species_ids_lock.csv: C3H4O3, charge 0) that keep the bond pattern of
# the opening and saturate every valence; the open-shell (radical) precursors are not drawn. Coordinates in bond lengths.
#   acyl C-O cleavage  -> 2-formyloxyacetaldehyde   O=CH-CH2-O-CH=O
#   alkyl O-C cleavage -> ethenyl hydrogen carbonate CH2=CH-O-C(=O)-OH
FIRST_ACYL = [("O", -1.30, 0.75), ("HC", -0.65, 0.00), ("H$_2$C", 0.00, 0.75), ("O", 0.65, 0.00),
              ("HC", 1.30, 0.75), ("O", 1.30, 1.75)]
FIRST_ACYL_B = [(0, 1, 2), (1, 2, 1), (2, 3, 1), (3, 4, 1), (4, 5, 2)]
FIRST_ALKYL = [("H$_2$C", -1.30, 0.00), ("HC", -0.65, 0.75), ("O", 0.00, 0.00), ("C", 0.65, 0.75),
               ("O", 0.65, 1.75), ("HO", 1.30, 0.00)]
FIRST_ALKYL_B = [(0, 1, 2), (1, 2, 1), (2, 3, 1), (3, 4, 2), (3, 5, 1)]
VALENCE = {"C": 4, "O": 2, "N": 3, "S": 2}


def _label_parts(lab):
    """Element and number of H of an atom label: 'H$_2$C' -> ('C', 2), 'HO' -> ('O', 1), 'O' -> ('O', 0)."""
    plain = re.sub(r"\$[^$]*\$", lambda m: re.sub(r"[$_{}^]", "", m.group(0)), lab)
    m = re.fullmatch(r"H(\d*)([A-Z][a-z]?)", plain)
    return (m.group(2), int(m.group(1) or 1)) if m else (plain, 0)


def check_structure(atoms, bonds):
    """Valence check of a drawn product: every heavy atom must reach its valence from its bonds and H labels.
    Returns (formula in Hill order, list of problems); an empty list means a closed-shell, reasonable structure."""
    bo = [0] * len(atoms)
    for b in bonds:
        bo[b[0]] += b[2]
        bo[b[1]] += b[2]
    problems, counts, nH = [], {}, 0
    for k, (lab, _x, _y) in enumerate(atoms):
        el, h = _label_parts(lab)
        counts[el] = counts.get(el, 0) + 1
        nH += h
        if el not in VALENCE:
            problems.append(f"atom {k} {lab}: element {el} not checked")
        elif bo[k] + h != VALENCE[el]:
            problems.append(f"atom {k} {lab}: valence {bo[k] + h} instead of {VALENCE[el]}")
    parts = []
    if "C" in counts:
        parts.append("C" + (str(counts["C"]) if counts["C"] > 1 else ""))
    if nH:
        parts.append("H" + (str(nH) if nH > 1 else ""))
    for el in sorted(e for e in counts if e != "C"):
        parts.append(el + (str(counts[el]) if counts[el] > 1 else ""))
    return "".join(parts), problems


def struct_product(key, atoms, bonds, sid, formula):
    """A closed-shell product drawn as a 2D structure; the ID and the formula are written under it."""
    name = _formula_tex(formula)
    MOL[key] = {"atoms": [tuple(a) for a in atoms], "bonds": [tuple(b) for b in bonds],
                "name": (f"{sid}\n{name}" if sid else name), "charge": ""}
    return key


def scheme_ec(ax, fs=6.2, prods=None):
    """EC -> the two first products of the ring openings (what Fig 5 b-e count). prods = {'EC', 'acyl', 'alkyl'}:
    {'id', 'formula', 'charge'} from species_ids_lock.csv (via species_registry.csv). The first products are drawn as
    2D structures (v6.30) when their formula is C3H4O3, they are neutral and the structure passes the valence check;
    otherwise they are drawn by formula only."""
    from ..species_labels import normalize_charge
    prods = prods or {}
    hl = {"acyl": COL[PATH_ACYL], "alkyl": COL[PATH_ALKYL]}

    def pr(role, key, atoms, bonds):
        d = prods.get(role) or {}
        formula = str(d.get("formula") or "C3H4O3")
        if formula == "C3H4O3" and normalize_charge(d.get("charge", "")) == "" and not check_structure(atoms, bonds)[1]:
            return struct_product(key, atoms, bonds, d.get("id", ""), formula)
        return formula_product(formula, d.get("charge", ""), d.get("id", ""))
    ec = _with_id("EC", (prods.get("EC") or {}).get("id"))
    _rows_layout(ax, [(ec, "acyl C\u2013O cleavage", COL[PATH_ACYL],
                       [pr("acyl", "prod2d:acyl", FIRST_ACYL, FIRST_ACYL_B)], hl),
                      (None, "alkyl O\u2013C cleavage", COL[PATH_ALKYL],
                       [pr("alkyl", "prod2d:alkyl", FIRST_ALKYL, FIRST_ALKYL_B)], hl)], fs, 0.30)


def scheme_co(ax, fs=6.0):
    """Fates of CO formed from the EC carbonyl (SI CO-evolution figure); formulas with their charges."""
    rows = [("CO_f", "stays CO, leaves the SEI", CO_COL["CO gas (released)"], ["CO_gf"], {}),
            (None, "deoxygenation (near metallic Li)", CO_COL["C (carbide)"], ["Cx_f", "O2_f"], {}),
            (None, "C\u2013C coupling", CO_COL["CxOy (C\u2013C coupled)"], ["CxOy_f"], {}),
            (None, "re-oxidation", CO_COL["CO2 / CO3 (re-oxidised)"], ["CO2_f", "CO3_fn"], {}),
            (None, "insertion into organics", CO_COL["organic (C\u2013H)"], ["org_f"], {})]
    _rows_layout(ax, rows, fs, 0.32)
