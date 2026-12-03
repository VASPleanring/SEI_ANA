"""Charge and depiction of every species, stored in species_ids_lock.csv (v6.26).

Columns of the lock (besides key, id, old_id, formula, status):
  charge   charge written after the formula in every figure and table: an integer ('-1', '2-', '0') or a text such as
           'x-' (negative, value not defined). Empty = filled on the next run with the default below.
  display  'structure' (2D drawing in the reaction networks) or 'formula' (formula only). Empty = default below.
Priority: network.charge_overrides / text_only_ids of the YAML  >  the lock  >  species dictionary.
Edit the lock by hand to change a label; the edits are kept in every later run.

Defaults written into empty cells:
  charge   precursors EC 0, FSI- -1, PF6- -1; table INORGANIC_CHARGE for the small inorganic ions and gases;
           every other species: the formal charge of the bonding inferred from its mined graph (depict.infer_bonding:
           free valences of O / N / S become negative charges), '0' when none; 'x-' for a hydrogen-free inorganic
           fragment that is not in the table (charge not defined by the trajectory)
  display  'formula' for inorganic species, gases and every hydrogen-free species with at most 5 heavy atoms
           (C3O, C3O2, CNO, COP, SCO ...); 'structure' otherwise
"""
from __future__ import annotations

import re
from collections import Counter

INORGANIC_CHARGE = {
    "F": "-1", "O": "2-", "S": "2-", "N": "3-", "P": "3-", "CO3": "2-", "C2": "2-", "CN": "-1",
    "CO": "0", "CO2": "0", "C2H4": "0", "H2": "0", "PF5": "0", "PF3": "0", "SO2": "0", "FO2S": "-1",
    "PF6": "-1", "F2NO4S2": "-1", "C3H4O3": "0",
}
PRECURSOR_CHARGE = {"P1": "0", "P2": "-1", "P3": "-1"}


def _counts(formula):
    c = Counter()
    for e, n in re.findall(r"([A-Z][a-z]?)(\d*)", str(formula).split("#")[0]):
        c[e] += int(n) if n else 1
    return c


def default_display(formula, cls):
    c = _counts(formula)
    heavy = sum(v for k, v in c.items() if k != "H")
    if cls in ("inorganic", "gas"):
        return "formula"
    if "H" not in c and heavy <= 5 and cls != "precursor":
        return "formula"
    return "structure"


def default_charge(reg, k, old_id=""):
    if old_id in PRECURSOR_CHARGE:
        return PRECURSOR_CHARGE[old_id]
    s = reg.sp.get(k, {})
    f = s.get("formula") or ""
    c = _counts(f)
    for name, q in INORGANIC_CHARGE.items():
        if _counts(name) == c:
            return q
    if "H" not in c and "C" not in c:
        return "x-"
    try:
        from .plots.depict import infer_bonding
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
        _o, q, rad = infer_bonding([elems[a] for a in heavy], sorted(bonds), dict(hc), None)
        z = int(sum(q))
        if z == 0:
            return "x-" if any(rad) and "H" not in c else "0"
        return f"{abs(z)}{'-' if z < 0 else '+'}" if abs(z) > 1 else ("-1" if z < 0 else "+1")
    except Exception:
        return ""


def normalize_charge(q):
    """'2-' / '-2' / '-' -> '-2', '-1'; '+1'; '0' / '' -> ''; texts such as 'x-' stay."""
    q = str(q or "").strip()
    if q in ("", "0", "nan", "None", "+0", "-0"):
        return ""
    m = re.fullmatch(r"([+-]?)(\d*)([+-]?)", q)
    if m and (m.group(2) or m.group(1) or m.group(3)):
        sign = m.group(1) or m.group(3) or "+"
        n = int(m.group(2) or 1)
        return "" if n == 0 else (f"-{n}" if sign == "-" else f"+{n}")
    return q


def charge_text(q):
    """'-1' -> '-', '2-' -> '2-', 'x-' -> 'x-', '0' / '' -> ''."""
    q = str(q or "").strip()
    if q in ("", "0", "nan", "None"):
        return ""
    try:
        z = int(float(q))
        return "" if z == 0 else (("" if abs(z) == 1 else str(abs(z))) + ("-" if z < 0 else "+"))
    except ValueError:
        return q
