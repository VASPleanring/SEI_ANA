"""Global species registry.

* ID <-> structure consistency: every ID points to exactly one graph key; the
  2D depiction, connectivity SMILES and formula are all generated from that
  graph. No external template tables are used.
* ID stability: if <output>/species_registry.csv exists, its key->ID map is
  re-used; new species get the next free number. A user file 'id_overrides'
  (csv: key,id) has top priority.
* Depictions show connectivity only (all bonds drawn single, no charges):
  bond orders and formal charges are not observables of an MLFF trajectory.
"""
from __future__ import annotations

import csv
import io
import os
import re
from collections import Counter, defaultdict

import numpy as np

from .graph import PRECURSOR_KEYS, ring_count

PRECURSOR_ID = {"EC": "P1", "FSI": "P2", "PF6": "P3"}
PREFIX = {"gas": "G", "inorganic": "I", "organic": "O", "precursor": "P"}

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D
    RDLogger.DisableLog("rdApp.*")
    HAS_RDKIT = True
except Exception:
    HAS_RDKIT = False


def _mol(elems, edges):
    heavy = [k for k, e in enumerate(elems) if e != "H"] or list(range(len(elems)))
    hs = set(heavy)
    idx = {a: i for i, a in enumerate(heavy)}
    rw = Chem.RWMol()
    for a in heavy:
        at = Chem.Atom(elems[a])
        at.SetNoImplicit(True)
        rw.AddAtom(at)
    hcount = Counter()
    for a, b in edges:
        if a in hs and b in hs:
            rw.AddBond(idx[a], idx[b], Chem.BondType.SINGLE)
        elif a in hs:
            hcount[a] += 1
        elif b in hs:
            hcount[b] += 1
    for a, n in hcount.items():
        rw.GetAtomWithIdx(idx[a]).SetNumExplicitHs(n)
    m = rw.GetMol()
    m.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(m)
    rdDepictor.Compute2DCoords(m)
    return m


def _rdkit_image(elems, edges, px):
    import matplotlib.image as mpimg
    m = _mol(elems, edges)
    d = rdMolDraw2D.MolDraw2DCairo(px, px)
    o = d.drawOptions()
    o.useBWAtomPalette()
    o.bondLineWidth = 2
    o.padding = 0.12
    o.prepareMolsBeforeDrawing = False
    o.maxFontSize = max(12, px // 12)
    if m.GetNumAtoms() <= 2:
        o.fixedBondLength = px / 5.0
    try:
        o.setBackgroundColour((1, 1, 1, 0))
    except Exception:
        pass
    mm = rdMolDraw2D.PrepareMolForDrawing(m, kekulize=False, addChiralHs=False, wedgeBonds=False)
    d.DrawMolecule(mm)
    d.FinishDrawing()
    return mpimg.imread(io.BytesIO(d.GetDrawingText()), format="png")


def _fallback_image(elems, edges, coords, px):
    """Projection of the REAL representative geometry on its principal plane."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    heavy = [k for k, e in enumerate(elems) if e != "H"] or list(range(len(elems)))
    P = np.asarray(coords)[heavy]
    P = P - P.mean(0)
    if len(P) >= 2:
        _, _, vt = np.linalg.svd(P, full_matrices=False)
        xy = P @ vt[:2].T
    else:
        xy = np.zeros((1, 2))
    loc = {a: i for i, a in enumerate(heavy)}
    hc = Counter()
    fig = Figure(figsize=(px / 100, px / 100), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_aspect("equal")
    for a, b in edges:
        if a in loc and b in loc:
            ax.plot(*xy[[loc[a], loc[b]]].T, color="k", lw=1.6, zorder=1)
        elif a in loc:
            hc[a] += 1
        elif b in loc:
            hc[b] += 1
    for a, i in loc.items():
        lab = elems[a] + (("H" + (str(hc[a]) if hc[a] > 1 else "")) if hc[a] else "")
        ax.text(*xy[i], lab, ha="center", va="center", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"), zorder=2)
    span = max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1]), 1.5) / 2 + 0.9
    c = xy.mean(0)
    ax.set_xlim(c[0] - span, c[0] + span)
    ax.set_ylim(c[1] - span, c[1] + span)
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba()).copy()


def display_formula(f: str) -> str:
    """Hill formula, but P-containing carbon-free species written P-first (PF6, PF5 ...)."""
    if "C" in re.findall(r"[A-Z][a-z]?", f) or not f.startswith("F") or "P" not in f:
        return f
    m = re.search(r"P(\d*)", f)
    return m.group(0) + f.replace(m.group(0), "", 1)


def formula_tex(f: str) -> str:
    return re.sub(r"(\d+)", r"$_{\1}$", display_formula(f))


class Registry:
    def __init__(self, results, cfg):
        self.cfg = cfg
        self.sp, self.stats = {}, defaultdict(lambda: {"peak": 0, "final": 0, "cases": set(),
                                                         "groups": set(), "first_t": np.inf})
        for r in results:
            for k, info in r["species"].items():
                self.sp.setdefault(k, info)
                ft = info.get("first_t")
                if ft is not None:
                    self.stats[k]["first_t"] = min(self.stats[k]["first_t"], ft)
            M, keys = r["counts"], r["count_keys"]
            if M.size == 0:
                continue
            peak, fin = M.max(0), M[-1]
            for i, k in enumerate(keys):
                s = self.stats[k]
                s["peak"] += int(peak[i])
                s["final"] += int(fin[i])
                if peak[i] > 0:
                    s["cases"].add(r["name"])
                    s["groups"].add(r["group"])
        self.ids = self._assign()
        self.key_of = {v: k for k, v in self.ids.items()}
        self._img = {}
        self.dict_rows, self.dict_alias, self.show_charge = {}, {}, False
        self.match = {}
        # one ID system for every table and figure: the user's species dictionary (if given)
        from .species_dictionary import apply_dictionary
        rep = apply_dictionary(self, cfg, cfg.get("output_dir"))
        if rep:
            self.match = {r["species_key"]: r["status"] for r in rep["rows"]}

    def _assign(self):
        out = os.path.join(self.cfg["output_dir"], "species_registry.csv")
        fixed = {}
        for p in (out, self.cfg.get("id_overrides") or ""):
            if p and os.path.isfile(p):
                with open(p, newline="", encoding="utf-8") as fh:
                    for row in csv.DictReader(fh):
                        # v6.25: the dictionary ID (old_id) - never the renumbered 'ID-...' of an earlier run, whose
                        # first letter would make every species 'inorganic'
                        sid = (row.get("old_id") or row.get("id") or "").strip()
                        if row.get("key") in self.sp and re.match(r"^[PROIG]\d+$", sid):
                            fixed[row["key"]] = sid
        ids = {}
        for k in self.sp:
            if k in PRECURSOR_KEYS:
                ids[k] = PRECURSOR_ID.get(PRECURSOR_KEYS[k], "P" + PRECURSOR_KEYS[k])
        for k, v in fixed.items():
            ids[k] = v
        used = set(ids.values())
        for cls, pre in (("gas", "G"), ("inorganic", "I"), ("organic", "O")):
            ks = [k for k, v in self.sp.items() if v["cls"] == cls and k not in ids]
            ks.sort(key=lambda k: (-self.stats[k]["peak"], self.sp[k]["formula"], k))
            n = 0
            for k in ks:
                n += 1
                while f"{pre}{n}" in used:
                    n += 1
                ids[k] = f"{pre}{n}"
                used.add(ids[k])
        return ids

    # ------------------------------------------------------------ accessors
    def id(self, k):
        return self.ids.get(k, "?")

    def gcls(self, k):
        """Class from the covalent graph (precursor / organic / inorganic / gas)."""
        return self.sp[k]["cls"]

    def cls(self, k):
        """Figure class from the ID prefix, identical in every figure:
        precursor (P) / intermediate (R) / organic (O) / inorganic (I) / gas (G)."""
        from .species_dictionary import ROLE_CLASS
        sid = str((getattr(self, "old_ids", None) or self.ids).get(k, "?"))  # v6.14: class from the dictionary ID
        if not re.match(r"^[PROIG]\d+$", sid):          # v6.25: a renumbered ID ('ID-004') carries no class
            return self.sp[k]["cls"]
        return ROLE_CLASS.get(sid[:1], self.sp[k]["cls"])

    def row(self, k):
        return self.dict_rows.get(self.id(k))

    def formula(self, k):
        fo = ((self.cfg.get("network") or {}).get("formula_overrides") or {}).get(self.id(k))
        if fo:                                           # v6.14: network.formula_overrides {ID: formula}
            return str(fo)
        r = self.row(k)
        if r and r.get("Chemical_Formula"):
            return r["Chemical_Formula"]
        return display_formula(self.sp[k]["formula"])

    def charge(self, k):
        ov = ((self.cfg.get("network") or {}).get("charge_overrides") or {}).get(self.id(k))
        if ov is not None:                               # v6.25: network.charge_overrides in every table too
            return str(ov)
        lq = (getattr(self, "lock_charge", None) or {}).get(k)
        if lq not in (None, ""):                         # v6.26: charge column of species_ids_lock.csv
            from .species_labels import normalize_charge
            return normalize_charge(lq)
        r = self.row(k)
        return (r.get("Assigned_Charge") or "") if (r and self.show_charge) else ""

    def display(self, k):
        """'structure' | 'formula' | '' from species_ids_lock.csv (v6.26)."""
        return (getattr(self, "lock_display", None) or {}).get(k, "")

    def tex(self, k):
        """Formula with charge; network.charge_overrides {ID: 'x-'} replaces the charge in every figure."""
        from .species_dictionary import charge_tex
        ov = ((self.cfg.get("network") or {}).get("charge_overrides") or {}).get(self.id(k))
        if ov is not None:
            ov = str(ov).replace("-", "\u2212")
            return formula_tex(self.formula(k)) + (f"$^{{{ov}}}$" if ov not in ("", "0") else "")
        q = charge_tex(self.charge(k))
        return formula_tex(self.formula(k)) + (f"$^{{{q}}}$" if q else "")

    def smiles(self, k):
        if not HAS_RDKIT:
            return ""
        try:
            return Chem.MolToSmiles(_mol(self.sp[k]["elems"], self.sp[k]["edges"]))
        except Exception:
            return ""

    def image(self, k, px=260):
        if (k, px) not in self._img:
            s = self.sp[k]
            img = None
            if HAS_RDKIT:
                try:
                    img = _rdkit_image(s["elems"], s["edges"], px)
                except Exception:
                    img = None
            if img is None:
                img = _fallback_image(s["elems"], s["edges"], s["coords"], px)
            self._img[(k, px)] = img
        return self._img[(k, px)]

    def export(self, path):
        rows = []
        for k, sid in self.ids.items():
            s, st = self.sp[k], self.stats[k]
            r = self.row(k) or {}
            rows.append({"id": sid, "old_id": (getattr(self, "old_ids", None) or {}).get(k, sid),
                         "dictionary_id": (getattr(self, "dict_ids", None) or {}).get(k, ""), "key": k,
                         "formula": self.formula(k), "class": self.cls(k),
                         "graph_class": s["cls"], "charge": self.charge(k),
                         "dict_species_key": r.get("Species_Key", ""),
                         "match_status": self.match.get(k, "no_dictionary"),
                         "n_atoms": s["n_atoms"], "rings": ring_count(s["n_atoms"], s["edges"]),
                         "connectivity_smiles": self.smiles(k),
                         "n_cases": len(st["cases"]), "groups": ";".join(sorted(st["groups"])),
                         "peak_count_sum": st["peak"], "final_count_sum": st["final"],
                         "first_seen_ps": "" if not np.isfinite(st["first_t"]) else round(st["first_t"], 2)})
        order = {"P": 0, "R": 1, "O": 2, "I": 3, "G": 4}
        rows.sort(key=lambda r: (order.get(r["id"][:1], 9), int(re.sub(r"\D", "", r["id"]) or 0)))
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["id"])
            w.writeheader()
            w.writerows(rows)
