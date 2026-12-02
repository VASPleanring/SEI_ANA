"""Evolution of the CO formed from the EC carbonyl (SI, v6.23): what the carbonyl C becomes after CO formation and
what its final product is.

Method (per trajectory, from the atom-level pass, no extra trajectory read):
  1. the complete covalent bond set of every moment is rebuilt backwards from the last frame (all bonds, track.py
     final['keys']) by undoing the recorded bond changes in reverse order; changes are recorded for every bond with
     at least one atom of a precursor molecule, i.e. practically every bond of the cell (the exception: bonds between
     atoms of fragments already present in the first frame that are not EC / FSI- / PF6-, e.g. in an aged SEI;
     states that touch such atoms are flagged 'approx');
  2. for every EC whose carbonyl C formed CO (analysis.ec_events: t_CO) the fragment that holds that C is followed
     from t_CO to the end: after every bond change touching it, its formula is recorded;
  3. states shorter than persist_ps are dropped (bond flicker), consecutive equal states merged;
  4. every state gets a category: CO | CxOy (C-C coupled, only C and O, >= 2 C) | C (carbide, only C) |
     CO2 / CO3 (re-oxidised: one C, >= 2 O) | organic (contains H) | anion-derived (contains F, S, N or P) | other;
     the final CO is split by its final height: 'CO gas (released)' above the SEI, 'CO (in the SEI)' inside;
  5. the pathway of a CO = its sequence of categories;
  6. final attribution of BOTH atoms of the CO: the C and the O are followed separately to the last frame (a
     deoxygenation C + O gives one carbide C and one O2-, both counted); single O = O2- (Li2O).
Tables (source_data/paper/): pC_co_states.csv, pC_co_paths.csv, pC_pathways.csv, pC_flow.csv, pC_final.csv,
pC_atoms.csv. Li is not part of covalent fragments: Li-bound CO counts as CO; times are given on the MD + kMC
clock.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from .chem import hill
from .clock import clock_info
from .schemes import CO_FINAL
from .tables import _w
from .zones import zone_of


def co_category(elems):
    c = Counter(elems)
    els = set(c)
    if c == Counter({"C": 1, "O": 1}):
        return "CO"
    if els == {"C"}:
        return "C (carbide)"
    if c == Counter({"O": 1}):
        return "O2- (Li2O)"
    if els <= {"C", "O"}:
        return "CO2 / CO3 (re-oxidised)" if c["C"] == 1 else "CxOy (C\u2013C coupled)"
    if "H" in els:
        return "organic (C\u2013H)"
    if els & {"F", "S", "N", "P"}:
        return "anion-derived (F/S/N/P)"
    return "other"


def _component(adj, a):
    seen, st = {a}, [a]
    while st:
        u = st.pop()
        for v in adj.get(u, ()):
            if v not in seen:
                seen.add(v)
                st.append(v)
    return seen


def follow_co(P, ec_rows, persist):
    """{mol: [(t, formula, category, approx)]} for every EC with CO formation."""
    N, sym = P["N"], np.asarray(P["symbols"])
    tracked = [(int(x["mol"]), int(x["Cc"]), float(x["t_CO"])) for x in ec_rows
               if x.get("t_CO") is not None and np.isfinite(float(x["t_CO"]))]
    if not tracked:
        return {}
    ch = P["changes"]
    order = np.argsort(ch["t"], kind="stable")
    S = set(int(k) for k in np.asarray(P["final"]["keys"]).tolist())
    for i in order[::-1]:                                   # undo -> bond set of the first frame
        k = int(ch["key"][i])
        if ch["sign"][i] > 0:
            S.discard(k)
        else:
            S.add(k)
    adj = defaultdict(set)
    for k in S:
        a, b = k // N, k % N
        adj[a].add(b)
        adj[b].add(a)
    watched = np.zeros(N, bool)
    for m in P["molecules"]:
        watched[m["atoms"]] = True
    times = ch["t"][order]
    out = {m: [] for m, _c, _t in tracked}
    o_atom = {}

    def record(t):
        for m, cc, tco in tracked:
            if t < tco - 1e-6:
                continue
            comp = _component(adj, cc)
            if m not in o_atom and len(comp) == 2:
                o_atom[m] = next(a for a in comp if a != cc)
            el = [str(sym[a]) for a in comp]
            f = hill(el)
            seq = out[m]
            if not seq or seq[-1][1] != f:
                seq.append((float(max(t, tco)), f, co_category(el), bool((~watched[list(comp)]).any())))
    i = 0
    n = len(order)
    while i < n:
        t = float(times[i])
        j = i
        while j < n and abs(float(times[j]) - t) < 1e-9:
            k = int(ch["key"][order[j]])
            a, b = k // N, k % N
            if ch["sign"][order[j]] > 0:
                adj[a].add(b)
                adj[b].add(a)
            else:
                adj[a].discard(b)
                adj[b].discard(a)
            j += 1
        record(t)
        i = j
    t_end = float(P["t_end"])
    res = {}
    for m, seq in out.items():                              # drop states shorter than persist, merge repeats
        keep = []
        for q, s in enumerate(seq):
            t_next = seq[q + 1][0] if q + 1 < len(seq) else t_end + persist + 1
            if t_next - s[0] >= persist or q == len(seq) - 1:
                if keep and keep[-1][1] == s[1]:
                    continue
                keep.append(s)
        res[m] = keep
    fin = {}                                                # adj is now the bond set of the last frame
    for m, cc, _t in tracked:
        for lab, a in (("C", cc), ("O", o_atom.get(m))):
            if a is None:
                continue
            comp = _component(adj, a)
            el = [str(sym[x]) for x in comp]
            fin[(m, lab)] = (int(a), hill(el), co_category(el))
    return res, fin


def build_co_tables(results, tracks, D, pc, src, groups):
    by = {r["name"]: r for r in results}
    zedges = D.get("zedges", {})
    ec = D.get("ec", pd.DataFrame())
    persist = float(pc["persist_ps"])
    st_rows, path_rows, atom_rows = [], [], []
    for name, P in tracks.items():
        g = by[name]["group"] if name in by else P["group"]
        d = ec[(ec["case"] == name) & ec["t_CO"].notna()] if len(ec) else ec
        if not len(d):
            continue
        rows = [{k: (None if (isinstance(v, float) and not np.isfinite(v)) else v) for k, v in r.items()}
                for _, r in d.iterrows()]
        seqs, fin = follow_co(P, rows, persist)
        clk = clock_info(by[name])[0] if name in by else (lambda x: x)
        zr = np.asarray(P["final"]["zrel"], float)

        def gas(cat, a):
            if cat != "CO":
                return cat
            return "CO gas (released)" if zone_of(zr[a], zedges.get(name)) == "above SEI" else "CO (in the SEI)"
        for x in rows:
            m = int(x["mol"])
            seq = seqs.get(m) or []
            if not seq:
                continue
            for q, (t, f, c, ap) in enumerate(seq):
                st_rows.append({"group": g, "case": name, "mol": m, "state": q, "t_md_ps": t,
                                "t_clock_ps": float(clk(t)), "formula": f, "category": c, "approx": ap})
            cats = [s_[2] for s_ in seq]
            path = [cats[0]] + [c for a, c in zip(cats[:-1], cats[1:]) if c != a]
            fc = fin.get((m, "C"))
            fcat = gas(fc[2], fc[0]) if fc else seq[-1][2]
            path_rows.append({"group": g, "case": name, "mol": m, "t_CO_clock_ps": float(clk(float(x["t_CO"]))),
                              "pathway": " \u2192 ".join(path), "formulas": " \u2192 ".join(s_[1] for s_ in seq),
                              "n_steps": len(path) - 1, "first_product": path[1] if len(path) > 1 else "stays CO",
                              "final_formula": str(x.get("final_formula_Cc", seq[-1][1])),
                              "final_formula_rebuilt": fc[1] if fc else seq[-1][1], "final_category": fcat,
                              "final_zone": zone_of(float(x.get("final_z_Cc", np.nan)), zedges.get(name)),
                              "approx": any(s_[3] for s_ in seq)})
            for lab in ("C", "O"):
                if (m, lab) in fin:
                    a, f, c = fin[(m, lab)]
                    atom_rows.append({"group": g, "case": name, "mol": m, "atom": lab, "index": a, "final_formula": f,
                                      "final_category": gas(c, a), "final_zone": zone_of(zr[a], zedges.get(name))})
    S = _w(pd.DataFrame(st_rows), src, "pC_co_states.csv")
    Pp = _w(pd.DataFrame(path_rows), src, "pC_co_paths.csv")
    At = _w(pd.DataFrame(atom_rows), src, "pC_atoms.csv")
    pw, fl, fi = [], [], []
    if len(Pp):
        for g in ["all"] + [x for x in groups if x in set(Pp["group"])]:
            d = Pp if g == "all" else Pp[Pp["group"] == g]
            n = len(d)
            for p, k in Counter(d["pathway"]).most_common():
                pw.append({"group": g, "pathway": p, "n": k, "share": k / n})
            for (a, b), k in Counter(zip(d["first_product"], d["final_category"])).items():
                fl.append({"group": g, "first_product": a, "final_category": b, "n": k, "share": k / n})
            for lab in ("C", "O"):
                da = At[(At["atom"] == lab) & ((At["group"] == g) if g != "all" else True)]
                cf = Counter(da["final_category"])
                fi += [{"group": g, "atom": lab, "final_category": c, "n": cf.get(c, 0),
                        "share": cf.get(c, 0) / max(len(da), 1), "n_atoms": len(da)} for c in CO_FINAL]
    D["co_states"], D["co_paths"], D["co_atoms"] = S, Pp, At
    D["co_pathways"] = _w(pd.DataFrame(pw), src, "pC_pathways.csv")
    D["co_flow"] = _w(pd.DataFrame(fl), src, "pC_flow.csv")
    D["co_final"] = _w(pd.DataFrame(fi), src, "pC_final.csv")
    if len(Pp):
        D.setdefault("numbers", {})["co_evolution"] = {
            "n_CO": int(len(Pp)), "final": {k: int(v) for k, v in Counter(Pp["final_category"]).items()},
            "final_O": {k: int(v) for k, v in Counter(At[At["atom"] == "O"]["final_category"]).items()},
            "share_CO_gas": float((Pp["final_category"] == "CO gas (released)").mean()),
            "top_pathways": {k: int(v) for k, v in Counter(Pp["pathway"]).most_common(5)}}
    return D
