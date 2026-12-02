"""DFT re-check of the key steps (C3) and the C3 decision. No figure panel since v6.20.

1. prepare(): for every path (carbonyl acyl C-O opening, ethylene alkyl O-C opening, CO deoxygenation) the
   dft_n_examples events closest to the median environment of the path are exported (frame 0.5 ps before and
   persist_ps after): dft_inputs/<path>/<case>_mol<k>_{before,after}.xyz (cluster within dft_cluster_A of the
   carbonyl C, complete fragments + Li), *_cell.extxyz (full periodic frame), *_orca.inp (template; set charge and
   spin by hand) and dft_inputs/manifest.csv.
2. read_results(): paper.dft_csv with columns path, state_index, state_label, energy_eV[, method, note].
3. decide_c3(): paper.c3 = verified | rejected forces the decision; auto: verified when the CO-deoxygenation step has
   dE <= c3_max_dE_eV and barrier <= c3_max_barrier_eV; without DFT results 'pending' (no Li2O-origin statement).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .frames import frames_at, scan

ORCA = """! PBE0 D3BJ def2-TZVP TightSCF
# single point of an MLFF-MD cluster ({label}); check charge and multiplicity before running
%pal nprocs 16 end
* xyzfile {charge} {mult} {xyz}
"""


def _cluster(fr, centre_atom, radius, cfg):
    from ..graph import BondModel
    from .chem import Partitioner
    pos, cell, sym = fr["pos"].copy(), fr["cell"], np.asarray(fr["symbols"])
    Lx, Ly = cell[0, 0], cell[1, 1]
    d = pos - pos[centre_atom]
    d[:, 0] -= Lx * np.round(d[:, 0] / Lx)
    d[:, 1] -= Ly * np.round(d[:, 1] / Ly)
    r = np.linalg.norm(d, axis=1)
    keys = BondModel(fr["symbols"], cfg["bond_cutoffs"]).bonds(pos, cell)
    groups, _fk, a2f = Partitioner(sym)(keys)
    sel = set(np.flatnonzero((r <= radius) & (sym == "Li")).tolist())
    for g in groups:
        if (r[g] <= radius).any():
            sel |= set(int(a) for a in g)
    sel = sorted(sel)
    return sel, d[sel], sym[sel]


def _write_xyz(path, sym, xyz, comment):
    with open(path, "w") as fh:
        fh.write(f"{len(sym)}\n{comment}\n")
        for s, p in zip(sym, xyz):
            fh.write(f"{s} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")


def _write_extxyz(path, fr, comment):
    c = fr["cell"]
    lat = " ".join(f"{x:.6f}" for x in c.ravel())
    with open(path, "w") as fh:
        fh.write(f"{len(fr['symbols'])}\nLattice=\"{lat}\" Properties=species:S:1:pos:R:3 pbc=\"T T F\" "
                 f"comment=\"{comment}\"\n")
        for s, p in zip(fr["symbols"], fr["pos"]):
            fh.write(f"{s} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")


def prepare(ec, cases, cfg, pc, out):
    base = os.path.join(out, "dft_inputs")
    os.makedirs(base, exist_ok=True)
    rows = []
    if ec is None or not len(ec):
        return rows
    from .analysis import PATH_ACYL, PATH_ALKYL
    jobs = []
    op = ec[ec["opened"] & (ec["kind"] == "md")] if "kind" in ec else ec[ec["opened"]]
    for path, tag in ((PATH_ACYL, "carbonyl_acylCO"), (PATH_ALKYL, "ethylene_alkylOC")):
        d = op[op["path"] == path].copy()
        if not len(d):
            continue
        med = d["n_metal_Li"].median()
        d["dist"] = (d["n_metal_Li"] - med).abs()
        d = d.sort_values(["dist", "t_open"]).drop_duplicates("case")
        jobs += [(tag, x, float(x["t_open"])) for _, x in d.head(int(pc["dft_n_examples"])).iterrows()]
    dx = ec[ec["t_deox"].notna()]
    jobs += [("CO_deoxygenation", x, float(x["t_deox"])) for _, x in
             dx.sort_values("t_deox").drop_duplicates("case").head(int(pc["dft_n_examples"])).iterrows()]
    persist = float(pc["persist_ps"])
    for tag, x, t in jobs:
        case = cases.get(x["case"])
        if case is None:
            continue
        try:
            idx = scan(case, float(cfg.get("dump_fs", 100.0)), int(cfg.get("frame_stride", 1) or 1))
            got = frames_at(case, [t - 0.5, t + persist], cfg, idx)
        except Exception as exc:
            print(f"[dft] {x['case']}: frames not read ({exc})")
            continue
        d_ = os.path.join(base, tag)
        os.makedirs(d_, exist_ok=True)
        stem = f"{x['case']}_mol{int(x['mol'])}"
        (tb, fb), (ta, fa) = got[t - 0.5], got[t + persist]
        sel, xyz_b, sym = _cluster(fb, int(x["Cc"]), float(pc["dft_cluster_A"]), cfg)
        pa = fa["pos"][sel] - fa["pos"][int(x["Cc"])]
        L = fa["cell"]
        pa[:, 0] -= L[0, 0] * np.round(pa[:, 0] / L[0, 0])
        pa[:, 1] -= L[1, 1] * np.round(pa[:, 1] / L[1, 1])
        for lab, xyz, tt in (("before", xyz_b, tb), ("after", pa, ta)):
            _write_xyz(os.path.join(d_, f"{stem}_{lab}.xyz"), sym, xyz,
                       f"{tag} {x['case']} EC mol {int(x['mol'])} t={tt:.3f} ps (event at {t:.3f} ps); atoms {sel[:5]}...")
        _write_extxyz(os.path.join(d_, f"{stem}_before_cell.extxyz"), fb, f"t={tb:.3f}")
        _write_extxyz(os.path.join(d_, f"{stem}_after_cell.extxyz"), fa, f"t={ta:.3f}")
        with open(os.path.join(d_, f"{stem}_orca.inp"), "w") as fh:
            fh.write(ORCA.format(label=f"{tag} {stem}", charge=0, mult=1, xyz=f"{stem}_before.xyz"))
        rows.append({"path": tag, "case": x["case"], "mol": int(x["mol"]), "t_event_ps": t, "t_before_ps": tb,
                     "t_after_ps": ta, "n_atoms_cluster": len(sel), "n_metal_Li": x.get("n_metal_Li"),
                     "files": f"{tag}/{stem}_*"})
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(base, "manifest.csv"), index=False)
        print(f"[dft] {len(rows)} representative event(s) exported to {base}")
    return rows


def read_results(pc, cfg_path=None):
    p = pc.get("dft_csv")
    if not p:
        return None
    if not os.path.isabs(p) and cfg_path:
        p = os.path.join(os.path.dirname(cfg_path), p)
    if not os.path.isfile(p):
        print(f"[dft] {p} not found: C3 stays 'pending'")
        return None
    df = pd.read_csv(p)
    need = {"path", "state_index", "state_label", "energy_eV"}
    if not need <= set(df.columns):
        print(f"[dft] {p} lacks columns {sorted(need - set(df.columns))}")
        return None
    df = df.sort_values(["path", "state_index"]).copy()
    df["rel_eV"] = df.groupby("path")["energy_eV"].transform(lambda e: e - e.iloc[0])
    return df


def path_summary(df):
    out = []
    if df is None:
        return out
    for p, d in df.groupby("path"):
        e = d["rel_eV"].to_numpy(float)
        out.append({"path": p, "barrier_eV": float(e.max()), "dE_eV": float(e[-1]), "n_states": len(e)})
    return out


def decide_c3(pc, df):
    mode = str(pc.get("c3", "auto")).lower()
    if mode in ("verified", "rejected"):
        return mode, f"set by paper.c3 = {mode}"
    if df is None:
        return "pending", "no DFT results (paper.dft_csv): no Li2O-origin statement"
    s = [x for x in path_summary(df) if "deox" in str(x["path"]).lower()]
    if not s:
        return "pending", "DFT results without a CO-deoxygenation profile"
    x = s[0]
    ok = x["dE_eV"] <= float(pc["c3_max_dE_eV"]) and x["barrier_eV"] <= float(pc["c3_max_barrier_eV"])
    return (("verified" if ok else "rejected"),
            f"CO deoxygenation: dE = {x['dE_eV']:.2f} eV (limit {pc['c3_max_dE_eV']}), barrier = "
            f"{x['barrier_eV']:.2f} eV (limit {pc['c3_max_barrier_eV']})")
