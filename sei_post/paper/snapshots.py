"""Structure snapshots of SEI growth (Fig 3a), v6.24.

Selection (run.py): the representative trajectory (fresh trajectory of paper.snapshot_group whose final z_sei is
closest to the group median) at the first 5-ps blocks where its SEI thickness reaches the fractions
paper.snapshot_growth (default 50 % and 90 %) of its final value, and its last frame; labelled with the MD + kMC
clock. Bonds of that single frame (BondModel), fragments and Li states as in the main analysis; every atom gets a
drawing category. The SEI range next to every snapshot is phi(z) averaged over snapshot_window_ps before the frame.
Outputs: snapshots/<case>_snap<k>.extxyz (OVITO / VMD), source_data/paper/p3a_snapshots.csv,
p3a_snapshot_profiles.csv, p3a_snapshot_atoms.npz.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .chem import CLS, LiEnv, Partitioner
from .frames import frames_at, scan

CATS = ("Li metal", "Li+", "inorganic", "organic", "electrolyte", "gas")


def _z_top(relz, sym, cls_atom, st, li):
    lz = relz[li]
    inorg = np.concatenate([relz[(cls_atom == CLS["inorganic"]) & (sym != "Li")], lz[st == 2]])
    org = np.concatenate([relz[(cls_atom == CLS["organic"]) & (sym != "Li")], lz[st == 3]])
    prod = np.concatenate([inorg, org])
    prod = prod[prod > -2.0]
    return float(max(np.percentile(prod, 95.0), 1e-6)) if prod.size >= 10 else np.nan


def snapshot(fr, cfg):
    from ..graph import BondModel
    sym = np.asarray(fr["symbols"])
    keys = BondModel(fr["symbols"], cfg["bond_cutoffs"]).bonds(fr["pos"], fr["cell"])
    part = Partitioner(sym)
    groups, fkeys, a2f = part(keys)
    fcls = np.array([CLS[part.species[k]["cls"]] for k in fkeys], np.int8)
    cls_atom = np.full(len(sym), -1, np.int8)
    m = a2f >= 0
    cls_atom[m] = fcls[a2f[m]]
    env = LiEnv(sym, cfg)
    st, met, z_surf, _ia, _ib = env.state(fr["pos"], fr["cell"], fr["move"], cls_atom)
    cat = np.full(len(sym), "organic", dtype=object)
    cat[cls_atom == CLS["inorganic"]] = "inorganic"
    cat[cls_atom == CLS["precursor"]] = "electrolyte"
    cat[cls_atom == CLS["gas"]] = "gas"
    cat[env.li] = np.where(st <= 1, "Li metal", "Li+")
    relz = fr["pos"][:, 2] - z_surf
    zt = _z_top(relz, sym, cls_atom, st, env.li)
    return {"cat": cat, "z_surf": z_surf, "z_top": zt, "pos": fr["pos"], "sym": sym, "cell": fr["cell"]}


def write_extxyz(path, s, comment):
    c = s["cell"]
    lat = " ".join(f"{x:.6f}" for x in c.ravel())
    with open(path, "w") as fh:
        fh.write(f"{len(s['sym'])}\nLattice=\"{lat}\" Properties=species:S:1:pos:R:3:category:S:1 pbc=\"T T F\" "
                 f"{comment}\n")
        for e, p, k in zip(s["sym"], s["pos"], s["cat"]):
            fh.write(f"{e} {p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {k.replace(' ', '_')}\n")


def make_snapshots(case, targets, cfg, out_fig, src, P=None, pc=None, clock=None):
    """targets: [(MD time, label, how it was selected)]; clock: MD time -> MD + kMC clock (ps)."""
    from .zones import chemical_zones, sei_boundary, window_profile
    idx = scan(case, float(cfg.get("dump_fs", 100.0)), int(cfg.get("frame_stride", 1) or 1))
    if not idx:
        return pd.DataFrame()
    t_end = idx[-1][0]
    t_list = []
    for t, lab, how in targets:
        t = min(float(t), t_end)
        if not (t_list and abs(t - t_list[-1][0]) < 1e-6):
            t_list.append((t, lab, how))
    got = frames_at(case, [t for t, _, _ in t_list], cfg, idx)
    clock = clock or (lambda x: x)
    d = os.path.join(out_fig, "snapshots")
    os.makedirs(d, exist_ok=True)
    rows, arrays, prows = [], {}, []
    slab = float((pc or {}).get("snapshot_slab_A", 10.0))
    win = float((pc or {}).get("snapshot_window_ps", 20.0))
    for k, (t, lab, src_) in enumerate(t_list):
        ta, fr = got[t]
        s = snapshot(fr, cfg)
        stem = f"{case['name']}_snap{k + 1}"
        row = {"case": case["name"], "group": case["group"], "label": lab, "t_target_ps": t, "t_ps": ta,
               "t_clock_ps": float(clock(ta)), "selection": src_, "z_li_front_abs_A": s["z_surf"],
               "z_top_frame_A": s["z_top"], "Lx_A": s["cell"][0, 0],
               "Ly_A": s["cell"][1, 1], "slab_A": slab, "file": f"snapshots/{stem}.extxyz",
               "z_sei_A": np.nan, "z1_A": np.nan, "z2_A": np.nan, "zone_method": ""}
        if P is not None and pc is not None:
            prof = window_profile(P, ta - win, ta + 1e-6)
            if prof["frames"] > 0:
                zs, phi, Pp, Ee, Mm = sei_boundary(prof, pc)
                ez, how = chemical_zones(prof, zs, pc)
                row.update(z_sei_A=zs, zone_method=how, window_frames=prof["frames"])
                if ez:
                    row.update(z1_A=ez[1], z2_A=ez[2])
                dens = 1000.0 / (float(P["area_A2"]) * prof["dz"])
                prows += [{"snap": k, "z_A": a, "phi": b, "products_nm3": c * dens, "electrolyte_nm3": e * dens,
                           "Li_metal_nm3": m * dens} for a, b, c, e, m in zip(prof["z"], phi, Pp, Ee, Mm)]
        row["z_sei_outer_abs_A"] = s["z_surf"] + (row["z_sei_A"] if np.isfinite(row["z_sei_A"]) else s["z_top"])
        write_extxyz(os.path.join(d, stem + ".extxyz"), s, f'time_ps={ta:.3f} label="{lab}" '
                     f"z_li_front={s['z_surf']:.3f} z_sei_outer={row['z_sei_outer_abs_A']:.3f}")
        rows.append(row)
        y = np.mod(s["pos"][:, 1], s["cell"][1, 1])
        yc = float(np.median(y))
        dy = np.abs(y - yc)
        dy = np.minimum(dy, s["cell"][1, 1] - dy)
        keep = dy <= slab / 2
        arrays[f"pos{k}"] = s["pos"][keep]
        arrays[f"cat{k}"] = np.array([CATS.index(c) for c in s["cat"][keep]], np.int8)
        arrays[f"sym{k}"] = s["sym"][keep].astype("U2")
    df = pd.DataFrame(rows)
    os.makedirs(src, exist_ok=True)
    df.to_csv(os.path.join(src, "p3a_snapshots.csv"), index=False)
    pd.DataFrame(prows).to_csv(os.path.join(src, "p3a_snapshot_profiles.csv"), index=False)
    np.savez_compressed(os.path.join(src, "p3a_snapshot_atoms.npz"), **arrays)
    print(f"[paper] snapshots of {case['name']} at " + ", ".join(f"{r['t_ps']:.1f} ps ({r['selection']})" for r in rows))
    return df
