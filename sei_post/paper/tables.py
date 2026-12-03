"""Source-data tables of Figures 3-5 (figures/source_data/paper/*.csv), v6.24.

Every number drawn by sei_post.paper.figs comes from these tables; numbers quoted in the text are in numbers.json.
Time-resolved quantities are given on the accumulated MD + kMC clock only (clock.py): p3_clock_series.csv,
p3_clock_cases.csv. Final state: p4_* (zones, profiles, depth order). EC ring opening: p5_*. CO evolution: pC_*.
"""
from __future__ import annotations

import json
import os
from collections import Counter

import numpy as np
import pandas as pd

from ..graph import PRECURSOR_KEYS
from . import analysis as A
from .clock import build_clock_tables
from .smooth import gauss_z
from .zones import (ZONES, chemical_zones, median_height, sei_boundary, window_profile, zone_of)


def t_end_of(r):
    t = np.asarray(r["frames"].get("t", []), float)
    return float(np.nanmax(t)) if len(t) else 0.0


def _w(df, out, name):
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, name), index=False)
    print(f"[paper] write {name}: {len(df)} rows")
    return df


def block_profiles(P):
    """[(t_mean, profile of that block)] of a pass result (one block = block_ps)."""
    B = P["blocks"]
    out = []
    for i, t in enumerate(np.asarray(B["t_mean"], float)):
        if not np.isfinite(t) or B["n"][i] <= 0:
            continue
        out.append((t, window_profile(P, t - 1e-9, t + 1e-9)))
    return out




# ----------------------------------------------------------------------------- statistics helpers
def cramers_v(table):
    """Cramer's V of a contingency table (rows/columns without counts dropped); (V, p, n)."""
    from scipy.stats import chi2_contingency
    T = np.asarray(table, float)
    T = T[T.sum(1) > 0][:, T.sum(0) > 0] if T.size else T
    if T.ndim != 2 or min(T.shape) < 2:
        return np.nan, np.nan, int(T.sum()) if T.size else 0
    chi2, p, _dof, _e = chi2_contingency(T, correction=False)
    n = T.sum()
    return float(np.sqrt(chi2 / (n * (min(T.shape) - 1)))), float(p), int(n)


def cliffs_delta(a, b):
    """Cliff's delta P(a > b) - P(a < b) in [-1, 1] and the Mann-Whitney p-value."""
    from scipy.stats import mannwhitneyu
    a = np.asarray([x for x in a if np.isfinite(x)], float)
    b = np.asarray([x for x in b if np.isfinite(x)], float)
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan
    u, p = mannwhitneyu(a, b, alternative="two-sided")
    return float(2 * u / (len(a) * len(b)) - 1), float(p)



def build_tables(results, tracks, cfg, pc, src, groups):
    os.makedirs(src, exist_ok=True)
    D, numbers, decisions = {}, {}, []
    by_case = {r["name"]: r for r in results}
    jumps = {r["name"]: A.jump_set(r) for r in results}
    fw = float(pc["final_window_ps"])
    # ------------------------------------------------------------------ SEI thickness per 5-ps block, case roles
    roles, zsei_t, series = [], {}, []
    for r in results:
        P = tracks.get(r["name"])
        z0, rows_ = np.nan, []
        if P is not None:
            rows_ = [(t, sei_boundary(prof, pc)[0]) for t, prof in block_profiles(P)]
            z0 = rows_[0][1] if rows_ else np.nan
        zsei_t[r["name"]] = rows_
        if rows_:
            a = np.array(rows_, float)                   # v6.25: every trajectory starts at (t = 0, z_sei = 0)
            series.append(("SEI thickness", r["group"], r["name"], np.r_[0.0, a[:, 0]], np.r_[0.0, a[:, 1]]))
        pre = bool(np.isfinite(z0) and z0 > float(pc["preformed_A"]))
        roles.append({"group": r["group"], "case": r["name"], "t_end_ps": t_end_of(r), "z_sei_first_block_A": z0,
                      "preformed_SEI": pre})
        if pre:
            decisions.append(f"[cases] {r['name']} ({r['group']}) starts with a pre-formed SEI: z_sei = {z0:.1f} A")
    D["roles"] = _w(pd.DataFrame(roles), src, "p0_case_roles.csv")
    # ------------------------------------------------------------------ inventory (Fig 3c)
    for r in results:
        t = np.asarray(r["frames"].get("t", []), float)
        if not len(t):
            continue
        keys = list(r.get("count_keys") or [])
        C = np.asarray(r.get("counts"))
        tot = {}
        for name in ("EC", "FSI", "PF6"):
            ix = [i for i, k in enumerate(keys) if PRECURSOR_KEYS.get(k) == name]
            tot[name] = C[:, ix].sum(1).astype(float) if ix and C.size else np.zeros(len(t))
        lim = np.asarray(r["frames"].get("li_metal", np.zeros(len(t))), float)
        an = tot["FSI"] + tot["PF6"]
        for k, v in (("intact EC", tot["EC"]), ("intact anions", an), ("metallic Li (mobile)", lim)):
            if v[0] > 0:
                series.append((k, r["group"], r["name"], t, v / v[0]))
    # ------------------------------------------------------------------ anion reduction extent (Fig 4d)
    for name, P in tracks.items():
        g = by_case[name]["group"] if name in by_case else P["group"]
        sm = pd.DataFrame(P["samples"])
        for mt in ("FSI", "PF6"):
            c = f"{mt}_broken_frac"
            if c in sm and sm[c].notna().any():
                series.append((f"broken bonds per {mt}", g, name, sm["t"].to_numpy(float), sm[c].to_numpy(float)))
    D["clock"], D["clock_cases"], D["clock_maps"], D["clock_case_curves"] = build_clock_tables(series, results, pc, src,
                                                                                             groups)
    # ------------------------------------------------------------------ final state: zones, profiles (Fig 4)
    zrows, prow, mdrows, crows, cnrows, zedges, gprof = [], [], [], [], [], {}, {}
    zgrid = None
    for name, P in tracks.items():
        r = by_case.get(name)
        if r is None:
            continue
        te = float(P["t_end"])
        prof = window_profile(P, te - fw, te)
        z_sei, phi, Pp, Ee, Mm = sei_boundary(prof, pc)
        t = np.asarray(r["frames"].get("t", []), float)
        zt_all = np.asarray(r["frames"].get("z_top", np.full(len(t), np.nan)), float)
        m = (t >= te - fw) & (t <= te) & np.isfinite(zt_all)
        z_top_main = float(np.mean(zt_all[m])) if m.any() else np.nan
        edges_z, how = chemical_zones(prof, z_sei, pc)
        zedges[name] = edges_z
        z, dz = prof["z"], prof["dz"]
        zgrid = z
        dens = 1000.0 / (float(P["area_A2"]) * dz)
        zr = {"group": r["group"], "case": name, "z_sei_A": z_sei, "z_top_main_A": z_top_main, "method": how,
              "frames": prof["frames"], "window_ps": fw, "z1_A": np.nan, "z2_A": np.nan}
        if edges_z:
            zr.update({"z1_A": edges_z[1], "z2_A": edges_z[2]})
            for zi, zn in enumerate(ZONES):
                sel = (z >= edges_z[zi]) & (z < edges_z[zi + 1])
                cnt = {mo: prof["motif"][mi][sel].sum() for mi, mo in enumerate(P["motifs"])}
                top = sorted(((v, k) for k, v in cnt.items() if v > 0 and k not in ("EC", "FSI-", "PF6-")),
                             reverse=True)[:3]
                zr[f"{zn}_dominant"] = "; ".join(f"{k} {v:.1f}" for v, k in top)
        zrows.append(zr)
        series = [(mo, prof["motif"][mi]) for mi, mo in enumerate(P["motifs"])]
        series += [("Li " + s, prof["li"][si]) for si, s in enumerate(P["li_states"])]
        prow += [{"group": r["group"], "case": name, "species": "phi (product fraction)", "z_A": a, "density_nm3": np.nan,
                  "density_smooth_nm3": b} for a, b in zip(z, phi)]
        for mo, y in series:
            if y.sum() <= 0:
                continue
            ys = gauss_z(y, dz, float(pc["smooth_A"]))
            prow += [{"group": r["group"], "case": name, "species": mo, "z_A": a, "density_nm3": b * dens,
                      "density_smooth_nm3": c * dens} for a, b, c in zip(z, y, ys)]
            gprof.setdefault((r["group"], mo), []).append(ys * dens)
            if not mo.startswith("Li "):
                mdrows.append({"group": r["group"], "case": name, "species": mo,
                               "median_z_A": median_height(y, z), "n_per_frame": y.sum()})
        defs = [("composition", edges_z)]
        if np.isfinite(z_sei) and z_sei > 0:
            defs.append(("thirds of z_sei", [0.0, z_sei / 3, 2 * z_sei / 3, z_sei]))
        for dname, ez in defs:
            if not ez:
                continue
            for zi, zn in enumerate(list(ZONES) + ["whole SEI"]):
                lo = -np.inf if zi in (0, 3) else ez[zi]
                hi = ez[3] if zi == 3 else ez[zi + 1]
                sel = (z >= lo) & (z < hi)
                ino, org = prof["cls"][0][sel].sum(), prof["cls"][1][sel].sum()
                crows.append({"group": r["group"], "case": name, "zone_definition": dname, "zone": zn,
                              "z_lo_A": lo, "z_hi_A": hi, "inorganic_atoms": ino, "organic_atoms": org,
                              "inorganic_share": ino / (ino + org) if ino + org > 0 else np.nan})
                if dname == "composition" and zn != "whole SEI":
                    nl = prof["li_n_raw"][sel].sum()
                    for ei, el in enumerate(P["cn_elements"]):
                        cnrows.append({"group": r["group"], "case": name, "zone": zn, "element": el,
                                       "CN": prof["li_cn_raw"][ei][sel].sum() / nl if nl > 0 else np.nan,
                                       "n_Li_samples": nl})
    D["zones"] = zdf = _w(pd.DataFrame(zrows), src, "p4_zones.csv")
    D["profiles"] = _w(pd.DataFrame(prow), src, "p4a_profiles_cases.csv")
    gp = []
    for (g, mo), arr in gprof.items():
        A_ = np.vstack(arr)
        gp += [{"group": g, "species": mo, "z_A": a, "density_mean_nm3": b, "density_sd_nm3": c, "n_cases": len(arr)}
               for a, b, c in zip(zgrid, A_.mean(0), A_.std(0))]
    D["profiles_group"] = _w(pd.DataFrame(gp), src, "p4a_profiles_groups.csv")
    zg = []
    if len(zdf):
        for g in list(groups) + ["all"]:
            d = zdf if g == "all" else zdf[zdf["group"] == g]
            if len(d):
                zg.append({"group": g, "n_cases": len(d), "z1_A": d["z1_A"].median(), "z2_A": d["z2_A"].median(),
                           "z_sei_A": d["z_sei_A"].median(), "z_sei_sd_A": d["z_sei_A"].std(ddof=1),
                           "z_top_main_A": d["z_top_main_A"].median()})
    D["zones_group"] = _w(pd.DataFrame(zg), src, "p4_zones_groups.csv")
    D["medians"] = md = _w(pd.DataFrame(mdrows), src, "p4b_median_heights.csv")
    D["inorg"] = _w(pd.DataFrame(crows), src, "p4c_inorganic_share.csv")
    D["licn"] = _w(pd.DataFrame(cnrows), src, "p4e_li_coordination.csv")
    D["zedges"] = zedges
    # ------------------------------------------------------------------ reference depth order (Fig 4b)
    xo = list(pc["xps_order"])
    xr = []
    for g in groups:
        sub = md[(md["group"] == g) & md["species"].isin(xo)] if len(md) else md
        if not len(sub):
            continue
        med = sub.groupby("species")["median_z_A"].median()
        sp = [s for s in xo if s in med.index and np.isfinite(med[s])]
        sim_order = sorted(sp, key=lambda s: med[s])
        tau, p = np.nan, np.nan
        if len(sp) >= 3:
            from scipy.stats import kendalltau
            res = kendalltau([xo.index(s) for s in sp], [med[s] for s in sp])
            tau, p = float(res[0]), float(res[1])
        xr.append({"group": g, "reference": pc.get("xps_reference", ""),
                   "xps_order_inner_to_outer": " < ".join(sp), "simulated_order_inner_to_outer": " < ".join(sim_order),
                   "kendall_tau_b": tau, "p_value": p, "n_species": len(sp), "kendall_tau": tau,
                   "identical": sim_order == sp,
                   "n_discordant_pairs": int(sum(1 for i in range(len(sp)) for j in range(i + 1, len(sp))
                                                 if med[sp[i]] > med[sp[j]]))})
        decisions.append(f"[depth order] {g}: simulated {' < '.join(sim_order)}; reference {' < '.join(sp)}; "
                         f"tau_b = {tau:.2f} (p = {p:.3g}, n = {len(sp)})")
    D["xps"] = _w(pd.DataFrame(xr), src, "p4b_xps_order.csv")
    # ------------------------------------------------------------------ EC (Fig 5)
    ecr, anr, orr = [], [], []
    for name, P in tracks.items():
        r = by_case.get(name)
        g = r["group"] if r else P["group"]
        for x in A.ec_events(P, pc, jumps.get(name, set())):
            x.update(group=g, case=name)
            if x.get("opened"):
                x["zone_open"] = zone_of(x.get("z_rel_A", np.nan), zedges.get(name))
            for key in ("final_z_Cc", "final_z_Oc", "final_z_Ca", "final_z_Or"):
                x[key.replace("final_z", "zone")] = zone_of(x[key], zedges.get(name))
            ecr.append(x)
        for x in A.anion_events(P, pc, jumps.get(name, set())):
            x.update(group=g, case=name)
            anr.append(x)
        for x in A.origin_rows(P):
            x.update(group=g, case=name, zone=zone_of(x["z_rel_A"], zedges.get(name)))
            orr.append(x)
    ec = pd.DataFrame(ecr)
    for c_ in ("t_open", "t_CO", "t_deox", "z_rel_A", "n_metal_Li", "d_metal_Li_A", "n_Li_at_Oc"):
        if c_ in ec:
            ec[c_] = pd.to_numeric(ec[c_], errors="coerce")
    if len(ec):
        ec["opened"] = ec["opened"].astype(bool)
        for c_ in ("path", "zone_open", "kind"):
            if c_ not in ec:
                ec[c_] = np.nan
    if len(ec) and "t_open" in ec:                     # v6.26: opening time on the MD + kMC clock (Fig 5e)
        cm = D.get("clock_maps") or {}
        ec["t_open_clock_ps"] = [float(cm[c](np.array([t]))[0]) if (c in cm and np.isfinite(t)) else np.nan
                                 for c, t in zip(ec["case"], ec["t_open"])]
    D["ec"] = ec = _w(ec, src, "p5a_ec_molecules.csv")
    D["anion_mol"] = _w(pd.DataFrame(anr), src, "p4d_anion_molecules.csv")
    D["origin"] = _w(pd.DataFrame(orr), src, "p5d_atom_origin.csv")
    pcnt = []
    if len(ec):
        op = ec[ec["opened"]]
        for (g, c), d in ec.groupby(["group", "case"]):
            o = op[(op["group"] == g) & (op["case"] == c)]
            cnt = Counter(o["path"])
            pcnt.append({"group": g, "case": c, "n_EC": len(d), "n_opened": len(o),
                         **{p: cnt.get(p, 0) for p in A.PATHS},
                         "acyl_dominant": cnt.get(A.PATH_ACYL, 0) > cnt.get(A.PATH_ALKYL, 0),
                         "n_CO": int(d["t_CO"].notna().sum()), "n_deox": int(d["t_deox"].notna().sum())})
    D["paths"] = pc_ = _w(pd.DataFrame(pcnt), src, "p5a_path_counts_cases.csv")
    grows = []
    if len(pc_):
        numbers["ring_opening"] = {}
        for g in [x for x in groups if x in set(pc_["group"])] + ["all"]:
            d = pc_ if g == "all" else pc_[pc_["group"] == g]
            row = {"group": g, "n_trajectories": len(d), "n_EC": int(d["n_EC"].sum()),
                   "n_opened": int(d["n_opened"].sum()),
                   "acyl_total": int(d[A.PATH_ACYL].sum()), "alkyl_total": int(d[A.PATH_ALKYL].sum()),
                   "mixed_total": int(d[A.PATH_MIXED].sum()),
                   "acyl_per_traj_mean": d[A.PATH_ACYL].mean(), "acyl_per_traj_sd": d[A.PATH_ACYL].std(ddof=1),
                   "alkyl_per_traj_mean": d[A.PATH_ALKYL].mean(), "alkyl_per_traj_sd": d[A.PATH_ALKYL].std(ddof=1),
                   "acyl_share_of_openings": d[A.PATH_ACYL].sum() / max(d[A.PATH_ACYL].sum() + d[A.PATH_ALKYL].sum(), 1),
                   "trajectories_acyl_dominant": int(d["acyl_dominant"].sum()),
                   "trajectories_with_openings": int((d["n_opened"] > 0).sum()),
                   "CO_formed": int(d["n_CO"].sum()), "CO_deoxygenated": int(d["n_deox"].sum())}
            grows.append(row)
            numbers["ring_opening"][g] = {k: (float(v) if isinstance(v, (float, np.floating)) else v)
                                          for k, v in row.items() if k != "group"}
            decisions.append(f"[paths] {g}: acyl {row['acyl_total']} vs alkyl {row['alkyl_total']} (mixed "
                             f"{row['mixed_total']}); acyl-dominant {row['trajectories_acyl_dominant']}/"
                             f"{row['trajectories_with_openings']} trajectories; CO {row['CO_formed']}, "
                             f"deoxygenated {row['CO_deoxygenated']}")
    D["paths_group"] = _w(pd.DataFrame(grows), src, "p5a_path_counts_groups.csv")
    # ---- opening depth (Fig 5b pooled, Fig 5d per electrolyte)
    dp, dsum = [], []
    if len(ec) and ec["opened"].any():
        op = ec[ec["opened"]]
        lo, hi = [float(x) for x in pc["depth_range_A"]]
        bw = float(pc["depth_bin_A"])
        bins = np.arange(lo, hi + bw, bw)
        for g in ["all"] + [x for x in groups if x in set(op["group"])]:
            d = op if g == "all" else op[op["group"] == g]
            h = {p: np.histogram(np.clip(d[d["path"] == p]["z_rel_A"].dropna(), lo, hi - 1e-9), bins)[0]
                 for p in A.PATHS}
            for i in range(len(bins) - 1):
                na, nk = h[A.PATH_ACYL][i], h[A.PATH_ALKYL][i]
                dp.append({"group": g, "z_lo_A": bins[i], "z_hi_A": bins[i + 1], "z_mid_A": 0.5 * (bins[i] + bins[i + 1]),
                           "acyl": int(na), "alkyl": int(nk), "mixed": int(h[A.PATH_MIXED][i]),
                           "acyl_share": na / (na + nk) if na + nk > 0 else np.nan,
                           "n_trajectories": d["case"].nunique()})
            for p in (A.PATH_ACYL, A.PATH_ALKYL):
                v = d[d["path"] == p]
                z_ = v["z_rel_A"].dropna()
                zc = Counter(v["zone_open"])
                dsum.append({"group": g, "path": p, "n": len(v), "median_z_A": z_.median() if len(z_) else np.nan,
                             "q25_z_A": z_.quantile(0.25) if len(z_) else np.nan,
                             "q75_z_A": z_.quantile(0.75) if len(z_) else np.nan,
                             "median_d_metal_Li_A": v["d_metal_Li_A"].median(),
                             **{f"share_open_{zn.replace(' ', '_')}": zc.get(zn, 0) / max(len(v), 1)
                                for zn in list(ZONES) + ["above SEI"]}})
            cd, pmw = cliffs_delta(d[d["path"] == A.PATH_ALKYL]["z_rel_A"], d[d["path"] == A.PATH_ACYL]["z_rel_A"])
            dsum.append({"group": g, "path": "alkyl vs acyl", "n": len(d), "cliffs_delta_height": cd,
                         "mannwhitney_p": pmw})
            if g == "all":
                numbers["opening_depth"] = {"cliffs_delta_alkyl_vs_acyl": cd, "mannwhitney_p": pmw}
    D["depth"] = _w(pd.DataFrame(dp), src, "p5b_depth_pooled.csv")
    D["depth_sum"] = _w(pd.DataFrame(dsum), src, "p5b_depth_summary.csv")
    # ---- CO fate (table; panel replaced in v6.21)
    cf = []
    if len(ec):
        co = ec[ec["t_CO"].notna()]
        for g, d in co.groupby("group"):
            cnt = Counter(d["CO_fate"])
            cf += [{"group": g, "fate": f, "n": cnt.get(f, 0), "share": cnt.get(f, 0) / max(len(d), 1),
                    "n_CO": len(d), "n_trajectories": d["case"].nunique()} for f in A.CO_FATES]
        numbers["CO"] = {g: dict(Counter(d["CO_fate"])) for g, d in co.groupby("group")}
    D["cofate"] = cfdf = _w(pd.DataFrame(cf), src, "p5d_co_fate.csv")
    # ---- final zone of the atoms of opened EC by path (Fig 5e uses the carbonyl C)
    pz = []
    if len(ec):
        op = ec[ec["opened"]]
        for g in ["all"] + sorted(set(op["group"])):
            dg = op if g == "all" else op[op["group"] == g]
            for p_, d in dg.groupby("path"):
                for atom in ("Cc", "Oc", "Ca", "Or"):
                    cnt = Counter(d[f"zone_{atom}"])
                    n = sum(cnt.values())
                    pz += [{"group": g, "path": p_, "atom": atom, "zone": z_, "n": cnt.get(z_, 0),
                            "share": cnt.get(z_, 0) / max(n, 1)} for z_ in list(ZONES) + ["above SEI", "n/a"]]
    D["pathzones"] = pzdf = _w(pd.DataFrame(pz), src, "p5_path_product_zones.csv")
    if len(pzdf):
        _w(pzdf[pzdf["atom"] == "Cc"], src, "p5e_cc_zone_by_path.csv")
    # ---- discrimination of the candidate Fig 5 panels
    disc = []
    if len(cfdf):
        T = cfdf.pivot_table(index="group", columns="fate", values="n", aggfunc="sum", fill_value=0)
        v, p, n = cramers_v(T.values)
        disc.append({"panel": "CO fate (v6.20 Fig 5d)", "comparison": "between electrolytes", "statistic": "Cramer V",
                     "value": v, "p_value": p, "n": n})
    if len(ec) and ec["opened"].any():
        op = ec[ec["opened"] & ec["path"].isin([A.PATH_ACYL, A.PATH_ALKYL])]
        T = pd.crosstab(op["path"], op["zone_Cc"])
        v, p, n = cramers_v(T.values)
        disc.append({"panel": "carbonyl-C final zone (Fig 5e)", "comparison": "acyl vs alkyl, pooled",
                     "statistic": "Cramer V", "value": v, "p_value": p, "n": n})
        T = pd.crosstab(op["path"], op["zone_open"])
        v, p, n = cramers_v(T.values)
        disc.append({"panel": "zone of the opening (Fig 5b)", "comparison": "acyl vs alkyl, pooled",
                     "statistic": "Cramer V", "value": v, "p_value": p, "n": n})
        for col, lab in (("z_rel_A", "opening height (Fig 5b/5d)"), ("d_metal_Li_A", "distance to metallic Li")):
            cd, pm = cliffs_delta(op[op["path"] == A.PATH_ALKYL][col], op[op["path"] == A.PATH_ACYL][col])
            disc.append({"panel": lab, "comparison": "alkyl vs acyl, pooled", "statistic": "Cliff delta", "value": cd,
                         "p_value": pm, "n": int(op[col].notna().sum())})
        T = pd.crosstab(op["group"], op["path"])
        v, p, n = cramers_v(T.values)
        disc.append({"panel": "path counts (Fig 5c)", "comparison": "between electrolytes", "statistic": "Cramer V",
                     "value": v, "p_value": p, "n": n})
        try:
            from scipy.stats import kruskal
            gs = [d["z_rel_A"].dropna().to_numpy() for _, d in op.groupby("group") if d["z_rel_A"].notna().sum() >= 2]
            if len(gs) >= 2:
                disc.append({"panel": "opening height (Fig 5d)", "comparison": "between electrolytes",
                             "statistic": "Kruskal-Wallis H", "value": float(kruskal(*gs)[0]),
                             "p_value": float(kruskal(*gs)[1]), "n": int(sum(len(x) for x in gs))})
        except Exception:
            pass
    D["disc"] = _w(pd.DataFrame(disc), src, "p5_discrimination.csv")
    osum = []
    if len(D["origin"]):
        o = D["origin"]
        for (g, mo, zn), d in o.groupby(["group", "motif", "zone"]):
            cnt = Counter(d["origin"])
            osum += [{"group": g, "motif": mo, "zone": zn, "origin": k, "n": v, "share": v / len(d)}
                     for k, v in cnt.items()]
        inner = o[(o["zone"] == "inner") & (o["motif"] == "O2-")]
        numbers["inner_O2-_origin"] = {k: int(v) for k, v in Counter(inner["origin"]).items()}
        inner_c = o[(o["zone"] == "inner") & (o["motif"] == "C (carbide)")]
        numbers["inner_C_origin"] = {k: int(v) for k, v in Counter(inner_c["origin"]).items()}
    D["origin_sum"] = _w(pd.DataFrame(osum), src, "p5d_origin_summary.csv")
    D["zsei_t"], D["jumps"] = zsei_t, jumps
    with open(os.path.join(src, "numbers.json"), "w", encoding="utf-8") as fh:
        json.dump(numbers, fh, indent=2, default=float)
    D["numbers"], D["decisions"] = numbers, decisions
    return D
