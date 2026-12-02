"""Per-case figure set (one folder per case under figures/cases/<case>/).

Fig01  kinetics and overall SEI composition     Fig02  layer-resolved inorganic / organic content
Fig03  final spatial distribution of species    Fig04  interfacial structure and passivation
Fig05  reaction hotspots and Li+ transport      Fig11  energy, kMC steps and solid SEI units

Panel designs follow the original sei_analyzer figures; every number now comes from the
trajectory analysis (source_data tables). Quantities the simulation did not record are shown as
'not recorded' instead of being estimated.
"""
from __future__ import annotations

import os

import matplotlib.colors as mcolors
import numpy as np
from matplotlib import colormaps
from matplotlib.patches import Patch

from .common import (CAT_COL, CAT_SHORT, CLASS_COL, FAMILY_COL, LAYER_COL, LAYER_LABEL, LAYERS,
                     TIER_COL, TIER_LABEL, TIER_POP, Source, case_frame, final_window, mark_steps,
                     no_data, quiet, safe, sp_label, step_times)
from .style import (FONT, figure, panel_label, save_figure, set_style)

T_LAB = "MD time (ps)"
Z_LAB = "Height above Li surface (Å)"
LINE_COLS = ["#3C5488", "#E64B35", "#00A087", "#4DBBD5", "#7E6148", "#F39B7F", "#8491B4",
             "#DC0000", "#91D1C2", "#B09C85"]
NOTES = ["All quantities computed from the MD trajectories of this case (sei_post source_data).",
         "Dashed grey verticals: end of an MD stage, i.e. where the simulator performed "
         "perturbation / NEB / kMC (structural jump without MD time).",
         "SEI top z_top = 95th percentile of SEI-product heights (organic and inorganic covalent "
         "fragments plus Li+ coordinated mainly by them); inner/middle/outer = thirds of [0, z_top].",
         "Charges in labels are dictionary assignments, not trajectory observables."]


def _top_line_plot(ax, d, cols_style):
    sid_order = (d.sort_values("t_ps").groupby("species_id")["count"].last()
                 .sort_values(ascending=False).index[:8])
    for k, sid in enumerate(sid_order):
        s = d[d["species_id"] == sid].sort_values("t_ps")
        r = s.iloc[0]
        ls = cols_style.get(r["class"], "-")
        ax.plot(s["t_ps"], s["count"], color=LINE_COLS[k % len(LINE_COLS)], lw=0.8, ls=ls,
                label=sp_label(sid, r["formula"], r["charge"]))
    return len(sid_order)


# =========================================================================== Fig01
def fig01(src, case, out):
    sp = case_frame(src("species_timeseries.csv"), case)
    lay = case_frame(src("layers_timeseries.csv"), case).sort_values("t_ps")
    steps = step_times(src, case)
    fig, ax = figure("double", 2, 2, row_height_in=2.25)
    a, b, c, d = ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1]
    for p, panel, styles, ylab in ((a, "inorganic", {"inorganic": "-", "gas": "--"},
                                    "Inorganic (solid) / gas (dashed) count"),
                                   (b, "organic", {"organic": "-", "intermediate": ":"},
                                    "Organic O (solid) / intermediate R (dotted) count")):
        dd = sp[sp["panel"] == panel] if len(sp) else sp
        mark_steps(p, steps)
        if dd.empty or not _top_line_plot(p, dd, styles):
            no_data(p, "no species of this kind")
        else:
            p.set_xlabel(T_LAB)
            p.set_ylabel(ylab)
            p.set_ylim(0, p.get_ylim()[1] * 1.45)
            p.legend(ncol=2, fontsize=FONT["annot"], loc="upper left", handlelength=1.6, frameon=False)
    if lay.empty:
        no_data(c, "no frames")
        no_data(d, "no frames")
    else:
        t = lay["t_ps"].to_numpy()
        u = lay[["units_I", "units_O", "units_R"]].to_numpy(float)
        tot = u.sum(1)
        ok = tot > 0
        fr = np.where(ok[:, None], u / np.maximum(tot, 1)[:, None] * 100, np.nan)
        mark_steps(c, steps)
        c.stackplot(t[ok], *fr[ok].T, colors=[CLASS_COL["inorganic"], CLASS_COL["organic"],
                                              CLASS_COL["intermediate"]], alpha=0.85, lw=0,
                    labels=["Inorganic I (units)", "Organic O (units)", "Intermediate R (units)"])
        ino = lay[[f"{L}_inorg" for L in LAYERS]].sum(1).to_numpy(float)
        org = lay[[f"{L}_org" for L in LAYERS]].sum(1).to_numpy(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            c.plot(t, 100 * ino / (ino + org), color="#111111", lw=0.8, ls="--",
                   label="Inorganic atoms in SEI (incl. Li$^+$)")
        c.set_ylim(0, 100)
        c.set_xlabel(T_LAB)
        c.set_ylabel("Share of SEI products (%)")
        c.legend(fontsize=FONT["annot"], loc="lower right", ncol=1, frameon=False)
        zt = lay["z_top_A"].to_numpy(float)
        mark_steps(d, steps)
        d.fill_between(t, 0, zt / 3, color=LAYER_COL["inner"], alpha=0.25, lw=0, label="Inner third")
        d.fill_between(t, zt / 3, 2 * zt / 3, color=LAYER_COL["middle"], alpha=0.25, lw=0, label="Middle third")
        d.fill_between(t, 2 * zt / 3, zt, color=LAYER_COL["outer"], alpha=0.25, lw=0, label="Outer third")
        d.plot(t, zt, color="#111111", lw=0.9, label="SEI top $z_{top}$ (= thickness)")
        d.set_xlabel(T_LAB)
        d.set_ylabel("Height above Li surface (Å)")
        d.set_ylim(bottom=0)
        d.legend(fontsize=FONT["annot"], loc="upper left")
    for p, l in zip((a, b, c, d), "abcd"):
        panel_label(p, l)
    save_figure(fig, out, f"{safe(case)}_Fig01_kinetics_composition",
                NOTES + ["Panels a/b: the 10 most abundant species of each kind (final, then peak count); "
                         "8 drawn. Panel c: unit shares exclude precursors and gases."])


# =========================================================================== Fig02
def fig02(src, case, out, final_ps):
    pf = case_frame(src("profiles_per_file.csv"), case)
    lay = case_frame(src("layers_timeseries.csv"), case).sort_values("t_ps")
    pfin = case_frame(src("profiles_final.csv"), case)
    steps = step_times(src, case)
    fig, ax = figure("double", 2, 2, row_height_in=2.25)
    a, b, c, d = ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1]
    zmax = float(np.nanmax(lay["z_top_A"])) + 8 if len(lay) and np.isfinite(lay["z_top_A"]).any() else 30
    if pf.empty:
        no_data(a, "no profiles")
    else:
        files = pf.groupby("file")["t_mid_ps"].first().sort_values()
        tm = files.to_numpy(float)
        edges = np.r_[tm[0] - (tm[1] - tm[0]) / 2 if tm.size > 1 else tm[0] - 1,
                      (tm[1:] + tm[:-1]) / 2, tm[-1] + (tm[-1] - tm[-2]) / 2 if tm.size > 1 else tm[0] + 1]
        zs = np.sort(pf["z_A"].unique())
        dz = zs[1] - zs[0]
        F = np.full((zs.size, tm.size), np.nan)
        for j, f in enumerate(files.index):
            s = pf[pf["file"] == f].groupby("z_A")[["inorg_nm3", "org_nm3"]].mean().reindex(zs)
            tot = (s["inorg_nm3"] + s["org_nm3"]).to_numpy()
            F[:, j] = np.where(tot > 1.0, s["inorg_nm3"].to_numpy() / np.maximum(tot, 1e-9), np.nan)
        m = (zs >= -3) & (zs <= zmax)
        cmap = colormaps["cividis"].copy()
        cmap.set_bad("#F2F2F2")
        im = a.pcolormesh(edges, np.r_[zs[m] - dz / 2, zs[m][-1] + dz / 2], np.ma.masked_invalid(F[m] * 100),
                          cmap=cmap, vmin=0, vmax=100, shading="flat", rasterized=True)
        if len(lay):
            a.plot(lay["t_ps"], lay["z_top_A"], color="white", lw=0.7, label="$z_{top}$")
        cb = fig.colorbar(im, ax=a, pad=0.01, fraction=0.05)
        cb.set_label("Inorganic share of SEI atoms (%)", fontsize=FONT["tick"])
        cb.ax.tick_params(labelsize=FONT["tick"], width=0.4, length=2)
        a.set_xlabel(T_LAB)
        a.set_ylabel(Z_LAB)
    if lay.empty:
        no_data(b, "no frames")
        no_data(c, "no frames")
    else:
        mark_steps(b, steps)
        for L in LAYERS:
            i, o = lay[f"{L}_inorg"].to_numpy(float), lay[f"{L}_org"].to_numpy(float)
            with np.errstate(invalid="ignore", divide="ignore"):
                b.plot(lay["t_ps"], 100 * i / (i + o), color=LAYER_COL[L], lw=0.9, label=f"{LAYER_LABEL[L]}: inorganic")
                b.plot(lay["t_ps"], 100 * o / (i + o), color=LAYER_COL[L], lw=0.6, ls=":", label=f"{LAYER_LABEL[L]}: organic")
        b.set_ylim(-2, 128)
        b.set_yticks([0, 25, 50, 75, 100])
        b.set_xlabel(T_LAB)
        b.set_ylabel("Atom share within layer (%)")
        b.legend(fontsize=FONT["annot"] - 0.5, ncol=3, loc="upper center", frameon=False, handlelength=1.4)
        fw = final_window(lay, window_ps=final_ps)
        xs = np.arange(4)
        ino = [fw[f"{L}_inorg"].mean() for L in LAYERS]
        org = [fw[f"{L}_org"].mean() for L in LAYERS]
        ino.append(sum(ino))
        org.append(sum(org))
        tot = np.array(ino) + np.array(org)
        pi = np.where(tot > 0, 100 * np.array(ino) / np.maximum(tot, 1e-9), np.nan)
        c.bar(xs, pi, 0.6, color=CLASS_COL["inorganic"], label="Inorganic (incl. Li$^+$)")
        c.bar(xs, 100 - pi, 0.6, bottom=pi, color=CLASS_COL["organic"], label="Organic (incl. Li$^+$)")
        for x, v, n in zip(xs, pi, tot):
            if np.isfinite(v):
                c.text(x, 101, f"{n:.0f} atoms", ha="center", va="bottom", fontsize=FONT["annot"])
        c.set_xticks(xs)
        c.set_xticklabels(["Inner", "Middle", "Outer", "Whole SEI"])
        c.set_ylim(0, 112)
        c.set_ylabel(f"Atom share, last {final_ps:.0f} ps (%)")
        c.legend(fontsize=FONT["annot"], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.13))
    if pfin.empty:
        no_data(d, "no final profile")
    else:
        s = pfin[(pfin["z_A"] >= -3) & (pfin["z_A"] <= zmax)]
        d.plot(100 * s["f_inorg"], s["z_A"], color=CLASS_COL["inorganic"], lw=0.9, marker="o", ms=2,
               label="Inorganic")
        d.plot(100 * (1 - s["f_inorg"]), s["z_A"], color=CLASS_COL["organic"], lw=0.9, ls="--", marker="s",
               ms=2, label="Organic")
        zt = float(s["z_top_A"].iloc[0])
        if np.isfinite(zt):
            for zz, ls in ((zt / 3, ":"), (2 * zt / 3, ":"), (zt, "--")):
                d.axhline(zz, color="#777777", lw=0.4, ls=ls)
        d.set_xlim(-3, 103)
        d.set_xlabel(f"Share of SEI atoms at height z, last {final_ps:.0f} ps (%)")
        d.set_ylabel(Z_LAB)
        d.legend(fontsize=FONT["annot"], loc="upper right")
    for p, l in zip((a, b, c, d), "abcd"):
        panel_label(p, l)
    save_figure(fig, out, f"{safe(case)}_Fig02_layer_composition",
                NOTES + ["Panel a: one column per MD file (file-averaged profile); grey = fewer than 1 SEI "
                         "atom nm^-3 at that height.", "Panel d: heights with < 3 SEI atoms in total "
                         "are left blank."])


# =========================================================================== Fig03
def _layer_of(z, zt):
    if not np.isfinite(zt):
        return "above"
    return "inner" if z < zt / 3 else "middle" if z < 2 * zt / 3 else "outer" if z <= zt else "above"


def fig03(src, case, out):
    ff = case_frame(src("final_fragments.csv"), case)
    fl = case_frame(src("final_li.csv"), case)
    fig, ax = figure("double", 2, 2, row_height_in=2.5)
    a, b, c, d = ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1]
    if ff.empty:
        for p in (a, b, c, d):
            no_data(p, "no final frame")
        save_figure(fig, out, f"{safe(case)}_Fig03_final_spatial", NOTES)
        return
    zt = float(ff["z_top_A"].iloc[0])
    sei = ff[~ff["class"].isin(["precursor"])]
    atoms = sei.groupby("species_id")["n_atoms"].sum().sort_values(ascending=False)
    top = list(atoms.index[:14])
    med = sei[sei["species_id"].isin(top)].groupby("species_id")["z_A"].median().sort_values()
    order = list(med.index)
    zmax = max(np.nanmax(ff["z_A"]) if len(ff) else 30, zt if np.isfinite(zt) else 0) + 2
    for p, orient in ((a, "v"),):
        if np.isfinite(zt):
            for L, lo, hi in (("inner", 0, zt / 3), ("middle", zt / 3, 2 * zt / 3), ("outer", 2 * zt / 3, zt)):
                p.axvspan(lo, hi, color=LAYER_COL[L], alpha=0.12, lw=0, label=f"{LAYER_LABEL[L]} SEI")
        rng = np.random.default_rng(1)
        for y, sid in enumerate(order):
            s = sei[sei["species_id"] == sid]
            col = CLASS_COL.get(s["class"].iloc[0], "#777777")
            z = s["z_A"].to_numpy()
            if z.size >= 3:
                p.boxplot(z, positions=[y], vert=False, widths=0.55, showfliers=False, manage_ticks=False,
                          patch_artist=True, boxprops=dict(fc=mcolors.to_rgba(col, 0.25), ec=col, lw=0.5),
                          medianprops=dict(color="#222222", lw=0.6), whiskerprops=dict(color=col, lw=0.5),
                          capprops=dict(color=col, lw=0.5))
            p.scatter(z, y + rng.uniform(-0.18, 0.18, z.size), s=4, color=col, lw=0, zorder=3)
        p.set_yticks(range(len(order)))
        p.set_yticklabels([sp_label(s, *sei[sei["species_id"] == s][["formula", "charge"]].iloc[0])
                           for s in order], fontsize=FONT["annot"])
        p.set_xlim(-3, zmax)
        p.set_xlabel("Fragment centre height (Å)")
        p.legend(fontsize=FONT["annot"], loc="lower right")
    bins = np.arange(-4, zmax + 2, 2.0)
    cent = 0.5 * (bins[1:] + bins[:-1])
    left = np.zeros(cent.size)
    cols = LINE_COLS
    for k, sid in enumerate(list(atoms.index[:10])):
        s = sei[sei["species_id"] == sid]
        h, _ = np.histogram(s["z_A"], bins, weights=s["n_atoms"])
        b.barh(cent, h, 1.7, left=left, color=cols[k % len(cols)], lw=0,
               label=sp_label(sid, s["formula"].iloc[0], s["charge"].iloc[0]))
        left += h
    if np.isfinite(zt):
        b.axhline(zt, color="#333333", lw=0.5, ls="--")
    b.set_ylim(-4, zmax + 2)
    b.set_xlabel("Atoms per 2 Å slice")
    b.set_ylabel(Z_LAB)
    b.legend(fontsize=FONT["annot"], ncol=2, loc="upper right")
    st_order = [("metal", "Metallic Li (mobile)"), ("Li+_inorganic", "Li$^+$ inorganic shell"),
                ("Li+_organic", "Li$^+$ organic shell"), ("Li+_solvated", "Li$^+$ solvated"),
                ("Li_other", "Li, no anion partner")]
    from .style import COLORS
    left = np.zeros(cent.size)
    for stn, lab in st_order:
        z = fl[fl["state"] == stn]["z_A"] if len(fl) else []
        h, _ = np.histogram(z, bins)
        if h.sum():
            c.barh(cent, h, 1.7, left=left, color=COLORS["li_state"].get(stn, "#999999"), lw=0, label=lab)
            left += h
    if np.isfinite(zt):
        c.axhline(zt, color="#333333", lw=0.5, ls="--")
    c.set_ylim(-4, zmax + 2)
    c.set_xlabel("Li atoms per 2 Å slice (fixed substrate excluded)")
    c.set_ylabel(Z_LAB)
    c.legend(fontsize=FONT["annot"], loc="upper right")
    sel = [s for s in atoms.index if sei[sei["species_id"] == s]["class"].iloc[0] != "gas"][:12]
    left = np.zeros(len(sel))
    for L in ("inner", "middle", "outer", "above"):
        v = []
        for sid in sel:
            s = sei[sei["species_id"] == sid]
            lab = [_layer_of(z, zt) for z in s["z_A"]]
            v.append(100 * np.mean([x == L for x in lab]))
        d.barh(range(len(sel)), v, 0.62, left=left, color=LAYER_COL[L], lw=0, label=LAYER_LABEL[L])
        left += np.array(v)
    d.set_yticks(range(len(sel)))
    d.set_yticklabels([sp_label(s, *sei[sei["species_id"] == s][["formula", "charge"]].iloc[0]) for s in sel],
                      fontsize=FONT["annot"])
    d.invert_yaxis()
    d.set_xlim(0, 100)
    d.set_xlabel("Fragments in layer (%)")
    d.legend(fontsize=FONT["annot"], ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    for p, l in zip((a, b, c, d), "abcd"):
        panel_label(p, l)
    save_figure(fig, out, f"{safe(case)}_Fig03_final_spatial",
                NOTES + ["Final frame of the case. Boxes: median and quartiles of fragment-centre heights; "
                         "dots: individual fragments."])


# =========================================================================== Fig04
def fig04(src, case, out):
    pfin = case_frame(src("profiles_final.csv"), case)
    lay = case_frame(src("layers_timeseries.csv"), case).sort_values("t_ps")
    steps = step_times(src, case)
    fig, ax = figure("double", 2, 2, row_height_in=2.25)
    a, b, c, d = ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1]
    if pfin.empty:
        no_data(a, "no final profile")
        no_data(b, "no final profile")
    else:
        zt = float(pfin["z_top_A"].iloc[0])
        zmax = (zt if np.isfinite(zt) else 20) + 12
        s = pfin[(pfin["z_A"] >= -6) & (pfin["z_A"] <= zmax)]
        for col, lab, c_, ls in (("rho_total", "Total", "#111111", "-"),
                                 ("rho_inorganic", "Inorganic fragments", CLASS_COL["inorganic"], "-"),
                                 ("rho_organic", "Organic fragments", CLASS_COL["organic"], "--"),
                                 ("rho_precursor", "Intact electrolyte", CLASS_COL["precursor"], ":"),
                                 ("rho_li", "Li (all)", "#7E6148", "-.")):
            a.plot(s[col], s["z_A"], color=c_, ls=ls, lw=0.8, label=lab)
        if np.isfinite(zt):
            a.axhspan(0, zt, color="#3C5488", alpha=0.05, lw=0)
            a.axhline(zt, color="#555555", lw=0.4, ls="--")
        a.set_xlabel("Mass density (g cm$^{-3}$)")
        a.set_ylabel(Z_LAB)
        a.legend(fontsize=FONT["annot"], loc="upper right")
        b.plot(s["li_anode_nm3"], s["z_A"], color="#DC0000", lw=0.9, label="Anode-origin Li (tag 1)")
        b.plot(s["li_salt_nm3"], s["z_A"], color="#3C5488", lw=0.9, label="Salt-origin Li (tag 0)")
        if np.isfinite(zt):
            txt = []
            for L, lo, hi in (("Inner", -np.inf, zt / 3), ("Middle", zt / 3, 2 * zt / 3), ("Outer", 2 * zt / 3, zt)):
                m = (pfin["z_A"] >= lo) & (pfin["z_A"] < hi)
                an, sa = pfin.loc[m, "li_anode_nm3"].sum(), pfin.loc[m, "li_salt_nm3"].sum()
                txt.append(f"{L}: {100 * an / (an + sa):.0f} %" if an + sa > 0 else f"{L}: n/a")
                b.axhline(hi, color="#999999", lw=0.4, ls=":")
            b.text(0.97, 0.55, "Anode-origin share of\nmobile Li in layer\n" + "\n".join(txt),
                   transform=b.transAxes, ha="right", va="top", fontsize=FONT["annot"])
        b.set_xlabel("Mobile non-metallic Li (nm$^{-3}$)")
        b.set_ylabel(Z_LAB)
        b.legend(fontsize=FONT["annot"], loc="upper right")
    if lay.empty:
        no_data(c, "no frames")
        no_data(d, "no frames")
    else:
        mark_steps(c, steps)
        c.plot(lay["t_ps"], lay["d_min_precursor_A"], color="#00A087", lw=0.9,
               label="Lowest intact-electrolyte atom")
        c.plot(lay["t_ps"], lay["anode_li_front_A"], color="#DC0000", lw=0.9, ls="-.",
               label="Anode-origin Li front (90th pct.)")
        c.plot(lay["t_ps"], lay["z_top_A"], color="#111111", lw=0.6, ls="--", label="SEI top $z_{top}$")
        c.set_xlabel(T_LAB)
        c.set_ylabel("Height above Li surface (Å)")
        c.legend(fontsize=FONT["annot"], loc="best")
        mark_steps(d, steps)
        d.plot(lay["t_ps"], lay["li_motif_F"], color="#00A087", lw=0.9, label="Li$^+$ with inorganic F only")
        d.plot(lay["t_ps"], lay["li_motif_O"], color="#882E55", lw=0.9, label="Li$^+$ with inorganic O only")
        d.plot(lay["t_ps"], lay["li_motif_FO"], color="#7A5BA6", lw=1.1, label="Li$^+$ with F and O (mixed)")
        d2 = d.twinx()
        d2.spines["right"].set_visible(True)
        d2.plot(lay["t_ps"], lay["max_cluster"], color="#E69F00", lw=0.7, ls="--")
        d2.set_ylim(0, max(float(np.nanmax(lay["max_cluster"])), 1.0) * 1.15)
        d2.set_ylabel("Largest Li–anion inorganic cluster (atoms)", color="#B07800", fontsize=FONT["label"])
        d2.tick_params(axis="y", colors="#B07800", labelsize=FONT["tick"])
        d.set_xlabel(T_LAB)
        d.set_ylabel("Li$^+$ count")
        d.legend(fontsize=FONT["annot"], loc="upper left")
    for p, l in zip((a, b, c, d), "abcd"):
        panel_label(p, l)
    save_figure(fig, out, f"{safe(case)}_Fig04_interface",
                NOTES + ["a, b: final window (last MD files covering the final_window_ps of the case).",
                         "d: Li+ classified by the elements of its INORGANIC first-shell partners "
                         "(cut-offs li_coord_cutoffs)."])


# =========================================================================== Fig05
def fig05(src, case, out):
    ev = case_frame(src("events.csv"), case)
    lay = case_frame(src("layers_timeseries.csv"), case)
    msd = case_frame(src("msd.csv"), case)
    dif = case_frame(src("diffusion.csv"), case)
    ions = case_frame(src("li_ions.csv"), case)
    fig, ax = figure("double", 2, 2, row_height_in=2.3)
    a, b, c, d = ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1]
    if ev.empty:
        no_data(a, "no reaction events")
        no_data(b, "no reaction events")
    else:
        cats = [k for k in CAT_COL if k in set(ev["category"])]
        bins = np.linspace(min(-2, ev["z_rel_A"].min()), ev["z_rel_A"].max() + 1, 16)
        a.hist([ev[ev["category"] == k]["z_rel_A"] for k in cats], bins=bins, stacked=True,
               color=[CAT_COL[k] for k in cats], label=cats, lw=0)
        zt = float(lay["z_top_A"].iloc[-1]) if len(lay) else np.nan
        if np.isfinite(zt):
            for zz in (zt / 3, 2 * zt / 3, zt):
                a.axvline(zz, color="#555555", lw=0.4, ls=":")
        a.set_xlabel("Event height above Li surface (Å)")
        a.set_ylabel("Elementary events")
        a.set_ylim(0, a.get_ylim()[1] * 1.6)
        a.legend(fontsize=FONT["annot"], loc="upper right", ncol=2, frameon=False)
        g = ev.groupby("category")[["n_li_ion", "n_li_metal"]].mean().reindex(cats)
        n = ev.groupby("category").size().reindex(cats)
        y = np.arange(len(cats))
        b.barh(y - 0.19, g["n_li_ion"], 0.36, color="#4DBBD5", label="Li$^+$ within 2.45 Å")
        b.barh(y + 0.19, g["n_li_metal"], 0.36, color="#7E6148", label="metallic Li within 2.85 Å")
        b.set_yticks(y)
        b.set_yticklabels([f"{k} (n={n[k]})" for k in cats], fontsize=FONT["annot"])
        b.invert_yaxis()
        b.set_xlabel("Li around the reacting atoms (mean per event)")
        b.legend(fontsize=FONT["annot"], loc="lower right")
    if msd.empty:
        no_data(c, "no transport trajectory")
        no_data(d, "no transport trajectory")
    else:
        Dl = dif.groupby("population")["D_cm2_s"].mean() if len(dif) else {}
        for pop, col, ls, lw in ((TIER_POP["G3"], TIER_COL["G3"], "-", 0.9), (TIER_POP["G2"], TIER_COL["G2"], "-", 0.9),
                                 (TIER_POP["G1"], TIER_COL["G1"], "-", 0.9), (TIER_POP["G0"], TIER_COL["G0"], "--", 0.9),
                                 ("active Li+ (G1-G3)", "#111111", "-", 1.3), ("Li+ all", "#666666", ":", 1.0)):
            s = msd[msd["population"] == pop].sort_values("lag_ps")
            if s.empty:
                continue
            lab = pop.replace("Li+", "Li$^+$")
            if pop in Dl:
                lab += f"  D={Dl[pop]:.1e}"
            c.plot(s["lag_ps"], s["msd_A2"], color=col, ls=ls, lw=lw, label=lab)
        c.set_xscale("log")
        c.set_yscale("log")
        c.set_xlabel("Lag time (ps)")
        c.set_ylabel("MSD (Å$^2$)")
        c.legend(fontsize=FONT["annot"] - 0.5, loc="upper left")
        if ions.empty:
            no_data(d, "no Li+ in transport frame")
        else:
            lays = [L for L in ("inner SEI", "middle SEI", "outer SEI", "above SEI") if L in set(ions["layer"])]
            x = np.arange(len(lays))
            bottom = np.zeros(len(lays))
            for t_ in ("G3", "G2", "G1", "G0"):
                v = np.array([100 * np.mean(ions[ions["layer"] == L]["tier"] == t_) for L in lays])
                d.bar(x, v, 0.55, bottom=bottom, color=TIER_COL[t_], lw=0, label=TIER_LABEL[t_],
                      hatch="////" if t_ == "G0" else None, edgecolor="white" if t_ == "G0" else None)
                bottom += v
            d.set_xticks(x)
            d.set_xticklabels([f"{L}\n(n={int((ions['layer'] == L).sum())})" for L in lays])
            d.set_ylim(0, 100)
            d.set_ylabel("Share of mobile Li$^+$ at $t_0$ (%)")
            d2 = d.twinx()
            d2.spines["right"].set_visible(True)
            Dact = [Dl.get(f"active | {L}", np.nan) if len(Dl) else np.nan for L in lays]
            d2.plot(x, Dact, "D-", color="#111111", ms=3, lw=0.7, label="D, active Li$^+$")
            d2.set_yscale("log")
            d2.set_ylabel("D, active Li$^+$ (cm$^2$ s$^{-1}$)", fontsize=FONT["label"])
            d.legend(fontsize=FONT["annot"], loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.14))
    for p, l in zip((a, b, c, d), "abcd"):
        panel_label(p, l)
    save_figure(fig, out, f"{safe(case)}_Fig05_hotspots_transport",
                NOTES + ["a, b: elementary covalent events detected between consecutive analysed frames; "
                         "classes from rule-based classification (export.event_category).",
                         "c, d: transport_unwrapped.extxyz. G0 = mobile Li+ with inorganic first shell "
                         ">= pin_inorg_frac of the time AND maximum displacement < pin_span_A; G1/G2/G3 = "
                         "remaining (active) Li+ split at the 35th/75th percentile of their own D "
                         "(descriptive split: the D ordering of G1<G2<G3 holds by construction).",
                         "D: slope of MSD in the fit window / 6; alpha < 1 means sub-diffusive."])


# =========================================================================== Fig11
def fig11_md(src, case, out):
    """Pure MD case: no kMC, no stage boundaries. a energy per frame, b cumulative reaction events,
    c solid SEI units, d reaction events per 50 ps."""
    en = case_frame(src("energy.csv"), case).sort_values("t_ps")
    ev = case_frame(src("events.csv"), case)
    su = case_frame(src("solid_units.csv"), case).sort_values("t_ps")
    fig, ax = figure("double", 2, 2, row_height_in=2.35)
    a, b, c, d = ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1]
    if en.empty or en["energy_eV"].isna().all():
        no_data(a, "no frame energies in the trajectory headers")
    else:
        e = en.dropna(subset=["energy_eV"])
        a.plot(e["t_ps"], e["energy_eV"], color="#8491B4", lw=0.3, alpha=0.6, label="every frame")
        ea_ = src("energy_alignment.csv")
        ea_ = ea_[ea_["case"] == case] if len(ea_) else ea_
        a.set_title("energy basis: " + (f"{ea_['target_basis'].iloc[0]} (stored {ea_['stored_basis'].iloc[0]}"
                    + (f", shifted {ea_['applied_shift_eV'].iloc[0]:+.1f} eV" if ea_['method'].iloc[0] not in
                       ("none", "missing") else "") + ")" if len(ea_) else "stored"), fontsize=5.5, loc="left")
        k = max(1, int(round(len(e) / 200)))
        a.plot(e["t_ps"], e["energy_eV"].rolling(k * 5, center=True, min_periods=1).mean(), color="#3C5488",
               lw=0.9, label="running mean")
        a.set_xlabel(T_LAB)
        a.set_ylabel("Potential energy (eV)")
        a.legend(fontsize=FONT["annot"], loc="best")
    fwd = ev[(ev.get("reversal", 0) == 0) & (ev["kind"] != "round_jump")] if len(ev) else ev
    if fwd.empty:
        no_data(b, "no reaction events")
        no_data(d, "no reaction events")
    else:
        t = np.sort(fwd["t_ps"].to_numpy(float))
        b.step(t, np.arange(1, len(t) + 1), where="post", color="#3C5488", lw=0.9)
        b.set_xlabel(T_LAB)
        b.set_ylabel("Cumulative reaction events")
        tmax = float(en["t_ps"].max()) if len(en) else float(t.max())
        bins = np.arange(0, tmax + 50, 50)
        h, _ = np.histogram(t, bins)
        d.bar(0.5 * (bins[1:] + bins[:-1]), h, width=45, color="#8FA6C8", lw=0)
        d.set_xlabel(T_LAB)
        d.set_ylabel("Reaction events per 50 ps")
    if su.empty:
        no_data(c, "no SEI units")
    else:
        fams = [col for col in su.columns if col not in ("group", "case", "t_ps", "n_units")]
        ok = su["n_units"] > 0
        c.stackplot(su.loc[ok, "t_ps"], *[su.loc[ok, f].fillna(0) for f in fams], colors=FAMILY_COL[:len(fams)],
                    labels=fams, lw=0)
        c.set_ylim(0, 1)
        c.set_xlabel(T_LAB)
        c.set_ylabel("Fraction of solid SEI units")
        c.legend(fontsize=FONT["annot"], ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    for p_, l in zip((a, b, c, d), "abcd"):
        panel_label(p_, l)
    save_figure(fig, out, f"{safe(case)}_Fig11_energy_md", [
        "Pure MLFF-MD case (no kMC, no stage boundaries). All quantities from the MD trajectory of this case "
        "(sei_post source_data).",
        "a: potential energy of every frame from the extxyz headers and its running mean.",
        "b, d: elementary reaction events detected in the trajectory (events undone within the flicker window "
        "excluded): cumulative number and number per 50 ps of MD time.",
        "c: units = covalent fragments, families by graph.solid_family (formula rules); precursors and gases excluded.",
        "Charges in labels are dictionary assignments, not trajectory observables."])


def fig11(src, case, out):
    ef = case_frame(src("energy_per_file.csv"), case)
    mr = case_frame(src("md_rounds.csv"), case)
    km = case_frame(src("kmc_events.csv"), case)
    ch = case_frame(src("kmc_channels.csv"), case)
    su = case_frame(src("solid_units.csv"), case).sort_values("t_ps")
    steps = step_times(src, case)
    fig, ax = figure("double", 2, 2, row_height_in=2.35)
    a, b, c, d = ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1]
    if ef.empty:
        no_data(a, "no frame energies in the trajectory headers")
    else:
        tm = 0.5 * (ef["t_start_ps"] + ef["t_end_ps"])
        w = 0.35 * (ef["t_end_ps"] - ef["t_start_ps"]).clip(lower=0.1)
        for x, ww, r in zip(tm, w, ef.itertuples()):
            a.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
                (x - ww / 2, r.E_mean_eV - r.E_std_eV), ww, 2 * r.E_std_eV, fc="#8491B4", ec="none", alpha=0.45))
            a.plot([x, x], [r.E_min_eV, r.E_max_eV], color="#8491B4", lw=0.4)
        a.plot(tm, ef["E_mean_eV"], "o-", color="#3C5488", ms=2.2, lw=0.6, label="MD file: mean ± s.d.")
        ea_ = src("energy_alignment.csv")
        ea_ = ea_[ea_["case"] == case] if len(ea_) else ea_
        if len(ea_) and ea_["method"].iloc[0] not in ("none", "missing"):
            a.set_title(f"energy basis {ea_['target_basis'].iloc[0]}: stored {ea_['stored_basis'].iloc[0]} shifted "
                        f"{ea_['applied_shift_eV'].iloc[0]:+.1f} eV ({ea_['method'].iloc[0]}; Fig17)", fontsize=5.5,
                        loc="left")
        if len(mr) and mr["E_ref_eV"].notna().any():
            m = mr.dropna(subset=["E_ref_eV", "time_md_ps"]).sort_values("time_md_ps")
            a.step(m["time_md_ps"], m["E_ref_eV"], where="post", color="#DC0000", lw=0.9,
                   label="$E_{ref}$, 0 K quench (simulator log)")
        mark_steps(a, steps)
        a.set_xlabel(T_LAB)
        a.set_ylabel("Potential energy (eV)")
        a.legend(fontsize=FONT["annot"], loc="best")
    if km.empty:
        no_data(b, "no kMC events recorded")
        no_data(d, "no kMC events recorded")
    else:
        km = km.sort_values("event")
        x = np.arange(len(km))
        cols = [CAT_COL.get(k, "#999999") for k in km["category"]]
        b.bar(x, km["dE_eV"], 0.6, color=cols, lw=0)
        b.axhline(0, color="#333333", lw=0.4)
        b2 = b.twinx()
        b2.spines["right"].set_visible(True)
        b2.plot(x, np.cumsum(km["dE_eV"].fillna(0)), "D--", color="#882E55", ms=2.5, lw=0.7)
        b2.set_ylabel("Cumulative $\\Delta E$ (eV)", color="#882E55", fontsize=FONT["label"])
        b2.tick_params(axis="y", colors="#882E55", labelsize=FONT["tick"])
        b.set_xticks(x)
        b.set_xticklabels([f"#{int(e)}" for e in km["event"]])
        b.set_xlabel("kMC event")
        b.set_ylabel("$\\Delta E$ of selected channel (eV)")
        hs = [Patch(color=CAT_COL.get(k, "#999999"), label=k) for k in dict.fromkeys(km["category"])]
        b.legend(handles=hs, fontsize=FONT["annot"], loc="lower left")
        if len(ch):
            for k, s in enumerate(km["stage"]):
                cc = ch[(ch["stage"] == s) & (ch["selected"] == 0)]
                d.scatter(np.full(len(cc), k + 1), cc["barrier_eV"], s=5, color="#BBBBBB", lw=0, zorder=1)
        norm = mcolors.TwoSlopeNorm(vmin=min(km["dE_eV"].min(), -1e-3), vcenter=0,
                                    vmax=max(km["dE_eV"].max(), 1e-3))
        sc = d.scatter(x + 1, km["barrier_eV"], c=km["dE_eV"], cmap="coolwarm", norm=norm, s=22,
                       edgecolors="#222222", linewidths=0.4, zorder=3)
        cb = fig.colorbar(sc, ax=d, pad=0.01, fraction=0.05)
        cb.set_label("$\\Delta E$ (eV)", fontsize=FONT["tick"])
        cb.ax.tick_params(labelsize=FONT["tick"], width=0.4, length=2)
        for xi, r in zip(x + 1, km.itertuples()):
            if r.category == "no covalent change":
                continue
            d.annotate(CAT_SHORT.get(r.category, r.category), (xi, r.barrier_eV), xytext=(0, 5),
                       textcoords="offset points", ha="center", fontsize=FONT["annot"] - 0.5)
        d.set_xticks(x + 1)
        d.set_xticklabels([f"#{int(e)}" for e in km["event"]])
        d.set_xlabel("kMC event")
        d.set_ylabel("NEB barrier (eV)")
        d.scatter([], [], s=5, color="#BBBBBB", label="other valid channels of the stage")
        d.legend(fontsize=FONT["annot"], loc="upper right")
    if su.empty:
        no_data(c, "no SEI units")
    else:
        fams = [col for col in su.columns if col not in ("group", "case", "t_ps", "n_units")]
        ok = su["n_units"] > 0
        c.stackplot(su.loc[ok, "t_ps"], *[su.loc[ok, f].fillna(0) for f in fams], colors=FAMILY_COL[:len(fams)],
                    labels=fams, lw=0)
        mark_steps(c, steps, label=False)
        c.set_ylim(0, 1)
        c.set_xlabel(T_LAB)
        c.set_ylabel("Fraction of solid SEI units")
        c.legend(fontsize=FONT["annot"], ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    for p, l in zip((a, b, c, d), "abcd"):
        panel_label(p, l)
    save_figure(fig, out, f"{safe(case)}_Fig11_energy_kmc",
                NOTES + ["a: frame energies from the extxyz headers; E_ref from evolution_summary.json "
                         "(md_round records). Nothing is interpolated or estimated.",
                         "b, d: barrier/dE of the selected channel (evolution_summary.json kmc_event) and all "
                         "valid channels (neb_paths/stage_*_channels.json). Reaction class = covalent change "
                         "observed between the last frame of the stage and the first frame of the next "
                         "stage ('no covalent change' if none).",
                         "c: units = covalent fragments, families by graph.solid_family (formula rules); "
                         "precursors and gases excluded."])


def draw(source, out, cfg=None):
    set_style((cfg or {}).get("dpi", 600))
    quiet()
    src = Source(source)
    ts = src("timeseries.csv")
    if ts.empty:
        print("[skip] per-case figures: no timeseries.csv")
        return
    final_ps = float(((cfg or {}).get("windows") or {}).get("final_window_ps", 20.0))
    import matplotlib.pyplot as plt
    from .fig_case_energy import fig_energy_pair          # v6.14: MD + kMC (D3 shifted) vs clear MD energy
    dirs = (cfg or {}).get("_case_dirs") or {}
    modes = (cfg or {}).get("_case_modes") or {}
    for case in ts["case"].unique():
        d = os.path.join(out, "cases", safe(dirs.get(case, case)))
        f11 = fig11_md if modes.get(case) == "MD" else fig11
        extra_ = ((fig_energy_pair, (cfg or {},)),) if modes.get(case) != "MD" else ()
        for fn, args in ((fig01, ()), (fig02, (final_ps,)), (fig03, ()), (fig04, ()), (fig05, ()), (f11, ())) + extra_:
            try:
                fn(src, case, d, *args)
            except Exception as exc:          # one broken case must not stop the batch
                import traceback
                print(f"[FAIL] {fn.__name__} {case}: {exc}\n{traceback.format_exc()}")
            plt.close("all")
