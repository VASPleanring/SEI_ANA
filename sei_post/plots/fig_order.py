"""Figures of the interphase-aware order analysis (order_bop v6.6), from figures/source_data/order_*.csv.

Fig14A_anion_shells        Li shells around F- and O2- (final window): polyhedron classes, CN, ordering index S
Fig14B_bond_angles         Li-X-Li angle distributions vs ideal polyhedra and random shells (final window)
Fig14C_order_time          classified-ordered fraction and mean S of the shells vs MD time
Fig14D_li_sublattice       Li sublattice qbar6 and bcc fraction vs height above the Li surface (final window)
Fig14E_coherent_domains    orientation-coherent anion domains vs time; d6 of shell pairs sharing a Li
FigS_order_validation      reference self-test, strained-bcc control, sensitivity to the shell radius and d6
Means over the cases of each electrolyte with a smoothed band (+-1 SD over cases).
"""
from __future__ import annotations

import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..clock import fwd, inv
from .fig_ensemble import _mean_band
from .style import glab, group_color, ordered_groups, save_figure, set_style, style_axes

MM = 1 / 25.4
GROUP_COLS = {"octahedral": "#2B4C9B", "cubic": "#C23B2B", "tetrahedral": "#E5A33A", "other polyhedra": "#3FA7C9",
              "disordered": "#BDBDBD", "low CN": "#E8E8E8", "high CN": "#9E9E9E", "unassigned": "#F2F2F2"}
SHELL_COLS = ["frac_octahedral", "frac_cubic", "frac_tetrahedral", "frac_other_polyhedra", "frac_disordered",
              "frac_low_CN", "frac_high_CN", "frac_unassigned"]
ANION = {"F": "F$^-$ (Li$_n$F shells)", "O": "O$^{2-}$ (Li$_n$O shells)"}


def _read(src, name):
    for p in (os.path.join(src, name), os.path.join(src, name + ".gz")):
        if os.path.isfile(p):
            return pd.read_csv(p)
    return pd.DataFrame()


def _nodata(ax, txt="no data"):
    ax.text(0.5, 0.5, txt, ha="center", va="center", transform=ax.transAxes, fontsize=6, color="#777777")
    ax.set_xticks([])
    ax.set_yticks([])


def _band(ax, df, groups, col, grid, sigma=1.5):
    hit = False
    for gi, g in enumerate(groups):
        curves = [(f.sort_values("t_ps")["t_ps"].to_numpy(float), f.sort_values("t_ps")[col].to_numpy(float))
                  for _, f in df[df["group"] == g].groupby("case")]
        curves = [c for c in curves if np.isfinite(c[1]).any()]
        res = _mean_band(curves, grid, sigma=sigma) if curves else None
        if res is None:
            continue
        m, s, _n, _ = res
        ok = np.isfinite(m)
        c = group_color(g, gi)
        ax.plot(grid[ok], m[ok], color=c, lw=1.0, label=f"{glab(g)} (n={len(curves)})")
        ax.fill_between(grid[ok], (m - s)[ok], (m + s)[ok], color=c, alpha=0.18, lw=0)
        hit = True
    return hit


def figure_order(out, cfg, groups_in):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.simplefilter("ignore", UserWarning)
        return _figs(out, cfg)


def _figs(out, cfg):
    src = os.path.join(out, "source_data")
    sh, ss, li, lis = (_read(src, n) for n in ("order_shells.csv", "order_shell_sites.csv",
                                                "order_li_sublattice.csv", "order_li_sites.csv"))
    dom, d6, bad = _read(src, "order_domains.csv"), _read(src, "order_d6_links.csv"), _read(src, "order_bond_angles.csv")
    st, ctl, sens = (_read(src, n) for n in ("order_reference_selftest.csv", "order_bcc_control.csv",
                                             "order_shell_sensitivity.csv"))
    if sh.empty and li.empty:
        print("[order] no order tables: run the 'order' step first")
        return []
    groups = ordered_groups(sorted(set(sh["group"]) | set(li["group"])), cfg.get("group_order") or [])
    tmax = float(max(sh["t_ps"].max() if len(sh) else 0, li["t_ps"].max() if len(li) else 0))
    edges = np.asarray(cfg.get("_stage_edges") or np.linspace(0, tmax, 5), float)
    t_fin = edges[-2] if len(edges) > 2 else 0.0
    grid = inv(np.linspace(0, fwd(tmax), 60))           # v6.25: clock axis
    set_style(cfg.get("dpi", 600))
    stems = []

    # ---- Fig14A anion shells
    fig, ax = plt.subplots(2, 2, figsize=(177.8 * MM, 110 * MM))
    fsh = sh[(sh["t_ps"] >= t_fin) & (sh["layer"] == "all")]
    for k, a in enumerate(("F", "O")):
        A = ax[0, k]
        style_axes(A)
        d = fsh[fsh["anion"] == a]
        if d.empty:
            _nodata(A)
        else:
            y = np.arange(len(groups))
            left = np.zeros(len(groups))
            for col in SHELL_COLS:
                v = np.array([d[d["group"] == g][col].mean() if (d["group"] == g).any() else 0 for g in groups])
                name = col.replace("frac_", "").replace("_", " ").replace("low CN", "low CN").replace("high CN", "high CN")
                A.barh(y, v, left=left, color=GROUP_COLS.get(name, "#ccc"), height=0.6, lw=0, label=name)
                left += v
            A.set_yticks(y)
            A.set_yticklabels([glab(g) for g in groups], fontsize=5.5)
            A.set_xlim(0, 1)
            A.set_xlabel("share of anions (final window)", fontsize=6)
        A.set_title(ANION[a], fontsize=6.5)
        A.tick_params(labelsize=5)
    ax[0, 1].legend(fontsize=4.6, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fss = ss[ss["t_ps"] >= t_fin] if not ss.empty else ss
    A = ax[1, 0]
    style_axes(A)
    if fss.empty:
        _nodata(A)
    else:
        for gi, g in enumerate(groups):
            for a, ls_ in (("F", "-"), ("O", "--")):
                d = fss[(fss["group"] == g) & (fss["anion"] == a)]
                if len(d):
                    h = np.bincount(d["cn"].clip(0, 10).astype(int), minlength=11) / len(d)
                    A.plot(range(11), h, ls_, color=group_color(g, gi), lw=0.9,
                           label=f"{glab(g)} {a}" if gi < 8 else None)
        A.set_xlabel("Li coordination number of the anion (r < shell_rc)", fontsize=6)
        A.set_ylabel("share", fontsize=6)
        A.legend(fontsize=4.4, frameon=False, ncol=2)
    A.tick_params(labelsize=5)
    A = ax[1, 1]
    style_axes(A)
    if fss.empty or "order_index_S" not in fss:
        _nodata(A)
    else:
        data, pos, cols = [], [], []
        for gi, g in enumerate(groups):
            for j, a in enumerate(("F", "O")):
                v = fss[(fss["group"] == g) & (fss["anion"] == a)]["order_index_S"].dropna().to_numpy()
                if len(v) >= 3:
                    data.append(v)
                    pos.append(gi * 3 + j)
                    cols.append(group_color(g, gi))
        if data:
            vp = A.violinplot(data, positions=pos, widths=0.8, showmedians=True, showextrema=False)
            for b, c in zip(vp["bodies"], cols):
                b.set_facecolor(c)
                b.set_alpha(0.45)
            A.axhline(0, color="#777", lw=0.5, ls=":")
            A.set_xticks([gi * 3 + 0.5 for gi in range(len(groups))])
            A.set_xticklabels([glab(g) for g in groups], fontsize=5)
            A.set_ylabel("ordering index S (left F, right O)", fontsize=6)
            A.set_ylim(-1.05, 1.05)
    A.tick_params(labelsize=5)
    fig.tight_layout()
    save_figure(fig, out, "Fig14A_anion_shells", [
        "Li shells around inorganic F- and O2- (no covalent bond), Li within shell_rc_A. Classes: nearest ideal "
        "polyhedron of the same CN (Mahalanobis, thermal reference distributions) or random shell (disordered). "
        "S > 0: closer to an ideal polyhedron than to a random shell of the same CN."])
    plt.close(fig)
    stems.append("Fig14A_anion_shells")

    # ---- Fig14B bond angles
    fig, ax = plt.subplots(1, 2, figsize=(177.8 * MM, 62 * MM))
    fb = bad[bad["t_ps"] >= t_fin] if not bad.empty else bad
    angc = np.arange(1, 180, 2)
    cols_ = [f"deg_{a}" for a in angc]
    ref_rand = _random_bad()
    for k, a in enumerate(("F", "O")):
        A = ax[k]
        style_axes(A)
        d = fb[fb["anion"] == a] if not fb.empty else fb
        if d.empty:
            _nodata(A)
        else:
            for gi, g in enumerate(groups):
                h = d[d["group"] == g][cols_].sum().to_numpy(float)
                if h.sum() > 0:
                    A.plot(angc, h / h.sum() / 2, color=group_color(g, gi), lw=1.0, label=glab(g))
            A.plot(angc, ref_rand, color="#999999", lw=0.8, ls="--", label="random shells (CN 6)")
            for ang, lab, c in ((90, "octahedral 90/180", "#2B4C9B"), (180, None, "#2B4C9B"),
                                (70.5, "cubic 70.5/109.5", "#C23B2B"), (109.5, None, "#C23B2B")):
                A.axvline(ang, color=c, lw=0.6, ls=":", label=lab)
            A.set_xlim(40, 180)
            A.set_xlabel(f"Li\u2013{a}\u2013Li angle (deg)", fontsize=6)
            A.set_ylabel("probability density (1/deg)", fontsize=6)
        A.set_title(ANION[a], fontsize=6.5)
        A.tick_params(labelsize=5)
    ax[1].legend(fontsize=4.6, frameon=False)
    fig.tight_layout()
    save_figure(fig, out, "Fig14B_bond_angles", [
        "Li-X-Li angles within the anion shells, final window, pooled over the cases of each electrolyte. Dotted: "
        "angles of the octahedral (rock-salt LiF) and cubic (antifluorite Li2O) coordination; dashed: random shells."])
    plt.close(fig)
    stems.append("Fig14B_bond_angles")

    # ---- Fig14C order vs time
    fig, ax = plt.subplots(2, 2, figsize=(177.8 * MM, 96 * MM), sharex=True)
    for k, a in enumerate(("F", "O")):
        d = sh[(sh["anion"] == a) & (sh["layer"] == "all") & (sh["n_cn4to8"] >= 3)] if not sh.empty else sh
        for r, (col, lab) in enumerate((("ordered_fraction", "classified ordered fraction"),
                                        ("mean_order_index_S", "mean ordering index S"))):
            A = ax[r, k]
            style_axes(A)
            if d.empty or not _band(A, d, groups, col, grid):
                _nodata(A)
            if r == 0:
                A.set_title(ANION[a], fontsize=6.5)
            A.set_ylabel(lab, fontsize=6)
            A.set_xlim(0, grid[-1])
            A.tick_params(labelsize=5)
        ax[1, k].set_xlabel("MD time (ps)", fontsize=6)
    ax[0, 0].legend(fontsize=4.8, frameon=False)
    fig.tight_layout()
    save_figure(fig, out, "Fig14C_order_time", ["Frames with >= 3 anions of CN 4-8."])
    plt.close(fig)
    stems.append("Fig14C_order_time")

    # ---- Fig14D Li sublattice vs height
    fig, ax = plt.subplots(1, 2, figsize=(177.8 * MM, 62 * MM), sharey=True)
    fl = lis[lis["t_ps"] >= t_fin] if not lis.empty else lis
    if fl.empty:
        for A in ax:
            _nodata(A)
    else:
        zb = np.arange(np.floor(fl["z_rel_A"].quantile(0.01)), np.ceil(fl["z_rel_A"].quantile(0.99)) + 1.5, 1.5)
        zc = 0.5 * (zb[1:] + zb[:-1])
        for gi, g in enumerate(groups):
            q, b = [], []
            for _, f in fl[fl["group"] == g].groupby("case"):
                idx = np.digitize(f["z_rel_A"], zb) - 1
                q.append([f["qb6"][idx == i].mean() if (idx == i).sum() >= 3 else np.nan for i in range(len(zc))])
                b.append([(f["class"][idx == i] == "bcc").mean() if (idx == i).sum() >= 3 else np.nan
                          for i in range(len(zc))])
            for A, arr in ((ax[0], q), (ax[1], b)):
                if arr:
                    P = np.array(arr, float)
                    m, s = np.nanmean(P, 0), np.nanstd(P, 0)
                    ok = np.isfinite(m)
                    A.plot(m[ok], zc[ok], color=group_color(g, gi), lw=1.0, label=glab(g))
                    A.fill_betweenx(zc[ok], (m - s)[ok], (m + s)[ok], color=group_color(g, gi), alpha=0.18, lw=0)
        ax[0].axvline(0.47, color="#C23B2B", lw=0.6, ls=":", label="bcc reference")
        ax[0].axvline(0.15, color="#999999", lw=0.6, ls="--", label="disordered reference")
        ax[0].set_xlabel("Li sublattice $\\bar q_6$", fontsize=6)
        ax[1].set_xlabel("share of mobile Li classified bcc", fontsize=6)
        ax[1].set_xlim(0, 1)
        ax[0].set_ylabel("height above the Li surface (\u00c5)", fontsize=6)
        ax[0].legend(fontsize=4.8, frameon=False)
    for A in ax:
        style_axes(A)
        A.axhline(0, color="#777", lw=0.5)
        A.tick_params(labelsize=5)
    fig.tight_layout()
    save_figure(fig, out, "Fig14D_li_sublattice", ["Mobile Li only (fixed layers are neighbours, not counted); "
                                                   "1.5 A bins with >= 3 Li per case; final window."])
    plt.close(fig)
    stems.append("Fig14D_li_sublattice")

    # ---- Fig14E coherent domains
    fig, ax = plt.subplots(1, 2, figsize=(177.8 * MM, 62 * MM))
    A = ax[0]
    style_axes(A)
    if dom.empty or not _band(A, dom, groups, "largest_coherent_domain", grid):
        _nodata(A)
    A.set_xlabel("MD time (ps)", fontsize=6)
    A.set_ylabel("largest orientation-coherent anion domain", fontsize=6)
    A.set_xlim(0, grid[-1])
    A.legend(fontsize=4.8, frameon=False)
    A.tick_params(labelsize=5)
    A = ax[1]
    style_axes(A)
    fd = d6[d6["t_ps"] >= t_fin] if not d6.empty else d6
    if fd.empty:
        _nodata(A)
    else:
        for gi, g in enumerate(groups):
            v = fd[fd["group"] == g]["d6"].to_numpy(float)
            if len(v) > 5:
                h, e = np.histogram(v, bins=24, range=(-0.5, 1.0), density=True)
                A.plot(0.5 * (e[1:] + e[:-1]), h, color=group_color(g, gi), lw=1.0, label=glab(g))
        A.axvline((cfg.get("order_bop") or {}).get("coherence_d6", 0.7), color="#777", lw=0.5, ls=":")
        A.set_xlabel("d$_6$ of anion shells sharing a Li (final window)", fontsize=6)
        A.set_ylabel("probability density", fontsize=6)
    A.tick_params(labelsize=5)
    fig.tight_layout()
    save_figure(fig, out, "Fig14E_coherent_domains", ["Two anions are linked when their shells share a Li; the link "
                                                      "is coherent when d6 > coherence_d6 (dotted)."])
    plt.close(fig)
    stems.append("Fig14E_coherent_domains")

    # ---- validation
    fig, ax = plt.subplots(1, 3, figsize=(177.8 * MM, 62 * MM))
    A = ax[0]
    style_axes(A)
    if st.empty:
        _nodata(A)
    else:
        lab = [f"{a} {str(b).split(' (')[0]}" for a, b in zip(st["set"], st["true_class"])]
        A.barh(range(len(st)), st["fraction_correct"], color="#8FA6C8", height=0.7)
        A.set_yticks(range(len(st)))
        A.set_yticklabels(lab, fontsize=4.2)
        A.set_xlim(0, 1)
        A.axvline(0.9, color="#777", lw=0.5, ls=":")
        A.set_xlabel("fresh reference samples classified correctly", fontsize=6)
    A.tick_params(labelsize=5)
    A = ax[1]
    style_axes(A)
    if ctl.empty:
        _nodata(A, "no fixed Li layers")
    else:
        A.bar(range(len(ctl)), ctl["fraction_bcc"], color=[group_color(g, groups.index(g) if g in groups else 0)
                                                           for g in ctl["group"]])
        A.set_xticks(range(len(ctl)))
        A.set_xticklabels(ctl["case"], rotation=90, fontsize=3.8)
        A.set_ylim(0, 1.05)
        A.set_ylabel("strained-bcc control: share classified bcc", fontsize=6)
    A.tick_params(labelsize=5)
    A = ax[2]
    style_axes(A)
    fs_ = sens[sens["t_ps"] >= t_fin] if not sens.empty else sens
    if fs_.empty:
        _nodata(A)
    else:
        main = (cfg.get("order_bop") or {}).get("shell_rc_A", 2.6)
        base = sh[(sh["t_ps"] >= t_fin) & (sh["layer"] == "all")].groupby(["group", "anion"])["ordered_fraction"].mean()
        for gi, g in enumerate(groups):
            for a, mk in (("F", "o"), ("O", "s")):
                xs, ys = [], []
                for rc, f in fs_[(fs_["group"] == g) & (fs_["anion"] == a)].groupby("shell_rc_A"):
                    xs.append(rc)
                    ys.append(f["ordered_fraction"].mean())
                if (g, a) in base.index:
                    xs.append(main)
                    ys.append(base[(g, a)])
                o = np.argsort(xs)
                if xs:
                    A.plot(np.array(xs)[o], np.array(ys)[o], marker=mk, ms=2.5, lw=0.7, color=group_color(g, gi),
                           label=f"{glab(g)} {a}")
        A.set_xlabel("shell radius shell_rc_A (\u00c5)", fontsize=6)
        A.set_ylabel("classified ordered fraction (final window)", fontsize=6)
        A.legend(fontsize=4.2, frameon=False, ncol=2)
    A.tick_params(labelsize=5)
    fig.tight_layout()
    save_figure(fig, out, "FigS_order_validation", [
        "Left: reference self-test. Middle: positive control in the strain of each cell (fixed Li layers stacked "
        "periodically) must be classified bcc. Right: sensitivity of the ordered fraction to the shell radius."])
    plt.close(fig)
    stems.append("FigS_order_validation")
    return stems


def _random_bad(cn=6, n=600, seed=3):
    from ..order_bop import _random_shell
    rng = np.random.default_rng(seed)
    h = np.zeros(90)
    for _ in range(n):
        u = _random_shell(cn, rng)
        c = np.clip(u @ u.T, -1, 1)[np.triu_indices(cn, 1)]
        h += np.histogram(np.degrees(np.arccos(c)), bins=90, range=(0, 180))[0]
    return h / h.sum() / 2
