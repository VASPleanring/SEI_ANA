"""Case supplement (v6.15): energy of every MD + kMC case after the D3 shift next to the clear_MD (pure MD) run of its
electrolyte.

The pure-MD partner of a case is the clear_MD case of the MD group paired with the case's group: compare.pairs
([[MD+kMC group, MD group], ...]) or, without pairs, the group with the same name plus an 'MD' token (LiPF6 <->
LiPF6_MD). Without such a group, the case's own pair partner of the energy alignment (energy_alignment.csv, method
'pair (disk)') is used. Both energies on the same basis (MACE; the D3 energy removed from the MD + kMC case with the
shift listed in energy_alignment.csv: pair = from its own clear_MD run, group = per-atom shift of the paired cases of
its group). Thin lines = every exported frame, thick = running mean.
Output: figures/cases/<case>/<case>_FigS_energy_vs_clearMD.
"""
from __future__ import annotations

import re

import pandas as pd

from .common import case_frame, safe
from .style import FONT, figure, save_figure

COL_KMC = "#C23B2B"
COL_MD = ["#2B4C9B", "#3FA7C9", "#5C6BC0", "#26A69A"]


def _smooth(e):
    n = max(3, int(round(len(e) / 60)))
    return pd.Series(e).rolling(n, center=True, min_periods=1).mean().to_numpy()


def _strip(g):
    toks = [t for t in re.split(r"[\s_\-()]+", str(g)) if t and t.upper() != "MD"]
    return "".join(toks).lower()


def md_groups_of(group, cfg, groups):
    """MD groups paired with an MD + kMC group."""
    pairs = (cfg or {}).get("compare", {}).get("pairs") if isinstance((cfg or {}).get("compare"), dict) else None
    out = [str(b) for a, b in (pairs or []) if str(a) == str(group)]
    if out or pairs:
        return out
    md = [g for g in groups if g != group and any(t.upper() == "MD" for t in re.split(r"[\s_\-()]+", str(g)))]
    return [g for g in md if _strip(g) == _strip(group)]


def fig_energy_pair(src, case, out, cfg=None):
    A = src("energy_alignment.csv")
    en = src("energy.csv")
    if en.empty:
        return
    a = case_frame(en, case).dropna(subset=["energy_eV"]).sort_values("t_ps")
    if a.empty:
        return
    group = str(a["group"].iloc[0]) if "group" in a else ""
    row = A[A["case"] == case] if len(A) and "case" in A else pd.DataFrame()
    method = str(row["method"].iloc[0]) if len(row) else "none"
    shift = float(row["applied_shift_eV"].iloc[0]) if len(row) else 0.0
    partners = []
    mdg = md_groups_of(group, cfg, sorted(set(en["group"].astype(str)))) if "group" in en else []
    for g in mdg:
        for c, d in en[en["group"].astype(str) == g].groupby("case"):
            d = d.dropna(subset=["energy_eV"]).sort_values("t_ps")
            if len(d):
                partners.append((f"clear MD ({c})" if len(mdg) > 1 or en[en["group"] == g]["case"].nunique() > 1
                                 else "clear MD", d))
    if not partners and len(row) and method.startswith("pair"):        # own partner read from disk
        S = src("energy_alignment_series.csv")
        p = str(row["partner_case"].iloc[0])
        if len(S):
            d = S[(S["shifted_case"] == case) & (S["case"] == p)].rename(
                columns={"energy_stored_eV": "energy_eV"}).sort_values("t_ps")
            if len(d):
                partners.append(("clear MD", d))
    if not partners:
        return
    fig, ax = figure("single", 1, 1, row_height_in=2.3)
    p_ = ax[0, 0]
    if method in ("none", "missing"):
        lab = "MD+kMC (not shifted)"
    else:
        lab = f"MD+kMC (D3 shifted, {shift:+.1f} eV" + (", group shift)" if method in ("group", "all pairs") else ")")
    t, e = a["t_ps"].to_numpy(float), a["energy_eV"].to_numpy(float)
    p_.plot(t, e, color=COL_KMC, lw=0.3, alpha=0.35)
    p_.plot(t, _smooth(e), color=COL_KMC, lw=1.0, label=lab)
    tmax = float(t.max())
    for i, (lab_md, d) in enumerate(partners):
        t2, e2 = d["t_ps"].to_numpy(float), d["energy_eV"].to_numpy(float)
        col = COL_MD[i % len(COL_MD)]
        p_.plot(t2, e2, color=col, lw=0.3, alpha=0.35)
        p_.plot(t2, _smooth(e2), color=col, lw=1.0, label=lab_md)
        tmax = max(tmax, float(t2.max()))
    p_.set_xlabel("MD time (ps)")
    p_.set_ylabel("Potential energy (eV)")
    p_.set_xlim(0, tmax)
    p_.legend(fontsize=FONT["annot"], frameon=False, loc="best")
    save_figure(fig, out, f"{safe(case)}_FigS_energy_vs_clearMD",
                [f"MD+kMC case {case} ({group}; D3 energy removed: {method}, {shift:+.2f} eV, energy_alignment.csv) "
                 f"and the clear_MD run(s) of {', '.join(mdg) or 'its own folder'}; MACE basis; thin: frames, thick: "
                 "running mean."])
