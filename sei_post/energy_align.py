"""Energy alignment of MD + kMC and pure-MD cases (v6.11, step run at the start of every report).

The two simulation scripts use different Hamiltonians:
    sei_akmc_v3.py (MD + kMC)   mace_mp(..., dispersion=True)  = MACE + D3   (stored as prop_energy)
    md_nvt_fast.py (pure MD)    FastMACE, USE_D3 = False        = MACE        (stored as energy)
The D3 energy of these ~800-atom cells is about -0.09 eV/atom, i.e. -60 to -80 eV: an offset between the two
energy zeros, not chemistry. With the default target 'MACE' the D3 energy is REMOVED from the MD + kMC cases, so
that every energy figure (Fig11_energy_kmc, Fig11_energy_md, energy tables) is on the MACE basis of the pure MD.

How the shift of a case is obtained (energy_basis.method = auto tries them in this order):
  audit    energy_audit.py --write has stored the D3 energy of this case over time (exact, time dependent);
  pair     a pure-MD case started from the same structure lies inside this case's folder
           (<case>/clear_MD/md_nvt_300K): shift = median E(this case) - median E(pure MD) over window_ps
           (default 5-50 ps: both at 300 K from the same start, before the first kMC step). The same difference
           over check_window_ps (50-100 ps) is reported as a consistency check;
  group    no partner: the per-atom shift of the paired cases of the same group (else of all pairs) x atom count;
  none     nothing to shift (case already on the target basis) or no estimate available (listed).
The shift is applied to every frame energy and to the simulator's E_ref records (md_rounds); barriers and reaction
energies are differences and do not change. Tables: source_data/energy_alignment.csv (one row per case) and
energy_alignment_series.csv (raw and aligned energies of each pair); figure Fig17_energy_alignment.
Post-hoc alignment fixes the energy zero only: a trajectory run without D3 has no dispersion forces.
"""
from __future__ import annotations

import csv
import json
import os

import numpy as np

DEFAULTS = {"target": "MACE", "method": "auto", "window_ps": [5.0, 50.0], "check_window_ps": [50.0, 100.0],
            "stored": {}, "dir": None, "min_frames": 20, "series_ps": 300.0,
            # v6.12: pure-MD partner read from disk when it is not a case of the YAML (clear_MD excluded from the
            # analysis): <case root>/<partner_glob>, frame headers only (time_ps, energy)
            "partner_glob": "clear_MD/*/md.extxyz"}


def header_series(path, t_max):
    """(t, E) from the comment lines of an extxyz file up to t_max ps, without parsing atoms (fast)."""
    from .io import frame_energy, frame_time, parse_header
    T, E = [], []
    with open(path, encoding="utf-8", errors="replace") as fh:
        while True:
            ln = fh.readline()
            if not ln:
                break
            s_ = ln.strip()
            if not s_.isdigit():
                continue
            n = int(s_)
            info = parse_header(fh.readline())
            t, e = frame_time(info), frame_energy(info)
            if t is not None and e is not None:
                if t > t_max:
                    break
                T.append(t)
                E.append(e)
            for _ in range(n):
                if not fh.readline():
                    break
    if len(T) > 1:                                         # abandoned restart branches: keep the later frames
        keep_t, keep_e = [], []
        for t, e in zip(T, E):
            while keep_t and keep_t[-1] >= t - 1e-9:
                keep_t.pop()
                keep_e.pop()
            keep_t.append(t)
            keep_e.append(e)
        T, E = keep_t, keep_e
    return np.asarray(T, float), np.asarray(E, float)


def n_atoms(r):
    """Atom count of a case: atoms of all covalent fragments of the last frame plus all Li."""
    C, keys = r.get("counts"), r.get("count_keys") or []
    fin = r.get("final") or {}
    if C is None or not len(C) or not keys:
        return None
    last = np.asarray(C)[-1]
    heavy = sum(int(c) * int(r["species"][k]["n_atoms"]) for k, c in zip(keys, last) if c)
    return int(heavy + len(fin.get("li_state", [])))


def stored_basis(r, eb):
    """Basis of the stored energies. stage_<s>_md_<r> files are written only by sei_akmc_v3.py (MACE + D3, also
    for a run that has not reached its first kMC step yet); any other trajectory is taken as md_nvt_fast.py output
    (MACE). energy_basis.stored overrides per case or group, e.g. {LiFSI_MD: MACE+D3} for an md_nvt_fast_v2 run."""
    from .io import _STAGE
    st = eb.get("stored") or {}
    if r["name"] in st:
        return str(st[r["name"]])
    if r["group"] in st:
        return str(st[r["group"]])
    names = [os.path.basename(str(f[2])) for f in r.get("md_files") or []]
    return "MACE+D3" if names and all(_STAGE.match(n) for n in names) else "MACE"


def _window(r, w):
    t = np.asarray(r["frames"].get("t", []), float)
    E = np.asarray(r["frames"].get("energy", []), float)
    m = np.isfinite(t) & np.isfinite(E) & (t >= w[0]) & (t <= w[1])
    if not m.any():
        return np.nan, 0, np.nan
    return float(np.median(E[m])), int(m.sum()), float(np.std(E[m]))


def _inside(a, b):
    a, b = os.path.normpath(str(a)), os.path.normpath(str(b))
    return a.startswith(b + os.sep) or b.startswith(a + os.sep)


def _audit_table(d, name):
    p_json, p_csv = os.path.join(d, f"{name}.json"), os.path.join(d, f"{name}.csv")
    if not (os.path.isfile(p_json) and os.path.isfile(p_csv)):
        return None
    tt, ee = [], []
    with open(p_csv, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            tt.append(float(row["t_ps"]))
            ee.append(float(row["e_d3_eV"]))
    if len(tt) < 2:
        return None
    o = np.argsort(tt)
    return np.asarray(tt)[o], np.asarray(ee)[o], json.load(open(p_json, encoding="utf-8")).get("stored_basis", "")


def align_energies(results, cfg):
    eb = {**DEFAULTS, **(cfg.get("energy_basis") or {})}
    target = str(eb["target"])
    if target not in ("MACE", "MACE+D3") or eb["method"] == "none":
        print(f"[energy] alignment off (target {target}, method {eb['method']})")
        return []
    d_audit = eb.get("dir") or os.path.join(cfg["output_dir"], "energy_basis")
    W, Wc = [float(x) for x in eb["window_ps"]], [float(x) for x in eb["check_window_ps"]]
    todo = [r for r in results if not r.get("_energy_aligned")]
    info = {}
    for r in todo:
        b = stored_basis(r, eb)
        has_d3 = "D3" in b
        need = (target == "MACE" and has_d3) or (target == "MACE+D3" and not has_d3)
        info[r["name"]] = dict(r=r, basis=b, has_d3=has_d3, need=need, N=n_atoms(r))
    rows, series = [], []
    pair_per_atom = {}                                   # group -> [shift per atom of the paired cases]
    shifts = {}
    # 1. audit and pair estimates
    for name, x in info.items():
        r = x["r"]
        if not x["need"]:
            continue
        sgn = -1.0 if target == "MACE" else 1.0           # remove D3 (MACE) or add it (MACE+D3)
        if eb["method"] in ("auto", "audit"):
            tab = _audit_table(d_audit, name)
            if tab is not None:
                # added to the energies: -D3(t) (remove) or +D3(t) (add); 'shift' = minus the mean addition
                shifts[name] = dict(method="audit", fn=(lambda t, tab=tab, s=sgn: s * np.interp(t, tab[0], tab[1])),
                                    shift=-sgn * float(np.mean(tab[1])), partner="", check=np.nan,
                                    n_a=len(tab[0]), n_b=0, sd=np.nan)
                continue
        if eb["method"] in ("auto", "pair"):
            partners = [y for nm, y in info.items() if nm != name and y["has_d3"] != x["has_d3"]
                        and _inside(y["r"]["root"], r["root"])]
            disk = None
            if not partners and x["has_d3"]:
                import glob as _g
                hits = sorted(_g.glob(os.path.join(r["root"], eb["partner_glob"])))
                if hits:
                    tt, ee = header_series(hits[0], max(Wc[1], eb["series_ps"]))
                    if len(tt):
                        rel = os.path.relpath(hits[0], r["root"])
                        disk = dict(r={"name": f"{rel} (from disk)", "frames": {"t": tt, "energy": ee}},
                                    has_d3=False)
                        partners = [disk]
            if partners:
                p = partners[0]
                ma, na, sa = _window(r, W)
                mb, nb, sb = _window(p["r"], W)
                ca, _, _ = _window(r, Wc)
                cb, _, _ = _window(p["r"], Wc)
                if na >= eb["min_frames"] and nb >= eb["min_frames"]:
                    s = ma - mb
                    shifts[name] = dict(method="pair" if disk is None else "pair (disk)", shift=s,
                                        partner=p["r"]["name"], check=ca - cb, n_a=na,
                                        n_b=nb, sd=float(np.hypot(sa, sb)))
                    if x["N"]:
                        pair_per_atom.setdefault(r["group"], []).append(s / x["N"])
                    for rr, lab in ((r, "MD+kMC" if x["has_d3"] else "MD"), (p["r"], "MD" if x["has_d3"] else "MD+kMC")):
                        t = np.asarray(rr["frames"]["t"], float)
                        E = np.asarray(rr["frames"]["energy"], float)
                        m = (t <= eb["series_ps"]) & np.isfinite(E)
                        k = np.flatnonzero(m)[::5]
                        for i in k:
                            series.append([name, rr["name"], lab, round(float(t[i]), 3), round(float(E[i]), 4),
                                           round(float(E[i] - s), 4) if rr is r else round(float(E[i]), 4)])
    # 2. group / global per-atom shift for the rest
    allp = [v for vs in pair_per_atom.values() for v in vs]
    for name, x in info.items():
        if not x["need"] or name in shifts:
            continue
        per = pair_per_atom.get(x["r"]["group"]) or allp
        if per and x["N"] and eb["method"] in ("auto", "group", "pair"):
            pa = float(np.median(per))
            shifts[name] = dict(method="group" if x["r"]["group"] in pair_per_atom else "all pairs",
                                shift=pa * x["N"], partner="", check=np.nan, n_a=0, n_b=0, sd=np.nan)
    # 3. apply
    for name, x in info.items():
        r = x["r"]
        r["_energy_aligned"] = True
        E = np.asarray(r["frames"].get("energy", []), float)
        e0 = float(E[np.isfinite(E)][0]) if np.isfinite(E).any() else np.nan
        s = shifts.get(name)
        if s is None:
            r["energy_basis"] = x["basis"] if not x["need"] else f"{x['basis']} (NOT aligned: no estimate)"
            rows.append([r["group"], name, x["basis"], target, "none" if not x["need"] else "missing", 0.0, "",
                         "", "", x["N"] or "", e0, e0])
            continue
        t = np.asarray(r["frames"]["t"], float)
        if s["method"] == "audit":
            delta = s["fn"](t)
            r["frames"]["energy"] = E + delta
            for mr in (r.get("kmc") or {}).get("md_rounds", []):
                if mr.get("E_ref") is not None and mr.get("time_md_ps") is not None:
                    mr["E_ref"] = float(mr["E_ref"]) + float(s["fn"](np.array([mr["time_md_ps"]]))[0])
        else:
            r["frames"]["energy"] = E - s["shift"]
            for mr in (r.get("kmc") or {}).get("md_rounds", []):
                if mr.get("E_ref") is not None:
                    mr["E_ref"] = float(mr["E_ref"]) - s["shift"]
        r["energy_basis"] = f"{target} (aligned: {s['method']}, shift {-s['shift']:+.2f} eV)"
        E2 = np.asarray(r["frames"]["energy"], float)
        rows.append([r["group"], name, x["basis"], target, s["method"], round(-s["shift"], 3),
                     round(-s["shift"] / x["N"] * 1000, 2) if x["N"] else "", s["partner"],
                     round(-s["check"], 3) if np.isfinite(s["check"]) else "", x["N"] or "", e0,
                     float(E2[np.isfinite(E2)][0]) if np.isfinite(E2).any() else np.nan])
    src = os.path.join(cfg["output_dir"], "source_data")
    os.makedirs(src, exist_ok=True)
    with open(os.path.join(src, "energy_alignment.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "case", "stored_basis", "target_basis", "method", "applied_shift_eV",
                    "applied_shift_meV_per_atom", "partner_case", "check_window_shift_eV", "n_atoms",
                    "first_energy_stored_eV", "first_energy_aligned_eV"])
        w.writerows(rows)
    with open(os.path.join(src, "energy_alignment_series.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["shifted_case", "case", "method", "t_ps", "energy_stored_eV", "energy_aligned_eV"])
        w.writerows(series)
    n_s = sum(1 for x in rows if x[4] not in ("none", "missing"))
    if any(x[4] == "missing" for x in rows):
        print(f"[WARNING] no energy shift for {[x[1] for x in rows if x[4] == 'missing']}: no pure-MD partner in the "
              f"YAML or at <case>/{eb['partner_glob']}, no energy_audit.py table")
    print(f"[energy] target basis {target}: {n_s} case(s) shifted, {sum(1 for x in rows if x[4] == 'none')} "
          f"already on it, {sum(1 for x in rows if x[4] == 'missing')} without an estimate")
    for x in rows:
        if x[4] not in ("none",):
            print(f"[energy]   {x[0]}:{x[1]}  {x[2]} -> {x[3]}  {x[4]}  shift {x[5]:+} eV"
                  + (f" ({x[6]} meV/atom)" if x[6] != "" else "") + (f", partner {x[7]}" if x[7] else "")
                  + (f", check window {x[8]:+} eV" if x[8] != "" else ""))
    bad = [x for x in rows if x[8] != "" and abs(float(x[8]) - float(x[5])) > 3.0]  # pair and pair (disk)
    for x in bad:
        print(f"[WARNING] {x[1]}: shift {x[5]:+} eV ({eb['window_ps']} ps) but {x[8]:+} eV in the check window "
              f"{eb['check_window_ps']} ps: the two runs drift apart; consider energy_audit.py")
    return rows
