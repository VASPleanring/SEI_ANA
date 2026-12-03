"""Source-data tables (CSV) behind every figure.

All numbers drawn by sei_post.plots.* are read from the tables written here, in
<output_dir>/source_data/. Called by make_report; can be re-run alone from the caches:
    python -m sei_post.export -s <output_dir>

Time windows are absolute MD times [0, W] split into equal intervals. A case joins a
window only if its trajectory covers at least `min_window_coverage` of it, so no window
mixes data from different physical times and nothing is extrapolated. W defaults to the
duration of the `min_final_cases`-th longest trajectory.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import pickle
import sys
from collections import Counter, defaultdict

import numpy as np

from .clock import ck, ck1, clock_rows

from .case_analysis import CLASSES, LI_STATES
from .order import REF_NAMES, REFERENCES

EXPORT_DEFAULTS = {"own_window_below_frac": 0.6, 
    "n_windows": 4,
    "window_end_ps": None,         # None: chosen so the final window keeps enough cases
    "min_final_cases": 4,          # cases that must cover the final window (sets W when None)
    "warn_below_cases": 3,         # windows with fewer cases are flagged on the console
    "min_window_coverage": 0.9,    # fraction of a window a case must cover to join it
    "ts_stride": 5,                # keep every 5th frame in per-frame tables
    "final_window_ps": 20.0,       # "final state" = last 20 ps of each case
    "q_bins": 50,                  # q4/q6 histogram bins on [0, 1]
    # used only when no first g(r) minimum can be located for an element
    "rc_fallback": {"F": 2.40, "O": 2.45, "N": 2.40, "S": 2.70, "P": 2.60, "C": 2.50},
}
CONFIG = dict(EXPORT_DEFAULTS)


# ------------------------------------------------------------------ I/O helpers
def _fmt(x):
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    return "" if not np.isfinite(v) else f"{v:.8g}"


def _write(out, name, header, rows):
    path = os.path.join(out, name)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for row in rows:
            w.writerow([_fmt(v) for v in row])
    print(f"[write] {name}: {len(rows)} rows")


def load_cases(cache_dir):
    paths = sorted(glob.glob(os.path.join(cache_dir, "*.pkl")))
    if not paths:
        sys.exit(f"[error] no per-case caches in '{cache_dir}'. Run sei_post first.")
    need = ("name", "group", "frames", "counts", "count_keys", "species", "events",
            "files", "zbins", "r_c", "area_A2", "kmc")
    cases = []
    for p in paths:
        with open(p, "rb") as fh:
            r = pickle.load(fh)
        miss = [k for k in need if k not in r]
        if miss:
            sys.exit(f"[error] '{p}' lacks {miss}; regenerate it with the current sei_post.")
        cases.append(r)
    return cases


def load_registry(path):
    if not os.path.isfile(path):
        sys.exit(f"[error] '{path}' not found; sei_post writes it to its output folder.")
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    need = {"id", "key", "formula", "class", "connectivity_smiles"}
    if not rows or not need <= set(rows[0]):
        sys.exit(f"[error] species_registry.csv must contain columns {sorted(need)}")
    return {r["key"]: r for r in rows}


def _info(reg, key):
    if key not in reg:
        sys.exit(f"[error] species '{key}' is missing from species_registry.csv")
    return reg[key]


def _strided(n, stride):
    """Every stride-th frame, always including the last one (final values come from it)."""
    idx = list(range(0, n, max(1, stride)))
    if n and idx[-1] != n - 1:
        idx.append(n - 1)
    return idx


def frames_col(fr, key):
    if key not in fr:
        sys.exit(f"[error] frames lack '{key}'; regenerate caches with the current sei_post")
    return np.asarray(fr[key], float)


# ------------------------------------------------------------ time windows
def window_plan(cases, nwin, end_ps, min_cov, min_final_cases):
    """Absolute windows [0, W] and, per case, which windows it covers enough to join.

    Default W is the duration of the min_final_cases-th longest trajectory, so the final
    window is covered by at least that many cases. Longer runs are cut at W for the window
    figures only; they remain in the time-series figures.
    """
    tend = {}
    for c in cases:
        if c["files"]:
            tend[(c["group"], c["name"])] = max(f["t_end"] for f in c["files"])
    if not tend:
        sys.exit("[error] no trajectory files in any case")
    durations = sorted(tend.values(), reverse=True)
    if end_ps:
        W = float(end_ps)
        why = "window_end_ps set in CONFIG"
    else:
        k = min(min_final_cases, len(durations))
        W = float(durations[k - 1])
        why = f"duration of the {k}-th longest trajectory, so the final window keeps >= {k} case(s)"
    edges = np.linspace(0.0, W, nwin + 1)
    # groups whose trajectories all end far before W (e.g. pure MD runs) get their own windows [0, W_g],
    # W_g = duration of the k-th longest trajectory of the group; otherwise they would be absent from every
    # later window. Their windows are listed in windows_groups.csv and printed.
    by_g = {}
    for (g, c), te in tend.items():
        by_g.setdefault(g, []).append(te)
    frac = float(CONFIG.get("own_window_below_frac", 0.6))
    CASE_EDGES.clear()
    GROUP_EDGES.clear()
    for g, ts in by_g.items():
        ts = sorted(ts, reverse=True)
        Wg = float(ts[min(min_final_cases, len(ts)) - 1])
        if not end_ps and Wg < frac * W:
            GROUP_EDGES[g] = np.linspace(0.0, Wg, nwin + 1)
            print(f"[window] group {g}: trajectories end before {frac:.0%} of W; own windows [0, {Wg:.0f}] ps")
    member = {}
    for key, te in tend.items():
        e = GROUP_EDGES.get(key[0], edges)
        CASE_EDGES[key] = e
        covered = np.clip(np.minimum(te, e[1:]) - e[:-1], 0.0, None)
        member[key] = covered / np.diff(e) >= min_cov
    print(f"[window] end W = {W:.0f} ps ({why})")
    return edges, member, tend


CASE_EDGES, GROUP_EDGES = {}, {}


def _edges_of(r, edges):
    return CASE_EDGES.get((r["group"], r["name"]), edges)


def file_window(f, edges):
    """Window of one MD file by its midpoint; -1 if outside [0, W)."""
    mid = 0.5 * (f["t_start"] + f["t_end"])
    if mid < edges[0] or mid >= edges[-1]:
        return -1
    return int(np.searchsorted(edges, mid, side="right") - 1)


def export_windows(edges, member, tend, out):
    rows = []
    for w in range(len(edges) - 1):
        inc = sorted(f"{g}:{c}" for (g, c), ok in member.items() if ok[w])
        rows.append([w, edges[w], edges[w + 1], len(inc), ";".join(inc)])
    _write(out, "windows.csv", ["window", "start_ps", "end_ps", "n_cases", "cases"], rows)
    _write(out, "windows_groups.csv", ["group", "window", "start_ps", "end_ps"],
           [[g, w, round(e[w], 2), round(e[w + 1], 2)] for g, e in GROUP_EDGES.items() for w in range(len(e) - 1)])
    for w, row in enumerate(rows):
        print(f"[window] {w}: {edges[w]:.0f}-{edges[w + 1]:.0f} ps, {row[3]} case(s)")
        if row[3] < CONFIG["warn_below_cases"]:
            print(f"[warn] window {w} is covered by only {row[3]} case(s); its statistics are weak")
    unused = sum(max(0.0, te - edges[-1]) for te in tend.values())
    print(f"[window] trajectory time beyond the window end, not used in window figures: "
          f"{unused:.0f} ps summed over cases (still used in time-series figures)")


# ------------------------------------------------------------- per-frame tables
def export_timeseries(cases, out, stride):
    li_map = {"li_metal_fixed": "metal_fixed", "li_metal": "metal",
              "li_inorganic": "Li+_inorganic", "li_organic": "Li+_organic",
              "li_solvated": "Li+_solvated", "li_other": "Li_other"}
    rows = []
    for r in cases:
        fr = r["frames"]
        t = ck(r["name"], frames_col(fr, "t"))          # v6.25: MD + kMC clock
        stage = frames_col(fr, "stage")
        cols = {
            "n_precursor": frames_col(fr, "atoms_precursor"),
            "n_organic": frames_col(fr, "atoms_organic"),
            "n_inorganic": frames_col(fr, "atoms_inorganic"),
            "n_gas": frames_col(fr, "atoms_gas"),
            "max_cluster": frames_col(fr, "max_cluster"),
            "energy_eV": frames_col(fr, "energy"),
        }
        for col, state in li_map.items():
            cols[col] = frames_col(fr, "li_" + state)
        for i in _strided(t.size, stride):
            rows.append([r["group"], r["name"], t[i], stage[i],
                         cols["n_precursor"][i], cols["n_organic"][i], cols["n_inorganic"][i],
                         cols["n_gas"][i], r["area_A2"], cols["max_cluster"][i],
                         cols["li_metal_fixed"][i], cols["li_metal"][i], cols["li_inorganic"][i],
                         cols["li_organic"][i], cols["li_solvated"][i], cols["li_other"][i],
                         cols["energy_eV"][i]])
    _write(out, "timeseries.csv",
           ["group", "case", "t_ps", "stage", "n_precursor", "n_organic", "n_inorganic", "n_gas",
            "area_A2", "max_cluster", "li_metal_fixed", "li_metal", "li_inorganic", "li_organic",
            "li_solvated", "li_other", "energy_eV"], rows)


def export_li_final(cases, out, window_ps):
    states = [s for s in LI_STATES if s != "metal_fixed"]
    rows = []
    for r in cases:
        fr = r["frames"]
        t = frames_col(fr, "t")
        m = t >= t[-1] - window_ps
        series = {s: frames_col(fr, "li_" + s)[m] for s in states}
        total = np.maximum(sum(series.values()), 1.0)
        for s in states:
            frac = series[s] / total
            rows.append([r["group"], r["name"], s, float(np.mean(frac)), window_ps, int(m.sum())])
    _write(out, "li_state_final.csv",
           ["group", "case", "state", "fraction", "window_ps", "n_frames"], rows)


def export_height(cases, out):
    """Density profile summed over every MD file of a case (not just the last file)."""
    rows = []
    for r in cases:
        files = r["files"]
        if not files:
            continue
        zb = np.asarray(r["zbins"], float)
        zc = 0.5 * (zb[1:] + zb[:-1])
        dz = zb[1] - zb[0]
        counts = np.sum([np.asarray(f["prof_cls"], float) for f in files], axis=0)
        n = max(int(sum(f["prof_n"] for f in files)), 1)
        for ci, cls in enumerate(CLASSES):
            dens = counts[ci] / n / (float(r["area_A2"]) * dz) * 1000.0   # atoms/A^3 -> atoms/nm^3
            rows += [[r["group"], r["name"], cls, z, d] for z, d in zip(zc, dens)]
    _write(out, "height_profiles.csv", ["group", "case", "class", "z_A", "density_nm3"], rows)


def export_species(cases, reg, out):
    rows = []
    for r in cases:
        M = np.asarray(r["counts"])
        if M.size == 0:
            continue
        final = M[-1]
        peak = M.max(axis=0)
        for k, key in enumerate(r["count_keys"]):
            if final[k] == 0 and peak[k] == 0:
                continue
            info = _info(reg, key)
            rows.append([r["group"], r["name"], info["id"], info["formula"], info["class"],
                         info.get("charge", ""), int(final[k]), int(peak[k])])
    _write(out, "species_final.csv",
           ["group", "case", "species_id", "formula", "class", "charge", "final_count", "peak_count"],
           rows)


# ------------------------------------------------------------------- RDF / CN
def first_minimum(r, g, fallback):
    """Position of the first minimum after the first g(r) peak (7-point smoothing)."""
    gs = np.convolve(g, np.ones(7) / 7.0, mode="same")
    pk = np.where((r > 1.5) & (r < 3.3))[0]
    if pk.size == 0 or gs[pk].max() < 0.5:
        return fallback, "fallback (no first peak)"
    ip = pk[np.argmax(gs[pk])]
    win = np.where((r > r[ip]) & (r < r[ip] + 1.6))[0]
    if win.size == 0:
        return fallback, "fallback (no minimum)"
    return float(r[win[np.argmin(gs[win])]]), "first minimum of pooled g(r)"


def export_rdf_and_cn(cases, out, cfg, edges, member):
    nwin = cfg["n_windows"]
    rdf_rows, pool_g = [], defaultdict(list)
    rc_grid = next(np.asarray(c["r_c"], float) for c in cases if c["files"])
    for r in cases:
        files = r["files"]
        if not files:
            continue
        allowed = member[(r["group"], r["name"])]
        widx = [file_window(f, _edges_of(r, edges)) for f in files]
        rc = np.asarray(r["r_c"], float)
        elements = sorted(set().union(*[set(f["rdf_h"]) for f in files]))
        for el in elements:
            for w in range(nwin):
                if not allowed[w]:
                    continue
                sel = [f for f, i in zip(files, widx) if i == w and el in f["rdf_h"]]
                if not sel:
                    continue
                h = np.sum([f["rdf_h"][el] for f in sel], axis=0)           # (4 classes, r)
                ideal = np.sum([f["rdf_ideal"][el] for f in sel], axis=0)   # (r,)
                npairs = int(sum(f["rdf_nli"][el] for f in sel))
                gc = np.zeros(h.shape, dtype=float)
                np.divide(h, ideal[None, :], out=gc, where=ideal[None, :] > 0)
                gt = gc.sum(axis=0)
                for k in range(rc.size):
                    rdf_rows.append([r["group"], r["name"], el, w, edges[w], edges[w + 1],
                                     rc[k], gt[k], gc[0, k], gc[1, k], gc[2, k], gc[3, k],
                                     npairs])
                pool_g[el].append(((r["group"], r["name"]), gt))
    _write(out, "rdf_profiles.csv",
           ["group", "case", "element", "window", "t_start_ps", "t_end_ps", "r_A", "g_total",
            "g_precursor", "g_organic", "g_inorganic", "g_gas", "n_pairs"], rdf_rows)

    rc_cut, cut_rows = {}, []
    for el in sorted(pool_g):
        cells = pool_g[el]
        if not cells:
            continue
        pooled = np.mean(np.vstack([gt for _, gt in cells]), axis=0)
        val, how = first_minimum(rc_grid, pooled, cfg["rc_fallback"].get(el, 3.0))
        rc_cut[el] = val
        n_cases = len({key for key, _ in cells})
        cut_rows.append([el, val, f"{how}; pooled over all windows of {n_cases} case(s)",
                         n_cases])
    _write(out, "rdf_cutoffs.csv", ["element", "r_c_A", "method", "n_cases"], cut_rows)

    cn_rows = []
    for r in cases:
        files = r["files"]
        if not files:
            continue
        allowed = member[(r["group"], r["name"])]
        rc = np.asarray(r["r_c"], float)
        for f in files:
            i = file_window(f, _edges_of(r, edges))
            if i < 0 or not allowed[i]:
                continue
            t_mid = 0.5 * (f["t_start"] + f["t_end"])
            for el, cut in rc_cut.items():
                if el not in f["rdf_h"] or f["rdf_nli"][el] == 0:
                    continue
                mask = rc <= cut
                cn = f["rdf_h"][el][:, mask].sum(axis=1) / f["rdf_nli"][el]
                cn_rows.append([r["group"], r["name"], el, int(i), t_mid, cut, cn.sum(), *cn])
    _write(out, "cn_per_file.csv", ["group", "case", "element", "window", "t_mid_ps", "r_c_A", "cn_total",
            "cn_precursor", "cn_organic", "cn_inorganic", "cn_gas"], clock_rows(["group", "case", "element", "window", "t_mid_ps", "r_c_A", "cn_total",
            "cn_precursor", "cn_organic", "cn_inorganic", "cn_gas"], cn_rows))


# ------------------------------------------------------------------ local order
def export_order(cases, out, cfg, edges):
    """Per-file order parameters for every file (time series). The histogram pools the
    final cfg['final_window_ps'] of each case, the same final state used for Li speciation."""
    rows = []
    pooled = defaultdict(lambda: {"q4": [], "q6": []})
    for r in cases:
        files = r["files"]
        if not files:
            continue
        t_last = max(f["t_end"] for f in files)
        for f in files:
            i = file_window(f, _edges_of(r, edges))
            o = f["order"]
            if "q4" not in o or np.asarray(o["q4"]).size == 0:
                continue
            cls = np.asarray(o["cls"], float)
            t_mid = 0.5 * (f["t_start"] + f["t_end"])
            rows.append([r["group"], r["name"], int(i), t_mid, cls.size,
                         np.mean(cls == 0), np.mean(cls == 1),
                         np.mean(o["q4b"]), np.mean(o["q6b"])])
            if f["t_end"] > t_last - cfg["final_window_ps"]:
                pooled[r["group"]]["q4"].append(np.asarray(o["q4"], float))
                pooled[r["group"]]["q6"].append(np.asarray(o["q6"], float))
    _write(out, "order_per_file.csv", ["group", "case", "window", "t_mid_ps", "n_polyhedra", "frac_octahedral",
            "frac_tetrahedral", "q4bar_mean", "q6bar_mean"], clock_rows(["group", "case", "window", "t_mid_ps", "n_polyhedra", "frac_octahedral",
            "frac_tetrahedral", "q4bar_mean", "q6bar_mean"], rows))

    edges_q = np.linspace(0.0, 1.0, cfg["q_bins"] + 1)
    centres = 0.5 * (edges_q[1:] + edges_q[:-1])
    hist_rows = []
    for g, d in pooled.items():
        if not d["q4"]:
            continue
        H, _, _ = np.histogram2d(np.concatenate(d["q4"]), np.concatenate(d["q6"]),
                                 bins=[edges_q, edges_q])
        for a, c4 in enumerate(centres):
            for b, c6 in enumerate(centres):
                if H[a, b] > 0:
                    hist_rows.append([g, c4, c6, int(H[a, b])])
    _write(out, "order_hist_final.csv", ["group", "q4_center", "q6_center", "count"], hist_rows)
    _write(out, "order_references.csv", ["name", "q4", "q6"],
           [[n, REFERENCES[n][0], REFERENCES[n][1]] for n in REF_NAMES])


# -------------------------------------------------------------------- transport
def export_transport(cases, out):
    dif, msd, res = [], [], []
    for r in cases:
        tr = r.get("transport")
        if not tr:
            continue
        for name, p in tr["pops"].items():
            lo, hi = p["fit_window_ps"]
            dif.append([r["group"], r["name"], name, p["n"], p["D"], p["Dxy"], p["Dz"],
                        p["alpha"], lo, hi])
            total = np.asarray(p["msd"], float).sum(axis=1)
            msd += [[r["group"], r["name"], name, float(lag), float(v)]
                    for lag, v in zip(tr["lags_ps"], total)]
        for partner, rr in tr["residence"].items():
            res += [[r["group"], r["name"], partner, float(t), float(c), rr["tau_int_ps"]]
                    for t, c in zip(rr["t"], rr["C"])]
    if not dif:
        print("[skip] no transport trajectories in any case")
        return
    _write(out, "diffusion.csv",
           ["group", "case", "population", "n_li", "D_cm2_s", "Dxy_cm2_s", "Dz_cm2_s",
            "alpha", "fit_start_ps", "fit_end_ps"], dif)
    _write(out, "msd.csv", ["group", "case", "population", "lag_ps", "msd_A2"], msd)
    # residence.csv (class / chemical group / species) is written by export_transport_v3


# ----------------------------------------------------------------- energy / kMC
def export_energy(cases, out, stride):
    rows = []
    for r in cases:
        fr = r["frames"]
        t = ck(r["name"], frames_col(fr, "t"))
        e = frames_col(fr, "energy")
        st = frames_col(fr, "stage")
        for i in _strided(t.size, stride):
            if np.isfinite(e[i]):
                rows.append([r["group"], r["name"], int(st[i]), t[i], e[i]])
    _write(out, "energy.csv", ["group", "case", "stage", "t_ps", "energy_eV"], rows)


def export_kmc(cases, out):
    ch, ev = [], []
    for r in cases:
        k = r["kmc"]
        for c in k.get("channels", []):
            ch.append([r["group"], r["name"], c["stage"], c["barrier_eV"], c["dE_eV"],
                       int(bool(c["selected"]))])
        for e in k.get("kmc_events", []):
            ev.append([r["group"], r["name"], e["stage"], e["event"], e["barrier_eV"],
                       e["dE_eV"], e["tau_ns"], e["p_unseen"]])
    _write(out, "kmc_channels.csv",
           ["group", "case", "stage", "barrier_eV", "dE_eV", "selected"], ch)
    # kmc_events.csv (with the covalent change across each kMC step) is written by export_energy_files


# ------------------------------------------------------------------- network
def _side(keys, reg):
    parts = []
    for k, n in Counter(keys).items():
        info = _info(reg, k)
        parts.append((f"{n} x " if n > 1 else "") + f"{info['id']} [{info['formula']}]")
    return " + ".join(parts)


def export_network(cases, reg, out):
    scopes = {"all": cases}
    for g in sorted({r["group"] for r in cases}):
        scopes[g] = [r for r in cases if r["group"] == g]
    edge_rows, eq_rows = [], []
    for scope, cs in scopes.items():
        fwd, first = Counter(), {}
        eqs, eq_cases = Counter(), defaultdict(set)
        for r in cs:
            for ev in r["events"]:
                if ev.get("exclude", False):        # restart artefact, not chemistry
                    continue
                for ka, kb, _n in ev["tr"]:
                    fwd[(ka, kb)] += 1
                    first[(ka, kb)] = min(first.get((ka, kb), np.inf), ck1(r["name"], ev["t"]))
                where = "MD" if ev.get("kind") == "md" else "stage/round boundary"
                key = (tuple(ev["R"]), tuple(ev["P"]), where)
                eqs[key] += 1
                eq_cases[key].add(r["name"])
        done = set()
        for (a, b) in sorted(fwd):
            if (a, b) in done:
                continue
            done.update({(a, b), (b, a)})
            n_ab, n_ba = fwd.get((a, b), 0), fwd.get((b, a), 0)
            src, dst, nf, nb = (a, b, n_ab, n_ba) if n_ab >= n_ba else (b, a, n_ba, n_ab)
            t_first = min(first.get((a, b), np.inf), first.get((b, a), np.inf))
            s_info, d_info = _info(reg, src), _info(reg, dst)
            edge_rows.append([scope, s_info["id"], d_info["id"], s_info["formula"],
                              d_info["formula"], nf, nb, nf - nb, t_first])
        for (R, P, where), n in eqs.most_common():
            eq_rows.append([scope, _side(R, reg), _side(P, reg), where, n,
                            len(eq_cases[(R, P, where)])])
    _write(out, "network_edges.csv",
           ["scope", "src_id", "dst_id", "src_formula", "dst_formula", "n_forward",
            "n_backward", "net", "first_seen_ps"], edge_rows)
    _write(out, "reaction_equations.csv",
           ["scope", "reactants", "products", "where", "n_events", "n_cases"], eq_rows)


# -------------------------------------------------------------------- main
def export_all(cases, reg_rows, out, cfg=None):
    """Write every source-data table. reg_rows: {species_key: {id, formula, class, charge}}."""
    conf = dict(EXPORT_DEFAULTS)
    conf.update((cfg or {}).get("windows", {}) or {})
    CONFIG.update(conf)
    os.makedirs(out, exist_ok=True)
    edges, member, tend = window_plan(cases, conf["n_windows"], conf["window_end_ps"],
                                      conf["min_window_coverage"], conf["min_final_cases"])
    export_windows(edges, member, tend, out)
    stride = conf["ts_stride"]
    export_timeseries(cases, out, stride)
    export_li_final(cases, out, conf["final_window_ps"])
    export_height(cases, out)
    export_species(cases, reg_rows, out)
    export_rdf_and_cn(cases, out, conf, edges, member)
    export_order(cases, out, conf, edges)
    export_transport(cases, out)
    export_energy(cases, out, stride)
    export_kmc(cases, out)
    export_network(cases, reg_rows, out)
    export_layers(cases, reg_rows, out, stride)
    export_species_timeseries(cases, reg_rows, out, stride)
    export_profiles(cases, out, conf["final_window_ps"])
    export_final_positions(cases, reg_rows, out)
    export_events(cases, reg_rows, out)
    export_boundaries(cases, out)
    export_solid_units(cases, out, stride)
    export_energy_files(cases, reg_rows, out)
    export_transport_v3(cases, reg_rows, out)
    export_order_comp(cases, out, conf["final_window_ps"])
    return conf


def main(argv=None):
    ap = argparse.ArgumentParser(description="re-export source data from sei_post caches")
    ap.add_argument("-s", "--sei-output", required=True, help="sei_post output folder")
    a = ap.parse_args(argv)
    sei = os.path.abspath(a.sei_output)
    reg = load_registry(os.path.join(sei, "species_registry.csv"))
    cases = load_cases(os.path.join(sei, "cache"))
    export_all(cases, reg, os.path.join(sei, "source_data"))


if __name__ == "__main__":
    main()


# =========================================================================== v3 tables
LAYERS = ("inner", "middle", "outer")
EVENT_CATEGORIES = ("Precursor re-formed", "Anion decomposition", "Gas release", "Solvent (EC) reduction",
                    "Inorganic C/O product", "Inorganic F/O product", "Organic coupling",
                    "Organic rearrangement")


def _els(formula):
    import re
    out = {}
    for e, n in re.findall(r"([A-Z][a-z]?)(\d*)", str(formula)):
        out[e] = out.get(e, 0) + (int(n) if n else 1)
    return out


def event_category(R, P, reg):
    """Rule-based reaction class from the classes (dictionary prefix) and formulas of the
    species that changed. Rules are applied in the order of EVENT_CATEGORIES."""
    inf = lambda keys: [(_info(reg, k)["class"], _els(_info(reg, k)["formula"])) for k in keys]
    r, p = inf(R), inf(P)
    if any(c == "precursor" for c, _ in p):
        return EVENT_CATEGORIES[0]
    if any((c == "precursor" and "C" not in e) or (c != "gas" and "C" not in e and set(e) & {"S", "N", "P"})
           for c, e in r + p):
        return EVENT_CATEGORIES[1]
    if any(c == "gas" for c, _ in p):
        return EVENT_CATEGORIES[2]
    if any(c == "precursor" and "C" in e for c, e in r):
        return EVENT_CATEGORIES[3]
    if any(c == "inorganic" and "C" in e for c, e in p):
        return EVENT_CATEGORIES[4]
    if any(c == "inorganic" for c, _ in p):
        return EVENT_CATEGORIES[5]
    nc_r = max([e.get("C", 0) for c, e in r if c in ("organic", "intermediate")] or [0])
    if any(c in ("organic", "intermediate") and e.get("C", 0) > nc_r for c, e in p):
        return EVENT_CATEGORIES[6]
    return EVENT_CATEGORIES[7]


def _ids(keys, reg):
    return " + ".join(f"{n} x {_info(reg, k)['id']}" if n > 1 else _info(reg, k)["id"]
                      for k, n in sorted(Counter(keys).items(), key=lambda t: _info(reg, t[0])["id"]))


def export_layers(cases, reg, out, stride):
    """Per-frame SEI geometry, layer composition and unit/atom counts by dictionary class."""
    rows = []
    for r in cases:
        fr = r["frames"]
        t = ck(r["name"], frames_col(fr, "t"))
        M = np.asarray(r["counts"], float)
        keys = r["count_keys"]
        cls = np.array([_info(reg, k)["class"] for k in keys])
        nat = np.array([r["species"][k]["n_atoms"] for k in keys], float)
        g = lambda c: fr.get(c, np.full(t.size, np.nan))
        for i in _strided(t.size, stride):
            u = {c: M[i, cls == c].sum() for c in ("intermediate", "organic", "inorganic", "gas", "precursor")}
            a = {c: (M[i, cls == c] * nat[cls == c]).sum() for c in u}
            rows.append([r["group"], r["name"], t[i], g("stage")[i], g("z_top")[i],
                         *[g(f"{L}_{k}")[i] for L in LAYERS for k in ("inorg", "org")],
                         g("d_min_prec")[i], g("anode_li_front")[i], g("li_motif_F")[i],
                         g("li_motif_O")[i], g("li_motif_FO")[i], g("max_cluster")[i],
                         *[u[c] for c in u], *[a[c] for c in a]])
    _write(out, "layers_timeseries.csv",
           ["group", "case", "t_ps", "stage", "z_top_A",
            *[f"{L}_{k}" for L in LAYERS for k in ("inorg", "org")],
            "d_min_precursor_A", "anode_li_front_A", "li_motif_F", "li_motif_O", "li_motif_FO",
            "max_cluster", "units_R", "units_O", "units_I", "units_G", "units_P",
            "atoms_R", "atoms_O", "atoms_I", "atoms_G", "atoms_P"], rows)


def export_species_timeseries(cases, reg, out, stride, n_top=10):
    """Counts of the n_top inorganic+gas and n_top organic+intermediate species of each case."""
    rows = []
    for r in cases:
        M = np.asarray(r["counts"], float)
        if M.size == 0:
            continue
        t = ck(r["name"], frames_col(r["frames"], "t"))
        keys = r["count_keys"]
        order = np.lexsort((-M.max(0), -M[-1]))
        pick = {"inorganic": [], "organic": []}
        for k in order:
            c = _info(reg, keys[k])["class"]
            side = "inorganic" if c in ("inorganic", "gas") else "organic" if c in ("organic", "intermediate") else None
            if side and len(pick[side]) < n_top:
                pick[side].append(k)
        for side, ks in pick.items():
            for k in ks:
                inf = _info(reg, keys[k])
                rows += [[r["group"], r["name"], side, inf["id"], inf["formula"], inf["class"],
                          inf.get("charge", ""), t[i], M[i, k]] for i in _strided(t.size, stride)]
    _write(out, "species_timeseries.csv",
           ["group", "case", "panel", "species_id", "formula", "class", "charge", "t_ps", "count"], rows)


def export_profiles(cases, out, final_ps):
    """(1) class densities per MD file (space-time map); (2) final-window profiles: mass density
    by class, Li by origin, inorganic fraction of SEI-product atoms."""
    pf, fin = [], []
    for r in cases:
        files = r["files"]
        if not files:
            continue
        zb = np.asarray(r["zbins"], float)
        zc = 0.5 * (zb[1:] + zb[:-1])
        vol = float(r["area_A2"]) * (zb[1] - zb[0])
        for fi, f in enumerate(files):
            n = max(f["prof_n"], 1)
            pc = np.asarray(f["prof_cls"], float) / n
            pl = np.asarray(f["prof_li"], float) / n
            ino, org = pc[2] + pl[2], pc[1] + pl[3]
            pf += [[r["group"], r["name"], fi, f["stage"], f["round"], 0.5 * (f["t_start"] + f["t_end"]),
                    z, ino[k] / vol * 1e3, org[k] / vol * 1e3, pc[0][k] / vol * 1e3]
                   for k, z in enumerate(zc)]
        t_last = max(f["t_end"] for f in files)
        sel = [f for f in files if f["t_end"] > t_last - final_ps] or files[-1:]
        n = max(sum(f["prof_n"] for f in sel), 1)
        pm = np.sum([f["prof_mass"] for f in sel], 0) / n * 1.66053906660 / vol     # g/cm3
        tg = np.sum([f["prof_li_tag"] for f in sel], 0) / n / vol * 1e3
        pc = np.sum([f["prof_cls"] for f in sel], 0) / n
        pl = np.sum([f["prof_li"] for f in sel], 0) / n
        ino, org = pc[2] + pl[2], pc[1] + pl[3]
        tot = ino + org
        fi_ = np.where(tot * n >= 3, ino / np.maximum(tot, 1e-12), np.nan)
        zt = np.nanmean([f.get("z_top_mean", np.nan) for f in sel])
        for k, z in enumerate(zc):
            fin.append([r["group"], r["name"], z, *pm[:, k], pm[:, k].sum(), tg[0, k], tg[1, k],
                        ino[k] / vol * 1e3, org[k] / vol * 1e3, fi_[k], zt, len(sel)])
    _write(out, "profiles_per_file.csv", ["group", "case", "file", "stage", "round", "t_mid_ps", "z_A", "inorg_nm3", "org_nm3",
            "precursor_nm3"], clock_rows(["group", "case", "file", "stage", "round", "t_mid_ps", "z_A", "inorg_nm3", "org_nm3",
            "precursor_nm3"], pf))
    _write(out, "profiles_final.csv",
           ["group", "case", "z_A", "rho_precursor", "rho_organic", "rho_inorganic", "rho_gas", "rho_li",
            "rho_total", "li_anode_nm3", "li_salt_nm3", "inorg_nm3", "org_nm3", "f_inorg", "z_top_A",
            "n_files"], fin)


def export_final_positions(cases, reg, out):
    fr_rows, li_rows = [], []
    for r in cases:
        f = r.get("final")
        if not f:
            continue
        for k, z, n in zip(f["frag_keys"], f["frag_zrel"], f["frag_natoms"]):
            inf = _info(reg, k)
            fr_rows.append([r["group"], r["name"], inf["id"], inf["formula"], inf["class"], inf.get("charge", ""),
                            z, int(n), f["z_top"]])
        for s, z in zip(f["li_state"], f["li_zrel"]):
            li_rows.append([r["group"], r["name"], LI_STATES[int(s)], z, f["z_top"]])
    _write(out, "final_fragments.csv",
           ["group", "case", "species_id", "formula", "class", "charge", "z_A", "n_atoms", "z_top_A"], fr_rows)
    _write(out, "final_li.csv", ["group", "case", "state", "z_A", "z_top_A"], li_rows)


def export_boundaries(cases, out):
    """round_boundaries.csv: continuity of every round restart inside a stage (case_analysis)."""
    rows = []
    for r in cases:
        for b in r.get("boundaries") or []:
            rows.append([r["group"], r["name"], b["stage"], b["from_file"], b["to_file"],
                         b["median_A"], b["p99_A"], b["infile_median_max_A"], b["infile_p99_max_A"],
                         b["n_frames_to_file"], b.get("median_ratio", ""), b.get("p99_ratio", ""), b["verdict"]])
    _write(out, "round_boundaries.csv", ["group", "case", "stage", "from_file", "to_file", "median_A",
                                         "p99_A", "infile_median_max_A", "infile_p99_max_A",
                                         "n_frames_to_file", "median_ratio", "p99_ratio", "verdict"], rows)
    return rows


def export_events(cases, reg, out):
    rows = []
    for r in cases:
        for ev in r["events"]:
            rows.append([r["group"], r["name"], ck1(r["name"], ev["t"]), ev["stage"], ev["round"], ev["kind"],
                         event_category(ev["R"], ev["P"], reg), ev["z_rel"], ev.get("n_li_ion", np.nan),
                         ev.get("n_li_metal", np.nan), ev.get("n_atoms", np.nan),
                         _ids(ev["R"], reg), _ids(ev["P"], reg), bool(ev.get("reversal", False))])
    _write(out, "events.csv", ["group", "case", "t_ps", "stage", "round", "kind", "category", "z_rel_A",
                               "n_li_ion", "n_li_metal", "n_atoms", "reactants", "products", "reversal"], rows)


def export_solid_units(cases, out, stride):
    from .graph import SOLID_FAMILIES, solid_family
    rows = []
    for r in cases:
        M = np.asarray(r["counts"], float)
        if M.size == 0:
            continue
        t = ck(r["name"], frames_col(r["frames"], "t"))
        fam = np.array([solid_family(k, r["species"][k]["cls"]) or "" for k in r["count_keys"]])
        for i in _strided(t.size, stride):
            c = [M[i, fam == f].sum() for f in SOLID_FAMILIES]
            tot = sum(c)
            rows.append([r["group"], r["name"], t[i], tot, *[x / tot if tot else np.nan for x in c]])
    _write(out, "solid_units.csv", ["group", "case", "t_ps", "n_units", *SOLID_FAMILIES], rows)


def export_energy_files(cases, reg, out):
    """Energy per MD file (mean/std/min/max of frame energies), MD-round records (E_ref of the
    0 K quench written by the simulator), and the covalent change observed across each kMC step."""
    ef, mr, kr = [], [], []
    for r in cases:
        fr = r["frames"]
        t, e = ck(r["name"], frames_col(fr, "t")), frames_col(fr, "energy")
        st, rd = frames_col(fr, "stage"), frames_col(fr, "round")
        for (s, q) in sorted(set(zip(st.tolist(), rd.tolist()))):
            m = (st == s) & (rd == q) & np.isfinite(e)
            if m.any():
                ef.append([r["group"], r["name"], int(s), int(q), t[m].min(), t[m].max(), e[m].mean(),
                           e[m].std(), e[m].min(), e[m].max(), int(m.sum())])
        k = r["kmc"]
        for x in k.get("md_rounds", []):
            mr.append([r["group"], r["name"], x.get("stage"), x.get("round"), x.get("trigger"),
                       x.get("E_ref"), x.get("dE_relax"),
                       ck1(r["name"], x["time_md_ps"]) if x.get("time_md_ps") is not None else None,
                       x.get("quench_reliable")])
        t_end = {}
        for s, tt in zip(st.tolist(), t.tolist()):
            t_end[int(s)] = max(t_end.get(int(s), -np.inf), tt)
        for x in k.get("kmc_events", []):
            s = x.get("stage")
            evs = [ev for ev in r["events"] if ev["kind"] == "stage_boundary" and s is not None
                   and int(ev["stage"]) == int(s) + 1]
            if evs:
                big = max(evs, key=lambda ev: ev.get("n_atoms", 0))
                cat, rx = event_category(big["R"], big["P"], reg), f"{_ids(big['R'], reg)} -> {_ids(big['P'], reg)}"
            else:
                cat, rx = "no covalent change", ""
            kr.append([r["group"], r["name"], s, x.get("event"), t_end.get(int(s), np.nan) if s is not None else np.nan,
                       x.get("barrier_eV"), x.get("dE_eV"), x.get("tau_ns"), x.get("p_unseen"), cat, rx, len(evs)])
    _write(out, "energy_per_file.csv", ["group", "case", "stage", "round", "t_start_ps", "t_end_ps",
                                         "E_mean_eV", "E_std_eV", "E_min_eV", "E_max_eV", "n_frames"], ef)
    _write(out, "md_rounds.csv", ["group", "case", "stage", "round", "trigger", "E_ref_eV", "dE_relax_eV",
                                  "time_md_ps", "quench_reliable"], mr)
    _write(out, "kmc_events.csv", ["group", "case", "stage", "event", "t_md_ps", "barrier_eV", "dE_eV",
                                   "tau_ns", "p_unseen", "category", "reaction", "n_boundary_events"], kr)


def export_transport_v3(cases, reg, out):
    modes, ions, res = [], [], []
    for r in cases:
        tr = r.get("transport")
        if not tr:
            continue
        for name, m in tr.get("modes", {}).items():
            modes.append([r["group"], r["name"], name, m["rattle"], m["hop"], m["vehicular"], m["hop_rate_ps"],
                          m["hop_flux_share"], m["n_windows"], tr["mode_lag_ps"]])
        io_ = tr.get("ions", {})
        for i in np.flatnonzero(io_.get("base", [])):
            ions.append([r["group"], r["name"], int(i), LI_STATES[int(io_["state"][i])], int(io_["tag"][i]),
                         io_["z_rel"][i], io_["layer"][i], io_["partner"][i], io_["f_inorg"][i],
                         io_["span_A"][i], io_["D_ion"][i], io_["tier"][i], io_["msd_last_A2"][i]])
        for kind, key in (("class", "residence"), ("group", "residence_group"), ("species", "residence_species")):
            for name, rr in (tr.get(key) or {}).items():
                lab = name
                if kind == "species":
                    inf = _info(reg, name)
                    lab = f"{inf['id']}|{inf['formula']}|{inf['class']}|{inf.get('charge', '')}"
                res += [[r["group"], r["name"], kind, lab, float(t), float(c), rr["tau_int_ps"],
                         rr.get("tau_half_ps", np.nan), rr["n_runs"], int(rr["decayed_below_1e"])]
                        for t, c in zip(rr["t"], rr["C"])]
    if not ions:
        return
    _write(out, "transport_modes.csv", ["group", "case", "population", "rattle", "hop", "vehicular",
                                        "hop_rate_ps", "hop_flux_share", "n_windows", "lag_ps"], modes)
    _write(out, "li_ions.csv", ["group", "case", "li", "state_t0", "tag", "z_rel_A", "layer", "partner",
                                "f_inorg", "span_A", "D_cm2_s", "tier", "msd_last_A2"], ions)
    _write(out, "residence.csv", ["group", "case", "kind", "partner", "t_ps", "survival", "tau_int_ps",
                                  "tau_half_ps", "n_runs", "decayed"], res)


def export_order_comp(cases, out, final_ps):
    from .order import COMP_NAMES
    rows = []
    for r in cases:
        files = r["files"]
        if not files:
            continue
        t_last = max(f["t_end"] for f in files)
        for f in files:
            o = f["order"]
            if "comp" not in o or np.asarray(o["comp"]).size == 0:
                continue
            comp, cls = np.asarray(o["comp"]), np.asarray(o["cls"])
            for ci, cn in enumerate(COMP_NAMES[:3]):
                m = comp == ci
                if m.any():
                    rows.append([r["group"], r["name"], 0.5 * (f["t_start"] + f["t_end"]), cn, int(m.sum()),
                                 np.mean(o["q6b"][m]), np.mean(o["q4b"][m]), np.mean(cls[m] == 0),
                                 np.mean(cls[m] == 1), int(f["t_end"] > t_last - final_ps)])
    _write(out, "order_by_composition.csv", ["group", "case", "t_mid_ps", "composition", "n_polyhedra",
                                             "q6bar_mean", "q4bar_mean", "frac_octahedral", "frac_tetrahedral",
                                             "final_window"], clock_rows(["group", "case", "t_mid_ps", "composition", "n_polyhedra",
                                             "q6bar_mean", "q4bar_mean", "frac_octahedral", "frac_tetrahedral",
                                             "final_window"], rows))
