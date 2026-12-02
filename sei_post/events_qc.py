"""Reversal (flicker) bookkeeping for reaction events.

An elementary event A->B followed, within a short window, by B->A is a reversal: the same
atoms went back to their previous fragments. Most such pairs come from a distance-based bond
switching on and off at its cut-off (identity flicker), not from chemistry. The pairs are
flagged in events.csv, excluded from the reaction-branching statistics (Fig06d), and traced
separately by the diagnostics. Nothing is deleted: a transient that moves forward (A->X, X->Z,
Z != A) is never flagged.
"""
from __future__ import annotations

import csv
import os

import numpy as np


def _key(e):
    return tuple(sorted(e["R"])), tuple(sorted(e["P"]))


def reversal_window(cfg, dt):
    """Window in ps: the configured value, but never shorter than 1.5 dump intervals."""
    w = float((cfg.get("events") or {}).get("flicker_window_ps", 0.3))
    return max(w, 1.5 * dt)


def mark_reversals(results, cfg):
    """Flag reversed event pairs in place (e['reversal'], e['reversal_lag_ps']).
    Returns per-case rows and the list of lags of all reversed pairs."""
    rows, lags = [], []
    for r in results:
        t = np.asarray(r["frames"]["t"], float)
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
        W = reversal_window(cfg, dt)
        ev = sorted(r["events"], key=lambda e: e["t"])
        for e in ev:
            e["reversal"] = False
            e["reversal_lag_ps"] = float("nan")
        pairs = 0
        for i, e in enumerate(ev):
            if e["reversal"]:
                continue
            R, P = _key(e)
            for f in ev[i + 1:]:
                if f["t"] - e["t"] > W + 1e-9:
                    break
                if f["reversal"]:
                    continue
                if _key(f) == (P, R):
                    lag = float(f["t"] - e["t"])
                    e["reversal"] = f["reversal"] = True
                    e["reversal_lag_ps"] = f["reversal_lag_ps"] = lag
                    lags.append(lag)
                    pairs += 1
                    break
        n = len(ev)
        rows.append(dict(group=r["group"], case=r["name"], dt_ps=round(dt, 4), window_ps=round(W, 4),
                         n_events=n, n_reversed=2 * pairs,
                         pct_reversed=round(100.0 * 2 * pairs / max(n, 1), 2)))
    return rows, lags


def write_event_qc(rows, lags, src_dir):
    """Write event_reversal_by_case.csv and reversal_lag_histogram.csv. Returns (reversed, total)."""
    os.makedirs(src_dir, exist_ok=True)
    cols = ["group", "case", "dt_ps", "window_ps", "n_events", "n_reversed", "pct_reversed"]
    with open(os.path.join(src_dir, "event_reversal_by_case.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow([r[c] for c in cols])
    dt = float(np.median([r["dt_ps"] for r in rows])) if rows else 0.1
    if lags:
        edges = np.arange(0.0, max(lags) + dt + 1e-9, dt)
        cnt, _ = np.histogram(lags, bins=edges)
    else:
        edges, cnt = np.array([0.0, dt]), np.array([0])
    with open(os.path.join(src_dir, "reversal_lag_histogram.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["lag_start_ps", "lag_end_ps", "n_pairs"])
        for i, c in enumerate(cnt):
            w.writerow([round(float(edges[i]), 4), round(float(edges[i + 1]), 4), int(c)])
    tot_e = sum(r["n_events"] for r in rows)
    tot_r = sum(r["n_reversed"] for r in rows)
    return tot_r, tot_e


def rejudge_boundaries(results, cfg):
    """Re-judge every round restart from the statistics stored by the analysis (no re-analysis).

    A restart is a jump when its median displacement exceeds median_factor x, or its 99th percentile
    p99_factor x, the largest value between consecutive frames of the new round (defaults 1.6 and 2.5:
    restarts from a different structure give 2-4x in the median; ordinary restarts 1.0-1.3x).
    Events at jumps keep their place in the event chain (every species must trace back to the initial
    molecules); with round_jump_rule.exclude_events = true they are left out of networks and pathways.
    Returns rows for source_data/round_boundaries.csv."""
    import re
    rule = {"median_factor": 1.6, "p99_factor": 2.5, "exclude_events": False, **(cfg.get("round_jump_rule") or {})}
    fm, fp, excl = float(rule["median_factor"]), float(rule["p99_factor"]), bool(rule["exclude_events"])
    pat = re.compile(r"^stage_(\d+)_md_(\d+)\.")
    n_jump = n_ev = 0
    for r in results:
        jumps = set()
        for b in r.get("boundaries") or []:
            mm, pm = b.get("infile_median_max_A"), b.get("infile_p99_max_A")
            ok = mm is not None and pm is not None and np.isfinite(mm) and np.isfinite(pm)
            jump = bool(ok and (b["median_A"] > fm * mm or b["p99_A"] > fp * pm))
            note = "" if ok else " (no baseline)"
            b["verdict"] = ("jump" if jump else "continuous") + note
            if ok:
                b["median_ratio"] = round(b["median_A"] / mm, 3)
                b["p99_ratio"] = round(b["p99_A"] / pm, 3)
            m = pat.match(str(b.get("to_file", "")))
            if jump and m:
                jumps.add((int(m.group(1)), int(m.group(2))))
                n_jump += 1
        for ev in r["events"]:
            if ev.get("kind") in ("round_jump", "round_boundary"):
                j = (int(ev.get("stage", -1)), int(ev.get("round", -1))) in jumps
                ev["kind"] = "round_jump" if j else "round_boundary"
                ev["exclude"] = bool(j and excl)
                n_ev += int(j)
    print(f"[boundaries] {n_jump} restart jump(s) (median > {fm} x or p99 > {fp} x the in-round maximum); "
          f"{n_ev} event(s) there are {'excluded' if excl else 'kept (labelled round_jump)'}")
