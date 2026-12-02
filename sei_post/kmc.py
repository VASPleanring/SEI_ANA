"""Reads the records written by sei_akmc_v3.py itself:
evolution_summary.json (timeline: md_round / perturb_round / kmc_event /
basin_hopping) and neb_paths/stage_*_channels.json (all valid NEB channels).
Nothing is estimated here: missing files simply give empty tables."""
from __future__ import annotations

import glob
import json
import os
import re


def read_kmc_records(case: dict) -> dict:
    out = {"kmc_events": [], "md_rounds": [], "perturb_rounds": [],
           "basin_hops": [], "channels": [], "totals": {}, "termination": {}}
    evo = case.get("evolution")
    if evo and os.path.isfile(evo):
        try:
            with open(evo, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            out["totals"] = data.get("totals", {}) or {}
            out["termination"] = data.get("termination", {}) or {}
            for e in data.get("timeline", []) or []:
                typ = e.get("type")
                if typ == "kmc_event":
                    out["kmc_events"].append({
                        "stage": e.get("stage"), "event": e.get("event_idx"),
                        "barrier_eV": e.get("barrier_eV"), "dE_eV": e.get("delta_E_rxn_eV"),
                        "tau_ns": e.get("tau_ns"), "tau_lower_ns": e.get("tau_lower_ns"),
                        "p_unseen": e.get("p_unseen")})
                elif typ == "md_round":
                    out["md_rounds"].append({k: e.get(k) for k in
                                             ("stage", "round", "trigger", "dE_relax", "E_ref",
                                              "quench_reliable", "time_md_ps")})
                elif typ == "perturb_round":
                    out["perturb_rounds"].append({k: e.get(k) for k in
                                                  ("stage", "round", "attempts", "new_candidates",
                                                   "coarse_passed", "valid_new")})
                elif typ == "basin_hopping":
                    out["basin_hops"].append({"stage": e.get("stage"), "dE_eV": e.get("dE")})
        except Exception as exc:  # corrupted json: report, do not invent
            out["error"] = f"{evo}: {exc}"
    for fp in sorted(glob.glob(os.path.join(case.get("neb_dir", ""), "stage_*_channels.json"))):
        m = re.search(r"stage_(\d+)_channels", os.path.basename(fp))
        try:
            with open(fp, "r", encoding="utf-8") as fh:
                d = json.load(fh)
            for ch in d.get("channels", []):
                out["channels"].append({
                    "stage": int(m.group(1)) if m else d.get("stage"),
                    "barrier_eV": ch.get("barrier_eV"), "dE_eV": ch.get("delta_E_rxn_eV"),
                    "selected": bool(ch.get("selected", False))})
        except Exception:
            continue
    return out
