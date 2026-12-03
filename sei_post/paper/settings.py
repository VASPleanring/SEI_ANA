"""Defaults of the YAML block ``paper:`` (Figures 3-5 of the manuscript, step 'paper').

Every key is optional. install_paper.py adds DEFAULTS['paper'] = {} to config.py so that load_config passes the
block through; sei_post.paper also reads it directly from the YAML when it runs on its own.
"""
from __future__ import annotations

import copy

VERSION = "paper-1.0"          # atom-pass cache version (unchanged since v6.19: caches are reused)
FIG_VERSION = "paper-figs-3.0"  # v6.24: MD + kMC clock only, no stages

PAPER_DEFAULTS = {
    "enabled": True,
    "with_all": False,             # True: also run in a full run (--only all)
    # ------------------------------------------------------------ atom-level pass (track.py)
    "frame_stride": None,          # None = frame_stride of the main analysis
    "sample_ps": 1.0,
    "block_ps": 5.0,
    "z_range_A": [-6.0, 45.0],
    "dz_A": 0.5,
    "env_r_metal_A": 3.0,
    "env_d_max_A": 15.0,
    "li_cn_extra": {"C": 2.50},
    "workers": None,
    # ------------------------------------------------------------ event definitions (analysis.py)
    "persist_ps": 0.5,
    "coincide_ps": 0.2,
    "persist_sensitivity": [0.2, 0.5, 1.0, 2.0],
    # ------------------------------------------------------------ MD + kMC clock (clock.py, docs/TIME_CLOCK.md)
    "clock_step": 0.02,            # grid step in u = log10(1 + t / ps)
    "clock_smooth": 0.05,          # Gaussian smoothing of the group mean, in decades
    "min_cases": 2,                # a group mean needs at least this many trajectories ...
    "min_case_frac": 0.5,          # ... and at least this fraction of the trajectories of the group
    "case_outlier_sd": 2.0,        # diagnostics: trajectory deviating from the others by more SD than this
    "smooth_A": 0.75,
    "preformed_A": 5.0,            # first-block z_sei above this = pre-formed SEI (logged)
    # ------------------------------------------------------------ SEI boundary (zones.sei_boundary)
    "sei_phi": 0.5,
    "sei_persist_A": 2.0,
    # ------------------------------------------------------------ zones and species (zones.py, Fig 4)
    "final_window_ps": 100.0,
    "n_zones": 3,
    "zone_min_width_A": 2.0,
    "zone_features": ["C (carbide)", "O2-", "F-", "glycolate", "CO3 2-", "alkyl carbonate", "anion fragment",
                      "other inorganic", "other organic", "gas", "electrolyte"],
    # reference depth order, inner -> outer (Fig 4b). Default = the order of the figure plan; CHECK against the
    # cited cryo-XPS depth profile and set xps_reference to the citation.
    "xps_order": ["C (carbide)", "O2-", "glycolate", "F-", "CO3 2-"],
    "xps_reference": "reference depth order (paper.xps_order)",
    "representative_case": None,
    "representative_group": None,
    "profile_scope": "group",
    "anion_groups_mixed": ["LiFSI:LiPF6"],
    # ------------------------------------------------------------ Fig 5 (v6.21)
    "depth_bin_A": 1.0,            # Fig 5b: bins of the opening height (pooled over all trajectories)
    "depth_range_A": [-2.0, 30.0],
    # v6.27: species IDs written under the Fig 5a scheme (checked against species_registry.csv by formula)
    "fig5_ids": {"EC": "ID-001", "acyl_open": "ID-004", "alkyl_open": "ID-005", "CO": "ID-173",
                 "glycolate": "ID-092", "C2H4": "ID-174", "CO3": "ID-154"},
    "fig5_env_metric": "z_rel_A",  # Fig 5d: z_rel_A (opening height) | d_metal_Li_A (distance to metallic Li)
    # ------------------------------------------------------------ SI: CO evolution (co_evolution.py)
    "co_evolution": True,          # follow the C and the O of every CO formed from the EC carbonyl to the last frame
    # ------------------------------------------------------------ DFT / C3 (dft.py)
    "dft_csv": None,
    "dft_n_examples": 3,
    "dft_cluster_A": 6.0,
    "c3": "auto",
    "c3_max_dE_eV": 0.0,
    "c3_max_barrier_eV": 1.0,
    # ------------------------------------------------------------ outputs
    "snapshot_slab_A": 10.0,
    "snapshot_window_ps": 20.0,
    "snapshot_group": "LiFSI",     # Fig 3a: representative trajectory of this electrolyte (v6.25: LiFSI)
    "snapshot_growth": [0.5, 0.9], # Fig 3a: frames where the smoothed z_sei first reaches these fractions of its
                                   # final value and stays there for snapshot_hold_ps
    "snapshot_hold_ps": 50.0,
    "logs": True,
    "diagnostics": True,
}


def paper_config(cfg):
    """cfg['paper'] merged over PAPER_DEFAULTS (nested dicts merged one level)."""
    pc = copy.deepcopy(PAPER_DEFAULTS)
    user = (cfg or {}).get("paper") or {}
    for k, v in user.items():
        if isinstance(v, dict) and isinstance(pc.get(k), dict):
            pc[k].update(v)
        else:
            pc[k] = v
    if pc.get("frame_stride") is None:
        pc["frame_stride"] = int((cfg or {}).get("frame_stride", 1) or 1)
    if pc.get("final_window_ps") is None:
        pc["final_window_ps"] = float(((cfg or {}).get("windows") or {}).get("final_window_ps", 20.0))
    if pc.get("workers") is None:
        pc["workers"] = int((cfg or {}).get("workers", 4) or 4)
    return pc
