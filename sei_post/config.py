"""Configuration: defaults + YAML input (groups -> case paths)."""
from __future__ import annotations

import copy
import os

# All analysis parameters live here. Values marked (MD) are copied from the
# simulation script (sei_akmc_v3.py) so that post-processing uses the SAME
# chemical definitions as the simulation itself.
DEFAULTS = {
    "output_dir": "sei_post_outputs",
    "workers": 4,
    "frame_stride": 1,            # analyse every n-th dumped frame (dump = 100 fs in MD)
    "dump_fs": 100.0,             # only used if a frame header lacks time_ps
    "bond_filter_half_window": 2,  # bond kept if present in majority of 2w+1 frames
    "events": {"flicker_window_ps": 0.3},  # A->B then B->A within this window = reversal (flicker)
    # two-threshold bonds: formed at d <= on_scale*d_cut, broken only at d > off_scale*d_cut
    # (on = off = 1.0 reproduces the single cut-off of v1-v5)
    "bond_hysteresis": {"enabled": True, "on_scale": 1.0, "off_scale": 1.12},
    # a round restart is a jump when its median or p99 displacement exceeds factor x the largest
    # frame-to-frame value inside the new round; events there are labelled 'round_jump'
    "round_jump": {"factor": 1.25, "baseline_pairs": 40},
    # re-judged at report time from the stored statistics (no re-analysis): a restart is a jump when
    # its median > median_factor x or its p99 > p99_factor x the in-round maximum; events at jumps
    # stay in the event chain unless exclude_events is true
    "round_jump_rule": {"median_factor": 1.6, "p99_factor": 2.5, "exclude_events": False},
    # radial distribution functions at four moments of every trajectory (rdf_snap.py, step 'rdf')
    "rdf_snapshots": {"enabled": True, "window_ps": 5.0, "frame_stride": 2, "r_max": 8.0, "dr": 0.05,
                      "pairs": ["Li-F", "Li-O", "Li-Li", "Li-C", "Li-S", "Li-P"], "centres": "mobile",
                      "points": [{"label": "initial", "at": "start"},
                                 {"label": "end of first MD stage", "stage_end": 1, "t_ps": 120.0},
                                 {"label": "middle (~1000 ps)", "stage_end_near": 1000.0, "t_ps": 1000.0},
                                 {"label": "final", "at": "end"}],
                      "workers": None},
    # v6.13: union reaction networks with reaction time (plots/fig_network_union.py, step 'union'); sub-blocks
    # 'all' (every species, large page) and 'key' (main products and their routes) take any network.* key
    "network_union": {"enabled": True, "figures": ["all", "key"], "scopes": "all", "methods": "all",
                      "time": "median", "node_time": True, "time_range_ps": None, "bond_lw_pt": 1.0,
                      "atom_label_bold": True, "edge_alpha": 0.85, "edge_lw_min": 0.5, "edge_lw_max": 3.4,
                      "all": {"style": "tree", "top_n": 999, "min_net_events": 1, "keep_in": 2, "keep_out": 2,
                              "page_mm": [177.8, 215], "id_pt": 7.5, "formula_pt": 6.5, "row_mm": 5.0,
                              "width_mm": 177.8, "alt_frac": 0.6, "max_alt": 1, "max_height_mm": 215,
                              "extra_hide_ids": ["I2", "I3"],
                              "structure_scale": 0.9, "gap_y_mm": 5.5},
                      "key": {"top_products": 10, "include_force_ids": True, "extra_ids": [], "keep_in": 1,
                              "keep_out": 0, "width_mm": 177.8, "max_height_mm": 215, "structure_scale": 1.05,
                              "min_structure_scale": 0.7, "fit_page": True, "gap_y_mm": 5.5}},
    # v6.14: species renumbered 1, 2, 3, ... (old dictionary IDs in species_id_map.csv); order first_seen | class |
    # abundance; prefix e.g. "S" gives S1, S2, ...
    "species_ids": {"enabled": True, "prefix": "ID-", "pad": 3, "order": "class_first_seen",
                    "freeze": True, "lock_file": "species_ids_lock.csv"},       # v6.18: IDs never change
    # v6.14: reaction stages (ps): stage I 0-120, stage II 120-1000, stage III > 1000 (None = end of the longest run)
    "reaction_stages_ps": [0.0, 120.0, 1500.0, None],
    "stage_lines": True,          # v6.16: dashed stage boundaries on the MD-time axes of the summary figures
    "growth_figure": {"layout": "row", "panel_height_mm": 58.0},   # v6.16: Fig06A_sei_growth_abc
    "si_legacy_rdf": False,
    # v6.11: one energy basis for all cases (sei_post/energy_align.py). target MACE: the D3 energy is removed from
    # the MD + kMC cases (sei_akmc_v3 used MACE + D3, md_nvt_fast MACE). method auto: energy_audit.py tables if
    # present, else the pure-MD partner (median difference over window_ps), else the per-atom shift of the group.
    # stored: {group or case: "MACE" | "MACE+D3"} overrides the default (MD+kMC -> MACE+D3, pure MD -> MACE)
    "energy_basis": {"target": "MACE", "method": "auto", "window_ps": [5.0, 50.0], "check_window_ps": [50.0, 100.0],
                     "stored": {}, "dir": None, "min_frames": 20, "series_ps": 300.0, "model": None},
    # v6.11: Li lattice order (sei_post/lattice.py): calibrated q6 bond order of the anode crystal and of ordered
    # Li domains in the interphase; frames every dt_ps
    "lattice": {"enabled": True, "dt_ps": 10.0, "avg_frames": 10, "rmax_A": 4.2, "k_max": 20,
                "sigma_A": [0.10, 0.15], "calib_height_A": 3.5, "ref_window_ps": [5.0, 25.0],
                "min_solid_bonds": 3, "min_solid_frac": 0.5, "min_cluster": 6, "anion_A": 2.6,
                "metal_li_A": 3.4, "metal_min_li": 6, "profile_dz_A": 1.0, "window_ps": 50.0, "workers": None},
    # pure MD cases without transport_unwrapped.extxyz: Li transport from the last window_ps of the trajectory
    "transport_md": {"enabled": True, "window_ps": 20.0},
    # pure MLFF-MD versus MD + kMC: pairs [[MD+kMC group, MD group], ...]; empty = automatic by name
    "compare": {"pairs": []},
    # Steinhardt order of the inorganic SEI (order_bop.py, STEINHARDT_DESIGN.md): analysed every dt_ps;
    # thermal_sigma_A = displacement of the reference lattices; d6_threshold / xi = solid-like bond / site
    "order_bop": {"enabled": True, "dt_ps": 10.0, "min_sites": 6, "d6_threshold": 0.70, "xi": 7,
                  "thermal_sigma_A": [0.10, 0.15], "li_anion_A": 2.6, "li_li_A": 3.4, "li_min_li": 8,
                  "min_nn": {"F": 10, "O": 10, "Li": 12}, "neighbor_complete_frac": 0.8,
                  "k_max": 24, "cluster_min": 10, "write_sites": True, "workers": None},
    # the same MD round written twice (.extxyz and .xyz): read only the .extxyz copy (io.discover_case)
    # covalent bond cut-offs (A). First block = BOND_CUTOFFS of the MD script (MD).
    "bond_cutoffs": {
        "C-C": 1.65, "C-O": 1.55, "C-H": 1.25, "C-N": 1.55, "C-F": 1.50,
        "H-O": 1.15, "H-N": 1.15, "N-S": 1.85, "O-S": 1.70, "F-S": 1.85,
        "S-S": 2.25, "F-P": 1.85, "O-P": 1.85,
        # pairs absent from the MD reactive list, needed to close fragments
        "H-H": 0.90, "F-H": 1.15, "C-S": 1.95, "C-P": 2.00, "N-O": 1.55,
        "N-N": 1.60, "O-O": 1.60, "P-P": 2.40, "H-S": 1.50, "H-P": 1.55,
        "N-P": 1.85,
    },
    # Li-X first-shell cut-offs (MD: LI_COORD_CUTOFFS)
    "li_coord_cutoffs": {"F": 2.40, "O": 2.45, "N": 2.40, "S": 2.70},
    "li_metal_cutoff": 3.25,         # (MD) LI_METALLIC_CUTOFF
    "li_metal_min_neighbors": 3,     # (MD) MIN_LI_LI_NEIGHBORS
    "profile": {"z_min": -5.0, "z_max": 45.0, "dz": 1.0},
    "rdf": {"r_max": 6.0, "dr": 0.025, "elements": ["F", "O", "N", "S", "P", "C"],
            "frame_stride": 5, "n_windows": 4},
    "order": {"frame_stride": 10, "min_neighbors": 4, "li_li_cutoff": 3.6,
              "match_tol": 0.12},
    "transport": {"frame_stride": 1, "fit_start_frac": 0.2, "fit_end_frac": 0.6,
                  "max_lag_frac": 0.5, "residence_gap_ps": 0.5,
                  # G0 = mobile Li+ that stays in an inorganic shell (time fraction >= pin_inorg_frac)
                  # and never moves farther than pin_span_A from its start; others are 'active'.
                  "pin_inorg_frac": 0.5, "pin_span_A": 1.25,
                  # descriptive split of active Li+ by their own D: G1 <= q1 < G2 <= q2 < G3
                  "tier_quantiles": [0.35, 0.75],
                  # transport modes over a lag of mode_lag_ps (rattling / hop / vehicular)
                  "mode_lag_ps": 1.0, "r_cage_A": 1.0, "shell_keep_jaccard": 0.5,
                  "min_runs_species": 20},
    # SEI top = percentile of the heights of SEI-product atoms (see case_analysis._layers)
    "layers": {"z_top_percentile": 95.0, "min_product_atoms": 10},
    # Li counted around reaction events (pre-reaction microenvironment)
    "event_li_cutoffs": {"ion": 2.45, "metal": 2.85},
    # figures: per-case figure sets and file formats
    "formats": ["png", "pdf"],
    # reaction network (fig_network): selection, forced species, page size
    "network": {"top_n": 21, "min_top_n": 21, "min_net_events": 2, "keep_in": 2, "keep_out": 1,
                "keep_strong_frac": 0.5, "edge_labels": "none", "edge_color": "light", "edge_alpha": 0.45,
                "width_mm": 177.8, "max_height_mm": 215, "panel_label": "",
                "show_title": True,
                "force_ids": ["O55", "O49", "R110", "R186", "R187", "R192", "O84"], "scopes": "groups",
                # products whose route from the initial molecules is drawn; number of main final
                # products added; species never drawn; charge text replacing the dictionary charge
                "route_targets": [], "top_products": 10, "hide_ids": ["R106", "O56", "R191"],
                "charge_overrides": {"I7": "x-", "I5": "x-", "I28": "x-", "I15": "x-", "I25": "x-", "I43": "x-",
                                     "I27": "x-", "R107": "x-"},
                # v6.14: species drawn as formula only (by dictionary or new ID) and formula text overrides
                "text_only_ids": ["R115", "O57", "R112", "R114", "R113", "R107"],
                "formula_overrides": {"R107": "COPF"},
                # v6.15: rules by formula (element counts, any order), independent of the numbering
                "by_formula": {"text_only": ["CO2S", "COS"], "formula": {"COS": "SCO"},
                               "charge": {"P2": "x-", "P2F3": "x-"}},
                "gallery_structure_scale": 0.85, "gallery_atom_pt_min": 4.8,      # v6.17: larger atlas drawings
                # v6.16: settings of Fig3_network_all only (any network key; hide_ids are added to network.hide_ids)
                # v6.18: Fig3_network_all on an A4 page; every key below is in the YAML (network.fig3_all)
                "fig3_all": {"hide_ids": [], "page": "a4_landscape", "fit_page": True,
                             "structure_scale": 1.6, "min_structure_scale": 0.8, "bond_lw_pt": 1.5,
                             "atom_label_bold": True, "atom_label_pt_min": 6.5, "atom_label_pt_max": 8.0,
                             "id_pt": 11.0, "formula_pt": 8.5, "textnode_pt": 11.5,
                             "node_max_w_mm": 34.0, "node_max_h_mm": 30.0,
                             "col_gap_first_mm": 12.0, "col_gap_mm": 7.0, "col_gap_wide_n": 4, "col_gap_wide_mm": 12.0,
                             "col_gap_last_mm": 6.0, "col_gap_last_n": 2, "gap_y_mm": 3.0,
                             "edge_lw_min": 0.6, "edge_lw_max": 3.4, "old_id_figure": True},
                "routes_uniform": True,
                # the same network in further styles: stage colours, formulas only, route atlas
                "designs": ["A", "B", "C", "D", "E"], "styles": [],
                "structure_scale": 1.0, "min_structure_scale": 0.6,
                # EC on top of the precursor column; inorganic and gas nodes drawn as formula + ID;
                # textbook structures for the fixed species (dictionary ID -> SMILES, adds to the
                # built-in P1 EC / P2 FSI- / P3 PF6- templates)
                "precursor_order": ["P1", "P2", "P3"], "text_only_classes": ["inorganic", "gas"],
                "display_smiles": {},
                # separate: requested species get their own network figure (Fig3b) so the main
                # network keeps the 183 x 180 mm page; inline: v5 behaviour (one figure)
                # combined: Fig3 = panel a (backbone) + panel b (requested species);
                # separate: Fig3 + Fig3b; inline: requested species inside the backbone (v5)
                "forced_layout": "inline", "forced_keep": 3, "combined_max_height_mm": 240,
                # one key network: top_n species + all requested species + their routes from the
                # precursors; vertical gap between species (mm) and ordering restarts
                "gap_y_mm": 4.0, "layout_restarts": 64,
                "node_frame": "none", "column_labels": False, "legend": False,
                # v6.12 drawing parameters (README section 24; defaults = v6.8 look except the column gaps)
                "fit_page": True, "node_min_w_mm": 14.7, "node_max_w_mm": 30.5, "node_min_h_mm": 14.2,
                "node_max_h_mm": 27.9, "atom_label_pt_min": 5.0, "atom_label_pt_max": 6.5, "id_pt": 7.0,
                "formula_pt": 6.0, "textnode_pt": 8.5, "col_gap_mode": "fixed", "col_gap_first_mm": 16.0,
                "col_gap_mm": 9.0, "col_gap_last_mm": 5.0, "col_gap_last_n": 2, "edge_lw_min": 0.45,
                "edge_lw_max": 3.05,
                # v6.13: bond width / bold element labels of every 2D structure; close empty bands of the layout
                "bond_lw_pt": 0.9, "atom_label_bold": True, "compact_y": True},
    "species": {"heatmap_top_n": 16},
    # absolute MD-time windows for RDF / CN / local order (see export.py)
    "windows": {"n_windows": 4, "window_end_ps": None, "min_final_cases": 4,
                "min_window_coverage": 0.9, "final_window_ps": 20.0, "ts_stride": 5},
    # user species dictionary -> IDs of every table and figure (see species_dictionary.py)
    "species_dictionary": None,
    "group_order": ["LiFSI", "LiPF6", "LiFSI:LiPF6", "LiPF6(1M)"],
    "id_overrides": "",
    "paper": {},                   # v6.19: sei_post.paper (Figures 3-5); defaults in paper/settings.py
    "dpi": 600,
}


def _deep_update(dst: dict, src: dict) -> dict:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_update(dst[k], v)
        else:
            dst[k] = v
    return dst


def _scalar(s: str):
    s = s.strip().strip('"').strip("'")
    if s.lower() in ("true", "yes"):
        return True
    if s.lower() in ("false", "no"):
        return False
    for cast in (int, float):
        try:
            return cast(s)
        except ValueError:
            pass
    return s


def _mini_yaml(text: str) -> dict:
    """Fallback parser for the simple 'groups:' layout used by the project."""
    out, top, group = {}, None, None
    for raw in text.splitlines():
        line = raw.split(" #")[0].rstrip()
        if not line.strip() or line.strip().startswith("#"):
            continue
        ind = len(line) - len(line.lstrip())
        s = line.strip()
        if ind == 0 and s.endswith(":"):
            top, group = s[:-1].strip(), None
            out.setdefault(top, {})
        elif ind == 0 and ":" in s:
            k, v = s.split(":", 1)
            out[k.strip()] = _scalar(v)
            top = None
        elif top == "groups" and s.endswith(":") and not s.startswith("-"):
            group = s[:-1].strip().strip('"').strip("'")
            out["groups"][group] = []
        elif top == "groups" and s.startswith("-") and group is not None:
            out["groups"][group].append(s[1:].strip().strip('"').strip("'"))
        elif top and ":" in s:
            k, v = s.split(":", 1)
            out[top][k.strip()] = _scalar(v)
    return out


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    data = None
    try:
        import yaml  # type: ignore
        data = yaml.safe_load(text)
    except Exception:
        data = None
    if not isinstance(data, dict) or "groups" not in data:
        data = _mini_yaml(text)
    cfg = copy.deepcopy(DEFAULTS)
    settings = {k: v for k, v in data.items() if k not in ("groups", "settings")}
    if isinstance(data.get("settings"), dict):
        settings.update(data["settings"])
    _deep_update(cfg, {k: v for k, v in settings.items() if k in DEFAULTS})
    cases = []
    for g, paths in (data.get("groups") or {}).items():
        for p in paths or []:
            if isinstance(p, dict):
                p = p.get("path", "")
            if p:
                cases.append((str(g), os.path.expanduser(str(p))))
    cfg["cases_input"] = cases
    cfg["config_path"] = os.path.abspath(path)
    net = cfg.get("network") or {}
    net["charge_overrides"] = normalize_overrides(net.get("charge_overrides"))
    return cfg


def normalize_overrides(ov):
    """{ID: charge} from the YAML. Accepts the flow-style slip 'I15:x-' (no space after the colon), which
    YAML reads as a key 'I15:x-' with no value, and lists like ['I7: x-', 'I15:x-']."""
    out = {}
    items = ov.items() if isinstance(ov, dict) else ((x, None) for x in (ov or []))
    for k, v in items:
        k = str(k).strip()
        if v is None and ":" in k:
            k, v = (t.strip() for t in k.split(":", 1))
        if k and v is not None:
            out[k] = str(v).strip()
    return out
