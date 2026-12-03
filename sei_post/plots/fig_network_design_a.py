"""Fig3_design_A_layered: design A of fig_network_designs drawn by the (wrapped) fig_network.figure_network with an
extra-tall geometry. Organic structures and the taller layout come from fig_network_structures (v6.24); the keys of
network.design_a override network.layout_v for this figure only.
Outputs: figures/Fig3_design_A_layered.{png,pdf}.
"""
from __future__ import annotations

import glob
import os
import shutil

from . import fig_network as fn

DEFAULTS = {"gap_y_scale": 2.0, "gap_y_min_mm": 6.0, "node_min_h_mm": 20.0, "max_height_mm": 215.0,
            "port_gap_in": 0.18, "port_frac": 0.90}       # v6.26: JACS page (215 mm + caption)


def figure_design_a(results, reg, cfg, out):
    net = dict(cfg.get("network") or {})
    lv = {**(net.get("layout_v") or {}), **DEFAULTS, **(net.get("design_a") or {})}
    n2 = {**net, "layout_v": lv, "stem_suffix": "__designA", "styles": [], "designs": [], "fit_page": True}
    nodes = fn.figure_network("all", f"key cases (n = {len(results)})", results, reg, {**cfg, "network": n2}, out)
    for f in glob.glob(os.path.join(out, "Fig3_network_all__designA*")):
        shutil.move(f, f.replace("Fig3_network_all__designA", "Fig3_design_A_layered"))
    return nodes
