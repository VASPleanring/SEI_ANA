"""Fig3_network_all_oldID (v6.18): the main reaction network with the OLD dictionary IDs (O55, I27, R186 ...).

Same species, steps, positions and drawings as Fig3_network_all of the same run (fig_network.LAST_GEOM); only the
labels differ. Use it to look up the dictionary IDs for hide_ids, force_ids, charge_overrides ... in the YAML (those
keys accept old and new IDs). network.fig3_all.old_id_figure: false switches it off.
Outputs: figures/Fig3_network_all_oldID.{png,pdf}, source_data/network_drawn_all_oldID.csv.
"""
from __future__ import annotations

from . import depict as _dp
from . import fig_network as fn


def _swap(d, new2old):
    """{new ID: v} -> the same dict with the old IDs added (in place); returns the keys added."""
    if not isinstance(d, dict):
        return []
    added = []
    for k, v in list(d.items()):
        o = new2old.get(str(k))
        if o and o not in d:
            d[o] = v
            added.append(o)
    return added


def draw_oldid(results, reg, cfg3, figdir):
    geo = (getattr(fn, "LAST_GEOM", {}) or {}).get("all")
    old = getattr(reg, "old_ids", None) or {}
    if not geo or not old:
        print("[oldID] Fig3_network_all was not drawn in this run (or no renumbering): no old-ID figure")
        return []
    G0, ncfg3, sscale3 = geo
    new2old = {reg.ids[k]: old[k] for k in reg.ids if k in old}
    net = dict(cfg3.get("network") or {})
    for key in ("hide_ids", "force_ids", "route_targets", "precursor_order"):
        if isinstance(net.get(key), (list, tuple)):
            net[key] = [new2old.get(str(x), x) for x in net[key]]
    for key in ("charge_overrides", "formula_overrides", "display_smiles"):
        if isinstance(net.get(key), dict):
            net[key] = {new2old.get(str(k), k): v for k, v in net[key].items()}
    net.update(structure_scale=sscale3, min_structure_scale=sscale3, fit_page=False,
               min_top_n=int(net.get("top_n", 21)), stem_suffix="")
    # the registry and the depiction module read the global ID tables: add the old IDs for the time of the drawing
    gnet = (getattr(reg, "cfg", None) or {}).get("network") or {}
    added = {key: _swap(gnet.get(key), new2old) for key in ("charge_overrides", "formula_overrides")}
    text_only_saved = set(getattr(_dp, "TEXT_ONLY_IDS", set()))
    _dp.TEXT_ONLY_IDS = text_only_saved | {new2old.get(x, x) for x in text_only_saved}
    ids_saved = reg.ids
    geom_saved, last_saved = fn._geometry, dict(getattr(fn, "LAST_GEOM", {}))

    def fixed_geometry(gross, reg_, ncfg, top_n, dep, prec, restarts):
        G = dict(G0)
        G["info"] = dict(G0["info"])
        for n in G["nodes"]:
            if n in dep:
                fn._node_dims(dep[n])        # label layout flags, as in Fig3
        return G
    try:
        reg.ids = dict(old)
        fn._geometry = fixed_geometry
        title = str(net.get("title", "all cases")) + " \u2013 dictionary IDs"
        nodes = fn.figure_network("all_oldID", title, results, reg, {**cfg3, "network": net}, figdir) or []
    finally:
        reg.ids = ids_saved
        fn._geometry = geom_saved
        fn.LAST_GEOM.clear()
        fn.LAST_GEOM.update(last_saved)       # the old-ID drawing must not replace Fig3's stored geometry
        _dp.TEXT_ONLY_IDS = text_only_saved
        for key, ks in added.items():
            for k in ks:
                gnet.get(key, {}).pop(k, None)
    print(f"[oldID] Fig3_network_all_oldID: {len(nodes)} species with their dictionary IDs (same layout as "
          "Fig3_network_all)")
    return nodes
