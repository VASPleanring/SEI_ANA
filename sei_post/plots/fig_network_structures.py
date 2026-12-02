"""Fig 3 reaction-network figures (v6.24): organic species as 2D structures, taller pages, arrows further apart.

Loaded from plots/__init__.py (install_paper.py adds the import), so it is active for every network figure of the
main program: Fig3_network_all and its variants, the union / key figures and the designs (A-E).
  * display_depiction (in depict, fig_network and fig_network_union) never draws a precursor, organic or
    intermediate species as text: for these species text_only_ids, by_formula.text_only, text_only_classes and
    text_only_all are ignored (inorganic species and gases follow the YAML as before);
  * figure_network is wrapped: the network block gets a taller geometry (network.layout_v, defaults below):
    vertical gap x gap_y_scale (at least gap_y_min_mm), larger minimum cell height, higher page limit, no closing
    of empty bands, arrow ports spread wider (needs the fig_network.py edit of install_paper.py);
  * every network figure writes <stem>_depiction_check.csv next to it: per species its class, whether it was drawn as
    a structure, and whether RDKit is available. If organic species still appear as formulas, this file tells why
    (e.g. no RDKit and no coordinates in the registry).
YAML (optional): network.layout_v: {gap_y_scale, gap_y_min_mm, node_min_h_mm, max_height_mm, port_gap_in, port_frac,
organic_structures}. network.layout_v.enabled: false switches everything off.
"""
from __future__ import annotations

import csv
import inspect
import os

from . import depict as _dp
from . import fig_network as _fn

try:
    from . import fig_network_union as _fu
except Exception:                                        # pragma: no cover
    _fu = None

LAYOUT_V = {"enabled": True, "gap_y_scale": 2.0, "gap_y_min_mm": 6.0, "node_min_h_mm": 22.0, "max_height_mm": 340.0,
            "port_gap_in": 0.16, "port_frac": 0.85, "organic_structures": True}
STRUCT_CLASSES = ("precursor", "organic", "intermediate")
_ORIG_DD = getattr(_dp, "display_depiction", None)
_ORIG_FN = _fn.figure_network
_STATE = {"on": True, "log": []}


def _is_text(dep):
    if not isinstance(dep, dict):
        return None
    for k in ("text_only", "text", "is_text"):
        if k in dep:
            return bool(dep[k])
    lab = dep.get("labels")
    return None if lab is None else len(lab) <= 1


def display_depiction(reg, k, *args, **kwargs):
    cls = None
    try:
        cls = reg.cls(k)
    except Exception:
        pass
    force = _STATE["on"] and cls in STRUCT_CLASSES
    if force and _ORIG_DD is not None:
        try:                                             # drop the structure classes from the text-only classes
            ba = inspect.signature(_ORIG_DD).bind_partial(reg, k, *args, **kwargs)
            for name, val in list(ba.arguments.items()):
                if "class" in name and isinstance(val, (list, tuple, set)):
                    ba.arguments[name] = [c for c in val if c not in STRUCT_CLASSES]
            args, kwargs = ba.args[2:], ba.kwargs
        except Exception:
            pass
        saved = getattr(_dp, "TEXT_ONLY_IDS", set())
        _dp.TEXT_ONLY_IDS = set()
        try:
            dep = _ORIG_DD(reg, k, *args, **kwargs)
        finally:
            _dp.TEXT_ONLY_IDS = saved
    else:
        dep = _ORIG_DD(reg, k, *args, **kwargs)
    try:
        sid = reg.id(k)
    except Exception:
        sid = k
    _STATE["log"].append({"id": sid, "key": k, "class": cls, "forced_structure": force, "drawn_as_text": _is_text(dep)})
    return dep


def figure_network(tag, title, results, reg, cfg, out, *args, **kwargs):
    net = dict((cfg or {}).get("network") or {})
    lv = {**LAYOUT_V, **(net.get("layout_v") or {})}
    _STATE["on"] = bool(lv["enabled"] and lv["organic_structures"])
    if lv["enabled"]:
        gy = float(net.get("gap_y_mm", 3.0) or 3.0)
        net.update(gap_y_mm=max(gy * float(lv["gap_y_scale"]), float(lv["gap_y_min_mm"])),
                   node_min_h_mm=max(float(net.get("node_min_h_mm", 0) or 0), float(lv["node_min_h_mm"])),
                   max_height_mm=max(float(net.get("max_height_mm", 0) or 0), float(lv["max_height_mm"])),
                   compact_y=False, text_only_all=False)
        net.setdefault("port_gap_in", lv["port_gap_in"])
        net.setdefault("port_frac", lv["port_frac"])
        if lv["organic_structures"]:
            net["text_only_classes"] = [c for c in (net.get("text_only_classes") or []) if c not in STRUCT_CLASSES]
        cfg = {**cfg, "network": net}
    _STATE["log"] = []
    res = _ORIG_FN(tag, title, results, reg, cfg, out, *args, **kwargs)
    has_rdkit = getattr(getattr(_dp, "_reg", None), "HAS_RDKIT", None)
    if has_rdkit is None:
        try:
            import rdkit  # noqa: F401
            has_rdkit = True
        except Exception:
            has_rdkit = False
    try:
        stem = f"Fig3_network_{tag}{net.get('stem_suffix', '')}_depiction_check.csv"
        with open(os.path.join(out, stem), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, ["id", "key", "class", "forced_structure", "drawn_as_text", "rdkit"])
            w.writeheader()
            seen = set()
            for r in _STATE["log"]:
                if r["key"] not in seen:
                    seen.add(r["key"])
                    w.writerow({**r, "rdkit": has_rdkit})
        txt = [r for r in _STATE["log"] if r["forced_structure"] and r["drawn_as_text"]]
        if txt:
            print(f"[network] {len({r['key'] for r in txt})} organic species still drawn as text in {tag} "
                  f"(RDKit {has_rdkit}); see {stem}")
    except Exception:
        pass
    return res


if _ORIG_DD is not None:
    _dp.display_depiction = display_depiction
    for _m in (_fn, _fu):
        if _m is not None and hasattr(_m, "display_depiction"):
            _m.display_depiction = display_depiction
_fn.figure_network = figure_network
