"""Global renumbering of the mined species (v6.14).

After the species dictionary has given every mined species its dictionary ID (P/R/O/I/G + number), the species are
renumbered 1, 2, 3, ... (species_ids.prefix + number) for every table and figure. The dictionary ID is kept as the
'old ID': species_registry.csv (column old_id), source_data/species_id_map.csv (new ID, old ID, formula, class,
SMILES, first appearance, counts) and species_dictionary_updated.tsv keep the old structure numbering.

Order (species_ids.order):
  class_first_seen  class blocks as in the dictionary: precursors (P), intermediates (R), organic (O), inorganic (I),
                    gases (G); inside a block by the first MD time the species appears in any case   [default, v6.15]
  first_seen  precursors first, then every other species by its first appearance (v6.14 default)
  class       class blocks, inside a block by the old dictionary number
  abundance   precursors, then by the summed peak count

IDs written in the YAML may be old dictionary IDs (O55, I27, ...) or new IDs: every ID list / ID-keyed table of the
network blocks (force_ids, route_targets, hide_ids, precursor_order, charge_overrides, formula_overrides,
display_smiles, text_only_ids, network_union.key.extra_ids) is translated to the new IDs once, here, before any
table or figure is written. The class of a species still comes from its old ID prefix (P/R/O/I/G).
"""
from __future__ import annotations

import csv
import os
import re

import numpy as np

DEFAULTS = {"enabled": True, "prefix": "ID-", "pad": 3, "order": "class_first_seen",   # v6.17: ID-001, ID-002 ...
            # v6.18: IDs are frozen in a lock file next to the YAML: a species keeps its ID in every later run;
            # species found later get the next free numbers; IDs are never reused or shifted
            "freeze": True, "lock_file": "species_ids_lock.csv"}
ID_LISTS = ("force_ids", "route_targets", "hide_ids", "precursor_order", "text_only_ids", "extra_hide_ids")
ID_MAPS = ("charge_overrides", "formula_overrides", "display_smiles")
PREFIX_ORDER = {"P": 0, "R": 1, "O": 2, "I": 3, "G": 4}


def _num(sid):
    m = re.match(r"([A-Za-z]*)(\d+)$", str(sid))
    return (PREFIX_ORDER.get(m.group(1), 9), int(m.group(2))) if m else (9, 0)


def renumber_species(reg, cfg, out=None):
    """Re-key reg.ids to 1..N; keep reg.old_ids; translate the ID settings of cfg in place. Returns {old: new}."""
    sc = {**DEFAULTS, **(cfg.get("species_ids") or {})}
    old = dict(reg.ids)
    reg.old_ids = old
    if not sc.get("enabled", True):
        _set_depiction_ids(cfg, {})
        return {}
    prec = [k for k in old if old[k].startswith("P")]
    prec.sort(key=lambda k: _num(old[k]))
    rest = [k for k in old if k not in set(prec)]
    st = reg.stats
    mode = str(sc.get("order", "class_first_seen"))

    def t1(k):
        return st[k]["first_t"] if np.isfinite(st[k]["first_t"]) else np.inf
    if mode == "class":
        rest.sort(key=lambda k: _num(old[k]))
    elif mode == "class_first_seen":
        rest.sort(key=lambda k: (_num(old[k])[0], t1(k), -st[k]["peak"], _num(old[k])[1]))
    elif mode == "abundance":
        rest.sort(key=lambda k: (-st[k]["peak"], _num(old[k])))
    else:
        rest.sort(key=lambda k: (st[k]["first_t"] if np.isfinite(st[k]["first_t"]) else np.inf, -st[k]["peak"],
                                 _num(old[k])))
    pre = str(sc.get("prefix", "") or "")
    pad = max(int(sc.get("pad", 0) or 0), len(str(len(old)))) if int(sc.get("pad", 0) or 0) > 0 else 0

    def fmt(i):
        return f"{pre}{i:0{pad}d}" if pad else f"{pre}{i}"
    lock_path = _lock_path(cfg, sc)
    locked = _read_lock(lock_path) if (sc.get("freeze", True) and lock_path) else {}
    if sc.get("freeze", True) and lock_path and not locked and out:
        locked = _seed_from_map(os.path.join(out, "species_id_map.csv"))   # the IDs of the last run
        if locked:
            print(f"[ids] no lock file yet: the IDs of the last run (species_id_map.csv, {len(locked)} species) "
                  "are kept and locked")
    new, used = {}, set()
    for k in prec + rest:                            # v6.18: a locked species keeps its ID
        if k in locked:
            new[k] = locked[k]["id"]
            used.add(_int_of(locked[k]["id"]))
    used |= {_int_of(v["id"]) for v in locked.values()}  # IDs of species absent in this run are not reused
    nxt = max([u for u in used if u is not None] or [0])
    n_new = 0
    for k in prec + rest:                            # species not in the lock: next free numbers, in order
        if k not in new:
            nxt += 1
            new[k] = fmt(nxt)
            n_new += 1
    o2n = {old[k]: new[k] for k in new}
    for k, nid in new.items():                       # v6.17: bare and unpadded numbers name the new IDs too
        i = _int_of(nid)
        if i is None:
            continue
        for alias in (str(i), f"{pre}{i}", f"ID-{i}", f"ID-{i:03d}", f"S{i}"):
            if alias not in old.values():
                o2n.setdefault(alias, new[k])
    if sc.get("freeze", True) and lock_path:
        _write_lock(lock_path, locked, new, old, reg)
        if locked:
            print(f"[ids] {len(new) - n_new} species keep their locked IDs ({os.path.basename(lock_path)}); "
                  f"{n_new} new species get {fmt(nxt - n_new + 1) if n_new else '-'} .. {fmt(nxt) if n_new else '-'}")
        else:
            print(f"[ids] IDs written to {lock_path}; later runs keep them (delete the file to renumber)")
    reg.ids = new
    key_of = {v: k for k, v in new.items()}
    for k, o in old.items():                       # old IDs keep resolving (YAML, diagnostics, aliases)
        key_of.setdefault(o, k)
    for a_, n_ in o2n.items():                      # bare / unpadded numbers resolve as well
        key_of.setdefault(a_, key_of.get(n_))
    reg.key_of = key_of
    rows = getattr(reg, "dict_rows", {}) or {}
    for k, o in old.items():                       # dictionary rows reachable under the new ID as well
        if o in rows:
            rows[new[k]] = rows[o]
    _translate(cfg, o2n)
    _by_formula(reg, cfg)
    _set_depiction_ids(cfg, o2n)
    if out:
        _write_map(reg, old, new, out)
    print(f"[ids] {len(new)} species numbered (order: {mode}{', IDs locked' if sc.get('freeze', True) else ''}); "
          f"old dictionary IDs kept in species_registry.csv (old_id) and source_data/species_id_map.csv")
    return o2n


def _tr(x, o2n):
    return o2n.get(str(x).strip(), str(x).strip())


def _int_of(sid):
    m = re.search(r"(\d+)$", str(sid))
    return int(m.group(1)) if m else None


def _lock_path(cfg, sc):
    p = str(sc.get("lock_file") or "")
    if not p:
        return None
    if os.path.isabs(p):
        return p
    base = os.path.dirname(cfg.get("config_path") or "") or cfg.get("output_dir") or "."
    return os.path.join(base, p)


def _read_lock(path):
    """{species_key: row} from the lock file (columns key, id, old_id, formula)."""
    if not path or not os.path.isfile(path):
        return {}
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["key"]: r for r in csv.DictReader(fh) if r.get("key") and r.get("id")}


def _seed_from_map(path):
    """Lock rows from the species_id_map.csv of the previous run (columns id, old_id, formula, species_key)."""
    if not os.path.isfile(path):
        return {}
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["species_key"]: {"key": r["species_key"], "id": r["id"], "old_id": r.get("old_id", ""),
                                   "formula": r.get("formula", "")}
                for r in csv.DictReader(fh) if r.get("species_key") and r.get("id")}


def _write_lock(path, locked, new, old, reg):
    rows = dict(locked)
    for k, nid in new.items():
        if k not in rows:
            try:
                f = reg.formula(k)
            except Exception:
                f = ""
            rows[k] = {"key": k, "id": nid, "old_id": old.get(k, ""), "formula": f}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["key", "id", "old_id", "formula"], extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows.values(), key=lambda r: (_int_of(r["id"]) or 0, r["id"])):
            w.writerow(r)
    os.replace(tmp, path)


def _dedupe(seq):
    return list(dict.fromkeys(seq))


def _translate(cfg, o2n):
    blocks = [cfg.get("network"), (cfg.get("network") or {}).get("fig3_all")]     # v6.16: Fig3_network_all only
    nu = cfg.get("network_union") or {}
    blocks += [nu, nu.get("all"), nu.get("key")]
    for b in blocks:
        if not isinstance(b, dict):
            continue
        for key in ID_LISTS + ("extra_ids",):
            if isinstance(b.get(key), (list, tuple)):
                b[key] = _dedupe(_tr(x, o2n) for x in b[key])
        for key in ID_MAPS:
            if isinstance(b.get(key), dict):
                d = b[key]
                items = list(d.items())
                d.clear()                          # in place: the registry holds the same dict
                for k, v in items:
                    d[_tr(k, o2n)] = v


def _elements(f):
    c = {}
    for e, n in re.findall(r"([A-Z][a-z]?)(\d*)", str(f)):
        c[e] = c.get(e, 0) + (int(n) if n else 1)
    return tuple(sorted(c.items()))


def _by_formula(reg, cfg):
    """network.by_formula: rules by chemical formula (element counts, any order: COS = OCS = SCO), independent of the
    numbering. text_only: [formula, ...]; formula: {formula: displayed text}; charge: {formula: charge text}.
    Expanded into text_only_ids / formula_overrides / charge_overrides (explicit ID entries win)."""
    n = cfg.setdefault("network", {})
    bf = n.get("by_formula") or {}
    if not bf:
        return
    keyed = {}
    for k in reg.ids:
        try:
            f = reg.sp[k].get("formula") or reg.formula(k)
        except Exception:
            continue
        keyed.setdefault(_elements(str(f).split("#")[0]), []).append(k)
    hits = []
    to = list(n.get("text_only_ids") or [])
    for f in bf.get("text_only") or []:
        for k in keyed.get(_elements(f), []):
            if reg.id(k) not in to:
                to.append(reg.id(k))
                hits.append(f"{reg.id(k)} text")
    n["text_only_ids"] = to
    for key, tab in (("formula", "formula_overrides"), ("charge", "charge_overrides")):
        d = n.setdefault(tab, {})
        for f, v in (bf.get(key) or {}).items():
            for k in keyed.get(_elements(f), []):
                if reg.id(k) not in d:
                    d[reg.id(k)] = v
                    hits.append(f"{reg.id(k)} {key} {v}")
    if hits:
        print("[ids] by_formula rules: " + ", ".join(hits))


def _set_depiction_ids(cfg, o2n):
    from .plots import depict
    ids = (cfg.get("network") or {}).get("text_only_ids") or []
    depict.TEXT_ONLY_IDS = {_tr(x, o2n) for x in ids}


def _write_map(reg, old, new, out):
    sd = os.path.join(out, "source_data")
    os.makedirs(sd, exist_ok=True)
    rows = []
    for k in sorted(new, key=lambda k: int(re.sub(r"\D", "", new[k]) or 0)):     # numeric order (ID-001 ...)
        st = reg.stats[k]
        try:
            smi = reg.smiles(k)
        except Exception:
            smi = ""
        drow = (getattr(reg, "dict_rows", {}) or {}).get(old[k]) or {}
        rows.append([new[k], old[k], reg.formula(k), reg.cls(k), drow.get("Connectivity_SMILES", ""), smi,
                     "" if not np.isfinite(st["first_t"]) else round(float(st["first_t"]), 3), len(st["cases"]),
                     st["peak"], st["final"], k])
    head = ["id", "old_id", "formula", "class", "dictionary_smiles", "mined_connectivity_smiles", "first_seen_ps",
            "n_cases", "peak_count_sum", "final_count_sum", "species_key"]
    for p in (os.path.join(sd, "species_id_map.csv"), os.path.join(out, "species_id_map.csv")):
        with open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(head)
            w.writerows(rows)
