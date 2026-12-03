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

v6.25 (lock = species_ids_lock.csv next to the YAML, columns key, id, old_id, formula, status):
  * the OLD IDs of the lock are binding: a species of the lock keeps the old_id written there (its class follows that
    prefix), whatever the dictionary or the species_registry.csv of an earlier run say; old IDs written in the YAML
    (O55, R110, I7 ...) are resolved through the lock first (species key -> its new ID), only then through the
    dictionary matching of this run. A species new to the lock whose dictionary ID is already used by a locked
    species gets the next free number of its prefix. Every YAML ID and how it was resolved:
    source_data/yaml_id_resolution.csv;
  * species of the lock that are not found in this run: species_missing_vs_lock.csv (output dir and source_data);
  * v6.26: columns charge and display of the lock set the charge label and the depiction (structure / formula)
    of every species (species_labels.py); YAML charge_overrides / text_only_ids win;
  * species_ids.compact: true renumbers the species found in this run 1..N in the order of the lock (new species
    after them); the previous lock is kept as species_ids_lock_before_compact.csv, the old -> new ID map is
    species_id_renumbering.csv, and absent species stay in the lock as status 'retired' (no ID, their old ID
    reserved, reused if they come back).
"""
from __future__ import annotations

import csv
import os
import re

import numpy as np

DEFAULTS = {"enabled": True, "prefix": "ID-", "pad": 3, "order": "class_first_seen",   # v6.17: ID-001, ID-002 ...
            # v6.18: IDs are frozen in a lock file next to the YAML: a species keeps its ID in every later run;
            # species found later get the next free numbers; IDs are never reused or shifted
            "freeze": True, "lock_file": "species_ids_lock.csv", "compact": False}
_OLD_PAT = re.compile(r"^[PROIG]\d+$")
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
    lock_path = _lock_path(cfg, sc)
    locked = _read_lock(lock_path) if (sc.get("freeze", True) and lock_path) else {}
    if sc.get("freeze", True) and lock_path and not locked and out:
        locked = _seed_from_map(os.path.join(out, "species_id_map.csv"))   # the IDs of the last run
        if locked:
            print(f"[ids] no lock file yet: the IDs of the last run (species_id_map.csv, {len(locked)} species) "
                  "are kept and locked")
    retired = _read_lock(lock_path, retired=True) if (sc.get("freeze", True) and lock_path) else {}
    cur_old = dict(old)                              # this run's dictionary IDs (dictionary rows are keyed by them)
    old = _bind_old_ids(old, {**retired, **locked})  # v6.25: the lock's old IDs are binding
    reg.old_ids = old
    reg.dict_ids = cur_old                           # this run's dictionary ID, listed next to the old ID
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
    present = set(prec + rest)
    missing = [r for k, r in locked.items() if k not in present]
    lock_all = {**retired, **locked}
    if out:                                          # absent now: active rows of the lock + retired species
        _write_missing(missing + [{**r, "status": "retired"} for k, r in retired.items() if k not in present],
                       out, lock_path)
    new, used, n_new = {}, set(), 0
    if sc.get("compact") and locked and missing:      # v6.25: renumber the present species 1..N
        order_ = sorted((k for k in locked if k in present), key=lambda k: (_int_of(locked[k]["id"]) or 0))
        order_ += [k for k in prec + rest if k not in locked]
        ren = []
        for i, k in enumerate(order_, 1):
            new[k] = fmt(i)
            ren.append({"key": k, "old_lock_id": locked.get(k, {}).get("id", ""), "new_id": new[k],
                        "old_id": old[k], "formula": locked.get(k, {}).get("formula", "")})
        n_new = sum(1 for k in order_ if k not in locked)
        nxt = len(order_)
        _compact_files(lock_path, out, ren)
        retired = {**retired, **{k: {**r, "id": "", "status": "retired"} for k, r in locked.items()
                                 if k not in present}}
        locked = {}
        print(f"[ids] compact: {len(order_)} species renumbered {fmt(1)} .. {fmt(nxt)} in lock order; "
              f"{len(missing)} absent species retired (species_missing_vs_lock.csv)")
    else:
        for k in prec + rest:                        # v6.18: a locked species keeps its ID
            if k in locked:
                new[k] = locked[k]["id"]
                used.add(_int_of(locked[k]["id"]))
        used |= {_int_of(v["id"]) for v in locked.values()}  # IDs of absent species are not reused
        nxt = max([u for u in used if u is not None] or [0])
        for k in prec + rest:                        # species not in the lock: next free numbers, in order
            if k not in new:
                nxt += 1
                new[k] = fmt(nxt)
                n_new += 1
    if missing and not sc.get("compact"):
        print(f"[ids] {len(missing)} species of the lock are not found in this run: "
              + ", ".join(f"{r['id']}/{r.get('old_id', '')}" for r in missing[:12]) + (" ..." if len(missing) > 12 else "")
              + " (species_missing_vs_lock.csv)")
    o2n, src_of = {}, {}
    for k, r in lock_all.items():                    # v6.25: YAML old IDs through the lock first
        oid = str(r.get("old_id") or "")
        if oid and k in new:
            o2n[oid], src_of[oid] = new[k], "lock"
        elif oid:
            src_of.setdefault(oid, "lock: species not found in this run")
    for k in new:
        if old[k] not in o2n and src_of.get(old[k]) is None:
            o2n[old[k]], src_of[old[k]] = new[k], "this run"
        if cur_old[k] not in o2n and src_of.get(cur_old[k]) is None:
            o2n[cur_old[k]], src_of[cur_old[k]] = new[k], "dictionary of this run"
    for k, nid in new.items():                       # v6.17: bare and unpadded numbers name the new IDs too
        i = _int_of(nid)
        if i is None:
            continue
        for alias in (str(i), f"{pre}{i}", f"ID-{i}", f"ID-{i:03d}", f"S{i}"):
            if alias not in old.values():
                o2n.setdefault(alias, new[k])
    _labels_from_lock(reg, {**retired, **lock_all, **locked}, new, old)   # v6.26: charge / display columns
    if sc.get("freeze", True) and lock_path:
        _write_lock(lock_path, locked, new, old, reg, retired)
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
    for k, o in cur_old.items():                   # this run's dictionary IDs resolve as well
        key_of.setdefault(o, k)
    rows = getattr(reg, "dict_rows", {}) or {}
    for k, o in cur_old.items():                   # dictionary rows reachable under the new ID as well
        if o in rows:
            rows[new[k]] = rows[o]
    _report_yaml_ids(cfg, o2n, src_of, new, out)
    _translate(cfg, o2n)
    _by_formula(reg, cfg)
    _set_depiction_ids(cfg, o2n)
    if out:
        _write_map(reg, old, new, out)
    reg.lock_missing = missing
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


def _read_lock(path, retired=False):
    """{species_key: row} from the lock file (columns key, id, old_id, formula[, status]); retired=True: the rows of
    retired species (no ID) instead."""
    if not path or not os.path.isfile(path):
        return {}
    with open(path, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("key")]
    if retired:
        return {r["key"]: r for r in rows if not r.get("id") or r.get("status") == "retired"}
    return {r["key"]: r for r in rows if r.get("id") and r.get("status") != "retired"}


def _bind_old_ids(old, lock_rows):
    """Old IDs of the lock are binding; a species outside the lock whose dictionary ID is taken by a locked species
    gets the next free number of its prefix."""
    out, taken = dict(old), {}
    for k, r in lock_rows.items():
        oid = str(r.get("old_id") or "").strip()
        if _OLD_PAT.match(oid):
            taken[oid] = k
            if k in out:
                out[k] = oid
    nxt = {}
    for oid in list(taken) + [v for v in out.values() if _OLD_PAT.match(str(v))]:
        nxt[oid[0]] = max(nxt.get(oid[0], 0), int(oid[1:]))
    seen = set(taken)
    for k, v in old.items():
        if k in lock_rows and _OLD_PAT.match(str(lock_rows[k].get("old_id") or "")):
            continue
        v = str(v)
        if not _OLD_PAT.match(v):                      # e.g. 'ID-004' of an older species_registry.csv
            continue
        if (v in taken and taken[v] != k) or v in seen:
            nxt[v[0]] += 1
            out[k] = f"{v[0]}{nxt[v[0]]}"
            print(f"[ids] {k}: dictionary ID {v} belongs to another species in the lock -> {out[k]}")
        seen.add(out[k])
    return out


def _write_missing(missing, out, lock_path):
    head = ["id", "old_id", "formula", "status", "key"]
    for d in (out, os.path.join(out, "source_data")):
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "species_missing_vs_lock.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(head)
            for r in sorted(missing, key=lambda r: (_int_of(r["id"]) or 0)):
                w.writerow([r.get("id", ""), r.get("old_id", ""), r.get("formula", ""),
                            "retired (absent in an earlier run)" if r.get("status") == "retired"
                            else "not found in this run", r["key"]])


def _compact_files(lock_path, out, ren):
    import shutil
    if lock_path and os.path.isfile(lock_path):
        shutil.copy2(lock_path, os.path.join(os.path.dirname(lock_path), "species_ids_lock_before_compact.csv"))
    for d in [x for x in (out, os.path.dirname(lock_path or "")) if x]:
        with open(os.path.join(d, "species_id_renumbering.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, ["old_lock_id", "new_id", "old_id", "formula", "key"], extrasaction="ignore")
            w.writeheader()
            w.writerows(ren)


def _report_yaml_ids(cfg, o2n, src_of, new, out):
    """source_data/yaml_id_resolution.csv: every ID written in the network blocks and what it resolved to."""
    if not out:
        return
    nb = cfg.get("network") or {}
    nu = cfg.get("network_union") or {}
    blocks = {"network": nb, "network.fig3_all": nb.get("fig3_all"), "network_union": nu,
              "network_union.all": nu.get("all"), "network_union.key": nu.get("key")}
    new_ids = set(new.values())
    rows = []
    for bname, b in blocks.items():
        if not isinstance(b, dict):
            continue
        for key in ID_LISTS + ("extra_ids",) + ID_MAPS:
            v = b.get(key)
            ids = list(v) if isinstance(v, (list, tuple)) else (list(v) if isinstance(v, dict) else [])
            for x in ids:
                x = str(x).strip()
                if x in o2n:
                    rows.append([bname, key, x, o2n[x], src_of.get(x, "alias")])
                elif x in new_ids:
                    rows.append([bname, key, x, x, "new ID"])
                else:
                    rows.append([bname, key, x, "", src_of.get(x, "not found")])
    bad = [r for r in rows if not r[3]]
    if bad:
        print("[ids] YAML IDs without a species in this run: " + ", ".join(f"{r[2]} ({r[1]}: {r[4]})" for r in bad))
    sd = os.path.join(out, "source_data")
    os.makedirs(sd, exist_ok=True)
    with open(os.path.join(sd, "yaml_id_resolution.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["block", "setting", "yaml_id", "resolved_id", "resolved_by"])
        w.writerows(rows)


def _seed_from_map(path):
    """Lock rows from the species_id_map.csv of the previous run (columns id, old_id, formula, species_key)."""
    if not os.path.isfile(path):
        return {}
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["species_key"]: {"key": r["species_key"], "id": r["id"], "old_id": r.get("old_id", ""),
                                   "formula": r.get("formula", "")}
                for r in csv.DictReader(fh) if r.get("species_key") and r.get("id")}


def _labels_from_lock(reg, lock_rows, new, old):
    """reg.lock_charge / reg.lock_display {key: value}: the lock's cells, empty cells filled with the defaults of
    species_labels (written back into the lock)."""
    from .species_labels import default_charge, default_display
    reg.lock_charge, reg.lock_display = {}, {}
    for k in new:
        r = lock_rows.get(k) or {}
        q = str(r.get("charge") or "").strip()
        d = str(r.get("display") or "").strip().lower()
        if not q:
            q = default_charge(reg, k, old.get(k, ""))
        if d not in ("structure", "formula"):
            try:
                d = default_display(reg.sp[k].get("formula") or reg.formula(k), reg.cls(k))
            except Exception:
                d = "structure"
        reg.lock_charge[k], reg.lock_display[k] = q, d


def _write_lock(path, locked, new, old, reg, retired=None):
    rows = {k: {**r, "status": r.get("status") or "active"} for k, r in locked.items()}
    for k, nid in new.items():
        if k not in rows:
            try:
                f = reg.formula(k)
            except Exception:
                f = ""
            rows[k] = {"key": k, "id": nid, "old_id": old.get(k, ""), "formula": f, "status": "active"}
        else:
            rows[k]["old_id"] = old.get(k, rows[k].get("old_id", ""))
    for k, r in (retired or {}).items():
        if k not in rows:
            rows[k] = {**r, "id": "", "status": "retired"}
    for k, r in rows.items():                        # v6.26: charge / display (hand edits are kept)
        if k in getattr(reg, "lock_charge", {}) and not str(r.get("charge") or "").strip():
            r["charge"] = reg.lock_charge[k]
        if k in getattr(reg, "lock_display", {}) and str(r.get("display") or "").strip().lower() not in (
                "structure", "formula"):
            r["display"] = reg.lock_display[k]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["key", "id", "old_id", "formula", "charge", "display", "status"],
                           extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows.values(), key=lambda r: (r.get("status") == "retired", _int_of(r["id"]) or 0, r["id"])):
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
        drow = (getattr(reg, "dict_rows", {}) or {}).get((getattr(reg, "dict_ids", None) or old).get(k, old[k])) or {}
        rows.append([new[k], old[k], (getattr(reg, "dict_ids", None) or {}).get(k, ""), reg.formula(k), reg.cls(k),
                     drow.get("Connectivity_SMILES", ""), smi,
                     "" if not np.isfinite(st["first_t"]) else round(float(st["first_t"]), 3), len(st["cases"]),
                     st["peak"], st["final"], k])
    head = ["id", "old_id", "dictionary_id", "formula", "class", "dictionary_smiles", "mined_connectivity_smiles", "first_seen_ps",
            "n_cases", "peak_count_sum", "final_count_sum", "species_key"]
    for p in (os.path.join(sd, "species_id_map.csv"), os.path.join(out, "species_id_map.csv")):
        with open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(head)
            w.writerows(rows)
