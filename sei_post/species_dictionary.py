"""Species dictionary -> species IDs used by EVERY table and figure.

The dictionary (tab or comma separated; columns Code_ID, Species_Key, Label_With_Charge_ID,
Label_Mathtext, Role_Category, Chemical_Formula, Assigned_Charge, Connectivity_SMILES) is the
authority for IDs. A mined species is identified by

    (1) its heavy-atom connectivity graph (element-labelled; bond orders ignored) AND
    (2) its molecular formula (hydrogen count included),

because charges and bond orders are not observables of an MLFF trajectory. Rows of the
dictionary that share (1)+(2) cannot be told apart; the mined species takes one of them and the
others become *aliases* (reported, and resolvable in ``network.force_ids``).

Species without a dictionary row get a NEW ID. New rows are written to
``<output_dir>/species_dictionary_updated.tsv`` (original rows untouched, ``Assigned_Charge``
left empty: charges are not observable). On the next run the rows of that file are read back
automatically, so new IDs stay stable without editing anything.

YAML::

    species_dictionary:
      path: species_dictionary.tsv
      in_place: false            # true: also append the new rows to the original file
      new_organic: auto          # auto | R | O  (auto: present in the final frame -> O, else R)
      id_floor: {R: 100, O: 50}  # optional: first number a NEW id of that prefix may use
      show_charge: true          # charge superscripts in labels for dictionary-matched species
"""
from __future__ import annotations

import csv
import os
import re
from collections import Counter, defaultdict

COLS = ["Code_ID", "Species_Key", "Label_With_Charge_ID", "Label_Mathtext", "Role_Category",
        "Chemical_Formula", "Assigned_Charge", "Connectivity_SMILES"]
ROLE_NAME = {"P": "Precursor", "R": "Radical_Intermediate", "O": "Stable_Organic_SEI",
             "I": "Inorganic_SEI", "G": "Gas_Product"}
# figure class of an ID prefix (shared by all figures)
ROLE_CLASS = {"P": "precursor", "R": "intermediate", "O": "organic", "I": "inorganic", "G": "gas"}
GRAPH_CLASS_OF_PREFIX = {"P": "precursor", "R": "organic", "O": "organic", "I": "inorganic", "G": "gas"}
_ELEM = ("Cl", "Br", "Li", "Na", "Si", "B", "C", "N", "O", "P", "S", "F", "I", "K")
UPDATED_NAME = "species_dictionary_updated.tsv"


# ------------------------------------------------------------- tolerant SMILES -> heavy graph
def smiles_heavy_graph(smi, formula=None):
    """Heavy-atom graph (elements, bond set) of a (possibly sloppy) SMILES. H atoms, charges,
    bond orders, stereo and radical markers are ignored; 'CH3', '[CH2]', '[H]', '[O-]', rings and
    branches are understood. Hydrogen-only species (H2) are rebuilt from the formula."""
    elems, bonds = [], set()
    stack, prev, ring = [], None, {}
    i, n = 0, len(smi)

    def add(sym):
        nonlocal prev
        elems.append(sym)
        j = len(elems) - 1
        if prev is not None:
            bonds.add((min(prev, j), max(prev, j)))
        prev = j

    while i < n:
        ch = smi[i]
        if ch == "[":
            j = smi.index("]", i)
            m = re.match(r"\d*([A-Z][a-z]?|[a-z])", smi[i + 1:j])
            sym = m.group(1).capitalize() if m else ""
            if sym and sym != "H":
                add(sym)
            i = j + 1
        elif ch == "(":
            stack.append(prev)
            i += 1
        elif ch == ")":
            prev = stack.pop()
            i += 1
        elif ch.isdigit() or ch == "%":
            label, i = (smi[i + 1:i + 3], i + 3) if ch == "%" else (ch, i + 1)
            if prev is not None:
                if label in ring:
                    a = ring.pop(label)
                    if a != prev:
                        bonds.add((min(a, prev), max(a, prev)))
                else:
                    ring[label] = prev
        elif ch in "=#-:/\\~@+":
            i += 1
        elif ch == ".":
            prev = None
            i += 1
        elif ch == "H":                                   # 'CH3' style hydrogen count
            i += 1
            while i < n and smi[i].isdigit():
                i += 1
        else:
            for sym in _ELEM:
                if smi.startswith(sym, i):
                    add(sym)
                    i += len(sym)
                    break
            else:
                if ch in "cnops":
                    add(ch.upper())
                i += 1
    if not elems and formula:                            # H2 and similar
        nh = formula_counter(formula).get("H", 0)
        elems = ["H"] * nh
        bonds = {(k - 1, k) for k in range(1, nh)}
    return elems, bonds


def smiles_full_graph(smi, formula=None):
    """Graph of a SMILES with its EXPLICIT hydrogens as nodes: '[H]' atoms, bracket counts
    ('[CH2]', '[OH2]') and 'CH3'-style counts. Implicit (valence) hydrogens are not added.
    Returns (elems, bonds, h_complete); h_complete is True when the explicit H atoms account for
    every H of the formula, i.e. the SMILES fixes the H position of each heavy atom."""
    elems, bonds = [], set()
    stack, prev, ring = [], None, {}
    i, n = 0, len(smi)

    def add(sym, chain=True):
        nonlocal prev
        elems.append(sym)
        j = len(elems) - 1
        if prev is not None:
            bonds.add((min(prev, j), max(prev, j)))
        if chain:
            prev = j
        return j

    def add_h(count):
        for _ in range(count):
            add("H", chain=False)

    while i < n:
        ch = smi[i]
        if ch == "[":
            j = smi.index("]", i)
            body = smi[i + 1:j]
            m = re.match(r"\d*([A-Z][a-z]?|[a-z])(@*)(H(\d*))?", body)
            if m:
                sym = m.group(1).capitalize()
                if sym == "H":
                    add("H")
                else:
                    add(sym)
                    if m.group(3):
                        add_h(int(m.group(4) or 1))
            i = j + 1
        elif ch == "(":
            stack.append(prev)
            i += 1
        elif ch == ")":
            prev = stack.pop()
            i += 1
        elif ch.isdigit() or ch == "%":
            label, i = (smi[i + 1:i + 3], i + 3) if ch == "%" else (ch, i + 1)
            if prev is not None:
                if label in ring:
                    a = ring.pop(label)
                    if a != prev:
                        bonds.add((min(a, prev), max(a, prev)))
                else:
                    ring[label] = prev
        elif ch in "=#-:/\\~@+":
            i += 1
        elif ch == ".":
            prev = None
            i += 1
        elif ch == "H":                                   # 'CH3' style hydrogen count
            i += 1
            k = i
            while i < n and smi[i].isdigit():
                i += 1
            if prev is not None:
                add_h(int(smi[k:i] or 1))
        else:
            for sym in _ELEM:
                if smi.startswith(sym, i):
                    add(sym)
                    i += len(sym)
                    break
            else:
                if ch in "cnops":
                    add(ch.upper())
                i += 1
    nh_formula = formula_counter(formula).get("H", 0) if formula else None
    if not [e for e in elems if e != "H"] and formula:     # H2 and similar
        elems = ["H"] * nh_formula
        bonds = {(k - 1, k) for k in range(1, nh_formula)}
    h_complete = nh_formula is not None and elems.count("H") == nh_formula
    return elems, bonds, h_complete


def wl_signature(elems, bonds, rounds=4):
    """Order-invariant Weisfeiler-Lehman signature of an element-labelled graph."""
    nb = defaultdict(list)
    for a, b in bonds:
        nb[a].append(b)
        nb[b].append(a)
    lab = list(elems)
    for _ in range(rounds):
        lab = [f"{lab[i]}({','.join(sorted(lab[j] for j in nb[i]))})" for i in range(len(elems))]
    return len(elems), len(bonds), "|".join(sorted(lab))


def formula_counter(f):
    c = Counter()
    for sym, n in re.findall(r"([A-Z][a-z]?)(\d*)", f or ""):
        c[sym] += int(n) if n else 1
    return c


def _fkey(c):
    return tuple(sorted(c.items()))


def hill(c):
    order = sorted(c, key=lambda e: (e != "C", e != "H", e)) if "C" in c else sorted(c)
    return "".join(e + (str(c[e]) if c[e] > 1 else "") for e in order)


def heavy_graph_of(elems, edges):
    """Heavy-atom graph of a mined species (all atoms if it contains no heavy atom)."""
    heavy = [a for a, e in enumerate(elems) if e != "H"] or list(range(len(elems)))
    idx = {a: i for i, a in enumerate(heavy)}
    hb = {(min(idx[a], idx[b]), max(idx[a], idx[b])) for a, b in edges if a in idx and b in idx}
    return [elems[a] for a in heavy], hb


def _id_num(i):
    m = re.match(r"([A-Za-z]+)(\d+)$", str(i))
    return (m.group(1), int(m.group(2))) if m else (str(i), 0)


def charge_tex(charge):
    """'-2' -> '2-' superscript text; '' or 0 -> ''."""
    try:
        q = int(float(charge))
    except (TypeError, ValueError):
        t = str(charge or "").strip()                    # v6.26: text charges such as 'x-'
        return "" if t.lower() in ("", "nan", "none") else t
    if q == 0:
        return ""
    mag = "" if abs(q) == 1 else str(abs(q))
    return f"{mag}{'-' if q < 0 else '+'}"


# ----------------------------------------------------------------------- dictionary I/O
def _read_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        head = fh.readline()
        fh.seek(0)
        delim = "\t" if head.count("\t") >= head.count(",") else ","
        rows = [r for r in csv.DictReader(fh, delimiter=delim) if (r.get("Code_ID") or "").strip()]
    for r in rows:
        r["Code_ID"] = r["Code_ID"].strip()
        for c in COLS:
            r[c] = (r.get(c) or "").strip()
    return rows, delim


def load_dictionary(path, out_dir=None):
    """Original rows + rows added automatically in earlier runs (from <out>/UPDATED_NAME)."""
    rows, delim = _read_rows(path)
    known = {r["Code_ID"] for r in rows}
    added = []
    upd = os.path.join(out_dir, UPDATED_NAME) if out_dir else None
    if upd and os.path.isfile(upd) and os.path.abspath(upd) != os.path.abspath(path):
        for r in _read_rows(upd)[0]:
            if r["Code_ID"] not in known:
                r["_auto"] = "1"
                added.append(r)
                known.add(r["Code_ID"])
    return rows, added, delim


def dictionary_self_check(rows):
    """Duplicate IDs, rows indistinguishable from a trajectory (same graph + formula),
    SMILES whose heavy atoms disagree with the formula, gaps in the numbering."""
    seen, dup, groups, bad = set(), [], defaultdict(list), []
    for r in rows:
        if r["Code_ID"] in seen:
            dup.append(r["Code_ID"])
        seen.add(r["Code_ID"])
        try:
            el, bo = smiles_heavy_graph(r["Connectivity_SMILES"], r["Chemical_Formula"])
        except Exception:
            bad.append((r["Code_ID"], "SMILES not parsable"))
            continue
        fc = formula_counter(r["Chemical_Formula"])
        hv = Counter(e for e in el if e != "H")
        if any(hv[e] != fc.get(e, 0) for e in hv) or any(e != "H" and e not in hv for e in fc):
            bad.append((r["Code_ID"], f"heavy atoms of SMILES {hill(hv)} != formula {r['Chemical_Formula']}"))
        groups[(wl_signature(el, bo), _fkey(fc))].append(r["Code_ID"])
    gaps = {}
    for p in "PROIG":
        nums = sorted(_id_num(r["Code_ID"])[1] for r in rows if _id_num(r["Code_ID"])[0] == p)
        if nums:
            gaps[p] = [k for k in range(1, nums[-1] + 1) if k not in nums]
    return dup, [g for g in groups.values() if len(g) > 1], bad, gaps


def _graph_smiles(elems, edges):
    """Deterministic connectivity SMILES with explicit H counts (used without RDKit)."""
    heavy = [i for i, e in enumerate(elems) if e != "H"] or list(range(len(elems)))
    hs, idx = set(heavy), {a: k for k, a in enumerate(heavy)}
    h, nb = Counter(), defaultdict(set)
    for a, b in edges:
        if a in hs and b in hs:
            nb[idx[a]].add(idx[b])
            nb[idx[b]].add(idx[a])
        elif a in hs and elems[b] == "H":
            h[idx[a]] += 1
        elif b in hs and elems[a] == "H":
            h[idx[b]] += 1
    sym = [elems[a] for a in heavy]
    # pass 1: spanning forest -> tree children and ring-closure (back) edges
    seen, children, back = set(), defaultdict(list), []
    for root in range(len(sym)):
        if root in seen:
            continue
        stack = [(root, -1)]
        while stack:
            i, par = stack.pop()
            if i in seen:
                continue
            seen.add(i)
            if par >= 0:
                children[par].append(i)
            for j in sorted(nb[i], reverse=True):
                if j not in seen:
                    stack.append((j, i))
    tree = {(min(p, c), max(p, c)) for p, cs in children.items() for c in cs}
    for i in range(len(sym)):
        for j in nb[i]:
            if i < j and (i, j) not in tree:
                back.append((i, j))
    ring_at = defaultdict(list)
    for k, (i, j) in enumerate(back, 1):
        ring_at[i].append(k)
        ring_at[j].append(k)

    def emit(i):
        nh = h[i]
        s = f"[{sym[i]}{'H' + (str(nh) if nh > 1 else '') if nh else ''}]"
        s += "".join(str(k) if k < 10 else f"%{k}" for k in ring_at[i])
        kids = children[i]
        for t, c in enumerate(kids):
            sub = emit(c)
            s += f"({sub})" if t < len(kids) - 1 else sub
        return s

    roots = [i for i in range(len(sym)) if not any(i in cs for cs in children.values())]
    return ".".join(emit(r) for r in roots)


# ---------------------------------------------------------------------------- main entry
def apply_dictionary(reg, cfg, out_dir=None):
    """Re-assign reg.ids from the dictionary (idempotent). Returns a report dict or None."""
    dcfg = cfg.get("species_dictionary")
    if not dcfg:
        return None
    if getattr(reg, "_dict_applied", False):
        return getattr(reg, "dict_report", None)
    if isinstance(dcfg, str):
        dcfg = {"path": dcfg}
    path = dcfg.get("path")
    base = os.path.dirname(cfg.get("config_path") or "") or "."
    if path and not os.path.isabs(path) and not os.path.isfile(path):
        path = os.path.join(base, path)
    if not path or not os.path.isfile(path):
        print(f"[dictionary] file not found: {dcfg.get('path')} -> IDs from the species registry")
        return None
    out_dir = out_dir or cfg.get("output_dir") or "."
    rows, added, delim = load_dictionary(path, out_dir)
    allrows = rows + added
    from .graph import PRECURSOR_KEYS

    reg.dict_rows = {r["Code_ID"]: r for r in allrows}
    index, graph_only, by_key = defaultdict(list), defaultdict(list), {}
    hindex, hfull = defaultdict(list), {}
    h_mode = str(dcfg.get("h_match", "prefer"))          # prefer | off
    for r in allrows:
        by_key[r["Species_Key"]] = r
        if h_mode != "off":
            try:
                fe, fb, hc = smiles_full_graph(r["Connectivity_SMILES"], r["Chemical_Formula"])
            except Exception:
                hc = False
            if hc:
                fsig_r = wl_signature(fe, fb)
                hfull[r["Code_ID"]] = fsig_r
                hindex[(fsig_r, _fkey(formula_counter(r["Chemical_Formula"])))].append(r)
        try:
            el, bo = smiles_heavy_graph(r["Connectivity_SMILES"], r["Chemical_Formula"])
        except Exception:
            continue
        sig = wl_signature(el, bo)
        index[(sig, _fkey(formula_counter(r["Chemical_Formula"])))].append(r)
        graph_only[sig].append(r)

    stats = reg.stats
    order = sorted(reg.sp, key=lambda k: (-stats[k]["peak"], k))      # busiest species first
    taken, ids, report, alias = set(), {}, [], {}
    h_match = {}
    mode = str(dcfg.get("new_organic", "auto"))

    def wanted_prefix(k, cls):
        if cls == "organic":
            return mode if mode in ("R", "O") else ("O" if stats[k]["final"] > 0 else "R")
        return {"precursor": "P", "inorganic": "I", "gas": "G"}.get(cls, "O")

    for k in order:
        s = reg.sp[k]
        cls = s["cls"]
        el, hb = heavy_graph_of(s["elems"], s["edges"])
        sig, fk = wl_signature(el, hb), _fkey(Counter(s["elems"]))
        status, row, note = "new", None, ""
        pre_row = by_key.get(f"{PRECURSOR_KEYS[k]}_intact") if k in PRECURSOR_KEYS else None
        if pre_row is not None and pre_row["Code_ID"] not in taken:
            row, status = pre_row, "matched_precursor"
        else:
            cands = index.get((sig, fk), [])
            h_note = ""
            if h_mode != "off":
                fsig = wl_signature(s["elems"], s["edges"])
                hits = [r for r in hindex.get((fsig, fk), []) if r in cands or not cands]
                if hits:
                    cands, h_note = hits, "h_exact"
                else:
                    # rows that state their H positions and disagree with this fragment are kept
                    # only when no row without H positions is available
                    no_h = [r for r in cands if r["Code_ID"] not in hfull]
                    if no_h and len(no_h) < len(cands):
                        cands = no_h
                    h_note = ("heavy_only (H positions differ from the dictionary SMILES)"
                              if cands and all(r["Code_ID"] in hfull for r in cands) else
                              ("heavy_only" if cands else ""))
            h_match[k] = h_note
            free = [r for r in cands if r["Code_ID"] not in taken]
            want = wanted_prefix(k, cls)
            ok_cls = [r for r in free if GRAPH_CLASS_OF_PREFIX.get(r["Code_ID"][0]) == cls] or free
            if ok_cls:
                row = sorted(ok_cls, key=lambda r: (_id_num(r["Code_ID"])[0] != "P",
                                                    _id_num(r["Code_ID"])[0] != want,
                                                    _id_num(r["Code_ID"])[1]))[0]
                status = "matched" if len(cands) == 1 else "matched_ambiguous"
                if len(cands) > 1:
                    note = "same graph+formula in dictionary: " + ",".join(r["Code_ID"] for r in cands)
                    for r in cands:
                        alias.setdefault(r["Code_ID"], k)
                if row.get("_auto"):
                    status = "matched_auto_row"
            elif cands:
                status = "collision"
                note = ("dictionary row(s) " + ",".join(r["Code_ID"] for r in cands) +
                        " already taken by a more abundant mined species")
            elif graph_only.get(sig):
                note = ("same heavy-atom graph, different H count: " +
                        ",".join(f"{r['Code_ID']}[{r['Chemical_Formula']}]" for r in graph_only[sig][:6]))
        if row is not None:
            ids[k] = row["Code_ID"]
            taken.add(row["Code_ID"])
        report.append({"species_key": k, "formula": hill(Counter(s["elems"])), "graph_class": cls,
                       "id": ids.get(k, ""), "status": status, "note": note,
                       "dict_key": row["Species_Key"] if row else "", "h_match": h_match.get(k, ""),
                       "peak_count_sum": stats[k]["peak"], "final_count_sum": stats[k]["final"]})

    # ------------------------------------------------------------ new IDs / new rows
    floor = {str(a): int(b) for a, b in (dcfg.get("id_floor") or {}).items()}
    nxt = defaultdict(int)
    for r in allrows:
        p, n = _id_num(r["Code_ID"])
        nxt[p] = max(nxt[p], n)
    for p, n in floor.items():
        nxt[p] = max(nxt[p], n - 1)
    new_rows = []
    for rep in report:
        if rep["id"]:
            continue
        k, s = rep["species_key"], reg.sp[rep["species_key"]]
        pre = wanted_prefix(k, s["cls"])
        nxt[pre] += 1
        cid = f"{pre}{nxt[pre]}"
        formula = rep["formula"]
        try:
            smi = reg.smiles(k) or ""
        except Exception:
            smi = ""
        smi = smi or _graph_smiles(s["elems"], s["edges"])
        row = {"Code_ID": cid, "Species_Key": f"Conn_{formula}::{smi}",
               "Label_With_Charge_ID": f"{formula} ({cid})",
               "Label_Mathtext": r"$\mathbf{" + re.sub(r"(\d+)", r"_{\1}", formula) + r"}$ (" + cid + ")",
               "Role_Category": ROLE_NAME[pre], "Chemical_Formula": formula, "Assigned_Charge": "",
               "Connectivity_SMILES": smi}
        new_rows.append(row)
        reg.dict_rows[cid] = row
        ids[k] = cid
        rep["id"], rep["dict_key"] = cid, row["Species_Key"]
        rep["status"] = "new_row" if rep["status"] == "new" else f"new_row({rep['status']})"

    reg.dict_alias = {cid: k for cid, k in alias.items() if ids.get(k) != cid}
    reg.h_match = {k: v for k, v in h_match.items() if k in ids}
    reg.ids = dict(ids)
    reg.key_of = {v: kk for kk, v in reg.ids.items()}
    reg._dict_applied = True
    reg.show_charge = bool(dcfg.get("show_charge", True))

    # ------------------------------------------------------------------------ outputs
    os.makedirs(os.path.join(out_dir, "source_data"), exist_ok=True)
    rep_path = os.path.join(out_dir, "source_data", "species_dictionary_match.csv")
    fields = ["id", "species_key", "formula", "graph_class", "status", "h_match", "dict_key", "note",
              "peak_count_sum", "final_count_sum"]
    with open(rep_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in sorted(report, key=lambda r: _id_num(r["id"])):
            w.writerow({c: r[c] for c in fields})
    upd_path = os.path.join(out_dir, UPDATED_NAME)
    if new_rows or added:
        with open(path, encoding="utf-8-sig", newline="") as fh:
            body = fh.read()
        if not body.endswith("\n"):
            body += "\n"
        with open(upd_path, "w", encoding="utf-8", newline="") as fh:
            fh.write(body)
            wr = csv.DictWriter(fh, fieldnames=COLS, delimiter=delim, lineterminator="\n",
                                extrasaction="ignore")
            for r in added + new_rows:
                wr.writerow(r)
        if dcfg.get("in_place") and new_rows:
            with open(path, "a", encoding="utf-8", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=COLS, delimiter=delim, lineterminator="\n",
                                    extrasaction="ignore")
                for r in new_rows:
                    wr.writerow(r)
    dup, same, bad, gaps = dictionary_self_check(allrows)
    print(f"[dictionary] {len(allrows)} rows; duplicated IDs: {', '.join(dup) or 'none'}; "
          f"{len(same)} groups with identical graph+formula; {len(bad)} rows whose SMILES disagree with "
          f"the formula ({', '.join(b[0] for b in bad) or 'none'}); see species_dictionary_check.txt")
    chk_path = os.path.join(out_dir, "source_data", "species_dictionary_check.txt")
    with open(chk_path, "w", encoding="utf-8") as fh:
        fh.write(f"dictionary: {path}\nrows: {len(rows)} original + {len(added)} added earlier + "
                 f"{len(new_rows)} new\nduplicate IDs: {dup or 'none'}\n")
        fh.write("rows indistinguishable from a trajectory (same heavy-atom graph + formula):\n")
        for g in same:
            fh.write("  " + ", ".join(g) + "\n")
        fh.write("SMILES / formula inconsistencies:\n")
        for b in bad or [("none", "")]:
            fh.write(f"  {b[0]} {b[1]}\n")
        fh.write("numbering gaps: " + "; ".join(f"{p}: {v}" for p, v in gaps.items() if v) + "\n")
    n_match = sum(1 for r in report if r["status"].startswith("matched"))
    print(f"[dictionary] {len(report)} mined species: {n_match} matched, {len(new_rows)} new rows"
          f"{' (' + ', '.join(r['Code_ID'] for r in new_rows[:10]) + (' ...' if len(new_rows) > 10 else '') + ')' if new_rows else ''}"
          f"; report: {rep_path}")
    reg.dict_report = {"rows": report, "new_rows": new_rows, "updated_path": upd_path if (new_rows or added) else None,
                       "report_path": rep_path, "check_path": chk_path}
    return reg.dict_report


def requested_status(reg, ids):
    """Status of every requested dictionary ID against ALL trajectories (not per figure scope).
    FOUND = mined in the trajectories and drawn as that ID; ALIAS = same graph+formula as a mined
    species; NOT_FOUND = in the dictionary but no mined fragment has its graph and formula;
    NOT_IN_DICTIONARY = the ID is not in the dictionary at all."""
    rows = []
    for fid in [str(x).strip() for x in ids]:
        k = reg.key_of.get(fid)
        if k is not None:
            st = reg.stats[k]
            hm = (getattr(reg, "h_match", {}) or {}).get(k, "")
            rows.append([fid, reg.formula(k), "FOUND",
                         f"mined as {reg.key_of[fid]}: peak count {st['peak']}, final count {st['final']}"
                         + (f"; match: {hm}" if hm else "")])
        elif fid in reg.dict_alias:
            k = reg.dict_alias[fid]
            rows.append([fid, reg.formula(k), "ALIAS",
                         f"same heavy-atom graph and formula as the mined species {reg.id(k)}, and no mined "
                         f"fragment has the H positions written in its SMILES; drawn as {reg.id(k)}"])
        elif fid in reg.dict_rows:
            f = reg.dict_rows[fid].get("Chemical_Formula", "")
            same = sorted({reg.id(kk) for kk in reg.sp if reg.formula(kk) == f and reg.id(kk)})
            hint = (f"mined species with the same formula but other connectivity: {', '.join(same)}"
                    if same else "no mined species has this formula")
            rows.append([fid, f, "NOT_FOUND",
                         "in the dictionary, but no mined fragment has this graph and formula; " + hint])
        else:
            rows.append([fid, "", "NOT_IN_DICTIONARY", "not in the species dictionary"])
    return rows
