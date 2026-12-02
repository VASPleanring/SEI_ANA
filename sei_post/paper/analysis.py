"""Post-processing of the atom-level pass (track.py): reaction events of single molecules.

Definitions (all on the filtered, two-threshold bonds of the main analysis):
  broken bond        a bond that disappears and stays absent for >= persist_ps (a bond that comes back earlier is a
                     reversible excursion: counted in the diagnostics, not as an event)
  EC ring opening    first broken ring bond of an EC molecule. Ring bonds: acyl C-O (carbonyl C - ring O) and alkyl
                     O-C (ring O - CH2). Bonds of the same EC that break within coincide_ps of the first one belong to
                     the same event.
  path               'carbonyl (acyl C-O)'  only acyl bonds broke in the event   -> carbonyl-first path
                     'ethylene (alkyl O-C)' only alkyl bonds broke                -> textbook (carbonate / LEDC) path
                     'mixed'                both kinds within coincide_ps
  opening depth      z_rel_A of the opening = height of the midpoint of the first broken ring bond above the Li
                     surface at that moment (v6.21: also classified into the composition zones of the case)
  CO formation       the carbonyl C keeps exactly one heavy neighbour, an O, and no H, for >= persist_ps
  CO deoxygenation   after CO formation the carbonyl C has no O neighbour for >= persist_ps
  CO fate            motif / formula of the fragment that holds the carbonyl C in the last frame
  anion decomposition first broken original bond of an FSI- or PF6- molecule
  atom origin        origin label (chem.initial_labels) of every atom of a given final motif (O2-, C carbide, F-)
Events at restarts that the main analysis judged as jumps (round_jump_rule) are labelled kind 'round_jump'.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .track import KIND_NAME

PATH_ACYL, PATH_ALKYL, PATH_MIXED = "carbonyl (acyl C-O)", "ethylene (alkyl O-C)", "mixed"
PATHS = (PATH_ACYL, PATH_ALKYL, PATH_MIXED)
CO_FATES = ("CO (gas, intact)", "deoxygenated: C carbide", "C-C coupled (CxOy)", "re-oxidised (CO2 / CO3)",
            "organic (C-H)", "other")


def jump_set(r):
    """(stage, round) of the restarts judged as jumps by the main analysis (events_qc.rejudge_boundaries)."""
    import re
    out = set()
    pat = re.compile(r"^stage_(\d+)_md_(\d+)\.")
    for b in (r or {}).get("boundaries") or []:
        if str(b.get("verdict", "")).startswith("jump"):
            m = pat.match(str(b.get("to_file", "")))
            if m:
                out.add((int(m.group(1)), int(m.group(2))))
    return out


class BondHistory:
    """Time-ordered changes of every recorded bond key."""

    def __init__(self, P):
        self.P = P
        ch = P["changes"]
        self.t_end = float(P["t_end"])
        self.by_key = defaultdict(list)
        for i in np.argsort(ch["t"], kind="stable"):
            self.by_key[int(ch["key"][i])].append(int(i))
        self.by_atom = defaultdict(set)
        N = P["N"]
        for k in self.by_key:
            self.by_atom[k // N].add(k)
            self.by_atom[k % N].add(k)
        self.ch = ch

    def off_intervals(self, key, initially_on=True):
        """[(t_off, t_on or inf, change index of the break)] of one bond."""
        out, on, t_off, i_off = [], initially_on, None, None
        for i in self.by_key.get(int(key), []):
            s, t = int(self.ch["sign"][i]), float(self.ch["t"][i])
            if s < 0 and on:
                on, t_off, i_off = False, t, i
            elif s > 0 and not on:
                out.append((t_off, t, i_off))
                on = True
        if not on:
            out.append((t_off, np.inf, i_off))
        return out

    def first_persistent_off(self, key, persist, initially_on=True):
        for t0, t1, i in self.off_intervals(key, initially_on):
            if t1 - t0 >= persist or not np.isfinite(t1):
                return t0, i
        return None, None

    def neighbours_timeline(self, atom, initial_keys):
        """[(t, set of neighbour atoms)] after every change of a bond of `atom`; first entry at t = -inf."""
        N = self.P["N"]
        cur = {(k // N if k % N == atom else k % N) for k in initial_keys}
        ev = sorted((float(self.ch["t"][i]), int(self.ch["sign"][i]), int(self.ch["key"][i]))
                    for k in self.by_atom.get(atom, ()) for i in self.by_key[k])
        out = [(-np.inf, set(cur))]
        for t, s, k in ev:
            other = k // N if k % N == atom else k % N
            if s > 0:
                cur.add(other)
            else:
                cur.discard(other)
            if out[-1][0] == t:
                out[-1] = (t, set(cur))
            else:
                out.append((t, set(cur)))
        return out


def _first_state(timeline, cond, persist, t_end, after=-np.inf):
    """First time >= after at which cond(neighbour set) holds for >= persist (or until the end)."""
    for n, (t, nb) in enumerate(timeline):
        t_next = timeline[n + 1][0] if n + 1 < len(timeline) else np.inf
        if t_next <= after or not cond(nb):
            continue
        ts = max(t, after) if np.isfinite(t) else after
        if (t_next - ts >= persist) or not np.isfinite(t_next):
            return float(ts) if np.isfinite(ts) else 0.0
    return None


def _kind(P, i, jumps):
    ch = P["changes"]
    k = KIND_NAME.get(int(ch["kind"][i]), "md")
    if k == "round_boundary" and (int(ch["stage"][i]), int(ch["round"][i])) in jumps:
        return "round_jump"
    return k


def ec_events(P, pc, jumps=frozenset(), persist=None, coincide=None):
    """One row per EC molecule of the first frame: ring opening, path, environment, CO formation / deoxygenation,
    final location and fate of its atoms."""
    persist = float(pc["persist_ps"] if persist is None else persist)
    coincide = float(pc["coincide_ps"] if coincide is None else coincide)
    H = BondHistory(P)
    N, sym, fin = P["N"], P["symbols"], P["final"]
    env = P["env"]
    rows = []
    for m in P["molecules"]:
        if m["type"] != "EC":
            continue
        r = m["roles"]
        cc, oc = r["Cc"], r["Oc"]
        lab = {int(k): l for k, l in m["bonds"]}
        ring = [(k, l) for k, l in lab.items() if l.startswith(("acyl", "alkyl"))]
        brk = []
        for k, l in ring:
            t0, i = H.first_persistent_off(k, persist)
            if t0 is not None:
                brk.append((t0, l, k, i))
        row = {"mol": m["mol"], "Cc": cc, "Oc": oc, "opened": bool(brk)}
        if brk:
            brk.sort()
            t0, l0, k0, i0 = brk[0]
            ev = [b for b in brk if b[0] <= t0 + coincide]
            kinds = {b[1].split()[0] for b in ev}
            path = PATH_ACYL if kinds == {"acyl"} else (PATH_ALKYL if kinds == {"alkyl"} else PATH_MIXED)
            e = env[i0] if i0 is not None and i0 < len(env) else [np.nan] * 4
            row.update(t_open=t0, path=path, n_bonds_in_event=len(ev), first_bond=l0,
                       kind=_kind(P, i0, jumps), stage=int(P["changes"]["stage"][i0]),
                       z_rel_A=e[0], n_metal_Li=e[1], d_metal_Li_A=e[2], n_Li_at_Oc=e[3],
                       n_ring_bonds_broken=len(brk))
        init = [k for k in lab if k // N == cc or k % N == cc]
        tl = H.neighbours_timeline(cc, init)

        def is_co(nb):
            heavy = [a for a in nb if sym[a] != "H"]
            return len(heavy) == 1 and sym[heavy[0]] == "O" and not any(sym[a] == "H" for a in nb)
        t_co = _first_state(tl, is_co, persist, P["t_end"])
        row["t_CO"] = t_co
        if t_co is not None:
            nb_co = next(nb for t, nb in reversed(tl) if t <= t_co + 1e-9)
            row["CO_with_original_O"] = oc in nb_co
            t_dx = _first_state(tl, lambda nb: not any(sym[a] == "O" for a in nb), persist, P["t_end"], after=t_co)
            row["t_deox"] = t_dx
        else:
            row["CO_with_original_O"] = None
            row["t_deox"] = None
        f_c, mo_c = str(fin["formula"][cc]), str(fin["motif"][cc])
        row["final_formula_Cc"], row["final_motif_Cc"] = f_c, mo_c
        row["final_formula_Oc"], row["final_motif_Oc"] = str(fin["formula"][oc]), str(fin["motif"][oc])
        row["final_z_Cc"], row["final_z_Oc"] = float(fin["zrel"][cc]), float(fin["zrel"][oc])
        row["final_z_Ca"] = float(np.mean(fin["zrel"][r["Ca"]]))
        row["final_z_Or"] = float(np.mean(fin["zrel"][r["Or"]]))
        row["CO_fate"] = co_fate(f_c, mo_c) if t_co is not None else ""
        rows.append(row)
    return rows


def co_fate(formula, motif):
    from .chem import formula_counter
    c = formula_counter(formula)
    if formula == "CO":
        return CO_FATES[0]
    if motif == "C (carbide)":
        return CO_FATES[1]
    if c.get("H", 0) > 0:
        return CO_FATES[4]
    if formula in ("CO2", "CO3") or motif == "CO3 2-":
        return CO_FATES[3]
    if c.get("C", 0) >= 2 and c.get("O", 0) >= 1:
        return CO_FATES[2]
    return CO_FATES[5]


def anion_events(P, pc, jumps=frozenset()):
    """First broken original bond of every FSI- / PF6- molecule, its height and kind; F released in the end."""
    persist = float(pc["persist_ps"])
    H = BondHistory(P)
    fin, sym = P["final"], P["symbols"]
    env = P["env"]
    rows = []
    for m in P["molecules"]:
        if m["type"] not in ("FSI", "PF6"):
            continue
        first = None
        n_broken = 0
        for k, lab in m["bonds"]:
            t0, i = H.first_persistent_off(k, persist)
            if t0 is None:
                continue
            n_broken += 1
            if first is None or t0 < first[0]:
                first = (t0, lab, i)
        fa = [a for a in m["atoms"] if sym[a] == "F"]
        row = {"mol": m["mol"], "type": m["type"], "n_bonds": len(m["bonds"]), "n_broken_end": n_broken,
               "F_released_end": int(sum(fin["formula"][a] == "F" for a in fa)), "n_F": len(fa)}
        if first:
            e = env[first[2]] if first[2] is not None and first[2] < len(env) else [np.nan] * 4
            row.update(t_first=first[0], first_bond=first[1], kind=_kind(P, first[2], jumps), z_rel_A=e[0],
                       n_metal_Li=e[1], d_metal_Li_A=e[2])
        rows.append(row)
    return rows


def origin_rows(P, motifs=("O2-", "C (carbide)", "F-")):
    """Final atoms of the given motifs with their origin label and height."""
    fin = P["final"]
    rows = []
    for a in range(P["N"]):
        mo = str(fin["motif"][a])
        if mo in motifs:
            rows.append({"atom": a, "motif": mo, "element": str(P["symbols"][a]), "origin": str(P["origin"][a]),
                         "z_rel_A": float(fin["zrel"][a])})
    return rows


def reversible_excursions(P, pc):
    """Diagnostics: ring-bond breaks of EC that came back within persist_ps (not counted as events)."""
    persist = float(pc["persist_ps"])
    H = BondHistory(P)
    n_short = n_long = 0
    for m in P["molecules"]:
        if m["type"] != "EC":
            continue
        for k, l in m["bonds"]:
            if not l.startswith(("acyl", "alkyl")):
                continue
            for t0, t1, _i in H.off_intervals(k):
                if t1 - t0 < persist:
                    n_short += 1
                else:
                    n_long += 1
    return n_short, n_long
