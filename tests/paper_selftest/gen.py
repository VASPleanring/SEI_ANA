"""Synthetic SEI trajectories for testing sei_post.paper (geometry only, no physics)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.environ.get("SEI_POST_PARENT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))))
from sei_post.graph import BondModel, PRECURSOR_KEYS
CUT = {"C-C": 1.65, "C-O": 1.55, "C-H": 1.25, "C-N": 1.55, "C-F": 1.50, "H-O": 1.15, "H-N": 1.15, "N-S": 1.85,
       "O-S": 1.70, "F-S": 1.85, "S-S": 2.25, "F-P": 1.85, "O-P": 1.85, "H-H": 0.90, "F-H": 1.15, "C-S": 1.95,
       "C-P": 2.00, "N-O": 1.55, "N-N": 1.60, "O-O": 1.60, "P-P": 2.40, "H-S": 1.50, "H-P": 1.55, "N-P": 1.85}


def ec(origin):
    r = 1.2
    ang = {"Cc": 90, "Or1": 162, "Ca1": 234, "Ca2": 306, "Or2": 18}
    P = {k: np.array([r*np.cos(np.radians(a)), r*np.sin(np.radians(a)), 0.0]) for k, a in ang.items()}
    P["Oc"] = np.array([0, 2.4, 0.0])
    for c in ("Ca1", "Ca2"):
        u = P[c] / np.linalg.norm(P[c])
        P[c + "H1"] = P[c] + 0.55*u + np.array([0, 0, 0.92])
        P[c + "H2"] = P[c] + 0.55*u - np.array([0, 0, 0.92])
    order = ["Cc", "Oc", "Or1", "Or2", "Ca1", "Ca2", "Ca1H1", "Ca1H2", "Ca2H1", "Ca2H2"]
    el = ["C", "O", "O", "O", "C", "C", "H", "H", "H", "H"]
    return el, np.array([P[k] for k in order]) + origin, order


def fsi(origin):
    P = {"N": [0, 0, 0], "S1": [-1.45, 0.6, 0], "S2": [1.45, 0.6, 0],
         "O1": [-1.9, 1.3, 1.1], "O2": [-1.9, 1.3, -1.1], "O3": [1.9, 1.3, 1.1], "O4": [1.9, 1.3, -1.1],
         "F1": [-2.4, -0.7, 0], "F2": [2.4, -0.7, 0]}
    order = list(P)
    return ["N", "S", "S", "O", "O", "O", "O", "F", "F"], np.array([P[k] for k in order], float) + origin, order


def pf6(origin):
    d = 1.6
    P = [[0, 0, 0]] + [[d, 0, 0], [-d, 0, 0], [0, d, 0], [0, -d, 0], [0, 0, d], [0, 0, -d]]
    return ["P"] + ["F"]*6, np.array(P, float) + origin, ["P"] + [f"F{i}" for i in range(6)]


def build(anions, seed):
    a = 3.51; n = 5; L = n*a
    sym, pos, move, tags = [], [], [], []
    for layer in range(6):
        off = 0 if layer % 2 == 0 else a/2
        for i in range(n):
            for j in range(n):
                sym.append("Li"); pos.append([i*a + off, j*a + off, layer*a/2]); move.append(layer >= 3); tags.append(1)
    ztop = 5*a/2
    mols = []
    slots = [(x, y) for x in (3.0, 9.0, 15.0) for y in (3.5, 11.0)]
    zs = [ztop + 3.2, ztop + 9.0, ztop + 15.0, ztop + 21.0]
    for zl, z in enumerate(zs):
        for s, (x, y) in enumerate(slots):
            kind = "EC"
            if zl == 3 and s < len(anions):
                kind = anions[s]
            org = np.array([x, y, z])
            el, P, order = {"EC": ec, "FSI": fsi, "PF6": pf6}[kind](org)
            i0 = len(sym)
            sym += el; pos += P.tolist(); move += [True]*len(el); tags += [0]*len(el)
            mols.append((kind, i0, order))
    for s in range(len(anions)):
        sym.append("Li"); pos.append([slots[s][0] + 1.0, slots[s][1] - 3.0, zs[3] - 1.5]); move.append(True); tags.append(0)
    cell = np.diag([L, L, 70.0])
    return np.array(sym), np.array(pos, float), np.array(move), np.array(tags), cell, mols


def write_frame(fh, sym, pos, move, tags, cell, t, e):
    lat = " ".join(f"{x:.4f}" for x in cell.ravel())
    fh.write(f"{len(sym)}\nLattice=\"{lat}\" Properties=species:S:1:pos:R:3:tags:I:1:move_mask:L:1 time_ps={t:.4f} energy={e:.4f} pbc=\"T T F\"\n")
    for s, p, m, tg in zip(sym, pos, move, tags):
        fh.write(f"{s} {p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {tg} {'T' if m else 'F'}\n")


def make_case(root, anions, seed, plan):
    os.makedirs(os.path.join(root, "trajectories"), exist_ok=True)
    sym, pos0, move, tags, cell, mols = build(anions, seed)
    ECs = [m for m in mols if m[0] == "EC"]
    def idx(m, name): return m[1] + m[2].index(name)
    rng = np.random.default_rng(seed)
    pos = pos0.copy()
    ev = sorted(plan)
    zsurf = 5*3.51/2
    done = set()
    for stg, t0, t1 in [(1, 0.0, 30.0), (2, 30.0, 60.0)]:
        with open(os.path.join(root, "trajectories", f"stage_{stg}_md_1.extxyz"), "w") as fh:
            nfr = int(round((t1 - t0) / 0.1))
            for f in range(nfr + 1 if stg == 1 else nfr):
                t = t0 + f*0.1 + (0.1 if stg == 2 else 0.0)
                for (te, what, mi) in ev:
                    if te <= t and (te, what, mi) not in done:
                        done.add((te, what, mi))
                        m = ECs[mi] if what in ("acyl", "alkyl", "co", "deox", "sink") else None
                        if what == "acyl":
                            cc, o1 = idx(m, "Cc"), idx(m, "Or1")
                            u = pos[cc] - pos[o1]; u /= np.linalg.norm(u)
                            for nm in ("Cc", "Oc"):
                                pos[idx(m, nm)] += 0.45*u
                        elif what == "alkyl":
                            o1 = idx(m, "Or1"); ca = idx(m, "Ca1")
                            u = pos[ca] - pos[o1]; u /= np.linalg.norm(u)
                            for nm in ("Ca1", "Ca1H1", "Ca1H2", "Ca2", "Ca2H1", "Ca2H2"):
                                pos[idx(m, nm)] += 0.6*u
                        elif what == "co":
                            for nm in ("Cc", "Oc"):
                                pos[idx(m, nm)] += np.array([0, 1.4, 0])
                        elif what == "sink":
                            for nm in ("Cc", "Oc"):
                                pos[idx(m, nm)][2] = zsurf + 1.2 + (0.0 if nm == "Cc" else 0.3)
                            pos[idx(m, "Oc")][0] = pos[idx(m, "Cc")][0] + 0.9
                            pos[idx(m, "Oc")][1] = pos[idx(m, "Cc")][1] + 0.6
                        elif what == "deox":
                            pos[idx(m, "Oc")] += np.array([1.0, 0.8, 0.0])
                        elif what == "fsiF":
                            fm = [x for x in mols if x[0] in ("FSI", "PF6")][mi]
                            fi = fm[1] + fm[2].index("F1")
                            pos[fi] += np.array([0, -1.0, -1.0])
                noise = rng.normal(0, 0.02, pos.shape); noise[~move] = 0
                write_frame(fh, sym, pos + noise, move, tags, cell, t, -1000.0 - 0.01*t)
    ev_json = {"timeline": [{"type": "kmc_event", "stage": 1, "event_idx": 1, "barrier_eV": 0.62, "delta_E_rxn_eV": -0.8,
                             "tau_ns": 3.2, "p_unseen": 0.1},
                            {"type": "md_round", "stage": 1, "round": 1, "E_ref": -1000.0, "time_md_ps": 30.0}]}
    json.dump(ev_json, open(os.path.join(root, "evolution_summary.json"), "w"))
    os.makedirs(os.path.join(root, "neb_paths"), exist_ok=True)
    json.dump({"channels": [{"barrier_eV": 0.62, "delta_E_rxn_eV": -0.8, "selected": True},
                            {"barrier_eV": 0.95, "delta_E_rxn_eV": -0.2, "selected": False},
                            {"barrier_eV": 1.30, "delta_E_rxn_eV": 0.1, "selected": False}]},
              open(os.path.join(root, "neb_paths", "stage_1_channels.json"), "w"))


PLAN1 = [(2.0, "acyl", 0), (3.0, "acyl", 1), (5.0, "alkyl", 2), (8.0, "acyl", 3), (12.0, "co", 0),
         (14.0, "sink", 0), (20.0, "deox", 0), (30.05, "acyl", 4), (40.0, "fsiF", 0), (45.0, "alkyl", 5)]
PLAN2 = [(1.5, "acyl", 0), (4.0, "alkyl", 1), (6.0, "acyl", 2), (9.0, "co", 2), (10.0, "sink", 2),
         (25.0, "deox", 2), (35.0, "acyl", 3), (50.0, "fsiF", 0)]

if __name__ == "__main__":
    base = sys.argv[1] if len(sys.argv) > 1 else "selftest_data"
    make_case(f"{base}/FSI_1", ["FSI", "FSI"], 1, PLAN1)
    make_case(f"{base}/FSI_2", ["FSI", "FSI"], 2, PLAN2)
    make_case(f"{base}/PF6_1", ["PF6", "PF6"], 3, PLAN2)
    make_case(f"{base}/MIX_1", ["FSI", "PF6"], 4, PLAN1)
    print("synthetic cases written to", base)
