"""Streaming extended-XYZ reader (corruption tolerant) and case discovery."""
from __future__ import annotations

import os
import re
from collections import Counter

import numpy as np

_KV = re.compile(r'([A-Za-z_][\w\-]*)=(?:"([^"]*)"|(\S+))')
_STAGE = re.compile(r"^stage_(\d+)_md_(\d+)\.(?:extxyz|xyz)$")


def parse_header(line: str) -> dict:
    return {m.group(1): (m.group(2) if m.group(2) is not None else m.group(3))
            for m in _KV.finditer(line)}


def _columns(prop: str):
    parts = prop.split(":")
    cols, c = {}, 0
    for k in range(0, len(parts) - 2, 3):
        n = int(parts[k + 2])
        cols[parts[k]] = (c, n)
        c += n
    return cols, c


class _Src:
    def __init__(self, fh):
        self.fh, self.buf = fh, []

    def readline(self):
        return self.buf.pop() if self.buf else self.fh.readline()

    def push(self, lines):
        self.buf.extend(reversed(lines))


def _is_int(s: str) -> bool:
    return s.strip().isdigit()


def iter_frames(path: str, stride: int = 1):
    """Yield frames as dicts. Truncated/corrupted frames (killed jobs) are skipped
    and the reader re-synchronises on the next valid 'natoms + Lattice' block."""
    idx = 0
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        src = _Src(fh)
        while True:
            line = src.readline()
            if not line:
                return
            if not _is_int(line):
                continue
            n = int(line.strip())
            header = src.readline()
            if not header:
                return
            if "Lattice=" not in header:
                src.push([header])
                continue
            body = []
            for _ in range(n):
                ln = src.readline()
                if not ln:
                    return
                body.append(ln)
            info = parse_header(header)
            cols, ncol = _columns(info.get("Properties", "species:S:1:pos:R:3"))
            toks = [b.split() for b in body]
            bad = next((k for k, t in enumerate(toks)
                        if len(t) < ncol or not t[0][:1].isalpha()), None)
            if bad is not None:
                rest = body[bad:]
                k2 = next((k for k, ln in enumerate(rest) if _is_int(ln)), None)
                if k2 is not None:
                    src.push(rest[k2:])
                continue
            take = idx % stride == 0
            idx += 1
            if not take:
                continue
            sc = cols.get("species", (0, 1))[0]
            pc = cols.get("pos", (1, 3))[0]
            sym = [t[sc] for t in toks]
            pos = np.array([t[pc:pc + 3] for t in toks], dtype=float)
            if "tags" in cols:
                tags = np.array([int(float(t[cols["tags"][0]])) for t in toks])
            else:
                tags = np.zeros(n, int)
            if "move_mask" in cols:
                mc = cols["move_mask"][0]
                move = np.array([t[mc].upper() in ("T", "TRUE", "1") for t in toks])
            else:
                move = np.ones(n, bool)
            lat = [float(x) for x in info["Lattice"].split()]
            cell = np.array(lat[:9]).reshape(3, 3) if len(lat) >= 9 else np.diag(lat[:3])
            yield {"symbols": sym, "pos": pos, "cell": cell, "tags": tags,
                   "move": move, "info": info}


def frame_energy(info: dict):
    for k in ("energy", "prop_energy", "energy_eV", "free_energy"):
        if k in info:
            try:
                return float(info[k])
            except ValueError:
                pass
    return None


def frame_time(info: dict):
    if "time_ps" in info:
        try:
            return float(info["time_ps"])
        except ValueError:
            return None
    return None


# ---------------------------------------------------------------------------
def _natural(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


_SNAPSHOT = re.compile(r"(^|[_\-.])(restart|final|nan_dump|checkpoint|ckpt|snapshot|relaxed|assembled|initial)"
                       r"([_\-.]|$)", re.I)


def _pure_md_files(folder):
    """Trajectory files of a pure-MD case. md_nvt_fast.py writes md.extxyz (the trajectory) plus restart.extxyz /
    final.extxyz / nan_dump.extxyz (single-frame copies of a state). v6.9 read them all, in natural order, as rounds
    of one trajectory: the checkpoint frames were appended after the last MD frame (time jumps back, false
    reactions, a false 'final' state, a transport window across the jump). Files whose name marks a state copy are
    not read; if nothing else is there, all files are read as before."""
    cand = [fn for fn in os.listdir(folder) if fn.lower().endswith((".extxyz", ".xyz"))
            and not fn.lower().startswith(("transport", "neb", "init"))]
    keep = [fn for fn in cand if not _SNAPSHOT.search(os.path.splitext(fn)[0])]
    if not keep:
        return sorted(cand, key=_natural), []
    return sorted(keep, key=_natural), sorted(f"{fn} (state copy, not a trajectory)" for fn in cand if fn not in keep)


def drop_abandoned_branches(frames):
    """A run continued from a checkpoint writes MD times again that the stopped job had already written; the frames
    between the checkpoint and the stop are an abandoned branch. For every time keep the frame written last, so the
    times increase strictly. Frames without time_ps are returned unchanged. Returns (frames, number dropped)."""
    if len(frames) < 2:
        return frames, 0
    times = [frame_time(f["info"]) for f in frames]
    if any(t is None for t in times):
        return frames, 0
    keep = []
    for f, t in zip(frames, times):
        while keep and keep[-1][1] >= t - 1e-9:
            keep.pop()
        keep.append((f, t))
    return [f for f, _ in keep], len(frames) - len(keep)


def discover_case(path: str, group: str):
    """MD+kMC cases: trajectories/stage_<s>_md_<r>.extxyz. Pure MD cases (no such files): every .extxyz/.xyz
    in trajectories/ (or the case folder) in natural order as rounds of one stage, or a single trajectory file
    given as the case path."""
    p0 = os.path.abspath(path.rstrip("/\\"))
    single = os.path.isfile(p0)
    root = os.path.dirname(p0) if single else p0
    traj = os.path.join(root, "trajectories")
    if not os.path.isdir(traj):
        traj = root
    md_files, md_skipped = [], []
    if single:
        md_files = [(1, 1, p0)]
    elif os.path.isdir(traj):
        for fn in os.listdir(traj):
            m = _STAGE.match(fn)
            if m:
                md_files.append((int(m.group(1)), int(m.group(2)), os.path.join(traj, fn)))
        if not md_files:                                   # pure MD: the trajectory files only (v6.11)
            keep_, md_skipped = _pure_md_files(traj)
            md_files = [(1, i + 1, os.path.join(traj, fn)) for i, fn in enumerate(keep_)]
    md_files.sort()
    pure_md = single or not any(_STAGE.match(os.path.basename(p_)) for _, _, p_ in md_files)
    # the same round written twice (stage_s_md_r.extxyz and stage_s_md_r.xyz): reading both inserts a
    # second, shorter copy of the round and makes the time run backwards at the join (structure jump,
    # spurious appearance/disappearance events). Keep the .extxyz, the format of every other round.
    by_round, skipped = {}, []
    for s_, r_, p_ in md_files:
        by_round.setdefault((s_, r_), []).append(p_)
    kept = []
    for (s_, r_), ps in sorted(by_round.items()):
        if len(ps) > 1:
            ext = [p_ for p_ in ps if p_.endswith(".extxyz")]
            keep = ext[0] if ext else sorted(ps)[0]
            skipped += [p_ for p_ in ps if p_ != keep]
            ps = [keep]
        kept.append((s_, r_, ps[0]))
    md_files = kept
    tr = os.path.join(traj, "transport_unwrapped.extxyz")
    evo = os.path.join(root, "evolution_summary.json")
    return {
        "name": (os.path.splitext(os.path.basename(p0))[0] if single else os.path.basename(root)),
        "mode": "MD" if pure_md else "MD+kMC",
        "group": group,
        "root": root,
        "md_files": md_files,
        "skipped_files": [os.path.basename(p_) + " (same round as the .extxyz)" for p_ in skipped] + md_skipped,
        "transport": tr if os.path.isfile(tr) else None,
        "evolution": evo if os.path.isfile(evo) else None,
        "neb_dir": os.path.join(root, "neb_paths"),
        "single": single,
        "source_path": p0,
    }


def _path_parts(c):
    parts = [x for x in os.path.normpath(c["root"]).replace("\\", "/").split("/") if x and x != "."]
    if c.get("single"):
        parts.append(c["name"])
    return parts or [c["name"]]


def unique_case_names(cases):
    """Give every case a unique name: its last folder, extended by parent folders (joined by '_') only as far as
    needed to separate cases whose short names collide. v6.8 added a single parent folder, which is not enough
    when several cases end in the same two folders (e.g. .../MIX_2/clear_MD/md_nvt_300K and
    .../PF6_2/clear_MD/md_nvt_300K): they then shared one name, one cache file and one result. Names of cases that
    did not collide stay as before, so existing caches are reused. A path listed twice gets a numeric suffix."""
    parts = [_path_parts(c) for c in cases]
    depth = [1] * len(cases)

    def name(i):
        return "_".join(parts[i][-depth[i]:])
    for _ in range(64):
        names = [name(i) for i in range(len(cases))]
        same = {}
        for i, n in enumerate(names):
            same.setdefault(n, set()).add(tuple(parts[i]))
        dup = [i for i, n in enumerate(names) if len(same[n]) > 1 and depth[i] < len(parts[i])]
        if not dup:
            break
        for i in dup:
            depth[i] += 1
    names = [name(i) for i in range(len(cases))]
    cnt, seen = Counter(names), Counter()
    for i, c in enumerate(cases):
        n = names[i]
        if cnt[n] > 1:
            seen[n] += 1
            n = f"{n}_{seen[n]}"
        c["short_name"] = c.get("short_name", c["name"])
        c["name"] = n
    return cases


def build_cases(cfg: dict):
    cases, missing = [], []
    for g, p in cfg["cases_input"]:
        c = discover_case(p, g)
        if not c["md_files"]:
            missing.append(p)
            continue
        cases.append(c)
    unique_case_names(cases)
    for c in cases:
        if c["name"] != c["short_name"]:
            print(f"[cases] {c['group']}: '{c['short_name']}' named '{c['name']}' (other cases end in the same folder)")
    roots = Counter(os.path.normpath(c["root"]) for c in cases)
    for r_, n_ in roots.items():
        if n_ > 1:
            print(f"[warn] the same case path is listed {n_} times in the YAML: {r_}")
    for c in cases:
        if c.get("skipped_files"):
            print(f"[files] {c['name']}: not read: " + ", ".join(c["skipped_files"]))
    return cases, missing


def case_mode(r):
    """'MD' or 'MD+kMC' for an analysed case: pure MD when its files are not stage_<s>_md_<r> files, or when it
    has a single stage and no kMC events."""
    names = [os.path.basename(f[2]) for f in r.get("md_files", [])]
    if names and not all(_STAGE.match(n) for n in names):
        return "MD"
    stages = {f[0] for f in r.get("md_files", [])}
    kmc = (r.get("kmc") or {}).get("kmc_events") or []
    return "MD" if (len(stages) <= 1 and not len(kmc)) else "MD+kMC"
