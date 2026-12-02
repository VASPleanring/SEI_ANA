"""Random access to trajectory frames by MD time (header scan + seek; nothing is parsed except the chosen frames).

The MD-time bookkeeping is the one of the main analysis: header time_ps per file, a running offset when a file starts
again at zero, abandoned restart branches removed (for every time the frame written last is kept).
"""
from __future__ import annotations

import numpy as np

from ..io import frame_time, parse_header


def _cols(prop):
    parts = prop.split(":")
    cols, c = {}, 0
    for k in range(0, len(parts) - 2, 3):
        n = int(parts[k + 2])
        cols[parts[k]] = (c, n)
        c += n
    return cols


def scan(case, dump_fs=100.0, stride=1):
    """[(t_abs, path, byte offset, stage, round)] of every kept frame of the case, in time order."""
    out, t_off = [], 0.0
    for stage, rnd, path in case["md_files"]:
        recs, idx = [], 0
        with open(path, "rb") as fh:
            while True:
                pos = fh.tell()
                ln = fh.readline()
                if not ln:
                    break
                s = ln.strip()
                if not s.isdigit():
                    continue
                n = int(s)
                hdr = fh.readline().decode("utf-8", "replace")
                if "Lattice=" not in hdr:
                    continue
                for _ in range(n):
                    if not fh.readline():
                        break
                if idx % stride == 0:
                    recs.append((frame_time(parse_header(hdr)), pos))
                idx += 1
        if not recs:
            continue
        if all(t is not None for t, _ in recs):
            keep = []
            for t, p in recs:
                while keep and keep[-1][0] >= t - 1e-9:
                    keep.pop()
                keep.append((t, p))
            recs = keep
        else:
            recs = [((k + 1) * dump_fs * stride / 1000.0 if t is None else t, p) for k, (t, p) in enumerate(recs)]
        tl = [t for t, _ in recs]
        off = 0.0 if (t_off > 0 and tl[0] >= t_off - 1e-6) else t_off
        out += [(off + t, path, p, stage, rnd) for t, p in recs]
        t_off = off + tl[-1]
    return out


def read_at(path, offset):
    with open(path, "rb") as fh:
        fh.seek(offset)
        n = int(fh.readline().strip())
        info = parse_header(fh.readline().decode("utf-8", "replace"))
        body = [fh.readline().decode("utf-8", "replace").split() for _ in range(n)]
    cols = _cols(info.get("Properties", "species:S:1:pos:R:3"))
    sc, pc = cols.get("species", (0, 1))[0], cols.get("pos", (1, 3))[0]
    sym = [t[sc] for t in body]
    pos = np.array([t[pc:pc + 3] for t in body], float)
    tags = np.array([int(float(t[cols["tags"][0]])) for t in body]) if "tags" in cols else np.zeros(n, int)
    if "move_mask" in cols:
        mc = cols["move_mask"][0]
        move = np.array([t[mc].upper() in ("T", "TRUE", "1") for t in body])
    else:
        move = np.ones(n, bool)
    lat = [float(x) for x in info["Lattice"].split()]
    cell = np.array(lat[:9]).reshape(3, 3) if len(lat) >= 9 else np.diag(lat[:3])
    return {"symbols": sym, "pos": pos, "cell": cell, "tags": tags, "move": move, "info": info}


def frames_at(case, times, cfg, index=None):
    """{target time: (actual time, frame)} for the frames nearest to the targets."""
    idx = index or scan(case, float(cfg.get("dump_fs", 100.0)), int(cfg.get("frame_stride", 1) or 1))
    if not idx:
        return {}
    ts = np.array([x[0] for x in idx])
    out = {}
    for tg in times:
        j = int(np.argmin(np.abs(ts - float(tg))))
        out[tg] = (float(ts[j]), read_at(idx[j][1], idx[j][2]))
    return out
