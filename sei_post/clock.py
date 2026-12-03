"""Accumulated MD + kMC clock (v6.25): the time stamp of every table and figure.

t_clock = MD time + the kMC waiting times tau of all kMC steps before that moment (evolution_summary.json,
kmc_events[].tau_ns, inserted after simulator stage s). Pure MD trajectories: t_clock = MD time.

register(results) builds the map of every case once (report.make_report, paper.run_paper); ck(case, t) converts MD
times; the MD time itself stays the bookkeeping clock inside the analysis (bond histories, windows, caches).
Time axes: clock_axis(ax) - scale x -> log10(1 + t / T0) (T0 = 1 ps), i.e. linear near t = 0 and logarithmic
above, so curves start at (0, 0); ticks 0, 10^n ps.
"""
from __future__ import annotations

import numpy as np

T0 = 1.0
MAPS = {}
LABEL = "MD + kMC time (ps)"


def clock_info(r):
    """(f: MD time -> clock ps, info dict) of one trajectory result."""
    fr = r.get("frames") or {}
    t = np.asarray(fr.get("t", []), float)
    st = np.asarray(fr.get("stage", np.ones(len(t))), float)
    ok = np.isfinite(t) & np.isfinite(st)
    t, st = t[ok], st[ok].astype(int)
    stages = sorted(set(st.tolist())) or [1]
    starts = np.array([t[st == s].min() if (st == s).any() else 0.0 for s in stages])
    tau = {}
    for e in (r.get("kmc") or {}).get("kmc_events", []) or []:
        try:
            tau[int(e.get("stage"))] = tau.get(int(e.get("stage")), 0.0) + 1000.0 * float(e.get("tau_ns"))
        except (TypeError, ValueError):
            pass
    offs = np.cumsum([0.0] + [tau.get(s, 0.0) for s in stages[:-1]])

    def f(x):
        x = np.asarray(x, float)
        i = np.clip(np.searchsorted(starts, x, side="right") - 1, 0, len(stages) - 1)
        return x + offs[i]
    t_end = float(t.max()) if len(t) else 0.0
    return f, {"n_kmc": len(tau), "tau_total_ps": float(sum(tau.values())),
               "tau_max_ps": float(max(tau.values())) if tau else 0.0, "t_md_end_ps": t_end,
               "t_clock_end_ps": float(f(t_end)) if len(t) else 0.0}


def register(results):
    for r in results:
        MAPS[r["name"]] = clock_info(r)[0]
    return MAPS


def ck(case, t):
    f = MAPS.get(case)
    return f(t) if f is not None else np.asarray(t, float)


def ck1(case, t):
    return float(ck(case, [float(t)])[0])


def ck_global(t):
    """One MD time on the clock for all registered cases: the median over the cases (used for global MD-time
    settings such as reaction_stages_ps / window edges)."""
    if not MAPS:
        return float(t)
    return float(np.median([float(f(np.asarray([float(t)]))[0]) for f in MAPS.values()]))


def fwd(t):
    return np.log10(1.0 + np.maximum(np.asarray(t, float), 0.0) / T0)


def inv(u):
    return T0 * (10.0 ** np.asarray(u, float) - 1.0)


def fmt_time(ps):
    ps = float(ps)
    if ps <= 0:
        return "0"
    e = int(np.floor(np.log10(ps) + 1e-9))
    return f"$10^{{{e}}}$" if abs(ps - 10 ** e) < 1e-6 * ps else f"{ps:.3g}"


def clock_axis(ax, label=LABEL, xmax=None):
    """x axis on the clock scale (data in clock ps)."""
    import matplotlib.ticker as mt
    ax.set_xscale("function", functions=(fwd, inv))
    lo, hi = ax.get_xlim()
    hi = float(xmax) if xmax else hi
    hi = max(hi, 1.0)
    ax.set_xlim(0.0, hi)
    top = int(np.ceil(np.log10(hi)))
    step = max(1, int(np.ceil(top / 6)))
    first = 1 if top >= 3 else 0                          # 10^0 sits too close to 0 on long axes
    ax.xaxis.set_major_locator(mt.FixedLocator([0.0] + [10.0 ** e for e in range(first, top + 1, step)]))
    ax.xaxis.set_minor_locator(mt.FixedLocator([m * 10.0 ** e for e in range(0, top + 1) for m in range(2, 10)
                                                if m * 10.0 ** e <= hi]))
    ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _p: fmt_time(v)))
    ax.xaxis.set_minor_formatter(mt.NullFormatter())
    if label:
        ax.set_xlabel(label)


TIME_COLS = ("t_ps", "t_start_ps", "t_end_ps", "t_mid_ps")


def clock_rows(head, rows):
    """Rows of a table with a 'case' column: every time column converted to the clock."""
    if "case" not in head or not any(c in head for c in TIME_COLS):
        return rows
    ic = head.index("case")
    it = [head.index(c) for c in TIME_COLS if c in head]
    out = []
    for r in rows:
        r = list(r)
        for i in it:
            try:
                r[i] = ck1(str(r[ic]), float(r[i]))
            except (TypeError, ValueError):
                pass
        out.append(r)
    return out


def hold_interp(x, y, grid, gap_factor=5.0):
    """Values of one trajectory on grid: linear inside a continuous MD segment, held constant across a kMC jump
    (a step in x larger than gap_factor x the median step), NaN outside [x_first, x_last]."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    out = np.full(len(grid), np.nan)
    if len(x) < 2:
        return out
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    inside = (grid >= x[0]) & (grid <= x[-1])
    out[inside] = np.interp(grid[inside], x, y)
    dx = np.diff(x)
    med = np.median(dx[dx > 0]) if (dx > 0).any() else 0.0
    for i in np.flatnonzero(dx > gap_factor * max(med, 1e-12)):
        m = (grid > x[i]) & (grid < x[i + 1])
        out[m] = y[i]
    return out
