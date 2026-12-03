"""Fig. S1 | Species key, and FigS1b | every species found in the reaction evolution (v6.17 layout).

v6.17: 6 cells per row (30.5 mm), one bond length for every drawing; a molecule wider than one cell spans two
cells instead of being shrunk, so bonds and element labels stay readable; IDs of the form ID-001 sorted by number.

Every species is drawn from its own covalent graph with the same registry and drawing code as the heat map and the
reaction networks, so an ID always shows the same structure everywhere. Layout: a fixed grid (8 cells per row on
183 mm) in class sections as in the species dictionary - precursors (P), intermediates (R), organic products (O),
inorganic products (I), gases (G) - each section headed by its class, species sorted by ID inside a section; one
common bond length (gallery_structure_scale); a drawing that must be reduced to fit its cell also gets smaller element
labels (down to gallery_atom_pt_min), so large molecules stay inside their cell. Under every drawing: ID and formula,
centred. The details (old dictionary ID, first appearance, cases, counts, page and position) are in
figures/source_data/<stem>.csv.
"""
from __future__ import annotations

import csv
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from . import depict as _dp
from .depict import BOND_IN, display_depiction, draw_mol, label_tex
from .style import COLORS, MM, save_figure, set_style

NCOL = 6
CELL_H = 1.05                         # inch
HEAD_H = 0.26                         # page title
SEC_H = 0.24                          # class section header
PAGE_MAX_H = 9.75                     # inch (248 mm)
SECTIONS = (("precursor", "Precursors (P)"), ("intermediate", "Intermediates (R)"),
            ("organic", "Organic products (O)"), ("inorganic", "Inorganic products (I)"), ("gas", "Gases (G)"))


def _id_sort(reg, k):
    sid = str(reg.id(k))
    m = re.search(r"(\d+)$", sid)
    if m and not re.match(r"^[PROIG]\d+$", sid):          # new IDs: 12, S12, ID-012
        return (0, int(m.group(1)), sid)
    m = re.match(r"([A-Za-z]*)(\d+)$", sid)
    pre, num = (m.group(1), int(m.group(2))) if m else (sid, 0)
    return (1 + {"P": 0, "R": 1, "O": 2, "I": 3, "G": 4}.get(pre, 9), num, sid)


def heatmap_keys(reg, source, top_n=16):
    """Species of the heat map (same ranking rule as fig_species)."""
    path = os.path.join(source, "species_final.csv")
    if not os.path.isfile(path):
        return []
    df = pd.read_csv(path, dtype={"species_id": str})
    df = df[df["class"] != "precursor"]
    if df.empty:
        return []
    per_case = df.pivot_table(index="species_id", columns=["group", "case"], values="final_count",
                              aggfunc="sum", fill_value=0)
    top = per_case.mean(axis=1).sort_values(ascending=False).head(top_n).index
    return [reg.key_of[str(i)] for i in top if str(i) in reg.key_of]


def _layout(keys, reg, ncol, span=None):
    """Pages of blocks: ('sec', class, label) headers and ('row', [keys]) rows, each page <= PAGE_MAX_H.
    span[k] = cells a species takes (1 or 2); a row holds at most ncol cells."""
    span = span or {}
    order = [c for c, _ in SECTIONS]
    by = {}
    for k in keys:
        c = reg.cls(k)
        by.setdefault(c if c in order else "other", []).append(k)
    blocks = []
    for c, lab in list(SECTIONS) + [("other", "Other")]:
        ks = sorted(by.get(c, []), key=lambda k: _id_sort(reg, k))
        if not ks:
            continue
        blocks.append(("sec", c, f"{lab}  \u2013  {len(ks)} species"))
        row, used = [], 0
        for k in ks:
            sp_ = min(int(span.get(k, 1)), ncol)
            if row and used + sp_ > ncol:
                blocks.append(("row", row))
                row, used = [], 0
            row.append(k)
            used += sp_
        if row:
            blocks.append(("row", row))
    pages, cur, h = [], [], HEAD_H
    for b in blocks:
        dh = SEC_H if b[0] == "sec" else CELL_H
        # a section header never ends a page
        need = dh + (CELL_H if b[0] == "sec" else 0.0)
        if cur and h + need > PAGE_MAX_H:
            pages.append(cur)
            cur, h = [], HEAD_H
        if b[0] == "row" and not cur:                    # continued section: repeat its header
            last = next((x for p in reversed(pages) for x in reversed(p) if x[0] == "sec"), None)
            if last is not None:
                cur.append(("sec", last[1], last[2].split("  \u2013")[0] + " (continued)"))
                h += SEC_H
        cur.append(b)
        h += dh
    if cur:
        pages.append(cur)
    return pages


def figure_gallery(keys, reg, out, cfg, ncol=None, stem="FigS1_species_key", per_page=None):
    keys = sorted(dict.fromkeys(k for k in keys if k in reg.sp), key=lambda k: _id_sort(reg, k))
    if not keys:
        return
    ncol = int(ncol or NCOL)
    ncfg = cfg.get("network") or {}
    span = _spans(keys, reg, ncfg, 177.8 * MM / ncol)
    pages = _layout(keys, reg, ncol, span)
    multi = len(pages) > 1
    if os.path.isdir(out):                                   # pages of an earlier run with another page count
        for f in os.listdir(out):
            if re.match(rf"^{re.escape(stem)}(_p\d+)?(_notes)?\.\w+$", f):
                os.remove(os.path.join(out, f))
    rows = []
    for n, page in enumerate(pages, 1):
        name = f"{stem}_p{n}" if multi else stem
        rows += _page(page, reg, out, cfg, ncol, name, stem.startswith("FigS1b"), n, len(pages), len(keys), span)
    _table(rows, reg, out, stem)
    print(f"[key] {len(keys)} species on {len(pages)} page(s): {stem}" + (f"_p1..p{len(pages)}" if multi else ""))


def _spans(keys, reg, ncfg, cw):
    """1 cell, or 2 when the drawing at the common bond length is wider than one cell."""
    from .depict import mol_extent
    tclasses = ncfg.get("text_only_classes", ["inorganic", "gas"]) or []
    bl = BOND_IN * float(ncfg.get("gallery_structure_scale", 0.72))
    out = {}
    for k in keys:
        try:
            dep = display_depiction(reg, k, ncfg.get("display_smiles"), tclasses, label_tex(reg, k,
                                                                                            ncfg.get("charge_overrides")))
            if dep.get("text_only") or len(dep["xy"]) < 2:
                out[k] = 1
                continue
            _s, w, _h = mol_extent(dep, bl)
            out[k] = 2 if w + 0.30 > cw else 1
        except Exception:
            out[k] = 1
    return out


def _table(rows, reg, out, stem):
    sd = os.path.join(out, "source_data")
    os.makedirs(sd, exist_ok=True)
    stats = getattr(reg, "stats", None) or {}
    old = getattr(reg, "old_ids", None) or {}
    with open(os.path.join(sd, f"{stem}.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["page", "row", "col", "id", "old_id", "formula", "class", "drawn_as", "first_seen_ps", "n_cases",
                    "peak_count_sum", "final_count_sum"])
        for page, r, c, k, how in rows:
            st = stats.get(k) or {}
            ft = st.get("first_t", np.inf)
            w.writerow([page, r, c, reg.id(k), old.get(k, reg.id(k)), reg.formula(k), reg.cls(k), how,
                        "" if not np.isfinite(ft) else round(float(ft), 3), len(st.get("cases", ())),
                        st.get("peak", ""), st.get("final", "")])


def _page(blocks, reg, out, cfg, ncol, stem, details, page, n_pages, n_total, span=None):
    span = span or {}
    set_style(cfg.get("dpi", 600))
    ncfg = cfg.get("network") or {}
    tclasses = ncfg.get("text_only_classes", ["inorganic", "gas"]) or []
    covr = ncfg.get("charge_overrides")
    W = 177.8 * MM
    cw = W / ncol
    H = HEAD_H + sum(SEC_H if b[0] == "sec" else CELL_H for b in blocks) + 0.04
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    title = "Species found in the reaction evolution (all cases)" if details else "Species key"
    if n_pages > 1:
        title += f"  \u2013  page {page} of {n_pages}  ({n_total} species)"
    ax.text(0.04, H - 0.12, title, ha="left", va="center", fontsize=7.5, fontweight="bold", color="#111111")
    bl = BOND_IN * float(ncfg.get("gallery_structure_scale", 0.72))
    fs_min_old = _dp.FS_MIN
    _dp.FS_MIN = float(ncfg.get("gallery_atom_pt_min", 4.6))      # common bond length: labels stay readable
    rows, y, r_idx = [], H - HEAD_H, 0
    try:
        for b in blocks:
            if b[0] == "sec":
                col = COLORS["class"].get(b[1], "#777777")
                ax.plot([0.04, W - 0.04], [y - SEC_H + 0.05] * 2, color=col, lw=0.8, solid_capstyle="butt")
                ax.text(0.05, y - SEC_H + 0.09, b[2], ha="left", va="bottom", fontsize=6.5, fontweight="bold",
                        color=tuple(np.array(plt.matplotlib.colors.to_rgb(col)) * 0.7))
                y -= SEC_H
                continue
            r_idx += 1
            y0 = y - CELL_H
            cpos = 0
            for c, k in enumerate(b[1]):
                sp_ = min(int(span.get(k, 1)), ncol)
                x0 = cpos * cw
                cwk = cw * sp_
                cpos += sp_
                cx = x0 + cwk / 2
                ax.add_patch(FancyBboxPatch((x0 + 0.03, y0 + 0.03), cwk - 0.06, CELL_H - 0.06,
                                            boxstyle="round,pad=0,rounding_size=0.04", fc="#FAFAFA", ec="#E1E3E6",
                                            lw=0.4, zorder=0.5))
                cls = reg.cls(k)
                idcol = tuple(np.array(plt.matplotlib.colors.to_rgb(COLORS["class"].get(cls, "#777777"))) * 0.7)
                lab = label_tex(reg, k, covr)
                strip = 0.30
                box_h = CELL_H - strip - 0.10
                ycen = y0 + strip + box_h / 2 + 0.03
                dep = display_depiction(reg, k, ncfg.get("display_smiles"), tclasses, lab)
                if dep.get("text_only"):
                    ax.text(cx, ycen, lab, ha="center", va="center", fontsize=8.0, fontweight="bold",
                            color="#111111", zorder=5)
                    how = "formula"
                else:
                    dep["bl"] = bl
                    draw_mol(ax, dep, cx, ycen, cwk - 0.26, box_h)
                    how = "structure"
                ax.text(cx, y0 + 0.165, str(reg.id(k)), ha="center", va="bottom", fontsize=7.0, fontweight="bold",
                        color=idcol, zorder=5)
                ax.text(cx, y0 + 0.06, lab, ha="center", va="bottom", fontsize=5.8, color="#444444", zorder=5)
                rows.append((page, r_idx, c + 1, k, how))
            y -= CELL_H
    finally:
        _dp.FS_MIN = fs_min_old
    notes = ["Species key; IDs, formulas and depictions identical to every figure and table (species_registry.csv)."]
    if details:
        notes.append("Every species mined from the trajectories, in class sections (P, R, O, I, G) and by ID. Old "
                     "dictionary ID, first appearance, cases and counts: source_data/FigS1b_all_mined_species.csv.")
    save_figure(fig, out, stem, notes)
    return rows
