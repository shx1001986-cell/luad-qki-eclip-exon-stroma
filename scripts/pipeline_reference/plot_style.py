#!/usr/bin/env python3
"""
Global Publication Style, Palette, Frozen Lockfile Loader & Red-Line Compliance Guard
Target journal: Genome Medicine / Springer Nature two-column format (width = 180 mm = 7.0866 in).
Enforces editable vector typography (pdf.fonttype=42, ps.fonttype=42, svg.fonttype='none'),
colorblind-safe unified palette, and automated red-line text compliance auditing on every main figure.
"""

# --- Portable release-path shim (sanitized; zero hardcoded local paths) ---
import argparse as _rel_argparse
from pathlib import Path as _RelPath

def _rel_get_paths():
    _ap = _rel_argparse.ArgumentParser(add_help=False)
    _ap.add_argument("--repo-root", default=str(_RelPath(__file__).resolve().parents[2]))
    _ap.add_argument("--data-dir", default=None)
    _ap.add_argument("--raw-dir", default=None)
    _ap.add_argument("--out-dir", default=None)
    _args, _ = _ap.parse_known_args()
    _root = _RelPath(_args.repo_root).resolve()
    _data = _RelPath(_args.data_dir).resolve() if _args.data_dir else (_root / "data")
    _raw = _RelPath(_args.raw_dir).resolve() if _args.raw_dir else (_root / "raw_data")
    _out = _RelPath(_args.out_dir).resolve() if _args.out_dir else (_root / "outputs_tmp")
    return _root, _data, _raw, _out

_REL_ROOT, _REL_DATA, _REL_RAW, _REL_OUT = _rel_get_paths()
# --------------------------------------------------------------------------


import os
import re
import json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

# ==============================================================================
# 1. Exact Project Paths
# ==============================================================================
AUDIT_BASE = str(_REL_DATA / "audit_ref")
P1_RES = str(_REL_DATA / "audit_ref" / "phase1_results")
E_ARCH = str(_REL_RAW / "archive_primary")
E_EXT = str(_REL_RAW / "ext_cohorts")

RES_DIR = os.path.join(AUDIT_BASE, "results")
FRZ_DIR = os.path.join(AUDIT_BASE, "final_freeze")
P5_DIR = os.path.join(FRZ_DIR, "patch5")
MF_DIR = os.path.join(FRZ_DIR, "micro_freeze")
S1_DIR = os.path.join(FRZ_DIR, "step1_data_alignment")
P0_DIR = os.path.join(FRZ_DIR, "phase0_chatgpt_audit")
PH1_DIR = os.path.join(FRZ_DIR, "phase1_final_refreeze")
P4_DIR = os.path.join(FRZ_DIR, "phase4_upstream_rebuild")
V2_DIR = os.path.join(FRZ_DIR, "final_v2_freeze")
FIG_ROOT = os.path.join(AUDIT_BASE, "manuscript_figures")
OUT_MAIN = os.path.join(FIG_ROOT, "output", "main")
OUT_SUPP = os.path.join(FIG_ROOT, "output", "supp")
os.makedirs(OUT_MAIN, exist_ok=True)
os.makedirs(OUT_SUPP, exist_ok=True)

LOCKFILE_PATH = os.path.join(MF_DIR, "frozen_manuscript_numbers.json")

# ==============================================================================
# 2. Unified Colorblind-Safe Palette (Genome Medicine Standard)
# ==============================================================================
PALETTE = {
    "cold_a": "#2B5C8F",        # Deep steel blue (Cold A: RBM47hi / DDR1hi immune-desert)
    "cold_a_light": "#D4E3F0",
    "cold_b": "#C85A32",        # Brick terracotta (Cold B: QKIhi / perivascular-C1Q+ myeloid)
    "cold_b_light": "#F5DDD4",
    "hot": "#2E8B57",           # Forest green (Inflamed Hot)
    "hot_light": "#D5ECDF",
    "eclip": "#D99B26",         # Amber gold (eCLIP direct binding / causal highlight)
    "eclip_light": "#F7E9C8",
    "mural": "#8B4570",         # Muted plum (Perivascular mural / PDGFRB+ stroma)
    "mural_light": "#EAD9E4",
    "neutral": "#8C969E",       # Neutral slate gray (NS / non-significant)
    "neutral_light": "#DCE1E5",
    "dark": "#22262A",          # Crisp charcoal for text & primary lines
    "grid": "#ECEFF2",          # Subtle grid tint
}

# Lineage UMI stack palette (restrained, colorblind-friendly)
LINEAGE_COLORS = {
    "Epithelial": "#2B5C8F",
    "Myeloid": "#C85A32",
    "Fibro_Mural": "#8B4570",
    "Endothelial": "#D99B26",
    "Lymphoid": "#2E8B57",
    "Other": "#B9C1C8",
}

MM_TO_IN = 1.0 / 25.4
FIG_WIDTH_MM = 180.0
FIG_WIDTH_IN = FIG_WIDTH_MM * MM_TO_IN  # 7.0866 in


def apply_pub_style():
    """Apply strict Genome Medicine / Springer Nature matplotlib rcParams."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.edgecolor": PALETTE["dark"],
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 8.0,
        "axes.titleweight": "bold",
        "axes.titlepad": 5.0,
        "axes.labelsize": 7.5,
        "axes.labelcolor": PALETTE["dark"],
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "xtick.color": PALETTE["dark"],
        "ytick.color": PALETTE["dark"],
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "legend.frameon": False,
        "legend.fontsize": 6.5,
        "legend.title_fontsize": 6.8,
        "lines.linewidth": 1.1,
        "patch.linewidth": 0.6,
        "mathtext.default": "regular",
    })


def load_lockfile():
    with open(LOCKFILE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def add_panel_label(ax, letter, x=-0.14, y=1.08):
    """Consistent 10 pt Bold uppercase panel label (A, B, C, D)."""
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=10.0, fontweight="bold", color=PALETTE["dark"],
        ha="left", va="bottom", clip_on=False,
    )


def fmt_p(p):
    """Format P/FDR cleanly for in-figure statistical annotations."""
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "NA"
    p = float(p)
    if p == 0.0:
        return "<1e-300"
    if p < 1e-3:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10.0 ** exp)
        return f"{mant:.1f}×10^{exp}".replace("^", "") if False else f"{mant:.1f}e{exp}"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}"


def sig_stars(fdr, p=None):
    if fdr is not None and not np.isnan(fdr):
        if fdr < 0.001:
            return "***"
        if fdr < 0.01:
            return "**"
        if fdr < 0.05:
            return "*"
    if p is not None and not np.isnan(p) and p < 0.05:
        return "†"
    return ""


def make_div_norm(vmin=-0.65, vmax=0.65):
    return TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)


def despine_all(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ==============================================================================
# 3. Automated Code-Level Red-Line Compliance Guard & Multi-Format Export
# ==============================================================================
ALWAYS_BANNED_TERMS = [
    r"\bsorin\b",
    r"\besrp1\b",
    r"ev-spp1",
    r"tsg-6",
    r"\bslc7a11\b",
    r"\bdrives\b",
    r"physical exclusion",
    r"precise clinical triage",
]

MAIN_ONLY_BANNED_TERMS = [
    r"su2c",
    r"mbrain",
    r"gse186344",
    r"gse179572",
]


def audit_figure_text(fig, fig_name, is_main=True, allow_notch3=False):
    """Inspect every matplotlib Text artist in fig for banned terms or architecture violations."""
    texts = []
    for t in fig.findobj(mpl.text.Text):
        s = t.get_text().strip()
        if s:
            texts.append(s)
    joined = "\n".join(texts)

    violations = []
    for pat in ALWAYS_BANNED_TERMS:
        if re.search(pat, joined, flags=re.IGNORECASE):
            violations.append(f"ALWAYS_BANNED match '{pat}'")
    if is_main:
        for pat in MAIN_ONLY_BANNED_TERMS:
            if re.search(pat, joined, flags=re.IGNORECASE):
                violations.append(f"MAIN_DEMOTED match '{pat}'")
        if not allow_notch3 and re.search(r"\bnotch3\b", joined, flags=re.IGNORECASE):
            # Allow 'NoNOTCH3' suffix only? Better: forbid bare 'NOTCH3' outside Fig1A & Fig3B!
            if re.search(r"(?<![a-z])notch3\b", joined, flags=re.IGNORECASE):
                violations.append("BARE 'NOTCH3' not permitted in this main figure")

    if violations:
        raise ValueError(f"[RED-LINE AUDIT FAILED on {fig_name}] " + "; ".join(violations))
    return len(texts)


def audit_zero_clipping(fig, fig_name, strict=True, tol_px=1.5):
    """
    Zero-Clipping Gate:
      1. Force canvas render via fig.canvas.draw().
      2. Inspect every visible non-empty matplotlib Text artist.
      3. Check (a) raw figure canvas boundary overflow (prevents width bloat / edge clipping),
         and (b) axes-box clipping when clip_on=True.
    Returns a detailed QC dict and raises ValueError if strict=True and any violation occurs.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bb = fig.get_window_extent(renderer)

    checked = 0
    overflow_items = []
    ax_clipped_items = []
    min_margins = {"left": 1e9, "right": 1e9, "bottom": 1e9, "top": 1e9}

    for t in fig.findobj(mpl.text.Text):
        if not t.get_visible():
            continue
        txt = t.get_text().strip()
        if not txt:
            continue
        # Skip hidden axes or out-of-range auto-generated tick labels (e.g. tick '0.8' outside xlim)
        if t.axes is not None:
            if not t.axes.get_visible():
                continue
            # Check if this Text is a tick label outside the current axis bounds
            is_xtick = any(t is tk.label1 or t is tk.label2 for tk in t.axes.xaxis.get_major_ticks() + t.axes.xaxis.get_minor_ticks())
            is_ytick = any(t is tk.label1 or t is tk.label2 for tk in t.axes.yaxis.get_major_ticks() + t.axes.yaxis.get_minor_ticks())
            if is_xtick:
                xlo, xhi = sorted(t.axes.get_xlim())
                tx = t.get_position()[0]
                if tx < xlo - 1e-6 or tx > xhi + 1e-6:
                    continue
            if is_ytick:
                ylo, yhi = sorted(t.axes.get_ylim())
                ty = t.get_position()[1]
                if ty < ylo - 1e-6 or ty > yhi + 1e-6:
                    continue
        try:
            bb = t.get_window_extent(renderer)
        except Exception:
            continue
        if not (np.isfinite(bb.x0) and np.isfinite(bb.x1) and np.isfinite(bb.y0) and np.isfinite(bb.y1)):
            continue
        if bb.width <= 0.1 or bb.height <= 0.1:
            continue
        checked += 1

        ml = bb.x0 - fig_bb.x0
        mr = fig_bb.x1 - bb.x1
        mb = bb.y0 - fig_bb.y0
        mt = fig_bb.y1 - bb.y1
        min_margins["left"] = min(min_margins["left"], ml)
        min_margins["right"] = min(min_margins["right"], mr)
        min_margins["bottom"] = min(min_margins["bottom"], mb)
        min_margins["top"] = min(min_margins["top"], mt)

        if ml < -tol_px or mr < -tol_px or mb < -tol_px or mt < -tol_px:
            short_txt = txt.replace("\n", " | ")[:60]
            overflow_items.append(
                f"'{short_txt}' (L={ml:.1f}, R={mr:.1f}, B={mb:.1f}, T={mt:.1f} px)"
            )

        # Only flag axes-box clipping when the artist's actual clip_box IS t.axes.bbox (not title/legend/labels)
        if t.get_clip_on() and t.axes is not None:
            cbox = t.get_clip_box()
            if cbox is not None:
                ax_bb = t.axes.get_window_extent(renderer)
                if (abs(cbox.x0 - ax_bb.x0) < 1.0 and abs(cbox.x1 - ax_bb.x1) < 1.0
                        and abs(cbox.y0 - ax_bb.y0) < 1.0 and abs(cbox.y1 - ax_bb.y1) < 1.0):
                    if (bb.x0 < ax_bb.x0 - tol_px or bb.x1 > ax_bb.x1 + tol_px
                            or bb.y0 < ax_bb.y0 - tol_px or bb.y1 > ax_bb.y1 + tol_px):
                        short_txt = txt.replace("\n", " | ")[:60]
                        ax_clipped_items.append(
                            f"'{short_txt}' clipped by axes (dxL={bb.x0 - ax_bb.x0:.1f}, dxR={ax_bb.x1 - bb.x1:.1f}, "
                            f"dyB={bb.y0 - ax_bb.y0:.1f}, dyT={ax_bb.y1 - bb.y1:.1f} px)"
                        )

    qc = {
        "figure": fig_name,
        "checked_text_artists": checked,
        "min_margin_left_px": round(float(min_margins["left"]), 2),
        "min_margin_right_px": round(float(min_margins["right"]), 2),
        "min_margin_bottom_px": round(float(min_margins["bottom"]), 2),
        "min_margin_top_px": round(float(min_margins["top"]), 2),
        "canvas_overflow_count": len(overflow_items),
        "ax_clipped_count": len(ax_clipped_items),
        "canvas_overflow_items": overflow_items,
        "ax_clipped_items": ax_clipped_items,
        "zero_clipping_pass": (len(overflow_items) == 0 and len(ax_clipped_items) == 0),
    }
    if strict and not qc["zero_clipping_pass"]:
        msg = []
        if overflow_items:
            msg.append("CANVAS_OVERFLOW: " + "; ".join(overflow_items[:6]))
        if ax_clipped_items:
            msg.append("AX_CLIPPED: " + "; ".join(ax_clipped_items[:6]))
        raise ValueError(f"[ZERO-CLIPPING GATE FAILED on {fig_name}] " + " || ".join(msg))
    return qc


def audit_min_linewidth(fig, min_required=0.30):
    """Inspect all visible stroked artists (lines, patches, collections, spines) for nonzero linewidth >= 0.30 pt."""
    min_lw = np.inf
    thin_items = []

    def _check(lw, label):
        nonlocal min_lw
        if lw is None:
            return
        try:
            v = float(lw)
        except Exception:
            return
        if not np.isfinite(v) or v <= 0.0:
            return
        if v < min_lw:
            min_lw = v
        if v < min_required - 1e-6:
            thin_items.append(f"{label}: {v:.3f} pt")

    for ax in fig.get_axes():
        if not ax.get_visible():
            continue
        for sp_name, sp in ax.spines.items():
            if sp.get_visible():
                _check(sp.get_linewidth(), f"spine[{sp_name}]")
        for ln in ax.get_lines():
            if ln.get_visible():
                col = ln.get_color()
                ls = ln.get_linestyle()
                if ls not in ("None", "none", "", None) and col not in ("none", "None"):
                    _check(ln.get_linewidth(), f"line[{ln.get_label()}]")
                mw = ln.get_markeredgewidth()
                if ln.get_marker() not in ("None", "none", "", None) and mw and mw > 0:
                    mec = ln.get_markeredgecolor()
                    if mec not in ("none", "None"):
                        _check(mw, f"markeredge[{ln.get_label()}]")
        for p in ax.patches:
            if p.get_visible():
                ec = p.get_edgecolor()
                if ec is not None and len(ec) == 4 and ec[3] > 0:
                    _check(p.get_linewidth(), f"patch[{type(p).__name__}]")
        for c in ax.collections:
            if c.get_visible():
                lws = c.get_linewidths()
                ecs = c.get_edgecolors()
                if ecs is not None and len(ecs) > 0 and np.any(ecs[:, 3] > 0):
                    for lw_i in np.atleast_1d(lws):
                        _check(lw_i, f"coll[{type(c).__name__}]")
    if not np.isfinite(min_lw):
        min_lw = 0.0
    return round(float(min_lw), 3), thin_items


def audit_data_clipping(fig, fig_name, strict=True, tol_rel=0.005):
    """
    Verify visible scatter / PathCollection points plotted in data coordinates
    lie within their parent axis xlim/ylim (prevents Fig. 4D dot clipping!).
    Ignores rasterized dense backgrounds only if they intentionally span a wide range? No — checks ALL visible PathCollection points!
    """
    clipped = []
    checked_pts = 0
    for ax in fig.get_axes():
        if not ax.get_visible():
            continue
        x0, x1 = sorted(ax.get_xlim())
        y0, y1 = sorted(ax.get_ylim())
        dx = max(x1 - x0, 1e-9)
        dy = max(y1 - y0, 1e-9)
        tx = dx * tol_rel
        ty = dy * tol_rel
        for coll in ax.collections:
            if not coll.get_visible():
                continue
            if not isinstance(coll, mpl.collections.PathCollection):
                continue
            if coll.get_offset_transform() != ax.transData:
                continue
            offs = coll.get_offsets()
            if offs is None or len(offs) == 0:
                continue
            arr = np.asarray(offs, dtype=float)
            fin = np.isfinite(arr[:, 0]) & np.isfinite(arr[:, 1])
            arr = arr[fin]
            if len(arr) == 0:
                continue
            checked_pts += len(arr)
            bad = (arr[:, 0] < x0 - tx) | (arr[:, 0] > x1 + tx) | (arr[:, 1] < y0 - ty) | (arr[:, 1] > y1 + ty)
            nbad = int(bad.sum())
            if nbad > 0:
                bpts = arr[bad]
                clipped.append(
                    f"ax='{ax.get_title()[:25]}' n={nbad} out (x=[{bpts[:,0].min():.3f},{bpts[:,0].max():.3f}] vs [{x0:.3f},{x1:.3f}]; "
                    f"y=[{bpts[:,1].min():.3f},{bpts[:,1].max():.3f}] vs [{y0:.3f},{y1:.3f}])"
                )
    if strict and clipped:
        raise ValueError(f"[DATA-CLIPPING GATE FAILED on {fig_name}] " + "; ".join(clipped))
    return checked_pts, clipped


def save_pub_figure(
    fig, basename, is_main=True, allow_notch3=False, dpi=600,
    strict_clip_gate=True, strict_data_gate=True, pad_inches=0.14,
    also_jpg=True, max_height_170mm=None, min_lw_pt=0.30,
):
    """Run automated red-line, zero-clipping, data-bounds & linewidth audits and export PDF/SVG/600-DPI PNG/300-DPI JPG."""
    n_txt = audit_figure_text(fig, basename, is_main=is_main, allow_notch3=allow_notch3)
    qc = audit_zero_clipping(fig, basename, strict=strict_clip_gate)
    n_pts, data_clipped = audit_data_clipping(fig, basename, strict=strict_data_gate)
    min_lw, thin_items = audit_min_linewidth(fig, min_required=min_lw_pt)
    if thin_items:
        raise ValueError(f"[LINEWIDTH GATE FAILED on {basename} (<{min_lw_pt} pt)] " + "; ".join(thin_items[:6]))

    out_dir = OUT_MAIN if is_main else OUT_SUPP
    pdf_p = os.path.join(out_dir, f"{basename}.pdf")
    svg_p = os.path.join(out_dir, f"{basename}.svg")
    png_p = os.path.join(out_dir, f"{basename}.png")

    # Unified tight bounding box with generous padding prevents any edge/label clipping
    fig.savefig(pdf_p, format="pdf", dpi=dpi, bbox_inches="tight", pad_inches=pad_inches)
    fig.savefig(svg_p, format="svg", dpi=dpi, bbox_inches="tight", pad_inches=pad_inches)
    fig.savefig(png_p, format="png", dpi=dpi, bbox_inches="tight", pad_inches=pad_inches)

    from PIL import Image
    with Image.open(png_p) as im:
        png_w, png_h = im.size
        png_mode = im.mode
        jpg_bytes = 0
        if also_jpg:
            jpg_p = os.path.join(out_dir, f"{basename}.jpg")
            rgb = im.convert("RGB")
            rgb.resize((rgb.width // 2, rgb.height // 2), Image.Resampling.LANCZOS).save(
                jpg_p, format="JPEG", quality=88, optimize=True, dpi=(300, 300)
            )
            jpg_bytes = os.path.getsize(jpg_p)

    scaled_h_170 = 170.0 * (float(png_h) / float(png_w))
    w_mm = fig.get_figwidth() / MM_TO_IN
    h_mm = fig.get_figheight() / MM_TO_IN
    plt.close(fig)

    if max_height_170mm is not None and scaled_h_170 > max_height_170mm:
        raise ValueError(
            f"[HEIGHT GATE FAILED on {basename}] scaled height at 170 mm width = {scaled_h_170:.1f} mm > {max_height_170mm:.1f} mm"
        )

    # Record per-figure QC JSON sidecar
    qc.update({
        "width_mm": round(w_mm, 1),
        "height_mm": round(h_mm, 1),
        "png_width_px": int(png_w),
        "png_height_px": int(png_h),
        "png_mode": png_mode,
        "scaled_height_170mm_mm": round(scaled_h_170, 1),
        "min_nonzero_lw_pt": min_lw,
        "checked_data_pts": int(n_pts),
        "data_clipped_count": len(data_clipped),
        "data_clipped_items": data_clipped,
        "dpi": dpi,
        "pad_inches": pad_inches,
        "total_text_artists": n_txt,
        "redline_pass": True,
        "png_bytes": os.path.getsize(png_p),
        "pdf_bytes": os.path.getsize(pdf_p),
        "svg_bytes": os.path.getsize(svg_p),
        "jpg_bytes": jpg_bytes,
    })
    qc_json_p = os.path.join(FIG_ROOT, f"_qc_{basename}.json")
    with open(qc_json_p, "w", encoding="utf-8") as f:
        json.dump(qc, f, indent=2, ensure_ascii=False)

    ext_str = "PDF/SVG/600-DPI PNG/300-DPI JPG" if also_jpg else "PDF/SVG/600-DPI PNG"
    print(
        f"[SAVED] {basename} ({png_w}x{png_h} px | h@170mm={scaled_h_170:.1f} mm | minLW={min_lw:.2f} pt | "
        f"{n_txt} texts | {n_pts} pts | PASS) -> {ext_str}",
        flush=True,
    )
    return pdf_p, svg_p, png_p
