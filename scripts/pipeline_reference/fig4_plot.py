#!/usr/bin/env python3
"""
Figure 4: Multi-Patient Whole-Transcriptome Spatial Validation (Nested LMM + Dual Spatial Permutations + LOPO)
Size: 180 x 198 mm (7.087 x 7.795 in)
Step 2 v3 refinement:
  - Panel C: Objective title 'Core spatial associations (nested LMM, macro-block perm. & LOPO; 21,672 spots)';
             column header 'Tor* P' with honest color hierarchy (gray #7F8C8D for P>=0.05, dark bold for P<0.05);
             compact footnote '*Toroidal whole-slide shift sensitivity (~31% off-tissue excluded)'.
  - Clean spacing across 4A-4B spatial maps & 4C-4D statistical panels + 600 DPI PNG visual audit.
"""

import os
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from scipy.spatial import cKDTree
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from plot_style import (
    PALETTE, FIG_WIDTH_IN, MM_TO_IN,
    E_ARCH, E_EXT, PH1_DIR,
    apply_pub_style, load_lockfile, add_panel_label, fmt_p, make_div_norm, save_pub_figure,
)

GENES = [
    "QKI", "RBM47", "DDR1",
    "PDGFRB", "MCAM", "CSPG4", "RGS5", "ABCC9", "KCNJ8",
    "C1QA", "C1QB", "C1QC", "CD14", "CD163", "VSIG4",
    "CD8A", "CD8B", "CD3D", "CD3E", "GZMA", "GZMB", "PRF1",
    "EPCAM", "KRT7", "KRT8", "KRT18", "KRT19",
]


def zscore_arr(a):
    sd = np.nanstd(a, ddof=1)
    return (a - np.nanmean(a)) / sd if sd > 0 else np.zeros_like(a)


def load_slide_for_plot(kind, slide_id):
    if kind == "dezuani":
        dz_dir = os.path.join(E_EXT, "dezuani_emtab13530")
        with h5py.File(os.path.join(dz_dir, f"{slide_id}-filtered_feature_bc_matrix.h5"), "r") as f:
            m = f["matrix"]
            mat = sparse.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]), shape=tuple(m["shape"][:]))
            bcs = [x.decode() if isinstance(x, bytes) else str(x) for x in m["barcodes"][:]]
            feats = [x.decode() if isinstance(x, bytes) else str(x) for x in m["features/name"][:]]
        pos = pd.read_csv(os.path.join(dz_dir, f"{slide_id}_tissue_positions_list.csv"), header=None)
    else:
        v189 = os.path.join(E_ARCH, r"sc_visium_tcga\visium_gse189487_cache\extracted")
        prefix = "GSM5702473_TD1" if slide_id == "TD1" else "GSM5702474_TD2"
        bcs = pd.read_csv(os.path.join(v189, f"{prefix}_barcodes.tsv.gz"), sep="\t", header=None)[0].tolist()
        feats = pd.read_csv(os.path.join(v189, f"{prefix}_features.tsv.gz"), sep="\t", header=None)[1].astype(str).tolist()
        pos = pd.read_csv(os.path.join(v189, f"{prefix}_tissue_positions_list.csv.gz"), header=None)
        mat = mmread(os.path.join(v189, f"{prefix}_matrix.mtx.gz")).tocsc()

    pos.columns = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"]
    pos_in = pos[pos["in_tissue"] == 1].set_index("barcode")
    bc2col = {b: i for i, b in enumerate(bcs)}
    keep_bcs = [b for b in pos_in.index if b in bc2col]
    sub_mat = mat[:, [bc2col[b] for b in keep_bcs]].tocsr()
    tot = np.asarray(sub_mat.sum(axis=0)).ravel().astype(float)
    good = tot >= 500
    sub_mat = sub_mat[:, good]
    tot = tot[good]
    keep_bcs = [keep_bcs[i] for i in range(len(keep_bcs)) if good[i]]

    sym2rows = {}
    for i, s in enumerate(feats):
        if s in GENES:
            sym2rows.setdefault(s, []).append(i)

    d = {
        "row": pos_in.loc[keep_bcs, "array_row"].values.astype(float),
        "col": pos_in.loc[keep_bcs, "array_col"].values.astype(float),
    }
    d["x_um"] = d["col"] * 50.0
    d["y_um"] = -d["row"] * 86.6025
    for g in GENES:
        raw = np.asarray(sub_mat[sym2rows[g], :].sum(axis=0)).ravel().astype(float) if g in sym2rows else np.zeros(len(keep_bcs))
        d[g] = np.log1p(1e4 * raw / np.maximum(tot, 1.0))

    sdf = pd.DataFrame(d)
    sdf["RBM47_DDR1"] = 0.5 * (zscore_arr(sdf["RBM47"].values) + zscore_arr(sdf["DDR1"].values))
    sdf["Perivasc_Mural"] = zscore_arr(sdf[["PDGFRB", "MCAM", "CSPG4"]].mean(axis=1).values)
    sdf["C1Q_TAM"] = zscore_arr(sdf[["C1QA", "C1QB", "C1QC", "CD14", "CD163", "VSIG4"]].mean(axis=1).values)
    sdf["CD8_T"] = zscore_arr(sdf[["CD8A", "CD8B", "CD3D", "CD3E", "GZMA", "GZMB", "PRF1"]].mean(axis=1).values)
    # Strict physical hexagonal 6-NN (100 um pitch; excludes (+-2, 0) 2-ring spots)
    arr_r = sdf["row"].values.astype(int)
    arr_c = sdf["col"].values.astype(int)
    coords_um = np.column_stack([arr_c.astype(float) * 50.0, arr_r.astype(float) * 86.60254])
    nbs1 = cKDTree(coords_um).query_ball_point(coords_um, r=105.0)
    degs = np.array([len(nb) - 1 for nb in nbs1])
    n_pm20 = sum(1 for i, nb in enumerate(nbs1) for j in nb if j != i and abs(arr_r[j] - arr_r[i]) == 2 and arr_c[j] == arr_c[i])
    assert int(degs.max()) == 6 and n_pm20 == 0, f"{slide_id}: 6-NN failed (max_deg={degs.max()}, pm20={n_pm20})"
    cd8_v = sdf["CD8_T"].values
    sdf["NB1_CD8"] = zscore_arr(np.array([np.mean([cd8_v[j] for j in nb if j != i]) if len(nb) > 1 else np.nan for i, nb in enumerate(nbs1)]))
    sdf["ColdB_Perivasc_Niche"] = 0.5 * (sdf["Perivasc_Mural"] + sdf["C1Q_TAM"])
    sdf["Desert_vs_CD8"] = 0.5 * (sdf["RBM47_DDR1"] - sdf["NB1_CD8"])
    return sdf


def draw_spatial_pair(fig, subspec, sdf, slide_title, panel_letter):
    gs_sub = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=subspec, wspace=0.07)
    ax1 = fig.add_subplot(gs_sub[0, 0])
    ax2 = fig.add_subplot(gs_sub[0, 1])

    v1 = np.clip(-sdf["Desert_vs_CD8"].values, -2.2, 2.2)
    ax1.scatter(sdf["x_um"], sdf["y_um"], c=v1, cmap="RdBu_r", norm=make_div_norm(-2.2, 2.2),
                s=3.2, linewidths=0, rasterized=True)
    ax1.set_aspect("equal")
    ax1.set_xticks([]); ax1.set_yticks([])
    for sp in ax1.spines.values():
        sp.set_visible(True); sp.set_color(PALETTE["neutral_light"]); sp.set_linewidth(0.5)
    ax1.set_title(f"{slide_title}\nCD8+ NB1 − RBM47/DDR1\n(Blue: RBM47/DDR1 desert; Red: CD8+ NB1)",
                  fontsize=5.85, fontweight="bold", pad=3.5, linespacing=1.15)

    v2 = np.clip(sdf["ColdB_Perivasc_Niche"].values, -2.2, 2.2)
    sc2 = ax2.scatter(sdf["x_um"], sdf["y_um"], c=v2, cmap="RdBu_r", norm=make_div_norm(-2.2, 2.2),
                      s=3.2, linewidths=0, rasterized=True)
    ax2.set_aspect("equal")
    ax2.set_xticks([]); ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_visible(True); sp.set_color(PALETTE["neutral_light"]); sp.set_linewidth(0.5)
    ax2.set_title(f"{slide_title}\n0.5 × (Perivasc. mural + C1Q+ TAM)\n(Red: Cold B niche enriched)",
                  fontsize=5.65, fontweight="bold", pad=3.5, linespacing=1.15)

    # Calibrated 500 um scalebar with solid_capstyle="butt" (exact ~5.00 horizontal pitches)
    # Bar sits in blank whitespace below all tissue spots; label sits beneath bar for extra spot clearance
    x_span = sdf["x_um"].max() - sdf["x_um"].min()
    y_span = sdf["y_um"].max() - sdf["y_um"].min()
    x0 = sdf["x_um"].min() + 0.03 * x_span
    y0 = sdf["y_um"].min() - 0.048 * y_span
    pad_y_lo = sdf["y_um"].min() - 0.160 * y_span
    pad_y_hi = sdf["y_um"].max() + 0.04 * y_span
    ax1.set_ylim(pad_y_lo, pad_y_hi)
    ax2.set_ylim(pad_y_lo, pad_y_hi)

    rect1 = Rectangle((x0 - 80, y0 - 380), 660, 445, facecolor="white", edgecolor="none", alpha=0.85, zorder=7)
    ax1.add_patch(rect1)
    ax1.plot([x0, x0 + 500.0], [y0, y0], color=PALETTE["dark"], lw=1.7, solid_capstyle="butt", zorder=8)
    ax1.text(x0 + 250.0, y0 - 85, "500 μm", ha="center", va="top", fontsize=5.0, fontweight="bold", color=PALETTE["dark"], zorder=9)
    ax2.text(0.03, 0.022, "Same scale (500 μm)", transform=ax2.transAxes, ha="left", va="bottom",
             fontsize=4.6, color=PALETTE["dark"], style="italic",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85), zorder=8)

    cbar = fig.colorbar(sc2, ax=[ax1, ax2], orientation="horizontal", fraction=0.055, pad=0.045, aspect=28)
    cbar.ax.tick_params(labelsize=5.4, length=2)
    cbar.set_ticks([-2, 0, 2])
    cbar.set_label("Standardized spatial score (z)", fontsize=5.7, labelpad=1.8)

    add_panel_label(ax1, panel_letter, x=-0.10, y=1.16)


def main():
    apply_pub_style()
    lock = load_lockfile()

    fig = plt.figure(figsize=(FIG_WIDTH_IN, 190.0 * MM_TO_IN))
    gs_top = gridspec.GridSpec(1, 2, figure=fig, left=0.045, right=0.975, top=0.935, bottom=0.565, wspace=0.13)
    gs_bot = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.34, 0.86], left=0.258, right=0.975, top=0.455, bottom=0.112, wspace=0.22)

    sdf_dz = load_slide_for_plot("dezuani", "P24_T1")
    sdf_189 = load_slide_for_plot("gse189487", "TD1")
    draw_spatial_pair(fig, gs_top[0, 0], sdf_dz, "De Zuani P24_T1", "A")
    draw_spatial_pair(fig, gs_top[0, 1], sdf_189, "GSE189487 TD1 (IAC)", "B")

    # ==========================================================================
    # Panel C: Core Spatial Associations (Strict 6-NN Nested LMM + 5,000x Perm + LOPO)
    # ==========================================================================
    axC = fig.add_subplot(gs_bot[0, 0])
    p5c = pd.read_csv(os.path.join(PH1_DIR, "phase1_visium_6nn_nested_perm_lopo.csv")).set_index("Test")
    lopo = pd.read_csv(os.path.join(PH1_DIR, "phase1_visium_6nn_lopo_6fold_details.csv"))

    valid_9 = [
        ("Niche_CAF_vs_Pericyte_Strict", "Niche: MMP11+ CAF ↔ Perivasc. strict"),
        ("Niche_CAF_vs_Pericyte_NoNOTCH3", "Niche: MMP11+ CAF ↔ Perivasc. mural"),
        ("Niche_CAF_vs_C1Q_TAM", "Niche: MMP11+ CAF ↔ C1Q+ TAM"),
        ("Prop2_QKI_vs_NB1_Pericyte_NoNOTCH3", "Tumor QKI–RBM47 vs NB1 Perivasc. mural"),
        ("Prop2_QKI_vs_NB1_Pericyte_Strict", "Tumor QKI–RBM47 vs NB1 Perivasc. strict"),
        ("Prop2_QKI_vs_NB1_C1Q_TAM", "Tumor QKI–RBM47 vs NB1 C1Q+ TAM"),
        ("Prop1_DDR1_vs_NB1_CD8", "Tumor DDR1 vs NB1 CD8+ T"),
        ("Prop1_Desert_vs_NB1_CD8", "Tumor RBM47/DDR1 vs NB1 CD8+ T"),
        ("Core_QKI_RBM47_vs_DDR1", "Tumor QKI–RBM47 vs DDR1"),
    ]
    valid_9 = list(reversed(valid_9))
    axC.axvline(0, color=PALETTE["dark"], lw=0.65, ls="--")

    tor_valid_fracs = []
    tor_ns_fdrs = []
    for i, (k, lbl) in enumerate(valid_9):
        r = p5c.loc[k]
        b, lo, hi = float(r["Full_Nested_beta"]), float(r["Full_Nested_CI_lo"]), float(r["Full_Nested_CI_hi"])
        col = PALETTE["mural"] if k.startswith("Niche_") else (PALETTE["cold_b"] if b > 0 else PALETTE["cold_a"])
        axC.errorbar(b, i, xerr=[[b - lo], [hi - b]], fmt="s", color=col, ms=4.1, elinewidth=1.0, capsize=1.5, zorder=4)

        tor_p = float(r["Tor_Perm_P_Clean"])
        tor_valid_fracs.append(float(r["Tor_Valid_Frac"]))
        if tor_p >= 0.05:
            tor_ns_fdrs.append(float(r["Toroidal_FDR"]))
        axC.text(0.415, i, f"{float(r['Empirical_BlockPerm_P']):.4f}", va="center", ha="center",
                 fontsize=4.9, color=PALETTE["dark"], fontweight="bold")
        axC.text(0.558, i, f"{tor_p:.4f}", va="center", ha="center", fontsize=4.9,
                 color=PALETTE["dark"] if tor_p < 0.05 else "#555555",
                 fontweight="bold" if tor_p < 0.05 else "normal",
                 style="normal" if tor_p < 0.05 else "italic")
        axC.text(0.708, i, fmt_p(r["DropP10_Nested_P"]), va="center", ha="center",
                 fontsize=4.9, color=col, fontweight="bold")

    axC.text(0.415, len(valid_9) - 0.38, "Blk P", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color=PALETTE["dark"])
    axC.text(0.558, len(valid_9) - 0.38, "Tor* P", ha="center", va="bottom", fontsize=5.1, fontweight="normal", color="#555555")
    axC.text(0.708, len(valid_9) - 0.38, "−P10 P", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color=PALETTE["dark"])

    n_spots_tot = int(lock["cohorts_12_provenance"]["GSE189487_IAC_Visium"]["combined_spots"])
    excl_pct = int(round((1.0 - float(np.mean(tor_valid_fracs))) * 100.0))
    fdr_lo, fdr_hi = min(tor_ns_fdrs), max(tor_ns_fdrs)

    axC.set_yticks(range(len(valid_9)))
    axC.set_yticklabels([x[1] for x in valid_9], fontsize=5.55)
    axC.set_ylim(-0.65, len(valid_9) + 0.18)
    axC.set_xlim(-0.14, 0.795)
    axC.set_xticks([-0.1, 0.0, 0.1, 0.2, 0.3])
    axC.set_xlabel("Nested LMM (1|Patient/Slide) β (95% CI, 8 slides / 6 pts)", fontsize=6.6)
    axC.set_title(
        f"Core spatial associations (strict 6-NN nested LMM,\nmacro-block perm. & LOPO; {n_spots_tot:,} spots)",
        fontsize=6.7, fontweight="bold", pad=8, linespacing=1.15,
    )
    axC.text(0.50, -0.22,
             f"*Toroidal whole-slide shift sensitivity (~{excl_pct}% off-tissue excluded; italic = P ≥ 0.05, Tor* FDR = {fdr_lo:.2f}–{fdr_hi:.2f})",
             transform=axC.transAxes, ha="center", va="top", fontsize=4.65, style="italic", color="#555555")
    add_panel_label(axC, "C", x=-0.49, y=1.12)

    # ==========================================================================
    # Panel D: 6-Patient LOPO Stability + Residual Moran's I Bar
    # ==========================================================================
    gsD = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_bot[0, 1], width_ratios=[1.38, 0.78], wspace=0.20)
    axD1 = fig.add_subplot(gsD[0, 0])
    axD2 = fig.add_subplot(gsD[0, 1])

    axD1.axvline(0, color=PALETTE["dark"], lw=0.65, ls="--")
    lopo_all_b = []
    for i, (k, _) in enumerate(valid_9):
        sub_l = lopo[lopo["Test"] == k]
        lopo_all_b.extend(sub_l["LOPO_Nested_beta"].astype(float).tolist())
        other = sub_l[sub_l["Dropped_Patient"] != "P10"]
        p10 = sub_l[sub_l["Dropped_Patient"] == "P10"].iloc[0]
        axD1.plot([sub_l["LOPO_Nested_beta"].min(), sub_l["LOPO_Nested_beta"].max()], [i, i],
                  color=PALETTE["neutral_light"], lw=2.2, zorder=1)
        axD1.scatter(other["LOPO_Nested_beta"], np.full(len(other), i), s=18,
                     color=PALETTE["cold_a"], alpha=0.85, edgecolor="white", lw=0.35, zorder=3)
        axD1.scatter(p10["LOPO_Nested_beta"], i, s=28, marker="D",
                     color=PALETTE["cold_b"], edgecolor=PALETTE["dark"], lw=0.55, zorder=5)

    assert min(lopo_all_b) >= -0.14 and max(lopo_all_b) <= 0.34, \
        f"LOPO dots out of xlim(-0.14, 0.34): [{min(lopo_all_b):.4f}, {max(lopo_all_b):.4f}]"
    axD1.set_yticks(range(len(valid_9)))
    axD1.set_yticklabels([""] * len(valid_9))
    axD1.set_ylim(-0.65, len(valid_9) + 0.18)
    axD1.set_xlim(-0.14, 0.34)
    axD1.set_xticks([-0.1, 0.0, 0.1, 0.2, 0.3])
    axD1.set_xlabel("LOPO nested β\n(6/6 same sign)", fontsize=6.6)
    axD1.set_title("LOPO stability", fontsize=7.1, pad=10)
    leg_d = [
        plt.Line2D([0], [0], marker="D", color=PALETTE["cold_b"], mec=PALETTE["dark"], lw=0, ms=3.8, label="Drop P10 (3 slides)"),
        plt.Line2D([0], [0], marker="o", color=PALETTE["cold_a"], lw=0, ms=3.6, label="Drop other (5)"),
    ]
    axD1.legend(handles=leg_d, loc="lower right", fontsize=4.65, handletextpad=0.22, borderaxespad=0.2,
                frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    add_panel_label(axD1, "D", x=-0.18, y=1.12)

    m_vals = [float(p5c.loc[k, "Median_MoransI_Resid"]) for k, _ in valid_9]
    axD2.barh(range(len(valid_9)), m_vals, height=0.58, color=PALETTE["neutral"], alpha=0.82)
    for i, mv in enumerate(m_vals):
        axD2.text(mv + 0.025, i, f"{mv:.2f}", va="center", ha="left", fontsize=5.0, color=PALETTE["dark"])
    axD2.set_yticks(range(len(valid_9)))
    axD2.set_yticklabels([""] * len(valid_9))
    axD2.set_ylim(-0.65, len(valid_9) + 0.18)
    axD2.set_xlim(0, 0.96)
    axD2.set_xticks([0, 0.4, 0.8])
    axD2.set_xlabel("Resid. Moran's I", fontsize=6.8)
    axD2.set_title("Moran's I", fontsize=7.2, pad=10)

    save_pub_figure(fig, "Figure4_Spatial_Visium_NestedLMM_Perm_LOPO", is_main=True, allow_notch3=False)


if __name__ == "__main__":
    main()
