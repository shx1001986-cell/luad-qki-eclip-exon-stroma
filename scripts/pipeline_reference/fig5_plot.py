#!/usr/bin/env python3
"""
Figure 5: Candidate Therapeutic Vulnerabilities of Dual-Cold LUAD Niches (Dual-Track Translational Framework)
Step 5B v2 refresh (Route I — DepMap NSCLC n=95 / LUAD n=51, pan-essential DTL/MTOR excluded, height <= 175 mm):
  - Panel A: Phase 1 corrected 4-GEO NSCLC ICB (n=89, 28/89 favorable outcomes = 31.5%) & paired DeLong LOCO AUC.
  - Panel B: Track 1 surface ADC & RTK expression (4 modalities) using explicit CPTAC q-value tier badges
             (CPTAC FDR<0.05 / Nom. P<0.05 / NS; NO ambiguous 'Tier 1 RNA+Prot'!), noting 4/6 antigens 0.0-0.2% essential,
             cross-scale rho (CCLE) vs beta (Tissue), FGFR1 n=94 & AXL n=97.
  - Panel C: Unbiased genome-wide DepMap 24Q2 CRISPR volcano (NSCLC n=95, 17,931 tested).
             Selective hits highlighted (ITGAV NSCLC FDR=4.79e-4 & LUAD n=51 FDR=0.0330; CDS2; RAB6A; FERMT2; etc.).
             Pan-essential DTL (100%), MTOR (98.5%), FBL (98.8%), RPAIN (94.4%) rendered as faint gray hollow circles.
  - Panel D: 12 selective CRISPR hits cross-modal bridge (DTL & MTOR removed!), labeling GPX4 (67% common-ess.) &
             PTK2 (51% common-ess.), hatching/border-marking (R) RNA fallback cells, zero -0.00.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches

from plot_style import (
    PALETTE, FIG_WIDTH_IN, MM_TO_IN,
    PH1_DIR, V2_DIR, FIG_ROOT,
    apply_pub_style, load_lockfile, add_panel_label, fmt_p, make_div_norm, save_pub_figure,
)


def main():
    apply_pub_style()
    _ = load_lockfile()

    # Strict height gate: scaled height at 170 mm full width MUST be <= 175.0 mm!
    fig = plt.figure(figsize=(FIG_WIDTH_IN, 173.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[0.96, 1.04], width_ratios=[1.05, 1.15],
        left=0.095, right=0.928, top=0.940, bottom=0.112,
        wspace=0.35, hspace=0.44,
    )

    # ==========================================================================
    # Panel A: 4 Open GEO NSCLC ICB Cohorts (Phase 1 Fixed n=89, 28/89)
    # ==========================================================================
    gsA = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 0], width_ratios=[1.04, 1.10], wspace=0.66)
    axA1 = fig.add_subplot(gsA[0, 0])
    axA2 = fig.add_subplot(gsA[0, 1])

    icb_p1 = pd.read_csv(os.path.join(PH1_DIR, "phase1_icb_4geo_3geo_loco_corrected.csv"))
    icb_main = icb_p1[icb_p1["Analysis_Set"] == "4GEO_Corrected_Main (n=89, 28R)"].copy()
    rates_df = icb_main[icb_main["Row_Type"] == "State3_Rate_Wilson95"].set_index("Scope")
    fish_df = icb_main[icb_main["Row_Type"] == "Pairwise_Fisher_OR"].set_index("Scope")

    cats_a = ["Inflamed_Hot", "Cold_A_Desert", "Cold_B_Excluded"]
    lbls_a = ["Inflamed\nHot", "Cold A\n(Desert)", "Cold B\n(Periv.)"]
    cols_a = [PALETTE["hot"], PALETTE["cold_a"], PALETTE["cold_b"]]
    pcts = [float(rates_df.loc[c, "Rate_Pct"]) for c in cats_a]
    ns = [f"{int(rates_df.loc[c, 'Responders'])}/{int(rates_df.loc[c, 'n'])}" for c in cats_a]
    assert sum(int(rates_df.loc[c, "Responders"]) for c in cats_a) == 28

    x_a1 = np.array([0.0, 1.32, 2.64])
    axA1.bar(x_a1, pcts, width=0.68, color=cols_a, edgecolor="none", alpha=0.90)
    for x0, p, nt in zip(x_a1, pcts, ns):
        axA1.text(x0, p + 1.5, f"{p:.1f}%\n({nt})", ha="center", va="bottom", fontsize=4.9, fontweight="bold", color=PALETTE["dark"])

    or_hd = float(fish_df.loc["Hot_vs_PooledCold", "OR"])
    p_hd = float(fish_df.loc["Hot_vs_PooledCold", "P_value"])
    p_ha = float(fish_df.loc["Hot_vs_ColdA", "P_value"])
    p_hb = float(fish_df.loc["Hot_vs_ColdB", "P_value"])
    p_ab = float(fish_df.loc["ColdA_vs_ColdB", "P_value"])
    mid_cold = 0.5 * (x_a1[1] + x_a1[2])

    axA1.plot([x_a1[1], x_a1[1], x_a1[2], x_a1[2]], [31.5, 33.4, 33.4, 31.5], color=PALETTE["neutral"], lw=0.65)
    axA1.text(mid_cold, 34.2, f"P = {p_ab:.2f} (NS)", ha="center", va="bottom", fontsize=4.4, color="#555E66")
    axA1.plot([x_a1[1] - 0.16, x_a1[2] + 0.16], [42.0, 42.0], color=PALETTE["dark"], lw=0.72)
    axA1.plot([x_a1[0], x_a1[0], mid_cold, mid_cold], [69.0, 72.2, 72.2, 42.0], color=PALETTE["dark"], lw=0.72)
    pooled_r = int(rates_df.loc["Cold_A_Desert", "Responders"] + rates_df.loc["Cold_B_Excluded", "Responders"])
    pooled_n = int(rates_df.loc["Cold_A_Desert", "n"] + rates_df.loc["Cold_B_Excluded", "n"])
    axA1.text(0.5 * (x_a1[0] + mid_cold) + 0.36, 74.0,
              f"Hot vs Pooled Cold ({pooled_r}/{pooled_n}):\nOR = {or_hd:.2f}, P = {fmt_p(p_hd)}\nvs A: P={p_ha:.4f} | vs B: P={p_hb:.4f}",
              ha="center", va="bottom", fontsize=3.95, fontweight="bold", color=PALETTE["dark"], linespacing=1.18)

    axA1.set_xticks(x_a1)
    axA1.set_xticklabels(lbls_a, fontsize=5.2)
    axA1.set_xlim(-0.70, 3.30)
    axA1.set_ylim(0, 95)
    axA1.set_yticks([0, 20, 40, 60, 80])
    axA1.set_ylabel("Favorable outcome\n(Resp / DCB / MPR, %)", fontsize=6.0)
    axA1.set_title("GEO ICB LOCO (n = 89)", fontsize=7.2)
    add_panel_label(axA1, "A", x=-0.38, y=1.08)

    loco_geo = icb_main[icb_main["Row_Type"] == "Pooled_LOCO_AUC"].set_index("Scope")
    m_order = [
        ("M0_1D_Splice_Only", "1D Splice", PALETTE["neutral"]),
        ("Apriori_HotIndex_Clean", "HotIndex\n(a priori)", PALETTE["cold_a"]),
        ("M3_3State_CleanNoNOTCH3", "3-State LOCO\nlogistic", PALETTE["cold_b"]),
        ("M1_CD8_Effector_Only", "CD8 alone", PALETTE["hot"]),
    ]
    axA2.axvline(0.5, color=PALETTE["neutral_light"], lw=0.75, ls="--")
    for i, (mk, mlbl, mc) in enumerate(m_order):
        r = loco_geo.loc[mk]
        auc, lo, hi = float(r["AUC"]), float(r["AUC_Boot95_lo"]), float(r["AUC_Boot95_hi"])
        axA2.errorbar(auc, i, xerr=[[auc - lo], [hi - auc]], fmt="s", color=mc, ms=3.8, elinewidth=0.92, capsize=1.35, zorder=4)
        auc_txt = f"{auc + 1e-9:.3f}"
        axA2.text(hi + 0.015, i, auc_txt, va="center", ha="left", fontsize=5.0, fontweight="bold", color=mc)

    assert f"{float(loco_geo.loc['M1_CD8_Effector_Only','AUC'])+1e-9:.3f}" == "0.773"
    assert f"{float(loco_geo.loc['M3_3State_CleanNoNOTCH3','AUC'])+1e-9:.3f}" == "0.762"
    assert f"{float(loco_geo.loc['Apriori_HotIndex_Clean','AUC'])+1e-9:.3f}" == "0.749"
    assert f"{float(loco_geo.loc['M0_1D_Splice_Only','AUC'])+1e-9:.3f}" == "0.402"

    p_vs_1d = float(loco_geo.loc["M3_3State_CleanNoNOTCH3", "DeLong_P_vs_1DSplice"])
    p_vs_cd8 = float(loco_geo.loc["M3_3State_CleanNoNOTCH3", "DeLong_P_vs_CD8"])
    p1d_str = "< 0.0001" if p_vs_1d < 1e-4 else f"= {p_vs_1d:.4f}"
    axA2.set_yticks(range(len(m_order)))
    axA2.set_yticklabels([x[1] for x in m_order], fontsize=5.05, linespacing=1.08)
    axA2.set_ylim(-1.12, 3.65)
    axA2.set_xlim(0.24, 1.05)
    axA2.set_xticks([0.3, 0.5, 0.7, 0.9])
    axA2.set_xlabel("LOCO ROC AUC (95% CI)", fontsize=6.4)
    axA2.set_title("Paired DeLong benchmark", fontsize=7.2)
    axA2.text(0.98, 0.025, f"3-State LOCO DeLong:" + "\n" + f"vs 1D: P {p1d_str}\nvs CD8: P = {p_vs_cd8:.3f}",
              transform=axA2.transAxes, ha="right", va="bottom", fontsize=4.3, color=PALETTE["dark"],
              bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=PALETTE["neutral_light"], lw=0.5))

    # ==========================================================================
    # Load Unified 24-Target Excel Sheet (Fig5B) & V2 DepMap Audit
    # ==========================================================================
    x1_path = os.path.join(FIG_ROOT, "output", "Source_Data_Fig1_to_Fig5.xlsx")
    u24 = pd.read_excel(x1_path, sheet_name="Fig5B").set_index("Gene")
    u24_d = pd.read_excel(x1_path, sheet_name="Fig5D").set_index("Gene")
    da = pd.read_csv(os.path.join(V2_DIR, "v2_depmap_fig5cd_selective_audit.csv")).set_index("Gene")

    def clean_star(v):
        return "" if (v is None or (isinstance(v, float) and np.isnan(v)) or str(v) == "nan") else str(v).strip()

    def _fv(v):
        return "0.00" if abs(v) < 0.005 else f"{v:+.2f}"

    # ==========================================================================
    # Panel B: Track 1 — Surface Antigen & RTK Expression (Explicit CPTAC q-tier!)
    # ==========================================================================
    axB = fig.add_subplot(gs[0, 1])
    b_genes = ["NECTIN4", "DDR1", "ERBB3", "TACSTD2", "ITGB6", "ERBB2", "CEACAM5", "PDGFRB", "FGFR1", "PDGFRA", "AXL"]
    n_b = len(b_genes)
    mat_b = np.full((n_b, 4), np.nan)
    txt_b, star_b, qtiers = [], [], []

    for i, g in enumerate(b_genes):
        r = u24.loc[g]
        v0, s0 = float(r["CCLE_rho"]), clean_star(r["CCLE_Star_Orig21"])
        v1, s1 = float(r["TCGA_Bulk_beta"]), clean_star(r["TCGA_Bulk_Star_unified24"])
        v2, s2 = float(r["TCGA_ExonLoss_beta"]), clean_star(r["TCGA_ExonLoss_Star_unified24"])
        v3, s3 = float(r["CPTAC_beta"]), clean_star(r["CPTAC_Star_unified24"])
        mat_b[i, :] = [v0, v1, v2, v3]
        star_b.append([s0, s1, s2, s3])
        row_t = [f"{_fv(v0)}{s0}", f"{_fv(v1)}{s1}", f"{_fv(v2)}{s2}", f"{_fv(v3)}{s3}"]
        assert all("-0.00" not in c for c in row_t)
        txt_b.append(row_t)

        # Explicit CPTAC protein evidence tier (NO ambiguous "Tier 1 RNA+Prot"!)
        cp_fdr = float(r["CPTAC_FDR_unified24"])
        cp_p = float(r["CPTAC_P"])
        if cp_fdr < 0.05:
            qtiers.append(("CPTAC FDR<0.05", PALETTE["hot"]))
        elif cp_p < 0.05:
            qtiers.append(("Nom. P<0.05", PALETTE["eclip"]))
        else:
            qtiers.append(("Not sig.", PALETTE["neutral"]))

    imB = axB.imshow(mat_b, cmap="RdBu_r", norm=make_div_norm(-0.60, 0.60), aspect="auto")
    for i in range(n_b):
        for j in range(4):
            val = mat_b[i, j]
            tc = "white" if abs(val) > 0.34 else PALETTE["dark"]
            axB.text(j, i, txt_b[i][j], ha="center", va="center", fontsize=4.85, color=tc,
                     fontweight="bold" if ("*" in star_b[i][j]) else "normal")
        tlbl, tcol = qtiers[i]
        axB.text(3.58, i, tlbl, va="center", ha="left", fontsize=4.35, color=tcol,
                 fontweight="bold" if "FDR<0.05" in tlbl else "normal")

    axB.axhline(6.5, color=PALETTE["dark"], lw=0.95)
    axB.set_xticks(range(4))
    axB.set_xticklabels(["CCLE (ρ)\nLUAD (75)", "TCGA (β)\nBulk (486)", "TCGA (β)\nExon loss", "CPTAC-3 (β)\nProt (109)"], fontsize=5.0, linespacing=1.1)
    axB.set_yticks(range(n_b))
    axB.set_yticklabels(b_genes, fontsize=5.75, fontweight="bold")
    axB.set_xlim(-0.5, 5.15)
    for sp in ["top", "right", "bottom", "left"]:
        axB.spines[sp].set_visible(False)
    axB.tick_params(length=0)
    axB.set_title("Track 1: Surface ADC & RTK (CPTAC-3 q tier; 4/6 antigens 0–0.2% ess.)", fontsize=6.4, pad=6)
    cbarB = fig.colorbar(imB, ax=axB, fraction=0.036, pad=0.02, shrink=0.78)
    cbarB.set_ticks([-0.6, -0.3, 0.0, 0.3, 0.6])
    cbarB.ax.tick_params(labelsize=5.0, length=2)
    cbarB.set_label("ρ (CCLE) / Std. β (Tissue)", fontsize=5.0, labelpad=3)
    add_panel_label(axB, "B", x=-0.20, y=1.06)

    # ==========================================================================
    # Panel C: DepMap 24Q2 Genome-Wide CRISPR Volcano (NSCLC n=95 / LUAD n=51)
    # ==========================================================================
    axC = fig.add_subplot(gs[1, 0])
    gw = pd.read_csv(os.path.join(V2_DIR, "v2_depmap_crispr_genomewide_NSCLC95_LUAD51.csv.gz"), compression="gzip")
    gw = gw.dropna(subset=["NSCLC95_P"]).copy()
    n_tested = len(gw)
    assert n_tested == 17931
    gw["ColdB_Dep"] = -gw["NSCLC95_rho"]
    gw["neglog10P"] = -np.log10(gw["NSCLC95_P"].clip(lower=1e-12))

    sig_cb = (gw["NSCLC95_P"] < 0.005) & (gw["ColdB_Dep"] > 0)
    sig_ca = (gw["NSCLC95_P"] < 0.005) & (gw["ColdB_Dep"] < 0)
    ns_c = ~(sig_cb | sig_ca)

    axC.scatter(gw.loc[ns_c, "ColdB_Dep"], gw.loc[ns_c, "neglog10P"], s=2.9, color=PALETTE["neutral_light"], alpha=0.62, rasterized=True, zorder=1)
    axC.scatter(gw.loc[sig_cb, "ColdB_Dep"], gw.loc[sig_cb, "neglog10P"], s=8.0, color=PALETTE["cold_b"], alpha=0.78, rasterized=True, zorder=2)
    axC.scatter(gw.loc[sig_ca, "ColdB_Dep"], gw.loc[sig_ca, "neglog10P"], s=8.0, color=PALETTE["cold_a"], alpha=0.78, rasterized=True, zorder=2)

    axC.axvline(0, color=PALETTE["neutral"], lw=0.52, ls=":")
    axC.axhline(-np.log10(0.005), color=PALETTE["neutral"], lw=0.52, ls="--", alpha=0.7)
    axC.text(0.66, -np.log10(0.005) - 0.14, "P = 0.005 (visual ref.)", ha="right", va="top", fontsize=4.20,
             color="#555E66", style="italic")

    gw_idx = gw.set_index("Gene")
    # Selective hits (solid filled, dark border) with monotonic non-crossing data-coord labels!
    sel_labels = {
        # Cold B (right, x > 0) — cleanly BELOW header banner & clear of dots!
        "ITGAV": (0.67, 6.95, "right", PALETTE["cold_b"], True),
        "CDS2": (0.67, 5.68, "right", PALETTE["cold_b"], True),
        "FERMT2": (0.67, 4.35, "right", PALETTE["cold_b"], False),
        "FGFR1": (0.67, 3.45, "right", PALETTE["cold_b"], False),
        "ITGB5": (0.67, 2.66, "right", PALETTE["cold_b"], False),
        # Cold A (left, x < 0)
        "RAB6A": (-0.67, 5.72, "left", PALETTE["cold_a"], True),
        "STX4": (-0.67, 3.92, "left", PALETTE["cold_a"], False),
        "SLC2A1": (-0.67, 2.95, "left", PALETTE["cold_a"], False),
        "PIK3CA": (-0.67, 1.48, "left", PALETTE["cold_a"], False),
    }
    for g, (tx, ty, ha, col, is_fdr) in sel_labels.items():
        r = gw_idx.loc[g]
        fdr_n = float(r["NSCLC95_FDR"])
        fdr_l = float(r["LUAD51_FDR"])
        axC.scatter(r["ColdB_Dep"], r["neglog10P"], s=26 if g == "ITGAV" else (21 if is_fdr else 16),
                    marker="D" if g == "ITGAV" else "o", color=col, edgecolor=PALETTE["dark"], lw=0.58, zorder=5)
        if g == "ITGAV":
            lbl = f"ITGAV\nNSCLC q={fdr_n:.1e}\nLUAD q={fdr_l:.4f}"
        elif g in ("CDS2", "RAB6A"):
            lbl = f"{g} (q={fdr_n:.3f})"
        elif g == "PIK3CA":
            lbl = f"PIK3CA (NSCLC P={float(r['NSCLC95_P']):.2f})"
        else:
            lbl = g
        axC.annotate(
            lbl, (r["ColdB_Dep"], r["neglog10P"]),
            xytext=(tx, ty), textcoords="data", ha=ha, va="center",
            fontsize=4.25 if g == "ITGAV" else 4.35,
            fontweight="bold" if (g in ("ITGAV", "CDS2", "RAB6A")) else "normal",
            color=PALETTE["dark"], linespacing=1.08,
            arrowprops=dict(arrowstyle="-", color=PALETTE["neutral"], lw=0.40, shrinkA=1.2, shrinkB=2.4),
            zorder=6,
        )

    # Pan-essential excluded genes: faint gray hollow circles!
    pan_ess = {
        "DTL": (-0.06, 6.28, "right"),
        "RPAIN": (-0.06, 5.20, "right"),
        "FBL": (0.06, 5.38, "left"),
        "MTOR": (0.06, 3.85, "left"),
    }
    for g, (tx, ty, ha) in pan_ess.items():
        r = gw_idx.loc[g]
        ep = float(r["All_DepMap_Ess_Pct"])
        axC.scatter(r["ColdB_Dep"], r["neglog10P"], s=18, facecolors="white",
                    edgecolors=PALETTE["neutral"], lw=0.95, zorder=4)
        axC.annotate(
            f"{g} ({ep:.0f}%)", (r["ColdB_Dep"], r["neglog10P"]),
            xytext=(tx, ty), textcoords="data", ha=ha, va="center",
            fontsize=3.95, color="#717A82", style="italic",
            arrowprops=dict(arrowstyle="-", color=PALETTE["neutral_light"], lw=0.38, shrinkA=1.0, shrinkB=2.2),
            zorder=5,
        )

    # Pure blank corner notes: LUAD PIK3CA + ADC antigen essentiality floor box
    p_pik_l = float(gw_idx.loc["PIK3CA", "LUAD51_P"])
    axC.text(0.025, 0.965, f"Cold A essential\n(RBM47hi; LUAD n=51\nPIK3CA P = {p_pik_l:.4f})",
             transform=axC.transAxes, ha="left", va="top", fontsize=4.4, fontweight="bold",
             color=PALETTE["cold_a"], linespacing=1.15)
    it_hi = float(da.loc["ITGAV", "NSCLC95_Ess_QKIhi_Pct"])
    it_lo = float(da.loc["ITGAV", "NSCLC95_Ess_RBM47hi_Pct"])
    axC.text(0.975, 0.965, f"Cold B essential\n(QKIhi; ITGAV {it_hi:.1f}% vs {it_lo:.1f}%)",
             transform=axC.transAxes, ha="right", va="top", fontsize=4.4, fontweight="bold",
             color=PALETTE["cold_b"], linespacing=1.15)
    axC.text(
        0.50, 0.022,
        "Hollow gray circles = pan-essential excluded (94–100% DepMap ess.)\n"
        "ADC antigens: DDR1 0.0%, ITGB6 0.1%, TACSTD2 0.1%, NECTIN4 0.2% (ERBB3 9.4%, ERBB2 13.8%)",
        transform=axC.transAxes, ha="center", va="bottom", fontsize=3.9, color="#4F5860", linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.14", fc="#F5F7F9", ec=PALETTE["neutral_light"], lw=0.45),
    )

    axC.set_xlim(-0.69, 0.69)
    axC.set_ylim(-1.65, 9.15)
    axC.set_yticks([0, 2, 4, 6, 8])
    axC.set_xlabel("Cold B genetic dependency (−ρ, DepMap 24Q2 NSCLC n = 95)", fontsize=6.25)
    axC.set_ylabel("−log10(P)")
    axC.set_title(f"Track 2: CRISPR vulnerabilities ({n_tested:,} / 18,443 genes)", fontsize=6.8)
    add_panel_label(axC, "C", x=-0.18, y=1.06)

    # ==========================================================================
    # Panel D: 12 Selective CRISPR Hits Cross-Modal Bridge (DTL & MTOR Removed!)
    # ==========================================================================
    axD = fig.add_subplot(gs[1, 1])
    d_genes = ["FERMT2", "FGFR1", "ITGAV", "ITGB5", "CDS2", "PTK2", "GPX4", "STX4", "NKX2-1", "RAB6A", "SLC2A1", "PIK3CA"]
    assert "DTL" not in d_genes and "MTOR" not in d_genes
    col_lbls_d = ["TCGA\nHist12g\n(486)", "TCGA\nHist12g+Str\n(486)", "GSE81089\n(108)", "CPTAC-3\nProt\n(109)"]

    mat_d = np.full((len(d_genes), 4), np.nan)
    txt_d, star_d, is_rna_fb = [], [], []
    for i, g in enumerate(d_genes):
        r = u24_d.loc[g]
        v0, s0 = float(r["TCGA_MultiExon_Base_beta"]), clean_star(r["TCGA_MultiExon_Base_Star_unified24"])
        v1, s1 = float(r["TCGA_MultiExon_StrShare_beta"]), clean_star(r["TCGA_MultiExon_StrShare_Star_unified24"])
        v2, s2 = float(r["GSE81089_beta"]), clean_star(r["GSE81089_Star_unified24"])
        v3, s3 = float(r["CPTAC_beta"]), clean_star(r["CPTAC_Star_unified24"])
        rfb = "RNA_fallback" in str(r["CPTAC_Modality"])
        fb = " (R)" if rfb else ""
        mat_d[i, :] = [v0, v1, v2, v3]
        star_d.append([s0, s1, s2, s3])
        is_rna_fb.append(rfb)
        row_t = [f"{_fv(v0)}{s0}", f"{_fv(v1)}{s1}", f"{_fv(v2)}{s2}", f"{_fv(v3)}{s3}{fb}"]
        assert all("-0.00" not in c for c in row_t)
        txt_d.append(row_t)

    # Verify FGFR1 CPTAC-3 cell matches identically between 5B & 5D!
    assert txt_d[d_genes.index("FGFR1")][3] == txt_b[b_genes.index("FGFR1")][3]

    imD = axD.imshow(mat_d, cmap="RdBu_r", norm=make_div_norm(-0.60, 0.60), aspect="auto")
    for i in range(len(d_genes)):
        for j in range(4):
            val = mat_d[i, j]
            tc = "white" if abs(val) > 0.34 else PALETTE["dark"]
            axD.text(j, i, txt_d[i][j], ha="center", va="center", fontsize=4.85, color=tc,
                     fontweight="bold" if ("*" in star_d[i][j]) else "normal")
        if is_rna_fb[i]:
            rect = mpatches.Rectangle((3 - 0.48, i - 0.46), 0.96, 0.92, fill=False,
                                      edgecolor=PALETTE["dark"], lw=0.85, ls="--", hatch="///", zorder=5)
            axD.add_patch(rect)

    axD.axhline(6.5, color=PALETTE["dark"], lw=0.95)
    axD.text(3.60, 3.0, "Cold B\nselective\n(7)", va="center", ha="left", fontsize=4.85, fontweight="bold", color=PALETTE["cold_b"])
    axD.text(3.60, 9.0, "Cold A\nselective\n(5)", va="center", ha="left", fontsize=4.85, fontweight="bold", color=PALETTE["cold_a"])

    y_lbls_d = []
    for g in d_genes:
        if g == "GPX4":
            y_lbls_d.append("GPX4 (67% ess.)")
        elif g == "PTK2":
            y_lbls_d.append("PTK2 (51% ess.)")
        else:
            y_lbls_d.append(g)

    axD.set_xticks(range(4))
    axD.set_xticklabels(col_lbls_d, fontsize=5.0, linespacing=1.1)
    axD.set_yticks(range(len(d_genes)))
    axD.set_yticklabels(y_lbls_d, fontsize=5.25, fontweight="bold")
    axD.set_xlim(-0.5, 4.55)
    for sp in ["top", "right", "bottom", "left"]:
        axD.spines[sp].set_visible(False)
    axD.tick_params(length=0)
    axD.set_title("Human LUAD bridge (12 selective hits; DTL/MTOR excl.)", fontsize=6.4, pad=6)
    cbarD = fig.colorbar(imD, ax=axD, fraction=0.036, pad=0.02, shrink=0.78)
    cbarD.set_ticks([-0.6, -0.3, 0.0, 0.3, 0.6])
    cbarD.ax.tick_params(labelsize=5.0, length=2)
    cbarD.set_label("Std. β (Cold B + / Cold A −)", fontsize=5.0, labelpad=3)
    add_panel_label(axD, "D", x=-0.26, y=1.06)

    n_fgfr1 = int(u24.loc["FGFR1", "CPTAC_Model_n"])
    n_axl = int(u24.loc["AXL", "CPTAC_Model_n"])
    fig.text(
        0.50, 0.012,
        f"*** FDR<0.001, ** FDR<0.01, * FDR<0.05, † nom. P<0.05 (FDR≥0.05); Colorbar clipped at ±0.6; CPTAC n=109 (FGFR1 n={n_fgfr1}, AXL n={n_axl});\n"
        "CPTAC FDR unified across 24 targets; CCLE FDR across 21 pre-screened targets; DTL/MTOR excluded (pan-essential, TMT absent)",
        ha="center", va="bottom", fontsize=4.55, color=PALETTE["dark"], linespacing=1.22,
        bbox=dict(boxstyle="round,pad=0.18", fc="#F7F8FA", ec=PALETTE["neutral_light"], lw=0.45),
    )

    save_pub_figure(fig, "Figure5_Candidate_Therapeutic_Vulnerabilities", is_main=True, allow_notch3=False, max_height_170mm=175.0)


if __name__ == "__main__":
    main()
