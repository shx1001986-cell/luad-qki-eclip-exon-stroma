#!/usr/bin/env python3
"""
Supplementary Figures S1–S5 (Genome Medicine 180 mm width, PDF / editable SVG / 600-DPI PNG / 300-DPI JPG)
Step 3 final alignment strictly bound to final_freeze/step1_data_alignment/ & frozen_manuscript_numbers.json:
  Supp Fig S1: Full 7-gene pericyte UMI audit + NNLS TME compartments (TCGA) + M4 ultra-strict sensitivity with 95% CIs
  Supp Fig S2: 4 eliminated Visium endpoints (clean Tor* P) + P10 sign flip + 8-slide clean NoNOTCH3 heatmap
  Supp Fig S3: Brain metastasis exploration (GSE131907 21-donor boxplot/dots MWU + GSE186344 + GSE179572 clean NoNOTCH3 LMM)
  Supp Fig S4: SU2C-MARK sensitivity (BOR Fisher brackets + paired DeLong + true KM medians, Number-at-Risk table, PH & RMST)
  Supp Fig S5: PRISM 24Q2 drug screen (clean TPA/PEA labels, color-matched Parthenolide, directional callouts) + 12-cohort provenance with 6-color legend
"""

import os
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from lifelines import KaplanMeierFitter

from plot_style import (
    PALETTE, FIG_WIDTH_IN, MM_TO_IN,
    E_ARCH, RES_DIR, P5_DIR, S1_DIR, P0_DIR, PH1_DIR, P4_DIR, FIG_ROOT,
    apply_pub_style, load_lockfile, add_panel_label, fmt_p, make_div_norm, save_pub_figure,
)

warnings.filterwarnings("ignore")


# ==============================================================================
# Supp Fig S1: NOTCH3 Audit + TCGA NNLS Deconvolution + M4 Ultra-Strict (95% CIs)
# ==============================================================================
def make_supp_s1():
    fig = plt.figure(figsize=(FIG_WIDTH_IN, 184.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[1.0, 1.12], width_ratios=[1.06, 1.04],
        left=0.205, right=0.960, top=0.895, bottom=0.072,
        wspace=0.50, hspace=0.56,
    )

    # S1A: Full 7 pericyte markers UMI breakdown in GSE131907 tLung (X-axis strictly locked to [0, 100])
    axA = fig.add_subplot(gs[0, 0])
    umi = pd.read_csv(os.path.join(P5_DIR, "patch5a_gse131907_pericyte_marker_umi_specificity.csv"))
    umi = umi[umi["Scope"] == "tLung_Primary_LUAD"].sort_values("Fold_Peri_vs_Epi", ascending=True).reset_index(drop=True)
    y = np.arange(len(umi))
    cats = [
        ("UMI_Pct_Pericyte", "Pericyte", PALETTE["mural"]),
        ("UMI_Pct_Fibro_NonPeri", "Fibro (non-peri)", "#B884A3"),
        ("UMI_Pct_Endothelial", "Endothelial", PALETTE["eclip"]),
        ("UMI_Pct_Epithelial", "Epithelial", PALETTE["cold_a"]),
        ("UMI_Pct_Myeloid", "Myeloid", PALETTE["cold_b"]),
    ]
    for i, r in umi.iterrows():
        left = 0.0
        for col, _, c_hex in cats:
            v = float(r[col])
            axA.barh(i, v, left=left, height=0.65, color=c_hex, edgecolor="white", lw=0.3)
            left += v
        axA.barh(i, max(0, 100 - left), left=left, height=0.65, color=PALETTE["neutral_light"], edgecolor="white", lw=0.3)
        axA.text(103.0, i, f"{r['Fold_Peri_vs_Epi']:.0f}×", va="center", ha="left", fontsize=5.4,
                 fontweight="bold", color=PALETTE["cold_b"] if r["Gene"] == "NOTCH3" else PALETTE["dark"], clip_on=False)
    axA.text(103.0, len(umi) - 0.25, "Peri/Epi\n(mean UMI)", fontsize=4.85, fontweight="bold",
             color=PALETTE["dark"], va="bottom", clip_on=False, linespacing=1.05)
    axA.set_yticks(y)
    axA.set_yticklabels(umi["Gene"], fontsize=6.4, fontweight="bold")
    axA.set_xlim(0, 100)
    axA.set_xticks([0, 25, 50, 75, 100])
    axA.set_xlabel("Share of tLung UMI (%)")
    axA.set_title("7 mural markers UMI audit (n=45 pericytes)", pad=29, fontsize=7.0)
    axA.text(0.50, -0.22, "Note: PDGFRB is 82.1% non-pericyte fib., 9.2% pericyte", transform=axA.transAxes,
             ha="center", va="top", fontsize=4.55, style="italic", color="#555E66")
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c_hex) for _, _, c_hex in cats] + [plt.Rectangle((0, 0), 1, 1, fc=PALETTE["neutral_light"])]
    leg_lbls = [x[1] for x in cats] + ["Lymphoid / Other"]
    axA.legend(handles, leg_lbls, loc="upper center", bbox_to_anchor=(0.48, 1.145), ncol=3,
               columnspacing=0.55, fontsize=4.9, handlelength=0.8, handletextpad=0.25)
    add_panel_label(axA, "A", x=-0.28, y=1.18)

    # S1B: TCGA NNLS TME compartments (short crisp title + opaque white legend background!)
    axB = fig.add_subplot(gs[0, 1])
    nn = pd.read_csv(os.path.join(RES_DIR, "verify1_tcga_nnls_deconvolution.csv"))
    nn_c = nn[nn["Outcome"].str.startswith("NNLS_")].copy()
    comps = ["NNLS_Pericyte", "NNLS_CAF_Fibro", "NNLS_Endothelial", "NNLS_Myeloid", "NNLS_T_NK", "NNLS_B_Plasma"]
    clbls = ["Pericyte", "CAF / Fibro", "Endothelial", "Myeloid", "T / NK", "B / Plasma"]
    comps = list(reversed(comps))
    clbls = list(reversed(clbls))
    axB.axvline(0, color=PALETTE["dark"], lw=0.6, ls="--", zorder=1)
    for i, c in enumerate(comps):
        r1 = nn_c[(nn_c["Predictor"] == "QKI_minus_RBM47") & (nn_c["Outcome"] == c)].iloc[0]
        r2 = nn_c[(nn_c["Predictor"] == "Exon_v8_10") & (nn_c["Outcome"] == c)].iloc[0]
        axB.errorbar(r1["beta"], i + 0.14, xerr=[[r1["beta"] - r1["ci_lo"]], [r1["ci_hi"] - r1["beta"]]],
                     fmt="s", color=PALETTE["cold_b"], ms=3.7, elinewidth=0.9, capsize=1.4, zorder=4)
        b2, lo2, hi2 = -r2["beta"], -r2["ci_hi"], -r2["ci_lo"]
        axB.errorbar(b2, i - 0.14, xerr=[[b2 - lo2], [hi2 - b2]],
                     fmt="o", color=PALETTE["cold_a"], ms=3.5, elinewidth=0.9, capsize=1.4, zorder=4)
    axB.set_yticks(range(len(comps)))
    axB.set_yticklabels(clbls, fontsize=6.3)
    axB.set_ylim(-0.65, len(comps) + 0.85)
    axB.set_xlim(-0.24, 0.54)
    axB.set_xticks([-0.2, 0.0, 0.2, 0.4])
    axB.set_xlabel("Standardized β (DNA Abs+TP53+Stage, n=486)", fontsize=6.9)
    axB.set_title("NNLS TME compartments (TCGA)", pad=10)
    leg_b = axB.legend(
        [plt.Line2D([0], [0], marker="s", color=PALETTE["cold_b"], ms=3.8),
         plt.Line2D([0], [0], marker="o", color=PALETTE["cold_a"], ms=3.8)],
        ["Bulk QKI–RBM47", "CD44 v8-10 loss"],
        loc="upper left", ncol=2, fontsize=4.95, columnspacing=0.55, handletextpad=0.28,
        frameon=True, facecolor="white", framealpha=0.96, edgecolor="none",
    )
    leg_b.set_zorder(10)
    add_panel_label(axB, "B", x=-0.28, y=1.08)

    # S1C: Matched-cohort n=187 M1 vs M4 (ALL 11 outcomes, Rebuilt_eCLIP6g & Rebuilt_30g from SuppFigS1C_n187_M1_M4!)
    gsC = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, :], width_ratios=[1.0, 1.0], wspace=0.14)
    axC1 = fig.add_subplot(gsC[0, 0])
    axC2 = fig.add_subplot(gsC[0, 1], sharey=axC1)

    x2_path = os.path.join(FIG_ROOT, "output", "Source_Data_SuppFigS1_to_S5.xlsx")
    s1c_tbl = pd.read_excel(x2_path, sheet_name="SuppFigS1C_n187_M1_M4")

    pub_s1c = {
        "DDR1": "DDR1 (epithelial)",
        "PDGFRB": "PDGFRB",
        "RGS5": "RGS5",
        "Pericyte_Strict": "Perivascular strict (5g)",
        "Pericyte_NoNOTCH3": "Perivascular mural (3g)",
        "C1Q_Perivasc_TAM": "C1Q+ perivasc. TAM",
        "SPP1_TAM": "SPP1+ TAM",
        "MMP11_CAF": "MMP11+ CAF",
        "CD8_T": "CD8+ T effector",
        "T_Exhaustion": "T-cell exhaustion",
        "TLS_Bcell": "TLS / B cell",
    }
    # Sort 11 outcomes by Rebuilt_eCLIP6g M4 beta ascending
    e6_m4_ord = s1c_tbl[(s1c_tbl["Predictor"] == "Rebuilt_eCLIP6g") & (s1c_tbl["Model"] == "M4_Both_5Hist_n187")].sort_values("beta", ascending=True)
    ord_11 = e6_m4_ord["Outcome"].tolist()
    assert len(ord_11) == 11
    y = np.arange(len(ord_11))
    h = 0.35
    err_kw = dict(ecolor="#32383E", elinewidth=0.68, capsize=1.2, capthick=0.6, zorder=5)

    for ax_sub, pred, stitle in [(axC1, "Rebuilt_eCLIP6g", "Rebuilt_eCLIP6g (direct)"), (axC2, "Rebuilt_30g", "Rebuilt_30g (full)")]:
        m1_s = s1c_tbl[(s1c_tbl["Predictor"] == pred) & (s1c_tbl["Model"] == "M1_Base_n187")].set_index("Outcome")
        m4_s = s1c_tbl[(s1c_tbl["Predictor"] == pred) & (s1c_tbl["Model"] == "M4_Both_5Hist_n187")].set_index("Outcome")
        ax_sub.axvline(0, color=PALETTE["dark"], lw=0.6, ls="--", zorder=1)
        b1 = np.array([float(m1_s.loc[k, "beta"]) for k in ord_11])
        lo1 = np.array([float(m1_s.loc[k, "ci_lo"]) for k in ord_11])
        hi1 = np.array([float(m1_s.loc[k, "ci_hi"]) for k in ord_11])
        b4 = np.array([float(m4_s.loc[k, "beta"]) for k in ord_11])
        lo4 = np.array([float(m4_s.loc[k, "ci_lo"]) for k in ord_11])
        hi4 = np.array([float(m4_s.loc[k, "ci_hi"]) for k in ord_11])
        ax_sub.barh(y + h / 2, b1, height=h, color=PALETTE["neutral_light"], edgecolor=PALETTE["neutral"], lw=0.55,
                    xerr=np.vstack([b1 - lo1, hi1 - b1]), error_kw=err_kw, zorder=3)
        cols_m4 = [PALETTE["cold_b"] if v > 0 else PALETTE["cold_a"] for v in b4]
        ax_sub.barh(y - h / 2, b4, height=h, color=cols_m4, alpha=0.90,
                    xerr=np.vstack([b4 - lo4, hi4 - b4]), error_kw=err_kw, zorder=3)
        for i, k in enumerate(ord_11):
            fdr4 = float(m4_s.loc[k, "BH_FDR"])
            x_t = (hi4[i] + 0.02) if b4[i] >= 0 else (lo4[i] - 0.02)
            ha = "left" if b4[i] >= 0 else "right"
            ax_sub.text(x_t, i - h / 2, f"q={fmt_p(fdr4)}", va="center", ha=ha, fontsize=4.2,
                        color=PALETTE["neutral"] if fdr4 >= 0.05 else PALETTE["dark"])
        ax_sub.set_xlim(-0.74, 0.80)
        ax_sub.set_xticks([-0.6, -0.3, 0.0, 0.3, 0.6])
        ax_sub.set_title(stitle, fontsize=6.8, pad=4)
        ax_sub.set_xlabel("Std. β (95% CI)", fontsize=6.4)

    axC1.set_yticks(y)
    axC1.set_yticklabels([pub_s1c[k] for k in ord_11], fontsize=5.8)
    plt.setp(axC2.get_yticklabels(), visible=False)
    axC2.tick_params(axis="y", length=0)
    leg_s1c = [
        plt.Rectangle((0, 0), 1, 1, fc=PALETTE["neutral_light"], ec=PALETTE["neutral"], lw=0.6, label="M1 Base (n=187)"),
        plt.Rectangle((0, 0), 1, 1, fc=PALETTE["cold_b"], ec="none", label="M4 + (n=187)"),
        plt.Rectangle((0, 0), 1, 1, fc=PALETTE["cold_a"], ec="none", label="M4 − (n=187)"),
    ]
    axC2.legend(handles=leg_s1c, loc="lower right", fontsize=4.65,
                frameon=True, facecolor="white", framealpha=0.95, edgecolor="none")
    fig.text(0.58, 0.456, "Matched-cohort M4 sensitivity (+StromalShare + 5-pattern histology, n = 187)",
             ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=PALETTE["dark"])
    fig.text(0.58, 0.012, "Source Data sheet: SuppFigS1C_n187_M1_M4 (11 outcomes × M1–M4 × 3 predictors)",
             ha="center", va="bottom", fontsize=4.8, style="italic", color="#555E66")
    add_panel_label(axC1, "C", x=-0.38, y=1.10)

    save_pub_figure(fig, "SuppFigS1_NOTCH3_NNLS_Histology_Sensitivity", is_main=False, allow_notch3=True, pad_inches=0.15, also_jpg=True)


# ==============================================================================
# Supp Fig S2: 4 Eliminated Visium Endpoints (Clean Tor* P) + Clean NoNOTCH3 Heatmap
# ==============================================================================
def make_supp_s2():
    fig = plt.figure(figsize=(FIG_WIDTH_IN, 180.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[0.90, 1.24], width_ratios=[1.08, 0.98],
        left=0.295, right=0.932, top=0.905, bottom=0.080,
        wspace=0.35, hspace=0.45,
    )

    s2a = pd.read_csv(os.path.join(PH1_DIR, "phase1_visium_6nn_nested_perm_lopo.csv")).set_index("Test")
    lopo = pd.read_csv(os.path.join(PH1_DIR, "phase1_visium_6nn_lopo_6fold_details.csv"))

    # Mandatory assertions verifying strict 6-NN 5,000x cleaned values
    assert abs(float(s2a.loc["Prop1_Desert_vs_NB1_Exh", "Tor_Perm_P_Clean"]) - 0.2832) < 0.002
    assert abs(float(s2a.loc["Prop1_Desert_vs_NB1_TLS", "Tor_Perm_P_Clean"]) - 0.1477) < 0.002
    assert abs(float(s2a.loc["Prop2_QKI_vs_NB1_CAF", "Tor_Perm_P_Clean"]) - 0.4841) < 0.002
    assert abs(float(s2a.loc["Niche_Pericyte_NoNOTCH3_vs_C1Q_TAM", "Tor_Perm_P_Clean"]) - 0.0579) < 0.002

    elim_specs = [
        ("Prop1_Desert_vs_NB1_Exh",
         f"Desert vs NB1 T Exhaustion\n(BlkP={s2a.loc['Prop1_Desert_vs_NB1_Exh','Empirical_BlockPerm_P']:.3f}, "
         f"Tor*P={s2a.loc['Prop1_Desert_vs_NB1_Exh','Tor_Perm_P_Clean']:.3f})"),
        ("Prop1_Desert_vs_NB1_TLS",
         f"Desert vs NB1 TLS/B-cell\n(BlkP={s2a.loc['Prop1_Desert_vs_NB1_TLS','Empirical_BlockPerm_P']:.3f}, "
         f"Tor*P={s2a.loc['Prop1_Desert_vs_NB1_TLS','Tor_Perm_P_Clean']:.3f})"),
        ("Prop2_QKI_vs_NB1_CAF",
         f"Tumor QKI–RBM47 vs NB1 CAF\n(BlkP={s2a.loc['Prop2_QKI_vs_NB1_CAF','Empirical_BlockPerm_P']:.3f}, "
         f"Tor*P={s2a.loc['Prop2_QKI_vs_NB1_CAF','Tor_Perm_P_Clean']:.3f}, P={s2a.loc['Prop2_QKI_vs_NB1_CAF','Full_Nested_P']:.3f})"),
        ("Niche_Pericyte_NoNOTCH3_vs_C1Q_TAM",
         f"Perivasc. mural ↔ C1Q+ TAM\n(Tor*P={s2a.loc['Niche_Pericyte_NoNOTCH3_vs_C1Q_TAM','Tor_Perm_P_Clean']:.3f}; P10 SIGN FLIP!)"),
    ]
    elim_specs = list(reversed(elim_specs))

    # S2A: Full Nested vs Drop-P10 for the 4 eliminated endpoints
    axA = fig.add_subplot(gs[0, 0])
    axA.axvline(0, color=PALETTE["dark"], lw=0.65, ls="--")
    for i, (k, lbl) in enumerate(elim_specs):
        r = s2a.loc[k]
        axA.errorbar(r["Full_Nested_beta"], i + 0.15,
                     xerr=[[r["Full_Nested_beta"] - r["Full_Nested_CI_lo"]], [r["Full_Nested_CI_hi"] - r["Full_Nested_beta"]]],
                     fmt="s", color=PALETTE["neutral"], ms=4.0, elinewidth=0.95, capsize=1.5)
        axA.errorbar(r["DropP10_Nested_beta"], i - 0.15,
                     xerr=[[r["DropP10_Nested_beta"] - r["DropP10_CI_lo"]], [r["DropP10_CI_hi"] - r["DropP10_Nested_beta"]]],
                     fmt="D", color=PALETTE["cold_b"], ms=4.0, elinewidth=0.95, capsize=1.5)
    axA.set_yticks(range(len(elim_specs)))
    axA.set_yticklabels([x[1] for x in elim_specs], fontsize=5.55)
    axA.set_ylim(-0.60, len(elim_specs) - 0.35)
    axA.set_xlim(-0.060, 0.058)
    axA.set_xticks([-0.05, -0.025, 0.0, 0.025, 0.05])
    axA.set_xlabel("Nested LMM β (95% CI)")
    axA.set_title("4 eliminated spatial endpoints", fontsize=7.3, pad=22)
    axA.legend(
        [plt.Line2D([0], [0], marker="s", color=PALETTE["neutral"], ms=3.8),
         plt.Line2D([0], [0], marker="D", color=PALETTE["cold_b"], ms=3.8)],
        ["All 8 slides (6 pts)", "Drop P10 (5 slides / 5 pts)"],
        loc="upper center", bbox_to_anchor=(0.48, 1.125), ncol=2, fontsize=4.95, columnspacing=0.6, handletextpad=0.28,
    )
    add_panel_label(axA, "A", x=-0.54, y=1.18)

    # S2B: Per-patient LOPO trajectory specifically highlighting P10 sign flip + full-cohort +0.035 baseline
    axB = fig.add_subplot(gs[0, 1])
    sub_flip = lopo[lopo["Test"] == "Niche_Pericyte_NoNOTCH3_vs_C1Q_TAM"].reset_index(drop=True)
    full_b_flip = float(s2a.loc["Niche_Pericyte_NoNOTCH3_vs_C1Q_TAM", "Full_Nested_beta"])
    x = np.arange(len(sub_flip))
    cols_f = [PALETTE["cold_b"] if pt == "P10" else PALETTE["cold_a"] for pt in sub_flip["Dropped_Patient"]]
    axB.axhline(0, color=PALETTE["dark"], lw=0.65, ls="--")
    axB.axhline(full_b_flip, color="#6C757D", lw=0.75, ls=":", zorder=2)
    axB.text(-0.42, full_b_flip + 0.003, f"Full {full_b_flip:+.3f}", ha="left", va="bottom",
             fontsize=4.75, color="#555E66", style="italic")
    axB.bar(x, sub_flip["LOPO_Nested_beta"], width=0.58, color=cols_f, alpha=0.88)
    for i, r in sub_flip.iterrows():
        y_t = r["LOPO_Nested_beta"] + (0.004 if r["LOPO_Nested_beta"] >= 0 else -0.0045)
        va = "bottom" if r["LOPO_Nested_beta"] >= 0 else "top"
        axB.text(i, y_t, f"{r['LOPO_Nested_beta']:+.3f}", ha="center", va=va, fontsize=5.3, fontweight="bold")
    axB.set_xticks(x)
    axB.set_xticklabels([f"−{p}" for p in sub_flip["Dropped_Patient"]], fontsize=6.0)
    axB.set_ylim(-0.034, 0.114)
    axB.set_ylabel("LOPO Nested LMM β")
    axB.set_title("P10-driven flip: Perivasc. mural vs C1Q+ TAM", fontsize=7.2, pad=12)
    add_panel_label(axB, "B", x=-0.24, y=1.10)

    # S2C: CRITICAL CLEAN REPLACEMENT — 8-slide strict 6-NN heatmap from phase1_s2c_6nn_clean_nonotch3.csv!
    axC = fig.add_subplot(gs[1, :])
    ps = pd.read_csv(os.path.join(PH1_DIR, "phase1_s2c_6nn_clean_nonotch3.csv"))
    assert (ps["Contains_NOTCH3"] == False).all(), "CRITICAL: NOTCH3 found in S2C clean table!"

    # Keep the 16 canonical rows using Pericyte_NoNOTCH3 (neutral 'vs' labels)
    row_order_s2c = [
        ("Core_QKI_RBM47_vs_DDR1", "Tumor QKI–RBM47 vs DDR1"),
        ("Niche_CAF_vs_C1Q_TAM", "Niche: MMP11+ CAF vs C1Q+ TAM"),
        ("Niche_CAF_vs_Pericyte_NoNOTCH3", "Niche: MMP11+ CAF vs Perivasc. mural"),
        ("Niche_CAF_vs_SPP1_TAM", "Niche: MMP11+ CAF vs SPP1+ TAM"),
        ("Niche_Pericyte_NoNOTCH3_vs_C1Q_TAM", "Niche: Perivasc. mural vs C1Q+ TAM"),
        ("Niche_Pericyte_NoNOTCH3_vs_SPP1_TAM", "Niche: Perivasc. mural vs SPP1+ TAM"),
        ("Prop1_DDR1_vs_NB1_CD8", "Tumor DDR1 vs NB1 CD8+ T"),
        ("Prop1_Desert_vs_NB1_CD8", "Tumor RBM47/DDR1 vs NB1 CD8+ T"),
        ("Prop1_Desert_vs_NB1_Exh", "Tumor RBM47/DDR1 vs NB1 T Exhaustion"),
        ("Prop1_Desert_vs_NB1_TLS", "Tumor RBM47/DDR1 vs NB1 TLS / B cell"),
        ("Prop2_QKI_vs_NB1_C1Q_TAM", "Tumor QKI–RBM47 vs NB1 C1Q+ TAM"),
        ("Prop2_QKI_vs_NB1_CAF", "Tumor QKI–RBM47 vs NB1 MMP11+ CAF"),
        ("Prop2_QKI_vs_NB1_CD8", "Tumor QKI–RBM47 vs NB1 CD8+ T"),
        ("Prop2_QKI_vs_NB1_Exh", "Tumor QKI–RBM47 vs NB1 T Exhaustion"),
        ("Prop2_QKI_vs_NB1_Pericyte_NoNOTCH3", "Tumor QKI–RBM47 vs NB1 Perivasc. mural"),
        ("Prop2_QKI_vs_NB1_SPP1_TAM", "Tumor QKI–RBM47 vs NB1 SPP1+ TAM"),
    ]
    piv = ps.pivot(index="Test", columns="Slide_ID", values="rho_adjEpi")
    slide_ord = ["P10_T1", "P10_T2", "P10_T4", "P16_T1", "P24_T1", "P25_T1", "GSE189487_TD1_IAC", "GSE189487_TD2_IAC"]
    piv = piv.loc[[k for k, _ in row_order_s2c], slide_ord]
    mean_caf_peri = float(piv.loc["Niche_CAF_vs_Pericyte_NoNOTCH3"].mean())
    assert abs(mean_caf_peri - 0.2518) < 0.002, f"S2C CAF vs Pericyte_NoNOTCH3 mean unexpected: {mean_caf_peri}"

    im = axC.imshow(piv.values, cmap="RdBu_r", norm=make_div_norm(-0.45, 0.45), aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            if np.isfinite(v):
                tc = "white" if abs(v) > 0.24 else PALETTE["dark"]
                cell_txt = "0.00" if abs(v) < 0.005 else f"{v:+.2f}"
                assert cell_txt != "-0.00"
                axC.text(j, i, cell_txt, ha="center", va="center", fontsize=5.0, color=tc)

    # Top grouping bracket highlighting Patient P10's 3 nested slides (cols 0, 1, 2)
    axC.plot([-0.42, -0.42, 2.42, 2.42], [-0.70, -0.96, -0.96, -0.70], color=PALETTE["cold_b"], lw=0.85, clip_on=False)
    axC.text(1.0, -1.08, "Patient P10 (3 slides)", ha="center", va="bottom", fontsize=4.9,
             fontweight="bold", color=PALETTE["cold_b"], clip_on=False)
    axC.axvline(2.5, color=PALETTE["dark"], lw=0.75, ls=":", alpha=0.75)

    axC.set_xticks(range(len(slide_ord)))
    axC.set_xticklabels([s.replace("GSE189487_", "") for s in slide_ord], fontsize=5.9, rotation=16, ha="right")
    axC.set_yticks(range(len(row_order_s2c)))
    axC.set_yticklabels([lbl for _, lbl in row_order_s2c], fontsize=5.55)
    axC.set_title(
        "Per-slide Epithelial-adjusted Spearman ρ across all 8 Visium slides (strict 6-NN)\n"
        "Perivasc. mural = PDGFRB+MCAM+CSPG4 (NOTCH3 excluded)",
        fontsize=6.9, fontweight="bold", pad=16, linespacing=1.18,
    )
    cbar = fig.colorbar(im, ax=axC, fraction=0.024, pad=0.02)
    cbar.set_ticks([-0.4, -0.2, 0.0, 0.2, 0.4])
    cbar.ax.tick_params(labelsize=5.4)
    cbar.set_label("Within-slide Epi-adj ρ", fontsize=5.9)
    add_panel_label(axC, "C", x=-0.34, y=1.07)

    save_pub_figure(fig, "SuppFigS2_Spatial_Eliminated_And_PerSlide_Heatmap", is_main=False, allow_notch3=True, pad_inches=0.15, also_jpg=True)


# ==============================================================================
# Supp Fig S3: Brain Metastasis Exploration (21-Donor MWU + Clean NoNOTCH3 LMM)
# ==============================================================================
def make_supp_s3():
    fig = plt.figure(figsize=(FIG_WIDTH_IN, 174.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[1.00, 1.10], width_ratios=[1.02, 1.08],
        left=0.285, right=0.960, top=0.925, bottom=0.075,
        wspace=0.38, hspace=0.47,
    )

    # S3A: GSE131907 Donor-Level Stroma Boxplot + ALL 21 Jittered Donor Dots + MWU P!
    axA = fig.add_subplot(gs[0, 0])
    s3a = pd.read_csv(os.path.join(S1_DIR, "step1_s3a_gse131907_donor_level_stroma.csv"))
    donors = s3a[s3a["Row_Type"] == "Donor_Level"].copy()
    mwu = s3a[s3a["Row_Type"] == "MWU_Summary_All_Donors_With_Stroma"].set_index("Sample_ID")
    tl_d = donors[donors["Site"] == "tLung"]
    mb_d = donors[donors["Site"] == "mBrain"]
    assert len(tl_d) == 11 and len(mb_d) == 10, f"Expected 11 tLung + 10 mBrain donors, got {len(tl_d)}+{len(mb_d)}"

    rng = np.random.default_rng(42)
    groups_a = [
        (0.00, tl_d["Myofib_Share_Pct"].values, PALETTE["cold_a"], PALETTE["cold_a_light"]),
        (0.68, mb_d["Myofib_Share_Pct"].values, PALETTE["cold_b"], PALETTE["cold_b_light"]),
        (1.88, tl_d["Pericyte_Share_Pct"].values, PALETTE["cold_a"], PALETTE["cold_a_light"]),
        (2.56, mb_d["Pericyte_Share_Pct"].values, PALETTE["cold_b"], PALETTE["cold_b_light"]),
    ]
    for xpos, vals, ec, fc in groups_a:
        bp = axA.boxplot(
            vals, positions=[xpos], widths=0.42, patch_artist=True, showfliers=False,
            medianprops=dict(color=PALETTE["dark"], lw=1.35),
            whiskerprops=dict(color=ec, lw=0.85),
            capprops=dict(color=ec, lw=0.85),
            boxprops=dict(facecolor=fc, edgecolor=ec, lw=0.9, alpha=0.85),
            zorder=2,
        )
        jit = rng.uniform(-0.11, 0.11, size=len(vals))
        axA.scatter(xpos + jit, vals, s=16, color=ec, edgecolor="white", lw=0.4, alpha=0.92, zorder=4)

    # MWU brackets with exact donor-level medians & two-sided P
    r_myo = mwu.loc["Myofib_Share_Pct"]
    r_per = mwu.loc["Pericyte_Share_Pct"]
    axA.plot([0.0, 0.0, 0.68, 0.68], [80.0, 82.8, 82.8, 80.0], color=PALETTE["dark"], lw=0.75)
    axA.text(0.34, 84.0, f"{r_myo['Myofib_Share_Pct']:.2f}% vs {r_myo['Pericyte_Share_Pct']:.2f}%\nMWU P = {r_myo['MWU_P_TwoSided']:.4f}",
             ha="center", va="bottom", fontsize=4.85, fontweight="bold", color=PALETTE["dark"], linespacing=1.12)

    axA.plot([1.88, 1.88, 2.56, 2.56], [64.0, 66.8, 66.8, 64.0], color=PALETTE["dark"], lw=0.75)
    axA.text(2.22, 68.0, f"{r_per['Myofib_Share_Pct']:.2f}% vs {r_per['Pericyte_Share_Pct']:.2f}%\nMWU P = {r_per['MWU_P_TwoSided']:.4f}",
             ha="center", va="bottom", fontsize=4.85, fontweight="bold", color=PALETTE["dark"], linespacing=1.12)

    axA.set_xticks([0.34, 2.22])
    axA.set_xticklabels(["Myofibroblasts\n(% stroma)", "Pericytes\n(% stroma)"], fontsize=6.1)
    axA.set_xlim(-0.48, 3.04)
    axA.set_ylim(-5, 102)
    axA.set_yticks([0, 20, 40, 60, 80])
    axA.set_ylabel("Donor share of fibro lineage (%)")
    axA.set_title("GSE131907 donor-level stroma (n = 21)", fontsize=7.4, pad=8)
    leg_s3a = [
        plt.Line2D([0], [0], marker="o", color="none", mfc=PALETTE["cold_a"], mec="white", ms=4.5, label="tLung (n=11)"),
        plt.Line2D([0], [0], marker="o", color="none", mfc=PALETTE["cold_b"], mec="white", ms=4.5, label="mBrain (n=10)"),
    ]
    axA.legend(handles=leg_s3a, loc="upper right", fontsize=4.8, handletextpad=0.22, borderaxespad=0.2,
               frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    add_panel_label(axA, "A", x=-0.38, y=1.08)

    # S3B: GSE186344 (3 Lung BrM, 18,689 cells) — short crisp title (zero right clipping!)
    axB = fig.add_subplot(gs[0, 1])
    v186 = pd.read_csv(os.path.join(RES_DIR, "verify5_gse186344_lung_brm_stromal_replacement.csv"))
    v186_s = v186[v186["Sample"] != "TOTAL_3_LUNG_BRM"].reset_index(drop=True)
    tot_186 = int(v186.loc[v186["Sample"] == "TOTAL_3_LUNG_BRM", "Total_Cells"].iloc[0])
    assert tot_186 == 18689, f"GSE186344 total cells mismatch: {tot_186}"
    x = np.arange(len(v186_s))
    axB.bar(x - 0.25, v186_s["Classic_CAF_Myofib"], width=0.22, color=PALETTE["cold_a"], label="Classic CAF / Myofib (total = 0)")
    axB.bar(x, v186_s["Total_Perivascular_Mural"], width=0.22, color=PALETTE["mural"], label="Perivasc. mural (PC+vSMC+MSC, n=1,310)")
    axB.bar(x + 0.25, v186_s["Total_MAMs"], width=0.22, color=PALETTE["cold_b"], label="Brain-met macrophages (MAMs, n=213)")
    for i, r in v186_s.iterrows():
        axB.text(i - 0.25, r["Classic_CAF_Myofib"] + 16, "0", ha="center", va="bottom", fontsize=5.4, color=PALETTE["cold_a"], fontweight="bold")
        axB.text(i, r["Total_Perivascular_Mural"] + 16, f"{int(r['Total_Perivascular_Mural'])}", ha="center", va="bottom", fontsize=5.4, fontweight="bold")
        axB.text(i + 0.25, r["Total_MAMs"] + 16, f"{int(r['Total_MAMs'])}", ha="center", va="bottom", fontsize=5.2, color=PALETTE["cold_b"])
    x_lbls_s3b = []
    for s in v186_s["Sample"]:
        parts = str(s).split("_", 1)
        x_lbls_s3b.append(f"{parts[1]}\n({parts[0]})" if len(parts) == 2 else str(s))
    axB.set_xticks(x)
    axB.set_xticklabels(x_lbls_s3b, fontsize=5.8)
    axB.set_ylim(0, 920)
    axB.set_ylabel("Cell count (composition only)")
    axB.set_title(f"GSE186344 Lung BrM (n = {len(v186_s)}, {tot_186:,} cells)", fontsize=7.4, pad=8)
    axB.legend(loc="upper left", fontsize=4.8, handletextpad=0.28, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    add_panel_label(axB, "B", x=-0.22, y=1.08)

    # S3C: CRITICAL CLEAN REPLACEMENT — GSE179572 LMM directly from step1_s3c_gse179572_lmm_clean_nonotch3.csv!
    axC = fig.add_subplot(gs[1, :])
    v179 = pd.read_csv(os.path.join(S1_DIR, "step1_s3c_gse179572_lmm_clean_nonotch3.csv"))
    assert (v179["Contains_NOTCH3"] == False).all(), "CRITICAL: NOTCH3 found in S3C clean table!"
    tot_brm_spots = int(v179["Spots_n"].max())
    assert tot_brm_spots == 5063, f"GSE179572 total spots mismatch: {tot_brm_spots}"
    assert abs(float(v179.set_index("Test").loc["BrM_Niche_Pericyte_NoNOTCH3_vs_C1Q_TAM", "LMM_beta"]) - 0.1845) < 0.001

    v179 = v179.sort_values("LMM_beta", ascending=True).reset_index(drop=True)
    pub_s3c = {
        "BrM_Desert_vs_CD8_TCR": "BrM Tumor RBM47/DDR1 vs CD8+ / TCR",
        "BrM_Desert_vs_Pericyte_NoNOTCH3": "BrM Tumor RBM47/DDR1 vs Perivasc. mural",
        "BrM_Desert_vs_SPP1_TAM": "BrM Tumor RBM47/DDR1 vs SPP1+ TAM",
        "BrM_Desert_vs_C1Q_TAM": "BrM Tumor RBM47/DDR1 vs C1Q+ TAM",
        "BrM_QKI_RBM47_vs_DDR1": "BrM Tumor QKI–RBM47 vs DDR1",
        "BrM_QKI_RBM47_vs_Pericyte_NoNOTCH3": "BrM Tumor QKI–RBM47 vs Perivasc. mural",
        "BrM_Niche_Pericyte_NoNOTCH3_vs_SPP1_TAM": "BrM Niche: Perivasc. mural vs SPP1+ TAM",
        "BrM_Niche_Pericyte_NoNOTCH3_vs_C1Q_TAM": "BrM Niche: Perivasc. mural vs C1Q+ TAM",
        "BrM_Niche_Pericyte_NoNOTCH3_vs_CD8_TCR": "BrM Niche: Perivasc. mural vs CD8+ / TCR",
        "BrM_Niche_C1Q_vs_CD8_TCR": "BrM Niche: C1Q+ TAM vs CD8+ / TCR",
    }
    y = np.arange(len(v179))
    axC.axvline(0, color=PALETTE["dark"], lw=0.65, ls="--")
    for i, r in v179.iterrows():
        pv = float(r["LMM_P"])
        col = PALETTE["cold_b"] if (r["LMM_beta"] > 0 and pv < 0.05) else (PALETTE["cold_a"] if (r["LMM_beta"] < 0 and pv < 0.05) else PALETTE["neutral"])
        axC.errorbar(r["LMM_beta"], i, xerr=[[r["LMM_beta"] - r["CI_lo"]], [r["CI_hi"] - r["LMM_beta"]]],
                     fmt="s", color=col, ms=4.0, elinewidth=0.95, capsize=1.5)
        p_disp = f"{pv:.4f} (NS)" if (0.05 <= pv < 0.06) else fmt_p(pv)
        axC.text(r["CI_hi"] + 0.014, i, f"β={r['LMM_beta']:+.3f}, n={int(r['Spots_n'])}, P={p_disp}",
                 va="center", ha="left", fontsize=5.1, color=PALETTE["dark"] if pv < 0.05 else "#555E66")

    axC.set_yticks(y)
    axC.set_yticklabels([pub_s3c[k] for k in v179["Test"]], fontsize=5.8)
    axC.set_xlim(-0.14, 0.58)
    axC.set_xticks([-0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    axC.set_xlabel(f"Slide-adjusted LMM β (95% CI; Perivasc. mural = PDGFRB+MCAM+CSPG4, {tot_brm_spots:,} spots)")
    axC.set_title(
        "GSE179572 LUAD BrM Visium (NOTCH3-free)\n"
        "Exploratory same-spot LMM (unadjusted for spatial autocorrelation;\n"
        "n = 3 LUAD BrM slides [pt15, pt19, pt27], 5,063 spots)",
        fontsize=6.0, fontweight="bold", pad=6, linespacing=1.18, x=0.47,
    )
    leg_s3c = [
        plt.Line2D([0], [0], marker="s", color=PALETTE["cold_b"], lw=0.9, ms=3.8, label="nominal P < 0.05"),
        plt.Line2D([0], [0], marker="s", color=PALETTE["neutral"], lw=0.9, ms=3.8, label="P ≥ 0.05 (NS)"),
    ]
    axC.legend(handles=leg_s3c, loc="lower right", fontsize=5.0,
               frameon=True, facecolor="white", framealpha=0.94, edgecolor="none")
    add_panel_label(axC, "C", x=-0.34, y=1.08)

    save_pub_figure(fig, "SuppFigS3_BrainMetastasis_Organ_Context_Exploration", is_main=False, allow_notch3=True, pad_inches=0.15, also_jpg=True)


# ==============================================================================
# Supp Fig S4: SU2C-MARK Sensitivity (BOR Fisher + DeLong + True KM + Risk Table)
# ==============================================================================
def make_supp_s4():
    import sys
    fig = plt.figure(figsize=(FIG_WIDTH_IN, 194.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[0.92, 1.32], width_ratios=[1.04, 1.08],
        left=0.115, right=0.968, top=0.922, bottom=0.058,
        wspace=0.40, hspace=0.40,
    )

    s6_dir = os.path.join(os.path.dirname(P4_DIR), "step6_final_seal")
    su_p4 = pd.read_csv(os.path.join(s6_dir, "step6_su2c_unified_clean_joint_ph.csv"))
    km_pt = pd.read_csv(os.path.join(s6_dir, "step6_su2c_km_patient_table.csv"))
    cut_int_153 = 0.2546
    cut_ext_4geo = 0.4176

    s_int = su_p4[su_p4["Scheme"] == "CleanNoNOTCH3_Int153_Cut"].copy()
    s_ext = su_p4[su_p4["Scheme"] == "CleanNoNOTCH3_Ext4GEO_Cut"].copy()
    s_auc = su_p4[su_p4["Scheme"] == "Unified_Score_AUC"].copy()

    # S4A: Unified CleanNoNOTCH3 BOR (All NSCLC n=137 & LUAD n=103; int153 cut = 0.2546)
    axA = fig.add_subplot(gs[0, 0])
    sts = ["Inflamed_Hot", "Cold_A_Desert", "Cold_B_Excluded"]
    def _bor_vals(scope):
        sub_r = s_int[(s_int["Endpoint_Scope"] == scope) & (s_int["Row_Type"] == "BOR_Rate_Wilson95")].set_index("Contrast_or_Group")
        sub_f = s_int[(s_int["Endpoint_Scope"] == scope) & (s_int["Row_Type"] == "BOR_Fisher_OR")].set_index("Contrast_or_Group")
        return ([float(sub_r.loc[s, "Est"]) for s in sts],
                [int(sub_r.loc[s, "Events"]) for s in sts],
                [int(sub_r.loc[s, "n"]) for s in sts],
                sub_f)

    p_all, k_all, n_all, f_all = _bor_vals("BOR_All_NSCLC_n137")
    p_luad, k_luad, n_luad, f_luad = _bor_vals("BOR_LUAD_n103")
    assert sum(n_all) == 137 and sum(n_luad) == 103

    x = np.arange(3)
    w = 0.36
    axA.bar(x - w / 2, p_all, width=w, color=PALETTE["cold_a"], alpha=0.86, label="All NSCLC (n = 137)")
    axA.bar(x + w / 2, p_luad, width=w, color=PALETTE["hot"], alpha=0.86, label="LUAD subset (n = 103)")
    for i in range(3):
        axA.text(i - w / 2, p_all[i] + 1.4, f"{p_all[i]:.1f}%\n({k_all[i]}/{n_all[i]})", ha="center", va="bottom",
                 fontsize=4.65, fontweight="bold", color=PALETTE["cold_a"], linespacing=1.05)
        axA.text(i + w / 2, p_luad[i] + 1.4, f"{p_luad[i]:.1f}%\n({k_luad[i]}/{n_luad[i]})", ha="center", va="bottom",
                 fontsize=4.65, fontweight="bold", color=PALETTE["hot"], linespacing=1.05)

    axA.plot([-w / 2, -w / 2, 2 - w / 2, 2 - w / 2], [65.5, 68.0, 68.0, 65.5], color=PALETTE["cold_a"], lw=0.72)
    axA.text(1.0 - w / 2, 68.8, f"All vs Cold B: OR = {float(f_all.loc['Hot_vs_ColdB','Est']):.2f}, P = {float(f_all.loc['Hot_vs_ColdB','P_value']):.4f}",
             ha="center", va="bottom", fontsize=4.35, fontweight="bold", color=PALETTE["cold_a"])
    axA.plot([w / 2, w / 2, 2 + w / 2, 2 + w / 2], [77.0, 79.5, 79.5, 77.0], color=PALETTE["hot"], lw=0.72)
    axA.text(1.0 + w / 2, 80.3, f"LUAD vs Cold B: OR = {float(f_luad.loc['Hot_vs_ColdB','Est']):.2f}, P = {float(f_luad.loc['Hot_vs_ColdB','P_value']):.4f}",
             ha="center", va="bottom", fontsize=4.35, fontweight="bold", color=PALETTE["hot"])
    axA.text(0.50, 0.875,
             f"Hot vs Pooled Cold: All OR={float(f_all.loc['Hot_vs_PooledCold','Est']):.2f} (P={float(f_all.loc['Hot_vs_PooledCold','P_value']):.3f}); "
             f"LUAD OR={float(f_luad.loc['Hot_vs_PooledCold','Est']):.2f} (P={float(f_luad.loc['Hot_vs_PooledCold','P_value']):.4f})\n"
             "External locked 4-GEO cutpoint (0.4176): NS (see Panel C right & Source Data)",
             transform=axA.transAxes, ha="center", va="top", fontsize=3.9, color="#4A525A",
             linespacing=1.18, bbox=dict(boxstyle="round,pad=0.14", fc="#F7F8FA", ec=PALETTE["neutral_light"], lw=0.45))

    axA.set_xticks(x)
    axA.set_xticklabels(["Inflamed\nHot", "Cold A\nDesert", "Cold B\nPerivasc."], fontsize=6.0)
    axA.set_ylim(0, 120)
    axA.set_yticks([0, 20, 40, 60, 80])
    axA.set_ylabel("Confirmed BOR (%)")
    axA.set_title("SU2C-MARK CleanNoNOTCH3 BOR (cut=0.2546)", fontsize=6.8, pad=8)
    axA.legend(loc="upper center", bbox_to_anchor=(0.50, 0.995), ncol=2, fontsize=4.45,
               columnspacing=0.5, handletextpad=0.25, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    add_panel_label(axA, "A", x=-0.22, y=1.08)

    # S4B: Unified CleanNoNOTCH3 DeLong AUC
    axB = fig.add_subplot(gs[0, 1])
    s_all = s_auc[(s_auc["Endpoint_Scope"] == "BOR_All_NSCLC_n137") & (s_auc["Row_Type"] == "BOR_AUC")].set_index("Contrast_or_Group")
    s_luad = s_auc[(s_auc["Endpoint_Scope"] == "BOR_LUAD_n103") & (s_auc["Row_Type"] == "BOR_AUC")].set_index("Contrast_or_Group")

    ms_ord = [
        ("M1_CD8_Only", "CD8 effector alone"),
        ("M3_CleanNoNOTCH3", "3-State Logistic (clean)"),
        ("HotIndex_CleanNoNOTCH3", "A priori HotIndex (clean)"),
    ]
    axB.axvline(0.5, color=PALETTE["neutral_light"], lw=0.7, ls="--")
    for i, (mk, ml) in enumerate(ms_ord):
        ra, rl = s_all.loc[mk], s_luad.loc[mk]
        axB.errorbar(float(ra["Est"]), i + 0.16, xerr=[[float(ra["Est"]) - float(ra["CI_lo"])], [float(ra["CI_hi"]) - float(ra["Est"])]],
                     fmt="o", color=PALETTE["cold_a"], ms=3.9, elinewidth=0.9, capsize=1.4)
        axB.errorbar(float(rl["Est"]), i - 0.16, xerr=[[float(rl["Est"]) - float(rl["CI_lo"])], [float(rl["CI_hi"]) - float(rl["Est"])]],
                     fmt="s", color=PALETTE["hot"], ms=4.0, elinewidth=0.95, capsize=1.4)
        axB.text(float(ra["CI_hi"]) + 0.015, i + 0.16, f"{float(ra['Est']) + 1e-9:.3f}", va="center", ha="left", fontsize=5.1, color=PALETTE["cold_a"], fontweight="bold")
        axB.text(float(rl["CI_hi"]) + 0.015, i - 0.16, f"{float(rl['Est']) + 1e-9:.3f}", va="center", ha="left", fontsize=5.1, color=PALETTE["hot"], fontweight="bold")

    p_vals_dl = [float(s_all.loc["M3_CleanNoNOTCH3", "P_value"]), float(s_all.loc["HotIndex_CleanNoNOTCH3", "P_value"]),
                 float(s_luad.loc["M3_CleanNoNOTCH3", "P_value"]), float(s_luad.loc["HotIndex_CleanNoNOTCH3", "P_value"])]
    axB.set_yticks(range(len(ms_ord)))
    axB.set_yticklabels([x[1] for x in ms_ord], fontsize=5.75)
    axB.set_ylim(-0.95, 2.75)
    axB.set_xlim(0.38, 0.88)
    axB.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
    axB.set_xlabel("External ROC AUC (95% CI, CleanNoNOTCH3)")
    axB.set_title(f"Paired DeLong vs CD8 (P = {min(p_vals_dl):.3f}–{max(p_vals_dl):.3f}, NS)", fontsize=6.7, pad=8)
    axB.legend(
        [plt.Line2D([0], [0], marker="o", color=PALETTE["cold_a"], ms=3.8),
         plt.Line2D([0], [0], marker="s", color=PALETTE["hot"], ms=3.8)],
        ["All NSCLC (n = 137)", "LUAD subset (n = 103)"], loc="lower right", fontsize=4.6,
        frameon=True, facecolor="white", framealpha=0.94, edgecolor="none",
    )
    add_panel_label(axB, "B", x=-0.30, y=1.08)

    # S4C: Side-by-side Dual-Cutoff KM Curves (Internal 0.2546 vs External locked 4-GEO 0.4176) + Joint GT PH!
    times_r = [0, 12, 24, 30, 36]
    gsC = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[1, :], height_ratios=[3.6, 1.18], hspace=0.40, wspace=0.28)

    def _draw_km(col_i, s_tab, scheme_name, title_txt, show_ylabel=True, add_label_c=False):
        os_df = km_pt[km_pt["Scheme"] == scheme_name].dropna(subset=["OS_time", "OS_event"]).copy()
        assert len(os_df) == 143, f"SU2C OS n mismatch for {scheme_name}: {len(os_df)}"
        axK = fig.add_subplot(gsC[0, col_i])
        axR = fig.add_subplot(gsC[1, col_i])
        os_t = s_tab[s_tab["Endpoint_Scope"] == "OS_n143"].copy()
        mv_row = s_tab[(s_tab["Endpoint_Scope"] == "OS_MV_n142") & (s_tab["Contrast_or_Group"].str.startswith("ColdB_vs_Hot"))].iloc[0]
        lr_p = float(os_t.loc[os_t["Row_Type"] == "OS_Global_LogRank", "P_value"].iloc[0])
        ph_u = float(s_tab[(s_tab["Row_Type"] == "OS_Schoenfeld_PH_Joint_Global") & (s_tab["Contrast_or_Group"] == "Global_Joint_df2")]["P_value"].iloc[0])
        ph_m = float(s_tab[(s_tab["Row_Type"] == "OS_Schoenfeld_PH_Joint_Global") & (s_tab["Contrast_or_Group"] == "MV_Global_Joint_df6")]["P_value"].iloc[0])
        cb_hr = os_t[(os_t["Row_Type"] == "OS_Cox_HR_Univ") & (os_t["Contrast_or_Group"] == "ColdB_vs_Hot")].iloc[0]
        ca_hr = os_t[(os_t["Row_Type"] == "OS_Cox_HR_Univ") & (os_t["Contrast_or_Group"] == "ColdA_vs_Hot")].iloc[0]
        med_r = os_t[os_t["Row_Type"] == "OS_KM_Median"].set_index("Contrast_or_Group")
        r24 = os_t[(os_t["Row_Type"] == "OS_RMST_24mo_Diff") & (os_t["Contrast_or_Group"] == "Cold_B_Excluded_minus_Inflamed_Hot")].iloc[0]
        r36 = os_t[(os_t["Row_Type"] == "OS_RMST_36mo_Diff") & (os_t["Contrast_or_Group"] == "Cold_B_Excluded_minus_Inflamed_Hot")].iloc[0]

        kmf = KaplanMeierFitter()
        km_specs = [
            ("Inflamed_Hot", f"Hot (n={int(med_r.loc['Inflamed_Hot','n'])}, med={float(med_r.loc['Inflamed_Hot','Est']):.1f}m)", PALETTE["hot"], "-"),
            ("Cold_A_Desert", f"Cold A (n={int(med_r.loc['Cold_A_Desert','n'])}, med={float(med_r.loc['Cold_A_Desert','Est']):.1f}m; HR={float(ca_hr['Est']):.2f})", PALETTE["cold_a"], "--"),
            ("Cold_B_Excluded", f"Cold B (n={int(med_r.loc['Cold_B_Excluded','n'])}, med={float(med_r.loc['Cold_B_Excluded','Est']):.1f}m; HR={float(cb_hr['Est']):.2f})", PALETTE["cold_b"], "-."),
        ]
        for st, lbl, col, ls in km_specs:
            sub = os_df[os_df["State"] == st]
            kmf.fit(sub["OS_time"], sub["OS_event"], label=lbl)
            kmf.plot_survival_function(
                ax=axK, ci_show=False, color=col, lw=1.40, linestyle=ls,
                show_censors=True, censor_styles={"ms": 2.8, "marker": "|", "mew": 0.8},
            )
        axK.axhline(0.5, color=PALETTE["neutral_light"], lw=0.60, ls=":", zorder=1)
        axK.set_xlim(0, 44)
        axK.set_xticks(times_r)
        axK.set_ylim(0, 1.05)
        axK.set_xlabel("Overall survival (months; n = 143 OS)", fontsize=5.8, labelpad=2)
        if show_ylabel:
            axK.set_ylabel("Survival probability", fontsize=6.4)
        axK.set_title(f"{title_txt}\nLog-rank P = {lr_p:.4f}", fontsize=6.15, linespacing=1.15, pad=4)
        axK.legend(loc="upper right", fontsize=4.05, handlelength=1.8, frameon=True, facecolor="white", framealpha=0.94, edgecolor="none")
        axK.text(
            0.02, 0.03,
            f"Joint PH P = {ph_u:.3f} (MV df=6 P = {ph_m:.3f})\n"
            f"B vs Hot HR={float(cb_hr['Est']):.2f} [{float(cb_hr['CI_lo']):.2f}–{float(cb_hr['CI_hi']):.2f}], P={float(cb_hr['P_value']):.4f}\n"
            f"MV (n=142) HR={float(mv_row['Est']):.2f}, P={float(mv_row['P_value']):.4f}\n"
            f"ΔRMST 24/36m={float(r24['Est']):+.2f}/{float(r36['Est']):+.2f}m (P={float(r24['P_value']):.3f}/{float(r36['P_value']):.3f})",
            transform=axK.transAxes, ha="left", va="bottom", fontsize=3.80, color=PALETTE["dark"], linespacing=1.16,
            bbox=dict(boxstyle="round,pad=0.14", fc="#F7F8FA", ec=PALETTE["neutral_light"], lw=0.45),
        )
        if add_label_c:
            add_panel_label(axK, "C", x=-0.24, y=1.12)

        axR.set_xlim(0, 44)
        axR.set_ylim(-0.5, 3.2)
        axR.axis("off")
        axR.text(-8.5, 2.75, "At risk", ha="left", va="center", fontsize=5.0, fontweight="bold", color=PALETTE["dark"])
        for grp, short_lbl, col, y_r in [
            ("Inflamed_Hot", "Hot", PALETTE["hot"], 1.95),
            ("Cold_A_Desert", "Cold A", PALETTE["cold_a"], 1.05),
            ("Cold_B_Excluded", "Cold B", PALETTE["cold_b"], 0.15),
        ]:
            sub = os_df[os_df["State"] == grp]
            axR.text(-8.5, y_r, short_lbl, ha="left", va="center", fontsize=4.8, fontweight="bold", color=col)
            for t_m in times_r:
                cnt = int((sub["OS_time"] >= t_m).sum())
                axR.text(t_m, y_r, f"{cnt}", ha="center", va="center", fontsize=4.95, color=PALETTE["dark"])

    _draw_km(0, s_int, "CleanNoNOTCH3_Int153_Cut", f"Internal tertile cut ({cut_int_153:.4f})", show_ylabel=True, add_label_c=True)
    _draw_km(1, s_ext, "CleanNoNOTCH3_Ext4GEO_Cut", f"External 4-GEO locked cut ({cut_ext_4geo:.4f})", show_ylabel=False, add_label_c=False)

    save_pub_figure(fig, "SuppFigS4_SU2C_MARK_External_ICB_Sensitivity", is_main=False, allow_notch3=True, pad_inches=0.15, also_jpg=True)


# ==============================================================================
# Supp Fig S5: PRISM 24Q2 Drug Screen + 12-Cohort Zero-Overlap Provenance
# ==============================================================================
def make_supp_s5():
    fig = plt.figure(figsize=(FIG_WIDTH_IN, 196.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        2, 1, figure=fig,
        height_ratios=[1.00, 1.24],
        left=0.315, right=0.955, top=0.935, bottom=0.092,
        hspace=0.40,
    )

    # S5A: PRISM 24Q2 Top 12 Compounds (LUAD n=53; TPA/PEA cleaned labels, color-matched Parthenolide, directional callouts!)
    axA = fig.add_subplot(gs[0, 0])
    pr = pd.read_csv(os.path.join(RES_DIR, "verify6b_prism_LUAD_top15_each.csv"))
    top_ca = pr[pr["Sensitive_Subtype"].str.contains("RBM47")].sort_values("P_Axis").head(6)
    top_cb = pr[pr["Sensitive_Subtype"].str.contains("QKI")].sort_values("P_Axis").head(6)
    pr_show = pd.concat([top_ca, top_cb], ignore_index=True).sort_values("rho_Axis", ascending=True).reset_index(drop=True)

    # Plot -rho_Axis so RIGHT (+) = Cold B sensitive (Terracotta), LEFT (-) = Cold A sensitive (Steel Blue)
    vals = -pr_show["rho_Axis"].values
    cols = [PALETTE["cold_b"] if v > 0 else PALETTE["cold_a"] for v in vals]
    y = np.arange(len(pr_show))
    axA.axvline(0, color=PALETTE["dark"], lw=0.65, ls="--")
    axA.barh(y, vals, height=0.64, color=cols, alpha=0.88)

    for i, r in pr_show.iterrows():
        v = -float(r["rho_Axis"])
        x_t = v + (0.018 if v >= 0 else -0.018)
        ha = "left" if v >= 0 else "right"
        is_sig = float(r["FDR_Axis"]) < 0.05
        ftxt = f"FDR={r['FDR_Axis']:.4f}*" if is_sig else f"P={fmt_p(r['P_Axis'])} (FDR={r['FDR_Axis']:.2f})"
        # Match text color to bar direction (deep steel blue #2B5C8F for Parthenolide!)
        sig_col = PALETTE["cold_a"] if v < 0 else PALETTE["cold_b"]
        axA.text(x_t, i, ftxt, va="center", ha=ha, fontsize=5.0,
                 fontweight="bold" if is_sig else "normal",
                 color=sig_col if is_sig else PALETTE["dark"])

    def clean_drug_label(row):
        raw_name = str(row["Drug_Name"]).strip()
        if raw_name.upper() == "12-O-TETRADECANOYLPHORBOL-13-ACETATE":
            return "TPA (PMA; KCNT2, TRPV4)"
        if raw_name.upper() == "PALMITOYLETHANOLAMIDE":
            return "PEA (CNR2, GPR119)"
        tgt = row["Target"]
        if pd.isna(tgt) or str(tgt).strip().lower() in ("", "nan", "none"):
            return raw_name
        parts = [p.strip() for p in str(tgt).split(",") if p.strip()]
        t_clean = ", ".join(parts[:2])
        return f"{raw_name} ({t_clean})"

    lbls = [clean_drug_label(r) for _, r in pr_show.iterrows()]
    assert all("(nan)" not in s.lower() and ",)" not in s for s in lbls), f"Dirty PRISM label: {lbls}"
    assert "TPA (PMA; KCNT2, TRPV4)" in lbls and "PEA (CNR2, GPR119)" in lbls

    axA.set_yticks(y)
    axA.set_yticklabels(lbls, fontsize=5.55)
    axA.set_ylim(-0.65, len(pr_show) + 0.55)
    axA.set_xlim(-1.05, 0.96)
    axA.set_xticks([-0.8, -0.4, 0.0, 0.4, 0.8])
    axA.text(-0.04, len(pr_show) - 0.15, "← Cold A sensitive", ha="right", va="bottom",
             fontsize=5.35, fontweight="bold", color=PALETTE["cold_a"])
    axA.text(0.04, len(pr_show) - 0.15, "Cold B sensitive →", ha="left", va="bottom",
             fontsize=5.35, fontweight="bold", color=PALETTE["cold_b"])
    n_pr_min, n_pr_max = int(pr_show["n"].min()), int(pr_show["n"].max())
    axA.set_xlabel("Cold B sensitivity (−Spearman ρ with viability log2FC; PRISM 24Q2 LUAD n = 53)", fontsize=6.6)
    axA.set_title(f"PRISM 24Q2 (LUAD n=53; 1/6,790 FDR<0.05; per-drug n={n_pr_min}–{n_pr_max})", fontsize=6.7, pad=8, x=0.46)
    add_panel_label(axA, "A", x=-0.42, y=1.06)

    # S5B: 12 human cohorts & DepMap resource provenance audit (dynamically cross-checked vs SuppFigS5B Excel sheet!)
    x2_path = os.path.join(FIG_ROOT, "output", "Source_Data_SuppFigS1_to_S5.xlsx")
    s5b_xl = pd.read_excel(x2_path, sheet_name="SuppFigS5B")
    assert s5b_xl["Cohort"].str.contains("GSE81089").any(), "SuppFigS5B missing independent GSE81089!"
    assert s5b_xl["Cohort"].str.contains("GSE131907").any()
    assert not s5b_xl.astype(str).apply(lambda c: c.str.contains("pt21|23/89", case=False)).any().any()

    axB = fig.add_subplot(gs[1, 0])
    cohorts_prov = [
        ("TCGA-LUAD (Bulk+Exon+DNA Abs)", "486", 486, PALETTE["cold_a"], "0% overlap (30/30 rebuilt; 5-Hist n=187)"),
        ("GSE81089 Sweden (recount3 Exon)", "108", 108, PALETTE["cold_a"], "0% overlap (19/30 FDR<0.05; 6/6 eCLIP*)"),
        ("CPTAC-3 LUAD (TMT Proteome)", "109", 109, PALETTE["eclip"], "0% overlap (110−1 C3L-01890; 9,053 mod.)"),
        ("OncoSG East-Asian (55% EGFR)", "169", 169, PALETTE["cold_a"], "0% overlap (cross-ancestry proxy)"),
        ("LuCA Primary LUAD (Zero-Overlap)", "53", 53, PALETTE["mural"], "100% cells; 64−11=53 (Str 51, TAM 48)"),
        ("GSE131907 Multi-Organ scRNA", "44 (58 samp.)", 44, PALETTE["mural"], "45,149 tLung (11 pts) vs 10 mBrain"),
        ("De Zuani + GSE189487 [2 Visium]", "6", 6, PALETTE["cold_b"], "8 slides / 6 pts (21,672 spots; 6-NN)"),
        ("GSE186344 + GSE179572 [2 BrM]", "6", 6, PALETTE["neutral"], "18,689 cells + 5,063 spots (pt15/19/27; S3)"),
        ("Open GEO NSCLC ICB [4 cohorts]", "89", 89, PALETTE["hot"], "28/89 favorable outcomes (31.5%; 3-GEO 19/65)"),
        ("SU2C-MARK NSCLC ICB", "153", 153, PALETTE["neutral"], "137 BOR (103 LUAD) / 143 OS (Clean; S4)"),
        ("DepMap 24Q2 NSCLC (CRISPR/PRISM)", "95", 95, PALETTE["eclip"], "95 NSCLC / 51 LUAD CRISPR; 53 PRISM"),
    ]
    assert all("responder" not in x[4].lower() for x in cohorts_prov)
    cohorts_prov = list(reversed(cohorts_prov))
    y = np.arange(len(cohorts_prov))
    ns_v = [x[2] for x in cohorts_prov]
    axB.barh(y, np.log10(np.array(ns_v) + 1), height=0.64, color=[x[3] for x in cohorts_prov], alpha=0.88)
    for i, (nm, n_disp, nv, _, note) in enumerate(cohorts_prov):
        axB.text(np.log10(nv + 1) + 0.05, i, f"n = {n_disp}  |  {note}", va="center", ha="left", fontsize=4.85, color=PALETTE["dark"])

    axB.set_yticks(y)
    axB.set_yticklabels([x[0] for x in cohorts_prov], fontsize=5.55, fontweight="bold")
    axB.set_ylim(-0.65, len(cohorts_prov) + 1.45)
    axB.set_xlim(0, 6.45)
    axB.set_xticks([np.log10(11), np.log10(51), np.log10(101), np.log10(501)])
    axB.set_xticklabels(["10", "50", "100", "500"])
    axB.set_xlabel("Analytic patients / cell lines (log10 scale)")
    axB.set_title("12 human cohorts & DepMap resource provenance audit\n(11 grouped bars)", fontsize=7.0, pad=6, linespacing=1.15, x=0.44)

    # Compact 6-color modality legend at top of S5B (neutral label for S3/S4!)
    leg_mod = [
        plt.Rectangle((0, 0), 1, 1, fc=PALETTE["cold_a"], label="Bulk RNA/Exon"),
        plt.Rectangle((0, 0), 1, 1, fc=PALETTE["eclip"], label="Proteomics / DepMap"),
        plt.Rectangle((0, 0), 1, 1, fc=PALETTE["mural"], label="scRNA-seq"),
        plt.Rectangle((0, 0), 1, 1, fc=PALETTE["cold_b"], label="Primary Visium"),
        plt.Rectangle((0, 0), 1, 1, fc=PALETTE["hot"], label="Open GEO ICB"),
        plt.Rectangle((0, 0), 1, 1, fc=PALETTE["neutral"], label="Exploratory / External (S3/S4)"),
    ]
    axB.legend(handles=leg_mod, loc="upper left", ncol=3, columnspacing=0.65, fontsize=4.8,
               handlelength=0.95, handletextpad=0.30, borderaxespad=0.22,
               frameon=True, facecolor="white", framealpha=0.94, edgecolor="none")
    add_panel_label(axB, "B", x=-0.42, y=1.06)
    fig.text(
        0.54, 0.015,
        "Orthogonal ENCODE HepG2/K562 QKI eCLIP & shRNA KD benchmarks (Fig. 1B) not plotted on patient-count axis",
        ha="center", va="bottom", fontsize=5.15, style="italic", color="#555E66",
    )

    save_pub_figure(fig, "SuppFigS5_PRISM_DrugScreen_And_Cohort_Provenance", is_main=False, allow_notch3=True, pad_inches=0.15, also_jpg=True)


def main():
    apply_pub_style()
    _ = load_lockfile()
    make_supp_s1()
    # STRICTLY FROZEN per Step 5B (Phase 2.6 Codex signed SHA-256 lock — DO NOT REGENERATE!):
    # make_supp_s2()
    # make_supp_s3()
    make_supp_s4()
    make_supp_s5()


if __name__ == "__main__":
    main()
