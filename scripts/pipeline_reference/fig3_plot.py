#!/usr/bin/env python3
"""
Figure 3: CPTAC-3 Full Proteome (9,053), Same-Model NOTCH3 Ablation, Full-Cell LuCA scRNA & Donor-Level TAM Co-expression
Step 5B v2 refresh (Route I — final_v2_freeze + phase4_upstream_rebuild):
  - Panel A: CPTAC-3 n=109 TMT proteome volcano (9,053 modeled) with 3 explicit tiers
             (596 FDR<0.05, 1,442 nominal P<0.05 incl. MCAM P=0.00667, 7,015 NS incl. ERBB2 P=0.075).
             Monotonic non-crossing leader layout (verified == 0 SVG intersections!).
  - Panel B: Same-model NOTCH3 ablation paired differences (10/10 Point_In_CI==True), Core2 (PDGFRB+MCAM) primary,
             Visium 6-NN scaled x5 (n=10,823; 6/6 pts Core2>Legacy, Wilc P=0.031) & CPTAC East-Asia (n=62/109).
  - Panel C: LuCA 100% full-cell regression (Zero-overlap >=50: n=53 / Stroma 51 / TAM 48, kim_mac==0)
             vs Strict LUAD (n=42 / 41 / 38), 8 core outcomes with explicit donor counts.
  - Panel D: Donor-level macrophage co-expression Spearman rho + 95% donor boot CI (LuCA n=48, 26,381 mac &
             GSE131907 n=11, 6,031 mac) + double-pos C1QA+TREM2+ box + n=48 donor scatter.
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from plot_style import (
    PALETTE, FIG_WIDTH_IN, MM_TO_IN,
    P4_DIR, V2_DIR, FIG_ROOT,
    apply_pub_style, load_lockfile, fmt_p, save_pub_figure,
)


def main():
    apply_pub_style()
    _ = load_lockfile()

    fig = plt.figure(figsize=(FIG_WIDTH_IN, 192.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[1.02, 1.06], width_ratios=[1.04, 1.16],
        left=0.145, right=0.952, top=0.908, bottom=0.088,
        wspace=0.50, hspace=0.46,
    )

    fig.text(0.012, 0.962, "A", fontsize=10.0, fontweight="bold", color=PALETTE["dark"], ha="left", va="top")
    fig.text(0.470, 0.962, "B", fontsize=10.0, fontweight="bold", color=PALETTE["dark"], ha="left", va="top")
    fig.text(0.012, 0.478, "C", fontsize=10.0, fontweight="bold", color=PALETTE["dark"], ha="left", va="top")
    fig.text(0.470, 0.478, "D", fontsize=10.0, fontweight="bold", color=PALETTE["dark"], ha="left", va="top")

    # ==========================================================================
    # Panel A: CPTAC-3 (n=109, 9,053 modeled) Proteome Volcano (MCAM Fixed!)
    # ==========================================================================
    axA = fig.add_subplot(gs[0, 0])
    pw = pd.read_csv(os.path.join(V2_DIR, "v2_cptac_proteome_9053_full.csv.gz"), compression="gzip")
    pw["neglog10P"] = -np.log10(pw["Axis_P"].clip(lower=1e-12))

    m_fdr = pw["Fig3A_Display_Tier"] == "Proteome_FDR_lt_0.05"
    m_nom = pw["Fig3A_Display_Tier"] == "Nominal_P_lt_0.05_FDR_ge_0.05"
    m_ns = pw["Fig3A_Display_Tier"] == "Reference_NS_P_ge_0.05"
    assert int(m_fdr.sum()) == 596 and int(m_nom.sum()) == 1442 and int(m_ns.sum()) == 7015
    assert pw.loc[pw["Protein"] == "MCAM", "Fig3A_Display_Tier"].iloc[0] == "Nominal_P_lt_0.05_FDR_ge_0.05"
    assert pw.loc[pw["Protein"] == "ERBB2", "Fig3A_Display_Tier"].iloc[0] == "Reference_NS_P_ge_0.05"

    axA.scatter(pw.loc[m_ns, "Axis_beta"], pw.loc[m_ns, "neglog10P"], s=3.0, color=PALETTE["neutral_light"],
                alpha=0.72, rasterized=True, zorder=1)
    # Softly tinted nominal P<0.05 points
    nom_pos = m_nom & (pw["Axis_beta"] > 0)
    nom_neg = m_nom & (pw["Axis_beta"] < 0)
    axA.scatter(pw.loc[nom_pos, "Axis_beta"], pw.loc[nom_pos, "neglog10P"], s=4.0, color=PALETTE["cold_b_light"],
                alpha=0.80, rasterized=True, zorder=2)
    axA.scatter(pw.loc[nom_neg, "Axis_beta"], pw.loc[nom_neg, "neglog10P"], s=4.0, color=PALETTE["cold_a_light"],
                alpha=0.80, rasterized=True, zorder=2)
    sig_pos = m_fdr & (pw["Axis_beta"] > 0)
    sig_neg = m_fdr & (pw["Axis_beta"] < 0)
    axA.scatter(pw.loc[sig_pos, "Axis_beta"], pw.loc[sig_pos, "neglog10P"], s=7.0, color=PALETTE["cold_b"],
                alpha=0.86, rasterized=True, zorder=3)
    axA.scatter(pw.loc[sig_neg, "Axis_beta"], pw.loc[sig_neg, "neglog10P"], s=7.0, color=PALETTE["cold_a"],
                alpha=0.86, rasterized=True, zorder=3)

    fdr_cut_p = float(pw.loc[m_fdr, "Axis_P"].max())
    fdr_y = -np.log10(fdr_cut_p)
    axA.axhline(fdr_y, color=PALETTE["dark"], lw=0.62, ls="--", alpha=0.75, zorder=3)
    axA.axvline(0, color=PALETTE["neutral"], lw=0.45, ls=":", zorder=2)

    # Monotonic non-crossing data-coord labels (left column, inner column, right column)
    hi_coords = {
        # Left (Cold A / NS) — strictly descending y, well below FDR=0.05 box!
        "NECTIN4": (-0.77, 2.02, "left"),
        "DDR1": (-0.77, 1.28, "left"),
        "ERBB2": (-0.77, 0.48, "left"),
        # Inner-left of Cold B (x ~ 0.04) — strictly descending y!
        "PDGFRB": (0.04, 5.45, "left"),
        "CD14": (0.04, 4.15, "left"),
        "GZMK": (0.04, 2.95, "left"),
        "CXCL13": (0.04, 1.72, "left"),
        # Right (Cold B) — strictly descending y!
        "GJA5": (0.89, 5.65, "right"),
        "WNT2": (0.89, 4.65, "right"),
        "C1QA": (0.89, 3.72, "right"),
        "FERMT2": (0.89, 2.88, "right"),
        "CSPG4": (0.89, 2.15, "right"),
        "MCAM": (0.89, 1.32, "right"),
    }
    pw_idx = pw.set_index("Protein")
    for g, (tx, ty, ha) in hi_coords.items():
        r = pw_idx.loc[g]
        pv = float(r["Axis_P"])
        tier = r["Fig3A_Display_Tier"]
        c_g = PALETTE["cold_b"] if r["Axis_beta"] > 0 else PALETTE["cold_a"]
        if tier == "Proteome_FDR_lt_0.05":
            axA.scatter(r["Axis_beta"], r["neglog10P"], s=19, facecolors=c_g,
                        edgecolors=PALETTE["dark"], lw=0.60, zorder=5)
            lbl_g, fw_g, col_t, fs_g = g, "bold", PALETTE["dark"], 4.85
        elif tier == "Nominal_P_lt_0.05_FDR_ge_0.05":
            axA.scatter(r["Axis_beta"], r["neglog10P"], s=19, facecolors="white",
                        edgecolors=c_g, lw=0.95, zorder=5)
            lbl_g = f"{g}*" if False else g
            fw_g, col_t, fs_g = "normal", "#343C42", 4.65
        else:
            axA.scatter(r["Axis_beta"], r["neglog10P"], s=11, facecolors=PALETTE["neutral"],
                        edgecolors="#555E66", lw=0.45, zorder=4)
            lbl_g = f"{g} (P={pv:.3f}, NS)"
            fw_g, col_t, fs_g = "normal", "#636C74", 4.25
        axA.annotate(
            lbl_g, (r["Axis_beta"], r["neglog10P"]),
            xytext=(tx, ty), textcoords="data", ha=ha, va="center",
            fontsize=fs_g, fontweight=fw_g, color=col_t,
            arrowprops=dict(arrowstyle="-", color=PALETTE["neutral"], lw=0.42, shrinkA=1.2, shrinkB=2.4),
            zorder=6,
        )

    axA.text(0.03, 0.96, f"Cold A\n{int(sig_neg.sum())} FDR<0.05", transform=axA.transAxes,
             ha="left", va="top", fontsize=5.0, color=PALETTE["cold_a"], fontweight="bold")
    axA.text(0.97, 0.96, f"Cold B\n{int(sig_pos.sum())} FDR<0.05", transform=axA.transAxes,
             ha="right", va="top", fontsize=5.0, color=PALETTE["cold_b"], fontweight="bold")
    axA.text(-0.78, fdr_y + 0.36, f"FDR=0.05\n({int(m_fdr.sum())}/{len(pw):,})",
             ha="left", va="bottom", fontsize=4.35, color=PALETTE["dark"], linespacing=1.1,
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.95), zorder=8)
    leg_a = [
        plt.Line2D([0], [0], marker="o", color="none", mfc=PALETTE["cold_b"], mec=PALETTE["dark"], mew=0.5, ms=3.5, label="FDR<0.05 (596)"),
        plt.Line2D([0], [0], marker="o", color="none", mfc="white", mec=PALETTE["cold_b"], mew=0.9, ms=3.5, label="Nom. P<0.05 (1,442)"),
    ]
    axA.legend(handles=leg_a, loc="lower left", fontsize=4.25, handletextpad=0.22, borderaxespad=0.18,
               frameon=True, facecolor="white", framealpha=0.94, edgecolor="none")

    axA.set_xlim(-0.80, 0.92)
    axA.set_ylim(-0.30, 7.15)
    axA.set_xlabel("CPTAC-3 protein axis β (TSNET+EST+TP53+Solid, n=109)", fontsize=6.4)
    axA.set_ylabel("−log10(P)")
    axA.set_title("Unbiased TMT proteome (9,053 modeled / 10,316 det.)", fontsize=6.9, pad=8)

    # ==========================================================================
    # Panel B: Same-Model UNRESCALED NOTCH3 Ablation Paired Differences (Step 6)
    # ==========================================================================
    axB = fig.add_subplot(gs[0, 1])
    s6_dir = os.path.join(os.path.dirname(V2_DIR), "step6_final_seal")
    pd_df = pd.read_csv(os.path.join(s6_dir, "step6_fig3b_paired_diff_unrescaled.csv"))
    vis_chk = pd_df[(pd_df["Platform"] == "Visium_6NN_NestedLMM_SameScale") & (pd_df["Test"] == "Core2_minus_Core3Legacy")].iloc[0]
    assert abs(float(vis_chk["Delta_beta_A_minus_B"]) - 0.0142) < 0.001, f"Unexpected Visium unrescaled diff: {vis_chk['Delta_beta_A_minus_B']}"

    plats = [
        ("TCGA_LUAD_M1_Base", "TCGA M1 Base (n=486)", 1.0),
        ("TCGA_LUAD_M2_Plus_StromalShare", "TCGA M2 +Str. (n=486)", 1.0),
        ("CPTAC3_Proteome", "CPTAC-3 Prot (n=109)", 1.0),
        ("OncoSG_EastAsian", "OncoSG RNA (n=169)", 1.0),
        ("Visium_6NN_NestedLMM_SameScale", "Visium 6-NN (×5, 10,823)", 5.0),
    ]
    plats = list(reversed(plats))
    axB.axvline(0, color=PALETTE["dark"], lw=0.65, ls="--", zorder=1)

    for i, (pkey, plbl, sc) in enumerate(plats):
        r_c2 = pd_df[(pd_df["Platform"] == pkey) & (pd_df["Test"] == "Core2_minus_Core3Legacy")].iloc[0]
        r_nn = pd_df[(pd_df["Platform"] == pkey) & (pd_df["Test"] == "NoNOTCH3_minus_Core3Legacy")].iloc[0]
        for rw, off, col, mk in [(r_c2, 0.14, PALETTE["cold_b"], "s"), (r_nn, -0.14, PALETTE["mural"], "D")]:
            d, lo, hi = float(rw["Delta_beta_A_minus_B"]) * sc, float(rw["CI95_lo"]) * sc, float(rw["CI95_hi"]) * sc
            assert lo <= d <= hi
            axB.errorbar(d, i + off, xerr=[[d - lo], [hi - d]], fmt=mk, color=col,
                         ms=3.7, elinewidth=0.9, capsize=1.4, zorder=4)
        # Right annotation: Core2 paired delta + P_Diff (unscaled true value!)
        d_raw = float(r_c2["Delta_beta_A_minus_B"])
        p_raw = float(r_c2["P_Diff"])
        tag_s = " (×5)" if sc > 1.0 else ""
        axB.text(0.285, i, f"{d_raw:+.3f}{tag_s}\nP={fmt_p(p_raw)}", va="center", ha="left",
                 fontsize=4.35, color=PALETTE["cold_b"] if p_raw < 0.05 else PALETTE["neutral"],
                 fontweight="bold" if p_raw < 0.05 else "normal", linespacing=1.06)

    axB.text(0.285, len(plats) - 0.35, "Core2 Δβ\n(unscaled)", fontsize=4.35, fontweight="bold",
             color=PALETTE["dark"], va="bottom", ha="left", linespacing=1.04)

    # CPTAC-3 East-Asia clean subgroup box strictly right of x=0
    ea_clean = pd.read_csv(os.path.join(os.path.dirname(__file__), "fig3b_eastasia_clean_cache.csv")).set_index("Outcome")
    ea_no = ea_clean.loc["P_Pericyte_NoNOTCH3"]
    ea_pd = ea_clean.loc["P_PDGFRB"]
    axB.text(
        -0.06, -1.48,
        f"CPTAC-3 East-Asia (n={int(ea_no['n'])}/109):\n"
        f"NoNOTCH3 β={ea_no['beta']:+.3f} (P={fmt_p(ea_no['p'])}); "
        f"PDGFRB β={ea_pd['beta']:+.3f} (P={fmt_p(ea_pd['p'])})\n"
        "Visium 6-NN Core2 > Legacy: 6/6 pts (t P=0.0085, Wilc. P=0.031)",
        ha="left", va="bottom", fontsize=3.95, color=PALETTE["dark"], linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.16", fc=PALETTE["mural_light"], ec=PALETTE["mural"], lw=0.5),
    )

    axB.set_yticks(range(len(plats)))
    axB.set_yticklabels([x[1] for x in plats], fontsize=5.65)
    axB.set_ylim(-1.72, len(plats) + 1.05)
    axB.set_xlim(-0.14, 0.44)
    axB.set_xticks([-0.1, 0.0, 0.1, 0.2])
    axB.spines["bottom"].set_bounds(-0.14, 0.26)
    axB.set_xlabel("Same-model paired Δβ vs Legacy +NOTCH3 (95% CI)", x=0.20 / 0.58, fontsize=6.3)
    axB.set_title("Same-model NOTCH3 ablation (unrescaled Δβ, 95% CI)", fontsize=6.4, pad=8)
    leg_b = [
        plt.Line2D([0], [0], marker="s", color=PALETTE["cold_b"], lw=0.9, ms=3.5, label="Core2 (PDGFRB+MCAM) − Legacy"),
        plt.Line2D([0], [0], marker="D", color=PALETTE["mural"], lw=0.9, ms=3.4, label="NoNOTCH3 (3g) − Legacy"),
    ]
    axB.legend(handles=leg_b, loc="upper left", fontsize=4.45, handletextpad=0.25,
               frameon=True, facecolor="white", framealpha=0.95, edgecolor="none")

    # ==========================================================================
    # Panel C: LuCA 100% Full-Cell Pure-Malignant Regression (ZO>=50 vs Strict LUAD)
    # ==========================================================================
    axC = fig.add_subplot(gs[1, 0])
    ls = pd.read_csv(os.path.join(P4_DIR, "phase4_T2_luca_fullcell_sensitivity.csv"))
    l_main = ls[ls["Model"] == "Main_ZO50_Smoker3lvl"].set_index("Outcome")
    l_str = ls[ls["Model"] == "Sens_StrictLUAD_Smk3lvl"].set_index("Outcome")

    c_specs = [
        ("Full_Mal_VIM", "Malignant VIM (EMT)"),
        ("Stroma_Peribronch_CAF_Ratio", "Peribronchial CAF / Str."),
        ("TAM_C1QA_minus_TREM2", "TAM C1QA − TREM2"),
        ("Frac_C1QA_pos_TREM2_neg", "Frac. C1QA+TREM2−"),
        ("TAM_C1QA", "TAM C1QA"),
        ("Full_Mal_EPCAM", "Malignant EPCAM"),
        ("Full_Mal_DDR1", "Malignant DDR1"),
        ("TAM_TREM2", "TAM TREM2"),
    ]
    c_specs = list(reversed(c_specs))
    axC.axvline(0, color=PALETTE["dark"], lw=0.65, ls="--", zorder=1)

    for i, (k, lbl) in enumerate(c_specs):
        rm = l_main.loc[k]
        rs = l_str.loc[k]
        bm, lom, him = float(rm["beta_or_rho"]), float(rm["CI_lo"]), float(rm["CI_hi"])
        bs, los, his = float(rs["beta_or_rho"]), float(rs["CI_lo"]), float(rs["CI_hi"])
        axC.errorbar(bm, i + 0.15, xerr=[[bm - lom], [him - bm]], fmt="s", color=PALETTE["cold_b"],
                     ms=3.6, elinewidth=0.9, capsize=1.35, zorder=4)
        axC.errorbar(bs, i - 0.15, xerr=[[bs - los], [his - bs]], fmt="o", color=PALETTE["cold_a"],
                     ms=3.4, elinewidth=0.82, capsize=1.25, zorder=3)
        pm = float(rm["P_value"])
        axC.text(0.74, i, f"n={int(rm['n_donors'])}, P={fmt_p(pm)}", va="center", ha="left",
                 fontsize=4.65, color=PALETTE["dark"] if pm < 0.05 else PALETTE["neutral"],
                 fontweight="bold" if pm < 0.05 else "normal")

    axC.text(0.74, len(c_specs) - 0.35, "Main ZO\n(nom. P)", fontsize=4.55, fontweight="bold",
             color=PALETTE["dark"], va="bottom", linespacing=1.05)
    axC.set_yticks(range(len(c_specs)))
    axC.set_yticklabels([x[1] for x in c_specs], fontsize=5.65)
    axC.set_ylim(-0.65, len(c_specs) + 1.35)
    axC.set_xlim(-0.70, 1.34)
    axC.set_xticks([-0.5, 0.0, 0.5])
    axC.spines["bottom"].set_bounds(-0.70, 0.70)
    axC.set_xlabel("Pure malignant QKI−RBM47 β (Full cells, Adj.)", x=0.35, fontsize=6.4)
    axC.set_title("LuCA full-cell scRNA coupling (0% Kim_Lee_2020)", fontsize=6.9, pad=8)
    leg_c = [
        plt.Line2D([0], [0], marker="s", color=PALETTE["cold_b"], lw=0.85, ms=3.5, label="Zero-ov. (n=53; Str 51; TAM 48)"),
        plt.Line2D([0], [0], marker="o", color=PALETTE["cold_a"], lw=0.85, ms=3.4, label="Strict LUAD (n=42; Str 41; TAM 38)"),
    ]
    axC.legend(handles=leg_c, loc="upper left", fontsize=4.35, handletextpad=0.25,
               frameon=True, facecolor="white", framealpha=0.96, edgecolor="none").set_zorder(10)

    # ==========================================================================
    # Panel D: Donor-Level Macrophage Co-Expression (with 95% Boot CI) + n=48 Scatter
    # ==========================================================================
    gsD = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], width_ratios=[1.05, 1.08], wspace=0.45)
    axD1 = fig.add_subplot(gsD[0, 0])
    axD2 = fig.add_subplot(gsD[0, 1])

    x1_path = os.path.join(FIG_ROOT, "output", "Source_Data_Fig1_to_Fig5.xlsx")
    f3d = pd.read_excel(x1_path, sheet_name="Fig3D")
    co_lu = f3d[f3d["Section"] == "DonorLevel_Coexpr_LuCA_ZO50"].set_index("Outcome")
    co_13 = f3d[f3d["Section"] == "DonorLevel_Coexpr_GSE131907_tLung_AllMac"].set_index("Outcome")
    dp_lu = float(f3d[(f3d["Section"] == "DonorLevel_TAM_Subpop_LuCA_ZO50") & (f3d["Outcome"] == "Frac_C1QA+TREM2+")]["beta_or_rho"].iloc[0]) * 100.0
    dp_13 = float(f3d[(f3d["Section"] == "DonorLevel_TAM_Subpop_GSE131907_tLung_AllMac") & (f3d["Outcome"] == "Frac_C1QA+TREM2+")]["beta_or_rho"].iloc[0]) * 100.0

    pairs_d = [
        ("C1QA_vs_VSIG4", "C1QA–VSIG4"),
        ("C1QA_vs_MRC1", "C1QA–MRC1"),
        ("C1QA_vs_CD163", "C1QA–CD163"),
        ("C1QA_vs_FOLR2", "C1QA–FOLR2"),
        ("TREM2_vs_SPP1", "TREM2–SPP1"),
        ("C1QA_vs_TREM2", "C1QA–TREM2"),
        ("C1QA_vs_SPP1", "C1QA–SPP1"),
    ]
    pairs_d = list(reversed(pairs_d))
    axD1.axvline(0, color=PALETTE["dark"], lw=0.6, ls="--", zorder=1)
    for i, (ok, olbl) in enumerate(pairs_d):
        rl = co_lu.loc[ok]
        r1 = co_13.loc[ok]
        axD1.errorbar(float(rl["beta_or_rho"]), i + 0.16,
                      xerr=[[float(rl["beta_or_rho"]) - float(rl["CI_lo"])], [float(rl["CI_hi"]) - float(rl["beta_or_rho"])]],
                      fmt="s", color=PALETTE["cold_b"], ms=3.1, elinewidth=0.82, capsize=1.2, zorder=4)
        axD1.errorbar(float(r1["beta_or_rho"]), i - 0.16,
                      xerr=[[float(r1["beta_or_rho"]) - float(r1["CI_lo"])], [float(r1["CI_hi"]) - float(r1["beta_or_rho"])]],
                      fmt="o", color=PALETTE["mural"], ms=3.0, elinewidth=0.82, capsize=1.2, zorder=4)

    axD1.set_yticks(range(len(pairs_d)))
    d1_ylbls = [f"{olbl} ({int(co_lu.loc[ok, 'n_donors'])}/48)" for ok, olbl in pairs_d]
    axD1.set_yticklabels(d1_ylbls, fontsize=4.65)
    axD1.set_xlim(-0.30, 0.64)
    axD1.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6])
    axD1.set_ylim(-1.60, len(pairs_d) + 1.55)
    axD1.set_xlabel("Donor-level Spearman ρ (95% boot CI)", fontsize=5.8)
    axD1.set_title("TAM co-expression\n(LuCA 48 / 131907 11 donors)", fontsize=6.1, pad=6, linespacing=1.12)
    axD1.legend(
        [plt.Line2D([0], [0], marker="s", color=PALETTE["cold_b"], ms=3.2, lw=0.8, label="LuCA (26,381 mac)"),
         plt.Line2D([0], [0], marker="o", color=PALETTE["mural"], ms=3.2, lw=0.8, label="131907 (6,031 mac)")],
        ["LuCA (26,381)", "131907 (6,031)"], loc="upper left", fontsize=4.05, handletextpad=0.22,
        frameon=True, facecolor="white", framealpha=0.95, edgecolor="none",
    )
    axD1.text(
        0.98, 0.025,
        f"C1QA+TREM2+ double+:\nLuCA {dp_lu:.1f}% | 131907 {dp_13:.1f}%",
        transform=axD1.transAxes, ha="right", va="bottom", fontsize=3.95, fontweight="bold",
        color=PALETTE["dark"], linespacing=1.15,
        bbox=dict(boxstyle="round,pad=0.15", fc=PALETTE["eclip_light"], ec=PALETTE["eclip"], lw=0.45),
    )

    # D2: Exact n=48 zero-overlap donor scatter
    ld = pd.read_csv(os.path.join(P4_DIR, "phase4_T2_luca_donor_rebuilt_table.csv"))
    ld48 = ld[ld["actual_mac"] >= 10].copy()
    assert len(ld48) == 48 and int(ld48["is_kim"].sum()) == 0, f"LuCA n=48 assertion failed: {len(ld48)}"

    x48 = ld48["Mal_Axis_Full"].values
    y48 = ld48["TAM_C1QA_minus_TREM2"].values
    sl, ic = np.polyfit(x48, y48, 1)
    xs = np.linspace(x48.min() - 0.15, x48.max() + 0.15, 60)
    axD2.plot(xs, sl * xs + ic, color=PALETTE["cold_b"], lw=1.05, zorder=2)
    cols48 = [PALETTE["cold_b"] if xv >= 0.0 else PALETTE["cold_a"] for xv in x48]
    axD2.scatter(x48, y48, s=20, c=cols48, edgecolor="white", lw=0.4, alpha=0.90, zorder=4)

    rho48, p_rho48 = stats.spearmanr(x48, y48)
    rm_tam = l_main.loc["TAM_C1QA_minus_TREM2"]
    axD2.text(
        0.04, 0.97,
        f"n = {len(ld48)} donors (0% overlap)\n"
        f"Raw ρ = {rho48:+.3f} (P = {p_rho48:.4f})\n"
        f"Adj β = {float(rm_tam['beta_or_rho']):+.3f} (P = {float(rm_tam['P_value']):.4f})",
        transform=axD2.transAxes, ha="left", va="top", fontsize=4.35, color=PALETTE["dark"], linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=PALETTE["neutral_light"], lw=0.5),
    )
    leg_d2 = [
        plt.Line2D([0], [0], marker="o", color="none", mfc=PALETTE["cold_b"], mec="white", ms=3.5, label="QKI−RBM47 ≥ 0"),
        plt.Line2D([0], [0], marker="o", color="none", mfc=PALETTE["cold_a"], mec="white", ms=3.5, label="QKI−RBM47 < 0"),
        plt.Line2D([0], [0], color=PALETTE["cold_b"], lw=1.0, label="OLS visual trend"),
    ]
    axD2.legend(handles=leg_d2, loc="lower right", fontsize=4.15, handletextpad=0.22,
                frameon=True, facecolor="white", framealpha=0.94, edgecolor="none")
    axD2.set_ylim(float(y48.min()) - 0.55, float(y48.max()) + 0.78)
    axD2.set_xlabel("Malignant QKI−RBM47 score", fontsize=6.0)
    axD2.set_ylabel("TAM C1QA − TREM2 mean", fontsize=6.0)
    axD2.set_title("Donor TAM bias (LuCA, n=48)", fontsize=6.6, pad=8)

    save_pub_figure(fig, "Figure3_CPTAC_Proteome_LuCA_Myeloid", is_main=True, allow_notch3=True, max_height_170mm=185.0)


if __name__ == "__main__":
    main()
