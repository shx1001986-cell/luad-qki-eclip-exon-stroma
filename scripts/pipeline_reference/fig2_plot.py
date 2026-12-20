#!/usr/bin/env python3
"""
Figure 2: Full 30+3 Exon Replication, M0->M3 (+NonOverlap_EMT) Independence, 5-Driver Orthogonality & OncoSG
Step 5B v2 refresh (Route I — final_v2_freeze + phase4_upstream_rebuild):
  - Panel A: GSE81089 (n=108) full 30 rebuilt + 3 CD44v exons (2-column split, direction-aligned EpiAdj beta),
             highlighting 6/6 eCLIP-direct targets (q30<=0.0080), dynamic summary box (23/30, 19/30 FDR<0.05, 1 near-null USO1).
  - Panel B: M0 -> M1 -> M3 (+QKI+RBM47+NonOverlap_EMT) incremental heatmap matrix across Rebuilt_eCLIP6g,
             Rebuilt_30g, and Hist12g (GSE81089 n=108, EpiPurity+Clin). Highlights 3/3 mural survival ONLY in eCLIP6g!
  - Panel C: TCGA 5-driver main effects (Rebuilt_eCLIP6g vs Rebuilt_30g) + TP53/EGFR interaction heatmap
             (per-driver 8-outcome BH; 0/28 nominal structural ints, CD8_T only nominal, 0/32 BH q<0.05).
  - Panel D: East-Asian OncoSG (n=169, 55% EGFR) Bulk QKI-RBM47 proxy with explicit subgroup point-estimate link legend
             and exact CD8/C1Q P_int & q values.
"""

import os
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches

from plot_style import (
    PALETTE, FIG_WIDTH_IN, MM_TO_IN,
    RES_DIR, P5_DIR, P4_DIR, V2_DIR, FIG_ROOT,
    apply_pub_style, load_lockfile, fmt_p, make_div_norm, save_pub_figure,
)


def main():
    apply_pub_style()
    _ = load_lockfile()

    fig = plt.figure(figsize=(FIG_WIDTH_IN, 193.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[1.08, 0.96], width_ratios=[1.12, 1.06],
        left=0.135, right=0.915, top=0.876, bottom=0.088,
        wspace=0.40, hspace=0.42,
    )

    fig.text(0.012, 0.962, "A", fontsize=10.0, fontweight="bold", color=PALETTE["dark"], ha="left", va="top")
    fig.text(0.515, 0.962, "B", fontsize=10.0, fontweight="bold", color=PALETTE["dark"], ha="left", va="top")
    fig.text(0.012, 0.458, "C", fontsize=10.0, fontweight="bold", color=PALETTE["dark"], ha="left", va="top")
    fig.text(0.515, 0.458, "D", fontsize=10.0, fontweight="bold", color=PALETTE["dark"], ha="left", va="top")

    # ==========================================================================
    # Panel A: GSE81089 (n=108) 30 Rebuilt + 3 CD44v Exons (2-Column Split!)
    # ==========================================================================
    gsA = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 0], width_ratios=[1.0, 1.0], wspace=0.46)
    axA1 = fig.add_subplot(gsA[0, 0])
    axA2 = fig.add_subplot(gsA[0, 1])

    x1_path = os.path.join(FIG_ROOT, "output", "Source_Data_Fig1_to_Fig5.xlsx")
    f2a = pd.read_excel(x1_path, sheet_name="Fig2A_30Exons_Coordinates")
    f2a["Aligned_beta"] = f2a["tcga_sign"].astype(float) * f2a["EpiAdj_beta"].astype(float)
    f2a["is_cd44v"] = f2a["Panel"] != "REBUILT"

    reb = f2a[~f2a["is_cd44v"]].copy()
    reb["BH_q30"] = multipletests(reb["EpiAdj_P"].values, method="fdr_bh")[1]
    assert len(reb) == 30
    n_same = int(reb["Dir_Match_TCGA"].sum())
    n_fdr = int(((reb["BH_q30"] < 0.05) & reb["Dir_Match_TCGA"]).sum())
    n_ec_fdr = int(((reb.loc[reb["eCLIP_1kb"], "BH_q30"] < 0.05) & reb.loc[reb["eCLIP_1kb"], "Dir_Match_TCGA"]).sum())
    max_ec_q = float(reb.loc[reb["eCLIP_1kb"], "BH_q30"].max())
    near_null_genes = list(reb.loc[reb["NearZero_AbsBeta_lt_0.05"], "Label"])

    # Sort 30 rebuilt descending by Aligned_beta (top 15 -> left col; bottom 15 + 3 CD44v -> right col)
    reb_s = reb.sort_values("Aligned_beta", ascending=False).reset_index(drop=True)
    cd44v_s = f2a[f2a["is_cd44v"]].sort_values("Label").reset_index(drop=True)

    # Merge BH_q30 back (CD44v uses BH_q33)
    left_df = reb_s.iloc[:15].iloc[::-1].reset_index(drop=True)
    right_df = pd.concat([reb_s.iloc[15:], cd44v_s.assign(BH_q30=cd44v_s["BH_q33"])], ignore_index=True).iloc[::-1].reset_index(drop=True)

    def _draw_lollipop(ax, sub_df, is_right=False):
        ax.axvline(0, color=PALETTE["dark"], lw=0.6, ls="--", zorder=1)
        if is_right:
            # Separate 3 CD44v rows at the bottom (indices 0,1,2)
            ax.axhline(2.5, color=PALETTE["neutral"], lw=0.55, ls=":", zorder=1)
        for i, r in sub_df.iterrows():
            val = float(r["Aligned_beta"])
            if r["is_cd44v"]:
                col, mk, ms = PALETTE["mural"], "^", 3.6
            elif bool(r["eCLIP_1kb"]):
                col, mk, ms = PALETTE["eclip"], "D", 3.8
            elif val > 0:
                col, mk, ms = PALETTE["cold_b"], "o", 2.9
            else:
                col, mk, ms = PALETTE["cold_a"], "o", 2.9
            ax.plot([0, val], [i, i], color=col, lw=1.05, alpha=0.85, zorder=2)
            ax.scatter(val, i, s=ms ** 2 * 1.45, color=col,
                       edgecolor=PALETTE["dark"] if (bool(r["eCLIP_1kb"]) or r["is_cd44v"]) else "none",
                       lw=0.45, marker=mk, zorder=4)
            q_val = float(r["BH_q30"])
            if q_val < 0.05:
                st = "***" if q_val < 0.001 else ("**" if q_val < 0.01 else "*")
                xt = val + (0.025 if val >= 0 else -0.025)
                ha = "left" if val >= 0 else "right"
                ax.text(xt, i, st, va="center", ha=ha, fontsize=4.6, color=PALETTE["dark"], fontweight="bold")
        lbls = []
        for _, r in sub_df.iterrows():
            b = "CD44c" if r["Label"] == "CD44" else str(r["Label"])
            if bool(r["eCLIP_1kb"]):
                lbls.append(f"{b}*")
            else:
                lbls.append(b)
        ax.set_yticks(range(len(sub_df)))
        ax.set_yticklabels(lbls, fontsize=4.95)
        for tk, (_, r) in zip(ax.get_yticklabels(), sub_df.iterrows()):
            if bool(r["eCLIP_1kb"]):
                tk.set_fontweight("bold")
                tk.set_color("#8A5E00")
            elif r["is_cd44v"]:
                tk.set_fontweight("bold")
                tk.set_color(PALETTE["mural"])
        ax.set_xlim(-0.42, 0.84)
        ax.set_xticks([-0.2, 0.0, 0.3, 0.6])
        ax.tick_params(axis="x", labelsize=5.4)
        ax.set_ylim(-0.7, len(sub_df) - 0.3)

    _draw_lollipop(axA1, left_df, is_right=False)
    _draw_lollipop(axA2, right_df, is_right=True)

    # Single-line amber summary ribbon placed cleanly ABOVE Panel A axes (zero stem/label overlap!)
    nn_str = ", ".join(near_null_genes)
    fig.text(
        0.295, 0.892,
        f"Rebuilt 30: {n_same}/30 same dir. | {n_fdr}/30 q<0.05 | {n_ec_fdr}/6 eCLIP* (q≤{max_ec_q:.4f}) | |β|<0.05: {len(near_null_genes)} ({nn_str})",
        ha="center", va="bottom", fontsize=4.35, fontweight="bold", color=PALETTE["dark"],
        bbox=dict(boxstyle="round,pad=0.18", fc=PALETTE["eclip_light"], ec=PALETTE["eclip"], lw=0.5),
    )

    fig.text(0.295, 0.922, "External exon replication: 30 rebuilt + 3 CD44v (GSE81089, n = 108)",
             ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=PALETTE["dark"])
    fig.text(0.295, 0.490, "Direction-aligned EpiPurity-adjusted β (positive = matches TCGA sign)",
             ha="center", va="top", fontsize=5.8, color=PALETTE["dark"])
    leg_a = [
        plt.Line2D([0], [0], marker="D", color=PALETTE["eclip"], mec=PALETTE["dark"], mew=0.45, lw=0, ms=3.5, label="eCLIP-direct (6)*"),
        plt.Line2D([0], [0], marker="o", color=PALETTE["cold_b"], lw=0, ms=3.2, label="Same dir."),
        plt.Line2D([0], [0], marker="o", color=PALETTE["cold_a"], lw=0, ms=3.2, label="Opposite"),
        plt.Line2D([0], [0], marker="^", color=PALETTE["mural"], mec=PALETTE["dark"], mew=0.4, lw=0, ms=3.5, label="CD44 v8–10"),
    ]
    fig.legend(handles=leg_a, loc="lower center", bbox_to_anchor=(0.295, 0.454), ncol=4,
               columnspacing=0.65, handletextpad=0.22, fontsize=4.35, frameon=False)

    # ==========================================================================
    # Panel B: M0 -> M1 -> M3 (+QKI+RBM47+NonOverlap_EMT) Heatmap Matrix (GSE81089)
    # ==========================================================================
    axB = fig.add_subplot(gs[0, 1])
    s6_dir = os.path.join(os.path.dirname(V2_DIR), "step6_final_seal")
    inc = pd.read_csv(os.path.join(s6_dir, "step6_gse81089_4tier_exact_add3_true6host.csv"))

    b_outcomes = [
        ("Pericyte_Strict", "Perivasc. strict (5g)"),
        ("Pericyte_NoNOTCH3", "Perivasc. mural (3g)"),
        ("PDGFRB", "PDGFRB"),
        ("MMP11_CAF", "MMP11+ CAF"),
        ("C1Q_Perivasc_TAM", "C1Q+ perivasc. TAM"),
        ("CD8_T", "CD8+ T effector"),
        ("TLS_Bcell", "TLS / B cell"),
        ("DDR1", "DDR1 (epithelial)"),
    ]
    panels_b = [
        ("Rebuilt_eCLIP6g", "eCLIP6g\n(direct)"),
        ("Rebuilt_30g", "Rebuilt_30g\n(full)"),
        ("Hist12g", "Hist12g\n(legacy)"),
    ]
    tiers_b = [
        ("M0_NoExpr", "M0"),
        ("M1_Plus_QKIminusRBM47", "M1"),
        ("M3_Plus_Split_NonOverlapEMT", "M3"),
    ]

    mat_b = np.full((len(b_outcomes), 9), np.nan)
    q_b = np.full((len(b_outcomes), 9), np.nan)
    dr2_b = np.full((len(b_outcomes), 9), np.nan)
    for pi, (pkey, _) in enumerate(panels_b):
        for ti, (tkey, _) in enumerate(tiers_b):
            col_i = pi * 3 + ti
            sub = inc[(inc["Panel"] == pkey) & (inc["Model_Tier"] == tkey)].set_index("Outcome")
            for ri, (okey, _) in enumerate(b_outcomes):
                rw = sub.loc[okey]
                mat_b[ri, col_i] = float(rw["beta"])
                q_b[ri, col_i] = float(rw["BH_q8"])
                dr2_b[ri, col_i] = float(rw["delta_r2"]) * 100.0

    # Key assertions verifying M3 EMT survival ONLY in Rebuilt_eCLIP6g
    assert int((q_b[:3, 2] < 0.05).sum()) == 3 and np.all(mat_b[:3, 2] > 0)
    assert int((q_b[:, 5] < 0.05).sum()) == 0
    assert int((q_b[:, 8] < 0.05).sum()) == 0

    imB = axB.imshow(mat_b, cmap="RdBu_r", norm=make_div_norm(-0.62, 0.62), aspect="auto")
    for ri in range(len(b_outcomes)):
        for ci in range(9):
            val = mat_b[ri, ci]
            qv = q_b[ri, ci]
            st = "**" if qv < 0.01 else ("*" if qv < 0.05 else "")
            tc = "white" if abs(val) > 0.34 else PALETTE["dark"]
            # Display ΔR²% beneath beta on M3 surviving mural hits (and flipped DDR1)
            is_m3_eclip_hit = (ci == 2) and (qv < 0.05)
            txt = f"{val:+.2f}{st}\n({dr2_b[ri,ci]:.1f}%)" if is_m3_eclip_hit else f"{val:+.2f}{st}"
            axB.text(ci, ri, txt, ha="center", va="center",
                     fontsize=3.95 if is_m3_eclip_hit else 4.25,
                     color=tc, fontweight="bold" if qv < 0.05 else "normal", linespacing=1.02)

    # Crisp border rectangle around the 3 surviving mural M3 cells in Rebuilt_eCLIP6g
    rect = mpatches.Rectangle((2 - 0.48, -0.48), 0.96, 2.96, fill=False, edgecolor=PALETTE["dark"], lw=1.15, zorder=6)
    axB.add_patch(rect)
    # Thick white dividers separating the 3 panels
    for xv in [2.5, 5.5]:
        axB.axvline(xv, color="white", lw=2.2, zorder=5)
    # Subtle horizontal separator under 3 mural rows
    axB.axhline(2.5, color=PALETTE["dark"], lw=0.75, ls=":", zorder=5)

    for pi, (_, plbl) in enumerate(panels_b):
        axB.text(pi * 3 + 1, -0.68, plbl, ha="center", va="bottom", fontsize=5.15, fontweight="bold",
                 color=PALETTE["cold_b"] if pi == 0 else PALETTE["dark"], linespacing=1.06)

    axB.set_xticks(range(9))
    axB.set_xticklabels(["M0", "M1", "M3"] * 3, fontsize=5.2, fontweight="bold")
    axB.set_yticks(range(len(b_outcomes)))
    axB.set_yticklabels([x[1] for x in b_outcomes], fontsize=5.55)
    axB.set_ylim(len(b_outcomes) - 0.5, -0.5)
    for sp in ["top", "right", "bottom", "left"]:
        axB.spines[sp].set_visible(False)
    axB.tick_params(length=0)
    cbarB = fig.colorbar(imB, ax=axB, fraction=0.036, pad=0.025, shrink=0.76)
    cbarB.set_ticks([-0.6, -0.3, 0.0, 0.3, 0.6])
    cbarB.ax.tick_params(labelsize=5.0, length=2)
    cbarB.set_label("Std. β (EpiPurity+Clin)", fontsize=5.1, labelpad=3)
    axB.set_title("M0 → M1 → M3_EMT (+NonOverlap_EMT) in GSE81089", fontsize=6.6, pad=30)
    axB.text(0.50, -0.115,
             "M0: Base | M1: +QKI−RBM47 | M3: M3_EMT (+QKI+RBM47+EMT); * q8<0.05, ** q8<0.01\n"
             "Exact 96 bp ADD3; eCLIP6g keeps 3/3 mural hits in M3_EMT (ΔR² in parens); 30g/Hist12g: 0/8",
             transform=axB.transAxes, ha="center", va="top", fontsize=4.05, color="#4A525A", linespacing=1.18)

    # ==========================================================================
    # Panel C: TCGA 5-Driver Main Effects + TP53/EGFR Interaction Heatmap
    # ==========================================================================
    gsC = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], width_ratios=[1.12, 0.88], wspace=0.08)
    axC = fig.add_subplot(gsC[0, 0])
    axCi = fig.add_subplot(gsC[0, 1])

    tc = pd.read_csv(os.path.join(V2_DIR, "v2_tcga_fig1cd_fig2c_s1c_rebuilt.csv"))
    m5_e6 = tc[(tc["Section"] == "Fig2C_5Driver_Main") & (tc["Predictor"] == "Rebuilt_eCLIP6g")].set_index("Outcome")
    m5_30 = tc[(tc["Section"] == "Fig2C_5Driver_Main") & (tc["Predictor"] == "Rebuilt_30g")].set_index("Outcome")

    c_outcomes = list(reversed(b_outcomes))
    axC.axvline(0, color=PALETTE["dark"], lw=0.6, ls="--", zorder=1)
    for i, (ok, _) in enumerate(c_outcomes):
        re = m5_e6.loc[ok]
        r3 = m5_30.loc[ok]
        axC.errorbar(re["beta"], i + 0.15, xerr=[[re["beta"] - re["ci_lo"]], [re["ci_hi"] - re["beta"]]],
                     fmt="D", color=PALETTE["eclip"], mec=PALETTE["dark"], mew=0.4, ms=3.1, elinewidth=0.85, capsize=1.2, zorder=4)
        axC.errorbar(r3["beta"], i - 0.15, xerr=[[r3["beta"] - r3["ci_lo"]], [r3["ci_hi"] - r3["beta"]]],
                     fmt="s", color=PALETTE["cold_b"], ms=3.1, elinewidth=0.85, capsize=1.2, zorder=3)

    axC.set_yticks(range(len(c_outcomes)))
    axC.set_yticklabels([x[1] for x in c_outcomes], fontsize=5.55)
    axC.set_ylim(-0.65, len(c_outcomes) + 0.85)
    axC.set_xlim(-0.48, 0.60)
    axC.set_xticks([-0.4, 0.0, 0.4])
    axC.set_xlabel("5-driver adj. β (95% CI)", fontsize=6.4)
    axC.legend(
        [plt.Line2D([0], [0], marker="D", color=PALETTE["eclip"], mec=PALETTE["dark"], mew=0.4, ms=3.3, label="eCLIP6g"),
         plt.Line2D([0], [0], marker="s", color=PALETTE["cold_b"], ms=3.3, label="Rebuilt_30g")],
        ["eCLIP6g", "Rebuilt_30g"], loc="upper left", ncol=2, fontsize=4.35, columnspacing=0.45,
        handletextpad=0.22, frameon=True, facecolor="white", framealpha=0.95, edgecolor="none",
    )

    # Right heatmap: 4 interaction columns (per-driver 8-outcome BH)
    int_cols = [
        ("Fig2C_Interaction_Mut_TP53_Use", "Rebuilt_eCLIP6g", "e6\n×TP53"),
        ("Fig2C_Interaction_Mut_EGFR", "Rebuilt_eCLIP6g", "e6\n×EGFR"),
        ("Fig2C_Interaction_Mut_TP53_Use", "Rebuilt_30g", "30g\n×TP53"),
        ("Fig2C_Interaction_Mut_EGFR", "Rebuilt_30g", "30g\n×EGFR"),
    ]
    mat_i = np.full((len(c_outcomes), 4), np.nan)
    p_i = np.full((len(c_outcomes), 4), np.nan)
    fdr_i = np.full((len(c_outcomes), 4), np.nan)
    for ci, (sec, prd, _) in enumerate(int_cols):
        sub_i = tc[(tc["Section"] == sec) & (tc["Predictor"] == prd)].set_index("Outcome")
        for ri, (ok, _) in enumerate(reversed(c_outcomes)):  # top->bottom matches imshow
            mat_i[ri, ci] = float(sub_i.loc[ok, "beta"])
            p_i[ri, ci] = float(sub_i.loc[ok, "p"])
            fdr_i[ri, ci] = float(sub_i.loc[ok, "BH_FDR"])

    assert int((fdr_i < 0.05).sum()) == 0, "Expected 0/32 interaction BH q<0.05!"
    n_struct_nom = int((p_i[[0, 1, 2, 3, 4, 6, 7], :] < 0.05).sum())  # exclude CD8_T (row 5)
    assert n_struct_nom == 0, f"Expected 0/28 nominal structural ints, got {n_struct_nom}"

    axCi.imshow(mat_i, cmap="RdBu_r", norm=make_div_norm(-0.42, 0.42), aspect="auto")
    for ri in range(len(c_outcomes)):
        for ci in range(4):
            val = mat_i[ri, ci]
            pv = p_i[ri, ci]
            dag = "†" if pv < 0.05 else ""
            tc_c = "white" if abs(val) > 0.25 else PALETTE["dark"]
            v_str = "0.00" if abs(val) < 0.005 else f"{val:+.2f}"
            assert "-0.00" not in v_str
            axCi.text(ci, ri, f"{v_str}{dag}", ha="center", va="center", fontsize=4.25,
                      color=tc_c, fontweight="bold" if pv < 0.05 else "normal")
    axCi.axvline(1.5, color="white", lw=1.6)
    axCi.set_xticks(range(4))
    axCi.set_xticklabels([x[2] for x in int_cols], fontsize=4.65, linespacing=1.05)
    axCi.set_yticks([])
    for sp in ["top", "right", "bottom", "left"]:
        axCi.spines[sp].set_visible(False)
    axCi.tick_params(length=0)
    axCi.set_title("Int. Δβ (per-driver\n8-outcome BH)", fontsize=5.6, pad=4, linespacing=1.08)

    # Read exact 8-outcome BH-FDR directly from frozen patch5b_interaction_models.csv!
    fig.text(0.295, 0.433, "TCGA 5-driver adjustment & TP53/EGFR interactions (n = 486)",
             ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=PALETTE["dark"])
    fig.text(0.295, 0.018,
             "† nominal P_int < 0.05 (CD8+ T only, P = 0.015–0.043); 7 structural outcomes: 0/28 nom.; 0/32 BH q < 0.05",
             ha="center", va="bottom", fontsize=4.5, style="italic", color="#4A525A")

    # ==========================================================================
    # Panel D: East-Asian OncoSG (n=169, 55% EGFR) Bulk QKI-RBM47 Proxy
    # ==========================================================================
    axD = fig.add_subplot(gs[1, 1])
    onco = pd.read_csv(os.path.join(RES_DIR, "verify1_oncosg_eastasian_replication.csv"))
    onco = onco[onco["Predictor"] == "QKI_minus_RBM47"].set_index("Outcome")
    p5a = pd.read_csv(os.path.join(P5_DIR, "patch5a_pericyte_no_notch3_sensitivity.csv"))
    p5a_o = p5a[p5a["Cohort"] == "OncoSG_EastAsian"].set_index("Pericyte_Def")
    inter_all = pd.read_csv(os.path.join(P5_DIR, "patch5b_interaction_models.csv"))
    it_o_egfr = inter_all[(inter_all["Cohort"] == "OncoSG_EastAsian") & (inter_all["Modifier"] == "Mut_EGFR")].set_index("Outcome")

    d_specs = [
        ("Pericyte_Strict", "Perivasc. strict (5g)", True),
        ("Pericyte_NoNOTCH3", "Perivasc. mural (3g)", True),
        ("PDGFRB", "PDGFRB", False),
        ("C1Q_Perivasc_TAM", "C1Q+ perivasc. TAM", False),
        ("MMP11_CAF", "MMP11+ CAF", False),
        ("CD8_T", "CD8+ T effector", False),
        ("DDR1", "DDR1 (epithelial)", False),
    ]
    d_specs = list(reversed(d_specs))
    axD.axvline(0, color=PALETTE["dark"], lw=0.65, ls="--")

    # Exact 8-outcome BH-FDR from frozen patch5b_interaction_models.csv (CD8 q=0.122, C1Q q=0.214)
    q_map_o = {k: float(it_o_egfr.loc[k, "FDR_Interaction"]) for k, _, _ in d_specs}
    assert abs(q_map_o["CD8_T"] - 0.1217) < 0.002 and abs(q_map_o["C1Q_Perivasc_TAM"] - 0.2136) < 0.002

    for i, (k, lbl, from_p5a) in enumerate(d_specs):
        r_all = p5a_o.loc[k] if from_p5a else onco.loc[k]
        b, lo, hi, pv = float(r_all["beta"]), float(r_all["ci_lo"]), float(r_all["ci_hi"]), float(r_all["p"])
        r_eg = it_o_egfr.loc[k]
        col = PALETTE["cold_b"] if (b > 0 and pv < 0.05) else (PALETTE["cold_a"] if (b < 0 and pv < 0.05) else PALETTE["neutral"])

        axD.errorbar(b, i + 0.16, xerr=[[b - lo], [hi - b]], fmt="s", color=col, ms=3.9, elinewidth=0.95, capsize=1.4, zorder=4)
        axD.scatter(r_eg["Beta_Main_WT"], i - 0.14, s=18, marker="o", color=PALETTE["hot"], zorder=5)
        axD.scatter(r_eg["Beta_Mut_Slope"], i - 0.14, s=18, marker="D", color=PALETTE["mural"], zorder=5)
        axD.plot([r_eg["Beta_Main_WT"], r_eg["Beta_Mut_Slope"]], [i - 0.14, i - 0.14], color=PALETTE["neutral"], lw=0.75, zorder=3)

        if k == "CD8_T":
            ptxt = f"P={fmt_p(pv)}\nP_int={float(r_eg['P_Interaction']):.4f} (q={q_map_o[k]:.3f})"
            axD.text(0.66, i, ptxt, va="center", ha="left", fontsize=4.15, color=PALETTE["dark"], linespacing=1.08)
        elif k == "C1Q_Perivasc_TAM":
            ptxt = f"P={fmt_p(pv)}\nP_int={float(r_eg['P_Interaction']):.3f} (q={q_map_o[k]:.3f})"
            axD.text(0.66, i, ptxt, va="center", ha="left", fontsize=4.15, color=col, fontweight="bold", linespacing=1.08)
        else:
            ptxt = f"P={fmt_p(pv)}" if pv < 0.05 else "NS"
            axD.text(0.66, i, ptxt, va="center", ha="left", fontsize=4.9,
                     color=col if pv < 0.05 else PALETTE["neutral"], fontweight="bold" if pv < 0.01 else "normal")

    axD.set_yticks(range(len(d_specs)))
    axD.set_yticklabels([x[1] for x in d_specs], fontsize=5.7)
    axD.set_ylim(-0.65, len(d_specs) + 1.40)
    axD.set_xlim(-0.56, 1.24)
    axD.set_xticks([-0.5, 0.0, 0.5])
    axD.spines["bottom"].set_bounds(-0.56, 0.64)
    axD.set_xlabel("Bulk QKI−RBM47 β (DNA Purity+TP53+EGFR+Clin)", x=0.04 / 1.80 + 0.30, fontsize=6.4)
    axD.set_title("OncoSG East-Asian proxy (n = 169, 55% EGFR)", pad=8, fontsize=7.0)
    leg_d = [
        plt.Line2D([0], [0], marker="s", color=PALETTE["cold_b"], lw=0.9, ms=3.5, label="Full cohort (95% CI)"),
        plt.Line2D([0], [0], marker="o", color=PALETTE["hot"], lw=0, ms=3.4, label="EGFR-WT (n=76) pt"),
        plt.Line2D([0], [0], marker="D", color=PALETTE["mural"], lw=0, ms=3.4, label="EGFR-Mut (n=93) pt"),
        plt.Line2D([0], [0], color=PALETTE["neutral"], lw=0.8, label="Subgroup point link (no CI)"),
    ]
    axD.legend(handles=leg_d, loc="upper left", ncol=2, columnspacing=0.45, fontsize=4.35,
               handletextpad=0.25, frameon=True, facecolor="white", framealpha=0.95, edgecolor="none")

    save_pub_figure(fig, "Figure2_External_Exon_Drivers_CrossAncestry", is_main=True, allow_notch3=False, max_height_170mm=185.0)


if __name__ == "__main__":
    main()
