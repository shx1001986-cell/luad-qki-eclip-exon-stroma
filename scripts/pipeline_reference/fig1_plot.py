#!/usr/bin/env python3
"""
Figure 1: Single-Cell Lineage Audit, Full 30-Gene QKI Causal Program & TME/EMT Deconfounding
Step 5B v2 refresh (visually polished after round-1 inspection):
  - Panel A: GSE131907 tLung UMI lineage audit (neutral wording, RGS5 7.7% Epi callout, aligned A/B tops).
  - Panel B1: Full 30-gene HepG2-expressed (n=28 TPM>=1; 19 variable dPSI!=0) QKI KD dPSI (pp) vs TCGA QKI beta,
              all 6 eCLIP-direct (<=52 bp) + LRRFIP2/TJP1 outliers labeled cleanly with zero collisions.
  - Panel B2: 6 eCLIP-direct exons (<=52 bp) HepG2 NT CTRL vs QKI KD PSI (%) dumbbell plot with replicate dots
              (n=2/group, descriptive df=2; NEVER labeled 'Paired'), clean legend & footer spacing.
  - Panel C: TCGA-LUAD (n=486, M1 Base) division of labor (Rebuilt_30g, Rebuilt_eCLIP6g, CD44 v8-10 loss).
  - Panel D: Parallel TCGA deconfounding (M1->M2->M3->M3_EMT), matching Panel C row order (fixed!).
"""

import os
import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from plot_style import (
    PALETTE, LINEAGE_COLORS, FIG_WIDTH_IN, MM_TO_IN,
    E_EXT, P1_RES, P5_DIR, P4_DIR, V2_DIR,
    apply_pub_style, load_lockfile, fmt_p, save_pub_figure,
)


def compute_hepg2_replicate_psi(eclip6_df):
    enc_dir = os.path.join(E_EXT, "encode_qki_rbm47")
    tx_cache = os.path.join(P4_DIR, "tcga_full_map", "regulon_rebuilt_grch37_tx_exons.json")
    with open(tx_cache, "r", encoding="utf-8") as f:
        tx_data = json.load(f)

    def _load_tsv(fn):
        df = pd.read_csv(os.path.join(enc_dir, fn), sep="\t", usecols=["transcript_id", "TPM"])
        df["enst"] = df["transcript_id"].astype(str).str.split(".").str[0]
        return df.groupby("enst")["TPM"].sum()

    ctrl1 = _load_tsv("QKI_HepG2_CTRL_rep1_ENCFF831BTU.tsv")
    ctrl2 = _load_tsv("QKI_HepG2_CTRL_rep2_ENCFF780VRE.tsv")
    kd1 = _load_tsv("QKI_HepG2_KD_rep1_ENCFF439BOJ.tsv")
    kd2 = _load_tsv("QKI_HepG2_KD_rep2_ENCFF515HON.tsv")

    out = []
    for _, r in eclip6_df.iterrows():
        g = r["gene"]
        coords = r["probe"].split(":")[1]
        s0, e0 = map(int, coords.split("-"))
        js = tx_data[g]
        inc_tx, exc_tx = [], []
        for tr in js["Transcript"]:
            tid = tr["id"].split(".")[0]
            exs = tr.get("Exon", [])
            if not exs:
                continue
            if min(ex["start"] for ex in exs) > s0 or max(ex["end"] for ex in exs) < e0:
                continue
            hit = any(
                max(ex["start"], s0) <= min(ex["end"], e0)
                and (min(ex["end"], e0) - max(ex["start"], s0) + 1) >= 0.5 * (e0 - s0 + 1)
                for ex in exs
            )
            (inc_tx if hit else exc_tx).append(tid)

        def _psi(ser):
            ti = float(ser.reindex(inc_tx).fillna(0).sum())
            te = float(ser.reindex(exc_tx).fillna(0).sum())
            return 100.0 * ti / (ti + te) if (ti + te) > 0 else np.nan

        pc1, pc2, pk1, pk2 = _psi(ctrl1), _psi(ctrl2), _psi(kd1), _psi(kd2)
        dpsi = 0.5 * (pk1 + pk2) - 0.5 * (pc1 + pc2)
        assert abs(dpsi - float(r["Delta_PSI_pp"])) < 0.02, f"Replicate dPSI mismatch for {g}"
        out.append({
            "gene": g,
            "dist_bp": int(round(float(r["QKI_eCLIP_MinDist_bp"]))),
            "pc1": pc1, "pc2": pc2, "pk1": pk1, "pk2": pk2,
            "ctrl_mean": 0.5 * (pc1 + pc2), "kd_mean": 0.5 * (pk1 + pk2),
            "dpsi_pp": float(r["Delta_PSI_pp"]),
            "p_df2": float(r["Rep_ttest_P_df2"]),
            "concordant": bool(r["Dir_Concordant_QKI"]),
        })
    return pd.DataFrame(out)


def main():
    apply_pub_style()
    _ = load_lockfile()

    fig = plt.figure(figsize=(FIG_WIDTH_IN, 192.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[1.00, 1.06], width_ratios=[0.96, 1.24],
        left=0.145, right=0.975, top=0.902, bottom=0.118,
        wspace=0.40, hspace=0.58,
    )

    # Crisp aligned figure-level panel letters (zero collision with titles!)
    fig.text(0.012, 0.962, "A", fontsize=10.0, fontweight="bold", color=PALETTE["dark"], ha="left", va="top")
    fig.text(0.450, 0.962, "B", fontsize=10.0, fontweight="bold", color=PALETTE["dark"], ha="left", va="top")
    fig.text(0.012, 0.482, "C", fontsize=10.0, fontweight="bold", color=PALETTE["dark"], ha="left", va="top")
    fig.text(0.450, 0.482, "D", fontsize=10.0, fontweight="bold", color=PALETTE["dark"], ha="left", va="top")

    # ==========================================================================
    # Panel A: GSE131907 tLung Single-Cell Lineage UMI Share
    # ==========================================================================
    axA = fig.add_subplot(gs[0, 0])
    umi_main = pd.read_csv(os.path.join(P1_RES, "audit3_gse131907_tlung_lineage_umi_share.csv")).set_index("Gene")
    umi_p5a = pd.read_csv(os.path.join(P5_DIR, "patch5a_gse131907_pericyte_marker_umi_specificity.csv"))
    umi_p5a = umi_p5a[umi_p5a["Scope"] == "tLung_Primary_LUAD"].set_index("Gene")

    genes_a = ["QKI", "CD44", "SPP1", "NOTCH3", None, "DDR1", "PDGFRB", "RGS5", "MMP11"]
    y_pos, y_lbls, rows_a = [], [], []
    cur_y = 0.0
    for g in reversed(genes_a):
        if g is None:
            cur_y += 0.95
            continue
        r = umi_main.loc[g]
        epi = float(r["Epi_UMI_Pct"])
        mye = float(r["Myeloid_UMI_Pct"])
        fib = float(r["Fibro_UMI_Pct"])
        endo = float(r["Endo_UMI_Pct"])
        lym = float(r["Tcell_UMI_Pct"] + r["Bcell_UMI_Pct"] + r["NK_UMI_Pct"])
        oth = max(0.0, 100.0 - (epi + mye + fib + endo + lym))
        if g in umi_p5a.index:
            rp = umi_p5a.loc[g]
            epi = float(rp["UMI_Pct_Epithelial"])
            mye = float(rp["UMI_Pct_Myeloid"])
            fib = float(rp["UMI_Pct_Pericyte"] + rp["UMI_Pct_Fibro_NonPeri"])
            endo = float(rp["UMI_Pct_Endothelial"])
            lym = float(rp["UMI_Pct_Lymphocyte"])
            oth = max(0.0, 100.0 - (epi + mye + fib + endo + lym))
        rows_a.append((cur_y, g, epi, mye, fib, endo, lym, oth))
        y_pos.append(cur_y)
        y_lbls.append(g)
        cur_y += 1.0

    cats = ["Epithelial", "Myeloid", "Fibro_Mural", "Endothelial", "Lymphoid", "Other"]
    cat_labels = ["Epithelial", "Myeloid", "CAF / Mural", "Endothelial", "Lymphoid", "Other (Mast/Unk)"]
    for y, g, epi, mye, fib, endo, lym, oth in rows_a:
        vals = [epi, mye, fib, endo, lym, oth]
        left = 0.0
        for cname, val in zip(cats, vals):
            axA.barh(y, val, left=left, height=0.66, color=LINEAGE_COLORS[cname], edgecolor="white", linewidth=0.35)
            if val >= 22.0:
                axA.text(left + val / 2.0, y, f"{val:.1f}%", ha="center", va="center",
                         fontsize=5.3, color="white", fontweight="bold")
            left += val
        if g == "NOTCH3":
            axA.text(102.5, y, f"{epi:.1f}% Epi", ha="left", va="center", fontsize=5.3, color=PALETTE["cold_b"], fontweight="bold")
        elif g == "CD44":
            cd44_imm = mye + lym
            assert abs(cd44_imm - 77.9) < 0.15
            axA.text(102.5, y, f"{cd44_imm:.1f}% Imm", ha="left", va="center", fontsize=5.3, color=PALETTE["cold_b"])
        elif g == "QKI":
            axA.text(102.5, y, f"{mye:.1f}% Mye", ha="left", va="center", fontsize=5.3, color=PALETTE["cold_b"])
        elif g in ("PDGFRB", "RGS5"):
            axA.text(102.5, y, f"{epi:.1f}% Epi", ha="left", va="center", fontsize=5.3, color=PALETTE["mural"], fontweight="bold")

    axA.axhline(3.97, color=PALETTE["dark"], linestyle="--", linewidth=0.6, alpha=0.6, xmin=0.0, xmax=100.0 / 132.0)
    axA.text(1.8, 4.08, "High non-tumor UMI share", fontsize=5.0, style="italic", color=PALETTE["cold_b"], va="bottom")
    axA.text(1.8, 3.84, "Low-epithelial / NOTCH3-free stromal", fontsize=4.75, style="italic", color=PALETTE["cold_a"], va="top")

    axA.set_yticks(y_pos)
    axA.set_yticklabels(y_lbls, fontsize=6.4, fontweight="bold")
    axA.set_xlim(0, 132)
    axA.set_xticks([0, 25, 50, 75, 100])
    axA.spines["bottom"].set_bounds(0, 100)
    axA.set_xlabel("Share of primary LUAD UMIs (%)", x=100.0 / 264.0, fontsize=6.8)
    axA.set_title("Single-cell UMI lineage audit (tLung)", pad=26, fontsize=7.5)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=LINEAGE_COLORS[c], edgecolor="none") for c in cats]
    axA.legend(handles, cat_labels, loc="upper center", bbox_to_anchor=(0.45, 1.14),
               ncol=3, columnspacing=0.52, handlelength=0.75, handletextpad=0.26, fontsize=4.8)

    # ==========================================================================
    # Panel B: Full 30-Gene ENCODE HepG2 QKI Dual-Causal Validation
    # ==========================================================================
    gsB = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 1], width_ratios=[1.12, 1.08], wspace=0.43)
    axB1 = fig.add_subplot(gsB[0, 0])
    axB2 = fig.add_subplot(gsB[0, 1])

    kd = pd.read_csv(os.path.join(P4_DIR, "phase4_T1_rebuilt_hepg2_kd.csv"))
    with open(os.path.join(P4_DIR, "phase4_T1_summary.json"), "r", encoding="utf-8") as f:
        t1_sum = json.load(f)

    kd_exp = kd[kd["HepG2_Mean_TPM"] >= 1.0].copy()
    kd_var = kd_exp[kd_exp["Delta_PSI_pp"] != 0.0].copy()
    kd_con = kd_exp[kd_exp["Delta_PSI_pp"] == 0.0].copy()
    assert len(kd_exp) == 28 and len(kd_var) == 19

    rho_28, p_28 = stats.spearmanr(kd_exp["TCGA_QKI_beta"], kd_exp["Delta_PSI_pp"])
    rho_19, p_19 = stats.spearmanr(kd_var["TCGA_QKI_beta"], kd_var["Delta_PSI_pp"])

    xv, yv = kd_exp["TCGA_QKI_beta"].values, kd_exp["Delta_PSI_pp"].values
    sl, ic = np.polyfit(xv, yv, 1)
    xs = np.linspace(xv.min() - 0.06, xv.max() + 0.06, 80)
    axB1.axhline(0, color=PALETTE["neutral_light"], lw=0.7, ls="--", zorder=1)
    axB1.axvline(0, color=PALETTE["neutral_light"], lw=0.7, ls="--", zorder=1)
    axB1.plot(xs, sl * xs + ic, color=PALETTE["dark"], lw=0.85, alpha=0.65, zorder=2)

    ec6 = kd_exp[kd_exp["QKI_eCLIP_1kb"]].copy()
    assert len(ec6) == 6
    var_non = kd_var[~kd_var["QKI_eCLIP_1kb"]]

    axB1.scatter(kd_con["TCGA_QKI_beta"], kd_con["Delta_PSI_pp"], s=14, facecolors="white",
                 edgecolors=PALETTE["neutral"], lw=0.6, zorder=2, label="Const. (n=9)")
    axB1.scatter(var_non["TCGA_QKI_beta"], var_non["Delta_PSI_pp"], s=19, color=PALETTE["cold_a"],
                 edgecolor="white", lw=0.35, zorder=3, label="Var. indirect (n=13)")
    axB1.scatter(ec6["TCGA_QKI_beta"], ec6["Delta_PSI_pp"], s=34, marker="D", color=PALETTE["eclip"],
                 edgecolor=PALETTE["dark"], lw=0.6, zorder=5, label="eCLIP-direct (n=6)")

    # Well-separated callout positions with zero diamond/legend overlap!
    b1_ann = {
        "ADD3": (-0.72, 35.0, "left"),
        "CTNND1": (-0.72, 25.2, "left"),
        "SLK": (-0.30, 19.2, "left"),
        "FLNB": (0.04, 11.8, "left"),
        "MARK3": (0.53, -6.2, "right"),
        "MYO18A": (0.53, -30.5, "right"),
    }
    for _, r in ec6.iterrows():
        g = r["gene"]
        tx, ty, ha = b1_ann[g]
        d_bp = int(round(float(r["QKI_eCLIP_MinDist_bp"])))
        axB1.annotate(
            f"{g} ({d_bp} bp)", (r["TCGA_QKI_beta"], r["Delta_PSI_pp"]),
            xytext=(tx, ty), textcoords="data", ha=ha, va="center",
            fontsize=4.5, fontweight="bold", color=PALETTE["dark"],
            arrowprops=dict(arrowstyle="-", color=PALETTE["neutral"], lw=0.45, shrinkA=1.2, shrinkB=3.0),
            zorder=6,
        )
    for g_out, (tx, ty, ha) in {"LRRFIP2": (0.28, -42.5, "right"), "TJP1": (-0.28, -28.0, "right")}.items():
        ro = kd_exp[kd_exp["gene"] == g_out].iloc[0]
        axB1.annotate(
            g_out, (ro["TCGA_QKI_beta"], ro["Delta_PSI_pp"]),
            xytext=(tx, ty), textcoords="data", ha=ha, va="center",
            fontsize=4.2, color="#4B545C",
            arrowprops=dict(arrowstyle="-", color=PALETTE["neutral"], lw=0.40, shrinkA=1.0, shrinkB=2.5),
            zorder=5,
        )

    axB1.set_xlim(-0.75, 0.57)
    axB1.set_ylim(-47.0, 39.0)
    axB1.set_yticks([-40, -20, 0, 20])
    axB1.text(
        0.97, 0.97,
        f"Var. (n=19): ρ={rho_19:+.3f}\nP={fmt_p(p_19)}\nExp. (n=28): ρ={rho_28:+.3f}\nP={fmt_p(p_28)}",
        transform=axB1.transAxes, ha="right", va="top", fontsize=4.35, linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PALETTE["neutral_light"], lw=0.55),
    )
    axB1.set_xlabel("TCGA-LUAD QKI exon β", fontsize=6.6)
    axB1.set_ylabel("HepG2 QKI KD ΔPSI (pp)", fontsize=6.6)
    axB1.set_title("QKI KD vs TCGA (30-gene universe)", fontsize=7.0, pad=8)
    axB1.legend(loc="lower left", fontsize=4.15, handletextpad=0.20, borderaxespad=0.18,
                frameon=True, facecolor="white", framealpha=0.95, edgecolor="none")

    # B2: Horizontal dumbbell / replicate dot plot for 6 eCLIP-direct exons (<=52 bp)
    rep_df = compute_hepg2_replicate_psi(ec6)
    rep_df = rep_df.sort_values("dpsi_pp", ascending=True).reset_index(drop=True)
    y6 = np.arange(len(rep_df))
    for i, r in rep_df.iterrows():
        axB2.plot([r["ctrl_mean"], r["kd_mean"]], [i, i], color=PALETTE["neutral"], lw=1.0, zorder=2)
        c_kd = PALETTE["cold_b"] if r["dpsi_pp"] > 0 else PALETTE["cold_a"]
        axB2.scatter([r["pc1"], r["pc2"]], [i + 0.13, i - 0.13], s=14, color=PALETTE["cold_a"],
                     alpha=0.82, edgecolor="white", lw=0.35, zorder=4)
        axB2.scatter([r["pk1"], r["pk2"]], [i + 0.13, i - 0.13], s=14, color=PALETTE["eclip"],
                     alpha=0.92, edgecolor=PALETTE["dark"], lw=0.4, zorder=5)
        axB2.plot([r["ctrl_mean"], r["ctrl_mean"]], [i - 0.22, i + 0.22], color=PALETTE["cold_a"], lw=1.25, zorder=4)
        axB2.plot([r["kd_mean"], r["kd_mean"]], [i - 0.22, i + 0.22], color=c_kd, lw=1.25, zorder=6)
        pv = r["p_df2"]
        p_s = f"P={pv:.4f}" if pv < 0.01 else (f"P={pv:.3f}" if pv < 0.05 else f"P={pv:.2f}")
        axB2.text(47.2, i, f"{r['dpsi_pp']:+.1f} pp\n{p_s}", va="center", ha="left",
                  fontsize=4.5, color=PALETTE["dark"], linespacing=1.06,
                  fontweight="bold" if pv < 0.05 else "normal")

    axB2.set_yticks(y6)
    axB2.set_yticklabels([f"{r['gene']} ({int(r['dist_bp'])} bp)" for _, r in rep_df.iterrows()],
                         fontsize=5.15, fontweight="bold")
    axB2.set_xlim(-2.0, 70.5)
    axB2.set_xticks([0, 15, 30, 45])
    axB2.set_ylim(-1.25, len(rep_df) + 2.25)
    axB2.spines["bottom"].set_bounds(0, 45)
    axB2.set_xlabel("Exon inclusion PSI (%)", x=22.5 / 72.5, fontsize=6.6)
    axB2.set_title("6 eCLIP-direct (≤52 bp gap)", fontsize=6.5, pad=8)

    or_1e4 = float(t1_sum["eclip_1kb_fdr1e4_OR"])
    p_1e4 = float(t1_sum["eclip_1kb_fdr1e4_P"])
    or_001 = float(t1_sum["eclip_1kb_fdr001_OR"])
    p_001 = float(t1_sum["eclip_1kb_fdr001_P"])
    n_var_ex = int(t1_sum["variable_exons_full"])
    axB2.text(
        0.50, 0.985,
        f"eCLIP (±1 kb, {n_var_ex} var. exons):\nFDR<1e-4: OR = {or_1e4:.2f}, P = {fmt_p(p_1e4)}\n"
        f"FDR<0.01: OR = {or_001:.2f}, P = {p_001:.3f}",
        transform=axB2.transAxes, ha="center", va="top", fontsize=4.15, color=PALETTE["dark"], linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.16", fc=PALETTE["eclip_light"], ec=PALETTE["eclip"], lw=0.5),
    )
    leg_b2 = [
        plt.Line2D([0], [0], marker="o", color="none", mfc=PALETTE["cold_a"], mec="white", ms=3.5, label="NT CTRL (n=2)"),
        plt.Line2D([0], [0], marker="o", color="none", mfc=PALETTE["eclip"], mec=PALETTE["dark"], mew=0.4, ms=3.5, label="QKI KD (n=2)"),
    ]
    axB2.legend(handles=leg_b2, loc="upper left", bbox_to_anchor=(-0.02, 0.78), ncol=2,
                columnspacing=0.45, handletextpad=0.22, fontsize=4.2, frameon=False)
    axB2.text(0.50, 0.025, "6/6 concordant (descriptive df = 2)", transform=axB2.transAxes,
              ha="center", va="bottom", fontsize=4.2, style="italic", color="#555E66")

    # ==========================================================================
    # Panel C: TCGA-LUAD (n=486, M1 Base) Rebuilt_30g vs Rebuilt_eCLIP6g vs CD44 v8-10 loss
    # ==========================================================================
    axC = fig.add_subplot(gs[1, 0])
    tc = pd.read_csv(os.path.join(V2_DIR, "v2_tcga_fig1cd_fig2c_s1c_rebuilt.csv"))
    f1c = tc[tc["Section"] == "Fig1C_M1_Division"].copy()
    r30 = f1c[f1c["Predictor"] == "Rebuilt_30g"].set_index("Outcome")
    re6 = f1c[f1c["Predictor"] == "Rebuilt_eCLIP6g"].set_index("Outcome")
    rcd = f1c[f1c["Predictor"] == "CD44_Exon_v8_10_Loss"].set_index("Outcome")

    c_specs = [
        ("Pericyte_Strict", "Perivascular strict (5g)"),
        ("Pericyte_NoNOTCH3", "Perivascular mural (3g)"),
        ("PDGFRB", "PDGFRB"),
        ("C1Q_Perivasc_TAM", "C1Q+ perivasc. TAM"),
        ("MMP11_CAF", "MMP11+ CAF"),
        ("DDR1", "DDR1 (epithelial)"),
        ("CD8_T", "CD8+ T effector"),
        ("TLS_Bcell", "TLS / B cell"),
    ]
    c_specs = list(reversed(c_specs))  # bottom=TLS_Bcell (idx 0), top=Pericyte_Strict (idx 7)

    assert float(rcd.loc["DDR1", "beta"]) < 0 and float(rcd.loc["PDGFRB", "beta"]) > 0 and float(rcd.loc["CD8_T", "beta"]) > 0

    axC.axvline(0, color=PALETTE["dark"], lw=0.6, ls="--", zorder=1)
    p_styles = [
        ("Rebuilt_30g", r30, PALETTE["cold_b"], "s", 0.23),
        ("Rebuilt_eCLIP6g", re6, PALETTE["eclip"], "D", 0.00),
        ("CD44_Exon_v8_10_Loss", rcd, PALETTE["cold_a"], "o", -0.23),
    ]
    for pkey, dfp, col, mk, off in p_styles:
        for i, (k, _) in enumerate(c_specs):
            rw = dfp.loc[k]
            b, lo, hi = float(rw["beta"]), float(rw["ci_lo"]), float(rw["ci_hi"])
            axC.errorbar(b, i + off, xerr=[[b - lo], [hi - b]], fmt=mk, color=col,
                         mec=PALETTE["dark"] if pkey == "Rebuilt_eCLIP6g" else "none", mew=0.4,
                         ms=3.2 if pkey == "Rebuilt_eCLIP6g" else 3.3, elinewidth=0.80, capsize=1.2, zorder=4)

    for i, (k, _) in enumerate(c_specs):
        cands = [("30g", r30.loc[k]), ("e6", re6.loc[k]), ("CD44", rcd.loc[k])]
        dom_n, dom_r = max(cands, key=lambda x: abs(float(x[1]["beta"])))
        dr2 = float(dom_r["delta_r2"]) * 100.0
        col_d = PALETTE["cold_b"] if dom_n == "30g" else ("#9C6B00" if dom_n == "e6" else PALETTE["cold_a"])
        axC.text(0.57, i, f"{dr2:.1f}%", va="center", ha="left", fontsize=4.9, color=col_d, fontweight="bold")

    axC.text(0.56, len(c_specs) - 0.35, "Top ΔR²", fontsize=4.8, fontweight="bold", color=PALETTE["dark"], ha="left")
    axC.set_yticks(range(len(c_specs)))
    axC.set_yticklabels([x[1] for x in c_specs], fontsize=5.8)
    axC.set_ylim(-0.68, len(c_specs) + 1.05)
    axC.set_xlim(-0.56, 0.72)
    axC.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
    axC.set_xlabel("Standardized β (95% CI; PanCan Abs+TP53+Stage)", fontsize=6.4)
    axC.set_title("Exon-program division (TCGA, n=486)", pad=9, fontsize=7.2)
    leg_c = [
        plt.Line2D([0], [0], marker="s", color=PALETTE["cold_b"], lw=0.85, ms=3.4, label="Rebuilt_30g"),
        plt.Line2D([0], [0], marker="D", color=PALETTE["eclip"], mec=PALETTE["dark"], mew=0.4, lw=0.85, ms=3.3, label="Rebuilt_eCLIP6g"),
        plt.Line2D([0], [0], marker="o", color=PALETTE["cold_a"], lw=0.85, ms=3.4, label="CD44 v8-10 loss"),
    ]
    axC.legend(handles=leg_c, loc="upper left", ncol=2, columnspacing=0.45, fontsize=4.45,
               handletextpad=0.22, borderaxespad=0.20, frameon=True, facecolor="white", framealpha=0.95, edgecolor="none")
    axC.text(0.50, -0.23, "In-sample TCGA n = 486 upper-bound; ΔR² for largest |β|",
             transform=axC.transAxes, ha="center", va="top", fontsize=4.6, style="italic", color="#555E66")

    # ==========================================================================
    # Panel D: Parallel Deconfounding M1 -> M2 -> M3 -> M3_EMT (MATCHES Panel C order!)
    # ==========================================================================
    gsD = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], width_ratios=[1.0, 1.0], wspace=0.14)
    axD1 = fig.add_subplot(gsD[0, 0])
    axD2 = fig.add_subplot(gsD[0, 1], sharey=axD1)

    f1d = tc[tc["Section"] == "Fig1D_Deconfounding"].copy()
    m_defs = [
        ("M1_Base", "M1: Base", PALETTE["neutral"], "o", 0.27),
        ("M2_NNLS_StromalShare", "M2: +NNLS Str.", PALETTE["cold_b"], "s", 0.09),
        ("M3_EST_StromalShare", "M3_Ratio: +18g ratio*", PALETTE["mural"], "^", -0.09),
        ("M3_EMT_Split_NonOverlap", "M3_EMT (+QKI/RBM47/EMT)", PALETTE["hot"], "D", -0.27),
    ]
    # EXACT same order as Panel C (idx 0 = TLS_Bcell, idx 2 = DDR1, idx 5..7 = PDGFRB/NoNOTCH3/Strict!)
    d_specs = list(c_specs)
    assert d_specs[5][0] == "PDGFRB" and d_specs[6][0] == "Pericyte_NoNOTCH3" and d_specs[7][0] == "Pericyte_Strict"
    assert d_specs[2][0] == "DDR1"

    for ax_sub, pred, stitle in [(axD1, "Rebuilt_eCLIP6g", "Rebuilt_eCLIP6g (direct)"), (axD2, "Rebuilt_30g", "Rebuilt_30g (full)")]:
        sub_p = f1d[f1d["Predictor"] == pred]
        ax_sub.axvline(0, color=PALETTE["dark"], lw=0.6, ls="--", zorder=1)
        ax_sub.axhspan(4.52, 7.48, color=PALETTE["mural_light"], alpha=0.40, zorder=0)
        for mkey, mlbl, mc, mk, off in m_defs:
            sub_m = sub_p[sub_p["Model"] == mkey].set_index("Outcome")
            for i, (k, _) in enumerate(d_specs):
                rw = sub_m.loc[k]
                b, lo, hi = float(rw["beta"]), float(rw["ci_lo"]), float(rw["ci_hi"])
                ax_sub.errorbar(
                    b, i + off, xerr=[[b - lo], [hi - b]], fmt=mk, color=mc,
                    mec=PALETTE["dark"] if mkey == "M3_EMT_Split_NonOverlap" else "none", mew=0.35,
                    ms=2.85 if mkey == "M3_EMT_Split_NonOverlap" else 2.75,
                    elinewidth=0.72, capsize=1.05, zorder=4,
                )
        ax_sub.set_xlim(-0.58, 0.62)
        ax_sub.set_xticks([-0.4, 0.0, 0.4])
        ax_sub.set_title(stitle, fontsize=6.4, pad=5)
        ax_sub.tick_params(axis="x", labelsize=5.9)

    axD1.set_yticks(range(len(d_specs)))
    axD1.set_yticklabels([x[1] for x in d_specs], fontsize=5.6)
    axD1.set_ylim(-0.68, len(d_specs) + 0.52)
    plt.setp(axD2.get_yticklabels(), visible=False)
    axD2.tick_params(axis="y", length=0)

    # Dynamic DDR1 M3_EMT flip annotations right on row index 2 (DDR1!)
    ddr_e6 = float(f1d[(f1d["Predictor"] == "Rebuilt_eCLIP6g") & (f1d["Model"] == "M3_EMT_Split_NonOverlap") & (f1d["Outcome"] == "DDR1")]["beta"].iloc[0])
    ddr_30 = float(f1d[(f1d["Predictor"] == "Rebuilt_30g") & (f1d["Model"] == "M3_EMT_Split_NonOverlap") & (f1d["Outcome"] == "DDR1")]["beta"].iloc[0])
    axD1.annotate("flip +", xy=(ddr_e6, 2 - 0.27), xytext=(0.30, 1.38),
                  fontsize=4.4, fontweight="bold", color=PALETTE["hot"],
                  arrowprops=dict(arrowstyle="->", color=PALETTE["hot"], lw=0.45, shrinkA=1, shrinkB=2.5))
    axD2.annotate("flip +", xy=(ddr_30, 2 - 0.27), xytext=(0.36, 1.38),
                  fontsize=4.4, fontweight="bold", color=PALETTE["hot"],
                  arrowprops=dict(arrowstyle="->", color=PALETTE["hot"], lw=0.45, shrinkA=1, shrinkB=2.5))

    # Clean non-overlapping header above sub-titles & legend well below X tick labels!
    fig.text(0.732, 0.464, "Residual TME & EMT-collinearity control (TCGA, n=486)",
             ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=PALETTE["dark"])
    leg_d = [
        plt.Line2D([0], [0], marker=mk, color=mc, mec=PALETTE["dark"] if mkey == "M3_EMT_Split_NonOverlap" else "none",
                   mew=0.35, lw=0.8, ms=3.2, label=mlbl)
        for mkey, mlbl, mc, mk, _ in m_defs
    ]
    fig.legend(handles=leg_d, loc="lower center", bbox_to_anchor=(0.732, 0.032), ncol=2,
               columnspacing=0.95, fontsize=4.6, handletextpad=0.28, frameon=False)
    fig.text(0.732, 0.008, "Std. β (95% CI); shaded = 3 mural rows in M3_EMT | *M3_Ratio: custom 18g (+0.05; incl. PDGFRB)",
             ha="center", va="bottom", fontsize=4.35, style="italic", color="#4A525A")

    save_pub_figure(fig, "Figure1_Splicing_Causality_Deconfounding", is_main=True, allow_notch3=True, max_height_170mm=185.0)


if __name__ == "__main__":
    main()
