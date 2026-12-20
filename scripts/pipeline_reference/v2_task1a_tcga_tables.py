#!/usr/bin/env python3
"""
Step 5A Task 1.1, 1.2, 1.4:
  - 1.1: v2_tcga_fig1cd_fig2c_s1c_rebuilt.csv
         * Fig1C: M1 Base for Rebuilt_30g, Rebuilt_eCLIP6g, Hist12g, CD44_Exon_v8_10_Loss x 8 outcomes
         * Fig1D: Rebuilt_30g, Rebuilt_eCLIP6g, Hist12g x M1/M2(+NNLS)/M3(+EST)/M3_EMT(+QKI+RBM47+NonOverlap_EMT)
         * Fig2C: Rebuilt_30g, Rebuilt_eCLIP6g, Hist12g x 5-Driver main effects + Axis x TP53 + Axis x EGFR (BH_FDR8)
         * SuppFigS1C: Matched TCGA n=187 (5-pattern histology) x M1_187..M4_187 x ALL 11 outcomes x 3 panels
  - 1.2: v2_crosslayer_concordance_b2.csv
         * TCGA (n=512 & n=486) + GSE81089 (n=108): Rebuilt_30g, Rebuilt_eCLIP6g, Hist12g vs Expression 3-state proxy
  - 1.4: v2_cptac_proteome_9053_full.csv.gz
         * Full 9,053 modeled proteins with exact mechanical Fig3A_Display_Tier fixing MCAM (P=0.00667)!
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
import gzip
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.metrics import roc_auc_score, cohen_kappa_score

warnings.filterwarnings("ignore")

PROJ_G = str(_REL_ROOT)
P4_DIR = os.path.join(PROJ_G, r"planA_phase2_audit\final_freeze\phase4_upstream_rebuild")
RES_DIR = os.path.join(PROJ_G, r"planA_phase2_audit\results")
V2_DIR = os.path.join(PROJ_G, r"planA_phase2_audit\final_freeze\final_v2_freeze")
E_ARCH = str(_REL_RAW / "archive_primary")
R3_DIR = str(_REL_RAW / "recount3_gse81089")
os.makedirs(V2_DIR, exist_ok=True)

EMT_MES = ["VIM", "ZEB1", "ZEB2", "SNAI1", "SNAI2", "TWIST1", "CDH2"]
EMT_EPI = ["CDH1", "OCLN", "CLDN4", "CLDN7", "DSP", "CRB3"]
ALL_30_GENES = [
    "CD44", "FGFR2", "ENAH", "FLNB", "NUMB", "CTNND1", "TJP1", "ADD3", "ITGA6", "MAP3K7",
    "ARHGEF11", "EXOC7", "FN1", "INSR", "KIF13A", "LRRFIP2", "MARK3", "MYO18A", "OSBPL8", "RALGPS2",
    "SCRIB", "SLK", "USO1", "EPB41L2", "PTK2", "TPM1", "CLSTN1", "MACF1", "SORBS1", "NF2",
]
OUT8 = {
    "Pericyte_Strict": ["RGS5", "PDGFRB", "ABCC9", "KCNJ8", "CSPG4"],
    "Pericyte_NoNOTCH3": ["PDGFRB", "MCAM", "CSPG4"],
    "PDGFRB": ["PDGFRB"],
    "C1Q_Perivasc_TAM": ["C1QA", "C1QB", "C1QC", "CD14", "CD163", "VSIG4", "MRC1", "CSF1R"],
    "MMP11_CAF": ["MMP11", "CTHRC1", "POSTN", "FAP", "COL11A1", "THBS2"],
    "DDR1": ["DDR1"],
    "CD8_T": ["CD8A", "CD8B", "CD3D", "CD3E", "GZMA", "GZMB", "PRF1", "IFNG"],
    "TLS_Bcell": ["CXCL13", "MS4A1", "CD19", "CD79A", "MZB1", "CCL19", "CCL21"],
}
OUT11 = {
    **OUT8,
    "RGS5": ["RGS5"],
    "SPP1_TAM": ["SPP1", "CD68", "CD163", "TREM2", "APOE", "MARCO"],
    "T_Exhaustion": ["PDCD1", "LAG3", "TIGIT", "HAVCR2", "CXCL13", "TOX", "ENTPD1"],
}


def zscore(s):
    s = pd.to_numeric(s, errors="coerce")
    sd = s.std(ddof=1)
    return (s - s.mean()) / sd if (pd.notna(sd) and sd > 0) else pd.Series(np.nan, index=s.index)


def mscore(expr, genes):
    pres = [g for g in genes if g in expr.index]
    return expr.loc[pres].apply(zscore, axis=1).mean(axis=0)


def fit_ols_vif(df, out, pred, covars):
    cols = [out, pred] + covars
    sub = df[cols].dropna().copy()
    n = len(sub)
    y = zscore(sub[out])
    cd = {c: zscore(sub[c]) for c in covars if sub[c].std() > 0}
    Xr = sm.add_constant(pd.DataFrame(cd, index=sub.index))
    Xf = Xr.copy()
    Xf[pred] = zscore(sub[pred])
    mr = sm.OLS(y, Xr).fit()
    mf = sm.OLS(y, Xf).fit()
    b, se = float(mf.params[pred]), float(mf.bse[pred])
    # Max VIF across non-constant design columns
    vals = Xf.values
    vifs = [float(variance_inflation_factor(vals, i)) for i in range(1, vals.shape[1])]
    pred_vif = float(variance_inflation_factor(vals, list(Xf.columns).index(pred)))
    return {
        "n": n, "beta": b, "se": se, "ci_lo": b - 1.96 * se, "ci_hi": b + 1.96 * se,
        "p": float(mf.pvalues[pred]), "delta_r2": float(mf.rsquared - mr.rsquared),
        "r2_full": float(mf.rsquared), "pred_VIF": pred_vif, "max_VIF": max(vifs) if vifs else np.nan,
    }


def fit_interaction(df, out, pred, mut_col, other_covs):
    cols = [out, pred, mut_col] + other_covs
    sub = df[cols].dropna().copy()
    n = len(sub)
    y = zscore(sub[out])
    x = zscore(sub[pred])
    m = sub[mut_col].astype(float)
    Xd = {pred: x, mut_col: m, "Interaction": x * m}
    for c in other_covs:
        if sub[c].std() > 0:
            Xd[c] = zscore(sub[c])
    X = sm.add_constant(pd.DataFrame(Xd, index=sub.index))
    mod = sm.OLS(y, X).fit()
    bw, bi, sei = float(mod.params[pred]), float(mod.params["Interaction"]), float(mod.bse["Interaction"])
    return {
        "n": n, "n_WT": int((m == 0).sum()), "n_Mut": int((m == 1).sum()),
        "beta": bi, "ci_lo": bi - 1.96 * sei, "ci_hi": bi + 1.96 * sei, "p": float(mod.pvalues["Interaction"]),
        "Beta_Main_WT": bw, "P_Main_WT": float(mod.pvalues[pred]), "Beta_Mut_Slope": bw + bi,
    }


def boot_auc_ci(y, s, n_boot=2000, seed=2026):
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    pidx = np.where(y == 1)[0]
    nidx = np.where(y == 0)[0]
    aucs = np.empty(n_boot)
    for b in range(n_boot):
        ix = np.concatenate([rng.choice(pidx, len(pidx), True), rng.choice(nidx, len(nidx), True)])
        aucs[b] = roc_auc_score(y[ix], s[ix])
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def build_tcga_master():
    tcga = pd.read_parquet(os.path.join(RES_DIR, "tcga_luad_phase2_master.parquet"))
    tcga_raw = os.path.join(E_ARCH, r"sc_visium_tcga\gse131907_tcga_luad_raw")
    hiseq = pd.read_csv(os.path.join(tcga_raw, "TCGA_LUAD_HiSeqV2.gz"), sep="\t", index_col=0)
    psi_full = pd.read_parquet(os.path.join(P4_DIR, "tcga_full_map", "tcga_luad_full30_psi_proxy.parquet"))
    reb = pd.read_csv(os.path.join(P4_DIR, "phase4_T1_rebuilt_selected_exons.csv"))
    scan_old = pd.read_csv(os.path.join(RES_DIR, "verify1b_tcga_regulon_exon_scan_eclip.csv"))
    hist12 = scan_old[(scan_old["Axis_FDR"] < 0.01) & (scan_old["Axis_beta"].abs() >= 0.15)].drop_duplicates("gene", keep="first")

    common = sorted(set(tcga.index) & set(psi_full.index) & set(hiseq.columns))
    df = tcga.loc[common].copy()
    expr = hiseq[common]

    # Drivers
    dmut = json.load(open(os.path.join(tcga_raw, "TCGA_LUAD_driver_mutations.json")))
    genes, samples = dmut["genes"], dmut["samples"]
    mk = [k for k in dmut if k not in ("genes", "samples")][0]
    mat = np.array(dmut[mk], dtype=float)
    mut_df = pd.DataFrame(mat.T if mat.shape == (len(genes), len(samples)) else mat, index=samples, columns=genes)
    df["Mut_TP53_Use"] = df["Mut_TP53"].fillna(mut_df["TP53"].reindex(common))
    for g in ["KRAS", "STK11", "KEAP1", "EGFR"]:
        df[f"Mut_{g}"] = mut_df[g].reindex(common)

    # Splicing panels
    df["Rebuilt_30g"] = pd.concat([(1.0 if r["Axis_beta"] > 0 else -1.0) * zscore(psi_full[r["probe"]]) for _, r in reb.iterrows()], axis=1).mean(axis=1)
    reb_ec = reb[reb["QKI_eCLIP_1kb"]]
    assert len(reb_ec) == 6
    df["Rebuilt_eCLIP6g"] = pd.concat([(1.0 if r["Axis_beta"] > 0 else -1.0) * zscore(psi_full[r["probe"]]) for _, r in reb_ec.iterrows()], axis=1).mean(axis=1)
    df["Hist12g"] = pd.concat([(1.0 if r["Axis_beta"] > 0 else -1.0) * zscore(psi_full[r["probe"]]) for _, r in hist12.iterrows()], axis=1).mean(axis=1)
    df["CD44_Exon_v8_10_Loss"] = -zscore(df["Exon_v8_10"])

    # Covariates & NonOverlap_EMT
    df["QKI"] = zscore(expr.loc["QKI"])
    df["RBM47"] = zscore(expr.loc["RBM47"])
    df["QKI_minus_RBM47"] = zscore(df["QKI"] - df["RBM47"])
    df["NonOverlap_EMT"] = zscore(mscore(expr, EMT_MES) - mscore(expr, EMT_EPI))
    non_epi = (1.0 - df["NNLS_Malignant_Epi"]).clip(lower=0.05)
    df["NNLS_StromalShare"] = (df["NNLS_CAF_Fibro"] + df["NNLS_Pericyte"] + df["NNLS_Endothelial"]) / non_epi
    est_str = mscore(expr, ["FAP", "COL1A1", "COL1A2", "COL3A1", "THY1", "PDGFRA", "PDGFRB", "DCN", "LUM", "VIM", "FN1", "ACTA2", "POSTN", "LOXL1", "MFAP5", "BGN", "SFRP2", "SPARC"])
    est_imm = mscore(expr, ["PTPRC", "CD3D", "CD3E", "CD2", "CD8A", "CD4", "CD19", "MS4A1", "CD68", "CD14", "TYROBP", "FCER1G", "CSF1R", "HLA-DRA", "LCP1", "ITGB2", "C1QA", "LYZ"])
    sp = (est_str - est_str.min()) / (est_str.max() - est_str.min() + 1e-12) + 0.05
    ip = (est_imm - est_imm.min()) / (est_imm.max() - est_imm.min() + 1e-12) + 0.05
    df["ESTIMATE_StromalShare"] = sp / (sp + ip)

    # All 11 outcomes + B2 proxy components
    for nm, gl in OUT11.items():
        df[nm] = mscore(expr, gl)
    df["cp_CD8"] = zscore(mscore(expr, ["CD8A", "CD8B", "CD3D", "CD3E", "GZMA", "GZMB", "PRF1", "IFNG", "CXCL9", "CXCL10", "STAT1"]))
    df["cp_Pericyte_NoNOTCH3"] = zscore(mscore(expr, ["PDGFRB", "MCAM", "CSPG4"]))
    df["cp_MMP11_CAF"] = zscore(mscore(expr, ["MMP11", "CTHRC1", "POSTN", "FAP", "COL11A1"]))
    df["cp_C1Q_TAM"] = zscore(mscore(expr, ["C1QA", "C1QB", "C1QC", "CD14", "CD163", "VSIG4"]))
    df["cp_Desert"] = zscore(pd.concat([zscore(expr.loc["RBM47"]), zscore(expr.loc["DDR1"])], axis=1).mean(axis=1))
    df["cp_Excluded"] = zscore(pd.concat([zscore(expr.loc["QKI"]), df["cp_Pericyte_NoNOTCH3"], df["cp_MMP11_CAF"], df["cp_C1Q_TAM"]], axis=1).mean(axis=1))
    df["cp_HotIndex_NoNOTCH3"] = zscore(df["cp_CD8"] - 0.5 * df["cp_Desert"] - 0.5 * df["cp_Excluded"])
    return df, expr


def task1_1_tcga_tables(df):
    print("=== [1.1] TCGA Fig1C / Fig1D / Fig2C / S1C (n=187, 11 outcomes) ===", flush=True)
    rows = []
    base = ["PanCan_ABSOLUTE_Purity", "Mut_TP53_Use", "Stage_High"]

    # Fig 1C: M1 Base, 4 predictors x 8 outcomes
    for pred in ["Rebuilt_30g", "Rebuilt_eCLIP6g", "Hist12g", "CD44_Exon_v8_10_Loss"]:
        tr = []
        for out in OUT8:
            r = fit_ols_vif(df, out, pred, base)
            tr.append({"Section": "Fig1C_M1_Division", "Model": "M1_Base_n486", "Predictor": pred, "Outcome": out, **r})
        tdf = pd.DataFrame(tr)
        tdf["BH_FDR"] = multipletests(tdf["p"], method="fdr_bh")[1]
        rows.extend(tdf.to_dict("records"))

    # Fig 1D: Parallel sensitivity M1, M2 (+NNLS), M3 (+ESTIMATE), M3_EMT (+QKI+RBM47+NonOverlap_EMT)
    d_models = [
        ("M1_Base", base),
        ("M2_NNLS_StromalShare", base + ["NNLS_StromalShare"]),
        ("M3_EST_StromalShare", base + ["ESTIMATE_StromalShare"]),
        ("M3_EMT_Split_NonOverlap", base + ["QKI", "RBM47", "NonOverlap_EMT"]),
    ]
    for pred in ["Rebuilt_30g", "Rebuilt_eCLIP6g", "Hist12g"]:
        m1_betas = {}
        for mname, covs in d_models:
            tr = []
            for out in OUT8:
                r = fit_ols_vif(df, out, pred, covs)
                if mname == "M1_Base":
                    m1_betas[out] = r["beta"]
                pct_ret = 100.0 * r["beta"] / m1_betas[out] if (m1_betas[out] and abs(m1_betas[out]) > 1e-9) else np.nan
                tr.append({"Section": "Fig1D_Deconfounding", "Model": mname, "Predictor": pred, "Outcome": out, "Pct_Retained_vs_M1": round(pct_ret, 1), **r})
            tdf = pd.DataFrame(tr)
            tdf["BH_FDR"] = multipletests(tdf["p"], method="fdr_bh")[1]
            rows.extend(tdf.to_dict("records"))

    # Fig 2C: 5-driver main effects + Axis x TP53 + Axis x EGFR
    cov_5d = ["PanCan_ABSOLUTE_Purity", "Stage_High", "Mut_TP53_Use", "Mut_KRAS", "Mut_STK11", "Mut_KEAP1", "Mut_EGFR"]
    for pred in ["Rebuilt_30g", "Rebuilt_eCLIP6g", "Hist12g"]:
        tr = []
        for out in OUT8:
            r = fit_ols_vif(df, out, pred, cov_5d)
            tr.append({"Section": "Fig2C_5Driver_Main", "Model": "M5_5Drivers", "Predictor": pred, "Outcome": out, **r})
        tdf = pd.DataFrame(tr)
        tdf["BH_FDR"] = multipletests(tdf["p"], method="fdr_bh")[1]
        rows.extend(tdf.to_dict("records"))

        for drv, others in [
            ("Mut_TP53_Use", ["PanCan_ABSOLUTE_Purity", "Stage_High", "Mut_KRAS", "Mut_STK11", "Mut_KEAP1", "Mut_EGFR"]),
            ("Mut_EGFR", ["PanCan_ABSOLUTE_Purity", "Stage_High", "Mut_TP53_Use", "Mut_KRAS", "Mut_STK11", "Mut_KEAP1"]),
        ]:
            tr_i = []
            for out in OUT8:
                ri = fit_interaction(df, out, pred, drv, others)
                tr_i.append({"Section": f"Fig2C_Interaction_{drv}", "Model": f"Axis_x_{drv}", "Predictor": pred, "Outcome": out, **ri})
            tdf_i = pd.DataFrame(tr_i)
            tdf_i["BH_FDR"] = multipletests(tdf_i["p"], method="fdr_bh")[1]
            rows.extend(tdf_i.to_dict("records"))

    # SuppFig S1C: Matched n=187 (5-pattern histology) x M1_187..M4_187 x ALL 11 outcomes x 3 panels!
    hist_cols = ["Hist_Solid", "Hist_Acinar", "Hist_Papillary", "Hist_Micropapillary"]
    sub187 = df.dropna(subset=base + ["NNLS_StromalShare", "ESTIMATE_StromalShare"] + hist_cols).copy()
    print(f"  Matched 5-pattern histology subset n = {len(sub187)}", flush=True)
    assert len(sub187) == 187, f"Expected 187 histology-matched TCGA samples, got {len(sub187)}"
    s1c_models = [
        ("M1_Base_n187", base),
        ("M2_NNLS_n187", base + ["NNLS_StromalShare"]),
        ("M3_EST_n187", base + ["ESTIMATE_StromalShare"]),
        ("M4_Both_5Hist_n187", base + ["NNLS_StromalShare", "ESTIMATE_StromalShare"] + hist_cols),
    ]
    for pred in ["Rebuilt_30g", "Rebuilt_eCLIP6g", "Hist12g"]:
        m1_b = {}
        for mname, covs in s1c_models:
            tr = []
            for out in OUT11:
                r = fit_ols_vif(sub187, out, pred, covs)
                if mname == "M1_Base_n187":
                    m1_b[out] = r["beta"]
                pct_ret = 100.0 * r["beta"] / m1_b[out] if (m1_b[out] and abs(m1_b[out]) > 1e-9) else np.nan
                tr.append({"Section": "SuppFigS1C_n187_11Out", "Model": mname, "Predictor": pred, "Outcome": out, "Pct_Retained_vs_M1": round(pct_ret, 1), **r})
            tdf = pd.DataFrame(tr)
            tdf["BH_FDR"] = multipletests(tdf["p"], method="fdr_bh")[1]
            rows.extend(tdf.to_dict("records"))

    out_df = pd.DataFrame(rows)
    out_p = os.path.join(V2_DIR, "v2_tcga_fig1cd_fig2c_s1c_rebuilt.csv")
    out_df.to_csv(out_p, index=False, encoding="utf-8-sig")
    print(f"  [SAVED] {out_p} ({len(out_df)} rows)", flush=True)
    return out_df


def compute_b2_rows(cohort_label, df_in, score_col):
    sub = df_in.dropna(subset=[score_col, "cp_HotIndex_NoNOTCH3", "cp_Desert", "cp_Excluded"]).copy()
    cut = float(sub["cp_HotIndex_NoNOTCH3"].quantile(2.0 / 3.0))
    sub["State3"] = ["Hot" if r["cp_HotIndex_NoNOTCH3"] >= cut else ("Cold_A" if r["cp_Desert"] >= r["cp_Excluded"] else "Cold_B") for _, r in sub.iterrows()]
    cold = sub[sub["State3"].isin(["Cold_A", "Cold_B"])].copy()
    y_cold = (cold["State3"] == "Cold_B").astype(int).values
    s_cold = cold[score_col].values
    auc = float(roc_auc_score(y_cold, s_cold))
    alo, ahi = boot_auc_ci(y_cold, s_cold, n_boot=2000, seed=2026)
    ex_minus_des = sub["cp_Excluded"] - sub["cp_Desert"]
    rho_all, p_all = stats.spearmanr(sub[score_col], ex_minus_des)
    rho_c, p_c = stats.spearmanr(cold[score_col], cold["cp_Excluded"] - cold["cp_Desert"])
    rho_h, p_h = stats.spearmanr(sub[score_col], sub["cp_HotIndex_NoNOTCH3"])
    rows = []
    for clbl, thr in [("Median_Split", float(np.median(s_cold))), ("Zero_Split", 0.0)]:
        pred = (s_cold >= thr).astype(int)
        tn = int(((y_cold == 0) & (pred == 0)).sum())
        fp = int(((y_cold == 0) & (pred == 1)).sum())
        fn = int(((y_cold == 1) & (pred == 0)).sum())
        tp = int(((y_cold == 1) & (pred == 1)).sum())
        agree = 100.0 * (tn + tp) / len(y_cold)
        kap = float(cohen_kappa_score(y_cold, pred))
        od, pf = stats.fisher_exact([[tp, fn], [fp, tn]])
        se = np.sqrt(1.0 / max(tp, 0.5) + 1.0 / max(fn, 0.5) + 1.0 / max(fp, 0.5) + 1.0 / max(tn, 0.5))
        rows.append({
            "Cohort": cohort_label, "Panel": score_col, "Metric_or_Cut": clbl,
            "n_Total": len(sub), "n_Hot": int((sub["State3"] == "Hot").sum()),
            "n_Cold": len(cold), "n_ColdA": int((y_cold == 0).sum()), "n_ColdB": int((y_cold == 1).sum()),
            "Threshold": round(thr, 4), "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "Agreement_Pct": round(agree, 2), "Cohens_Kappa": round(kap, 4),
            "Fisher_OR": round(float(od), 3), "OR_CI95": f"[{np.exp(np.log(max(od,1e-9))-1.96*se):.2f},{np.exp(np.log(max(od,1e-9))+1.96*se):.2f}]",
            "Fisher_P": float(pf), "ROC_AUC_ColdB": round(auc, 4), "AUC_CI95": f"[{alo:.4f},{ahi:.4f}]",
            "Rho_All_ExclMinusDes": round(float(rho_all), 4), "P_All_ExclMinusDes": float(p_all),
            "Rho_Cold_ExclMinusDes": round(float(rho_c), 4), "P_Cold_ExclMinusDes": float(p_c),
            "Rho_All_HotIndex": round(float(rho_h), 4), "P_All_HotIndex": float(p_h),
        })
    return rows


def task1_2_b2_concordance(tcga_df):
    print("\n=== [1.2] B2 Cross-Layer Concordance (TCGA n=512/486 + GSE81089 n=108) ===", flush=True)
    b2_rows = []
    # TCGA 512 & 486
    t486 = tcga_df.dropna(subset=["PanCan_ABSOLUTE_Purity", "Mut_TP53_Use", "Stage_High"]).copy()
    for lbl, sub in [("TCGA_LUAD_All512", tcga_df), ("TCGA_LUAD_Comp486", t486)]:
        for pcol in ["Rebuilt_30g", "Rebuilt_eCLIP6g", "Hist12g"]:
            b2_rows.extend(compute_b2_rows(lbl, sub, pcol))

    # GSE81089 n=108 from Phase 4 caches (read-only!)
    md = pd.read_csv(os.path.join(R3_DIR, "sra.sra.SRP074349.MD.gz"), sep="\t", low_memory=False)
    qc = pd.read_csv(os.path.join(R3_DIR, "sra.recount_qc.SRP074349.MD.gz"), sep="\t", low_memory=False)
    attrs = pd.DataFrame([dict(p.split(";;", 1) for p in str(s).split("|") if ";;" in p) for s in md["sample_attributes"]])
    md = pd.concat([md[["external_id", "sample_acc"]], attrs], axis=1)
    qc_map = qc.set_index("external_id")
    auc_col = "bc_auc.all_bx" if "bc_auc.all_bx" in qc_map.columns else [c for c in qc_map.columns if "auc" in c.lower()][0]
    md["auc"] = pd.to_numeric(qc_map.reindex(md["external_id"])[auc_col].values, errors="coerce")
    luad_md = md[(md["source_name"] == "Human NSCLC tissue") & (md["histology"] == "2")].copy()
    luad_samps = sorted(luad_md["sample_acc"].unique())
    assert len(luad_samps) == 108
    srr_by = luad_md.groupby("sample_acc")["external_id"].apply(list).to_dict()
    lib_scale = (luad_md.groupby("sample_acc")["auc"].sum().reindex(luad_samps) / 1e9).clip(lower=1e-3)

    # Parse gene_sums for proxy genes
    pgs = sorted(set(["QKI", "RBM47", "DDR1", "PDGFRB", "MCAM", "CSPG4", "MMP11", "CTHRC1", "POSTN", "FAP", "COL11A1",
                      "C1QA", "C1QB", "C1QC", "CD14", "CD163", "VSIG4",
                      "CD8A", "CD8B", "CD3D", "CD3E", "GZMA", "GZMB", "PRF1", "IFNG", "CXCL9", "CXCL10", "STAT1"] + ALL_30_GENES))
    sym2gid, gid2len = {}, {}
    with gzip.open(os.path.join(R3_DIR, "human.gene_sums.G026.gtf.gz"), "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            ps = line.rstrip("\n").split("\t")
            if len(ps) < 9:
                continue
            mg = re.search(r'gene_name "([^"]+)"', ps[8])
            if not mg or mg.group(1) not in pgs:
                continue
            mid = re.search(r'gene_id "([^"]+)"', ps[8])
            if mid:
                sym2gid[mg.group(1)] = mid.group(1)
                gid2len[mid.group(1)] = max(int(ps[4]) - int(ps[3]) + 1, 1)
    gid2sym = {v: k for k, v in sym2gid.items()}
    gs_rows = {}
    with gzip.open(os.path.join(R3_DIR, "sra.gene_sums.SRP074349.G026.gz"), "rt") as f:
        for line in f:
            if line.startswith("##"):
                continue
            srr_cols_g = line.rstrip("\n").split("\t")[1:]
            break
        for line in f:
            ti = line.find("\t")
            gid = line[:ti]
            if gid in gid2sym:
                gs_rows[gid2sym[gid]] = np.fromstring(line[ti + 1:], sep="\t", dtype=np.float64)
    gs = pd.DataFrame(gs_rows, index=srr_cols_g).T
    gp = pd.DataFrame({sa: gs[[c for c in srr_by[sa] if c in gs.columns]].sum(axis=1) for sa in luad_samps}, index=gs.index)
    lkb = pd.Series({g: gid2len[sym2gid[g]] / 1000.0 for g in gp.index})
    gex = np.log2(gp.div(lkb, axis=0).div(lib_scale, axis=1).clip(lower=0) + 1.0)

    # Load exons (cached 12g + Phase 4 18g) & coordinates
    coords = pd.read_csv(os.path.join(P4_DIR, "phase4_T1_rebuilt_exon_coordinates.csv"))
    ex12 = pd.read_parquet(os.path.join(R3_DIR, "gse81089_12regulon_exons_raw.parquet"))
    ex18 = pd.read_parquet(os.path.join(P4_DIR, "gse81089_full30", "gse81089_new18regulon_exons_raw.parquet"))
    ex_all = pd.concat([ex12, ex18], ignore_index=True).drop_duplicates("coord_key", keep="first")
    # Build gene mapping from GTF
    reg_gids = {g: sym2gid[g] for g in ALL_30_GENES if g in sym2gid}
    id2sym = {v: k for k, v in reg_gids.items()}
    erows = []
    with gzip.open(os.path.join(R3_DIR, "human.exon_sums.G026.gtf.gz"), "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            ps = line.rstrip("\n").split("\t")
            if len(ps) >= 9:
                mid = re.search(r'gene_id "([^"]+)"', ps[8])
                if mid and mid.group(1) in id2sym:
                    erows.append({"gene": id2sym[mid.group(1)], "coord_key": f"{ps[0]}|{ps[3]}|{ps[4]}|{ps[6]}", "len": int(ps[4]) - int(ps[3]) + 1})
    egtf = pd.DataFrame(erows).drop_duplicates("coord_key", keep="first")
    em = egtf.merge(ex_all.drop(columns=["gtf_row_idx"]), on="coord_key", how="inner")
    ep = np.zeros((len(em), len(luad_samps)))
    for j, sa in enumerate(luad_samps):
        cols = [c for c in srr_by[sa] if c in em.columns]
        ep[:, j] = em[cols].values.sum(axis=1)
    elog = pd.DataFrame(np.log2(np.maximum((ep / (em["len"].values[:, None] / 1000.0)) / lib_scale.values[None, :], 0.0) + 1.0), index=em["coord_key"].values, columns=luad_samps)
    epsi = pd.DataFrame(index=em["coord_key"].values, columns=luad_samps, dtype=float)
    for g, grp in em.groupby("gene"):
        ks = grp["coord_key"].values
        epsi.loc[ks] = elog.loc[ks].sub(elog.loc[ks].median(axis=0), axis=1)

    gdf = pd.DataFrame(index=luad_samps)
    gdf["cp_CD8"] = zscore(mscore(gex, ["CD8A", "CD8B", "CD3D", "CD3E", "GZMA", "GZMB", "PRF1", "IFNG", "CXCL9", "CXCL10", "STAT1"]))
    gdf["cp_Pericyte_NoNOTCH3"] = zscore(mscore(gex, ["PDGFRB", "MCAM", "CSPG4"]))
    gdf["cp_MMP11_CAF"] = zscore(mscore(gex, ["MMP11", "CTHRC1", "POSTN", "FAP", "COL11A1"]))
    gdf["cp_C1Q_TAM"] = zscore(mscore(gex, ["C1QA", "C1QB", "C1QC", "CD14", "CD163", "VSIG4"]))
    gdf["cp_Desert"] = zscore(pd.concat([zscore(gex.loc["RBM47"]), zscore(gex.loc["DDR1"])], axis=1).mean(axis=1))
    gdf["cp_Excluded"] = zscore(pd.concat([zscore(gex.loc["QKI"]), gdf["cp_Pericyte_NoNOTCH3"], gdf["cp_MMP11_CAF"], gdf["cp_C1Q_TAM"]], axis=1).mean(axis=1))
    gdf["cp_HotIndex_NoNOTCH3"] = zscore(gdf["cp_CD8"] - 0.5 * gdf["cp_Desert"] - 0.5 * gdf["cp_Excluded"])

    def key_from_g026(s):
        # chr11:57815915-57816001:+ -> chr11|57815915|57816001|+
        m = re.match(r"([^:]+):(\d+)-(\d+):([+-])", str(s))
        return f"{m.group(1)}|{m.group(2)}|{m.group(3)}|{m.group(4)}"

    for pnl_name, sub_c in [
        ("Rebuilt_30g", coords[coords["Panel"] == "REBUILT"]),
        ("Rebuilt_eCLIP6g", coords[(coords["Panel"] == "REBUILT") & (coords["eCLIP_1kb"] == True)]),
        ("Hist12g", coords[coords["Panel"] == "HIST12"]),
    ]:
        comps = [float(r["tcga_sign"]) * zscore(epsi.loc[key_from_g026(r["G026_Coord38"])]) for _, r in sub_c.iterrows()]
        gdf[pnl_name] = pd.concat(comps, axis=1).mean(axis=1)
        b2_rows.extend(compute_b2_rows("GSE81089_n108", gdf, pnl_name))

    b2_df = pd.DataFrame(b2_rows)
    b2_p = os.path.join(V2_DIR, "v2_crosslayer_concordance_b2.csv")
    b2_df.to_csv(b2_p, index=False, encoding="utf-8-sig")
    print(f"  [SAVED] {b2_p} ({len(b2_df)} rows)", flush=True)
    print(b2_df[b2_df["Metric_or_Cut"] == "Zero_Split"][["Cohort", "Panel", "n_Total", "n_Cold", "ROC_AUC_ColdB", "AUC_CI95", "Agreement_Pct", "Cohens_Kappa", "Rho_All_ExclMinusDes"]].to_string(index=False))
    return b2_df


def task1_4_cptac_9053():
    print("\n=== [1.4] CPTAC-3 Full 9,053 Proteome + MCAM Label Fix ===", flush=True)
    pw = pd.read_csv(os.path.join(RES_DIR, "verify2_cptac_proteome_wide_scan.csv"))
    assert len(pw) == 9053, f"Expected 9053 proteins, got {len(pw)}"
    pw["Fig3A_Display_Tier"] = np.where(
        pw["Axis_FDR"] < 0.05, "Proteome_FDR_lt_0.05",
        np.where(pw["Axis_P"] < 0.05, "Nominal_P_lt_0.05_FDR_ge_0.05", "Reference_NS_P_ge_0.05")
    )
    bad = int(((pw["Axis_P"] < 0.05) & (pw["Fig3A_Display_Tier"] == "Reference_NS_P_ge_0.05")).sum())
    assert bad == 0, f"Found {bad} proteins with P<0.05 mislabeled NS!"
    mcam = pw[pw["Protein"] == "MCAM"].iloc[0]
    assert mcam["Fig3A_Display_Tier"] == "Nominal_P_lt_0.05_FDR_ge_0.05", f"MCAM wrong tier: {mcam['Fig3A_Display_Tier']}"
    out_p = os.path.join(V2_DIR, "v2_cptac_proteome_9053_full.csv.gz")
    pw.to_csv(out_p, index=False, compression="gzip")
    vc = pw["Fig3A_Display_Tier"].value_counts().to_dict()
    print(f"  [SAVED] {out_p} | counts={vc} | MCAM={mcam['Fig3A_Display_Tier']} (P={mcam['Axis_P']:.5f}, FDR={mcam['Axis_FDR']:.4f})", flush=True)


def main():
    tcga_df, _ = build_tcga_master()
    t1 = task1_1_tcga_tables(tcga_df)
    task1_2_b2_concordance(tcga_df)
    task1_4_cptac_9053()
    print("\n=== KEY Fig2C 5-DRIVER INTERACTION SUMMARY (Rebuilt_30g vs Rebuilt_eCLIP6g) ===")
    fi = t1[t1["Section"].str.startswith("Fig2C_Interaction_") & t1["Predictor"].isin(["Rebuilt_30g", "Rebuilt_eCLIP6g"])]
    print(fi[fi["p"] < 0.05][["Section", "Predictor", "Outcome", "beta", "ci_lo", "ci_hi", "p", "BH_FDR"]].to_string(index=False))
    print(f"  Total interaction tests <0.05 (of {len(fi)}): {int((fi['p']<0.05).sum())} | BH_FDR<0.05: {int((fi['BH_FDR']<0.05).sum())}")


if __name__ == "__main__":
    main()
