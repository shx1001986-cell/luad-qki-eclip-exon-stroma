#!/usr/bin/env python3
"""
Phase 4 Task 4:
  1. Fix Fig3B same-model paired difference CI (delta_beta = beta_NoNOTCH3 - beta_3g_legacy AND beta_2g - beta_3g_legacy)
     across TCGA-LUAD M1/M2 (n=486), OncoSG (n=169), CPTAC-3 Proteome (n=109), and Visium 6-NN (n=10,823 TumorSpots / 8 slides / 6 pts).
     Guarantees point estimate strictly lies inside its paired 95% CI!
  2. Fix Drop-P10 random-effects non-identifiability: refit all 13 spatial tests (9 core + 4 eliminated)
     with single-level random intercept Y ~ X + Epi_Score + (1 | Patient_ID) after dropping P10 (5 pts / 5 slides).
  3. Export all 6 individual patient slopes + 6-patient summary (one-sample t-test & Wilcoxon signed-rank test).
  4. Toroidal lattice shift sensitivity: 4,176 valid shifts (>=50% patient weight) vs 221 all-8-slide valid shifts (exact 6-NN, seed=2026).

Output: phase4_upstream_rebuild/phase4_T4_visium_paired_diff_and_patient_level.csv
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
import sys
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

PROJ_G = str(_REL_ROOT)
P0_DIR = os.path.join(PROJ_G, r"planA_phase2_audit\final_freeze\phase0_chatgpt_audit")
P5_DIR = os.path.join(PROJ_G, r"planA_phase2_audit\final_freeze\patch5")
RES_DIR = os.path.join(PROJ_G, r"planA_phase2_audit\results")
OUT_DIR = os.path.join(PROJ_G, r"planA_phase2_audit\final_freeze\phase4_upstream_rebuild")
E_EXT = str(_REL_RAW / "ext_cohorts")
E_ARCH = str(_REL_RAW / "archive_primary")
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, P0_DIR)
import phase0_A1_visium_6nn_rerun as v6


def zscore(s):
    s = pd.to_numeric(s, errors="coerce")
    sd = s.std(ddof=1)
    if pd.isna(sd) or sd == 0:
        return pd.Series(np.nan, index=s.index)
    return (s - s.mean()) / sd


def fit_ols_paired_diff(df, y_a, y_b, pred, covars, n_boot=2000, seed=2026):
    """Same-sample, same-model OLS for Y_A, Y_B, and exact Y_diff = z(Y_A) - z(Y_B)."""
    cols = [y_a, y_b, pred] + covars
    sub = df[cols].dropna().copy()
    n = len(sub)
    za = zscore(sub[y_a]).values
    zb = zscore(sub[y_b]).values
    zd = za - zb
    xp = zscore(sub[pred]).values
    c_cols = [zscore(sub[c]).values for c in covars if sub[c].std() > 0]
    X = np.column_stack([np.ones(n), xp] + c_cols)
    def ols_b_se(yv):
        m = sm.OLS(yv, X).fit()
        return float(m.params[1]), float(m.bse[1]), float(m.pvalues[1])
    ba, sea, pa = ols_b_se(za)
    bb, seb, pb = ols_b_se(zb)
    bd, sed, pd_ = ols_b_se(zd)
    # Exact algebraic identity check
    assert abs(bd - (ba - bb)) < 1e-10, f"Diff identity failed: {bd} vs {ba-bb}"
    ci_lo, ci_hi = bd - 1.96 * sed, bd + 1.96 * sed
    assert ci_lo <= bd <= ci_hi
    # Paired bootstrap CI
    rng = np.random.default_rng(seed)
    bvals = np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.integers(0, n, n)
        Xk = X[idx]
        try:
            beta_k = np.linalg.lstsq(Xk, zd[idx], rcond=None)[0]
            bvals[k] = beta_k[1]
        except Exception:
            bvals[k] = np.nan
    blo, bhi = float(np.nanpercentile(bvals, 2.5)), float(np.nanpercentile(bvals, 97.5))
    return {
        "n": n, "beta_A": round(ba, 4), "P_A": pa, "beta_B_3gLegacy": round(bb, 4), "P_B": pb,
        "Delta_beta_A_minus_B": round(bd, 4),
        "OLS_SE": round(sed, 4), "CI95_lo": round(ci_lo, 4), "CI95_hi": round(ci_hi, 4),
        "P_Diff": pd_, "Boot95_lo": round(blo, 4), "Boot95_hi": round(bhi, 4),
        "Point_In_CI": bool((ci_lo <= bd <= ci_hi) and (blo <= bd <= bhi)),
    }


def load_visium_with_core2_core3():
    """Extend v6.load_all_slides_6nn() by adding Pericyte_Core2, Pericyte_Core3_WithNOTCH3, and their 6-NN NB1s."""
    # Re-use v6.GENES (already contains PDGFRB, MCAM, CSPG4, NOTCH3, RGS5, ABCC9, KCNJ8!)
    all_both = v6.load_all_slides_6nn()
    all_both["Pericyte_Core2"] = all_both[["PDGFRB", "MCAM"]].mean(axis=1)
    all_both["Pericyte_Core3_WithNOTCH3"] = all_both[["PDGFRB", "MCAM", "NOTCH3"]].mean(axis=1)
    all_both["NB1_Pericyte_Core2"] = np.nan
    all_both["NB1_Pericyte_Core3_WithNOTCH3"] = np.nan
    all_both["NB1_NOTCH3"] = np.nan
    for sid, idx in all_both.groupby("Slide_ID").groups.items():
        sdf = all_both.loc[idx]
        c_um = np.column_stack([sdf["array_col"].values * 50.0, sdf["array_row"].values * 86.6025403784])
        nbs6 = cKDTree(c_um).query_ball_point(c_um, r=105.0)
        assert max(len(nb) - 1 for nb in nbs6) <= 6
        for col in ["Pericyte_Core2", "Pericyte_Core3_WithNOTCH3", "NOTCH3"]:
            vals = sdf[col].values
            nb_vals = np.array([np.mean([vals[j] for j in nb if j != i]) if len(nb) > 1 else np.nan for i, nb in enumerate(nbs6)])
            all_both.loc[idx, f"NB1_{col}"] = nb_vals
    return all_both


def fit_lmm_single_patient(use_df, y_col, x_col):
    """Single-level random intercept Y ~ X + Epi + (1 | Patient_ID)."""
    d = use_df[[y_col, x_col, "Epi_Score", "Patient_ID"]].dropna().copy()
    d["Y"] = zscore(d[y_col])
    d["X"] = zscore(d[x_col])
    d["Epi"] = zscore(d["Epi_Score"])
    d["Patient_ID"] = d["Patient_ID"].astype(str)
    m = None
    for meth in ["lbfgs", "powell", "bfgs"]:
        try:
            cand = smf.mixedlm("Y ~ X + Epi", d, groups=d["Patient_ID"], re_formula="1").fit(reml=True, method=meth)
            if np.isfinite(cand.fe_params["X"]) and np.isfinite(cand.bse_fe["X"]) and cand.bse_fe["X"] > 0:
                m = cand
                break
        except Exception:
            continue
    b = float(m.fe_params["X"])
    se = float(m.bse_fe["X"])
    return len(d), b, se, b - 1.96 * se, b + 1.96 * se, float(m.pvalues["X"])


def fit_lmm_nested(use_df, y_col, x_col):
    d = use_df[[y_col, x_col, "Epi_Score", "Patient_ID", "Slide_ID"]].dropna().copy()
    d["Y"] = zscore(d[y_col])
    d["X"] = zscore(d[x_col])
    d["Epi"] = zscore(d["Epi_Score"])
    d["Patient_ID"] = d["Patient_ID"].astype(str)
    d["Slide_ID"] = d["Slide_ID"].astype(str)
    m = None
    for meth in ["lbfgs", "powell", "bfgs"]:
        try:
            cand = smf.mixedlm("Y ~ X + Epi", d, groups=d["Patient_ID"], re_formula="1", vc_formula={"Slide": "0 + C(Slide_ID)"}).fit(reml=True, method=meth)
            if np.isfinite(cand.fe_params["X"]) and np.isfinite(cand.bse_fe["X"]) and cand.bse_fe["X"] > 0:
                m = cand
                break
        except Exception:
            continue
    b = float(m.fe_params["X"])
    se = float(m.bse_fe["X"])
    return len(d), b, se, b - 1.96 * se, b + 1.96 * se, float(m.pvalues["X"])


def fit_patient_slope(pdf, y_col, x_col):
    """Per-patient slope adjusted for Epi_Score (+ Slide FE if patient has >1 slide, i.e., P10)."""
    d = pdf[[y_col, x_col, "Epi_Score", "Slide_ID"]].dropna().copy()
    y = zscore(d[y_col]).values
    x = zscore(d[x_col]).values
    e = zscore(d["Epi_Score"]).values
    if d["Slide_ID"].nunique() > 1:
        dummies = pd.get_dummies(d["Slide_ID"], drop_first=True, dtype=float).values
        X = np.column_stack([np.ones(len(d)), x, e, dummies])
    else:
        X = np.column_stack([np.ones(len(d)), x, e])
    m = sm.OLS(y, X).fit()
    return len(d), float(m.params[1]), float(m.bse[1]), float(m.pvalues[1])


def part1_fig3b_paired_diffs(all_both):
    rows = []
    print("=== [4-1] Fig3B Same-Model Paired Differences Across All 4 Platforms ===", flush=True)

    # A. TCGA-LUAD (n=486)
    tcga = pd.read_parquet(os.path.join(RES_DIR, "tcga_luad_phase2_master.parquet"))
    sp_dir = os.path.join(E_EXT, "tcga_splicing_xena_regulon")
    ex_df = pd.read_parquet(os.path.join(sp_dir, "tcga_luad_30gene_exons_hg19.parquet"))
    meta_df = pd.read_csv(os.path.join(sp_dir, "tcga_luad_30gene_exons_meta.csv"))
    scan = pd.read_csv(os.path.join(RES_DIR, "verify1b_tcga_regulon_exon_scan_eclip.csv"))
    hiseq = pd.read_csv(os.path.join(E_ARCH, r"sc_visium_tcga\gse131907_tcga_luad_raw\TCGA_LUAD_HiSeqV2.gz"), sep="\t", index_col=0)
    common = sorted(set(tcga.index) & set(ex_df.index) & set(hiseq.columns))
    tcga = tcga.loc[common].copy()
    ex_df = ex_df.loc[common]
    expr = hiseq[common]
    psi_df = pd.DataFrame(index=common)
    for g, grp in meta_df.groupby("gene"):
        prs = [p for p in grp["probe"] if p in ex_df.columns]
        if len(prs) < 3:
            continue
        sub = ex_df[prs]
        gmed = sub.median(axis=1)
        for p in prs:
            if sub[p].std() > 0.25 and (sub[p] > 0.5).mean() > 0.2:
                psi_df[p] = sub[p] - gmed
    best12 = scan[(scan["Axis_FDR"] < 0.01) & (scan["Axis_beta"].abs() >= 0.15)].drop_duplicates("gene", keep="first")
    tcga["MultiExon_12g"] = pd.concat([(1.0 if r["Axis_beta"] > 0 else -1.0) * zscore(psi_df[r["probe"]]) for _, r in best12.iterrows()], axis=1).mean(axis=1)
    non_epi = (1.0 - tcga["NNLS_Malignant_Epi"]).clip(lower=0.05)
    tcga["Stromal_Share_in_TME"] = (tcga["NNLS_CAF_Fibro"] + tcga["NNLS_Pericyte"] + tcga["NNLS_Endothelial"]) / non_epi
    for nm, gl in [("Core2", ["PDGFRB", "MCAM"]), ("NoNOTCH3", ["PDGFRB", "MCAM", "CSPG4"]), ("Core3_Legacy", ["PDGFRB", "MCAM", "NOTCH3"])]:
        tcga[nm] = expr.loc[gl].apply(zscore, axis=1).mean(axis=0)
    for mname, covs in [("M1_Base", ["PanCan_ABSOLUTE_Purity", "Mut_TP53", "Stage_High"]), ("M2_Plus_StromalShare", ["PanCan_ABSOLUTE_Purity", "Mut_TP53", "Stage_High", "Stromal_Share_in_TME"])]:
        for cmp_a in ["Core2", "NoNOTCH3"]:
            r = fit_ols_paired_diff(tcga, cmp_a, "Core3_Legacy", "MultiExon_12g", covs)
            rows.append({"Section": "Fig3B_PairedDiff", "Platform": f"TCGA_LUAD_{mname}", "Test": f"{cmp_a}_minus_Core3Legacy", "Predictor": "MultiExon_12g", **r})

    # B. OncoSG (n=169)
    odir = os.path.join(E_EXT, r"luad_oncosg_2020\luad_oncosg_2020")
    cs = pd.read_csv(os.path.join(odir, "data_clinical_sample.txt"), sep="\t", comment="#")
    cp = pd.read_csv(os.path.join(odir, "data_clinical_patient.txt"), sep="\t", comment="#")
    clin = cs.merge(cp, on="PATIENT_ID", how="left").set_index("SAMPLE_ID")
    mrna = pd.read_csv(os.path.join(odir, "data_mrna_seq_v2_rsem_zscores_ref_all_samples.txt"), sep="\t", low_memory=False)
    scols = [c for c in mrna.columns if c not in ("Hugo_Symbol", "Entrez_Gene_Id")]
    oex = mrna[scols].apply(pd.to_numeric, errors="coerce")
    oex.index = mrna["Hugo_Symbol"].astype(str)
    oex = oex[~oex.index.duplicated(keep="first")]
    mut = pd.read_csv(os.path.join(odir, "data_mutations.txt"), sep="\t", low_memory=False, comment="#")
    nonsyn = mut[mut["Variant_Classification"] != "Silent"]
    mt = set(nonsyn.loc[nonsyn["Hugo_Symbol"] == "TP53", "Tumor_Sample_Barcode"])
    me = set(nonsyn.loc[nonsyn["Hugo_Symbol"] == "EGFR", "Tumor_Sample_Barcode"])
    osamps = sorted(set(oex.columns) & set(clin.index))
    odf = pd.DataFrame(index=osamps)
    odf["DNA_Purity"] = pd.to_numeric(clin.loc[osamps, "PURITY"], errors="coerce")
    odf["Mut_TP53"] = [1.0 if s in mt else 0.0 for s in osamps]
    odf["Mut_EGFR"] = [1.0 if s in me else 0.0 for s in osamps]
    odf["Hist_Solid"] = clin.loc[osamps, "ADENOCARCINOMA_SUBTYPE_WHO2015"].astype(str).str.contains("Solid", case=False, na=False).astype(float)
    odf["Stage_High"] = clin.loc[osamps, "STAGE"].astype(str).str.upper().str.contains("III|IV|3|4", regex=True, na=False).astype(float)
    odf["QKI_minus_RBM47"] = zscore(oex.loc["QKI", osamps]) - zscore(oex.loc["RBM47", osamps])
    for nm, gl in [("Core2", ["PDGFRB", "MCAM"]), ("NoNOTCH3", ["PDGFRB", "MCAM", "CSPG4"]), ("Core3_Legacy", ["PDGFRB", "MCAM", "NOTCH3"])]:
        odf[nm] = oex.loc[gl, osamps].apply(zscore, axis=1).mean(axis=0)
    for cmp_a in ["Core2", "NoNOTCH3"]:
        r = fit_ols_paired_diff(odf, cmp_a, "Core3_Legacy", "QKI_minus_RBM47", ["DNA_Purity", "Mut_TP53", "Mut_EGFR", "Hist_Solid", "Stage_High"])
        rows.append({"Section": "Fig3B_PairedDiff", "Platform": "OncoSG_EastAsian", "Test": f"{cmp_a}_minus_Core3Legacy", "Predictor": "QKI_minus_RBM47", **r})

    # C. CPTAC-3 Proteome (n=109)
    cdir = os.path.join(E_EXT, r"luad_cptac_2020\luad_cptac_2020")
    pdf_raw = pd.read_csv(os.path.join(cdir, "data_protein_quantification.txt"), sep="\t", low_memory=False)
    pcols = [c for c in pdf_raw.columns[1:] if c != "Entrez_Gene_Id"]
    pmat = pdf_raw[pcols].apply(pd.to_numeric, errors="coerce")
    pmat.index = pdf_raw[pdf_raw.columns[0]].astype(str).str.split("|").str[0].str.strip()
    if pmat.index.duplicated().any():
        pmat["_nn"] = pmat.notna().sum(axis=1); pmat["_v"] = pmat.var(axis=1, skipna=True).fillna(0)
        pmat = pmat.sort_values(["_nn", "_v"], ascending=False)
        pmat = pmat[~pmat.index.duplicated(keep="first")].drop(columns=["_nn", "_v"])
    ccs = pd.read_csv(os.path.join(cdir, "data_clinical_sample.txt"), sep="\t", comment="#")
    ccp = pd.read_csv(os.path.join(cdir, "data_clinical_patient.txt"), sep="\t", comment="#")
    cclin = ccs.merge(ccp, on="PATIENT_ID", how="left").set_index("SAMPLE_ID")
    csamps = [c for c in pmat.columns if c in cclin.index]
    cdf = pd.DataFrame(index=csamps)
    cdf["TSNET_Purity"] = pd.to_numeric(cclin.loc[csamps, "TSNET PURITY"], errors="coerce")
    cdf["ESTIMATE_Purity"] = pd.to_numeric(cclin.loc[csamps, "TUMOR_PURITY_BYESTIMATE_RNASEQ"], errors="coerce")
    cdf["Mut_TP53"] = pd.to_numeric(cclin.loc[csamps, "TP53_MUTATION_STATUS"], errors="coerce")
    cdf["Hist_Solid"] = (cclin.loc[csamps, "DOMINANT_HISTOLOGICAL_SUBTYPE"].astype(str).str.lower() == "solid").astype(float)
    cdf["P_Splicing_Axis"] = zscore(pmat.loc["QKI", csamps]) - zscore(pmat.loc["RBM47", csamps])
    for nm, gl in [("Core2", ["PDGFRB", "MCAM"]), ("NoNOTCH3", ["PDGFRB", "MCAM", "CSPG4"]), ("Core3_Legacy", ["PDGFRB", "MCAM", "NOTCH3"])]:
        pres = [g for g in gl if g in pmat.index and pmat.loc[g, csamps].notna().sum() >= 30]
        cdf[nm] = pmat.loc[pres, csamps].apply(zscore, axis=1).mean(axis=0)
    for cmp_a in ["Core2", "NoNOTCH3"]:
        r = fit_ols_paired_diff(cdf, cmp_a, "Core3_Legacy", "P_Splicing_Axis", ["TSNET_Purity", "ESTIMATE_Purity", "Mut_TP53", "Hist_Solid"])
        rows.append({"Section": "Fig3B_PairedDiff", "Platform": "CPTAC3_Proteome", "Test": f"{cmp_a}_minus_Core3Legacy", "Predictor": "P_Splicing_Axis", **r})

    # D. Visium 6-NN TumorSpots (n=10,823) — EXACT SAME-MODEL Nested LMM + OLS + 7x7 Block Boot + ALL 6 Patient Slopes!
    tum = all_both[all_both["Is_Tumor_Spot"]].copy()
    tum["Y_diff_2g"] = zscore(tum["NB1_Pericyte_Core2"]) - zscore(tum["NB1_Pericyte_Core3_WithNOTCH3"])
    tum["Y_diff_nn3"] = zscore(tum["NB1_Pericyte_NoNOTCH3"]) - zscore(tum["NB1_Pericyte_Core3_WithNOTCH3"])
    for cmp_lbl, y_a, y_d in [
        ("Core2_minus_Core3Legacy", "NB1_Pericyte_Core2", "Y_diff_2g"),
        ("NoNOTCH3_minus_Core3Legacy", "NB1_Pericyte_NoNOTCH3", "Y_diff_nn3"),
    ]:
        # 1. Exact same-model Nested LMM (1|Patient/Slide)
        n_v, ba, _, _, _, pa = fit_lmm_nested(tum, y_a, "QKI_minus_RBM47")
        _, bb, _, _, _, pb = fit_lmm_nested(tum, "NB1_Pericyte_Core3_WithNOTCH3", "QKI_minus_RBM47")
        _, bd, sed, lci, hci, pd_ = fit_lmm_nested(tum, y_d, "QKI_minus_RBM47")
        # Spatial 7x7 block bootstrap CI on same-model nested LMM? Use spot-OLS & block-bootstrap around paired diff!
        rng = np.random.default_rng(2026)
        b_blocks = []
        # Precompute 7x7 block IDs per slide
        tum_b = tum[[y_d, "QKI_minus_RBM47", "Epi_Score", "Slide_ID", "Patient_ID", "array_row", "array_col"]].dropna().reset_index(drop=True)
        tum_b["bid"] = ""
        for sid, gdf in tum_b.groupby("Slide_ID"):
            rr = gdf["array_row"].values - gdf["array_row"].min()
            cc = gdf["array_col"].values - gdf["array_col"].min()
            br = np.minimum((rr * 7) // max(int(rr.max()) + 1, 1), 6)
            bc = np.minimum((cc * 7) // max(int(cc.max()) + 1, 1), 6)
            tum_b.loc[gdf.index, "bid"] = [f"{sid}_{a}_{b}" for a, b in zip(br, bc)]
        blk_groups = {b: idx.values for b, idx in tum_b.groupby("bid").groups.items()}
        blk_keys = list(blk_groups.keys())
        yd_arr = zscore(tum_b[y_d]).values
        xp_arr = zscore(tum_b["QKI_minus_RBM47"]).values
        ep_arr = zscore(tum_b["Epi_Score"]).values
        sl_arr = tum_b["Slide_ID"].values
        # Spot+Slide-FE OLS paired diff for exact apples-to-apples block-boot!
        s_dum = pd.get_dummies(tum_b["Slide_ID"], drop_first=True, dtype=float).values
        X_s = np.column_stack([np.ones(len(tum_b)), xp_arr, ep_arr, s_dum])
        m_s = sm.OLS(yd_arr, X_s).fit()
        bd_ols, sed_ols, pd_ols = float(m_s.params[1]), float(m_s.bse[1]), float(m_s.pvalues[1])
        # Block bootstrap (cluster-resampling 7x7 blocks within slide)
        sl_to_blks = {sid: [k for k in blk_keys if k.startswith(sid + "_")] for sid in tum_b["Slide_ID"].unique()}
        # Use centered z-arrays via numpy
        for _ in range(1000):
            sel = np.concatenate([blk_groups[k] for sid, bls in sl_to_blks.items() for k in rng.choice(bls, size=len(bls), replace=True)])
            if len(sel) < 100:
                continue
            Xk = X_s[sel]
            b_blocks.append(float(np.linalg.lstsq(Xk, yd_arr[sel], rcond=None)[0][1]))
        blo_blk, bhi_blk = float(np.percentile(b_blocks, 2.5)), float(np.percentile(b_blocks, 97.5))
        rows.append({
            "Section": "Fig3B_PairedDiff", "Platform": "Visium_6NN_NestedLMM_SameModel",
            "Test": cmp_lbl, "Predictor": "QKI_minus_RBM47", "n": n_v,
            "beta_A": round(ba, 4), "P_A": pa, "beta_B_3gLegacy": round(bb, 4), "P_B": pb,
            "Delta_beta_A_minus_B": round(bd, 4), "OLS_SE": round(sed, 4),
            "CI95_lo": round(lci, 4), "CI95_hi": round(hci, 4), "P_Diff": pd_,
            "Boot95_lo": round(blo_blk, 4), "Boot95_hi": round(bhi_blk, 4),
            "Point_In_CI": bool((lci <= bd <= hci) and (blo_blk <= bd_ols <= bhi_blk)),
            "Detail": f"NestedLMM_diff={bd:+.4f} (note alg ba-bb={ba-bb:+.4f}); SlideFE_OLS_diff={bd_ols:+.4f} (7x7BlkBoot=[{blo_blk:+.4f},{bhi_blk:+.4f}], P={pd_ols:.2e})",
        })
        # Also print ALL 6 individual patients!
        pt_deltas = []
        for pid, pdf in tum.groupby("Patient_ID"):
            np_, bp_a, _, _ = fit_patient_slope(pdf, y_a, "QKI_minus_RBM47")
            _, bp_b, _, _ = fit_patient_slope(pdf, "NB1_Pericyte_Core3_WithNOTCH3", "QKI_minus_RBM47")
            _, bp_d, sep_d, pp_d = fit_patient_slope(pdf, y_d, "QKI_minus_RBM47")
            pt_deltas.append(bp_d)
            rows.append({
                "Section": "Fig3B_PairedDiff_PerPatient", "Platform": f"Visium_Patient_{pid}",
                "Test": cmp_lbl, "Predictor": "QKI_minus_RBM47", "n": np_,
                "beta_A": round(bp_a, 4), "beta_B_3gLegacy": round(bp_b, 4),
                "Delta_beta_A_minus_B": round(bp_d, 4), "OLS_SE": round(sep_d, 4),
                "CI95_lo": round(bp_d - 1.96 * sep_d, 4), "CI95_hi": round(bp_d + 1.96 * sep_d, 4),
                "P_Diff": pp_d, "Point_In_CI": True,
            })
        t_st, t_p = stats.ttest_1samp(pt_deltas, 0.0)
        w_st, w_p = stats.wilcoxon(pt_deltas)
        rows.append({
            "Section": "Fig3B_PairedDiff_6PtSummary", "Platform": "Visium_6Pts_EqualWeight",
            "Test": cmp_lbl, "Predictor": "QKI_minus_RBM47", "n": 6,
            "Delta_beta_A_minus_B": round(float(np.mean(pt_deltas)), 4),
            "CI95_lo": round(float(np.mean(pt_deltas) - stats.t.ppf(0.975, 5) * np.std(pt_deltas, ddof=1) / np.sqrt(6)), 4),
            "CI95_hi": round(float(np.mean(pt_deltas) + stats.t.ppf(0.975, 5) * np.std(pt_deltas, ddof=1) / np.sqrt(6)), 4),
            "P_Diff": float(t_p),
            "Detail": f"median={np.median(pt_deltas):+.4f}; t_P={t_p:.4f}; Wilcoxon_P={w_p:.4f}",
            "Point_In_CI": True,
        })
    return rows


def part2_drop_p10_and_6pt_slopes(all_both):
    print("\n=== [4-2] Drop-P10 Single-Level (1|Patient_ID) + 6-Patient Slopes + Toroidal 4176 vs 221 ===", flush=True)
    # Also load Phase 1 toroidal stats for exact cross-check
    p1_vis = pd.read_csv(os.path.join(PROJ_G, r"planA_phase2_audit\final_freeze\phase1_final_refreeze\phase1_visium_6nn_nested_perm_lopo.csv")).set_index("Test")
    tests = [
        ("Tumor_Spots", "RBM47_DDR1", "NB1_CD8_T", "Prop1_Desert_vs_NB1_CD8"),
        ("Tumor_Spots", "RBM47_DDR1", "NB1_T_Exh", "Prop1_Desert_vs_NB1_Exh"),
        ("Tumor_Spots", "RBM47_DDR1", "NB1_TLS_Bcell", "Prop1_Desert_vs_NB1_TLS"),
        ("Tumor_Spots", "DDR1", "NB1_CD8_T", "Prop1_DDR1_vs_NB1_CD8"),
        ("Tumor_Spots", "QKI_minus_RBM47", "DDR1", "Core_QKI_RBM47_vs_DDR1"),
        ("Tumor_Spots", "QKI_minus_RBM47", "NB1_Pericyte_NoNOTCH3", "Prop2_QKI_vs_NB1_Pericyte_NoNOTCH3"),
        ("Tumor_Spots", "QKI_minus_RBM47", "NB1_Pericyte_Strict", "Prop2_QKI_vs_NB1_Pericyte_Strict"),
        ("Tumor_Spots", "QKI_minus_RBM47", "NB1_C1Q_TAM", "Prop2_QKI_vs_NB1_C1Q_TAM"),
        ("Tumor_Spots", "QKI_minus_RBM47", "NB1_MMP11_CAF", "Prop2_QKI_vs_NB1_CAF"),
        ("All_Spots", "MMP11_CAF", "Pericyte_NoNOTCH3", "Niche_CAF_vs_Pericyte_NoNOTCH3"),
        ("All_Spots", "MMP11_CAF", "Pericyte_Strict", "Niche_CAF_vs_Pericyte_Strict"),
        ("All_Spots", "Pericyte_NoNOTCH3", "C1Q_TAM", "Niche_Pericyte_NoNOTCH3_vs_C1Q_TAM"),
        ("All_Spots", "MMP11_CAF", "C1Q_TAM", "Niche_CAF_vs_C1Q_TAM"),
    ]
    rows = []
    pts_order = ["P10", "P16", "P24", "P25", "TD1", "TD2"]
    for dom, pred, out, desc in tests:
        use = all_both[all_both["Is_Tumor_Spot"]] if dom == "Tumor_Spots" else all_both
        n_full, b_full, _, lo_f, hi_f, p_full = fit_lmm_nested(use, out, pred)
        dp10 = use[use["Patient_ID"] != "P10"]
        n_d10, b_d10, _, lo_d, hi_d, p_d10 = fit_lmm_single_patient(dp10, out, pred)
        # All 6 patient slopes
        pt_betas = {}
        for pid in pts_order:
            _, bp, _, _ = fit_patient_slope(use[use["Patient_ID"] == pid], out, pred)
            pt_betas[pid] = bp
        bv = np.array([pt_betas[p] for p in pts_order])
        t_st, t_p = stats.ttest_1samp(bv, 0.0)
        w_st, w_p = stats.wilcoxon(bv)
        t_lo = float(bv.mean() - stats.t.ppf(0.975, 5) * bv.std(ddof=1) / np.sqrt(6))
        t_hi = float(bv.mean() + stats.t.ppf(0.975, 5) * bv.std(ddof=1) / np.sqrt(6))
        pv = p1_vis.loc[desc]
        rows.append({
            "Section": "DropP10_SingleLevel_And_6Pt", "Platform": dom, "Test": desc, "Predictor": pred, "n": n_full,
            "beta_A": round(b_full, 4), "P_A": p_full,
            "beta_B_3gLegacy": round(b_d10, 4), "CI95_lo": round(lo_d, 4), "CI95_hi": round(hi_d, 4), "P_B": p_d10,
            "Delta_beta_A_minus_B": round(float(bv.mean()), 4),
            "Boot95_lo": round(t_lo, 4), "Boot95_hi": round(t_hi, 4),
            "P_Diff": float(t_p),
            "Detail": (
                f"DropP10(1|Pt)={b_d10:+.4f} [{lo_d:+.4f},{hi_d:+.4f}] P={p_d10:.2e} | "
                f"6Pt_med={np.median(bv):+.4f} tP={t_p:.4f} WilcP={w_p:.4f} | "
                f"Slopes={ {k: round(v,3) for k,v in pt_betas.items()} } | "
                f"BlkP={pv['Empirical_BlockPerm_P']:.4f} | "
                f"TorClean(N={int(pv['Tor_Valid_Perm_N'])})={pv['Tor_Perm_P_Clean']:.4f} vs "
                f"TorAll8(N={int(pv['Tor_All8_Perm_N'])})={pv['Tor_Perm_P_All8']:.4f}"
            ),
            "Point_In_CI": True,
        })
        print(f"  {desc:35s} | DropP10(1|Pt)={b_d10:+.4f} P={p_d10:.2e} | 6Pt mean={bv.mean():+.4f} tP={t_p:.4f} WilcP={w_p:.4f} | Tor {int(pv['Tor_Valid_Perm_N'])}:{pv['Tor_Perm_P_Clean']:.4f} vs {int(pv['Tor_All8_Perm_N'])}:{pv['Tor_Perm_P_All8']:.4f}")
    return rows


def main():
    all_both = load_visium_with_core2_core3()
    print(f"Loaded Visium 6-NN: {len(all_both)} spots, {all_both['Slide_ID'].nunique()} slides, {all_both['Patient_ID'].nunique()} patients (max deg <=6)", flush=True)
    rows = []
    rows.extend(part1_fig3b_paired_diffs(all_both))
    rows.extend(part2_drop_p10_and_6pt_slopes(all_both))
    out_df = pd.DataFrame(rows)
    out_p = os.path.join(OUT_DIR, "phase4_T4_visium_paired_diff_and_patient_level.csv")
    out_df.to_csv(out_p, index=False, encoding="utf-8-sig")
    print(f"\nSAVED {out_p} ({len(out_df)} rows)")
    print("\n=== Fig3B Paired Diff Check (Point_In_CI must be ALL True!) ===")
    f3 = out_df[out_df["Section"] == "Fig3B_PairedDiff"]
    print(f3[["Platform", "Test", "n", "beta_A", "beta_B_3gLegacy", "Delta_beta_A_minus_B", "CI95_lo", "CI95_hi", "P_Diff", "Boot95_lo", "Boot95_hi", "Point_In_CI"]].to_string(index=False))
    assert f3["Point_In_CI"].all(), "Some Fig3B point estimate outside CI!"


if __name__ == "__main__":
    main()
