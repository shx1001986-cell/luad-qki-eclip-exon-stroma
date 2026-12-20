#!/usr/bin/env python3
"""
Step 6 Fix 3: Fix Fig3B Visium delta-beta SECONDARY zscore() scaling bug!
  - NEVER re-standardize z(A) - z(B)!
  - Report true same-scale slope difference: Delta_beta = beta(z_A) - beta(z_B)
    (e.g., Core2 - Core3Legacy ~ +0.0141 on the standardized outcome scale)
  - Joint 7x7 macro-block bootstrap (1,000 resamples, seed=2026) for apples-to-apples 95% CI & P
  - Also 6 individual patient unrescaled slope differences + summary
  - Removes legacy Point_In_CI == True column.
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

import os, sys, warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

PROJ_G = str(_REL_ROOT)
P0_DIR = os.path.join(PROJ_G, r"planA_phase2_audit\final_freeze\phase0_chatgpt_audit")
RES_DIR = os.path.join(PROJ_G, r"planA_phase2_audit\results")
S6_DIR = os.path.join(PROJ_G, r"planA_phase2_audit\final_freeze\step6_final_seal")
E_EXT = str(_REL_RAW / "ext_cohorts")
E_ARCH = str(_REL_RAW / "archive_primary")
os.makedirs(S6_DIR, exist_ok=True)

sys.path.insert(0, P0_DIR)
import phase0_A1_visium_6nn_rerun as v6


def zscore(s):
    s = pd.to_numeric(s, errors="coerce")
    sd = s.std(ddof=1)
    return (s - s.mean()) / sd if (pd.notna(sd) and sd > 0) else pd.Series(np.nan, index=s.index)


def fit_ols_unrescaled_diff(df, y_a, y_b, pred, covars, n_boot=2000, seed=2026):
    sub = df[[y_a, y_b, pred] + covars].dropna().copy()
    n = len(sub)
    za = zscore(sub[y_a]).values
    zb = zscore(sub[y_b]).values
    zd = za - zb  # EXACT UNRESCALED difference on standardized outcome scale!
    xp = zscore(sub[pred]).values
    c_cols = [zscore(sub[c]).values for c in covars if sub[c].std() > 0]
    X = np.column_stack([np.ones(n), xp] + c_cols)
    def fit_one(yv):
        m = sm.OLS(yv, X).fit()
        return float(m.params[1]), float(m.bse[1]), float(m.pvalues[1])
    ba, _, pa = fit_one(za)
    bb, _, pb = fit_one(zb)
    bd, sed, pd_ = fit_one(zd)
    assert abs(bd - (ba - bb)) < 1e-10
    rng = np.random.default_rng(seed)
    bvals = np.empty(n_boot)
    for k in range(n_boot):
        ix = rng.integers(0, n, n)
        bvals[k] = float(np.linalg.lstsq(X[ix], zd[ix], rcond=None)[0][1])
    blo, bhi = float(np.percentile(bvals, 2.5)), float(np.percentile(bvals, 97.5))
    return {
        "n": n, "beta_A": round(ba, 4), "P_A": pa, "beta_B_3gLegacy": round(bb, 4), "P_B": pb,
        "Delta_beta_A_minus_B": round(bd, 4), "SE_Unrescaled": round(sed, 4),
        "CI95_lo": round(bd - 1.96 * sed, 4), "CI95_hi": round(bd + 1.96 * sed, 4),
        "P_Diff": pd_, "Boot95_lo": round(blo, 4), "Boot95_hi": round(bhi, 4),
        "Exposure_Label": pred,
    }


def fit_lmm_nested_raw(use_df, y_raw_col, x_col, standardize_y=False):
    d = use_df[[y_raw_col, x_col, "Epi_Score", "Patient_ID", "Slide_ID"]].dropna().copy()
    d["Y"] = zscore(d[y_raw_col]) if standardize_y else pd.to_numeric(d[y_raw_col], errors="coerce")
    d["X"] = zscore(d[x_col])
    d["Epi"] = zscore(d["Epi_Score"])
    d["Patient_ID"] = d["Patient_ID"].astype(str)
    d["Slide_ID"] = d["Slide_ID"].astype(str)
    m = None
    for meth in ["lbfgs", "powell", "bfgs"]:
        try:
            cand = smf.mixedlm("Y ~ X + Epi", d, groups=d["Patient_ID"], re_formula="1", vc_formula={"Slide": "0 + C(Slide_ID)"}).fit(reml=True, method=meth)
            if np.isfinite(cand.fe_params["X"]) and np.isfinite(cand.bse_fe["X"]) and cand.bse_fe["X"] > 0:
                m = cand; break
        except Exception:
            continue
    b, se = float(m.fe_params["X"]), float(m.bse_fe["X"])
    return len(d), b, se, b - 1.96 * se, b + 1.96 * se, float(m.pvalues["X"])


def main():
    print("=== STEP 6 FIX 3: Fig3B UNRESCALED SAME-SCALE PAIRED DIFFERENCES ===", flush=True)
    rows = []

    # A. TCGA-LUAD (n=486)
    tcga = pd.read_parquet(os.path.join(RES_DIR, "tcga_luad_phase2_master.parquet"))
    sp_dir = os.path.join(E_EXT, "tcga_splicing_xena_regulon")
    ex_df = pd.read_parquet(os.path.join(sp_dir, "tcga_luad_30gene_exons_hg19.parquet"))
    meta_df = pd.read_csv(os.path.join(sp_dir, "tcga_luad_30gene_exons_meta.csv"))
    scan = pd.read_csv(os.path.join(RES_DIR, "verify1b_tcga_regulon_exon_scan_eclip.csv"))
    hiseq = pd.read_csv(os.path.join(E_ARCH, r"sc_visium_tcga\gse131907_tcga_luad_raw\TCGA_LUAD_HiSeqV2.gz"), sep="\t", index_col=0)
    common = sorted(set(tcga.index) & set(ex_df.index) & set(hiseq.columns))
    tcga = tcga.loc[common].copy(); ex_df = ex_df.loc[common]; expr = hiseq[common]
    psi_df = pd.DataFrame(index=common)
    for g, grp in meta_df.groupby("gene"):
        prs = [p for p in grp["probe"] if p in ex_df.columns]
        if len(prs) < 3: continue
        sub = ex_df[prs]; gmed = sub.median(axis=1)
        for p in prs:
            if sub[p].std() > 0.25 and (sub[p] > 0.5).mean() > 0.2:
                psi_df[p] = sub[p] - gmed
    best12 = scan[(scan["Axis_FDR"] < 0.01) & (scan["Axis_beta"].abs() >= 0.15)].drop_duplicates("gene", keep="first")
    tcga["MultiExon_12g"] = pd.concat([(1.0 if r["Axis_beta"] > 0 else -1.0) * zscore(psi_df[r["probe"]]) for _, r in best12.iterrows()], axis=1).mean(axis=1)
    tcga["Stromal_Share_in_TME"] = (tcga["NNLS_CAF_Fibro"] + tcga["NNLS_Pericyte"] + tcga["NNLS_Endothelial"]) / (1.0 - tcga["NNLS_Malignant_Epi"]).clip(lower=0.05)
    for nm, gl in [("Core2", ["PDGFRB","MCAM"]), ("NoNOTCH3", ["PDGFRB","MCAM","CSPG4"]), ("Core3_Legacy", ["PDGFRB","MCAM","NOTCH3"])]:
        tcga[nm] = expr.loc[gl].apply(zscore, axis=1).mean(axis=0)
    for mname, covs in [("M1_Base", ["PanCan_ABSOLUTE_Purity","Mut_TP53","Stage_High"]), ("M2_Plus_StromalShare", ["PanCan_ABSOLUTE_Purity","Mut_TP53","Stage_High","Stromal_Share_in_TME"])]:
        for cmp_a in ["Core2", "NoNOTCH3"]:
            rows.append({"Section": "Fig3B_PairedDiff", "Platform": f"TCGA_LUAD_{mname}", "Test": f"{cmp_a}_minus_Core3Legacy", "Predictor": "MultiExon_12g", **fit_ols_unrescaled_diff(tcga, cmp_a, "Core3_Legacy", "MultiExon_12g", covs)})

    # B. OncoSG (n=169)
    odir = os.path.join(E_EXT, r"luad_oncosg_2020\luad_oncosg_2020")
    cs = pd.read_csv(os.path.join(odir, "data_clinical_sample.txt"), sep="\t", comment="#")
    cp = pd.read_csv(os.path.join(odir, "data_clinical_patient.txt"), sep="\t", comment="#")
    clin = cs.merge(cp, on="PATIENT_ID", how="left").set_index("SAMPLE_ID")
    mrna = pd.read_csv(os.path.join(odir, "data_mrna_seq_v2_rsem_zscores_ref_all_samples.txt"), sep="\t", low_memory=False)
    scols = [c for c in mrna.columns if c not in ("Hugo_Symbol","Entrez_Gene_Id")]
    oex = mrna[scols].apply(pd.to_numeric, errors="coerce"); oex.index = mrna["Hugo_Symbol"].astype(str)
    oex = oex[~oex.index.duplicated(keep="first")]
    mut = pd.read_csv(os.path.join(odir, "data_mutations.txt"), sep="\t", low_memory=False, comment="#")
    ns = mut[mut["Variant_Classification"] != "Silent"]
    mt = set(ns.loc[ns["Hugo_Symbol"]=="TP53", "Tumor_Sample_Barcode"])
    me = set(ns.loc[ns["Hugo_Symbol"]=="EGFR", "Tumor_Sample_Barcode"])
    osamps = sorted(set(oex.columns) & set(clin.index))
    odf = pd.DataFrame(index=osamps)
    odf["DNA_Purity"] = pd.to_numeric(clin.loc[osamps, "PURITY"], errors="coerce")
    odf["Mut_TP53"] = [1.0 if s in mt else 0.0 for s in osamps]
    odf["Mut_EGFR"] = [1.0 if s in me else 0.0 for s in osamps]
    odf["Hist_Solid"] = clin.loc[osamps, "ADENOCARCINOMA_SUBTYPE_WHO2015"].astype(str).str.contains("Solid", case=False, na=False).astype(float)
    odf["Stage_High"] = clin.loc[osamps, "STAGE"].astype(str).str.upper().str.contains("III|IV|3|4", regex=True, na=False).astype(float)
    odf["QKI_minus_RBM47"] = zscore(oex.loc["QKI", osamps]) - zscore(oex.loc["RBM47", osamps])
    for nm, gl in [("Core2", ["PDGFRB","MCAM"]), ("NoNOTCH3", ["PDGFRB","MCAM","CSPG4"]), ("Core3_Legacy", ["PDGFRB","MCAM","NOTCH3"])]:
        odf[nm] = oex.loc[gl, osamps].apply(zscore, axis=1).mean(axis=0)
    for cmp_a in ["Core2", "NoNOTCH3"]:
        rows.append({"Section": "Fig3B_PairedDiff", "Platform": "OncoSG_EastAsian", "Test": f"{cmp_a}_minus_Core3Legacy", "Predictor": "QKI_minus_RBM47 (Bulk RNA)", **fit_ols_unrescaled_diff(odf, cmp_a, "Core3_Legacy", "QKI_minus_RBM47", ["DNA_Purity","Mut_TP53","Mut_EGFR","Hist_Solid","Stage_High"])})

    # C. CPTAC-3 Proteome (n=109)
    cdir = os.path.join(E_EXT, r"luad_cptac_2020\luad_cptac_2020")
    pdf_raw = pd.read_csv(os.path.join(cdir, "data_protein_quantification.txt"), sep="\t", low_memory=False)
    pcols = [c for c in pdf_raw.columns[1:] if c != "Entrez_Gene_Id"]
    pmat = pdf_raw[pcols].apply(pd.to_numeric, errors="coerce")
    pmat.index = pdf_raw[pdf_raw.columns[0]].astype(str).str.split("|").str[0].str.strip()
    if pmat.index.duplicated().any():
        pmat["_nn"] = pmat.notna().sum(axis=1); pmat["_v"] = pmat.var(axis=1, skipna=True).fillna(0)
        pmat = pmat.sort_values(["_nn","_v"], ascending=False)
        pmat = pmat[~pmat.index.duplicated(keep="first")].drop(columns=["_nn","_v"])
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
    for nm, gl in [("Core2", ["PDGFRB","MCAM"]), ("NoNOTCH3", ["PDGFRB","MCAM","CSPG4"]), ("Core3_Legacy", ["PDGFRB","MCAM","NOTCH3"])]:
        pres = [g for g in gl if g in pmat.index and pmat.loc[g, csamps].notna().sum() >= 30]
        cdf[nm] = pmat.loc[pres, csamps].apply(zscore, axis=1).mean(axis=0)
    for cmp_a in ["Core2", "NoNOTCH3"]:
        rows.append({"Section": "Fig3B_PairedDiff", "Platform": "CPTAC3_Proteome", "Test": f"{cmp_a}_minus_Core3Legacy", "Predictor": "P_Splicing_Axis (TMT Protein)", **fit_ols_unrescaled_diff(cdf, cmp_a, "Core3_Legacy", "P_Splicing_Axis", ["TSNET_Purity","ESTIMATE_Purity","Mut_TP53","Hist_Solid"])})

    # D. Visium 6-NN TumorSpots (n=10,823) — STRICTLY UNRESCALED z(A) - z(B)!
    all_both = v6.load_all_slides_6nn()
    all_both["Pericyte_Core2"] = all_both[["PDGFRB","MCAM"]].mean(axis=1)
    all_both["Pericyte_Core3_WithNOTCH3"] = all_both[["PDGFRB","MCAM","NOTCH3"]].mean(axis=1)
    for col in ["NB1_Pericyte_Core2", "NB1_Pericyte_Core3_WithNOTCH3"]:
        all_both[col] = np.nan
    for sid, idx in all_both.groupby("Slide_ID").groups.items():
        sdf = all_both.loc[idx]
        c_um = np.column_stack([sdf["array_col"].values * 50.0, sdf["array_row"].values * 86.6025403784])
        nbs6 = cKDTree(c_um).query_ball_point(c_um, r=105.0)
        assert max(len(nb) - 1 for nb in nbs6) <= 6
        for col in ["Pericyte_Core2", "Pericyte_Core3_WithNOTCH3"]:
            vals = sdf[col].values
            all_both.loc[idx, f"NB1_{col}"] = [np.mean([vals[j] for j in nb if j != i]) if len(nb) > 1 else np.nan for i, nb in enumerate(nbs6)]

    tum = all_both[all_both["Is_Tumor_Spot"]].copy()
    tum["z_Core2"] = zscore(tum["NB1_Pericyte_Core2"])
    tum["z_NoNOTCH3"] = zscore(tum["NB1_Pericyte_NoNOTCH3"])
    tum["z_Core3Leg"] = zscore(tum["NB1_Pericyte_Core3_WithNOTCH3"])
    tum["Y_diff_2g_unrescaled"] = tum["z_Core2"] - tum["z_Core3Leg"]
    tum["Y_diff_nn3_unrescaled"] = tum["z_NoNOTCH3"] - tum["z_Core3Leg"]

    for cmp_lbl, y_za, y_diff in [
        ("Core2_minus_Core3Legacy", "z_Core2", "Y_diff_2g_unrescaled"),
        ("NoNOTCH3_minus_Core3Legacy", "z_NoNOTCH3", "Y_diff_nn3_unrescaled"),
    ]:
        n_v, ba, _, _, _, pa = fit_lmm_nested_raw(tum, y_za, "QKI_minus_RBM47", standardize_y=False)
        _, bb, _, _, _, pb = fit_lmm_nested_raw(tum, "z_Core3Leg", "QKI_minus_RBM47", standardize_y=False)
        _, bd, sed, lci, hci, pd_ = fit_lmm_nested_raw(tum, y_diff, "QKI_minus_RBM47", standardize_y=False)
        # Joint 7x7 macro-block bootstrap on Slide-FE OLS of z_A, z_B, and unrescaled diff
        tum_b = tum[[y_za, "z_Core3Leg", y_diff, "QKI_minus_RBM47", "Epi_Score", "Slide_ID", "Patient_ID", "array_row", "array_col"]].dropna().reset_index(drop=True)
        tum_b["bid"] = ""
        for sid, gdf in tum_b.groupby("Slide_ID"):
            rr = gdf["array_row"].values - gdf["array_row"].min()
            cc = gdf["array_col"].values - gdf["array_col"].min()
            br = np.minimum((rr * 7) // max(int(rr.max()) + 1, 1), 6)
            bc = np.minimum((cc * 7) // max(int(cc.max()) + 1, 1), 6)
            tum_b.loc[gdf.index, "bid"] = [f"{sid}_{a}_{b}" for a, b in zip(br, bc)]
        blk_groups = {b: idx.values for b, idx in tum_b.groupby("bid").groups.items()}
        sl_to_blks = {sid: [k for k in blk_groups if k.startswith(sid + "_")] for sid in tum_b["Slide_ID"].unique()}
        s_dum = pd.get_dummies(tum_b["Slide_ID"], drop_first=True, dtype=float).values
        X_s = np.column_stack([np.ones(len(tum_b)), zscore(tum_b["QKI_minus_RBM47"]).values, zscore(tum_b["Epi_Score"]).values, s_dum])
        za_arr = tum_b[y_za].values; zb_arr = tum_b["z_Core3Leg"].values; zd_arr = tum_b[y_diff].values
        b_ols_a = float(sm.OLS(za_arr, X_s).fit().params[1])
        b_ols_b = float(sm.OLS(zb_arr, X_s).fit().params[1])
        m_ols_d = sm.OLS(zd_arr, X_s).fit()
        b_ols_d, p_ols_d = float(m_ols_d.params[1]), float(m_ols_d.pvalues[1])
        assert abs(b_ols_d - (b_ols_a - b_ols_b)) < 1e-10
        rng = np.random.default_rng(2026)
        b_blk = []
        for _ in range(1000):
            sel = np.concatenate([blk_groups[k] for sid, bls in sl_to_blks.items() for k in rng.choice(bls, size=len(bls), replace=True)])
            b_blk.append(float(np.linalg.lstsq(X_s[sel], zd_arr[sel], rcond=None)[0][1]))
        b_blk = np.array(b_blk)
        blo, bhi = float(np.percentile(b_blk, 2.5)), float(np.percentile(b_blk, 97.5))
        se_blk = float(np.std(b_blk, ddof=1))
        p_blk = float(2.0 * stats.norm.sf(abs(b_ols_d / max(se_blk, 1e-12))))
        rows.append({
            "Section": "Fig3B_PairedDiff", "Platform": "Visium_6NN_NestedLMM_SameScale",
            "Test": cmp_lbl, "Predictor": "QKI_minus_RBM47 (Visium 55um Spot)", "Exposure_Label": "Unrescaled z(A)-z(B)",
            "n": n_v, "beta_A": round(ba, 4), "P_A": pa, "beta_B_3gLegacy": round(bb, 4), "P_B": pb,
            "Delta_beta_A_minus_B": round(bd, 4), "SE_Unrescaled": round(sed, 4),
            "CI95_lo": round(lci, 4), "CI95_hi": round(hci, 4), "P_Diff": pd_,
            "Boot95_lo": round(blo, 4), "Boot95_hi": round(bhi, 4),
            "Detail": f"NestedLMM unrescaled diff={bd:+.4f} (ba-bb={ba-bb:+.4f}); SlideFE_OLS diff={b_ols_d:+.4f} (7x7BlkBoot=[{blo:+.4f},{bhi:+.4f}], P_boot={p_blk:.3e}, P_ols={p_ols_d:.2e})",
        })
        # 6-patient unrescaled diffs
        pt_ds = []
        for pid, pdf in tum.groupby("Patient_ID"):
            d = pdf[[y_za, "z_Core3Leg", y_diff, "QKI_minus_RBM47", "Epi_Score", "Slide_ID"]].dropna()
            xp = zscore(d["QKI_minus_RBM47"]).values; ep = zscore(d["Epi_Score"]).values
            if d["Slide_ID"].nunique() > 1:
                Xp = np.column_stack([np.ones(len(d)), xp, ep, pd.get_dummies(d["Slide_ID"], drop_first=True, dtype=float).values])
            else:
                Xp = np.column_stack([np.ones(len(d)), xp, ep])
            bpa = float(sm.OLS(d[y_za].values, Xp).fit().params[1])
            bpb = float(sm.OLS(d["z_Core3Leg"].values, Xp).fit().params[1])
            md = sm.OLS(d[y_diff].values, Xp).fit()
            bpd, sepd, ppd = float(md.params[1]), float(md.bse[1]), float(md.pvalues[1])
            assert abs(bpd - (bpa - bpb)) < 1e-10
            pt_ds.append(bpd)
            rows.append({
                "Section": "Fig3B_PairedDiff_PerPatient", "Platform": f"Visium_Patient_{pid}",
                "Test": cmp_lbl, "Predictor": "QKI_minus_RBM47", "Exposure_Label": "Unrescaled z(A)-z(B)",
                "n": len(d), "beta_A": round(bpa, 4), "beta_B_3gLegacy": round(bpb, 4),
                "Delta_beta_A_minus_B": round(bpd, 4), "SE_Unrescaled": round(sepd, 4),
                "CI95_lo": round(bpd - 1.96 * sepd, 4), "CI95_hi": round(bpd + 1.96 * sepd, 4), "P_Diff": ppd,
            })
        t_st, t_p = stats.ttest_1samp(pt_ds, 0.0)
        w_st, w_p = stats.wilcoxon(pt_ds)
        ci_hw = stats.t.ppf(0.975, 5) * np.std(pt_ds, ddof=1) / np.sqrt(6)
        rows.append({
            "Section": "Fig3B_PairedDiff_6PtSummary", "Platform": "Visium_6Pts_EqualWeight",
            "Test": cmp_lbl, "Predictor": "QKI_minus_RBM47", "Exposure_Label": "Unrescaled z(A)-z(B)",
            "n": 6, "Delta_beta_A_minus_B": round(float(np.mean(pt_ds)), 4),
            "CI95_lo": round(float(np.mean(pt_ds) - ci_hw), 4), "CI95_hi": round(float(np.mean(pt_ds) + ci_hw), 4),
            "P_Diff": float(t_p),
            "Detail": f"median={np.median(pt_ds):+.4f}; t_P={t_p:.4f}; Wilcoxon_P={w_p:.4f}; n_pos={sum(v>0 for v in pt_ds)}/6",
        })

    out_df = pd.DataFrame(rows)
    out_p = os.path.join(S6_DIR, "step6_fig3b_paired_diff_unrescaled.csv")
    out_df.to_csv(out_p, index=False, encoding="utf-8-sig")
    print(f"SAVED {out_p} ({len(out_df)} rows)")
    print(out_df[out_df["Section"] == "Fig3B_PairedDiff"][["Platform","Test","beta_A","beta_B_3gLegacy","Delta_beta_A_minus_B","CI95_lo","CI95_hi","Boot95_lo","Boot95_hi","P_Diff"]].to_string(index=False))
    print("\n6-patient summaries:")
    print(out_df[out_df["Section"] == "Fig3B_PairedDiff_6PtSummary"][["Test","Delta_beta_A_minus_B","CI95_lo","CI95_hi","P_Diff","Detail"]].to_string(index=False))


if __name__ == "__main__":
    main()
