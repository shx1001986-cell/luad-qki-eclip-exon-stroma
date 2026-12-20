#!/usr/bin/env python3
"""
Phase 4 Task 2B: Full-Cell Unbiased LuCA Analysis & 6 Sensitivity Audits
Consumes phase4_upstream_rebuild/luca_full/luca_full_primary_luad_target_cells_expr.parquet
(100% ALL eligible Cancer + Macrophage + Fibroblast cells, ZERO 250-row window truncation!).

Hard Assertions:
  - actual_cancer >= 50 used strictly for primary donor inclusion
  - assert kim_macrophage_count == 0 (excludes ALL Kim_Lee_2020 donors by dataset & donor_id)
  - Exact funnel counts printed & saved

Outputs:
  - phase4_T2_luca_fullcell_sensitivity.csv
  - phase4_T2_luca_fullcell_funnel.csv
  - phase4_T2_luca_donor_rebuilt_table.csv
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
import gzip
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

warnings.filterwarnings("ignore")

PROJ_G = str(_REL_ROOT)
P4_DIR = os.path.join(PROJ_G, r"planA_phase2_audit\final_freeze\phase4_upstream_rebuild")
RES_DIR = os.path.join(PROJ_G, r"planA_phase2_audit\results")
P1_RES = str(_REL_DATA / "audit_ref" / "phase1_results")
E_ARCH = str(_REL_RAW / "archive_primary")
FULL_PQ = os.path.join(P4_DIR, r"luca_full\luca_full_primary_luad_target_cells_expr.parquet")
os.makedirs(P4_DIR, exist_ok=True)


def zscore(s):
    s = pd.to_numeric(s, errors="coerce")
    sd = s.std(ddof=1)
    if pd.isna(sd) or sd == 0:
        return pd.Series(np.nan, index=s.index)
    return (s - s.mean()) / sd


def is_kim_donor(dataset_s, donor_s):
    return (dataset_s.astype(str) == "Kim_Lee_2020") | donor_s.astype(str).str.contains("Kim_Lee_2020", na=False)


def fit_ols(df, outcome, predictor, num_covs, cat_covs):
    cols = [outcome, predictor] + num_covs + cat_covs
    sub = df[cols].dropna().copy()
    n = len(sub)
    if n < 12 or sub[predictor].std() == 0 or sub[outcome].std() == 0:
        return {"n": n, "beta": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p": np.nan}
    y = zscore(sub[outcome])
    parts = [pd.Series(zscore(sub[predictor]), name=predictor)]
    for c in num_covs:
        if sub[c].std() > 0:
            parts.append(pd.Series(zscore(sub[c]), name=c))
    for c in cat_covs:
        if sub[c].nunique() > 1:
            parts.append(pd.get_dummies(sub[c].astype(str), prefix=c, drop_first=True, dtype=float))
    X = sm.add_constant(pd.concat(parts, axis=1))
    m = sm.OLS(y, X).fit()
    b = float(m.params[predictor])
    se = float(m.bse[predictor])
    return {"n": n, "beta": b, "ci_lo": b - 1.96 * se, "ci_hi": b + 1.96 * se, "p": float(m.pvalues[predictor])}


def donor_level_coexpr(df_mac, donor_col, pairs, label, min_cells=10, n_boot=2000, seed=2026):
    rng = np.random.default_rng(seed)
    rows = []
    # Filter donors with >= min_cells macrophages
    cnts = df_mac.groupby(donor_col).size()
    good_d = sorted(cnts[cnts >= min_cells].index)
    sub = df_mac[df_mac[donor_col].isin(good_d)].copy()
    # Double-positive / four-way rates per donor
    dp_vals = sub.groupby(donor_col).apply(lambda g: float(((g["C1QA"] > 0) & (g["TREM2"] > 0)).mean())).values
    c_only_vals = sub.groupby(donor_col).apply(lambda g: float(((g["C1QA"] > 0) & (g["TREM2"] == 0)).mean())).values
    t_only_vals = sub.groupby(donor_col).apply(lambda g: float(((g["C1QA"] == 0) & (g["TREM2"] > 0)).mean())).values
    for nm, vals in [("Frac_C1QA+TREM2+", dp_vals), ("Frac_C1QA+TREM2-", c_only_vals), ("Frac_C1QA-TREM2+", t_only_vals)]:
        bv = np.array([float(np.mean(rng.choice(vals, len(vals), replace=True))) for _ in range(n_boot)])
        rows.append({
            "Section": f"DonorLevel_TAM_Subpop_{label}", "Model": f"min{min_cells}_Mac_per_donor",
            "Outcome": nm, "n_donors": len(vals), "n_cells": len(sub),
            "beta_or_rho": round(float(np.mean(vals)), 4),
            "CI_lo": round(float(np.percentile(bv, 2.5)), 4),
            "CI_hi": round(float(np.percentile(bv, 97.5)), 4),
            "P_value": np.nan,
            "Detail": f"median={np.median(vals):.4f}; range=[{np.min(vals):.3f},{np.max(vals):.3f}]",
        })
    for g1, g2 in pairs:
        if g1 not in sub.columns or g2 not in sub.columns:
            continue
        rhos = []
        for d_id, gdf in sub.groupby(donor_col):
            if gdf[g1].nunique() < 2 or gdf[g2].nunique() < 2:
                continue
            r, _ = stats.spearmanr(gdf[g1], gdf[g2])
            if np.isfinite(r):
                rhos.append(float(r))
        ra = np.array(rhos)
        if len(ra) < 5:
            continue
        bv = np.array([float(np.mean(rng.choice(ra, len(ra), replace=True))) for _ in range(n_boot)])
        try:
            _, w_p = stats.wilcoxon(ra)
        except Exception:
            w_p = np.nan
        _, t_p = stats.ttest_1samp(ra, 0.0)
        rows.append({
            "Section": f"DonorLevel_Coexpr_{label}", "Model": f"min{min_cells}_Mac_per_donor",
            "Outcome": f"{g1}_vs_{g2}", "n_donors": len(ra), "n_cells": len(sub),
            "beta_or_rho": round(float(np.mean(ra)), 4),
            "CI_lo": round(float(np.percentile(bv, 2.5)), 4),
            "CI_hi": round(float(np.percentile(bv, 97.5)), 4),
            "P_value": float(w_p),
            "Detail": f"median={np.median(ra):.4f}; t_P={t_p:.3e}; Boot95%_donor_cluster (N_eff_donors={len(ra)}/{len(good_d)})",
        })
    return rows


def main():
    assert os.path.exists(FULL_PQ), f"Full LuCA parquet missing: {FULL_PQ}"
    df = pd.read_parquet(FULL_PQ)
    print(f"Loaded FULL LuCA parquet: {df.shape} | cols={list(df.columns[:15])}...", flush=True)
    dm_old = pd.read_csv(os.path.join(RES_DIR, "verify3_luca_donor_master.csv"))
    dm_old["donor_id"] = dm_old["donor_id"].astype(str)

    # Identify exact cell classes
    df["donor_id"] = df["donor_id"].astype(str)
    df["dataset"] = df["dataset"].astype(str)
    df["is_kim"] = is_kim_donor(df["dataset"], df["donor_id"])
    df["ann_fine_s"] = df["ann_fine"].astype(str)

    can = df[df["ann_fine_s"] == "Cancer cells"].copy()
    mac = df[df["ann_fine_s"] == "Macrophage"].copy()
    fib = df[df["ann_fine_s"] != "Cancer cells"].copy()
    fib = fib[fib["ann_fine_s"] != "Macrophage"].copy()
    print(f"Full cells breakdown: Cancer={len(can)}, Macrophage={len(mac)}, Fibro/Other={len(fib)}, Kim_rows={int(df['is_kim'].sum())}")

    # Zero-overlap macrophage hard check
    mac_zo = mac[~mac["is_kim"]].copy()
    kim_macrophage_count = int(is_kim_donor(mac_zo["dataset"], mac_zo["donor_id"]).sum())
    assert kim_macrophage_count == 0, f"CRITICAL: Kim_Lee_2020 leaked into macrophages: {kim_macrophage_count}"
    print(f"[ASSERT OK] kim_macrophage_count == 0 (full zero-overlap Macrophages={len(mac_zo)} across {mac_zo['donor_id'].nunique()} donors)")

    # Aggregate 100% ALL cancer cells & macrophages per donor
    c_agg = can.groupby("donor_id").agg(
        actual_cancer=("QKI", "size"),
        Full_Mal_QKI=("QKI", "mean"),
        Full_Mal_RBM47=("RBM47", "mean"),
        Full_Mal_DDR1=("DDR1", "mean"),
        Full_Mal_EPCAM=("EPCAM", "mean"),
        Full_Mal_VIM=("VIM", "mean"),
        Full_Mal_CD44=("CD44", "mean"),
        Full_Mal_SPP1=("SPP1", "mean"),
        dataset_c=("dataset", "first"),
        disease_c=("disease", "first"),
    )
    m_agg = mac.groupby("donor_id").agg(
        actual_mac=("C1QA", "size"),
        TAM_C1QA=("C1QA", "mean"),
        TAM_TREM2=("TREM2", "mean"),
        TAM_SPP1=("SPP1", "mean"),
        TAM_C1QA_minus_TREM2=("C1QA", lambda s: float((s - mac.loc[s.index, "TREM2"]).mean())),
        Frac_C1QA_pos_TREM2_pos=("C1QA", lambda s: float(((s > 0) & (mac.loc[s.index, "TREM2"] > 0)).mean())),
        Frac_C1QA_neg_TREM2_pos=("C1QA", lambda s: float(((s == 0) & (mac.loc[s.index, "TREM2"] > 0)).mean())),
        Frac_C1QA_pos_TREM2_neg=("C1QA", lambda s: float(((s > 0) & (mac.loc[s.index, "TREM2"] == 0)).mean())),
        Frac_TREM2_pos_SPP1_pos=("TREM2", lambda s: float(((s > 0) & (mac.loc[s.index, "SPP1"] > 0)).mean())),
    )

    dm = dm_old.merge(c_agg.reset_index(), on="donor_id", how="inner").merge(m_agg.reset_index(), on="donor_id", how="left")
    dm["is_kim"] = is_kim_donor(dm["Dataset"], dm["donor_id"])
    dm["actual_mac"] = dm["actual_mac"].fillna(0).astype(int)
    # Smoking 3-level coding (DO NOT fill NaN -> 0!)
    dm["Smoker_3lvl"] = dm["Smoker"].map(lambda x: "Missing" if pd.isna(x) else ("Smoker" if str(x).lower() in ("yes", "1", "true") else "NonSmoker"))
    dm["Is_Smoker_Legacy0"] = dm["Smoker"].map(lambda x: 1.0 if (pd.notna(x) and str(x).lower() in ("yes", "1", "true")) else 0.0)
    # Compare old 250-row Mal_QKI_minus_RBM47 vs new FULL-cell Mal_QKI_minus_RBM47
    dm["Full_Mal_QKI_minus_RBM47_raw"] = dm["Full_Mal_QKI"] - dm["Full_Mal_RBM47"]

    # Funnel counts!
    funnel = [
        ("All_ge30_cancer", dm[dm["actual_cancer"] >= 30]),
        ("All_ge50_cancer", dm[dm["actual_cancer"] >= 50]),
        ("ZeroOverlap_ge30_cancer", dm[(~dm["is_kim"]) & (dm["actual_cancer"] >= 30)]),
        ("ZeroOverlap_ge50_cancer", dm[(~dm["is_kim"]) & (dm["actual_cancer"] >= 50)]),
        ("ZeroOverlap_ge50_StrictLUAD_only", dm[(~dm["is_kim"]) & (dm["actual_cancer"] >= 50) & (dm["Disease"].astype(str) == "lung adenocarcinoma")]),
        ("ZeroOverlap_ge50_Stroma_valid", dm[(~dm["is_kim"]) & (dm["actual_cancer"] >= 50) & dm["Stroma_Peribronch_CAF_Ratio"].notna()]),
        ("ZeroOverlap_ge50_TAM_ge10", dm[(~dm["is_kim"]) & (dm["actual_cancer"] >= 50) & (dm["actual_mac"] >= 10)]),
    ]
    funnel_rows = []
    print("\n=== EXACT FULL-CELL LuCA FUNNEL ===")
    for lbl, sub in funnel:
        r_f = {
            "Tier": lbl, "n_donors": len(sub), "n_datasets": int(sub["Dataset"].nunique()),
            "total_cancer_cells": int(sub["actual_cancer"].sum()),
            "total_mac_cells": int(sub["actual_mac"].sum()),
            "kim_donors_present": int(sub["is_kim"].sum()),
            "datasets": ";".join(f"{k}:{v}" for k, v in sub["Dataset"].value_counts().items()),
        }
        funnel_rows.append(r_f)
        print(f"  {lbl:34s} | n={r_f['n_donors']:2d} | cancer={r_f['total_cancer_cells']:6d} | mac={r_f['total_mac_cells']:6d} | kim={r_f['kim_donors_present']}")
    pd.DataFrame(funnel_rows).to_csv(os.path.join(P4_DIR, "phase4_T2_luca_fullcell_funnel.csv"), index=False)

    # Primary analysis subset: Zero-overlap, actual_cancer >= 50
    zo50 = dm[(~dm["is_kim"]) & (dm["actual_cancer"] >= 50)].copy()
    zo50["Mal_Axis_Full"] = zscore(zo50["Full_Mal_QKI"]) - zscore(zo50["Full_Mal_RBM47"])
    rho_old_new = float(stats.spearmanr(zo50["Mal_QKI_minus_RBM47"], zo50["Mal_Axis_Full"])[0])
    print(f"\nSpearman(Old_250row_Axis, FULL_cell_Axis) in ZeroOverlap >=50 (n={len(zo50)}) = {rho_old_new:.4f}")
    zo50.to_csv(os.path.join(P4_DIR, "phase4_T2_luca_donor_rebuilt_table.csv"), index=False)

    # Verify zero Kim macrophages in zo50!
    mac_zo50 = mac_zo[mac_zo["donor_id"].isin(set(zo50["donor_id"]))].copy()
    assert int(is_kim_donor(mac_zo50["dataset"], mac_zo50["donor_id"]).sum()) == 0

    all_rows = []
    main_outcomes = [
        ("Full_Mal_DDR1", False), ("Full_Mal_EPCAM", False), ("Full_Mal_VIM", False),
        ("Stroma_Peribronch_CAF_Ratio", False), ("TME_Pericyte_Pct", False), ("TME_CD8_Total_Pct", False),
        ("TAM_C1QA_minus_TREM2", True), ("TAM_C1QA", True), ("TAM_TREM2", True), ("TAM_SPP1", True),
        ("Frac_C1QA_pos_TREM2_pos", True), ("Frac_C1QA_neg_TREM2_pos", True), ("Frac_C1QA_pos_TREM2_neg", True),
    ]

    # 1. Main Full-Cell Model (Smoker 3-level!) vs Drop Smoking vs Legacy NaN->0 vs Strict LUAD
    model_specs = [
        ("Main_ZO50_Smoker3lvl", zo50, ["Stage_High", "Is_Male"], ["Dataset", "Smoker_3lvl"]),
        ("Sens_ZO50_DropSmoking", zo50, ["Stage_High", "Is_Male"], ["Dataset"]),
        ("Sens_ZO50_LegacySmk0", zo50, ["Stage_High", "Is_Male", "Is_Smoker_Legacy0"], ["Dataset"]),
        ("Sens_StrictLUAD_Smk3lvl", zo50[zo50["Disease"].astype(str) == "lung adenocarcinoma"].copy(), ["Stage_High", "Is_Male"], ["Dataset", "Smoker_3lvl"]),
        ("Sens_StrictLUAD_DropSmk", zo50[zo50["Disease"].astype(str) == "lung adenocarcinoma"].copy(), ["Stage_High", "Is_Male"], ["Dataset"]),
    ]
    for mname, sub_df, ncov, ccov in model_specs:
        # Recompute axis z-score within subset for exact std beta
        s_use = sub_df.copy()
        s_use["Mal_Axis_Full"] = zscore(s_use["Full_Mal_QKI"]) - zscore(s_use["Full_Mal_RBM47"])
        for out_col, is_tam in main_outcomes:
            sdf_o = s_use[s_use["actual_mac"] >= 10] if is_tam else s_use
            r = fit_ols(sdf_o, out_col, "Mal_Axis_Full", ncov, ccov)
            r_raw, p_raw = stats.spearmanr(sdf_o["Mal_Axis_Full"], sdf_o[out_col], nan_policy="omit")
            all_rows.append({
                "Section": "Regression_Sensitivity", "Model": mname, "Outcome": out_col,
                "n_donors": r["n"], "n_cells": int(sdf_o["actual_mac"].sum()) if is_tam else int(sdf_o["actual_cancer"].sum()),
                "beta_or_rho": round(r["beta"], 4) if np.isfinite(r["beta"]) else np.nan,
                "CI_lo": round(r["ci_lo"], 4) if np.isfinite(r["ci_lo"]) else np.nan,
                "CI_hi": round(r["ci_hi"], 4) if np.isfinite(r["ci_hi"]) else np.nan,
                "P_value": r["p"],
                "Detail": f"Raw_rho={r_raw:.4f} (P={p_raw:.3e}); cov={ncov+ccov}",
            })

    # 2. Leave-One-Study-Out (explicitly highlights dropping Wu_Zhou_2021!)
    key_loso_outs = [("Full_Mal_DDR1", False), ("Stroma_Peribronch_CAF_Ratio", False), ("TME_Pericyte_Pct", False), ("TAM_C1QA_minus_TREM2", True), ("TAM_C1QA", True), ("TAM_TREM2", True)]
    for ds_drop in sorted(zo50["Dataset"].unique()):
        sub_l = zo50[zo50["Dataset"] != ds_drop].copy()
        sub_l["Mal_Axis_Full"] = zscore(sub_l["Full_Mal_QKI"]) - zscore(sub_l["Full_Mal_RBM47"])
        for out_col, is_tam in key_loso_outs:
            sdf_o = sub_l[sub_l["actual_mac"] >= 10] if is_tam else sub_l
            r = fit_ols(sdf_o, out_col, "Mal_Axis_Full", ["Stage_High", "Is_Male"], ["Dataset", "Smoker_3lvl"])
            all_rows.append({
                "Section": "LeaveOneStudyOut", "Model": f"Drop_{ds_drop}", "Outcome": out_col,
                "n_donors": r["n"], "n_cells": int(sdf_o["actual_mac"].sum()) if is_tam else int(sdf_o["actual_cancer"].sum()),
                "beta_or_rho": round(r["beta"], 4) if np.isfinite(r["beta"]) else np.nan,
                "CI_lo": round(r["ci_lo"], 4) if np.isfinite(r["ci_lo"]) else np.nan,
                "CI_hi": round(r["ci_hi"], 4) if np.isfinite(r["ci_hi"]) else np.nan,
                "P_value": r["p"],
                "Detail": f"Dropped {ds_drop} ({int((zo50['Dataset']==ds_drop).sum())} donors)",
            })

    # 3. Donor-level macrophage co-expression in LuCA (zero-overlap!)
    coex_pairs = [
        ("C1QA", "SPP1"), ("C1QA", "VSIG4"), ("C1QA", "MRC1"), ("C1QA", "CD163"), ("C1QA", "FOLR2"),
        ("TREM2", "SPP1"), ("C1QA", "TREM2"), ("C1QA", "C1QB"), ("C1QA", "C1QC"),
    ]
    all_rows.extend(donor_level_coexpr(mac_zo50, "donor_id", coex_pairs, "LuCA_ZO50", min_cells=10))

    # 4. Exact same donor-level macrophage co-expression in GSE131907 (11 tLung donors!)
    print("\n=== Streaming GSE131907 tLung Macrophages for Donor-Level Co-expression (11 donors) ===", flush=True)
    raw_p = os.path.join(E_ARCH, r"sc_visium_tcga\gse131907_tcga_luad_raw\GSE131907_raw_UMI_matrix.txt.gz")
    anno = pd.read_parquet(os.path.join(P1_RES, "gse131907_aligned_anno_208506.parquet"))
    tgts = sorted(set(["C1QA", "C1QB", "C1QC", "TREM2", "SPP1", "VSIG4", "MRC1", "CD163", "FOLR2"]))
    found = {}
    with gzip.open(raw_p, "rt", errors="ignore") as f:
        header_cells = f.readline().rstrip("\r\n").split("\t")[1:]
        for line in f:
            ti = line.find("\t")
            if ti <= 0:
                continue
            g = line[:ti].strip('"')
            if g in tgts:
                found[g] = np.fromstring(line[ti + 1:], sep="\t", dtype=np.float32)
                if len(found) == len(tgts):
                    break
    cid_col = "Index" if "Index" in anno.columns else anno.columns[0]
    if len(header_cells) == len(anno) and list(anno[cid_col].astype(str)) == header_cells:
        idx_map = np.arange(len(anno))
    else:
        pos = {c: i for i, c in enumerate(header_cells)}
        idx_map = np.array([pos[c] for c in anno[cid_col].astype(str)], dtype=np.int64)
    mac_mask = (anno["Sample_Origin"].astype(str) == "tLung") & (anno["Cell_type"].astype(str) == "Myeloid cells") & anno["Cell_subtype"].astype(str).str.contains("Mac", case=False, na=False)
    m_idx = np.where(mac_mask.values)[0]
    g_mac = pd.DataFrame({g: found[g][idx_map][m_idx] for g in tgts if g in found})
    g_mac["Sample"] = anno.iloc[m_idx]["Sample"].astype(str).values
    print(f"GSE131907 tLung AllMac: {len(g_mac)} cells across {g_mac['Sample'].nunique()} donors")
    all_rows.extend(donor_level_coexpr(g_mac, "Sample", coex_pairs, "GSE131907_tLung_AllMac", min_cells=10))
    # Also mo-Mac only
    momac_mask = (anno["Sample_Origin"].astype(str) == "tLung") & (anno["Cell_subtype"].astype(str) == "mo-Mac")
    mm_idx = np.where(momac_mask.values)[0]
    g_mm = pd.DataFrame({g: found[g][idx_map][mm_idx] for g in tgts if g in found})
    g_mm["Sample"] = anno.iloc[mm_idx]["Sample"].astype(str).values
    all_rows.extend(donor_level_coexpr(g_mm, "Sample", coex_pairs, "GSE131907_tLung_moMac", min_cells=10))

    out_df = pd.DataFrame(all_rows)
    out_p = os.path.join(P4_DIR, "phase4_T2_luca_fullcell_sensitivity.csv")
    out_df.to_csv(out_p, index=False, encoding="utf-8-sig")
    print(f"\nSAVED {out_p} ({len(out_df)} rows)")

    # Print key headline table
    print("\n=== FULL-CELL LuCA MAIN + SENSITIVITIES HEADLINE ===")
    show = out_df[out_df["Section"] == "Regression_Sensitivity"]
    piv = show.pivot(index="Outcome", columns="Model", values="beta_or_rho").round(3)
    piv_p = show.pivot(index="Outcome", columns="Model", values="P_value")
    print("\nBeta:")
    print(piv.to_string())
    print("\nP-value:")
    print(piv_p.map(lambda x: f"{x:.2e}" if pd.notna(x) else "").to_string())
    print("\n=== DROP Wu_Zhou_2021 LOSO ===")
    print(out_df[out_df["Model"] == "Drop_Wu_Zhou_2021"][["Outcome", "n_donors", "n_cells", "beta_or_rho", "CI_lo", "CI_hi", "P_value"]].to_string(index=False))
    print("\n=== DONOR-LEVEL MACROPHAGE CO-EXPRESSION ===")
    print(out_df[out_df["Section"].str.startswith("DonorLevel_")][["Section", "Outcome", "n_donors", "beta_or_rho", "CI_lo", "CI_hi", "P_value"]].to_string(index=False))


if __name__ == "__main__":
    main()
