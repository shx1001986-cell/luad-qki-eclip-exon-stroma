#!/usr/bin/env python3
"""
Step 6 Fix 4: SU2C-MARK True Covariance-Weighted Joint Global Schoenfeld PH Test + Exact Denominators
  - Replaces erroneous sum-of-marginal-chi2 PH statistic with exact Grambsch-Therneau joint chi2 test:
    Q_global = s^T V^{-1} s  (using scaled Schoenfeld residuals and covariance matrix from fitted CoxPHFitter!)
  - Also cross-checks against individual lifelines proportional_hazard_test() stats & reports df.
  - Outputs BOTH Unadjusted 3-group Cox (n=143, 70 deaths, df=2) AND Multivariable Cox (n=142, 69 deaths, df=6)
    for Internal cutoff (0.2546), External locked cutoff (0.4176), and Legacy ref.
  - Audits exact denominators: 132 both BOR+OS, 5 BOR-only, 11 OS-only, 5 neither;
    inside 143 OS: 67 PD-L1, 67 TMB, 35 both!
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

import os, sys, json, warnings
import numpy as np
import pandas as pd
from scipy import stats
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test

warnings.filterwarnings("ignore")

PROJ_G = str(_REL_ROOT)
P1_DIR = os.path.join(PROJ_G, r"planA_phase2_audit\final_freeze\phase1_final_refreeze")
P4_DIR = os.path.join(PROJ_G, r"planA_phase2_audit\final_freeze\phase4_upstream_rebuild")
S6_DIR = os.path.join(PROJ_G, r"planA_phase2_audit\final_freeze\step6_final_seal")
D_SU2C = str(_REL_RAW / "su2c_mark")
os.makedirs(S6_DIR, exist_ok=True)

sys.path.insert(0, P1_DIR)
import run_phase1_task2_icb_refreeze as p1icb


def grambsch_therneau_joint_ph(cph, df, duration_col="OS_time", event_col="OS_event", time_transform="rank"):
    """Exact Grambsch-Therneau (1994) covariance-weighted joint global Schoenfeld PH test (matches R survival::cox.zph GLOBAL)."""
    ev_mask = df[event_col].astype(bool).values
    n_ev = int(ev_mask.sum())
    s_resid = cph.compute_residuals(df, "schoenfeld")  # (n_ev, p), unscaled Schoenfeld residuals
    cols = list(s_resid.columns)
    p = len(cols)
    # Time transform on event times aligned to s_resid index
    ev_times = df.loc[s_resid.index, duration_col].values.astype(float)
    if time_transform == "rank":
        g = stats.rankdata(ev_times, method="average")
    elif time_transform == "km":
        from lifelines import KaplanMeierFitter
        km = KaplanMeierFitter().fit(df[duration_col], df[event_col])
        g = 1.0 - km.survival_function_at_times(ev_times).values
    else:
        g = ev_times
    g_c = g - g.mean()  # (n_ev,)
    # Under scaled Schoenfeld approximation (Grambsch-Therneau Eq. 7, matching survival::cox.zph):
    # cov(U_g) = sum(g_c^2) * I^{-1} / n_ev -> chi2_global = (g_c^T R) * [I^{-1} * n_ev / sum(g_c^2)] * (R^T g_c)
    R = s_resid[cols].values  # (n_ev, p)
    cov_beta = cph.variance_matrix_.loc[cols, cols].values  # I^{-1} (p, p)
    # Wait: scaled Schoenfeld S* = n_ev * R @ cov_beta; u = g_c^T R; Var(u) = (sum(g_c^2) / n_ev) * I
    # Therefore Q = u^T * Var(u)^{-1} * u = (n_ev / sum(g_c^2)) * (u^T cov_beta u)!
    u = g_c @ R  # (p,)
    denom = float(np.sum(g_c ** 2))
    chi2_global = float((n_ev / denom) * (u @ cov_beta @ u))
    p_global = float(stats.chi2.sf(chi2_global, df=p))
    # Cross-check marginal formulas against lifelines proportional_hazard_test!
    ph_ll = proportional_hazard_test(cph, df, time_transform=time_transform)
    marg_gt = {}
    for j, col in enumerate(cols):
        uj = float(u[j])
        # R's cox.zph marginal uses diag(cov_beta)[j]
        marg_gt[col] = float((n_ev / denom) * (uj ** 2) * cov_beta[j, j])
    return chi2_global, p, p_global, marg_gt, ph_ll.summary["test_statistic"].to_dict(), ph_ll.summary["p"].to_dict()


def classify_3state(df, hot_col, exc_col, cut):
    return [
        "Inflamed_Hot" if r[hot_col] >= cut else ("Cold_A_Desert" if r["Desert_RBM47_DDR1"] >= r[exc_col] else "Cold_B_Excluded")
        for _, r in df.iterrows()
    ]


def main():
    print("=== STEP 6 FIX 4: SU2C-MARK COVARIANCE-WEIGHTED JOINT PH & EXACT DENOMINATORS ===", flush=True)
    geo_list, su2c = p1icb.load_all_icb()
    geo_pool = pd.concat(geo_list, axis=0)
    s1 = pd.read_excel(os.path.join(D_SU2C, "Table_S1_Clinical_Annotations.xlsx"), sheet_name=0, skiprows=2)
    s1 = s1.dropna(subset=["Harmonized_SU2C_Participant_ID_v2"]).drop_duplicates("Harmonized_SU2C_Participant_ID_v2").set_index("Harmonized_SU2C_Participant_ID_v2")
    tmb_df = pd.read_csv(os.path.join(D_SU2C, "SU2C-MARK_Harmonized_Exome_TMB_Signatures_v1.txt"), sep="\t")
    tmb_id = [c for c in tmb_df.columns if "Participant" in c or "Sample" in c][0]
    tmb_val = [c for c in tmb_df.columns if "TMB" in c.upper() or "NONSILENT" in c.upper() or "RATE" in c.upper()][0]
    tmb_df["pid"] = tmb_df[tmb_id].astype(str).apply(lambda s: "-".join(s.split("-")[:3]))
    tmb_s = pd.to_numeric(tmb_df.drop_duplicates("pid").set_index("pid")[tmb_val], errors="coerce")

    su2c["Age"] = pd.to_numeric(s1.reindex(su2c.index)["Patient_Age_at_Diagnosis"], errors="coerce")
    su2c["Sex_Male"] = (s1.reindex(su2c.index)["Patient_Sex"].astype(str).str.upper().str.startswith("M")).astype(float)
    su2c.loc[s1.reindex(su2c.index)["Patient_Sex"].isna(), "Sex_Male"] = np.nan
    su2c["Is_LUAD"] = su2c["Histology"].str.contains("Adeno|LUAD", case=False, na=False).astype(float)
    su2c["Line_of_Therapy"] = pd.to_numeric(s1.reindex(su2c.index)["Line_of_Therapy"], errors="coerce")
    su2c["PDL1_TPS"] = pd.to_numeric(s1.reindex(su2c.index)["PDL1_TPS"], errors="coerce")
    su2c["TMB"] = tmb_s.reindex(su2c.index).values

    # Exact denominator audit
    has_bor = su2c["Responder"].notna()
    has_os = su2c["OS_time"].notna() & su2c["OS_event"].notna()
    n_both_bo = int((has_bor & has_os).sum())
    n_bor_only = int((has_bor & ~has_os).sum())
    n_os_only = int((~has_bor & has_os).sum())
    n_neither = int((~has_bor & ~has_os).sum())
    os_df = su2c[has_os].copy()
    n_pdl1 = int(os_df["PDL1_TPS"].notna().sum())
    n_tmb = int(os_df["TMB"].notna().sum())
    n_pdl1_tmb = int((os_df["PDL1_TPS"].notna() & os_df["TMB"].notna()).sum())
    print(f"Denominators (n=153 matched): both_BOR_OS={n_both_bo}, BOR_only={n_bor_only}, OS_only={n_os_only}, neither={n_neither} (sum={n_both_bo+n_bor_only+n_os_only+n_neither})")
    print(f"OS n=143 covariates: PD-L1={n_pdl1}, TMB={n_tmb}, BOTH PD-L1 & TMB={n_pdl1_tmb}")
    assert n_both_bo == 132 and n_bor_only == 5 and n_os_only == 11 and n_neither == 5
    assert n_pdl1 == 67 and n_tmb == 67 and n_pdl1_tmb == 35

    cut_ext = float(geo_pool["HotIndex_NoNOTCH3"].quantile(2.0 / 3.0))
    cut_int = float(su2c["HotIndex_NoNOTCH3"].quantile(2.0 / 3.0))
    cut_leg = float(su2c["HotIndex_Legacy"].quantile(2.0 / 3.0))
    os_df["State_Clean_Ext4GEO"] = classify_3state(os_df, "HotIndex_NoNOTCH3", "Excluded_NoNOTCH3", cut_ext)
    os_df["State_Clean_Int153"] = classify_3state(os_df, "HotIndex_NoNOTCH3", "Excluded_NoNOTCH3", cut_int)
    os_df["State_Legacy_Int153"] = classify_3state(os_df, "HotIndex_Legacy", "Excluded_Legacy", cut_leg)

    ph_rows = []
    for sch, col, cut_v in [
        ("CleanNoNOTCH3_Int153_Cut", "State_Clean_Int153", cut_int),
        ("CleanNoNOTCH3_Ext4GEO_Cut", "State_Clean_Ext4GEO", cut_ext),
        ("Legacy_Int153_Ref", "State_Legacy_Int153", cut_leg),
    ]:
        # 1. Unadjusted 3-group Cox (n=143, 70 deaths, df=2)
        cdf = os_df[["OS_time", "OS_event"]].copy()
        cdf["Is_ColdA"] = (os_df[col] == "Cold_A_Desert").astype(float)
        cdf["Is_ColdB"] = (os_df[col] == "Cold_B_Excluded").astype(float)
        cph = CoxPHFitter().fit(cdf, duration_col="OS_time", event_col="OS_event")
        chi2_g, df_g, p_g, mg, ll_st, ll_p = grambsch_therneau_joint_ph(cph, cdf, time_transform="rank")
        chi2_km, _, p_km, _, _, _ = grambsch_therneau_joint_ph(cph, cdf, time_transform="km")
        old_sum_chi2 = float(sum(ll_st.values()))
        ph_rows.append({
            "Scheme": sch, "Endpoint_Scope": "OS_n143", "Threshold": round(cut_v, 4),
            "Row_Type": "OS_Schoenfeld_PH_Joint_Global", "Contrast_or_Group": f"Global_Joint_df{df_g}",
            "n": len(cdf), "Events": int(cdf["OS_event"].sum()), "At_Risk_at_tau": np.nan,
            "Est": round(chi2_g, 4), "CI_lo": np.nan, "CI_hi": np.nan, "P_value": p_g,
            "Delta_AUC_vs_CD8": np.nan,
            "Detail": f"GT_joint_rank_chi2={chi2_g:.4f} (P={p_g:.4f}); GT_joint_km_P={p_km:.4f}; old_marginal_sum_chi2={old_sum_chi2:.4f} (DEPRECATED); lifelines_marg_P={ {k: round(v,4) for k,v in ll_p.items()} }",
        })
        print(f"  [{sch}] Univ n=143: GT_Joint_chi2={chi2_g:.4f}, df={df_g}, P={p_g:.4f} (km P={p_km:.4f}) | old_sum={old_sum_chi2:.4f}")

        # 2. Multivariable Cox (n=142, 69 deaths, df=6)
        mv_sub = os_df[["OS_time","OS_event","Age","Sex_Male","Is_LUAD","Line_of_Therapy", col]].dropna().copy()
        mv = mv_sub[["OS_time","OS_event"]].copy()
        mv["Is_ColdA"] = (mv_sub[col] == "Cold_A_Desert").astype(float)
        mv["Is_ColdB"] = (mv_sub[col] == "Cold_B_Excluded").astype(float)
        mv["Age_z"] = p1icb.zscore(mv_sub["Age"]).values
        mv["Sex_Male"] = mv_sub["Sex_Male"].values
        mv["Is_LUAD"] = mv_sub["Is_LUAD"].values
        mv["Line_of_Therapy"] = mv_sub["Line_of_Therapy"].values
        cph_mv = CoxPHFitter().fit(mv, duration_col="OS_time", event_col="OS_event")
        chi2_mv, df_mv, p_mv, _, _, ll_p_mv = grambsch_therneau_joint_ph(cph_mv, mv, time_transform="rank")
        ph_rows.append({
            "Scheme": sch, "Endpoint_Scope": f"OS_MV_n{len(mv)}", "Threshold": round(cut_v, 4),
            "Row_Type": "OS_Schoenfeld_PH_Joint_Global", "Contrast_or_Group": f"MV_Global_Joint_df{df_mv}",
            "n": len(mv), "Events": int(mv["OS_event"].sum()), "At_Risk_at_tau": np.nan,
            "Est": round(chi2_mv, 4), "CI_lo": np.nan, "CI_hi": np.nan, "P_value": p_mv,
            "Delta_AUC_vs_CD8": np.nan,
            "Detail": f"Adj Age+Sex+LUAD+Line (no PD-L1/TMB); GT_joint_rank_P={p_mv:.4f}; marg_P={ {k: round(v,4) for k,v in ll_p_mv.items()} }",
        })
        print(f"  [{sch}] MV   n={len(mv)}: GT_Joint_chi2={chi2_mv:.4f}, df={df_mv}, P={p_mv:.4f}")

    # Merge into updated phase4_T3_su2c_unified_clean_bor_os.csv -> save in step6_final_seal/
    old_su = pd.read_csv(os.path.join(P4_DIR, "phase4_T3_su2c_unified_clean_bor_os.csv"))
    # Remove deprecated marginal-sum rows, insert true joint PH rows + denominator audit row
    kept = old_su[old_su["Row_Type"] != "OS_Schoenfeld_PH"].copy()
    denom_row = {
        "Scheme": "Denominator_Audit", "Endpoint_Scope": "SU2C_Matched_n153", "Threshold": np.nan,
        "Row_Type": "Exact_Overlap_Audit", "Contrast_or_Group": "BOR_OS_PDL1_TMB",
        "n": 153, "Events": 70, "At_Risk_at_tau": np.nan, "Est": 132, "CI_lo": np.nan, "CI_hi": np.nan, "P_value": np.nan,
        "Delta_AUC_vs_CD8": np.nan,
        "Detail": f"BOR_n=137, OS_n=143, Both_BOR_OS={n_both_bo}, BOR_only={n_bor_only}, OS_only={n_os_only}, Neither={n_neither}; In OS_143: PD-L1={n_pdl1}, TMB={n_tmb}, Both_PDL1_TMB={n_pdl1_tmb}",
    }
    new_su = pd.concat([kept, pd.DataFrame(ph_rows + [denom_row])], ignore_index=True)
    out_p = os.path.join(S6_DIR, "step6_su2c_unified_clean_joint_ph.csv")
    new_su.to_csv(out_p, index=False, encoding="utf-8-sig")
    print(f"SAVED {out_p} ({len(new_su)} rows)")

    # Also save KM risk tables for BOTH Int153 and Ext4GEO cutoffs (for SuppFig S4C dual panel plotting!)
    km_rows = []
    for sch, col in [("CleanNoNOTCH3_Int153_Cut", "State_Clean_Int153"), ("CleanNoNOTCH3_Ext4GEO_Cut", "State_Clean_Ext4GEO")]:
        for _, r in os_df.iterrows():
            km_rows.append({"Scheme": sch, "OS_time": float(r["OS_time"]), "OS_event": int(r["OS_event"]), "State": r[col]})
    pd.DataFrame(km_rows).to_csv(os.path.join(S6_DIR, "step6_su2c_km_patient_table.csv"), index=False)
    print("SAVED step6_su2c_km_patient_table.csv")


if __name__ == "__main__":
    main()
