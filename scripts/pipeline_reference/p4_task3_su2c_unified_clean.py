#!/usr/bin/env python3
"""
Phase 4 Task 3: SU2C-MARK Unified CleanNoNOTCH3 BOR & OS Audit
Strict sandbox output -> phase4_upstream_rebuild/phase4_T3_su2c_unified_clean_bor_os.csv
(plus auxiliary 3x3 reclassification table phase4_T3_su2c_3x3_reclass.csv and summary json).

Compares TWO transparent CleanNoNOTCH3 thresholds + Legacy reference:
  1. External_4GEO_FrozenCut: HotIndex_NoNOTCH3 2/3-quantile computed ONLY on corrected 4-GEO (n=89, 28R).
  2. Internal_SU2C_Cut153:    HotIndex_NoNOTCH3 2/3-quantile computed within SU2C-MARK (n=153).
  3. Legacy_Cut153 (Ref):     HotIndex_Legacy   2/3-quantile within SU2C-MARK (n=153), for 3x3 reclassification.

Computes:
  - BOR (All NSCLC n=137; LUAD only n=103): 3-state Wilson 95% CIs, pairwise Fisher OR [95% CI] & P
    (Hot_vs_PooledCold, Hot_vs_ColdB, Hot_vs_ColdA, ColdB_vs_ColdA), plus unified CleanNoNOTCH3 AUC/DeLong.
  - OS (n=143): KM medians [95% CI], global log-rank P, pairwise Cox HR [95% CI] & P
    (ColdB_vs_Hot, ColdA_vs_Hot, ColdB_vs_ColdA), Schoenfeld PH test, risk table & delta-RMST at 24/30/36 mo.
  - Compact multivariable Cox model checking available clinical covariates (Age, Sex, Histology, Line, PD-L1, TMB).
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
import json
import numpy as np
import pandas as pd
from scipy import stats
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.utils import restricted_mean_survival_time
from lifelines.statistics import proportional_hazard_test, multivariate_logrank_test, logrank_test
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

PROJ_G = str(_REL_ROOT)
P1_DIR = os.path.join(PROJ_G, r"planA_phase2_audit\final_freeze\phase1_final_refreeze")
OUT_DIR = os.path.join(PROJ_G, r"planA_phase2_audit\final_freeze\phase4_upstream_rebuild")
D_SU2C = str(_REL_RAW / "su2c_mark")
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, P1_DIR)
import run_phase1_task2_icb_refreeze as p1icb


def km_median_ci(kmf):
    med = float(kmf.median_survival_time_)
    ci_df = kmf.confidence_interval_survival_function_
    lo_col, hi_col = ci_df.columns[0], ci_df.columns[1]
    t = ci_df.index.values
    lo_s = ci_df[lo_col].values
    hi_s = ci_df[hi_col].values
    lo_hit = t[lo_s <= 0.5]
    hi_hit = t[hi_s <= 0.5]
    lo = float(lo_hit[0]) if len(lo_hit) > 0 else np.nan
    hi = float(hi_hit[0]) if len(hi_hit) > 0 else np.nan
    return med, lo, hi


def classify_3state(df, hot_col, exc_col, cut):
    return [
        "Inflamed_Hot" if r[hot_col] >= cut else ("Cold_A_Desert" if r["Desert_RBM47_DDR1"] >= r[exc_col] else "Cold_B_Excluded")
        for _, r in df.iterrows()
    ]


def fast_km_rmst(times, events, tau):
    """Exact Kaplan-Meier RMST up to tau via NumPy (100x faster than lifelines inside bootstrap)."""
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=float)
    order = np.argsort(t)
    t = t[order]
    e = e[order]
    # Keep only unique event times < tau
    ut, idx_start, counts = np.unique(t, return_index=True, return_counts=True)
    # Sum events at each unique time
    d_at = np.add.reduceat(e, idx_start)
    # Number at risk just before each unique time
    n_tot = len(t)
    at_risk = n_tot - idx_start
    surv = 1.0
    prev_t = 0.0
    area = 0.0
    for ti, di, ni in zip(ut, d_at, at_risk):
        if ti >= tau:
            area += surv * (tau - prev_t)
            return float(area)
        area += surv * (ti - prev_t)
        if di > 0 and ni > 0:
            surv *= (1.0 - di / ni)
        prev_t = ti
    area += surv * (tau - prev_t)
    return float(area)


def rmst_and_diffs(os_df, state_col, taus=(24.0, 30.0, 36.0), n_boot=2000, seed=2026):
    rng = np.random.default_rng(seed)
    out = []
    states = ["Inflamed_Hot", "Cold_A_Desert", "Cold_B_Excluded"]
    for tau in taus:
        pts, boots = {}, {}
        for st in states:
            sub = os_df[os_df[state_col] == st]
            ta, ea = sub["OS_time"].values, sub["OS_event"].values
            kmf = KaplanMeierFitter().fit(ta, ea)
            pt_ll = float(restricted_mean_survival_time(kmf, t=tau))
            pt_np = fast_km_rmst(ta, ea, tau)
            assert abs(pt_ll - pt_np) < 1e-6, f"fast_km_rmst mismatch: {pt_np} vs {pt_ll}"
            pts[st] = pt_ll
            bv = np.empty(n_boot, dtype=float)
            nt = len(ta)
            for b in range(n_boot):
                idx = rng.integers(0, nt, nt)
                bv[b] = fast_km_rmst(ta[idx], ea[idx], tau)
            boots[st] = bv
            n_risk = int((sub["OS_time"] >= tau).sum())
            out.append({
                "Row_Type": f"OS_RMST_{int(tau)}mo", "Contrast_or_Group": st,
                "n": len(sub), "Events": int(sub["OS_event"].sum()), "At_Risk_at_tau": n_risk,
                "Est": round(pts[st], 3), "CI_lo": round(float(np.percentile(bv, 2.5)), 3),
                "CI_hi": round(float(np.percentile(bv, 97.5)), 3), "P_value": np.nan,
                "Detail": f"tau={int(tau)}mo; n_risk={n_risk}",
            })
        for g1, g0 in [("Cold_B_Excluded", "Inflamed_Hot"), ("Cold_A_Desert", "Inflamed_Hot"), ("Cold_B_Excluded", "Cold_A_Desert")]:
            diff = pts[g1] - pts[g0]
            bd = boots[g1] - boots[g0]
            se = max(float(np.std(bd, ddof=1)), 1e-12)
            p_d = float(2.0 * stats.norm.sf(abs(diff / se)))
            out.append({
                "Row_Type": f"OS_RMST_{int(tau)}mo_Diff", "Contrast_or_Group": f"{g1}_minus_{g0}",
                "n": len(os_df), "Events": int(os_df["OS_event"].sum()), "At_Risk_at_tau": int((os_df["OS_time"] >= tau).sum()),
                "Est": round(diff, 3), "CI_lo": round(float(np.percentile(bd, 2.5)), 3),
                "CI_hi": round(float(np.percentile(bd, 97.5)), 3), "P_value": p_d,
                "Detail": f"boot_se={se:.3f}",
            })
    return out


def main():
    print("=== PHASE 4 TASK 3: SU2C-MARK UNIFIED CleanNoNOTCH3 BOR & OS ===", flush=True)
    geo_list, su2c = p1icb.load_all_icb()
    geo_pool = pd.concat(geo_list, axis=0)
    assert len(geo_pool) == 89 and int(geo_pool["Responder"].sum()) == 28

    # Load SU2C clinical covariates for compact multivariable Cox
    s1 = pd.read_excel(os.path.join(D_SU2C, "Table_S1_Clinical_Annotations.xlsx"), sheet_name=0, skiprows=2)
    s1 = s1.dropna(subset=["Harmonized_SU2C_Participant_ID_v2"]).drop_duplicates("Harmonized_SU2C_Participant_ID_v2").set_index("Harmonized_SU2C_Participant_ID_v2")
    tmb_df = pd.read_csv(os.path.join(D_SU2C, "SU2C-MARK_Harmonized_Exome_TMB_Signatures_v1.txt"), sep="\t")
    print("TMB columns:", list(tmb_df.columns))
    tmb_id_col = [c for c in tmb_df.columns if "Participant" in c or "Sample" in c][0]
    tmb_val_col = [c for c in tmb_df.columns if "TMB" in c.upper() or "NONSILENT" in c.upper() or "RATE" in c.upper()][0]
    tmb_df["pid"] = tmb_df[tmb_id_col].astype(str).apply(lambda s: "-".join(s.split("-")[:3]))
    tmb_s = pd.to_numeric(tmb_df.drop_duplicates("pid").set_index("pid")[tmb_val_col], errors="coerce")

    su2c["Age"] = pd.to_numeric(s1.reindex(su2c.index)["Patient_Age_at_Diagnosis"], errors="coerce")
    su2c["Sex_Male"] = (s1.reindex(su2c.index)["Patient_Sex"].astype(str).str.upper().str.startswith("M")).astype(float)
    su2c.loc[s1.reindex(su2c.index)["Patient_Sex"].isna(), "Sex_Male"] = np.nan
    su2c["Is_LUAD"] = su2c["Histology"].str.contains("Adeno|LUAD", case=False, na=False).astype(float)
    su2c["Line_of_Therapy"] = pd.to_numeric(s1.reindex(su2c.index)["Line_of_Therapy"], errors="coerce")
    su2c["PDL1_TPS"] = pd.to_numeric(s1.reindex(su2c.index)["PDL1_TPS"], errors="coerce")
    su2c["Prior_Platinum"] = pd.to_numeric(s1.reindex(su2c.index)["Prior_Platinum"], errors="coerce")
    su2c["TMB"] = tmb_s.reindex(su2c.index).values
    su2c["LogTMB"] = np.log1p(su2c["TMB"].clip(lower=0))

    print("\nCovariate completeness in OS (n=143):")
    os_cov_check = su2c.dropna(subset=["OS_time", "OS_event"])
    for c in ["Age", "Sex_Male", "Is_LUAD", "Line_of_Therapy", "PDL1_TPS", "Prior_Platinum", "TMB", "ABSOLUTE_Purity"]:
        print(f"  {c:18s}: non-null = {int(os_cov_check[c].notna().sum())}/{len(os_cov_check)}")

    # Define thresholds
    cut_ext_4geo = float(geo_pool["HotIndex_NoNOTCH3"].quantile(2.0 / 3.0))
    cut_int_153 = float(su2c["HotIndex_NoNOTCH3"].quantile(2.0 / 3.0))
    cut_leg_153 = float(su2c["HotIndex_Legacy"].quantile(2.0 / 3.0))
    print(f"\nThresholds: Ext_4GEO_Clean={cut_ext_4geo:.4f} | Int_SU2C153_Clean={cut_int_153:.4f} | Legacy153={cut_leg_153:.4f}")

    su2c["State_Clean_Ext4GEO"] = classify_3state(su2c, "HotIndex_NoNOTCH3", "Excluded_NoNOTCH3", cut_ext_4geo)
    su2c["State_Clean_Int153"] = classify_3state(su2c, "HotIndex_NoNOTCH3", "Excluded_NoNOTCH3", cut_int_153)
    su2c["State_Legacy_Int153"] = classify_3state(su2c, "HotIndex_Legacy", "Excluded_Legacy", cut_leg_153)

    # Save 3x3 reclassification matrices (All 153, BOR 137, OS 143)
    reclass_rows = []
    for sub_name, sub_df in [
        ("SU2C_All_n153", su2c),
        ("SU2C_BOR_n137", su2c.dropna(subset=["Responder"])),
        ("SU2C_OS_n143", su2c.dropna(subset=["OS_time", "OS_event"])),
    ]:
        for cmp_col, cmp_lbl in [("State_Clean_Int153", "Clean_Int153_vs_Legacy_Int153"), ("State_Clean_Ext4GEO", "Clean_Ext4GEO_vs_Legacy_Int153")]:
            ct = pd.crosstab(sub_df["State_Legacy_Int153"], sub_df[cmp_col]).reindex(
                index=["Inflamed_Hot", "Cold_A_Desert", "Cold_B_Excluded"],
                columns=["Inflamed_Hot", "Cold_A_Desert", "Cold_B_Excluded"],
                fill_value=0,
            )
            agree = float(np.trace(ct.values) / ct.values.sum())
            print(f"\n3x3 Reclass [{sub_name} | {cmp_lbl}] agreement={100*agree:.1f}%:")
            print(ct.to_string())
            for rlab in ct.index:
                for clab in ct.columns:
                    reclass_rows.append({
                        "Subset": sub_name, "Comparison": cmp_lbl,
                        "Legacy_State": rlab, "Clean_State": clab,
                        "Count": int(ct.loc[rlab, clab]),
                        "Overall_Agreement_Pct": round(100.0 * agree, 2),
                    })
    pd.DataFrame(reclass_rows).to_csv(os.path.join(OUT_DIR, "phase4_T3_su2c_3x3_reclass.csv"), index=False)

    # Fit unified CleanNoNOTCH3 BOR & OS across both Clean thresholds + Legacy Ref
    all_rows = []
    y_tr = geo_pool["Responder"].astype(int).values
    clf_m1 = LogisticRegression(C=1.0, solver="lbfgs").fit(geo_pool[["CD8_Effector"]].values, y_tr)
    clf_m3 = LogisticRegression(C=1.0, solver="lbfgs").fit(geo_pool[["CD8_Effector", "Desert_RBM47_DDR1", "Excluded_NoNOTCH3"]].values, y_tr)
    clf_m3l = LogisticRegression(C=1.0, solver="lbfgs").fit(geo_pool[["CD8_Effector", "Desert_RBM47_DDR1", "Excluded_Legacy"]].values, y_tr)

    schemes = [
        ("CleanNoNOTCH3_Ext4GEO_Cut", "State_Clean_Ext4GEO", cut_ext_4geo),
        ("CleanNoNOTCH3_Int153_Cut", "State_Clean_Int153", cut_int_153),
        ("Legacy_Int153_Ref", "State_Legacy_Int153", cut_leg_153),
    ]

    # BOR (n=137 All NSCLC, n=103 LUAD)
    bor_all = su2c.dropna(subset=["Responder"]).copy()
    bor_luad = bor_all[bor_all["Is_LUAD"] == 1.0].copy()
    assert len(bor_all) == 137 and len(bor_luad) == 103

    for scope_name, sdf in [("BOR_All_NSCLC_n137", bor_all), ("BOR_LUAD_n103", bor_luad)]:
        ys = sdf["Responder"].astype(int).values
        # AUCs (once per scope)
        p_cd8 = clf_m1.predict_proba(sdf[["CD8_Effector"]].values)[:, 1]
        p_m3c = clf_m3.predict_proba(sdf[["CD8_Effector", "Desert_RBM47_DDR1", "Excluded_NoNOTCH3"]].values)[:, 1]
        p_m3l = clf_m3l.predict_proba(sdf[["CD8_Effector", "Desert_RBM47_DDR1", "Excluded_Legacy"]].values)[:, 1]
        for mn, pr in [("M1_CD8_Only", p_cd8), ("M3_CleanNoNOTCH3", p_m3c), ("M3_Legacy", p_m3l), ("HotIndex_CleanNoNOTCH3", sdf["HotIndex_NoNOTCH3"].values), ("HotIndex_Legacy", sdf["HotIndex_Legacy"].values)]:
            a1, ac, dd, dlo, dhi, pv = p1icb.delong_roc_test(ys, pr, p_cd8)
            blo, bhi = p1icb.bootstrap_auc_ci(ys, pr, n_boot=2000, seed=42)
            all_rows.append({
                "Scheme": "Unified_Score_AUC", "Endpoint_Scope": scope_name, "Threshold": np.nan,
                "Row_Type": "BOR_AUC", "Contrast_or_Group": mn,
                "n": len(sdf), "Events": int(ys.sum()), "At_Risk_at_tau": np.nan,
                "Est": round(a1, 4), "CI_lo": round(blo, 4), "CI_hi": round(bhi, 4),
                "P_value": pv, "Delta_AUC_vs_CD8": round(dd, 4),
                "Detail": f"Delta_CI95=[{dlo:+.4f},{dhi:+.4f}]; CD8_AUC={ac:.4f}",
            })
        # Also DeLong Clean vs Legacy
        ac, al, dd, dlo, dhi, pv = p1icb.delong_roc_test(ys, p_m3c, p_m3l)
        all_rows.append({
            "Scheme": "Unified_Score_AUC", "Endpoint_Scope": scope_name, "Threshold": np.nan,
            "Row_Type": "BOR_AUC_Diff", "Contrast_or_Group": "M3_Clean_minus_M3_Legacy",
            "n": len(sdf), "Events": int(ys.sum()), "At_Risk_at_tau": np.nan,
            "Est": round(dd, 4), "CI_lo": round(dlo, 4), "CI_hi": round(dhi, 4),
            "P_value": pv, "Delta_AUC_vs_CD8": np.nan,
            "Detail": f"Clean={ac:.4f} vs Legacy={al:.4f}",
        })

        for sch_lbl, col, cut_val in schemes:
            sc = {}
            for st in ["Inflamed_Hot", "Cold_A_Desert", "Cold_B_Excluded"]:
                m = sdf[col] == st
                k, n = int(sdf.loc[m, "Responder"].sum()), int(m.sum())
                p, lo, hi = p1icb.wilson_ci(k, n)
                sc[st] = (k, n - k, n)
                all_rows.append({
                    "Scheme": sch_lbl, "Endpoint_Scope": scope_name, "Threshold": round(cut_val, 4),
                    "Row_Type": "BOR_Rate_Wilson95", "Contrast_or_Group": st,
                    "n": n, "Events": k, "At_Risk_at_tau": np.nan,
                    "Est": round(100.0 * p, 2), "CI_lo": round(100.0 * lo, 2), "CI_hi": round(100.0 * hi, 2),
                    "P_value": np.nan, "Delta_AUC_vs_CD8": np.nan,
                    "Detail": f"{k}/{n} ({100*p:.1f}%)",
                })
            for cname, (a, b), (c, d) in [
                ("Hot_vs_PooledCold", (sc["Inflamed_Hot"][0], sc["Inflamed_Hot"][1]),
                 (sc["Cold_A_Desert"][0] + sc["Cold_B_Excluded"][0], sc["Cold_A_Desert"][1] + sc["Cold_B_Excluded"][1])),
                ("Hot_vs_ColdB", (sc["Inflamed_Hot"][0], sc["Inflamed_Hot"][1]), (sc["Cold_B_Excluded"][0], sc["Cold_B_Excluded"][1])),
                ("Hot_vs_ColdA", (sc["Inflamed_Hot"][0], sc["Inflamed_Hot"][1]), (sc["Cold_A_Desert"][0], sc["Cold_A_Desert"][1])),
                ("ColdB_vs_ColdA", (sc["Cold_B_Excluded"][0], sc["Cold_B_Excluded"][1]), (sc["Cold_A_Desert"][0], sc["Cold_A_Desert"][1])),
            ]:
                od, lo, hi, pv = p1icb.fisher_or_ci(a, b, c, d)
                all_rows.append({
                    "Scheme": sch_lbl, "Endpoint_Scope": scope_name, "Threshold": round(cut_val, 4),
                    "Row_Type": "BOR_Fisher_OR", "Contrast_or_Group": cname,
                    "n": len(sdf), "Events": int(ys.sum()), "At_Risk_at_tau": np.nan,
                    "Est": round(od, 4), "CI_lo": round(lo, 4), "CI_hi": round(hi, 4),
                    "P_value": pv, "Delta_AUC_vs_CD8": np.nan,
                    "Detail": f"{a}/{a+b} vs {c}/{c+d}",
                })

    # OS (n=143)
    os_df = su2c.dropna(subset=["OS_time", "OS_event"]).copy()
    assert len(os_df) == 143
    for sch_lbl, col, cut_val in schemes:
        mlr = multivariate_logrank_test(os_df["OS_time"], os_df[col], os_df["OS_event"])
        all_rows.append({
            "Scheme": sch_lbl, "Endpoint_Scope": "OS_n143", "Threshold": round(cut_val, 4),
            "Row_Type": "OS_Global_LogRank", "Contrast_or_Group": "3State_Global",
            "n": 143, "Events": int(os_df["OS_event"].sum()), "At_Risk_at_tau": np.nan,
            "Est": round(float(mlr.test_statistic), 4), "CI_lo": np.nan, "CI_hi": np.nan,
            "P_value": float(mlr.p_value), "Delta_AUC_vs_CD8": np.nan,
            "Detail": f"chi2={mlr.test_statistic:.4f}",
        })
        # Pairwise log-rank Cold B vs Cold A
        sub_ba = os_df[os_df[col].isin(["Cold_B_Excluded", "Cold_A_Desert"])]
        lr_ba = logrank_test(
            sub_ba.loc[sub_ba[col] == "Cold_B_Excluded", "OS_time"],
            sub_ba.loc[sub_ba[col] == "Cold_A_Desert", "OS_time"],
            sub_ba.loc[sub_ba[col] == "Cold_B_Excluded", "OS_event"],
            sub_ba.loc[sub_ba[col] == "Cold_A_Desert", "OS_event"],
        )
        all_rows.append({
            "Scheme": sch_lbl, "Endpoint_Scope": "OS_n143", "Threshold": round(cut_val, 4),
            "Row_Type": "OS_Pairwise_LogRank", "Contrast_or_Group": "ColdB_vs_ColdA",
            "n": len(sub_ba), "Events": int(sub_ba["OS_event"].sum()), "At_Risk_at_tau": np.nan,
            "Est": round(float(lr_ba.test_statistic), 4), "CI_lo": np.nan, "CI_hi": np.nan,
            "P_value": float(lr_ba.p_value), "Delta_AUC_vs_CD8": np.nan, "Detail": "",
        })

        # Univariable Cox (ref = Hot) + PH test
        cdf = os_df[["OS_time", "OS_event"]].copy()
        cdf["Is_ColdA"] = (os_df[col] == "Cold_A_Desert").astype(float)
        cdf["Is_ColdB"] = (os_df[col] == "Cold_B_Excluded").astype(float)
        cph = CoxPHFitter().fit(cdf, duration_col="OS_time", event_col="OS_event")
        ph = proportional_hazard_test(cph, cdf, time_transform="rank")
        chi2_g = float(ph.summary["test_statistic"].sum())
        all_rows.append({
            "Scheme": sch_lbl, "Endpoint_Scope": "OS_n143", "Threshold": round(cut_val, 4),
            "Row_Type": "OS_Schoenfeld_PH", "Contrast_or_Group": "Global_PH_df2",
            "n": 143, "Events": int(os_df["OS_event"].sum()), "At_Risk_at_tau": np.nan,
            "Est": round(chi2_g, 4), "CI_lo": np.nan, "CI_hi": np.nan,
            "P_value": float(stats.chi2.sf(chi2_g, df=2)), "Delta_AUC_vs_CD8": np.nan, "Detail": "",
        })
        for v, lbl in [("Is_ColdB", "ColdB_vs_Hot"), ("Is_ColdA", "ColdA_vs_Hot")]:
            hr = float(np.exp(cph.params_[v]))
            ci = np.exp(cph.confidence_intervals_.loc[v].values)
            all_rows.append({
                "Scheme": sch_lbl, "Endpoint_Scope": "OS_n143", "Threshold": round(cut_val, 4),
                "Row_Type": "OS_Cox_HR_Univ", "Contrast_or_Group": lbl,
                "n": 143, "Events": int(os_df["OS_event"].sum()), "At_Risk_at_tau": np.nan,
                "Est": round(hr, 4), "CI_lo": round(float(ci[0]), 4), "CI_hi": round(float(ci[1]), 4),
                "P_value": float(cph.summary.loc[v, "p"]), "Delta_AUC_vs_CD8": np.nan,
                "Detail": f"PH_P={float(ph.summary.loc[v, 'p']):.4f}",
            })
        # Cold B vs Cold A Cox HR
        cdf_ba = sub_ba[["OS_time", "OS_event"]].copy()
        cdf_ba["Is_ColdB"] = (sub_ba[col] == "Cold_B_Excluded").astype(float)
        cph_ba = CoxPHFitter().fit(cdf_ba, duration_col="OS_time", event_col="OS_event")
        hr = float(np.exp(cph_ba.params_["Is_ColdB"]))
        ci = np.exp(cph_ba.confidence_intervals_.loc["Is_ColdB"].values)
        all_rows.append({
            "Scheme": sch_lbl, "Endpoint_Scope": "OS_n143", "Threshold": round(cut_val, 4),
            "Row_Type": "OS_Cox_HR_Univ", "Contrast_or_Group": "ColdB_vs_ColdA",
            "n": len(sub_ba), "Events": int(sub_ba["OS_event"].sum()), "At_Risk_at_tau": np.nan,
            "Est": round(hr, 4), "CI_lo": round(float(ci[0]), 4), "CI_hi": round(float(ci[1]), 4),
            "P_value": float(cph_ba.summary.loc["Is_ColdB", "p"]), "Delta_AUC_vs_CD8": np.nan, "Detail": "",
        })

        # Compact Multivariable Cox: Age + Sex_Male + Is_LUAD + Line_of_Therapy (widely complete!)
        mcols = ["OS_time", "OS_event", "Age", "Sex_Male", "Is_LUAD", "Line_of_Therapy"]
        mv_sub = os_df[mcols + [col]].dropna().copy()
        if len(mv_sub) >= 80:
            mv_df = mv_sub[["OS_time", "OS_event"]].copy()
            mv_df["Is_ColdA"] = (mv_sub[col] == "Cold_A_Desert").astype(float)
            mv_df["Is_ColdB"] = (mv_sub[col] == "Cold_B_Excluded").astype(float)
            mv_df["Age_z"] = p1icb.zscore(mv_sub["Age"]).values
            mv_df["Sex_Male"] = mv_sub["Sex_Male"].values
            mv_df["Is_LUAD"] = mv_sub["Is_LUAD"].values
            mv_df["Line_of_Therapy"] = mv_sub["Line_of_Therapy"].values
            cph_mv = CoxPHFitter().fit(mv_df, duration_col="OS_time", event_col="OS_event")
            for v, lbl in [("Is_ColdB", "ColdB_vs_Hot_Adj_AgeSexHistLine"), ("Is_ColdA", "ColdA_vs_Hot_Adj_AgeSexHistLine")]:
                hr = float(np.exp(cph_mv.params_[v]))
                ci = np.exp(cph_mv.confidence_intervals_.loc[v].values)
                all_rows.append({
                    "Scheme": sch_lbl, "Endpoint_Scope": f"OS_MV_n{len(mv_df)}", "Threshold": round(cut_val, 4),
                    "Row_Type": "OS_Cox_HR_Multivar", "Contrast_or_Group": lbl,
                    "n": len(mv_df), "Events": int(mv_df["OS_event"].sum()), "At_Risk_at_tau": np.nan,
                    "Est": round(hr, 4), "CI_lo": round(float(ci[0]), 4), "CI_hi": round(float(ci[1]), 4),
                    "P_value": float(cph_mv.summary.loc[v, "p"]), "Delta_AUC_vs_CD8": np.nan,
                    "Detail": "Adj: Age_z + Sex_Male + Is_LUAD + Line_of_Therapy",
                })
        # Also if PDL1_TPS & TMB subset >= 50
        mv2_sub = os_df[["OS_time", "OS_event", "Age", "Sex_Male", "Is_LUAD", "Line_of_Therapy", "PDL1_TPS", "LogTMB", col]].dropna().copy()
        if len(mv2_sub) >= 50:
            mv2 = mv2_sub[["OS_time", "OS_event"]].copy()
            mv2["Is_ColdA"] = (mv2_sub[col] == "Cold_A_Desert").astype(float)
            mv2["Is_ColdB"] = (mv2_sub[col] == "Cold_B_Excluded").astype(float)
            mv2["Age_z"] = p1icb.zscore(mv2_sub["Age"]).values
            mv2["Sex_Male"] = mv2_sub["Sex_Male"].values
            mv2["Is_LUAD"] = mv2_sub["Is_LUAD"].values
            mv2["Line"] = mv2_sub["Line_of_Therapy"].values
            mv2["PDL1_z"] = p1icb.zscore(mv2_sub["PDL1_TPS"]).values
            mv2["LogTMB_z"] = p1icb.zscore(mv2_sub["LogTMB"]).values
            try:
                cph_mv2 = CoxPHFitter(penalizer=0.05).fit(mv2, duration_col="OS_time", event_col="OS_event")
                for v, lbl in [("Is_ColdB", "ColdB_vs_Hot_Adj_PlusPDL1TMB"), ("Is_ColdA", "ColdA_vs_Hot_Adj_PlusPDL1TMB")]:
                    hr = float(np.exp(cph_mv2.params_[v]))
                    ci = np.exp(cph_mv2.confidence_intervals_.loc[v].values)
                    all_rows.append({
                        "Scheme": sch_lbl, "Endpoint_Scope": f"OS_MV_PDL1TMB_n{len(mv2)}", "Threshold": round(cut_val, 4),
                        "Row_Type": "OS_Cox_HR_Multivar_PDL1TMB", "Contrast_or_Group": lbl,
                        "n": len(mv2), "Events": int(mv2["OS_event"].sum()), "At_Risk_at_tau": np.nan,
                        "Est": round(hr, 4), "CI_lo": round(float(ci[0]), 4), "CI_hi": round(float(ci[1]), 4),
                        "P_value": float(cph_mv2.summary.loc[v, "p"]), "Delta_AUC_vs_CD8": np.nan,
                        "Detail": "Adj: Age+Sex+LUAD+Line+PDL1+LogTMB (L2=0.05)",
                    })
            except Exception as e:
                print(f"  WARN MV2 ({sch_lbl}): {e}")

        # KM Medians + 95% CI + Risk Table
        for st in ["Inflamed_Hot", "Cold_A_Desert", "Cold_B_Excluded"]:
            sub = os_df[os_df[col] == st]
            kmf = KaplanMeierFitter().fit(sub["OS_time"], sub["OS_event"])
            med, mlo, mhi = km_median_ci(kmf)
            risk_str = f"t0={len(sub)}, t12={int((sub['OS_time']>=12).sum())}, t24={int((sub['OS_time']>=24).sum())}, t30={int((sub['OS_time']>=30).sum())}, t36={int((sub['OS_time']>=36).sum())}"
            all_rows.append({
                "Scheme": sch_lbl, "Endpoint_Scope": "OS_n143", "Threshold": round(cut_val, 4),
                "Row_Type": "OS_KM_Median", "Contrast_or_Group": st,
                "n": len(sub), "Events": int(sub["OS_event"].sum()), "At_Risk_at_tau": int((sub["OS_time"] >= 24).sum()),
                "Est": round(med, 2), "CI_lo": round(mlo, 2) if np.isfinite(mlo) else np.nan,
                "CI_hi": round(mhi, 2) if np.isfinite(mhi) else np.nan,
                "P_value": np.nan, "Delta_AUC_vs_CD8": np.nan, "Detail": risk_str,
            })

        # RMST at 24, 30, 36 mo
        for rr in rmst_and_diffs(os_df, col, taus=(24.0, 30.0, 36.0), n_boot=2000, seed=2026):
            rr["Scheme"] = sch_lbl
            rr["Endpoint_Scope"] = "OS_n143"
            rr["Threshold"] = round(cut_val, 4)
            rr["Delta_AUC_vs_CD8"] = np.nan
            all_rows.append(rr)

    out_df = pd.DataFrame(all_rows)
    out_p = os.path.join(OUT_DIR, "phase4_T3_su2c_unified_clean_bor_os.csv")
    out_df.to_csv(out_p, index=False, encoding="utf-8-sig")
    print(f"\nSAVED {out_p} ({len(out_df)} rows)")

    # Print key headline table
    print("\n=== KEY SU2C UNIFIED CleanNoNOTCH3 SUMMARY ===")
    show_types = ["BOR_Fisher_OR", "OS_Global_LogRank", "OS_Cox_HR_Univ", "OS_Cox_HR_Multivar", "OS_KM_Median", "OS_RMST_24mo_Diff", "OS_RMST_30mo_Diff", "OS_RMST_36mo_Diff"]
    sub = out_df[out_df["Row_Type"].isin(show_types) & (out_df["Endpoint_Scope"].isin(["BOR_All_NSCLC_n137", "OS_n143"]) | out_df["Row_Type"].eq("OS_Cox_HR_Multivar"))]
    print(sub[["Scheme", "Endpoint_Scope", "Row_Type", "Contrast_or_Group", "n", "Est", "CI_lo", "CI_hi", "P_value", "Detail"]].to_string(index=False))


if __name__ == "__main__":
    main()
