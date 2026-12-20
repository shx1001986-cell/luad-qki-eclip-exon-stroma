#!/usr/bin/env python3
"""
Phase 4 Task 5: DepMap 24Q2 14 CRISPR Hits Pan-Essentiality & NSCLC Histology-Adjusted Sensitivity
Also verifies full 1,150-line DepMap pan-essential rate (Chronos < -0.5).
Outputs: phase4_T5_depmap_panessential_audit.csv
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

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

DM_DIR = _REL_RAW / "depmap_24q2"
OUT_DIR = _REL_OUT

TARGETS_14 = [
    ("Cold_B", "ITGAV"), ("Cold_B", "ITGB5"), ("Cold_B", "FERMT2"), ("Cold_B", "PTK2"),
    ("Cold_B", "CDS2"), ("Cold_B", "MTOR"), ("Cold_B", "FGFR1"), ("Cold_B", "GPX4"),
    ("Cold_A", "DTL"), ("Cold_A", "SLC2A1"), ("Cold_A", "PIK3CA"), ("Cold_A", "NKX2-1"),
    ("Cold_A", "RAB6A"), ("Cold_A", "STX4"),
]
# Also check 6 Cold A surface ADC antigens for reference!
ADC_6 = ["DDR1", "NECTIN4", "TACSTD2", "ITGB6", "ERBB3", "ERBB2"]


def zscore(s):
    s = pd.to_numeric(s, errors="coerce")
    sd = s.std(ddof=1)
    return (s - s.mean()) / sd if (pd.notna(sd) and sd > 0) else pd.Series(np.nan, index=s.index)


def main():
    model = pd.read_csv(DM_DIR / "Model.csv")
    cr = pd.read_csv(DM_DIR / "CRISPRGeneEffect.csv", index_col=0)
    cr.columns = [str(c).split(" (")[0].strip() for c in cr.columns]
    cr = cr.loc[:, ~cr.columns.duplicated(keep="first")]
    n_all_lines = len(cr)
    print(f"Loaded DepMap CRISPRGeneEffect: {cr.shape[0]} lines x {cr.shape[1]} genes")

    # Load expression (prefer full 24Q2 if >400 MB else E-drive top-level full copy!)
    expr_p = _REL_RAW / "depmap_24q2" / "OmicsExpressionProteinCodingGenesTPMLogp1.csv"
    if not (expr_p.exists() and expr_p.stat().st_size > 400_000_000):
        expr_p = DM_DIR / "OmicsExpressionProteinCodingGenesTPMLogp1.csv"
    print(f"Using expression file: {expr_p} ({expr_p.stat().st_size/1e6:.1f} MB)")
    expr = pd.read_csv(expr_p, index_col=0)
    expr.columns = [str(c).split(" (")[0].strip() for c in expr.columns]
    expr = expr.loc[:, ~expr.columns.duplicated(keep="first")]

    nsclc_meta = model[model["OncotreePrimaryDisease"].astype(str).str.contains("Non-Small Cell Lung", case=False, na=False)].set_index("ModelID")
    ov_nsclc = sorted(set(cr.index) & set(expr.index) & set(nsclc_meta.index))
    ov_luad = [m for m in ov_nsclc if str(nsclc_meta.loc[m, "OncotreeCode"]) == "LUAD"]
    print(f"Overlapped NSCLC n={len(ov_nsclc)} | LUAD n={len(ov_luad)}")
    hist_vc = nsclc_meta.loc[ov_nsclc, "OncotreeCode"].astype(str).value_counts()
    print("NSCLC OncotreeCode breakdown:" + "\n", hist_vc.to_string())

    ax_nsclc = zscore(expr.loc[ov_nsclc, "QKI"]) - zscore(expr.loc[ov_nsclc, "RBM47"])
    q_hi = ax_nsclc >= ax_nsclc.median()
    ax_luad = zscore(expr.loc[ov_luad, "QKI"]) - zscore(expr.loc[ov_luad, "RBM47"])
    ql_hi = ax_luad >= ax_luad.median()

    # Histology dummies (LUAD vs LUSC vs Other)
    hcode = nsclc_meta.loc[ov_nsclc, "OncotreeCode"].astype(str)
    is_lusc = (hcode == "LUSC").astype(float)
    is_other = (~hcode.isin(["LUAD", "LUSC"])).astype(float)

    rows = []
    for grp, g in TARGETS_14 + [("ADC_Ref", x) for x in ADC_6]:
        if g not in cr.columns:
            continue
        all_v = cr[g].dropna()
        pan_ess_pct = 100.0 * (all_v < -0.5).mean()
        pan_med = float(all_v.median())

        vn = cr.loc[ov_nsclc, g]
        df_n = pd.DataFrame({"y": vn, "ax": ax_nsclc, "is_lusc": is_lusc, "is_other": is_other, "q_hi": q_hi}).dropna()
        rho_n, p_n = stats.spearmanr(df_n["ax"], df_n["y"])
        ess_qhi = 100.0 * (df_n.loc[df_n["q_hi"], "y"] < -0.5).mean()
        ess_rhi = 100.0 * (df_n.loc[~df_n["q_hi"], "y"] < -0.5).mean()
        # Histology-adjusted standardized OLS
        X = sm.add_constant(pd.DataFrame({"ax": zscore(df_n["ax"]), "is_lusc": df_n["is_lusc"], "is_other": df_n["is_other"]}, index=df_n.index))
        y_z = zscore(df_n["y"])
        fit = sm.OLS(y_z, X).fit()
        b_adj = float(fit.params["ax"])
        se_adj = float(fit.bse["ax"])
        p_adj = float(fit.pvalues["ax"])
        # Unadjusted OLS for direct delta comparison
        fit0 = sm.OLS(y_z, sm.add_constant(zscore(df_n["ax"]))).fit()
        b_unadj = float(fit0.params["ax"])

        # LUAD only
        vl = cr.loc[ov_luad, g]
        df_l = pd.DataFrame({"y": vl, "ax": ax_luad, "ql_hi": ql_hi}).dropna()
        rho_l, p_l = stats.spearmanr(df_l["ax"], df_l["y"])
        ess_l_qhi = 100.0 * (df_l.loc[df_l["ql_hi"], "y"] < -0.5).mean()
        ess_l_rhi = 100.0 * (df_l.loc[~df_l["ql_hi"], "y"] < -0.5).mean()

        # Classify pan-essentiality flag
        if pan_ess_pct >= 90.0:
            flag = "PAN_ESSENTIAL_HIGH (>=90% all DepMap)"
        elif pan_ess_pct >= 50.0:
            flag = "COMMON_ESSENTIAL (50-90% all DepMap)"
        elif ess_qhi >= 95.0 and ess_rhi >= 95.0:
            flag = "NSCLC_UBIQUITOUS_ESSENTIAL"
        else:
            flag = "SELECTIVE_OR_CONTEXT_DEPENDENT"

        rows.append({
            "Group": grp, "Gene": g,
            "All_DepMap_n": len(all_v), "All_DepMap_Ess_Pct": round(pan_ess_pct, 1),
            "All_DepMap_Median_Chronos": round(pan_med, 3),
            "NSCLC_n": len(df_n), "NSCLC_rho": round(float(rho_n), 4), "NSCLC_P": float(p_n),
            "NSCLC_Ess_QKIhi_Pct": round(ess_qhi, 1), "NSCLC_Ess_RBM47hi_Pct": round(ess_rhi, 1),
            "NSCLC_Ess_Delta_pp": round(ess_qhi - ess_rhi, 1),
            "NSCLC_Unadj_OLS_beta": round(b_unadj, 4),
            "NSCLC_HistAdj_OLS_beta": round(b_adj, 4),
            "NSCLC_HistAdj_CI_lo": round(b_adj - 1.96 * se_adj, 4),
            "NSCLC_HistAdj_CI_hi": round(b_adj + 1.96 * se_adj, 4),
            "NSCLC_HistAdj_P": p_adj,
            "LUAD_n": len(df_l), "LUAD_rho": round(float(rho_l), 4), "LUAD_P": float(p_l),
            "LUAD_Ess_QKIhi_Pct": round(ess_l_qhi, 1), "LUAD_Ess_RBM47hi_Pct": round(ess_l_rhi, 1),
            "PanEssential_Flag": flag,
        })

    out = pd.DataFrame(rows)
    out.loc[out["Group"] != "ADC_Ref", "NSCLC_HistAdj_FDR14"] = multipletests(out.loc[out["Group"] != "ADC_Ref", "NSCLC_HistAdj_P"], method="fdr_bh")[1]
    out_p = OUT_DIR / "phase4_T5_depmap_panessential_audit.csv"
    out.to_csv(out_p, index=False)
    print(f"\n[SAVED] {out_p}")
    cols = ["Group","Gene","All_DepMap_Ess_Pct","NSCLC_Ess_QKIhi_Pct","NSCLC_Ess_RBM47hi_Pct","NSCLC_rho","NSCLC_HistAdj_OLS_beta","NSCLC_HistAdj_P","LUAD_rho","LUAD_P","PanEssential_Flag"]
    print(out[cols].to_string(index=False))


if __name__ == "__main__":
    main()
