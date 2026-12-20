#!/usr/bin/env python3
"""
Step 5A Task 1.3: DepMap 24Q2 Genome-Wide CRISPR Scan (NSCLC n=95 / LUAD n=51 full expression overlap)
  - Exact Spearman rho, P, BH-FDR across ALL valid genes (~18,443 columns) in BOTH NSCLC (n=95) & LUAD (n=51)
  - Records exact tested denominators N_tested_NSCLC & N_tested_LUAD
  - Pan-essentiality rate across all 1,150 DepMap lines (Chronos < -0.5) & QKI-hi vs RBM47-hi
  - Flags DTL (100.0%) & MTOR (98.5%) as Excluded_PanEssential, GPX4 (67.0%) & PTK2 (51.0%) as CommonEssential_Caution
  - Explicitly verifies whether ITGAV passes genome-wide BH-FDR < 0.05 in LUAD n=51!

Outputs:
  - v2_depmap_crispr_genomewide_NSCLC95_LUAD51.csv.gz
  - v2_depmap_fig5cd_selective_audit.csv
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
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

DM_DIR = _REL_RAW / "depmap_24q2"
EXPR_FULL = _REL_RAW / "depmap_24q2" / "OmicsExpressionProteinCodingGenesTPMLogp1.csv"
V2_DIR = _REL_DATA / "freeze_v2"
V2_DIR.mkdir(parents=True, exist_ok=True)

TARGETS_14 = [
    ("Cold_B", "ITGAV"), ("Cold_B", "ITGB5"), ("Cold_B", "FERMT2"), ("Cold_B", "PTK2"),
    ("Cold_B", "CDS2"), ("Cold_B", "MTOR"), ("Cold_B", "FGFR1"), ("Cold_B", "GPX4"),
    ("Cold_A", "DTL"), ("Cold_A", "SLC2A1"), ("Cold_A", "PIK3CA"), ("Cold_A", "NKX2-1"),
    ("Cold_A", "RAB6A"), ("Cold_A", "STX4"),
]
ADC_6 = ["DDR1", "NECTIN4", "TACSTD2", "ITGB6", "ERBB3", "ERBB2"]


def zscore(s):
    s = pd.to_numeric(s, errors="coerce")
    sd = s.std(ddof=1)
    return (s - s.mean()) / sd if (pd.notna(sd) and sd > 0) else pd.Series(np.nan, index=s.index)


def run_gw_spearman(cr_sub, axis_s, label):
    genes = list(cr_sub.columns)
    ax = axis_s.values.astype(float)
    n_s, rhos, ps = [], [], []
    for g in genes:
        y = cr_sub[g].values
        m = np.isfinite(y) & np.isfinite(ax)
        k = int(m.sum())
        if k < 15 or np.std(y[m]) == 0 or np.std(ax[m]) == 0:
            n_s.append(k); rhos.append(np.nan); ps.append(np.nan)
            continue
        r, p = stats.spearmanr(ax[m], y[m])
        n_s.append(k); rhos.append(float(r)); ps.append(float(p))
    df = pd.DataFrame({"Gene": genes, f"{label}_n": n_s, f"{label}_rho": rhos, f"{label}_P": ps})
    fin = df[f"{label}_P"].notna()
    df[f"{label}_FDR"] = np.nan
    df.loc[fin, f"{label}_FDR"] = multipletests(df.loc[fin, f"{label}_P"], method="fdr_bh")[1]
    n_tested = int(fin.sum())
    print(f"  {label}: total_cols={len(genes)}, N_tested_finite={n_tested}, FDR<0.05={int((df[f'{label}_FDR']<0.05).sum())}", flush=True)
    return df, n_tested


def main():
    model = pd.read_csv(DM_DIR / "Model.csv")
    cr = pd.read_csv(DM_DIR / "CRISPRGeneEffect.csv", index_col=0)
    cr.columns = [str(c).split(" (")[0].strip() for c in cr.columns]
    cr = cr.loc[:, ~cr.columns.duplicated(keep="first")]
    print(f"Loaded CRISPRGeneEffect: {cr.shape[0]} lines x {cr.shape[1]} genes", flush=True)

    expr = pd.read_csv(EXPR_FULL, index_col=0)
    expr.columns = [str(c).split(" (")[0].strip() for c in expr.columns]
    expr = expr.loc[:, ~expr.columns.duplicated(keep="first")]
    print(f"Loaded FULL expression: {expr.shape[0]} lines x {expr.shape[1]} genes", flush=True)

    nsclc_meta = model[model["OncotreePrimaryDisease"].astype(str).str.contains("Non-Small Cell Lung", case=False, na=False)].set_index("ModelID")
    ov_nsclc = sorted(set(cr.index) & set(expr.index) & set(nsclc_meta.index))
    ov_luad = [m for m in ov_nsclc if str(nsclc_meta.loc[m, "OncotreeCode"]) == "LUAD"]
    assert len(ov_nsclc) == 95 and len(ov_luad) == 51, f"Unexpected overlap: NSCLC={len(ov_nsclc)}, LUAD={len(ov_luad)}"

    ax_nsclc = zscore(expr.loc[ov_nsclc, "QKI"]) - zscore(expr.loc[ov_nsclc, "RBM47"])
    ax_luad = zscore(expr.loc[ov_luad, "QKI"]) - zscore(expr.loc[ov_luad, "RBM47"])
    q_hi = ax_nsclc >= ax_nsclc.median()
    hcode = nsclc_meta.loc[ov_nsclc, "OncotreeCode"].astype(str)
    is_lusc = (hcode == "LUSC").astype(float)
    is_other = (~hcode.isin(["LUAD", "LUSC"])).astype(float)

    df_ns, n_test_ns = run_gw_spearman(cr.loc[ov_nsclc], ax_nsclc, "NSCLC95")
    df_lu, n_test_lu = run_gw_spearman(cr.loc[ov_luad], ax_luad, "LUAD51")

    # All-DepMap 1,150-line pan-essentiality
    all_ess = (cr < -0.5).sum(axis=0) / cr.notna().sum(axis=0) * 100.0
    all_med = cr.median(axis=0)
    all_n = cr.notna().sum(axis=0)

    gw = df_ns.merge(df_lu, on="Gene", how="outer")
    gw["All_DepMap_n"] = gw["Gene"].map(all_n)
    gw["All_DepMap_Ess_Pct"] = gw["Gene"].map(all_ess).round(2)
    gw["All_DepMap_Median_Chronos"] = gw["Gene"].map(all_med).round(4)
    gw["N_Tested_NSCLC95_Total"] = n_test_ns
    gw["N_Tested_LUAD51_Total"] = n_test_lu
    gw = gw.sort_values("NSCLC95_P", ascending=True)
    gw_p = V2_DIR / "v2_depmap_crispr_genomewide_NSCLC95_LUAD51.csv.gz"
    gw.to_csv(gw_p, index=False, compression="gzip")
    print(f"[SAVED] {gw_p} ({len(gw)} genes)", flush=True)

    # Focused Fig 5C/5D audit table (14 CRISPR hits + 6 ADC surface antigens)
    gw_idx = gw.set_index("Gene")
    rows = []
    for grp, g in TARGETS_14 + [("ADC_Surface_Antigen", x) for x in ADC_6]:
        r = gw_idx.loc[g]
        vn = cr.loc[ov_nsclc, g]
        dn = pd.DataFrame({"y": vn, "ax": ax_nsclc, "is_lusc": is_lusc, "is_other": is_other, "q_hi": q_hi}).dropna()
        ess_qhi = 100.0 * (dn.loc[dn["q_hi"], "y"] < -0.5).mean()
        ess_rhi = 100.0 * (dn.loc[~dn["q_hi"], "y"] < -0.5).mean()
        X = sm.add_constant(pd.DataFrame({"ax": zscore(dn["ax"]), "is_lusc": dn["is_lusc"], "is_other": dn["is_other"]}, index=dn.index))
        mf = sm.OLS(zscore(dn["y"]), X).fit()
        b_adj, se_adj, p_adj = float(mf.params["ax"]), float(mf.bse["ax"]), float(mf.pvalues["ax"])
        vl = cr.loc[ov_luad, g].dropna()
        ess_lu = 100.0 * (vl < -0.5).mean()
        pan_pct = float(r["All_DepMap_Ess_Pct"])
        if grp == "ADC_Surface_Antigen":
            status = "ADC_Antigen_NonEssential_Ref"
        elif pan_pct >= 90.0:
            status = "Excluded_PanEssential"
        elif pan_pct >= 50.0:
            status = "CommonEssential_Caution"
        else:
            status = "Retained_Selective_Hit"
        rows.append({
            "Group": grp, "Gene": g, "Selection_Status": status,
            "All_DepMap_n": int(r["All_DepMap_n"]), "All_DepMap_Ess_Pct": round(pan_pct, 1),
            "All_DepMap_Median_Chronos": round(float(r["All_DepMap_Median_Chronos"]), 3),
            "NSCLC95_n": int(r["NSCLC95_n"]), "NSCLC95_Tested_Denom": n_test_ns,
            "NSCLC95_rho": round(float(r["NSCLC95_rho"]), 4), "NSCLC95_P": float(r["NSCLC95_P"]), "NSCLC95_FDR": float(r["NSCLC95_FDR"]),
            "NSCLC95_Ess_QKIhi_Pct": round(ess_qhi, 1), "NSCLC95_Ess_RBM47hi_Pct": round(ess_rhi, 1),
            "NSCLC95_HistAdj_beta": round(b_adj, 4), "NSCLC95_HistAdj_CI_lo": round(b_adj - 1.96 * se_adj, 4),
            "NSCLC95_HistAdj_CI_hi": round(b_adj + 1.96 * se_adj, 4), "NSCLC95_HistAdj_P": p_adj,
            "LUAD51_n": int(r["LUAD51_n"]), "LUAD51_Tested_Denom": n_test_lu,
            "LUAD51_rho": round(float(r["LUAD51_rho"]), 4), "LUAD51_P": float(r["LUAD51_P"]), "LUAD51_FDR": float(r["LUAD51_FDR"]),
            "LUAD51_Ess_Pct": round(ess_lu, 1),
        })
    aud = pd.DataFrame(rows)
    aud_p = V2_DIR / "v2_depmap_fig5cd_selective_audit.csv"
    aud.to_csv(aud_p, index=False, encoding="utf-8-sig")
    print(f"[SAVED] {aud_p} ({len(aud)} rows)")
    print("\n=== DepMap NSCLC95 / LUAD51 GENOME-WIDE CHECK (focus: ITGAV, DTL, MTOR) ===")
    print(aud[["Group", "Gene", "Selection_Status", "All_DepMap_Ess_Pct", "NSCLC95_rho", "NSCLC95_FDR", "LUAD51_rho", "LUAD51_P", "LUAD51_FDR"]].to_string(index=False))


if __name__ == "__main__":
    main()
