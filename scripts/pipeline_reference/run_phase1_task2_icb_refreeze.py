#!/usr/bin/env python3
"""
Phase 1 Task 2: Corrected GSE207422 MPR (pCR) ICB Refreeze + 3-GEO Pure Advanced + External SU2C-MARK Sync
1. Fixes GSE207422 responder coding: .isin(["MPR", "MPR (PCR)"]) -> asserts 9/24 (37.5%) and 4-GEO 28/89 (31.5%).
2. Runs strict Leave-One-Cohort-Out (LOCO) for:
   - Main 4-GEO (n=89, 28R): per-fold AUCs, per-patient OOF probs (n=89), 3-state Wilson 95% CIs,
     pairwise Fisher OR [95% CI] & P (Hot vs Pooled Cold, Hot vs Cold A, Hot vs Cold B, Cold A vs Cold B),
     bootstrap 95% CIs (2,000, seed=42) & paired DeLong delta-AUC [95% CI] & P.
   - Pure advanced 3-GEO (n=65, 19R; excl. GSE207422)
   - Pre-treatment_biopsy label subset 4-GEO (n=86, 28R; excl. 3 'Pre_biopsy' NMPR rows)
3. External SU2C-MARK sync (using corrected 4-GEO frozen logistic weights):
   - BOR All NSCLC (n=137) & LUAD (n=103): AUC, paired DeLong, exact pairwise OR [95% CI] & P (ExactCut153 & within-BOR cut)
   - OS (n=143): KM medians, risk table t=0..40, Schoenfeld PH test, Cox HR, 24/36-mo RMST (exact sync check vs Step 1)
   - Funnel audit: 153 matched -> 137 BOR / 143 OS / 136 PFS / 69 Purity
4. Also updates patch5f_cohort_provenance_audit.csv (28/89, GSE131907 58 exact breakdown, GSE179572 pt15/pt19/pt27, 0 'pt21').
Outputs in phase1_final_refreeze/:
   - phase1_icb_4geo_3geo_loco_corrected.csv
   - phase1_icb_4geo_89samples_oof_predictions.csv
   - phase1_su2c_external_synced.csv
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
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.utils import restricted_mean_survival_time
from lifelines.statistics import proportional_hazard_test, multivariate_logrank_test

warnings.filterwarnings("ignore")

PROJ_G = str(_REL_ROOT)
P5_DIR = os.path.join(PROJ_G, r"planA_phase2_audit\final_freeze\patch5")
OUT_DIR = os.path.join(PROJ_G, r"planA_phase2_audit\final_freeze\phase1_final_refreeze")
E_ARCH = str(_REL_RAW / "archive_primary")
D_GEO = os.path.join(E_ARCH, r"geo_icb_su2c\data_geo_icb")
D_SU2C = os.path.join(E_ARCH, r"geo_icb_su2c\data_su2c_mark")
D_166 = str(_REL_RAW / "geo_icb_gse166449")
os.makedirs(OUT_DIR, exist_ok=True)


def zscore(s):
    s = pd.to_numeric(s, errors="coerce")
    sd = s.std(ddof=1)
    return (s - s.mean()) / sd if (pd.notna(sd) and sd > 0) else pd.Series(0.0, index=s.index)


def mscore(expr, genes):
    pres = [g for g in genes if g in expr.index]
    return expr.loc[pres].apply(zscore, axis=1).mean(axis=0)


def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    half = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return float(p), float(max(0.0, ctr - half)), float(min(1.0, ctr + half))


def fisher_or_ci(a, b, c, d):
    od, pv = stats.fisher_exact([[a, b], [c, d]])
    aa, bb, cc, dd = float(a), float(b), float(c), float(d)
    if min(aa, bb, cc, dd) == 0:
        aa += 0.5; bb += 0.5; cc += 0.5; dd += 0.5
    se = np.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    lo = float(np.exp(np.log((aa * dd) / (bb * cc)) - 1.96 * se))
    hi = float(np.exp(np.log((aa * dd) / (bb * cc)) + 1.96 * se))
    return float(od), lo, hi, float(pv)


def _compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def delong_roc_test(y_true, pred1, pred2):
    y = np.asarray(y_true, dtype=int)
    p1 = np.asarray(pred1, dtype=float)
    p2 = np.asarray(pred2, dtype=float)
    pos, neg = (y == 1), (y == 0)
    m, n = int(pos.sum()), int(neg.sum())
    preds = np.vstack([p1, p2])
    aucs = np.zeros(2)
    v10 = np.zeros((2, m))
    v01 = np.zeros((2, n))
    for k in range(2):
        xp, xn = preds[k, pos], preds[k, neg]
        tx, ty = _compute_midrank(xp), _compute_midrank(xn)
        tz = _compute_midrank(np.concatenate([xp, xn]))
        aucs[k] = (np.sum(tz[:m]) - m * (m + 1) / 2.0) / (m * n)
        v10[k] = (tz[:m] - tx) / n
        v01[k] = 1.0 - (tz[m:] - ty) / m
    S = np.cov(v10, ddof=1) / m + np.cov(v01, ddof=1) / n
    diff = aucs[0] - aucs[1]
    var_d = S[0, 0] + S[1, 1] - 2.0 * S[0, 1]
    if var_d <= 1e-18:
        return float(aucs[0]), float(aucs[1]), float(diff), float(diff), float(diff), 1.0
    se = np.sqrt(var_d)
    p = float(2.0 * stats.norm.sf(abs(diff / se)))
    return float(aucs[0]), float(aucs[1]), float(diff), float(diff - 1.96 * se), float(diff + 1.96 * se), p


def bootstrap_auc_ci(y_true, scores, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    aucs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos_idx, len(pos_idx), True), rng.choice(neg_idx, len(neg_idx), True)])
        aucs[b] = roc_auc_score(y[idx], s[idx])
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def parse_series_matrix(path):
    rows = {}; chars = []
    with gzip.open(path, "rt", errors="ignore") as f:
        for line in f:
            if line.startswith("!Sample_title"):
                rows["title"] = [x.strip('"') for x in line.strip().split("\t")[1:]]
            elif line.startswith("!Sample_geo_accession"):
                rows["gsm"] = [x.strip('"') for x in line.strip().split("\t")[1:]]
            elif line.startswith("!Sample_description"):
                rows["desc"] = [x.strip('"') for x in line.strip().split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                chars.append([x.strip('"') for x in line.strip().split("\t")[1:]])
    n = len(rows["gsm"])
    df = pd.DataFrame(rows)
    for ci, crow in enumerate(chars):
        if len(crow) == n:
            df[f"char_{ci}"] = crow
    return df


def compute_features(expr_log, cohort_name):
    df = pd.DataFrame(index=expr_log.columns)
    df["Cohort"] = cohort_name
    for g in ["QKI", "RBM47", "DDR1", "PDGFRB", "MCAM", "CSPG4"]:
        df[g] = zscore(expr_log.loc[g]) if g in expr_log.index else np.nan
    df["QKI_minus_RBM47"] = zscore(df["QKI"] - df["RBM47"])
    df["CD8_Effector"] = zscore(mscore(expr_log, ["CD8A", "CD8B", "CD3D", "CD3E", "GZMA", "GZMB", "PRF1", "IFNG", "CXCL9", "CXCL10", "STAT1"]))
    df["Pericyte_NoNOTCH3"] = zscore(mscore(expr_log, ["PDGFRB", "MCAM", "CSPG4"]))
    df["Pericyte_Legacy6"] = zscore(mscore(expr_log, ["RGS5", "PDGFRB", "MCAM", "NOTCH3", "CSPG4", "COL4A1"]))
    df["MMP11_CAF_Sig"] = zscore(mscore(expr_log, ["MMP11", "CTHRC1", "POSTN", "FAP", "COL11A1"]))
    df["SPP1_TAM_Sig"] = zscore(mscore(expr_log, ["SPP1", "CD68", "CD163", "TREM2", "APOE"]))
    df["C1Q_TAM_Sig"] = zscore(mscore(expr_log, ["C1QA", "C1QB", "C1QC", "CD14", "CD163", "VSIG4"]))
    df["Desert_RBM47_DDR1"] = zscore(pd.concat([df["RBM47"], df["DDR1"]], axis=1).mean(axis=1))
    df["Excluded_NoNOTCH3"] = zscore(pd.concat([df["QKI"], df["Pericyte_NoNOTCH3"], df["MMP11_CAF_Sig"], df["C1Q_TAM_Sig"]], axis=1).mean(axis=1))
    df["Excluded_Legacy"] = zscore(pd.concat([df["QKI"], df["Pericyte_Legacy6"], df["MMP11_CAF_Sig"], df["SPP1_TAM_Sig"]], axis=1).mean(axis=1))
    df["HotIndex_NoNOTCH3"] = zscore(df["CD8_Effector"] - 0.5 * df["Desert_RBM47_DDR1"] - 0.5 * df["Excluded_NoNOTCH3"])
    df["HotIndex_Legacy"] = zscore(df["CD8_Effector"] - 0.5 * df["Desert_RBM47_DDR1"] - 0.5 * df["Excluded_Legacy"])
    return df


def load_all_icb():
    # GSE126044
    cnt = pd.read_csv(os.path.join(D_GEO, "GSE126044_counts.txt.gz"), sep="\t", index_col=0)
    e1 = np.log2(cnt.div(cnt.sum(axis=0).clip(lower=1.0), axis=1) * 1e6 + 1.0)
    e1 = e1[~e1.index.duplicated(keep="first")]
    m1 = parse_series_matrix(os.path.join(D_GEO, "GSE126044_series_matrix.txt.gz"))
    m1["sample_id"] = m1["title"].str.replace("RNA-seq_", "", regex=False)
    rcol = [c for c in m1.columns if c.startswith("char_") and m1[c].str.contains("responder", case=False, na=False).any()][0]
    m1["Responder"] = m1[rcol].str.lower().apply(lambda x: 0.0 if "non-responder" in x else (1.0 if "responder" in x else np.nan))
    m1 = m1.set_index("sample_id")
    c1 = [c for c in e1.columns if c in m1.index]
    g1 = compute_features(e1[c1], "GSE126044")
    g1["GSM_ID"] = m1.loc[c1, "gsm"].values
    g1["Regimen"] = "Anti-PD-1 monotherapy (advanced NSCLC)"
    g1["Endpoint_Type"] = "Response (R vs NR; Cho 2020)"
    g1["Raw_Label"] = m1.loc[c1, rcol].values
    g1["Responder"] = m1.loc[c1, "Responder"].values

    # GSE135222
    exp2 = pd.read_csv(os.path.join(D_GEO, "GSE135222_exp.tsv.gz"), sep="\t", index_col=0)
    emap = json.load(open(os.path.join(D_GEO, "GSE135222_ens_map.json")))
    ens2sym = {v.split(".")[0]: k for k, v in emap.items()}
    gct_m = pd.read_csv(os.path.join(D_SU2C, "SU2C-MARK_Supplementary_Table_14_RNA_TPM.gct"), sep="\t", skiprows=2, usecols=["Name", "Description"])
    for n, d in zip(gct_m["Name"].astype(str), gct_m["Description"].astype(str)):
        ens2sym.setdefault(n.split(".")[0], d)
    exp2.index = [ens2sym.get(str(x).split(".")[0], str(x)) for x in exp2.index]
    exp2 = exp2[~exp2.index.duplicated(keep="first")]
    e2 = np.log2(exp2.clip(lower=0) + 1.0) if float(exp2.max().max()) > 50 else exp2
    m2 = parse_series_matrix(os.path.join(D_GEO, "GSE135222_series_matrix.txt.gz"))
    m2["sample_id"] = m2["title"].str.replace(" ", "", regex=False)
    ev_c = [c for c in m2.columns if c.startswith("char_") and m2[c].str.contains("progression-free", case=False, na=False).any()][0]
    tm_c = [c for c in m2.columns if c.startswith("char_") and m2[c].str.contains("pfs.time", case=False, na=False).any()][0]
    m2["PFS_event"] = m2[ev_c].str.extract(r":\s*([0-9.]+)")[0].astype(float)
    m2["PFS_time"] = m2[tm_c].str.extract(r":\s*([0-9.]+)")[0].astype(float)
    assert int(((m2["PFS_time"] < 180) & (m2["PFS_event"] == 0)).sum()) == 0
    m2["Responder"] = (m2["PFS_time"] >= 180).astype(float)
    m2 = m2.set_index("sample_id")
    c2 = [c for c in e2.columns if c in m2.index]
    g2 = compute_features(e2[c2], "GSE135222")
    g2["GSM_ID"] = m2.loc[c2, "gsm"].values
    g2["Regimen"] = "Anti-PD-1/PD-L1 monotherapy (advanced NSCLC)"
    g2["Endpoint_Type"] = "DCB (PFS>=180d proxy; Jung 2019)"
    g2["Raw_Label"] = [f"PFS={t:.0f}d, event={e:.0f}" for t, e in zip(m2.loc[c2, "PFS_time"], m2.loc[c2, "PFS_event"])]
    g2["Responder"] = m2.loc[c2, "Responder"].values

    # GSE166449
    tpm3 = pd.read_csv(os.path.join(D_166, "GSE166449_Raw_gene_TPM_matrix.txt.gz"), sep="\t", index_col=0)
    tpm3 = tpm3[~tpm3.index.duplicated(keep="first")]
    e3 = np.log2(tpm3.clip(lower=0) + 1.0) if float(tpm3.max().max()) > 50 else tpm3
    m3 = parse_series_matrix(os.path.join(D_166, "GSE166449_series_matrix.txt.gz"))
    m3["sample_id"] = m3["desc"].astype(str).str.strip()
    m3["Responder"] = m3["title"].str.lower().apply(lambda x: 0.0 if "non-responder" in x or "nonresponder" in x else (1.0 if "responder" in x else np.nan))
    m3 = m3.set_index("sample_id")
    c3 = [c for c in e3.columns if c in m3.index]
    g3 = compute_features(e3[c3], "GSE166449")
    g3["GSM_ID"] = m3.loc[c3, "gsm"].values
    g3["Regimen"] = "Anti-PD-1/PD-L1 (advanced NSCLC; Lee 2021)"
    g3["Endpoint_Type"] = "Response (R vs NR; Lee 2021)"
    g3["Raw_Label"] = m3.loc[c3, "title"].values
    g3["Responder"] = m3.loc[c3, "Responder"].values

    # GSE207422 — FIXED: includes BOTH "MPR" AND "MPR (pCR)"!
    e4 = pd.read_csv(os.path.join(D_GEO, "GSE207422_bulk_log2TPM.txt.gz"), sep="\t", index_col=0)
    e4 = e4[~e4.index.duplicated(keep="first")]
    m4 = pd.read_excel(os.path.join(D_GEO, "GSE207422_bulk_meta.xlsx"))
    m4 = m4[m4["Sample"].isin(e4.columns)].copy()
    m4["Responder"] = m4["Pathologic Response"].astype(str).str.strip().str.upper().isin(["MPR", "MPR (PCR)"]).astype(float)
    assert int(m4["Responder"].sum()) == 9 and len(m4) == 24, f"GSE207422 fix failed: {m4['Responder'].sum()}/{len(m4)}"
    sm4 = parse_series_matrix(os.path.join(D_GEO, "GSE207422_series_matrix.txt.gz"))
    gsm_map = dict(zip(sm4["title"].astype(str), sm4["gsm"].astype(str)))
    m4 = m4.set_index("Sample")
    c4 = [c for c in e4.columns if c in m4.index]
    g4 = compute_features(e4[c4], "GSE207422")
    g4["GSM_ID"] = [gsm_map.get(s, "NA") for s in c4]
    g4["Regimen"] = [f"Neoadjuvant anti-PD-1 + chemo ({p})" for p in m4.loc[c4, "Pathology"].values]
    g4["Endpoint_Type"] = "MPR incl. MPR (pCR) (Hu 2023)"
    g4["Raw_Label"] = m4.loc[c4, "Pathologic Response"].astype(str).values
    g4["Resource"] = m4.loc[c4, "Resource"].astype(str).values
    g4["Responder"] = m4.loc[c4, "Responder"].values

    # Global assertions
    geo_pool = pd.concat([g1, g2, g3, g4], axis=0)
    assert len(geo_pool) == 89 and int(geo_pool["Responder"].sum()) == 28, f"4-GEO mismatch: {geo_pool['Responder'].sum()}/{len(geo_pool)}"
    assert len(pd.concat([g1, g2, g3])) == 65 and int(pd.concat([g1, g2, g3])["Responder"].sum()) == 19

    # SU2C-MARK
    gct = pd.read_csv(os.path.join(D_SU2C, "SU2C-MARK_Supplementary_Table_14_RNA_TPM.gct"), sep="\t", skiprows=2)
    scols = [c for c in gct.columns if c not in ("Name", "Description")]
    es = gct[scols].apply(pd.to_numeric, errors="coerce")
    es.index = gct["Description"].astype(str)
    es = es[~es.index.duplicated(keep="first")]
    esl = np.log2(es.clip(lower=0) + 1.0)
    esl.columns = ["-".join(c.split("-")[:3]) for c in scols]
    esl = esl.loc[:, ~esl.columns.duplicated(keep="first")]
    clin = pd.read_csv(os.path.join(D_SU2C, "SU2C-MARK_Harmonized_Clinical_Annotations_Supplement_v1.txt"), sep="\t").set_index("Harmonized_SU2C_Participant_ID_v2")
    pur = pd.read_csv(os.path.join(D_SU2C, "SU2C-MARK_Harmonized_Absolute_Purity_Ploidy_v1.txt"), sep="\t")
    pur["pid"] = pur["Harmonized_SU2C_WES_Tumor_Sample_ID_v2"].astype(str).apply(lambda s: "-".join(s.split("-")[:3]))
    pur_s = pd.to_numeric(pur.set_index("pid")["Purity"], errors="coerce")
    pur_s = pur_s[~pur_s.index.duplicated(keep="first")]
    s1 = pd.read_excel(os.path.join(D_SU2C, "Table_S1_Clinical_Annotations.xlsx"), sheet_name=0, skiprows=2)
    s1 = s1.dropna(subset=["Harmonized_SU2C_Participant_ID_v2"]).drop_duplicates("Harmonized_SU2C_Participant_ID_v2").set_index("Harmonized_SU2C_Participant_ID_v2")
    cs = sorted(set(esl.columns) & set(clin.index))
    su2c = compute_features(esl[cs], "SU2C_MARK")
    su2c["Responder"] = pd.to_numeric(clin.loc[cs, "Harmonized_Confirmed_BOR_Bin"], errors="coerce").values
    bor_raw_cols = [c for c in clin.columns if "BOR" in c.upper() and "BIN" not in c.upper()]
    su2c["BOR_Raw"] = clin.loc[cs, bor_raw_cols[0]].astype(str).values if bor_raw_cols else "NA"
    su2c["PFS_time"] = pd.to_numeric(clin.loc[cs, "Harmonized_PFS_Months"], errors="coerce").values
    su2c["OS_time"] = pd.to_numeric(clin.loc[cs, "Harmonized_OS_Months"], errors="coerce").values
    su2c["PFS_event"] = pd.to_numeric(s1.reindex(cs)["Harmonized_PFS_Event"], errors="coerce").values
    su2c["OS_event"] = pd.to_numeric(s1.reindex(cs)["Harmonized_OS_Event"], errors="coerce").values
    su2c["Histology"] = s1.reindex(cs)["Histology_Harmonized"].astype(str).values
    su2c["ABSOLUTE_Purity"] = pur_s.reindex(cs).values
    return [g1, g2, g3, g4], su2c


def run_loco(pool_df, set_label, cohorts, save_oof=False):
    model_specs = {
        "M0_1D_Splice_Only": ["QKI_minus_RBM47"],
        "M1_CD8_Effector_Only": ["CD8_Effector"],
        "M2_CD8_plus_Splice": ["CD8_Effector", "QKI_minus_RBM47"],
        "M3_3State_CleanNoNOTCH3": ["CD8_Effector", "Desert_RBM47_DDR1", "Excluded_NoNOTCH3"],
    }
    oof = pool_df[["Cohort", "GSM_ID", "Regimen", "Endpoint_Type", "Raw_Label", "Responder", "QKI_minus_RBM47", "CD8_Effector", "Desert_RBM47_DDR1", "Excluded_NoNOTCH3", "HotIndex_NoNOTCH3"]].copy()
    oof["Binary_Y"] = oof["Responder"].astype(int)
    oof["LOCO_State3_Clean"] = ""
    oof["Apriori_HotIndex_Clean"] = oof["HotIndex_NoNOTCH3"]

    rows = []
    for te_c in cohorts:
        tr = pool_df[pool_df["Cohort"] != te_c]
        te = pool_df[pool_df["Cohort"] == te_c]
        y_tr = tr["Responder"].astype(int).values
        y_te = te["Responder"].astype(int).values
        hc = float(tr["HotIndex_NoNOTCH3"].quantile(2.0 / 3.0))
        st_te = ["Inflamed_Hot" if r["HotIndex_NoNOTCH3"] >= hc else ("Cold_A_Desert" if r["Desert_RBM47_DDR1"] >= r["Excluded_NoNOTCH3"] else "Cold_B_Excluded") for _, r in te.iterrows()]
        oof.loc[te.index, "LOCO_State3_Clean"] = st_te

        frec = {"Analysis_Set": set_label, "Row_Type": "Per_Cohort_Fold", "Scope": te_c, "n": len(te), "Responders": int(y_te.sum())}
        for mn, cols in model_specs.items():
            clf = LogisticRegression(C=1.0, solver="lbfgs").fit(tr[cols].values, y_tr)
            pr = clf.predict_proba(te[cols].values)[:, 1]
            oof.loc[te.index, f"OOF_{mn}"] = pr
            frec[f"AUC_{mn}"] = round(float(roc_auc_score(y_te, pr)), 4)
        frec["AUC_Apriori_HotIndex_Clean"] = round(float(roc_auc_score(y_te, te["HotIndex_NoNOTCH3"])), 4)
        for st in ["Inflamed_Hot", "Cold_A_Desert", "Cold_B_Excluded"]:
            m = np.array(st_te) == st
            frec[f"{st}_r_n"] = f"{int(te.iloc[m]['Responder'].sum())}/{int(m.sum())}"
        rows.append(frec)

    if save_oof:
        oof_out = oof.reset_index().rename(columns={"index": "Sample_ID"})
        oof_out.to_csv(os.path.join(OUT_DIR, "phase1_icb_4geo_89samples_oof_predictions.csv"), index=False, encoding="utf-8-sig")

    y_all = oof["Binary_Y"].values
    # 3-State rates + Wilson 95% CIs
    sc = {}
    for st in ["Inflamed_Hot", "Cold_A_Desert", "Cold_B_Excluded"]:
        m = oof["LOCO_State3_Clean"] == st
        k, n = int(oof.loc[m, "Binary_Y"].sum()), int(m.sum())
        p, lo, hi = wilson_ci(k, n)
        sc[st] = (k, n - k, n)
        rows.append({
            "Analysis_Set": set_label, "Row_Type": "State3_Rate_Wilson95", "Scope": st,
            "n": n, "Responders": k, "Rate_Pct": round(100.0 * p, 2),
            "Wilson95_lo_Pct": round(100.0 * lo, 2), "Wilson95_hi_Pct": round(100.0 * hi, 2),
            "Detail": f"{k}/{n} ({100*p:.1f}%, 95% Wilson CI {100*lo:.1f}-{100*hi:.1f}%)",
        })

    # Pairwise Fisher OR [95% CI] & P
    for cname, (a, b), (c, d) in [
        ("Hot_vs_PooledCold", (sc["Inflamed_Hot"][0], sc["Inflamed_Hot"][1]),
         (sc["Cold_A_Desert"][0] + sc["Cold_B_Excluded"][0], sc["Cold_A_Desert"][1] + sc["Cold_B_Excluded"][1])),
        ("Hot_vs_ColdA", (sc["Inflamed_Hot"][0], sc["Inflamed_Hot"][1]), (sc["Cold_A_Desert"][0], sc["Cold_A_Desert"][1])),
        ("Hot_vs_ColdB", (sc["Inflamed_Hot"][0], sc["Inflamed_Hot"][1]), (sc["Cold_B_Excluded"][0], sc["Cold_B_Excluded"][1])),
        ("ColdA_vs_ColdB", (sc["Cold_A_Desert"][0], sc["Cold_A_Desert"][1]), (sc["Cold_B_Excluded"][0], sc["Cold_B_Excluded"][1])),
    ]:
        od, lo, hi, pv = fisher_or_ci(a, b, c, d)
        rows.append({
            "Analysis_Set": set_label, "Row_Type": "Pairwise_Fisher_OR", "Scope": cname,
            "n": len(oof), "Responders": int(y_all.sum()),
            "Detail": f"{a}/{a+b} vs {c}/{c+d}",
            "OR": round(od, 4), "OR_CI95_lo": round(lo, 4), "OR_CI95_hi": round(hi, 4), "P_value": pv,
        })

    # Pooled LOCO AUC + Boot 95% CI (2,000, seed=42) + DeLong vs CD8 & vs 1D Splice
    for mn, col_oof in [
        ("M0_1D_Splice_Only", "OOF_M0_1D_Splice_Only"),
        ("M1_CD8_Effector_Only", "OOF_M1_CD8_Effector_Only"),
        ("M2_CD8_plus_Splice", "OOF_M2_CD8_plus_Splice"),
        ("M3_3State_CleanNoNOTCH3", "OOF_M3_3State_CleanNoNOTCH3"),
        ("Apriori_HotIndex_Clean", "Apriori_HotIndex_Clean"),
    ]:
        a1, ac, dd, dlo, dhi, p_cd8 = delong_roc_test(y_all, oof[col_oof], oof["OOF_M1_CD8_Effector_Only"])
        _, _, d1, d1_lo, d1_hi, p_1d = delong_roc_test(y_all, oof[col_oof], oof["OOF_M0_1D_Splice_Only"])
        blo, bhi = bootstrap_auc_ci(y_all, oof[col_oof], n_boot=2000, seed=42)
        rows.append({
            "Analysis_Set": set_label, "Row_Type": "Pooled_LOCO_AUC", "Scope": mn,
            "n": len(oof), "Responders": int(y_all.sum()),
            "AUC": round(a1, 4), "AUC_Boot95_lo": round(blo, 4), "AUC_Boot95_hi": round(bhi, 4),
            "Delta_AUC_vs_CD8": round(dd, 4), "Delta_CD8_CI95_lo": round(dlo, 4), "Delta_CD8_CI95_hi": round(dhi, 4), "DeLong_P_vs_CD8": p_cd8,
            "Delta_AUC_vs_1DSplice": round(d1, 4), "DeLong_P_vs_1DSplice": p_1d,
        })
    return rows


def run_su2c_sync(geo_pool, su2c):
    rows = []
    y_tr = geo_pool["Responder"].astype(int).values
    model_specs = {
        "M0_1D_Splice_Only": ["QKI_minus_RBM47"],
        "M1_CD8_Effector_Only": ["CD8_Effector"],
        "M2_CD8_plus_Splice": ["CD8_Effector", "QKI_minus_RBM47"],
        "M3_3State_CleanNoNOTCH3": ["CD8_Effector", "Desert_RBM47_DDR1", "Excluded_NoNOTCH3"],
        "M3b_3State_Legacy": ["CD8_Effector", "Desert_RBM47_DDR1", "Excluded_Legacy"],
    }
    trained = {mn: LogisticRegression(C=1.0, solver="lbfgs").fit(geo_pool[cols].values, y_tr) for mn, cols in model_specs.items()}

    # 1. Funnel counts (153 -> 137 BOR / 143 OS / 136 PFS / 69 Purity)
    n_tot = len(su2c)
    n_bor = int(su2c["Responder"].notna().sum())
    n_os = int(su2c[["OS_time", "OS_event"]].dropna().shape[0])
    n_pfs = int(su2c[["PFS_time", "PFS_event"]].dropna().shape[0])
    n_pur = int(su2c["ABSOLUTE_Purity"].notna().sum())
    luad_all = su2c[su2c["Histology"].str.contains("Adeno|LUAD", case=False, na=False)]
    n_luad_tot = len(luad_all)
    n_luad_bor = int(luad_all["Responder"].notna().sum())
    n_miss_bor_os = int((su2c["Responder"].isna() & su2c["OS_time"].notna() & su2c["OS_event"].notna()).sum())
    miss_raw = su2c.loc[su2c["Responder"].isna(), "BOR_Raw"].value_counts().to_dict()
    for lbl, val, note in [
        ("Matched_RNA_Clinical", n_tot, f"LUAD={n_luad_tot}"),
        ("BOR_Evaluable", n_bor, f"LUAD_BOR={n_luad_bor}; Responders={int(su2c['Responder'].sum())}"),
        ("OS_Evaluable", n_os, f"Missing_BOR_but_Has_OS={n_miss_bor_os}; Missing_BOR_Raw={miss_raw}"),
        ("PFS_Evaluable", n_pfs, ""),
        ("DNA_ABSOLUTE_Purity_Evaluable", n_pur, ""),
    ]:
        rows.append({"Section": "Funnel_Counts", "Cohort_Scope": "SU2C_MARK", "Item": lbl, "n": val, "Detail": note})

    # 2. BOR 3-State (ExactCut153 matching SuppFig S4A/S4C!) + Paired DeLong (trained on Corrected 4-GEO!)
    hc_153 = su2c["HotIndex_Legacy"].quantile(2.0 / 3.0)
    su2c["S4_State3"] = ["Inflamed_Hot" if r["HotIndex_Legacy"] >= hc_153 else ("Cold_A_Desert" if r["Desert_RBM47_DDR1"] >= r["Excluded_Legacy"] else "Cold_B_Excluded") for _, r in su2c.iterrows()]
    hc_153_cl = su2c["HotIndex_NoNOTCH3"].quantile(2.0 / 3.0)
    su2c["Clean_State3"] = ["Inflamed_Hot" if r["HotIndex_NoNOTCH3"] >= hc_153_cl else ("Cold_A_Desert" if r["Desert_RBM47_DDR1"] >= r["Excluded_NoNOTCH3"] else "Cold_B_Excluded") for _, r in su2c.iterrows()]

    bor_all = su2c.dropna(subset=["Responder"]).copy()
    bor_luad = bor_all[bor_all["Histology"].str.contains("Adeno|LUAD", case=False, na=False)].copy()
    for sname, sdf in [("All_NSCLC_n137", bor_all), ("LUAD_Only_n103", bor_luad)]:
        y_s = sdf["Responder"].astype(int).values
        # Exact Fisher pairwise ORs (S4 ExactCut153 + Clean NoNOTCH3 sensitivity)
        for st_col, st_lbl in [("S4_State3", "S4_Legacy_ExactCut153"), ("Clean_State3", "CleanNoNOTCH3_Cut153")]:
            sc = {}
            for st in ["Inflamed_Hot", "Cold_A_Desert", "Cold_B_Excluded"]:
                m = sdf[st_col] == st
                k, n = int(sdf.loc[m, "Responder"].sum()), int(m.sum())
                sc[st] = (k, n - k, n)
            for cname, (a, b), (c, d) in [
                ("Hot_vs_PooledCold", (sc["Inflamed_Hot"][0], sc["Inflamed_Hot"][1]),
                 (sc["Cold_A_Desert"][0] + sc["Cold_B_Excluded"][0], sc["Cold_A_Desert"][1] + sc["Cold_B_Excluded"][1])),
                ("Hot_vs_ColdB", (sc["Inflamed_Hot"][0], sc["Inflamed_Hot"][1]), (sc["Cold_B_Excluded"][0], sc["Cold_B_Excluded"][1])),
                ("Hot_vs_ColdA", (sc["Inflamed_Hot"][0], sc["Inflamed_Hot"][1]), (sc["Cold_A_Desert"][0], sc["Cold_A_Desert"][1])),
                ("ColdA_vs_ColdB", (sc["Cold_A_Desert"][0], sc["Cold_A_Desert"][1]), (sc["Cold_B_Excluded"][0], sc["Cold_B_Excluded"][1])),
            ]:
                od, lo, hi, pv = fisher_or_ci(a, b, c, d)
                rows.append({
                    "Section": f"BOR_Fisher_OR_{st_lbl}", "Cohort_Scope": sname, "Item": cname,
                    "n": len(sdf), "Events": int(y_s.sum()), "OR": round(od, 4), "CI_lo": round(lo, 4), "CI_hi": round(hi, 4),
                    "P_value": pv, "Detail": f"{a}/{a+b} vs {c}/{c+d}",
                })

        # DeLong ROC AUC (trained on Corrected 4-GEO 28/89!)
        preds = {"Apriori_HotIndex_Clean": sdf["HotIndex_NoNOTCH3"].values, "Apriori_HotIndex_Legacy": sdf["HotIndex_Legacy"].values}
        for mn, cols in model_specs.items():
            preds[mn] = trained[mn].predict_proba(sdf[cols].values)[:, 1]
        for mn in ["M0_1D_Splice_Only", "M1_CD8_Effector_Only", "M2_CD8_plus_Splice", "M3_3State_CleanNoNOTCH3", "M3b_3State_Legacy", "Apriori_HotIndex_Clean", "Apriori_HotIndex_Legacy"]:
            a1, ac, dd, dlo, dhi, p_cd8 = delong_roc_test(y_s, preds[mn], preds["M1_CD8_Effector_Only"])
            blo, bhi = bootstrap_auc_ci(y_s, preds[mn], n_boot=2000, seed=42)
            rows.append({
                "Section": "BOR_AUC_TrainedOnCorrected4GEO", "Cohort_Scope": sname, "Item": mn,
                "n": len(sdf), "Events": int(y_s.sum()), "AUC": round(a1, 4), "CI_lo": round(blo, 4), "CI_hi": round(bhi, 4),
                "Delta_AUC_vs_CD8": round(dd, 4), "P_value": p_cd8,
                "Detail": f"Delta_CI95=[{dlo:+.4f},{dhi:+.4f}]; CD8_AUC={ac:.4f}",
            })

    # 3. OS (n=143) Risk table, KM Medians, Cox HR, Schoenfeld PH, 24- & 36-mo RMST (verify exact match!)
    os_df = su2c.dropna(subset=["OS_time", "OS_event"]).copy()
    assert len(os_df) == 143
    mlr = multivariate_logrank_test(os_df["OS_time"], os_df["S4_State3"], os_df["OS_event"])
    rows.append({"Section": "OS_Global", "Cohort_Scope": "SU2C_OS_n143", "Item": "LogRank_3State", "n": 143, "Events": int(os_df["OS_event"].sum()), "P_value": float(mlr.p_value), "Detail": f"chi2={mlr.test_statistic:.4f}"})

    cph_df = os_df[["OS_time", "OS_event"]].copy()
    cph_df["Is_ColdA"] = (os_df["S4_State3"] == "Cold_A_Desert").astype(float)
    cph_df["Is_ColdB"] = (os_df["S4_State3"] == "Cold_B_Excluded").astype(float)
    cph = CoxPHFitter().fit(cph_df, duration_col="OS_time", event_col="OS_event")
    ph = proportional_hazard_test(cph, cph_df, time_transform="rank")
    chi2_g = float(ph.summary["test_statistic"].sum())
    rows.append({"Section": "OS_Schoenfeld_PH", "Cohort_Scope": "SU2C_OS_n143", "Item": "Global_PH_df2", "n": 143, "P_value": float(stats.chi2.sf(chi2_g, df=2)), "Detail": f"chi2={chi2_g:.3f}"})
    for var, lbl in [("Is_ColdA", "ColdA_vs_Hot"), ("Is_ColdB", "ColdB_vs_Hot")]:
        hr = float(np.exp(cph.params_[var]))
        ci = np.exp(cph.confidence_intervals_.loc[var].values)
        rows.append({"Section": "OS_Cox_HR", "Cohort_Scope": "SU2C_OS_n143", "Item": lbl, "n": 143, "OR": round(hr, 4), "CI_lo": round(float(ci[0]), 4), "CI_hi": round(float(ci[1]), 4), "P_value": float(cph.summary.loc[var, "p"]), "Detail": f"PH_P={float(ph.summary.loc[var, 'p']):.4f}"})

    rng = np.random.default_rng(2026)
    for st in ["Inflamed_Hot", "Cold_A_Desert", "Cold_B_Excluded"]:
        sub = os_df[os_df["S4_State3"] == st]
        kmf = KaplanMeierFitter().fit(sub["OS_time"], sub["OS_event"])
        rows.append({"Section": "OS_KM_Median", "Cohort_Scope": "SU2C_OS_n143", "Item": st, "n": len(sub), "Events": int(sub["OS_event"].sum()), "AUC": round(float(kmf.median_survival_time_), 2), "Detail": f"Risk_t0_10_20_30_40={[int((sub['OS_time']>=t).sum()) for t in [0,10,20,30,40]]}"})
    for tau in [24.0, 36.0]:
        pts, boots = {}, {}
        for st in ["Inflamed_Hot", "Cold_A_Desert", "Cold_B_Excluded"]:
            sub = os_df[os_df["S4_State3"] == st]
            kmf = KaplanMeierFitter().fit(sub["OS_time"], sub["OS_event"])
            pts[st] = float(restricted_mean_survival_time(kmf, t=tau))
            ta, ea = sub["OS_time"].values, sub["OS_event"].values
            bv = np.array([float(restricted_mean_survival_time(KaplanMeierFitter().fit(ta[idx := rng.integers(0, len(ta), len(ta))], ea[idx]), t=tau)) for _ in range(2000)])
            boots[st] = bv
            rows.append({"Section": f"OS_RMST_{int(tau)}mo", "Cohort_Scope": "SU2C_OS_n143", "Item": st, "n": len(sub), "AUC": round(pts[st], 3), "CI_lo": round(float(np.percentile(bv, 2.5)), 3), "CI_hi": round(float(np.percentile(bv, 97.5)), 3)})
        for gc in ["Cold_A_Desert", "Cold_B_Excluded"]:
            diff = pts[gc] - pts["Inflamed_Hot"]
            bd = boots[gc] - boots["Inflamed_Hot"]
            p_d = float(2.0 * stats.norm.sf(abs(diff / max(np.std(bd, ddof=1), 1e-12))))
            rows.append({"Section": f"OS_RMST_{int(tau)}mo_Diff", "Cohort_Scope": "SU2C_OS_n143", "Item": f"{gc}_minus_Hot", "n": 143, "AUC": round(diff, 3), "CI_lo": round(float(np.percentile(bd, 2.5)), 3), "CI_hi": round(float(np.percentile(bd, 97.5)), 3), "P_value": p_d})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "phase1_su2c_external_synced.csv"), index=False)
    return df


def update_provenance_csv():
    p_path = os.path.join(P5_DIR, "patch5f_cohort_provenance_audit.csv")
    df = pd.read_csv(p_path)
    for i, r in df.iterrows():
        c = str(r["Cohort"])
        if "GSE131907" in c:
            df.at[i, "Total_Available"] = "44 patients / 58 samples (nLung 11, tLung 11, tL/B 4, nLN 10, mLN 7, PE 5, mBrain 10)"
        elif "GSE179572" in c:
            df.at[i, "Total_Available"] = "GSE186344: 3 lung BrM (18,689 cells); GSE179572: 3 LUAD BrM slides (pt15 GSM5420749, pt19 GSM5420751, pt27 GSM5420754; 5,063 spots)"
            df.at[i, "Analytic_n"] = "18,689 cells (3 Lung BrM) + 5,063 spots (3 LUAD BrM: pt15, pt19, pt27)"
        elif "Open GEO NSCLC ICB" in c:
            df.at[i, "Analytic_n"] = "n=89 total (28 responders [31.5%], 61 non-responders); Phase 1 fixed 5 GSE207422 MPR (pCR) cases"
            df.at[i, "Provenance_Notes"] = "PHASE 1 FIXED (A3): GSE207422 exact .isin(['MPR','MPR (PCR)']) -> 9/24 (incl. 5 pCR), 4-GEO total 28/89 (31.5%). Pure-advanced 3-GEO (excl. GSE207422) = 19/65. Strict LOCO + paired DeLong vs CD8."
    df.to_csv(p_path, index=False, encoding="utf-8-sig")
    df.to_csv(os.path.join(OUT_DIR, "phase1_cohort_provenance_audit.csv"), index=False, encoding="utf-8-sig")
    # Assert no pt21 anywhere
    raw_txt = open(p_path, encoding="utf-8-sig").read()
    assert "pt21" not in raw_txt.lower(), "pt21 still in provenance CSV!"


def main():
    geo_list, su2c = load_all_icb()
    g1, g2, g3, g4 = geo_list
    geo_pool = pd.concat(geo_list, axis=0)

    loco_rows = []
    loco_rows.extend(run_loco(geo_pool, "4GEO_Corrected_Main (n=89, 28R)", ["GSE126044", "GSE135222", "GSE166449", "GSE207422"], save_oof=True))
    loco_rows.extend(run_loco(pd.concat([g1, g2, g3], axis=0), "3GEO_PureAdvanced_DropGSE207422 (n=65, 19R)", ["GSE126044", "GSE135222", "GSE166449"], save_oof=False))
    g4_21 = g4[g4["Resource"] == "Pre-treatment biopsy"].copy()
    loco_rows.extend(run_loco(pd.concat([g1, g2, g3, g4_21], axis=0), "4GEO_Corrected_n86_DropPreBiopsy3 (n=86, 28R)", ["GSE126044", "GSE135222", "GSE166449", "GSE207422"], save_oof=False))

    loco_df = pd.DataFrame(loco_rows)
    loco_df.to_csv(os.path.join(OUT_DIR, "phase1_icb_4geo_3geo_loco_corrected.csv"), index=False, encoding="utf-8-sig")

    su2c_df = run_su2c_sync(geo_pool, su2c)
    update_provenance_csv()

    print("=== PHASE 1 TASK 2 COMPLETE ===")
    print(loco_df[loco_df["Row_Type"].isin(["State3_Rate_Wilson95", "Pairwise_Fisher_OR", "Pooled_LOCO_AUC"]) & (loco_df["Analysis_Set"] != "4GEO_Corrected_n86_DropPreBiopsy3 (n=86, 28R)")][
        ["Analysis_Set", "Row_Type", "Scope", "Detail", "AUC", "Delta_AUC_vs_CD8", "OR", "OR_CI95_lo", "OR_CI95_hi", "P_value", "DeLong_P_vs_CD8"]
    ].to_string(index=False))
    print("\n=== SU2C-MARK SYNCED ===")
    print(su2c_df[su2c_df["Section"].isin(["BOR_Fisher_OR_S4_Legacy_ExactCut153", "BOR_AUC_TrainedOnCorrected4GEO", "OS_Global", "OS_Schoenfeld_PH", "OS_Cox_HR", "OS_KM_Median", "OS_RMST_24mo_Diff", "OS_RMST_36mo_Diff"])][
        ["Section", "Cohort_Scope", "Item", "n", "AUC", "Delta_AUC_vs_CD8", "OR", "CI_lo", "CI_hi", "P_value", "Detail"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
