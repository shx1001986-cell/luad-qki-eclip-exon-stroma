#!/usr/bin/env python3
"""
Step 6 Fix 1 & Fix 2:
  Fix 1: Deterministic 3-key tie-breaking in GSE81089 recount3 mapping
         (exact_coord_match desc -> min_recip_ov desc -> ov_bp desc)
         so ADD3 maps to exact 96 bp chr10:110132305-110132400:+ (100% recip overlap),
         plus both q30 and q33, PTK2 flagged (0.5%), B2 recomputed,
         AND true 6-host mean + 6 separate host covariates + 30-host mean (traceability)
         across BOTH GSE81089 (n=108) AND TCGA-LUAD (n=486, plus M3_EMT + NNLS_StromalShare).
  Fix 2: Fig2B_Sensitivity_HC3_LOEO_Pairwise:
         - HC3 heteroscedasticity-robust covariance (t-ref) P & q8
         - 3-panel pooled 24-test q24 (regular OLS)
         - LOEO (6 rows, dropping each eCLIP6g exon; highlights MARK3 & ADD3)
         - LOPO (108 Swedish patients fixed-scale min/median/max beta)
         - Direct panel stacking (eCLIP6g on top of M3+Rebuilt_30g & reverse + 1,000x paired boot CI)
         - Pericyte_Strict decomposition (4g noPDGFRB, 3g noPDGFRB/CSPG4, CSPG4, RGS5)
         - Exhaustive C(30,6)=593,775 6-of-30 combination delta-R2 rank/percentile reference
         - DDR1 stepwise M0 -> M1 -> M2 -> M3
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

import os, re, json, gzip, time, itertools, warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.metrics import roc_auc_score, cohen_kappa_score

warnings.filterwarnings("ignore")

R3_DIR = str(_REL_RAW / "recount3_gse81089")
E_ARCH = str(_REL_RAW / "archive_primary")
PROJ_G = str(_REL_ROOT)
P4_DIR = os.path.join(PROJ_G, r"planA_phase2_audit\final_freeze\phase4_upstream_rebuild")
G89_DIR = os.path.join(P4_DIR, "gse81089_full30")
RES_DIR = os.path.join(PROJ_G, r"planA_phase2_audit\results")
V2_DIR = os.path.join(PROJ_G, r"planA_phase2_audit\final_freeze\final_v2_freeze")
S6_DIR = os.path.join(PROJ_G, r"planA_phase2_audit\final_freeze\step6_final_seal")
os.makedirs(S6_DIR, exist_ok=True)

ALL_30_GENES = [
    "CD44", "FGFR2", "ENAH", "FLNB", "NUMB", "CTNND1", "TJP1", "ADD3", "ITGA6", "MAP3K7",
    "ARHGEF11", "EXOC7", "FN1", "INSR", "KIF13A", "LRRFIP2", "MARK3", "MYO18A", "OSBPL8", "RALGPS2",
    "SCRIB", "SLK", "USO1", "EPB41L2", "PTK2", "TPM1", "CLSTN1", "MACF1", "SORBS1", "NF2",
]
ECLIP6_GENES = ["CTNND1", "SLK", "ADD3", "MYO18A", "FLNB", "MARK3"]
EMT_MES = ["VIM", "ZEB1", "ZEB2", "SNAI1", "SNAI2", "TWIST1", "CDH2"]
EMT_EPI = ["CDH1", "OCLN", "CLDN4", "CLDN7", "DSP", "CRB3"]
EPI_PUR_GENES = ["EPCAM", "KRT7", "KRT8", "KRT18", "KRT19"]
OUTCOME_DEFS = {
    "DDR1": ["DDR1"],
    "Pericyte_Strict": ["RGS5", "PDGFRB", "ABCC9", "KCNJ8", "CSPG4"],
    "Pericyte_NoNOTCH3": ["PDGFRB", "MCAM", "CSPG4"],
    "PDGFRB": ["PDGFRB"],
    "MMP11_CAF": ["MMP11", "CTHRC1", "POSTN", "FAP", "COL11A1", "THBS2"],
    "C1Q_Perivasc_TAM": ["C1QA", "C1QB", "C1QC", "CD14", "CD163", "VSIG4", "MRC1", "CSF1R"],
    "CD8_T": ["CD8A", "CD8B", "CD3D", "CD3E", "GZMA", "GZMB", "PRF1", "IFNG"],
    "TLS_Bcell": ["CXCL13", "MS4A1", "CD19", "CD79A", "MZB1", "CCL19", "CCL21"],
}
OUTCOME_GENES = sorted(set(g for gl in OUTCOME_DEFS.values() for g in gl))
DECOMP_DEFS = {
    "Strict_NoPDGFRB_4g": ["CSPG4", "RGS5", "ABCC9", "KCNJ8"],
    "Strict_NoPDGFRB_NoCSPG4_3g": ["RGS5", "ABCC9", "KCNJ8"],
    "Single_CSPG4": ["CSPG4"],
    "Single_RGS5": ["RGS5"],
}


def zscore(s):
    s = pd.to_numeric(s, errors="coerce")
    sd = s.std(ddof=1)
    if pd.isna(sd) or sd == 0:
        return pd.Series(np.nan, index=s.index)
    return (s - s.mean()) / sd


def mscore(expr, genes):
    pres = [g for g in genes if g in expr.index]
    return expr.loc[pres].apply(zscore, axis=1).mean(axis=0)


def fit_ols(df, outcome, pred, covars, hc3=False):
    sub = df[[outcome, pred] + covars].dropna().copy()
    n = len(sub)
    y = zscore(sub[outcome])
    cd = {c: zscore(sub[c]) for c in covars if sub[c].std() > 0}
    Xr = sm.add_constant(pd.DataFrame(cd, index=sub.index))
    Xf = Xr.copy()
    Xf[pred] = zscore(sub[pred])
    mr = sm.OLS(y, Xr).fit()
    mf = sm.OLS(y, Xf).fit()
    b = float(mf.params[pred])
    se = float(mf.bse[pred])
    p = float(mf.pvalues[pred])
    if hc3:
        m_hc3 = sm.OLS(y, Xf).fit(cov_type="HC3", use_t=True)
        se_hc3 = float(m_hc3.bse[pred])
        p_hc3 = float(m_hc3.pvalues[pred])
    else:
        se_hc3, p_hc3 = np.nan, np.nan
    vifs = [float(variance_inflation_factor(Xf.values, i)) for i in range(1, Xf.shape[1])]
    return {
        "n": n, "beta": b, "se": se, "ci_lo": b - 1.96 * se, "ci_hi": b + 1.96 * se,
        "p": p, "hc3_se": se_hc3, "hc3_p": p_hc3,
        "delta_r2": float(mf.rsquared - mr.rsquared), "r2_full": float(mf.rsquared),
        "pred_vif": float(variance_inflation_factor(Xf.values, list(Xf.columns).index(pred))),
        "max_vif": max(vifs) if vifs else np.nan,
    }


def parse_g026_gene_ids(target_genes):
    gene_sym2id, gene_len = {}, {}
    tset = set(target_genes)
    with gzip.open(os.path.join(R3_DIR, "human.gene_sums.G026.gtf.gz"), "rt") as f:
        for line in f:
            if line.startswith("#"): continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9: continue
            mg = re.search(r'gene_name "([^"]+)"', parts[8])
            if not mg or mg.group(1) not in tset: continue
            mid = re.search(r'gene_id "([^"]+)"', parts[8])
            if not mid: continue
            gene_sym2id[mg.group(1)] = mid.group(1)
            gene_len[mid.group(1)] = max(int(parts[4]) - int(parts[3]) + 1, 1)
    return gene_sym2id, gene_len


def parse_g026_exons(reg_gids):
    id_set = set(reg_gids.values())
    id2sym = {v: k for k, v in reg_gids.items()}
    rows = []
    with gzip.open(os.path.join(R3_DIR, "human.exon_sums.G026.gtf.gz"), "rt") as f:
        for line in f:
            if line.startswith("#"): continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9: continue
            mid = re.search(r'gene_id "([^"]+)"', parts[8])
            if mid and mid.group(1) in id_set:
                gid = mid.group(1)
                rows.append({
                    "gene_id": gid, "gene": id2sym[gid], "chr": parts[0],
                    "start": int(parts[3]), "end": int(parts[4]),
                    "len": int(parts[4]) - int(parts[3]) + 1, "strand": parts[6],
                })
    return pd.DataFrame(rows)


def boot_auc_ci(y, s, n_boot=2000, seed=2026):
    rng = np.random.default_rng(seed)
    y = np.asarray(y, int); s = np.asarray(s, float)
    pi, ni = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = [roc_auc_score(y[np.concatenate([rng.choice(pi, len(pi), True), rng.choice(ni, len(ni), True)])],
                          s[np.concatenate([rng.choice(pi, len(pi), True), rng.choice(ni, len(ni), True)])])
            for _ in range(1)]
    aucs = np.empty(n_boot)
    for k in range(n_boot):
        ix = np.concatenate([rng.choice(pi, len(pi), True), rng.choice(ni, len(ni), True)])
        aucs[k] = roc_auc_score(y[ix], s[ix])
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def main():
    t0 = time.time()
    print("=== STEP 6 FIX 1 & 2: GSE81089 EXACT 96bp ADD3 + TRUE 6-HOST + SENSITIVITY SUITE ===", flush=True)
    reb = pd.read_csv(os.path.join(P4_DIR, "phase4_T1_rebuilt_selected_exons.csv"))
    hist = pd.read_csv(os.path.join(RES_DIR, "verify1b_tcga_regulon_exon_scan_eclip.csv"))
    hist12 = hist[(hist["Axis_FDR"] < 0.01) & (hist["Axis_beta"].abs() >= 0.15)].drop_duplicates("gene", keep="first").copy()

    cache = json.load(open(os.path.join(G89_DIR, "lifted_all_rebuilt_hg19_to_hg38_cache.json"), encoding="utf-8"))
    lift_rows = []
    for _, r in reb.iterrows():
        m38 = cache[r["probe"]]
        lift_rows.append({"Panel": "REBUILT", "Label": r["gene"], "Gene": r["gene"], "hg19_probe": r["probe"],
                          "tcga_sign": 1.0 if r["Axis_beta"] > 0 else -1.0, "tcga_axis_beta": float(r["Axis_beta"]),
                          "eCLIP_1kb": bool(r["QKI_eCLIP_1kb"]), "eCLIP_MinDist_bp": float(r["QKI_eCLIP_MinDist_bp"]),
                          "chr38": m38[0], "start38": int(m38[1]), "end38": int(m38[2]), "strand38": m38[3],
                          "len_hg38": int(m38[2]) - int(m38[1]) + 1})
    for _, r in hist12.iterrows():
        m38 = cache[r["probe"]]
        lift_rows.append({"Panel": "HIST12", "Label": r["gene"], "Gene": r["gene"], "hg19_probe": r["probe"],
                          "tcga_sign": 1.0 if r["Axis_beta"] > 0 else -1.0, "tcga_axis_beta": float(r["Axis_beta"]),
                          "eCLIP_1kb": bool(r["QKI_eCLIP_1kb"]), "eCLIP_MinDist_bp": np.nan,
                          "chr38": m38[0], "start38": int(m38[1]), "end38": int(m38[2]), "strand38": m38[3],
                          "len_hg38": int(m38[2]) - int(m38[1]) + 1})
    for lbl, pr in [("CD44_v8", "chr11:35226059-35226160:+"), ("CD44_v9", "chr11:35229652-35229741:+"), ("CD44_v10", "chr11:35231512-35231715:+")]:
        m38 = cache[pr]
        lift_rows.append({"Panel": "CD44V", "Label": lbl, "Gene": "CD44", "hg19_probe": pr,
                          "tcga_sign": -1.0, "tcga_axis_beta": np.nan, "eCLIP_1kb": False, "eCLIP_MinDist_bp": np.nan,
                          "chr38": m38[0], "start38": int(m38[1]), "end38": int(m38[2]), "strand38": m38[3],
                          "len_hg38": int(m38[2]) - int(m38[1]) + 1})
    lift_df = pd.DataFrame(lift_rows)

    # GSE81089 metadata
    md = pd.read_csv(os.path.join(R3_DIR, "sra.sra.SRP074349.MD.gz"), sep="\t", low_memory=False)
    qc = pd.read_csv(os.path.join(R3_DIR, "sra.recount_qc.SRP074349.MD.gz"), sep="\t", low_memory=False)
    def parse_attr(s):
        out = {}
        for p in str(s).split("|"):
            if ";;" in p:
                k, v = p.split(";;", 1); out[k.strip()] = v.strip()
        return out
    md = pd.concat([md[["external_id", "sample_acc", "sample_title"]], pd.DataFrame([parse_attr(x) for x in md["sample_attributes"]])], axis=1)
    qc_map = qc.set_index("external_id")
    auc_col = "bc_auc.all_bx" if "bc_auc.all_bx" in qc_map.columns else [c for c in qc_map.columns if "auc" in c.lower()][0]
    md["auc"] = pd.to_numeric(qc_map.reindex(md["external_id"])[auc_col].values, errors="coerce")
    total_srr_all = len(md)
    luad_md = md[(md["source_name"] == "Human NSCLC tissue") & (md["histology"] == "2")].copy()
    luad_samps = sorted(luad_md["sample_acc"].unique())
    print(f"SRP074349 total runs={total_srr_all} | LUAD runs={len(luad_md)} | LUAD patients={len(luad_samps)}", flush=True)
    assert len(luad_samps) == 108 and len(luad_md) == 317
    srr_by_samp = luad_md.groupby("sample_acc")["external_id"].apply(list).to_dict()
    lib_scale = (luad_md.groupby("sample_acc")["auc"].sum().reindex(luad_samps) / 1e9).clip(lower=1e-3)

    all_genes_needed = sorted(set(ALL_30_GENES + ["QKI", "RBM47"] + EMT_MES + EMT_EPI + EPI_PUR_GENES + OUTCOME_GENES))
    sym2gid, gid2len = parse_g026_gene_ids(all_genes_needed)
    gid2sym = {v: k for k, v in sym2gid.items()}
    gs_rows = {}
    with gzip.open(os.path.join(R3_DIR, "sra.gene_sums.SRP074349.G026.gz"), "rt") as f:
        for line in f:
            if line.startswith("##"): continue
            srr_cols_g = line.rstrip("\n").split("\t")[1:]
            break
        for line in f:
            ti = line.find("\t")
            gid = line[:ti]
            if gid in gid2sym:
                gs_rows[gid2sym[gid]] = np.fromstring(line[ti + 1:], sep="\t", dtype=np.float64)
    g_srr = pd.DataFrame(gs_rows, index=srr_cols_g).T
    g_pat = pd.DataFrame({sa: g_srr[[c for c in srr_by_samp[sa] if c in g_srr.columns]].sum(axis=1) for sa in luad_samps}, index=g_srr.index)
    lens_kb = pd.Series({g: gid2len[sym2gid[g]] / 1000.0 for g in g_pat.index})
    expr = np.log2(g_pat.div(lens_kb, axis=0).div(lib_scale, axis=1).clip(lower=0) + 1.0)

    # Merged cached 30-gene G026 exon counts
    reg_gids = {g: sym2gid[g] for g in ALL_30_GENES if g in sym2gid}
    ex_gtf = parse_g026_exons(reg_gids)
    ex_gtf["coord_key"] = ex_gtf["chr"].astype(str) + "|" + ex_gtf["start"].astype(str) + "|" + ex_gtf["end"].astype(str) + "|" + ex_gtf["strand"].astype(str)
    ex_gtf_u = ex_gtf.drop_duplicates("coord_key", keep="first").copy()
    ex_old12 = pd.read_parquet(os.path.join(R3_DIR, "gse81089_12regulon_exons_raw.parquet"))
    ex_new18 = pd.read_parquet(os.path.join(G89_DIR, "gse81089_new18regulon_exons_raw.parquet"))
    ex_all = pd.concat([ex_old12, ex_new18], ignore_index=True).drop_duplicates("coord_key", keep="first")
    ex_m = ex_gtf_u.merge(ex_all.drop(columns=["gtf_row_idx"]), on="coord_key", how="inner")
    print(f"Merged unique G026 exons: {len(ex_m)} across {ex_m['gene'].nunique()} genes", flush=True)

    # Patient-level exon counts -> RPKM -> log2 -> relative inclusion
    ex_pat = np.zeros((len(ex_m), len(luad_samps)), dtype=np.float64)
    for j, sa in enumerate(luad_samps):
        cols = [c for c in srr_by_samp[sa] if c in ex_m.columns]
        ex_pat[:, j] = ex_m[cols].values.sum(axis=1)
    ex_log = pd.DataFrame(np.log2(np.maximum((ex_pat / (ex_m["len"].values / 1000.0)[:, None]) / lib_scale.values[None, :], 0.0) + 1.0),
                          index=ex_m.index, columns=luad_samps)
    ex_psi = pd.DataFrame(index=ex_m.index, columns=luad_samps, dtype=float)
    for g, idx in ex_m.groupby("gene").groups.items():
        ex_psi.loc[idx] = ex_log.loc[idx].sub(ex_log.loc[idx].median(axis=0), axis=1)

    # Patient clinical & outcomes & NonOverlap_EMT
    pat_df = pd.DataFrame(index=luad_samps)
    pat_meta = luad_md.drop_duplicates("sample_acc").set_index("sample_acc").reindex(luad_samps)
    pat_df["Stage_High"] = (pd.to_numeric(pat_meta["stage tnm"], errors="coerce") >= 5).astype(float)
    pat_df["Age"] = pd.to_numeric(pat_meta["age"], errors="coerce")
    pat_df["Is_Male"] = (pat_meta["gender"].astype(str).str.lower() == "male").astype(float)
    pat_df["Ever_Smoker"] = (pd.to_numeric(pat_meta["smoking"], errors="coerce").isin([1, 2])).astype(float)
    pat_df["Epi_Purity"] = mscore(expr, EPI_PUR_GENES)
    pat_df["QKI"] = zscore(expr.loc["QKI"])
    pat_df["RBM47"] = zscore(expr.loc["RBM47"])
    pat_df["QKI_minus_RBM47"] = zscore(pat_df["QKI"] - pat_df["RBM47"])
    pat_df["NonOverlap_EMT"] = zscore(mscore(expr, EMT_MES) - mscore(expr, EMT_EPI))
    for nm, gl in {**OUTCOME_DEFS, **DECOMP_DEFS}.items():
        pat_df[nm] = mscore(expr, gl)
    for hg in ALL_30_GENES:
        if hg in expr.index:
            pat_df[f"HOST_{hg}"] = zscore(expr.loc[hg])

    # === FIX 1: Deterministic 3-key tie-breaking ===
    coord_rows, rep_rows = [], []
    reb_items, reb_nocd44, reb_ec_items, hist_items, hist_nocd44 = [], [], [], [], []
    reb_ec_zmap = {}
    cov_clin = ["Epi_Purity", "Stage_High", "Age", "Is_Male", "Ever_Smoker"]

    for _, lr in lift_df.iterrows():
        sub_g = ex_m[(ex_m["gene"] == lr["Gene"]) & (ex_m["strand"] == lr["strand38"])].copy()
        ov = np.minimum(sub_g["end"].values, lr["end38"]) - np.maximum(sub_g["start"].values, lr["start38"]) + 1
        sub_g["ov"] = ov
        sub_g["exact_match"] = ((sub_g["start"].values == lr["start38"]) & (sub_g["end"].values == lr["end38"])).astype(int)
        sub_g["q_pct"] = 100.0 * sub_g["ov"] / max(int(lr["len_hg38"]), 1)
        sub_g["g_pct"] = 100.0 * sub_g["ov"] / sub_g["len"].clip(lower=1)
        sub_g["min_recip"] = np.minimum(sub_g["q_pct"], sub_g["g_pct"])
        best = sub_g.sort_values(["exact_match", "min_recip", "ov"], ascending=[False, False, False]).iloc[0]
        ov_bp = int(best["ov"])
        assert ov_bp > 0 and str(best["strand"]) == str(lr["strand38"])
        q_pct, g_pct, min_pct = float(best["q_pct"]), float(best["g_pct"]), float(best["min_recip"])
        low_ov_flag = min_pct < 50.0
        coord_rows.append({
            **lr.to_dict(),
            "G026_Coord38": f"{best['chr']}:{best['start']}-{best['end']}:{best['strand']}",
            "G026_Len": int(best["len"]), "G026_Strand": str(best["strand"]),
            "Exact_Coord_Match": bool(best["exact_match"]),
            "Overlap_bp": ov_bp,
            "Recip_Ov_Query_Pct": round(q_pct, 1), "Recip_Ov_G026_Pct": round(g_pct, 1),
            "Min_Recip_Ov_Pct": round(min_pct, 1),
            "Low_Overlap_Flag": low_ov_flag,
            "Strand_Match": True,
        })
        pcol = f"PSI_{lr['Panel']}_{lr['Label']}"
        pat_df[pcol] = ex_psi.loc[best.name].values
        zpsi = zscore(pat_df[pcol])
        r_raw, p_raw = stats.spearmanr(pat_df["QKI_minus_RBM47"], pat_df[pcol])
        ols_q = fit_ols(pat_df, pcol, "QKI_minus_RBM47", cov_clin)
        # Raw detection rate (% patients with >=1 raw count on exon)
        det_pct = 100.0 * (ex_pat[ex_m.index.get_loc(best.name)] > 0).mean()
        med_cnt = float(np.median(ex_pat[ex_m.index.get_loc(best.name)]))
        rep_rows.append({
            "Panel": lr["Panel"], "Label": lr["Label"], "Gene": lr["Gene"],
            "eCLIP_1kb": lr["eCLIP_1kb"], "eCLIP_MinDist_bp": lr["eCLIP_MinDist_bp"],
            "TCGA_Sign": "+" if lr["tcga_sign"] > 0 else "-", "TCGA_Axis_beta": lr["tcga_axis_beta"],
            "G026_Coord38": f"{best['chr']}:{best['start']}-{best['end']}:{best['strand']}",
            "G026_Len": int(best["len"]), "Exact_Coord_Match": bool(best["exact_match"]),
            "Min_Recip_Ov_Pct": round(min_pct, 1), "Low_Overlap_Flag": low_ov_flag,
            "Det_Pct_Samples": round(det_pct, 1), "Median_Raw_Count": round(med_cnt, 1),
            "Raw_rho": round(float(r_raw), 4), "Raw_P": float(p_raw),
            "EpiAdj_beta": round(ols_q["beta"], 4), "EpiAdj_P": ols_q["p"],
            "Dir_Match_TCGA": bool(np.sign(ols_q["beta"]) == np.sign(lr["tcga_sign"])),
        })
        if lr["Panel"] == "REBUILT":
            reb_items.append((lr["Gene"], lr["tcga_sign"] * zpsi))
            if lr["Gene"] != "CD44": reb_nocd44.append(lr["tcga_sign"] * zpsi)
            if lr["eCLIP_1kb"]:
                reb_ec_items.append(lr["tcga_sign"] * zpsi)
                reb_ec_zmap[lr["Gene"]] = lr["tcga_sign"] * zpsi
        elif lr["Panel"] == "HIST12":
            hist_items.append(lr["tcga_sign"] * zpsi)
            if lr["Gene"] != "CD44": hist_nocd44.append(lr["tcga_sign"] * zpsi)

    coord_df = pd.DataFrame(coord_rows)
    rep_df = pd.DataFrame(rep_rows)
    # Add BOTH q30 (on 30 REBUILT) and q33 (on 30 REBUILT + 3 CD44V)
    m30 = rep_df["Panel"] == "REBUILT"
    m33 = rep_df["Panel"].isin(["REBUILT", "CD44V"])
    rep_df["BH_q30"] = np.nan
    rep_df["BH_q33"] = np.nan
    rep_df.loc[m30, "BH_q30"] = multipletests(rep_df.loc[m30, "EpiAdj_P"].values, method="fdr_bh")[1]
    rep_df.loc[m33, "BH_q33"] = multipletests(rep_df.loc[m33, "EpiAdj_P"].values, method="fdr_bh")[1]
    # Hard assertions on ADD3 = exact 96 bp!
    add3_r = coord_df[(coord_df["Panel"] == "REBUILT") & (coord_df["Label"] == "ADD3")].iloc[0]
    assert add3_r["G026_Coord38"] == "chr10:110132305-110132400:+" and add3_r["G026_Len"] == 96 and add3_r["Min_Recip_Ov_Pct"] == 100.0, f"ADD3 mismatch: {add3_r.to_dict()}"
    ptk2_r = coord_df[(coord_df["Panel"] == "REBUILT") & (coord_df["Label"] == "PTK2")].iloc[0]
    print(f"[INFO] PTK2 3-key tie-break -> {ptk2_r['G026_Coord38']} ({ptk2_r['G026_Len']} bp, {ptk2_r['Min_Recip_Ov_Pct']}% recip overlap, exact={ptk2_r['Exact_Coord_Match']}, low_ov={ptk2_r['Low_Overlap_Flag']})", flush=True)
    n_low_ov = int(coord_df[coord_df["Panel"] == "REBUILT"]["Low_Overlap_Flag"].sum())
    print(f"[INFO] Total REBUILT exons with Min_Recip_Ov_Pct < 50%: {n_low_ov}/30", flush=True)
    if n_low_ov > 0:
        print(coord_df[(coord_df["Panel"] == "REBUILT") & coord_df["Low_Overlap_Flag"]][["Label","G026_Coord38","len_hg38","G026_Len","Min_Recip_Ov_Pct"]].to_string(index=False))
    print(f"[ASSERT OK] ADD3 exact match -> {add3_r['G026_Coord38']} (96 bp, 100.0% recip overlap)! | PTK2 exact={ptk2_r['Exact_Coord_Match']} ({ptk2_r['Min_Recip_Ov_Pct']}% recip overlap)", flush=True)
    print(f"[CHECK] REBUILT dir match={(rep_df.loc[m30,'Dir_Match_TCGA']).sum()}/30 | q30<0.05 same-dir={((rep_df.loc[m30,'BH_q30']<0.05)&rep_df.loc[m30,'Dir_Match_TCGA']).sum()}/30 | >=50% recip={(rep_df.loc[m30,'Min_Recip_Ov_Pct']>=50).sum()}/30")
    print("  6 eCLIP-direct:")
    print(rep_df[m30 & rep_df["eCLIP_1kb"]][["Gene","G026_Len","Min_Recip_Ov_Pct","Det_Pct_Samples","EpiAdj_beta","EpiAdj_P","BH_q30","BH_q33"]].to_string(index=False))

    # Build panels & TRUE host-gene means
    reb_df_items = pd.DataFrame({g: s for g, s in reb_items}, index=luad_samps)
    pat_df["Rebuilt_30g"] = reb_df_items.mean(axis=1)
    pat_df["Rebuilt_29g_NoCD44"] = pd.concat(reb_nocd44, axis=1).mean(axis=1)
    pat_df["Rebuilt_eCLIP6g"] = pd.concat(reb_ec_items, axis=1).mean(axis=1)
    pat_df["Hist12g"] = pd.concat(hist_items, axis=1).mean(axis=1)
    pat_df["Hist11g_NoCD44"] = pd.concat(hist_nocd44, axis=1).mean(axis=1)
    pat_df["HostGeneMean_30g"] = pd.concat([pat_df[f"HOST_{g}"] for g in ALL_30_GENES], axis=1).mean(axis=1)
    pat_df["HostGeneMean_12g"] = pd.concat([pat_df[f"HOST_{g}"] for g in hist12["gene"]], axis=1).mean(axis=1)
    pat_df["HostGeneMean_6g"] = pd.concat([pat_df[f"HOST_{g}"] for g in ECLIP6_GENES], axis=1).mean(axis=1)
    host6_sep_cols = [f"HOST_{g}" for g in ECLIP6_GENES]

    # Run GSE81089 4-tier + TRUE 6-host + 6-separate + 30-host (traceability) across all 5 panels
    m3_cov = ["QKI", "RBM47", "NonOverlap_EMT"] + cov_clin
    tier_base = [
        ("M0_NoExpr", cov_clin),
        ("M1_Plus_QKIminusRBM47", ["QKI_minus_RBM47"] + cov_clin),
        ("M2_Plus_SplitQKI_RBM47", ["QKI", "RBM47"] + cov_clin),
        ("M3_Plus_Split_NonOverlapEMT", m3_cov),
    ]
    g89_rows = []
    for pcol in ["Rebuilt_30g", "Rebuilt_29g_NoCD44", "Rebuilt_eCLIP6g", "Hist12g", "Hist11g_NoCD44"]:
        if pcol == "Rebuilt_eCLIP6g":
            extra = [
                ("Sens_HostGeneMean_6g", ["HostGeneMean_6g"] + cov_clin),
                ("Sens_Split_EMT_HostGeneMean_6g", m3_cov + ["HostGeneMean_6g"]),
                ("Sens_Split_EMT_6HostGenes_Sep", m3_cov + host6_sep_cols),
                ("Sens_Split_EMT_HostGeneMean_30g_Ref", m3_cov + ["HostGeneMean_30g"]),
            ]
        elif pcol.startswith("Rebuilt"):
            extra = [
                ("Sens_HostGeneMean", ["HostGeneMean_30g"] + cov_clin),
                ("Sens_Split_EMT_HostGeneMean", m3_cov + ["HostGeneMean_30g"]),
            ]
        else:
            extra = [
                ("Sens_HostGeneMean", ["HostGeneMean_12g"] + cov_clin),
                ("Sens_Split_EMT_HostGeneMean", m3_cov + ["HostGeneMean_12g"]),
            ]
        for tname, covs in tier_base + extra:
            tr = [{"Panel": pcol, "Model_Tier": tname, "Outcome": o, **fit_ols(pat_df, o, pcol, covs, hc3=(pcol=="Rebuilt_eCLIP6g" and tname=="M3_Plus_Split_NonOverlapEMT"))} for o in OUTCOME_DEFS]
            tdf = pd.DataFrame(tr)
            tdf["BH_q8"] = multipletests(tdf["p"].fillna(1.0), method="fdr_bh")[1]
            if pcol == "Rebuilt_eCLIP6g" and tname == "M3_Plus_Split_NonOverlapEMT":
                tdf["HC3_q8"] = multipletests(tdf["hc3_p"].fillna(1.0), method="fdr_bh")[1]
            else:
                tdf["HC3_q8"] = np.nan
            g89_rows.extend(tdf.to_dict("records"))

    g89_df = pd.DataFrame(g89_rows)
    # Add 24-test q24 for M3 across the 3 main panels
    m3_24 = g89_df[(g89_df["Model_Tier"] == "M3_Plus_Split_NonOverlapEMT") & (g89_df["Panel"].isin(["Rebuilt_eCLIP6g", "Rebuilt_30g", "Hist12g"]))].index
    g89_df["BH_q24_M3_3Panels"] = np.nan
    g89_df.loc[m3_24, "BH_q24_M3_3Panels"] = multipletests(g89_df.loc[m3_24, "p"].values, method="fdr_bh")[1]

    print("\n=== [CHECK] GSE81089 Rebuilt_eCLIP6g (EXACT 96bp ADD3) ===")
    chk_ec = g89_df[(g89_df["Panel"] == "Rebuilt_eCLIP6g") & (g89_df["Outcome"].isin(["Pericyte_Strict","Pericyte_NoNOTCH3","PDGFRB","DDR1"])) & (g89_df["Model_Tier"].isin(["M0_NoExpr","M1_Plus_QKIminusRBM47","M2_Plus_SplitQKI_RBM47","M3_Plus_Split_NonOverlapEMT","Sens_Split_EMT_HostGeneMean_6g","Sens_Split_EMT_6HostGenes_Sep","Sens_Split_EMT_HostGeneMean_30g_Ref"]))]
    print(chk_ec[["Model_Tier","Outcome","beta","delta_r2","p","BH_q8","hc3_p","HC3_q8","BH_q24_M3_3Panels"]].to_string(index=False))

    # Recompute B2 concordance in GSE81089 (exact 96bp ADD3)
    pat_df["cp_CD8"] = zscore(mscore(expr, ["CD8A","CD8B","CD3D","CD3E","GZMA","GZMB","PRF1","IFNG","CXCL9","CXCL10","STAT1"]))
    pat_df["cp_Pericyte_NoNOTCH3"] = zscore(mscore(expr, ["PDGFRB","MCAM","CSPG4"]))
    pat_df["cp_MMP11_CAF"] = zscore(mscore(expr, ["MMP11","CTHRC1","POSTN","FAP","COL11A1"]))
    pat_df["cp_C1Q_TAM"] = zscore(mscore(expr, ["C1QA","C1QB","C1QC","CD14","CD163","VSIG4"]))
    pat_df["cp_Desert"] = zscore(pd.concat([zscore(expr.loc["RBM47"]), zscore(expr.loc["DDR1"])], axis=1).mean(axis=1))
    pat_df["cp_Excluded"] = zscore(pd.concat([zscore(expr.loc["QKI"]), pat_df["cp_Pericyte_NoNOTCH3"], pat_df["cp_MMP11_CAF"], pat_df["cp_C1Q_TAM"]], axis=1).mean(axis=1))
    pat_df["cp_HotIndex_NoNOTCH3"] = zscore(pat_df["cp_CD8"] - 0.5 * pat_df["cp_Desert"] - 0.5 * pat_df["cp_Excluded"])
    cut_g = float(pat_df["cp_HotIndex_NoNOTCH3"].quantile(2.0 / 3.0))
    pat_df["State3"] = ["Hot" if r["cp_HotIndex_NoNOTCH3"] >= cut_g else ("Cold_A" if r["cp_Desert"] >= r["cp_Excluded"] else "Cold_B") for _, r in pat_df.iterrows()]
    cold_g = pat_df[pat_df["State3"].isin(["Cold_A", "Cold_B"])].copy()
    yb = (cold_g["State3"] == "Cold_B").astype(int).values
    b2_g_rows = []
    for pcol in ["Rebuilt_30g", "Rebuilt_eCLIP6g", "Hist12g"]:
        auc = float(roc_auc_score(yb, cold_g[pcol].values))
        lo, hi = boot_auc_ci(yb, cold_g[pcol].values)
        for mname, thr in [("Median_Split", float(cold_g[pcol].median())), ("Zero_Split", 0.0)]:
            pr = (cold_g[pcol].values >= thr).astype(int)
            tn, fp, fn, tp = int(((yb==0)&(pr==0)).sum()), int(((yb==0)&(pr==1)).sum()), int(((yb==1)&(pr==0)).sum()), int(((yb==1)&(pr==1)).sum())
            od, pv = stats.fisher_exact([[tn, fp], [fn, tp]])
            ra, pa = stats.spearmanr(pat_df[pcol], pat_df["cp_Excluded"] - pat_df["cp_Desert"])
            rc, pc = stats.spearmanr(cold_g[pcol], cold_g["cp_Excluded"] - cold_g["cp_Desert"])
            rh, ph = stats.spearmanr(pat_df[pcol], pat_df["cp_HotIndex_NoNOTCH3"])
            b2_g_rows.append({
                "Cohort": "GSE81089_n108", "Panel": pcol, "Metric_or_Cut": mname,
                "n_Total": 108, "n_Hot": int((pat_df["State3"]=="Hot").sum()), "n_Cold": len(cold_g),
                "n_ColdA": int((yb==0).sum()), "n_ColdB": int((yb==1).sum()),
                "Threshold": round(thr, 4), "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                "Agreement_Pct": round(100.0*(tn+tp)/len(yb), 2),
                "Cohens_Kappa": round(float(cohen_kappa_score(yb, pr)), 4),
                "Fisher_OR": round(float(od), 3), "OR_CI95": "", "Fisher_P": float(pv),
                "ROC_AUC_ColdB": round(auc, 4), "AUC_CI95": f"[{lo:.4f},{hi:.4f}]",
                "Rho_All_ExclMinusDes": round(float(ra), 4), "P_All_ExclMinusDes": float(pa),
                "Rho_Cold_ExclMinusDes": round(float(rc), 4), "P_Cold_ExclMinusDes": float(pc),
                "Rho_All_HotIndex": round(float(rh), 4), "P_All_HotIndex": float(ph),
            })
    b2_old = pd.read_csv(os.path.join(V2_DIR, "v2_crosslayer_concordance_b2.csv"))
    b2_new = pd.concat([b2_old[b2_old["Cohort"] != "GSE81089_n108"], pd.DataFrame(b2_g_rows)], ignore_index=True)
    print("\n=== B2 GSE81089 (EXACT 96bp ADD3) ===")
    print(pd.DataFrame(b2_g_rows)[["Panel","Metric_or_Cut","Agreement_Pct","Cohens_Kappa","ROC_AUC_ColdB"]].to_string(index=False))

    # === TCGA-LUAD (n=486) True 6-host, 6-sep, 30-host, AND M3_EMT + NNLS_StromalShare ===
    tcga_raw = os.path.join(E_ARCH, r"sc_visium_tcga\gse131907_tcga_luad_raw")
    tcga = pd.read_parquet(os.path.join(RES_DIR, "tcga_luad_phase2_master.parquet"))
    hiseq = pd.read_csv(os.path.join(tcga_raw, "TCGA_LUAD_HiSeqV2.gz"), sep="\t", index_col=0)
    psi_full = pd.read_parquet(os.path.join(P4_DIR, "tcga_full_map", "tcga_luad_full30_psi_proxy.parquet"))
    common = sorted(set(tcga.index) & set(psi_full.index) & set(hiseq.columns))
    tdf_m = tcga.loc[common].copy()
    tex = hiseq[common]
    tdf_m["Rebuilt_eCLIP6g"] = pd.concat([(1.0 if r["Axis_beta"] > 0 else -1.0) * zscore(psi_full[r["probe"]]) for _, r in reb[reb["QKI_eCLIP_1kb"]].iterrows()], axis=1).mean(axis=1)
    tdf_m["Rebuilt_30g"] = pd.concat([(1.0 if r["Axis_beta"] > 0 else -1.0) * zscore(psi_full[r["probe"]]) for _, r in reb.iterrows()], axis=1).mean(axis=1)
    tdf_m["QKI"] = zscore(tex.loc["QKI"])
    tdf_m["RBM47"] = zscore(tex.loc["RBM47"])
    tdf_m["NonOverlap_EMT"] = zscore(mscore(tex, EMT_MES) - mscore(tex, EMT_EPI))
    tdf_m["NNLS_StromalShare"] = (tdf_m["NNLS_CAF_Fibro"] + tdf_m["NNLS_Pericyte"] + tdf_m["NNLS_Endothelial"]) / (1.0 - tdf_m["NNLS_Malignant_Epi"]).clip(lower=0.05)
    tdf_m["HostGeneMean_6g"] = pd.concat([zscore(tex.loc[g]) for g in ECLIP6_GENES], axis=1).mean(axis=1)
    tdf_m["HostGeneMean_30g"] = pd.concat([zscore(tex.loc[g]) for g in ALL_30_GENES], axis=1).mean(axis=1)
    for g in ECLIP6_GENES:
        tdf_m[f"HOST_{g}"] = zscore(tex.loc[g])
    for o, gl in OUTCOME_DEFS.items():
        tdf_m[o] = mscore(tex, gl)

    t_base = ["PanCan_ABSOLUTE_Purity", "Mut_TP53", "Stage_High"]
    t_m3emt = t_base + ["QKI", "RBM47", "NonOverlap_EMT"]
    tcga_ctrl_rows = []
    for tname, covs in [
        ("TCGA_M3_EMT", t_m3emt),
        ("TCGA_M3_EMT_HostMean6g", t_m3emt + ["HostGeneMean_6g"]),
        ("TCGA_M3_EMT_6HostGenes_Sep", t_m3emt + host6_sep_cols),
        ("TCGA_M3_EMT_HostMean30g_Ref", t_m3emt + ["HostGeneMean_30g"]),
        ("TCGA_M3_EMT_Plus_NNLS_StromalShare", t_m3emt + ["NNLS_StromalShare"]),
    ]:
        tr = [{"Cohort": "TCGA_LUAD_n486", "Analysis": tname, "Outcome": o, **fit_ols(tdf_m, o, "Rebuilt_eCLIP6g", covs)} for o in OUTCOME_DEFS]
        tt = pd.DataFrame(tr)
        tt["BH_q8"] = multipletests(tt["p"].fillna(1.0), method="fdr_bh")[1]
        tcga_ctrl_rows.extend(tt.to_dict("records"))
    tcga_ctrl_df = pd.DataFrame(tcga_ctrl_rows)
    print("\n=== [CHECK] TCGA-LUAD (n=486) Host & NNLS Controls on Rebuilt_eCLIP6g ===")
    print(tcga_ctrl_df[tcga_ctrl_df["Outcome"].isin(["Pericyte_Strict","Pericyte_NoNOTCH3","PDGFRB"])][["Analysis","Outcome","beta","delta_r2","p","BH_q8"]].to_string(index=False))

    # === FIX 2: Comprehensive Sensitivity Suite (Fig2B_Sensitivity_HC3_LOEO_Pairwise) ===
    sens_rows = []
    # 2.1 HC3 + OLS q24 (all 8 outcomes)
    sub_m3_e = g89_df[(g89_df["Panel"] == "Rebuilt_eCLIP6g") & (g89_df["Model_Tier"] == "M3_Plus_Split_NonOverlapEMT")]
    for _, r in sub_m3_e.iterrows():
        sens_rows.append({
            "Test_Family": "HC3_and_q24_GSE81089_M3", "Item": "Rebuilt_eCLIP6g", "Outcome": r["Outcome"],
            "n": int(r["n"]), "beta": round(r["beta"], 4), "CI95_lo": round(r["ci_lo"], 4), "CI95_hi": round(r["ci_hi"], 4),
            "OLS_P": r["p"], "OLS_q8": r["BH_q8"], "OLS_q24_3Panels": r["BH_q24_M3_3Panels"],
            "HC3_SE": round(r["hc3_se"], 4), "HC3_P": r["hc3_p"], "HC3_q8": r["HC3_q8"],
            "Delta_R2": round(r["delta_r2"], 4), "Note": "HC3 heteroscedasticity-robust t-ref & 3-panel 24-test BH-FDR",
        })

    # 2.2 LOEO (leave-one-exon-out across 6 eCLIP6g exons)
    for drop_g in ECLIP6_GENES:
        kept = [reb_ec_zmap[g] for g in ECLIP6_GENES if g != drop_g]
        pat_df["TMP_LOEO"] = pd.concat(kept, axis=1).mean(axis=1)
        tr = [fit_ols(pat_df, o, "TMP_LOEO", m3_cov) for o in OUTCOME_DEFS]
        qs = multipletests([x["p"] for x in tr], method="fdr_bh")[1]
        for o, rr, qv in zip(OUTCOME_DEFS, tr, qs):
            if o in ("Pericyte_Strict", "Pericyte_NoNOTCH3", "PDGFRB", "DDR1"):
                sens_rows.append({
                    "Test_Family": "LOEO_Drop1Exon_GSE81089_M3", "Item": f"Drop_{drop_g}_5g", "Outcome": o,
                    "n": rr["n"], "beta": round(rr["beta"], 4), "CI95_lo": round(rr["ci_lo"], 4), "CI95_hi": round(rr["ci_hi"], 4),
                    "OLS_P": rr["p"], "OLS_q8": float(qv), "Delta_R2": round(rr["delta_r2"], 4),
                    "Note": "Recomputed 5-exon mean omitting " + drop_g,
                })

    # 2.3 LOPO (108 Swedish patients, fixed full-cohort standardized predictor)
    x_fixed = zscore(pat_df["Rebuilt_eCLIP6g"])
    for o in ["Pericyte_Strict", "Pericyte_NoNOTCH3", "PDGFRB"]:
        y_fixed = zscore(pat_df[o])
        bs = []
        for idx_drop in range(len(pat_df)):
            keep = pat_df.index != pat_df.index[idx_drop]
            Xk = sm.add_constant(pd.DataFrame({**{c: zscore(pat_df.loc[keep, c]) for c in m3_cov}, "X": x_fixed.loc[keep]}))
            bs.append(float(sm.OLS(y_fixed.loc[keep], Xk).fit().params["X"]))
        sens_rows.append({
            "Test_Family": "LOPO_108Pts_FixedScale_GSE81089_M3", "Item": "108_Patients_MinMax", "Outcome": o,
            "n": 107, "beta": round(float(np.median(bs)), 4), "CI95_lo": round(float(np.min(bs)), 4), "CI95_hi": round(float(np.max(bs)), 4),
            "Note": f"Fixed-scale leave-one-patient-out range=[{min(bs):.3f},{max(bs):.3f}]; all_positive={all(v>0 for v in bs)}",
        })

    # 2.4 Direct nested panel stacking (eCLIP6g over M3+Rebuilt_30g & reverse) + 1,000x paired bootstrap dR2 diff
    rng = np.random.default_rng(2026)
    tr_fwd = [fit_ols(pat_df, o, "Rebuilt_eCLIP6g", m3_cov + ["Rebuilt_30g"]) for o in OUTCOME_DEFS]
    q_fwd = multipletests([x["p"] for x in tr_fwd], method="fdr_bh")[1]
    tr_rev = [fit_ols(pat_df, o, "Rebuilt_30g", m3_cov + ["Rebuilt_eCLIP6g"]) for o in OUTCOME_DEFS]
    q_rev = multipletests([x["p"] for x in tr_rev], method="fdr_bh")[1]
    for o, rf, qf, rrv, qrv in zip(OUTCOME_DEFS, tr_fwd, q_fwd, tr_rev, q_rev):
        # Bootstrap dR2(eCLIP6g) - dR2(Rebuilt_30g) relative to M3
        if o in ("Pericyte_Strict", "Pericyte_NoNOTCH3", "PDGFRB", "DDR1"):
            d_sub = pat_df[[o, "Rebuilt_eCLIP6g", "Rebuilt_30g"] + m3_cov].dropna()
            yb_arr = zscore(d_sub[o]).values
            Xm0 = np.column_stack([np.ones(len(d_sub))] + [zscore(d_sub[c]).values for c in m3_cov])
            xe_arr = zscore(d_sub["Rebuilt_eCLIP6g"]).values
            x3_arr = zscore(d_sub["Rebuilt_30g"]).values
            diffs = np.empty(1000)
            nn = len(d_sub)
            for k in range(1000):
                ix = rng.integers(0, nn, nn)
                yy = yb_arr[ix]
                sst = np.sum((yy - yy.mean()) ** 2)
                r0 = yy - Xm0[ix] @ np.linalg.lstsq(Xm0[ix], yy, rcond=None)[0]
                X1 = np.column_stack([Xm0[ix], xe_arr[ix]])
                r1 = yy - X1 @ np.linalg.lstsq(X1, yy, rcond=None)[0]
                X2 = np.column_stack([Xm0[ix], x3_arr[ix]])
                r2 = yy - X2 @ np.linalg.lstsq(X2, yy, rcond=None)[0]
                diffs[k] = (np.sum(r2**2) - np.sum(r1**2)) / max(sst, 1e-12)
            b_lo, b_hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
            note_b = f"Paired boot dR2(eCLIP6g)-dR2(Rebuilt30g) 95% CI=[{b_lo:+.4f},{b_hi:+.4f}]"
        else:
            b_lo, b_hi, note_b = np.nan, np.nan, ""
        sens_rows.append({
            "Test_Family": "Direct_Stack_eCLIP6g_over_M3_plus_30g", "Item": "Add_eCLIP6g_on_Rebuilt30g", "Outcome": o,
            "n": rf["n"], "beta": round(rf["beta"], 4), "CI95_lo": round(rf["ci_lo"], 4), "CI95_hi": round(rf["ci_hi"], 4),
            "OLS_P": rf["p"], "OLS_q8": float(qf), "Delta_R2": round(rf["delta_r2"], 4), "Note": note_b,
        })
        if o in ("Pericyte_Strict", "Pericyte_NoNOTCH3", "PDGFRB"):
            sens_rows.append({
                "Test_Family": "Direct_Stack_30g_over_M3_plus_eCLIP6g", "Item": "Add_Rebuilt30g_on_eCLIP6g", "Outcome": o,
                "n": rrv["n"], "beta": round(rrv["beta"], 4), "CI95_lo": round(rrv["ci_lo"], 4), "CI95_hi": round(rrv["ci_hi"], 4),
                "OLS_P": rrv["p"], "OLS_q8": float(qrv), "Delta_R2": round(rrv["delta_r2"], 4), "Note": "Reverse nesting order",
            })

    # 2.5 Pericyte_Strict component decomposition
    for o in DECOMP_DEFS:
        rr = fit_ols(pat_df, o, "Rebuilt_eCLIP6g", m3_cov, hc3=True)
        sens_rows.append({
            "Test_Family": "Strict_Component_Decomp_GSE81089_M3", "Item": "Rebuilt_eCLIP6g", "Outcome": o,
            "n": rr["n"], "beta": round(rr["beta"], 4), "CI95_lo": round(rr["ci_lo"], 4), "CI95_hi": round(rr["ci_hi"], 4),
            "OLS_P": rr["p"], "HC3_P": rr["hc3_p"], "Delta_R2": round(rr["delta_r2"], 4),
            "Note": ",".join(DECOMP_DEFS[o]),
        })

    # 2.6 Exhaustive C(30,6)=593,775 6-of-30 combination delta-R2 reference (vectorized numpy!)
    print("Computing exhaustive C(30,6)=593,775 6-of-30 reference in GSE81089 M3...", flush=True)
    Z30 = reb_df_items.values  # (108, 30), already signed & z-scored
    Xm = np.column_stack([np.ones(len(pat_df))] + [zscore(pat_df[c]).values for c in m3_cov])
    Q, _ = np.linalg.qr(Xm)
    Z30_res = Z30 - Q @ (Q.T @ Z30)  # (108, 30)
    ec_idx = [list(reb_df_items.columns).index(g) for g in ECLIP6_GENES]
    combos = np.array(list(itertools.combinations(range(30), 6)), dtype=np.int16)  # (593775, 6)
    assert combos.shape[0] == 593775
    G_mat = Z30_res.T @ Z30_res  # (30, 30) Gram matrix!
    for o in ["Pericyte_Strict", "Pericyte_NoNOTCH3", "PDGFRB"]:
        y_vec = zscore(pat_df[o]).values
        y_res = y_vec - Q @ (Q.T @ y_vec)
        sst = float(np.sum((y_vec - y_vec.mean()) ** 2))
        c_vec = Z30_res.T @ y_res  # (30,)
        # For any subset S of size 6, sum(Z_i) dot y_res = sum_{i in S} c_i, ||sum(Z_i)||^2 = sum_{i,j in S} G_{ij}
        # Chunked exact computation
        obs_c = float(np.sum(c_vec[ec_idx]))
        obs_g = float(np.sum(G_mat[np.ix_(ec_idx, ec_idx)]))
        obs_dr2 = (obs_c ** 2 / obs_g) / sst
        ge_cnt = 0
        chunk = 100000
        for s0 in range(0, len(combos), chunk):
            cb = combos[s0:s0 + chunk]
            cs = c_vec[cb].sum(axis=1)
            # Gram sum via (cb @ G)? Faster: sum over 6 indices
            gs = np.zeros(len(cb), dtype=np.float64)
            for a in range(6):
                ga = G_mat[cb[:, a]]  # (chunk, 30)
                for b in range(6):
                    gs += ga[np.arange(len(cb)), cb[:, b]]
            dr2_cb = (cs * cs / np.maximum(gs, 1e-12)) / sst
            ge_cnt += int((dr2_cb >= obs_dr2 - 1e-12).sum())
        pct = 100.0 * ge_cnt / 593775.0
        sens_rows.append({
            "Test_Family": "Exhaustive_593775_6of30_Ref_GSE81089_M3", "Item": "Rebuilt_eCLIP6g_Rank", "Outcome": o,
            "n": 108, "Delta_R2": round(obs_dr2, 5),
            "Note": f"ge_count={ge_cnt}/593775 ({pct:.2f}% top); descriptive reference only (not a P value)",
        })
        print(f"  593,775 ref [{o}]: obs_dR2={obs_dr2:.5f} | >=obs: {ge_cnt}/593775 ({pct:.2f}%)")

    # 2.7 Host-gene & TCGA NNLS_StromalShare rows appended cleanly
    for _, r in g89_df[(g89_df["Panel"] == "Rebuilt_eCLIP6g") & (g89_df["Model_Tier"].str.contains("Host")) & (g89_df["Outcome"].isin(["Pericyte_Strict","Pericyte_NoNOTCH3","PDGFRB","DDR1"]))].iterrows():
        sens_rows.append({
            "Test_Family": f"GSE81089_{r['Model_Tier']}", "Item": "Rebuilt_eCLIP6g", "Outcome": r["Outcome"],
            "n": int(r["n"]), "beta": round(r["beta"], 4), "CI95_lo": round(r["ci_lo"], 4), "CI95_hi": round(r["ci_hi"], 4),
            "OLS_P": r["p"], "OLS_q8": r["BH_q8"], "Delta_R2": round(r["delta_r2"], 4), "Note": r["Model_Tier"],
        })
    for _, r in tcga_ctrl_df[tcga_ctrl_df["Outcome"].isin(["Pericyte_Strict","Pericyte_NoNOTCH3","PDGFRB","DDR1"])].iterrows():
        sens_rows.append({
            "Test_Family": r["Analysis"], "Item": "Rebuilt_eCLIP6g", "Outcome": r["Outcome"],
            "n": int(r["n"]), "beta": round(r["beta"], 4), "CI95_lo": round(r["ci_lo"], 4), "CI95_hi": round(r["ci_hi"], 4),
            "OLS_P": r["p"], "OLS_q8": r["BH_q8"], "Delta_R2": round(r["delta_r2"], 4), "Note": "TCGA-LUAD n=486 control",
        })

    # Save all outputs into step6_final_seal/
    coord_df.to_csv(os.path.join(S6_DIR, "step6_gse81089_coords_exact_add3.csv"), index=False)
    rep_df.to_csv(os.path.join(S6_DIR, "step6_gse81089_per_exon_q30_q33.csv"), index=False)
    g89_df.to_csv(os.path.join(S6_DIR, "step6_gse81089_4tier_exact_add3_true6host.csv"), index=False)
    tcga_ctrl_df.to_csv(os.path.join(S6_DIR, "step6_tcga_host_and_nnls_controls.csv"), index=False)
    b2_new.to_csv(os.path.join(S6_DIR, "step6_v2_crosslayer_concordance_b2.csv"), index=False)
    pd.DataFrame(sens_rows).to_csv(os.path.join(S6_DIR, "step6_fig2b_sensitivity_hc3_loeo_pairwise.csv"), index=False)

    print(f"\n=== ALL FIX 1 & 2 TABLES SAVED ({time.time()-t0:.1f}s) ===")
    print("Direct stacking summary:")
    print(pd.DataFrame(sens_rows).query("Test_Family=='Direct_Stack_eCLIP6g_over_M3_plus_30g' and Outcome in ['Pericyte_Strict','Pericyte_NoNOTCH3','PDGFRB']")[["Outcome","beta","OLS_P","OLS_q8","Delta_R2","Note"]].to_string(index=False))
    print("\nLOEO Drop_MARK3 & Drop_ADD3:")
    print(pd.DataFrame(sens_rows).query("Test_Family=='LOEO_Drop1Exon_GSE81089_M3' and Item in ['Drop_MARK3_5g','Drop_ADD3_5g']")[["Item","Outcome","beta","OLS_P","OLS_q8"]].to_string(index=False))


if __name__ == "__main__":
    main()
