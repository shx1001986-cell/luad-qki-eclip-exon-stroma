#!/usr/bin/env python3
"""
Phase 4 Task 1.2: Full 30-Gene TCGA-LUAD Exon Universe Rebuild (836 probes, 30/30 genes)
Strictly blind to all TME outcomes during exon selection!
- Fetches ALL 836 probes from live UCSC Xena TCGA.LUAD.sampleMap/HiSeqV2_exon (batch=100)
- Builds phase4_T1_30gene_fate_table.csv
- Selects MultiExon_Rebuilt_Kg (Axis_FDR_Full < 0.01 & |Axis_beta| >= 0.15, 1 top probe/gene, signed by Axis_beta)
- Parallel controls: Rebuilt_NoCD44, eCLIP_Direct_Rebuilt, Hist12g, Hist11g_NoCD44
- Recomputes ENCODE QKI eCLIP +-1kb 2x2 enrichment across FULL universe
- Recomputes ENCODE HepG2 QKI shRNA KD dPSI vs TCGA_QKI_beta & TCGA_Axis_beta (querying Ensembl REST for new genes if needed!)
- Recomputes TCGA n=486 M1/M2/M3/5-driver & matched n=187 M4 side-by-side (Rebuilt vs Hist12g)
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

import gzip
import json
import subprocess
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

EXT_DIR = _REL_RAW / "ext_cohorts"
ENC_DIR = EXT_DIR / "encode_qki_rbm47"
RES_DIR = _REL_DATA / "audit_ref" / "results"
P5_DIR = _REL_DATA / "audit_ref" / "patch5"
P4 = _REL_DATA / "audit_ref" / "phase4_upstream_rebuild"
MAP_DIR = P4 / "tcga_full_map"

XENA_DATA = "https://tcga.xenahubs.net/data/"
DS = "TCGA.LUAD.sampleMap/HiSeqV2_exon"

REGULON_30 = [
    "CD44", "FGFR2", "ENAH", "FLNB", "NUMB", "CTNND1", "TJP1",
    "ADD3", "ITGA6", "MAP3K7", "ARHGEF11", "EXOC7", "FN1", "INSR",
    "KIF13A", "LRRFIP2", "MARK3", "MYO18A", "OSBPL8", "RALGPS2",
    "SCRIB", "SLK", "USO1", "EPB41L2", "PTK2", "TPM1", "CLSTN1",
    "MACF1", "SORBS1", "NF2",
]


def zscore(s):
    s = pd.to_numeric(s, errors="coerce")
    sd = s.std(ddof=1)
    if pd.isna(sd) or sd == 0:
        return pd.Series(np.nan, index=s.index)
    return (s - s.mean()) / sd


def fit_std_ols(df, outcome, predictor, covars):
    cols = [outcome, predictor] + covars
    sub = df[cols].dropna().copy()
    n = len(sub)
    if n < 25 or sub[predictor].std() == 0 or sub[outcome].std() == 0:
        return {"n": n, "beta": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p": np.nan, "delta_r2": np.nan}
    y = zscore(sub[outcome])
    c_dict = {c: zscore(sub[c]) for c in covars if sub[c].std() > 0}
    X_red = sm.add_constant(pd.DataFrame(c_dict, index=sub.index))
    X_full = X_red.copy()
    X_full[predictor] = zscore(sub[predictor])
    mr = sm.OLS(y, X_red).fit()
    mf = sm.OLS(y, X_full).fit()
    b, se = float(mf.params[predictor]), float(mf.bse[predictor])
    return {"n": n, "beta": b, "ci_lo": b - 1.96 * se, "ci_hi": b + 1.96 * se, "p": float(mf.pvalues[predictor]), "delta_r2": float(mf.rsquared - mr.rsquared)}


def xena_post(q):
    p = subprocess.run(
        ["curl.exe", "-fsSL", "--retry", "4", "--retry-delay", "2", "--max-time", "120", "-H", "Content-Type: text/plain", "-X", "POST", "--data-binary", "@-", XENA_DATA],
        input=q.encode("utf-8"), capture_output=True,
    )
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode(errors="replace")[:300])
    return json.loads(p.stdout.decode("utf-8"))


def load_eclip_peaks():
    peaks = {}
    for fn, cell in [("QKI_eCLIP_K562_hg19_ENCFF027CBV.bed.gz", "K562"), ("QKI_eCLIP_HepG2_hg19_ENCFF445CGF.bed.gz", "HepG2")]:
        with gzip.open(ENC_DIR / fn, "rt") as f:
            for line in f:
                ps = line.strip().split("\t")
                if len(ps) < 3:
                    continue
                sig = float(ps[6]) if len(ps) > 6 else 1.0
                peaks.setdefault(ps[0], []).append((int(ps[1]), int(ps[2]), cell, sig))
    return peaks


def fetch_all_836_exons(tcga_samples):
    pq = MAP_DIR / "tcga_luad_30gene_FULL_836exons_hg19.parquet"
    meta_df = pd.read_csv(MAP_DIR / "regulon30_fullmap_probes_hg19.csv")
    if pq.exists():
        print(f"Using cached FULL exon parquet: {pq}", flush=True)
        return pd.read_parquet(pq), meta_df

    q_s = f'(query {{:select [:code.value] :from [:dataset] :join [:field [:= :dataset.id :dataset_id] :code [:= :field.id :field_id]] :where [:and [:= :dataset.name "{DS}"] [:= :field.name "sampleID"]]}})'
    all_samps = [x["value"] for x in xena_post(q_s)]
    keep_samps = [s for s in tcga_samples if s in set(all_samps)]
    probes = meta_df["probe"].tolist()
    print(f"Fetching {len(probes)} probes x {len(keep_samps)} TCGA-LUAD samples from Xena live...", flush=True)
    val_dict = {}
    for i in range(0, len(probes), 100):
        batch = probes[i:i + 100]
        q_f = f'(fetch [{{:table "{DS}" :columns {json.dumps(batch)} :samples {json.dumps(keep_samps)}}}])'
        arrs = xena_post(q_f)
        if len(arrs) == 1 and isinstance(arrs[0], list) and len(arrs[0]) == len(batch) and isinstance(arrs[0][0], list):
            arrs = arrs[0]
        for pr, vals in zip(batch, arrs):
            val_dict[pr] = [np.nan if (v is None or v == "NaN") else float(v) for v in vals]
        print(f"  batch {i//100+1}/{(len(probes)+99)//100} ({min(i+100, len(probes))}/{len(probes)}) done", flush=True)
    ex_df = pd.DataFrame(val_dict, index=keep_samps)
    ex_df.to_parquet(pq)
    print(f"[SAVED] {pq} shape={ex_df.shape}", flush=True)
    return ex_df, meta_df


def fetch_grch37_tx_exons(genes):
    cache_p = MAP_DIR / "regulon_rebuilt_grch37_tx_exons.json"
    old_p = ENC_DIR / "regulon12_grch37_transcripts_exons.json"
    data = json.loads(old_p.read_text(encoding="utf-8")) if old_p.exists() else {}
    if cache_p.exists():
        data.update(json.loads(cache_p.read_text(encoding="utf-8")))
    need = [g for g in genes if g not in data]
    if need:
        print(f"Fetching GRCh37 transcript exon structures for {len(need)} newly selected genes: {need}", flush=True)
        for g in need:
            for att in range(3):
                try:
                    r = requests.get(
                        f"https://grch37.rest.ensembl.org/lookup/symbol/homo_sapiens/{g}?expand=1",
                        headers={"Content-Type": "application/json"}, timeout=30,
                    )
                    if r.status_code == 200:
                        data[g] = r.json()
                        break
                    time.sleep(1.0)
                except Exception:
                    time.sleep(1.5)
        cache_p.write_text(json.dumps(data), encoding="utf-8")
    return data


def run_hepg2_kd(best_df, tcga_genes_meta):
    # Load ENCODE HepG2 CTRL (2 reps) and KD (2 reps) transcript TPM TSVs
    def load_tsv(fn):
        df = pd.read_csv(ENC_DIR / fn, sep="\t", usecols=["transcript_id", "TPM"])
        df["enst"] = df["transcript_id"].astype(str).str.split(".").str[0]
        return df.groupby("enst")["TPM"].sum()

    ctrl1 = load_tsv("QKI_HepG2_CTRL_rep1_ENCFF831BTU.tsv")
    ctrl2 = load_tsv("QKI_HepG2_CTRL_rep2_ENCFF780VRE.tsv")
    kd1 = load_tsv("QKI_HepG2_KD_rep1_ENCFF439BOJ.tsv")
    kd2 = load_tsv("QKI_HepG2_KD_rep2_ENCFF515HON.tsv")

    tx_data = fetch_grch37_tx_exons(best_df["gene"].tolist())
    rows = []
    for _, r in best_df.iterrows():
        g = r["gene"]
        s0, e0 = int(r["start"]), int(r["end"])
        js = tx_data.get(g)
        if not js or "Transcript" not in js:
            rows.append({"gene": g, "probe": r["probe"], "HepG2_Mean_TPM": np.nan, "Note": "no_ensembl_lookup"})
            continue
        inc_tx, exc_tx = [], []
        for tr in js["Transcript"]:
            tid = tr["id"].split(".")[0]
            exs = tr.get("Exon", [])
            # Does this transcript span the exon genomic locus?
            if not exs:
                continue
            t_start = min(ex["start"] for ex in exs)
            t_end = max(ex["end"] for ex in exs)
            if t_start > s0 or t_end < e0:
                continue
            hit = any(max(ex["start"], s0) <= min(ex["end"], e0) and (min(ex["end"], e0) - max(ex["start"], s0) + 1) >= 0.5 * (e0 - s0 + 1) for ex in exs)
            if hit:
                inc_tx.append(tid)
            else:
                exc_tx.append(tid)

        all_tx = inc_tx + exc_tx
        def psi_of(ser):
            ti = float(ser.reindex(inc_tx).fillna(0).sum())
            te = float(ser.reindex(exc_tx).fillna(0).sum())
            return ti, te, (100.0 * ti / (ti + te) if (ti + te) > 0 else np.nan)

        ci1, ce1, pc1 = psi_of(ctrl1)
        ci2, ce2, pc2 = psi_of(ctrl2)
        ki1, ke1, pk1 = psi_of(kd1)
        ki2, ke2, pk2 = psi_of(kd2)
        mean_tpm = 0.25 * ((ci1 + ce1) + (ci2 + ce2) + (ki1 + ke1) + (ki2 + ke2))
        dpsi = (0.5 * (pk1 + pk2) - 0.5 * (pc1 + pc2)) if all(np.isfinite([pc1, pc2, pk1, pk2])) else np.nan
        p_t = np.nan
        if all(np.isfinite([pc1, pc2, pk1, pk2])) and (pc1 != pc2 or pk1 != pk2):
            _, p_t = stats.ttest_ind([pk1, pk2], [pc1, pc2])
        exp_dir = "+" if r["QKI_beta"] < 0 else "-"  # QKI KD relieves QKI repression/activation
        obs_dir = "+" if (pd.notna(dpsi) and dpsi > 0) else ("-" if pd.notna(dpsi) and dpsi < 0 else "NA")
        rows.append({
            "gene": g, "probe": r["probe"], "chrom": r["chrom"],
            "QKI_eCLIP_1kb": bool(r["QKI_eCLIP_1kb"]),
            "QKI_eCLIP_MinDist_bp": r["QKI_eCLIP_MinDist_bp"],
            "TCGA_QKI_beta": float(r["QKI_beta"]),
            "TCGA_Axis_beta": float(r["Axis_beta"]),
            "HepG2_Mean_TPM": round(mean_tpm, 2),
            "N_Tx_Inc": len(inc_tx), "N_Tx_Exc": len(exc_tx),
            "PSI_CTRL_Mean": round(0.5 * (pc1 + pc2), 2) if np.isfinite(pc1 + pc2) else np.nan,
            "PSI_KD_Mean": round(0.5 * (pk1 + pk2), 2) if np.isfinite(pk1 + pk2) else np.nan,
            "Delta_PSI_pp": round(dpsi, 2) if pd.notna(dpsi) else np.nan,
            "Rep_ttest_P_df2": float(p_t) if pd.notna(p_t) else np.nan,
            "Expected_KD_Dir_from_QKI": exp_dir, "Observed_KD_Dir": obs_dir,
            "Dir_Concordant_QKI": (exp_dir == obs_dir) if obs_dir != "NA" else False,
        })
    return pd.DataFrame(rows)


def main():
    tcga = pd.read_parquet(RES_DIR / "tcga_luad_phase2_master.parquet")
    # Load NNLS & ESTIMATE stromal shares from phase2 saved master or recompute quickly if present
    # Check available columns in tcga
    print("TCGA master cols sample:", [c for c in tcga.columns if "Stromal" in c or "Hist" in c or "Mut_" in c or "Pericyte" in c or "NNLS" in c])
    # Also load NNLS/ESTIMATE covariates from patch1/results if stored separately
    nnls_p = RES_DIR / "verify1_tcga_nnls_deconv_proportions.csv"
    if nnls_p.exists():
        nnls = pd.read_csv(nnls_p, index_col=0)
        for c in nnls.columns:
            if c not in tcga.columns:
                tcga[c] = nnls[c].reindex(tcga.index)
    if "Stromal_Share_in_TME" not in tcga.columns and "NNLS_CAF_Fibro" in tcga.columns:
        tcga["Stromal_Share_in_TME"] = (tcga["NNLS_CAF_Fibro"] + tcga["NNLS_Pericyte"] + tcga["NNLS_Endothelial"]) / (1.0 - tcga["NNLS_Malignant_Epi"]).clip(lower=0.05)
    # Build NOTCH3-free Pericyte signatures from TCGA raw expression if needed
    xena_expr_p = RES_DIR / "tcga_luad_expression_full.parquet"
    if "Pericyte_NoNOTCH3" not in tcga.columns:
        for cand in ["PDGFRB", "MCAM", "CSPG4", "RGS5", "ABCC9", "KCNJ8", "NOTCH3"]:
            if cand not in tcga.columns:
                pass
        # Check existing patch5a table or fetch missing genes from Xena
        need_g = [g for g in ["PDGFRB", "MCAM", "CSPG4", "RGS5", "ABCC9", "KCNJ8", "C1QA", "C1QB", "C1QC", "CD163", "MRC1", "VSIG4", "FOLR2"] if g not in tcga.columns]
        if need_g:
            print(f"Fetching {len(need_g)} clean-signature genes from Xena TCGA HiSeqV2: {need_g}", flush=True)
            q_sg = f'(fetch [{{:table "TCGA.LUAD.sampleMap/HiSeqV2" :columns {json.dumps(need_g)} :samples {json.dumps(list(tcga.index))}}}])'
            arrs = xena_post(q_sg)
            if len(arrs) == 1 and isinstance(arrs[0], list) and len(arrs[0]) == len(need_g):
                arrs = arrs[0]
            for g, vals in zip(need_g, arrs):
                tcga[g] = [np.nan if (v is None or v == "NaN") else float(v) for v in vals]
        tcga["Pericyte_NoNOTCH3"] = pd.concat([zscore(tcga[g]) for g in ["PDGFRB", "MCAM", "CSPG4"] if g in tcga.columns], axis=1).mean(axis=1)
        tcga["Pericyte_Strict"] = pd.concat([zscore(tcga[g]) for g in ["RGS5", "PDGFRB", "ABCC9", "KCNJ8", "CSPG4"] if g in tcga.columns], axis=1).mean(axis=1)

    # Check 5-driver mutations
    mc3_need = [c for c in ["Mut_KRAS", "Mut_STK11", "Mut_KEAP1", "Mut_EGFR"] if c not in tcga.columns]
    if mc3_need:
        # Check patch5b cache if saved
        for f in P5_DIR.glob("*.parquet"):
            print("P5 parquet:", f.name)
    # Load ESTIMATE_Stromal_Share if available
    if "ESTIMATE_Stromal_Share" not in tcga.columns and "ESTIMATE_StromalScore" in tcga.columns:
        s_n = (tcga["ESTIMATE_StromalScore"] - tcga["ESTIMATE_StromalScore"].min()) / (tcga["ESTIMATE_StromalScore"].max() - tcga["ESTIMATE_StromalScore"].min()) + 0.05
        i_n = (tcga["ESTIMATE_ImmuneScore"] - tcga["ESTIMATE_ImmuneScore"].min()) / (tcga["ESTIMATE_ImmuneScore"].max() - tcga["ESTIMATE_ImmuneScore"].min()) + 0.05
        tcga["ESTIMATE_Stromal_Share"] = s_n / (s_n + i_n)

    ex_df, meta_df = fetch_all_836_exons(list(tcga.index))
    peaks = load_eclip_peaks()

    # Overlap every exon (+-1000 bp) with ENCODE QKI eCLIP hg19 peaks
    eclip_rows = []
    for _, r in meta_df.iterrows():
        c, s, e = r["chrom"], int(r["start"]), int(r["end"])
        plist = peaks.get(c, [])
        cells_hit = set()
        min_d = 10**9
        for ps, pe, cell, sig in plist:
            d = 0 if (ps <= e and pe >= s) else min(abs(ps - e), abs(s - pe))
            if d < min_d:
                min_d = d
            if d <= 1000:
                cells_hit.add(cell)
        eclip_rows.append({
            "probe": r["probe"], "gene": r["gene"], "chrom": c, "start": s, "end": e, "strand": r["strand"],
            "QKI_eCLIP_1kb": len(cells_hit) > 0,
            "QKI_eCLIP_Cells": "+".join(sorted(cells_hit)) if cells_hit else "None",
            "QKI_eCLIP_MinDist_bp": min_d if min_d < 10**8 else np.nan,
        })
    em = pd.DataFrame(eclip_rows)

    common = sorted(set(tcga.index) & set(ex_df.index))
    tcga = tcga.loc[common].copy()
    ex_df = ex_df.loc[common]

    # Exact same filtering rule as 02b: >=3 probes/gene present in matrix, SD > 0.25, (>0.5).mean() > 0.2
    psi_df = pd.DataFrame(index=common)
    gene_matrix_cnt = {}
    gene_pass_cnt = {}
    for g, grp in meta_df.groupby("gene"):
        prs = [p for p in grp["probe"] if p in ex_df.columns and ex_df[p].notna().sum() >= 100]
        gene_matrix_cnt[g] = len(prs)
        if len(prs) < 3:
            gene_pass_cnt[g] = 0
            continue
        sub = ex_df[prs]
        gene_med = sub.median(axis=1)
        passed = 0
        for p in prs:
            if sub[p].std() > 0.25 and (sub[p] > 0.5).mean() > 0.2:
                psi_df[p] = sub[p] - gene_med
                passed += 1
        gene_pass_cnt[g] = passed

    print(f"FULL 30-gene variable exons passing filter: {psi_df.shape[1]} exons across {meta_df[meta_df['probe'].isin(psi_df.columns)]['gene'].nunique()}/30 genes!", flush=True)

    # Save FULL psi_df for downstream GSE81089 / reuse
    psi_df.to_parquet(MAP_DIR / "tcga_luad_full30_psi_proxy.parquet")

    # Blind scan against Bulk QKI_minus_RBM47, QKI, RBM47 (PanAbs + TP53 + Stage_High)
    cov_base = ["PanCan_ABSOLUTE_Purity", "Mut_TP53", "Stage_High"]
    scan_rows = []
    for pr in psi_df.columns:
        tmp = tcga[["QKI", "RBM47", "QKI_minus_RBM47"] + cov_base].copy()
        tmp["PSI"] = psi_df[pr].values
        ma = fit_std_ols(tmp, "PSI", "QKI_minus_RBM47", cov_base)
        mq = fit_std_ols(tmp, "PSI", "QKI", cov_base)
        mr = fit_std_ols(tmp, "PSI", "RBM47", cov_base)
        scan_rows.append({
            "probe": pr, "n": ma["n"],
            "Axis_beta": ma["beta"], "Axis_P": ma["p"],
            "QKI_beta": mq["beta"], "QKI_P": mq["p"],
            "RBM47_beta": mr["beta"], "RBM47_P": mr["p"],
        })
    scan = pd.DataFrame(scan_rows).merge(em, on="probe", how="left")
    scan["Axis_FDR_Full"] = multipletests(scan["Axis_P"].fillna(1.0), method="fdr_bh")[1]
    scan["QKI_FDR_Full"] = multipletests(scan["QKI_P"].fillna(1.0), method="fdr_bh")[1]
    scan["RBM47_FDR_Full"] = multipletests(scan["RBM47_P"].fillna(1.0), method="fdr_bh")[1]
    scan = scan.sort_values("Axis_P").reset_index(drop=True)
    scan.to_csv(P4 / "phase4_T1_full30_exon_scan.csv", index=False)

    # Compare against Historical 12g!
    hist_scan = pd.read_csv(RES_DIR / "verify1b_tcga_regulon_exon_scan_eclip.csv")
    hist_best = hist_scan[(hist_scan["Axis_FDR"] < 0.01) & (hist_scan["Axis_beta"].abs() >= 0.15)].drop_duplicates("gene", keep="first")
    hist_genes = set(hist_best["gene"])
    hist_probes = set(hist_best["probe"])

    # Full rebuilt selection (exact same threshold: Axis_FDR_Full < 0.01 & |Axis_beta| >= 0.15, 1 top probe/gene)
    rebuilt_best = scan[(scan["Axis_FDR_Full"] < 0.01) & (scan["Axis_beta"].abs() >= 0.15)].drop_duplicates("gene", keep="first").copy()
    rebuilt_best.to_csv(P4 / "phase4_T1_rebuilt_selected_exons.csv", index=False)
    print(f"\n=== REBUILT SELECTED PANEL: {len(rebuilt_best)} genes (vs Historical {len(hist_best)} genes) ===")
    print(rebuilt_best[["gene", "chrom", "probe", "Axis_beta", "Axis_P", "Axis_FDR_Full", "QKI_beta", "QKI_eCLIP_1kb", "QKI_eCLIP_MinDist_bp"]].to_string(index=False))

    # Build 30-gene Fate Table
    fate_rows = []
    for g in REGULON_30:
        fm_sub = meta_df[meta_df["gene"] == g]
        ch = fm_sub["chrom"].iloc[0] if len(fm_sub) else "NA"
        n_full = len(fm_sub)
        n_mat = gene_matrix_cnt.get(g, 0)
        n_pass = gene_pass_cnt.get(g, 0)
        g_scan = scan[scan["gene"] == g]
        sel_sub = rebuilt_best[rebuilt_best["gene"] == g]
        in_h = g in hist_genes
        if len(sel_sub):
            top = sel_sub.iloc[0]
            sel_flag, excl = "Y", "Selected"
        elif len(g_scan):
            top = g_scan.iloc[0]
            sel_flag = "N"
            excl = f"FDR>0.01 ({top['Axis_FDR_Full']:.3g})" if top["Axis_FDR_Full"] >= 0.01 else f"|beta|<0.15 ({top['Axis_beta']:+.3f})"
        else:
            top = None
            sel_flag = "N"
            excl = "lt3_probes_or_low_var"
        fate_rows.append({
            "Gene": g, "Chr": ch,
            "Probes_in_FullMap": n_full,
            "Probes_in_TCGA_ExonMatrix": n_mat,
            "Probes_Passing_Filter": n_pass,
            "Top_Probe": top["probe"] if top is not None else "NA",
            "Axis_beta": round(float(top["Axis_beta"]), 4) if top is not None else np.nan,
            "Axis_P": float(top["Axis_P"]) if top is not None else np.nan,
            "Axis_FDR_Full": float(top["Axis_FDR_Full"]) if top is not None else np.nan,
            "TCGA_QKI_beta": round(float(top["QKI_beta"]), 4) if top is not None else np.nan,
            "eCLIP_Dist_bp": float(top["QKI_eCLIP_MinDist_bp"]) if (top is not None and pd.notna(top["QKI_eCLIP_MinDist_bp"])) else np.nan,
            "Selected_Rebuilt": sel_flag,
            "In_Hist12g": "Y" if in_h else "N",
            "Exclusion_Reason": excl,
        })
    fate_df = pd.DataFrame(fate_rows)
    fate_df.to_csv(P4 / "phase4_T1_30gene_fate_table.csv", index=False)

    # Full-universe ENCODE QKI eCLIP +-1kb 2x2 enrichment
    sig_ex = scan["Axis_FDR_Full"] < 1e-4
    a = int((sig_ex & scan["QKI_eCLIP_1kb"]).sum())
    b = int((sig_ex & ~scan["QKI_eCLIP_1kb"]).sum())
    c = int((~sig_ex & scan["QKI_eCLIP_1kb"]).sum())
    d = int((~sig_ex & ~scan["QKI_eCLIP_1kb"]).sum())
    or_ec, p_ec = stats.fisher_exact([[a, b], [c, d]])
    # Also test at Axis_FDR_Full < 0.01
    sig01 = scan["Axis_FDR_Full"] < 0.01
    a1, b1 = int((sig01 & scan["QKI_eCLIP_1kb"]).sum()), int((sig01 & ~scan["QKI_eCLIP_1kb"]).sum())
    c1, d1 = int((~sig01 & scan["QKI_eCLIP_1kb"]).sum()), int((~sig01 & ~scan["QKI_eCLIP_1kb"]).sum())
    or_01, p_01 = stats.fisher_exact([[a1, b1], [c1, d1]])
    print(f"\n=== FULL-UNIVERSE eCLIP +-1kb ENRICHMENT ({len(scan)} variable exons) ===")
    print(f"  Axis_FDR < 1e-4: [[{a}, {b}], [{c}, {d}]] -> {a}/{a+b} ({100*a/max(a+b,1):.1f}%) vs {c}/{c+d} ({100*c/max(c+d,1):.1f}%), OR={or_ec:.3f}, P={p_ec:.4e}")
    print(f"  Axis_FDR < 0.01: [[{a1}, {b1}], [{c1}, {d1}]] -> {a1}/{a1+b1} ({100*a1/max(a1+b1,1):.1f}%) vs {c1}/{c1+d1} ({100*c1/max(c1+d1,1):.1f}%), OR={or_01:.3f}, P={p_01:.4e}")

    # Full ENCODE HepG2 QKI shRNA KD validation on ALL rebuilt selected genes!
    print("\nRunning ENCODE HepG2 QKI shRNA KD validation on rebuilt selected panel...", flush=True)
    kd_df = run_hepg2_kd(rebuilt_best, meta_df)
    kd_df.to_csv(P4 / "phase4_T1_rebuilt_hepg2_kd.csv", index=False)
    kd_exp = kd_df[(kd_df["HepG2_Mean_TPM"] >= 1.0) & kd_df["Delta_PSI_pp"].notna()].copy()
    rho_q, p_q = stats.spearmanr(kd_exp["TCGA_QKI_beta"], kd_exp["Delta_PSI_pp"]) if len(kd_exp) >= 4 else (np.nan, np.nan)
    rho_a, p_a = stats.spearmanr(kd_exp["TCGA_Axis_beta"], kd_exp["Delta_PSI_pp"]) if len(kd_exp) >= 4 else (np.nan, np.nan)
    conc_n = int(kd_exp["Dir_Concordant_QKI"].sum())
    print(f"  HepG2 expressed (TPM>=1): {len(kd_exp)}/{len(kd_df)} | Dir concordant={conc_n}/{len(kd_exp)}")
    print(f"  Spearman(dPSI, TCGA_QKI_beta):  rho={rho_q:+.4f}, P={p_q:.4e}")
    print(f"  Spearman(dPSI, TCGA_Axis_beta): rho={rho_a:+.4f}, P={p_a:.4e}")
    print(kd_exp[["gene", "QKI_eCLIP_1kb", "QKI_eCLIP_MinDist_bp", "TCGA_QKI_beta", "Delta_PSI_pp", "Rep_ttest_P_df2", "Dir_Concordant_QKI"]].to_string(index=False))

    # Build composite scores on TCGA: Rebuilt_Kg, Rebuilt_NoCD44, eCLIP_Direct_Rebuilt, Hist12g, Hist11g_NoCD44
    def build_comp(tbl):
        parts = [(1.0 if r["Axis_beta"] > 0 else -1.0) * zscore(psi_df[r["probe"]]) for _, r in tbl.iterrows() if r["probe"] in psi_df.columns]
        return pd.concat(parts, axis=1).mean(axis=1)

    tcga["Rebuilt_Kg"] = build_comp(rebuilt_best)
    tcga["Rebuilt_NoCD44"] = build_comp(rebuilt_best[rebuilt_best["gene"] != "CD44"])
    ec_sub = rebuilt_best[rebuilt_best["QKI_eCLIP_MinDist_bp"] <= 10]
    tcga["eCLIP_Direct_Rebuilt"] = build_comp(ec_sub) if len(ec_sub) >= 3 else np.nan
    tcga["Hist12g"] = build_comp(hist_best)
    tcga["Hist11g_NoCD44"] = build_comp(hist_best[hist_best["gene"] != "CD44"])
    # Correlation between Rebuilt_Kg and Hist12g
    r_rh, _ = stats.spearmanr(tcga["Rebuilt_Kg"].dropna(), tcga["Hist12g"].dropna())
    print(f"\nSpearman(Rebuilt_{len(rebuilt_best)}g, Hist12g) in TCGA = {r_rh:.4f}")
    print(f"eCLIP-direct (<=10 bp) in rebuilt panel ({len(ec_sub)}): {ec_sub['gene'].tolist()}")
    print(f"eCLIP-1kb (<=1000 bp) in rebuilt panel ({int(rebuilt_best['QKI_eCLIP_1kb'].sum())}): {rebuilt_best[rebuilt_best['QKI_eCLIP_1kb']]['gene'].tolist()}")

    # TCGA M1, M2, M3, M4 (n=187) side-by-side comparison
    cov_m1 = ["PanCan_ABSOLUTE_Purity", "Mut_TP53", "Stage_High"]
    cov_m2 = cov_m1 + (["Stromal_Share_in_TME"] if "Stromal_Share_in_TME" in tcga.columns else [])
    cov_m3 = cov_m1 + (["ESTIMATE_Stromal_Share"] if "ESTIMATE_Stromal_Share" in tcga.columns else [])
    cov_m4 = cov_m1 + ([c for c in ["Stromal_Share_in_TME", "ESTIMATE_Stromal_Share", "Hist_Solid", "Hist_Acinar", "Hist_Papillary", "Hist_Micropapillary"] if c in tcga.columns])

    models = [("M1_Base", cov_m1)]
    if len(cov_m2) > len(cov_m1): models.append(("M2_NNLS_StrShare", cov_m2))
    if len(cov_m3) > len(cov_m1): models.append(("M3_EST_StrShare", cov_m3))
    if len(cov_m4) > len(cov_m1) + 2: models.append(("M4_Hist_n187", cov_m4))

    outcomes = [o for o in ["DDR1", "Pericyte_Strict", "Pericyte_NoNOTCH3", "PDGFRB", "MMP11_CAF", "C1Q_Perivasc_TAM", "CD8_T", "TLS_Bcell"] if o in tcga.columns]
    comp_rows = []
    for mn, cv in models:
        for pred in ["Rebuilt_Kg", "Rebuilt_NoCD44", "Hist12g", "Hist11g_NoCD44"]:
            for out in outcomes:
                res = fit_std_ols(tcga, out, pred, cv)
                comp_rows.append({"Model": mn, "Predictor": pred, "Panel_K": len(rebuilt_best) if "Rebuilt_Kg" in pred else (len(rebuilt_best)-("CD44" in rebuilt_best["gene"].values) if "Rebuilt_No" in pred else (12 if "Hist12" in pred else 11)), "Outcome": out, **res})
    tcga_cmp = pd.DataFrame(comp_rows)
    tcga_cmp.to_csv(P4 / "phase4_T1_tcga_rebuilt_vs_hist_models.csv", index=False)

    # Save summary JSON for decision report
    summary = {
        "full_map_probes": int(len(meta_df)),
        "full_map_genes": int(meta_df["gene"].nunique()),
        "variable_exons_full": int(len(scan)),
        "variable_genes_full": int(scan["gene"].nunique()),
        "variable_exons_hist": int(len(hist_scan)),
        "rebuilt_K": int(len(rebuilt_best)),
        "rebuilt_genes": rebuilt_best["gene"].tolist(),
        "hist_genes": sorted(hist_genes),
        "overlap_genes": sorted(set(rebuilt_best["gene"]) & hist_genes),
        "newly_added_genes": sorted(set(rebuilt_best["gene"]) - hist_genes),
        "dropped_from_hist": sorted(hist_genes - set(rebuilt_best["gene"])),
        "eclip_1kb_fdr1e4_2x2": [[a, b], [c, d]],
        "eclip_1kb_fdr1e4_OR": float(or_ec),
        "eclip_1kb_fdr1e4_P": float(p_ec),
        "eclip_1kb_fdr001_2x2": [[a1, b1], [c1, d1]],
        "eclip_1kb_fdr001_OR": float(or_01),
        "eclip_1kb_fdr001_P": float(p_01),
        "eclip_direct_10bp_rebuilt": ec_sub["gene"].tolist(),
        "hepg2_kd_expressed_n": int(len(kd_exp)),
        "hepg2_kd_concordant_n": conc_n,
        "hepg2_kd_rho_QKI": float(rho_q) if pd.notna(rho_q) else None,
        "hepg2_kd_P_QKI": float(p_q) if pd.notna(p_q) else None,
        "hepg2_kd_rho_Axis": float(rho_a) if pd.notna(rho_a) else None,
        "hepg2_kd_P_Axis": float(p_a) if pd.notna(p_a) else None,
        "spearman_rebuilt_vs_hist12g_tcga": float(r_rh),
    }
    (P4 / "phase4_T1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== TCGA M1_Base quick comparison (Rebuilt_Kg vs Hist12g) ===")
    m1 = tcga_cmp[(tcga_cmp["Model"] == "M1_Base") & (tcga_cmp["Predictor"].isin(["Rebuilt_Kg", "Hist12g"]))]
    print(m1.pivot(index="Outcome", columns="Predictor", values=["beta", "delta_r2", "p"]).to_string())
    print("\n[DONE] Saved Task 1.2 outputs to", P4)


if __name__ == "__main__":
    main()
