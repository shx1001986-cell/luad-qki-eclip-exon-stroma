#!/usr/bin/env python3
"""
Step 6 Fix 5:
  1. step6_realized_genesets_and_formulas.csv — exact gene sets executed in TCGA, GSE81089,
     CPTAC-3, OncoSG, Visium, and ICB/SU2C-MARK scripts, with real presence/absence audits
     (incl. MZB1 absent in TCGA HiSeqV2!) and exact custom M3_Ratio 18-gene formula (+0.05 offset,
     PDGFRB overlap warning, explicitly NOT official ESTIMATE).
  2. step6_hepg2_kd_with_4reps.csv — merges 4 individual ENCODE HepG2 replicate PSI columns
     (PSI_CTRL_rep1, PSI_CTRL_rep2, PSI_KD_rep1, PSI_KD_rep2) onto phase4_T1_rebuilt_hepg2_kd.csv.
  3. step6_fig3d_luca48_donor_scatter.csv — n=48 (actual_mac >= 10) zero-overlap LuCA donor scatter
     from phase4_T2_luca_donor_rebuilt_table.csv (kim_macrophage_count == 0 asserted).
  4. Quick audit of exact coordinate differences between Phase 4 and Step 6 3-key tie-break.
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
import json
import gzip
from pathlib import Path
import numpy as np
import pandas as pd

PROJ_G = _REL_ROOT
P4_DIR = PROJ_G / r"planA_phase2_audit\final_freeze\phase4_upstream_rebuild"
S6_DIR = PROJ_G / r"planA_phase2_audit\final_freeze\step6_final_seal"
RES_DIR = PROJ_G / r"planA_phase2_audit\results"
E_ARCH = _REL_RAW / "archive_primary"
E_EXT = _REL_RAW / "ext_cohorts"
ENC_DIR = E_EXT / "encode_qki_rbm47"


def main():
    # ------------------------------------------------------------------
    # 1. Realized gene sets & gene presence audit
    # ------------------------------------------------------------------
    tcga_raw = E_ARCH / r"sc_visium_tcga\gse131907_tcga_luad_raw"
    hiseq_genes = set(pd.read_csv(tcga_raw / "TCGA_LUAD_HiSeqV2.gz", sep="\t", usecols=[0]).iloc[:, 0].astype(str))
    # GSE81089 gene symbols from G026 GTF
    g89_genes = set()
    with gzip.open(E_EXT / r"recount3_gse81089\human.gene_sums.G026.gtf.gz", "rt") as f:
        import re
        for line in f:
            if line.startswith("#"):
                continue
            m = re.search(r'gene_name "([^"]+)"', line)
            if m:
                g89_genes.add(m.group(1))
    # CPTAC-3 protein matrix genes
    cptac_prot_p = RES_DIR / "verify2_cptac_proteome_full_matrix.parquet"
    if not cptac_prot_p.exists():
        # Fallback to v2_cptac_proteome_9053_full.csv.gz
        v2_cp = PROJ_G / r"planA_phase2_audit\final_freeze\final_v2_freeze\v2_cptac_proteome_9053_full.csv.gz"
        if v2_cp.exists():
            cdf = pd.read_csv(v2_cp, usecols=[0])
            cptac_genes = set(cdf.iloc[:, 0].astype(str))
        else:
            cptac_genes = set()
    else:
        cptac_genes = set(pd.read_parquet(cptac_prot_p).index.astype(str))

    # Exact gene lists from v2_task1a_tcga_tables.py, p4_task1c_gse81089_4tier.py, run_phase1_task2_icb_refreeze.py
    modules = [
        ("OUT8_Primary", "Pericyte_Strict", ["RGS5", "PDGFRB", "ABCC9", "KCNJ8", "CSPG4"], "Mean of gene-wise z-scores", "v2_task1a_tcga_tables.py; p4_task1c_gse81089_4tier.py", "Primary TCGA/GSE81089 perivascular mural endpoint"),
        ("OUT8_Primary", "Pericyte_NoNOTCH3", ["PDGFRB", "MCAM", "CSPG4"], "Mean of gene-wise z-scores", "v2_task1a_tcga_tables.py; p4_task1c_gse81089_4tier.py; patch5c", "NOTCH3-free mural signature"),
        ("OUT8_Primary", "PDGFRB", ["PDGFRB"], "Single-gene z-score", "v2_task1a_tcga_tables.py; p4_task1c_gse81089_4tier.py", "Single-gene perivascular receptor anchor"),
        ("OUT8_Primary", "C1Q_Perivasc_TAM", ["C1QA", "C1QB", "C1QC", "CD14", "CD163", "VSIG4", "MRC1", "CSF1R"], "Mean of gene-wise z-scores", "v2_task1a_tcga_tables.py; p4_task1c_gse81089_4tier.py", "8-gene C1Q+ perivascular TAM module"),
        ("OUT8_Primary", "MMP11_CAF", ["MMP11", "CTHRC1", "POSTN", "FAP", "COL11A1", "THBS2"], "Mean of gene-wise z-scores", "v2_task1a_tcga_tables.py; p4_task1c_gse81089_4tier.py", "6-gene activated myofibroblastic CAF module"),
        ("OUT8_Primary", "DDR1", ["DDR1"], "Single-gene z-score", "v2_task1a_tcga_tables.py; p4_task1c_gse81089_4tier.py", "Epithelial collagen receptor anchor"),
        ("OUT8_Primary", "CD8_T", ["CD8A", "CD8B", "CD3D", "CD3E", "GZMA", "GZMB", "PRF1", "IFNG"], "Mean of gene-wise z-scores", "v2_task1a_tcga_tables.py; p4_task1c_gse81089_4tier.py", "8-gene CD8/cytotoxic T-cell module"),
        ("OUT8_Primary", "TLS_Bcell", ["CXCL13", "MS4A1", "CD19", "CD79A", "MZB1", "CCL19", "CCL21"], "Mean of gene-wise z-scores", "v2_task1a_tcga_tables.py; p4_task1c_gse81089_4tier.py", "7-gene TLS/B-cell module (6 realized in TCGA; MZB1 absent in TCGA HiSeqV2)"),
        ("OUT11_Extra", "RGS5", ["RGS5"], "Single-gene z-score", "v2_task1a_tcga_tables.py", "Single-gene mural marker"),
        ("OUT11_Extra", "SPP1_TAM", ["SPP1", "CD68", "CD163", "TREM2", "APOE", "MARCO"], "Mean of gene-wise z-scores", "v2_task1a_tcga_tables.py", "6-gene SPP1+ TAM module (Supp Fig S1C)"),
        ("OUT11_Extra", "T_Exhaustion", ["PDCD1", "LAG3", "TIGIT", "HAVCR2", "CXCL13", "TOX", "ENTPD1"], "Mean of gene-wise z-scores", "v2_task1a_tcga_tables.py", "7-gene T-cell exhaustion module (Supp Fig S1C)"),
        ("Covariate", "NonOverlap_EMT_Mes", ["VIM", "ZEB1", "ZEB2", "SNAI1", "SNAI2", "TWIST1", "CDH2"], "z(mean(z(Mes)) - mean(z(Epi)))", "v2_task1a_tcga_tables.py; p4_task1c_gse81089_4tier.py", "7 mesenchymal genes; strictly disjoint from 30 regulon, QKI/RBM47, EpiPurity & OUT8"),
        ("Covariate", "NonOverlap_EMT_Epi", ["CDH1", "OCLN", "CLDN4", "CLDN7", "DSP", "CRB3"], "z(mean(z(Mes)) - mean(z(Epi)))", "v2_task1a_tcga_tables.py; p4_task1c_gse81089_4tier.py", "6 epithelial genes; strictly disjoint from 30 regulon, QKI/RBM47, EpiPurity & OUT8"),
        ("Covariate", "Epi_Purity_GSE81089", ["EPCAM", "KRT7", "KRT8", "KRT18", "KRT19"], "Mean of gene-wise z-scores", "p4_task1c_gse81089_4tier.py", "5-gene non-circular epithelial purity proxy in GSE81089"),
        ("Covariate_M3_Ratio", "Custom18_Stromal_Score", ["FAP", "COL1A1", "COL1A2", "COL3A1", "THY1", "PDGFRA", "PDGFRB", "DCN", "LUM", "VIM", "FN1", "ACTA2", "POSTN", "LOXL1", "MFAP5", "BGN", "SFRP2", "SPARC"], "sp = (s - min)/(max - min) + 0.05; M3_Ratio = sp/(sp+ip)", "v2_task1a_tcga_tables.py L169-173", "CAUTION: custom 18-gene proxy (NOT official ESTIMATE); contains PDGFRB and FN1/VIM; min-max +0.05 offset"),
        ("Covariate_M3_Ratio", "Custom18_Immune_Score", ["PTPRC", "CD3D", "CD3E", "CD2", "CD8A", "CD4", "CD19", "MS4A1", "CD68", "CD14", "TYROBP", "FCER1G", "CSF1R", "HLA-DRA", "LCP1", "ITGB2", "C1QA", "LYZ"], "ip = (i - min)/(max - min) + 0.05; M3_Ratio = sp/(sp+ip)", "v2_task1a_tcga_tables.py L170-173", "CAUTION: custom 18-gene proxy (NOT official ESTIMATE); contains C1QA/CSF1R/CD14/CD8A/CD3D/CD3E/CD19/MS4A1"),
        ("ICB_Proxy_B2", "CD8_Effector_11g", ["CD8A", "CD8B", "CD3D", "CD3E", "GZMA", "GZMB", "PRF1", "IFNG", "CXCL9", "CXCL10", "STAT1"], "z(mean of gene-wise z-scores)", "run_phase1_task2_icb_refreeze.py L162", "11-gene CD8/IFNg effector signature (also cp_CD8 in B2 concordance)"),
        ("ICB_Proxy_B2", "Pericyte_NoNOTCH3_3g", ["PDGFRB", "MCAM", "CSPG4"], "z(mean of gene-wise z-scores)", "run_phase1_task2_icb_refreeze.py L163", "Clean NOTCH3-free mural term in Excluded_NoNOTCH3"),
        ("ICB_Proxy_B2", "Pericyte_Legacy6_6g", ["RGS5", "PDGFRB", "MCAM", "NOTCH3", "CSPG4", "COL4A1"], "z(mean of gene-wise z-scores)", "run_phase1_task2_icb_refreeze.py L164", "Legacy reference ONLY (includes NOTCH3)"),
        ("ICB_Proxy_B2", "MMP11_CAF_5g", ["MMP11", "CTHRC1", "POSTN", "FAP", "COL11A1"], "z(mean of gene-wise z-scores)", "run_phase1_task2_icb_refreeze.py L165", "5-gene CAF term in ICB/B2 proxy (excludes THBS2 vs OUT8)"),
        ("ICB_Proxy_B2", "C1Q_TAM_6g", ["C1QA", "C1QB", "C1QC", "CD14", "CD163", "VSIG4"], "z(mean of gene-wise z-scores)", "run_phase1_task2_icb_refreeze.py L167", "6-gene C1Q TAM term in ICB/B2 proxy (excludes MRC1/CSF1R vs OUT8)"),
        ("ICB_Proxy_B2", "SPP1_TAM_Legacy_5g", ["SPP1", "CD68", "CD163", "TREM2", "APOE"], "z(mean of gene-wise z-scores)", "run_phase1_task2_icb_refreeze.py L166", "Legacy reference ONLY (excludes MARCO vs OUT11)"),
        ("ICB_Proxy_B2", "Desert_RBM47_DDR1", ["RBM47", "DDR1"], "z(mean of z(RBM47), z(DDR1))", "run_phase1_task2_icb_refreeze.py L168", "2-gene epithelial desert proxy"),
        ("ICB_Proxy_B2", "Excluded_NoNOTCH3", ["QKI", "Pericyte_NoNOTCH3_3g", "MMP11_CAF_5g", "C1Q_TAM_6g"], "z(mean of 4 standardized terms)", "run_phase1_task2_icb_refreeze.py L169", "Clean excluded proxy; HotIndex = z(CD8_Effector_11g - 0.5*Desert - 0.5*Excluded)"),
        ("Regulon_eCLIP6g", "Rebuilt_eCLIP6g", ["CTNND1", "SLK", "MYO18A", "MARK3", "ADD3", "FLNB"], "Mean of TCGA-signed exon PSI z-scores", "step6_fix1_fix2_gse81089_tcga.py", "6 direct QKI eCLIP-proximal exons (<=52 bp 0-based / <=53 bp 1-based gap)"),
    ]

    gs_rows = []
    for grp, nm, gl, formula, src, note in modules:
        is_comp = nm == "Excluded_NoNOTCH3"
        if is_comp:
            tcga_pres = tcga_miss = g89_pres = g89_miss = cp_pres = ""
            n_t = n_g = n_def = len(gl)
        else:
            t_in = [g for g in gl if g in hiseq_genes]
            t_out = [g for g in gl if g not in hiseq_genes]
            g_in = [g for g in gl if g in g89_genes]
            g_out = [g for g in gl if g not in g89_genes]
            c_in = [g for g in gl if g in cptac_genes]
            n_def = len(gl)
            n_t, n_g = len(t_in), len(g_in)
            tcga_pres, tcga_miss = f"{len(t_in)}/{n_def}", ",".join(t_out) if t_out else "NONE"
            g89_pres, g89_miss = f"{len(g_in)}/{n_def}", ",".join(g_out) if g_out else "NONE"
            cp_pres = f"{len(c_in)}/{n_def}" if cptac_genes else "NA"
        gs_rows.append({
            "Group": grp, "Module_Name": nm, "N_Defined": n_def,
            "Genes_Defined": ",".join(gl),
            "TCGA_HiSeqV2_Present": tcga_pres, "TCGA_HiSeqV2_Absent": tcga_miss,
            "GSE81089_G026_Present": g89_pres, "GSE81089_G026_Absent": g89_miss,
            "CPTAC3_Modeled9053_Present": cp_pres,
            "Formula": formula, "Script_Source": src, "Notes_and_Warnings": note,
        })

    gs_df = pd.DataFrame(gs_rows)
    # Hard assertions
    tls_row = gs_df[gs_df["Module_Name"] == "TLS_Bcell"].iloc[0]
    assert tls_row["TCGA_HiSeqV2_Absent"] == "MZB1", f"Expected MZB1 absent in TCGA, got {tls_row['TCGA_HiSeqV2_Absent']}"
    assert gs_df[gs_df["Module_Name"] == "MMP11_CAF"].iloc[0]["TCGA_HiSeqV2_Present"] == "6/6"
    assert gs_df[gs_df["Module_Name"] == "C1Q_Perivasc_TAM"].iloc[0]["TCGA_HiSeqV2_Present"] == "8/8"
    assert gs_df[gs_df["Module_Name"] == "CD8_T"].iloc[0]["TCGA_HiSeqV2_Present"] == "8/8"
    gs_df.to_csv(S6_DIR / "step6_realized_genesets_and_formulas.csv", index=False)
    print(f"[ASSERT OK] Saved step6_realized_genesets_and_formulas.csv ({len(gs_df)} rows); TCGA TLS_Bcell absent={tls_row['TCGA_HiSeqV2_Absent']}")

    # ------------------------------------------------------------------
    # 2. HepG2 KD with 4 individual replicate PSI columns
    # ------------------------------------------------------------------
    def load_tsv(fn):
        df = pd.read_csv(ENC_DIR / fn, sep="\t", usecols=["transcript_id", "TPM"])
        df["enst"] = df["transcript_id"].astype(str).str.split(".").str[0]
        return df.groupby("enst")["TPM"].sum()

    ctrl1 = load_tsv("QKI_HepG2_CTRL_rep1_ENCFF831BTU.tsv")
    ctrl2 = load_tsv("QKI_HepG2_CTRL_rep2_ENCFF780VRE.tsv")
    kd1 = load_tsv("QKI_HepG2_KD_rep1_ENCFF439BOJ.tsv")
    kd2 = load_tsv("QKI_HepG2_KD_rep2_ENCFF515HON.tsv")

    tx_cache = P4_DIR / "tcga_full_map" / "grch37_tx_exons_cache.json"
    if not tx_cache.exists():
        # search inside P4_DIR
        hits = list(P4_DIR.rglob("*tx*exon*.json"))
        assert hits, "Cannot find GRCh37 transcript cache!"
        tx_cache = hits[0]
    tx_data = json.loads(tx_cache.read_text(encoding="utf-8"))

    kd_old = pd.read_csv(P4_DIR / "phase4_T1_rebuilt_hepg2_kd.csv")
    rep_cols = []
    for _, r in kd_old.iterrows():
        g = r["gene"]
        # parse probe chrom:s0-e0:strand
        rng_s = r["probe"].split(":")[1]
        s0, e0 = [int(x) for x in rng_s.split("-")]
        js = tx_data.get(g)
        if not js or "Transcript" not in js:
            rep_cols.append({"PSI_CTRL_rep1": np.nan, "PSI_CTRL_rep2": np.nan, "PSI_KD_rep1": np.nan, "PSI_KD_rep2": np.nan})
            continue
        inc_tx, exc_tx = [], []
        for tr in js["Transcript"]:
            tid = tr["id"].split(".")[0]
            exs = tr.get("Exon", [])
            if not exs:
                continue
            if min(ex["start"] for ex in exs) > s0 or max(ex["end"] for ex in exs) < e0:
                continue
            hit = any(max(ex["start"], s0) <= min(ex["end"], e0) and (min(ex["end"], e0) - max(ex["start"], s0) + 1) >= 0.5 * (e0 - s0 + 1) for ex in exs)
            (inc_tx if hit else exc_tx).append(tid)

        def psi_of(ser):
            ti = float(ser.reindex(inc_tx).fillna(0).sum())
            te = float(ser.reindex(exc_tx).fillna(0).sum())
            return round(100.0 * ti / (ti + te), 2) if (ti + te) > 0 else np.nan

        pc1, pc2, pk1, pk2 = psi_of(ctrl1), psi_of(ctrl2), psi_of(kd1), psi_of(kd2)
        # Cross-check means match phase4_T1_rebuilt_hepg2_kd.csv within 0.05 pp
        if pd.notna(r["PSI_CTRL_Mean"]) and np.isfinite(pc1 + pc2):
            assert abs(0.5 * (pc1 + pc2) - float(r["PSI_CTRL_Mean"])) < 0.05, f"CTRL mean mismatch {g}: {0.5*(pc1+pc2)} vs {r['PSI_CTRL_Mean']}"
        if pd.notna(r["PSI_KD_Mean"]) and np.isfinite(pk1 + pk2):
            assert abs(0.5 * (pk1 + pk2) - float(r["PSI_KD_Mean"])) < 0.05, f"KD mean mismatch {g}: {0.5*(pk1+pk2)} vs {r['PSI_KD_Mean']}"
        rep_cols.append({"PSI_CTRL_rep1": pc1, "PSI_CTRL_rep2": pc2, "PSI_KD_rep1": pk1, "PSI_KD_rep2": pk2})

    kd_new = pd.concat([kd_old, pd.DataFrame(rep_cols)], axis=1)
    # Reorder nicely so replicates sit beside means
    base_order = [c for c in kd_old.columns if c not in ("PSI_CTRL_Mean", "PSI_KD_Mean")]
    kd_new = kd_new[base_order[:10] + ["PSI_CTRL_rep1", "PSI_CTRL_rep2", "PSI_CTRL_Mean", "PSI_KD_rep1", "PSI_KD_rep2", "PSI_KD_Mean"] + base_order[10:]]
    kd_new.to_csv(S6_DIR / "step6_hepg2_kd_with_4reps.csv", index=False)
    print(f"[ASSERT OK] Saved step6_hepg2_kd_with_4reps.csv ({len(kd_new)} rows); all means match Phase 4 <0.05 pp!")
    print(kd_new[kd_new["QKI_eCLIP_1kb"]][["gene", "PSI_CTRL_rep1", "PSI_CTRL_rep2", "PSI_CTRL_Mean", "PSI_KD_rep1", "PSI_KD_rep2", "PSI_KD_Mean", "Delta_PSI_pp", "Rep_ttest_P_df2"]].to_string(index=False))

    # ------------------------------------------------------------------
    # 3. Fig 3D n=48 zero-overlap LuCA donor scatter
    # ------------------------------------------------------------------
    luca = pd.read_csv(P4_DIR / "phase4_T2_luca_donor_rebuilt_table.csv")
    zo = luca[~luca["is_kim"]].copy()
    assert len(zo) == 53, f"Expected 53 zero-overlap LuCA donors, got {len(zo)}"
    l48 = zo[zo["actual_mac"] >= 10].copy()
    assert len(l48) == 48, f"Expected 48 TAM>=10 LuCA donors, got {len(l48)}"
    assert int(luca[luca["is_kim"]]["actual_mac"].sum()) == 0, "Kim macrophages leaked!"
    keep_cols = [
        "donor_id", "Dataset", "Disease", "Stage", "Sex", "Smoker_3lvl",
        "actual_cancer", "actual_mac", "Mal_Axis_Full", "Full_Mal_QKI_minus_RBM47_raw",
        "TAM_C1QA", "TAM_TREM2", "TAM_SPP1", "TAM_C1QA_minus_TREM2",
        "Frac_C1QA_pos_TREM2_pos", "Frac_C1QA_pos_TREM2_neg", "Frac_C1QA_neg_TREM2_pos", "Frac_TREM2_pos_SPP1_pos",
    ]
    l48 = l48[keep_cols].sort_values("donor_id").reset_index(drop=True)
    l48.to_csv(S6_DIR / "step6_fig3d_luca48_donor_scatter.csv", index=False)
    print(f"[ASSERT OK] Saved step6_fig3d_luca48_donor_scatter.csv (n={len(l48)}, sum_mac={int(l48['actual_mac'].sum())})")

    # ------------------------------------------------------------------
    # 4. Diff audit: Phase 4 vs Step 6 3-key tie-break coordinates
    # ------------------------------------------------------------------
    c_old = pd.read_csv(P4_DIR / "phase4_T1_rebuilt_exon_coordinates.csv")
    c_new = pd.read_csv(S6_DIR / "step6_gse81089_coords_exact_add3.csv")
    m = c_old.merge(c_new, on=["Panel", "Label"], suffixes=("_p4", "_s6"))
    chg = m[m["G026_Coord38_p4"] != m["G026_Coord38_s6"]]
    print(f"\n=== Coordinate changes from Phase 4 -> Step 6 3-key tie-break ({len(chg)}/{len(m)}) ===")
    if len(chg):
        print(chg[["Panel", "Label", "G026_Coord38_p4", "G026_Len_p4", "Min_Recip_Ov_Pct_p4", "G026_Coord38_s6", "G026_Len_s6", "Min_Recip_Ov_Pct_s6"]].to_string(index=False))
    chg.to_csv(S6_DIR / "step6_coords_changed_vs_phase4.csv", index=False)


if __name__ == "__main__":
    main()
