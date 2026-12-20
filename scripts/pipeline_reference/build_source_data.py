#!/usr/bin/env python3
"""
build_source_data.py — Step 6 Final Surgical Seal Source Data Excel Exporter
Exports TWO publication-formatted Excel workbooks synced 100% to Step 6 sealed truth
(exact 96 bp ADD3 & 9 bp PTK2 in GSE81089, true 6-host & 6-sep controls, HC3/q24/LOEO/LOPO/stacking,
unrescaled Visium 6-NN paired diffs, 4 individual HepG2 KD reps, n=48 LuCA donor scatter,
covariance-weighted Grambsch-Therneau joint PH SU2C-MARK, realized gene sets incl. MZB1 absent in TCGA):
  1. Source_Data_Fig1_to_Fig5.xlsx        (31 tabs)
  2. Source_Data_SuppFigS1_to_S5.xlsx    (21 tabs)
Copies identically (SHA-256 matched) to:
  - planA_phase2_audit/manuscript_figures/output/
  - planA_phase2_audit/final_freeze/final_v2_freeze/
  - manuscript_draft/final_package/source_data/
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
import shutil
import hashlib
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

from plot_style import (
    P1_RES, RES_DIR, FRZ_DIR, P5_DIR, MF_DIR, S1_DIR, FIG_ROOT, LOCKFILE_PATH,
)

P0_DIR = os.path.join(FRZ_DIR, "phase0_chatgpt_audit")
PH1_DIR = os.path.join(FRZ_DIR, "phase1_final_refreeze")
P4_DIR = os.path.join(FRZ_DIR, "phase4_upstream_rebuild")
V2_DIR = os.path.join(FRZ_DIR, "final_v2_freeze")
S6_DIR = os.path.join(FRZ_DIR, "step6_final_seal")
FP_SD = str(_REL_DATA / "source_data")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_formatted_excel(out_path: str, tabs: dict, header_hex: str = "2B5C8F"):
    used = set()
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        hdr_fill = PatternFill(start_color=header_hex, end_color=header_hex, fill_type="solid")
        hdr_font = Font(name="Arial", size=9, bold=True, color="FFFFFF")
        cell_font = Font(name="Arial", size=9, color="22262A")
        for sheet_name, df in tabs.items():
            sname = sheet_name[:31]
            assert len(sname) <= 31 and sname not in used, f"Duplicate/invalid sheet name: {sname}"
            used.add(sname)
            df.to_excel(writer, sheet_name=sname, index=False)
            ws = writer.sheets[sname]
            ws.freeze_panes = "A2"
            for col_i in range(1, ws.max_column + 1):
                c = ws.cell(row=1, column=col_i)
                c.fill = hdr_fill
                c.font = hdr_font
                c.alignment = Alignment(horizontal="center", vertical="center")
                col_letter = get_column_letter(col_i)
                max_len = max([len(str(ws.cell(row=r, column=col_i).value or "")) for r in range(1, min(ws.max_row + 1, 60))])
                ws.column_dimensions[col_letter].width = min(max(max_len + 3, 10), 46)
            for r in range(2, ws.max_row + 1):
                for col_i in range(1, ws.max_column + 1):
                    ws.cell(row=r, column=col_i).font = cell_font
    print(f"[SAVED] {out_path} ({len(tabs)} tabs, {os.path.getsize(out_path) / 1024:.1f} KB)", flush=True)


def build_fig1b_30gene_fate_eclip():
    prov = json.load(open(os.path.join(P4_DIR, "tcga_full_map", "tcga_full_map_provenance.json"), encoding="utf-8"))
    t1s = json.load(open(os.path.join(P4_DIR, "phase4_T1_summary.json"), encoding="utf-8"))
    fate = pd.read_csv(os.path.join(P4_DIR, "phase4_T1_30gene_fate_table.csv"))
    kd = pd.read_csv(os.path.join(S6_DIR, "step6_hepg2_kd_with_4reps.csv"))
    kd_exp = kd[kd["HepG2_Mean_TPM"] >= 1.0].dropna(subset=["Delta_PSI_pp"])
    kd_var = kd_exp[kd_exp["Delta_PSI_pp"] != 0]
    rq_e, pq_e = stats.spearmanr(kd_exp["Delta_PSI_pp"], kd_exp["TCGA_QKI_beta"])
    rq_v, pq_v = stats.spearmanr(kd_var["Delta_PSI_pp"], kd_var["TCGA_QKI_beta"])
    ra_e, pa_e = stats.spearmanr(kd_exp["Delta_PSI_pp"], kd_exp["TCGA_Axis_beta"])
    summary_rows = pd.DataFrame([
        {"Table_Section": "Full_Xena_Map_Provenance", "Metric": "unc_v2_exon_hg19_probe_TCGA_FULL.tsv", "Value": f"rows={prov['total_data_rows']}; chroms={prov['chrom_count']}; malformed={prov['malformed_rows']}; bytes={prov['bytes']}; sha256={prov['sha256']}"},
        {"Table_Section": "eCLIP_2x2_783_VarExons", "Metric": "Axis_FDR < 1e-4", "Value": f"2x2={t1s['eclip_1kb_fdr1e4_2x2']}; OR={t1s['eclip_1kb_fdr1e4_OR']:.4f}; P={t1s['eclip_1kb_fdr1e4_P']:.4e}"},
        {"Table_Section": "eCLIP_2x2_783_VarExons", "Metric": "Axis_FDR < 0.01", "Value": f"2x2={t1s['eclip_1kb_fdr001_2x2']}; OR={t1s['eclip_1kb_fdr001_OR']:.4f}; P={t1s['eclip_1kb_fdr001_P']:.4e}"},
        {"Table_Section": "HepG2_KD_Spearman", "Metric": f"Expressed TPM>=1 (n={len(kd_exp)}) vs TCGA_QKI_beta", "Value": f"rho={rq_e:.4f}; P={pq_e:.4e}"},
        {"Table_Section": "HepG2_KD_Spearman", "Metric": f"Expressed TPM>=1 (n={len(kd_exp)}) vs TCGA_Axis_beta", "Value": f"rho={ra_e:.4f}; P={pa_e:.4e}"},
        {"Table_Section": "HepG2_KD_Spearman", "Metric": f"Variable dPSI!=0 (n={len(kd_var)}) vs TCGA_QKI_beta", "Value": f"rho={rq_v:.4f}; P={pq_v:.4e}"},
    ])
    return pd.concat([summary_rows, fate.assign(Table_Section="30Gene_Fate_Table"), kd.assign(Table_Section="HepG2_KD_30Gene_Detail")], ignore_index=True, sort=False)


def build_s5b_provenance():
    p5f = pd.read_csv(os.path.join(PH1_DIR, "phase1_cohort_provenance_audit.csv"))
    # Ensure GSE131907 cell denominator fix (Codex item 02)
    m_gse = p5f.iloc[:, 0].astype(str).str.contains("GSE131907", na=False)
    assert int(m_gse.sum()) == 1
    p5f.iloc[m_gse.to_numpy(), 3] = (
        "Of 208,506 cells overall, 45,149 primary tLung cells from 11 donors provided the input pool "
        "for the lineage audit and NNLS reference construction, and 11 tLung versus 10 mBrain donors "
        "informed the stromal comparison."
    )
    # Sync updated Phase 4 counts on existing rows
    cols = list(p5f.columns)
    for i, r in p5f.iterrows():
        nm = str(r.iloc[0])
        if "LuCA" in nm:
            p5f.at[i, cols[2]] = "66 primary LUAD donors (>=30 cancer; 36,541 cancer, 29,483 mac, 3,718 fib)"
            p5f.at[i, cols[3]] = "53 zero-overlap (30,467 cancer, 26,407 mac); 51 valid stroma; 48 TAM>=10 (26,381 mac); 42 strict LUAD; kim_mac==0"
        elif "DepMap" in nm:
            p5f.at[i, cols[2]] = "1,150 total DepMap lines; 1,517 expression lines; 18,443 CRISPR cols (17,931 tested finite)"
            p5f.at[i, cols[3]] = "95 NSCLC / 51 LUAD CRISPR overlap; 53 LUAD PRISM; DTL (100%) & MTOR (98.5%) excluded as pan-essential"
        elif "SU2C" in nm:
            p5f.at[i, cols[3]] = "153 matched (132 both BOR/OS, 5 BOR-only, 11 OS-only, 5 neither) -> 137 BOR (103 LUAD) / 143 OS / 142 MV Cox; 67 PD-L1, 67 TMB (35 both); unified CleanNoNOTCH3 (96.1%-97.8% vs Legacy)"
    # Insert independent Swedish GSE81089 row if absent!
    if not p5f.iloc[:, 0].astype(str).str.contains("GSE81089", na=False).any():
        new_row = {c: "" for c in cols}
        new_row[cols[0]] = "GSE81089 (Swedish LUAD)"
        if len(cols) > 1:
            new_row[cols[1]] = "GEO GSE81089 / SRA SRP074349 (recount3 GENCODE v26)"
        if len(cols) > 2:
            new_row[cols[2]] = "199 NSCLC (108 primary LUAD + 19 matched normal; 317 LUAD / 668 total SRR runs)"
        if len(cols) > 3:
            new_row[cols[3]] = "n=108 primary LUAD (30/30 rebuilt + 3 CD44v exons; 30/30 >=50% recip, exact 96 bp ADD3 & 9 bp PTK2; 23/30 dir-match, 19/30 q30<0.05 same-dir; 72 cold in B2 proxy)"
        if len(cols) > 4:
            new_row[cols[4]] = "0% overlap with TCGA or other cohorts (shared public cohort with Wu et al. 2022 STTT; distinct analysis)"
        p5f = pd.concat([p5f.iloc[:1], pd.DataFrame([new_row]), p5f.iloc[1:]], ignore_index=True)
    # Final hard assertions
    assert p5f.iloc[:, 0].astype(str).str.contains("GSE81089", na=False).sum() == 1
    assert "45,149 primary tLung cells" in str(p5f.iloc[p5f.iloc[:, 0].astype(str).str.contains("GSE131907", na=False).to_numpy(), 3].iloc[0])
    assert "pt21" not in p5f.to_string().lower()
    return p5f


def main():
    out_main_xlsx = os.path.join(FIG_ROOT, "output", "Source_Data_Fig1_to_Fig5.xlsx")
    out_supp_xlsx = os.path.join(FIG_ROOT, "output", "Source_Data_SuppFigS1_to_S5.xlsx")
    lock = json.load(open(os.path.join(V2_DIR, "frozen_manuscript_numbers.json"), encoding="utf-8"))

    # Load v2 / Phase 4 / Phase 1 tables (Read-Only)
    umi_main = pd.read_csv(os.path.join(P1_RES, "audit3_gse131907_tlung_lineage_umi_share.csv"))
    umi_p5a = pd.read_csv(os.path.join(P5_DIR, "patch5a_gse131907_pericyte_marker_umi_specificity.csv"))
    p4_kd = pd.read_csv(os.path.join(S6_DIR, "step6_hepg2_kd_with_4reps.csv"))
    p4_pe = pd.read_csv(os.path.join(S6_DIR, "step6_gse81089_per_exon_q30_q33.csv"))
    p4_coords = pd.read_csv(os.path.join(S6_DIR, "step6_gse81089_coords_exact_add3.csv"))
    p4_g89_inc = pd.read_csv(os.path.join(S6_DIR, "step6_gse81089_4tier_exact_add3_true6host.csv"))
    s6_tcga_ctrl = pd.read_csv(os.path.join(S6_DIR, "step6_tcga_host_and_nnls_controls.csv"))
    s6_f2b_sens = pd.read_csv(os.path.join(S6_DIR, "step6_fig2b_sensitivity_hc3_loeo_pairwise.csv"))
    s6_gs = pd.read_csv(os.path.join(S6_DIR, "step6_realized_genesets_and_formulas.csv"))
    s6_luca48 = pd.read_csv(os.path.join(S6_DIR, "step6_fig3d_luca48_donor_scatter.csv"))
    p4_tcga_sup = pd.read_csv(os.path.join(P4_DIR, "phase4_T1_tcga_m3_5drv_emt_supplement.csv"))
    p4_luca_fn = pd.read_csv(os.path.join(P4_DIR, "phase4_T2_luca_fullcell_funnel.csv"))
    p4_luca_s = pd.read_csv(os.path.join(P4_DIR, "phase4_T2_luca_fullcell_sensitivity.csv"))
    p4_su2c = pd.read_csv(os.path.join(S6_DIR, "step6_su2c_unified_clean_joint_ph.csv"))
    p4_su2c_3x3 = pd.read_csv(os.path.join(P4_DIR, "phase4_T3_su2c_3x3_reclass.csv"))
    p4_t4 = pd.read_csv(os.path.join(P4_DIR, "phase4_T4_visium_paired_diff_and_patient_level.csv"))
    s6_f3b_unr = pd.read_csv(os.path.join(S6_DIR, "step6_fig3b_paired_diff_unrescaled.csv"))

    v2_tcga = pd.read_csv(os.path.join(V2_DIR, "v2_tcga_fig1cd_fig2c_s1c_rebuilt.csv"))
    v2_b2 = pd.read_csv(os.path.join(V2_DIR, "v2_crosslayer_concordance_b2.csv"))
    v2_cp = pd.read_csv(os.path.join(V2_DIR, "v2_cptac_proteome_9053_full.csv.gz"))
    v2_dm_gw = pd.read_csv(os.path.join(V2_DIR, "v2_depmap_crispr_genomewide_NSCLC95_LUAD51.csv.gz"))
    v2_dm_aud = pd.read_csv(os.path.join(V2_DIR, "v2_depmap_fig5cd_selective_audit.csv"))

    p5a = pd.read_csv(os.path.join(P5_DIR, "patch5a_pericyte_no_notch3_sensitivity.csv"))
    p5b_int = pd.read_csv(os.path.join(P5_DIR, "patch5b_interaction_models.csv"))
    v1_onco = pd.read_csv(os.path.join(RES_DIR, "verify1_oncosg_eastasian_replication.csv"))
    v1_nnls = pd.read_csv(os.path.join(RES_DIR, "verify1_tcga_nnls_deconvolution.csv"))
    v2_reg = pd.read_csv(os.path.join(RES_DIR, "verify2_cptac_region_sensitivity.csv"))
    v5_186 = pd.read_csv(os.path.join(RES_DIR, "verify5_gse186344_lung_brm_stromal_replacement.csv"))
    v6_prism = pd.read_csv(os.path.join(RES_DIR, "verify6b_prism_LUAD_top15_each.csv"))
    m4_vif = pd.read_csv(os.path.join(MF_DIR, "micro4_cptac_purity_collinearity_sensitivity.csv"))
    ea_clean = pd.read_csv(os.path.join(FIG_ROOT, "fig3b_eastasia_clean_cache.csv"))
    vis6_cache = pd.read_csv(os.path.join(FIG_ROOT, "fig3b_visium_6nn_cache.csv")).set_index("Pericyte_Def")

    ph1_vis = pd.read_csv(os.path.join(PH1_DIR, "phase1_visium_6nn_nested_perm_lopo.csv"))
    ph1_lopo = pd.read_csv(os.path.join(PH1_DIR, "phase1_visium_6nn_lopo_6fold_details.csv"))
    ph1_s2c = pd.read_csv(os.path.join(PH1_DIR, "phase1_s2c_6nn_clean_nonotch3.csv"))
    ph1_icb = pd.read_csv(os.path.join(PH1_DIR, "phase1_icb_4geo_3geo_loco_corrected.csv"))
    ph1_oof = pd.read_csv(os.path.join(PH1_DIR, "phase1_icb_4geo_89samples_oof_predictions.csv"))
    p0_a2 = pd.read_csv(os.path.join(P0_DIR, "phase0_A2_gse179572_identity_audit.csv"))

    s1_f5_u24 = pd.read_csv(os.path.join(S1_DIR, "step1_fig5_unified_24targets_and_adc_crispr.csv"))
    s1_s3a = pd.read_csv(os.path.join(S1_DIR, "step1_s3a_gse131907_donor_level_stroma.csv"))
    s1_s3c = pd.read_csv(os.path.join(S1_DIR, "step1_s3c_gse179572_lmm_clean_nonotch3.csv"))

    # Mandatory Assertions
    fig1c_df = v2_tcga[v2_tcga["Section"] == "Fig1C_M1_Division"].copy()
    cd_chk = fig1c_df[fig1c_df["Predictor"] == "CD44_Exon_v8_10_Loss"].set_index("Outcome")["beta"]
    assert cd_chk["DDR1"] < 0 and cd_chk["PDGFRB"] > 0 and cd_chk["CD8_T"] > 0
    assert int(ph1_oof["Binary_Y"].sum()) == 28 and len(ph1_oof) == 89
    assert (ph1_s2c["Contains_NOTCH3"] == False).all()
    assert (s1_s3c["Contains_NOTCH3"] == False).all()
    assert ((v2_cp["Axis_P"] < 0.05) & (v2_cp["Fig3A_Display_Tier"] == "Reference_NS_P_ge_0.05")).sum() == 0
    mcam_r = v2_cp[v2_cp["Protein"] == "MCAM"].iloc[0]
    assert mcam_r["Fig3A_Display_Tier"] == "Nominal_P_lt_0.05_FDR_ge_0.05"
    assert "PSI_CTRL_rep1" in p4_kd.columns and "PSI_KD_rep2" in p4_kd.columns
    assert "Point_In_CI" not in s6_f3b_unr.columns
    vis_c2 = s6_f3b_unr[(s6_f3b_unr["Platform"] == "Visium_6NN_NestedLMM_SameScale") & (s6_f3b_unr["Test"] == "Core2_minus_Core3Legacy")].iloc[0]
    assert abs(float(vis_c2["Delta_beta_A_minus_B"]) - 0.0142) < 0.001
    assert len(s6_luca48) == 48

    # Fig 2A 33 unique rebuilt + CD44v coordinates (exact 96 bp ADD3 & 9 bp PTK2, q30 & q33!)
    p4_c33 = p4_coords[p4_coords["Panel"].isin(["REBUILT", "CD44V"])].copy()
    p4_pe_r = p4_pe[p4_pe["Panel"].isin(["REBUILT", "CD44V"])][["Label", "Det_Pct_Samples", "Median_Raw_Count", "Raw_rho", "Raw_P", "EpiAdj_beta", "EpiAdj_P", "Dir_Match_TCGA", "BH_q30", "BH_q33"]]
    fig2a_33 = p4_c33.merge(p4_pe_r, on="Label", how="left")
    fig2a_33["NearZero_AbsBeta_lt_0.05"] = fig2a_33["EpiAdj_beta"].abs() < 0.05
    assert len(fig2a_33) == 33
    add3_chk = fig2a_33[fig2a_33["Label"] == "ADD3"].iloc[0]
    assert add3_chk["G026_Len"] == 96 and add3_chk["Min_Recip_Ov_Pct"] == 100.0

    # Fig 3A display subset (all FDR<0.05 + key markers incl. MCAM fixed + ERBB2!)
    key_3a = set(lock["figure2_cross_ancestry_proteome_scRNA"]["fig3a_focused_p_lt_005_genes"]) | {"WNT2", "GJA5", "PDGFRB", "MCAM", "C1QA", "CD14", "GZMK", "FERMT2", "ERBB2", "DDR1", "RGS5", "NOTCH3"}
    fig3a_df = v2_cp[(v2_cp["Axis_FDR"] < 0.05) | (v2_cp["Protein"].isin(key_3a))].copy()
    fig3a_df["Full_9053_Archive_Path"] = "final_v2_freeze/v2_cptac_proteome_9053_full.csv.gz"
    assert ((fig3a_df["Axis_P"] < 0.05) & (fig3a_df["Fig3A_Display_Tier"] == "Reference_NS_P_ge_0.05")).sum() == 0

    # Fig 3B synced 6-NN Visium NB1 + provenance
    fig3b_p5a = p5a[p5a["Pericyte_Def"].isin(["Pericyte_Core3_WithNOTCH3", "Pericyte_NoNOTCH3", "Pericyte_Strict", "Gene_NOTCH3"])].copy()
    fig3b_p5a["Source_Model"] = "patch5a_pericyte_sensitivity"
    nb1_mask = (fig3b_p5a["Cohort"] == "Visium_Combined_8Slides_6Pts") & (fig3b_p5a["Model"] == "Nested_LMM_TumorSpot_NB1")
    for ridx in fig3b_p5a.index[nb1_mask]:
        pdef = fig3b_p5a.loc[ridx, "Pericyte_Def"]
        rc = vis6_cache.loc[pdef]
        fig3b_p5a.loc[ridx, "n"] = int(rc["n"])
        fig3b_p5a.loc[ridx, "beta"] = float(rc["beta"])
        fig3b_p5a.loc[ridx, "ci_lo"] = float(rc["ci_lo"])
        fig3b_p5a.loc[ridx, "ci_hi"] = float(rc["ci_hi"])
        fig3b_p5a.loc[ridx, "p"] = float(rc["p"])
        fig3b_p5a.loc[ridx, "delta_r2"] = np.nan
        fig3b_p5a.loc[ridx, "FDR"] = np.nan
        fig3b_p5a.loc[ridx, "Source_Model"] = "phase1_visium_6nn_cache"
    fig3b_df = pd.concat([
        fig3b_p5a,
        ea_clean.assign(Source_Model="fig3b_eastasia_clean_cache"),
        v2_reg.assign(Source_Model="verify2_cptac_region_sensitivity"),
    ], ignore_index=True, sort=False)

    valid_9 = [
        "Niche_CAF_vs_Pericyte_Strict", "Niche_CAF_vs_Pericyte_NoNOTCH3", "Niche_CAF_vs_C1Q_TAM",
        "Prop2_QKI_vs_NB1_Pericyte_NoNOTCH3", "Prop2_QKI_vs_NB1_Pericyte_Strict", "Prop2_QKI_vs_NB1_C1Q_TAM",
        "Prop1_DDR1_vs_NB1_CD8", "Prop1_Desert_vs_NB1_CD8", "Core_QKI_RBM47_vs_DDR1",
    ]
    elim_tests = ["Prop1_Desert_vs_NB1_Exh", "Prop1_Desert_vs_NB1_TLS", "Prop2_QKI_vs_NB1_CAF", "Niche_Pericyte_NoNOTCH3_vs_C1Q_TAM"]

    # ==========================================================================
    # 1. Source_Data_Fig1_to_Fig5.xlsx (31 tabs)
    # ==========================================================================
    main_tabs = {
        "README": pd.DataFrame([
            {"Tab": "Fig1A", "Description": "GSE131907 tLung (45,149 cells) UMI lineage audit (CD44 77.9% immune, NOTCH3 80.3% epi)"},
            {"Tab": "Fig1B", "Description": "Step 6 FULL 30-gene ENCODE HepG2 QKI shRNA KD with 4 individual replicate PSI cols (n=2/group df=2)"},
            {"Tab": "Fig1B_30Gene_Fate_and_eCLIP", "Description": "Full Xena 208,970-probe provenance, 30-gene fate table, 783-exon eCLIP 2x2 (FDR<1e-4 & <0.01), KD rhos"},
            {"Tab": "Fig1C", "Description": "TCGA-LUAD (n=486) M1 Base: Rebuilt_30g, Rebuilt_eCLIP6g, Hist12g, CD44 v8-10 loss (with 95% CI & dR2)"},
            {"Tab": "Fig1D", "Description": "TCGA-LUAD M1/M2(+NNLS)/M3_Ratio(+custom 18g ratio)/M3_EMT(+QKI+RBM47+NonOverlap_EMT) across 3 panels"},
            {"Tab": "Fig2A", "Description": "Step 6 GSE81089 (n=108) 3-key tie-break: 30 rebuilt + 12 hist + 3 CD44v (exact 96 bp ADD3 & 9 bp PTK2, q30/q33)"},
            {"Tab": "Fig2A_30Exons_Coordinates", "Description": "33 rebuilt+CD44v exons: exact hg19/hg38 coords, strand, recip overlap % (30/30>=50%), q30, q33, Low_Overlap_Flag"},
            {"Tab": "Fig2B", "Description": "Step 6 GSE81089 M0-M3 + TRUE 6-host mean / 6-sep / 30-host ref for Rebuilt_30g, Rebuilt_eCLIP6g, Hist12g"},
            {"Tab": "Fig2B_M0_to_M3_EMT_Incr", "Description": "Complete GSE81089 + TCGA true-6-host / NNLS_StromalShare / 5-driver / NonOverlap_EMT incremental tables"},
            {"Tab": "Fig2B_Sens_HC3_LOEO_Pairwise", "Description": "NEW Step 6: HC3 t-ref, q24, LOEO 6 exons, 108-pt LOPO, direct eCLIP6g stacking on 30g + boot CI, Strict decomp, C(30,6)=593,775 ref"},
            {"Tab": "Fig2C", "Description": "TCGA 5-driver main effects + Axis x TP53/EGFR interactions (Rebuilt_30g, Rebuilt_eCLIP6g, Hist12g)"},
            {"Tab": "Fig2C_All8_and_CPTAC_Int", "Description": "All TCGA 5-driver/interaction rows + CPTAC-3 14 Axis x Driver interaction rows"},
            {"Tab": "Fig2D", "Description": "East-Asian OncoSG (n=169, 55% EGFR) cross-ancestry replication & interactions"},
            {"Tab": "Fig3A", "Description": "CPTAC-3 (n=109, 9,053 modeled excl. QKI/RBM47; MCAM P=0.00667 FIXED from NS -> Nominal)"},
            {"Tab": "Fig3B", "Description": "Cross-4-platform perivascular mural sensitivity (Visium strict 6-NN) & East-Asia CPTAC (n=62)"},
            {"Tab": "Fig3B_SameModel_PairedDiff", "Description": "Step 6 UNRESCALED same-scale paired diff (Visium Core2-Core3Legacy=+0.0142, 7x7 block boot; no Point_In_CI) + 6-pt diffs"},
            {"Tab": "Fig3C", "Description": "Phase 4 FULL-CELL LuCA (69,742 cells; ZO50 n=53, Stroma 51, TAM 48; kim_mac==0; StrictLUAD/LOSO)"},
            {"Tab": "Fig3D", "Description": "Donor-level macrophage co-expression summary + n=48 zero-overlap LuCA donor scatter rows"},
            {"Tab": "Fig4AB_SlideMeta", "Description": "Representative primary LUAD Visium slides (De Zuani P24_T1 & GSE189487 TD1_IAC; strict 6-NN)"},
            {"Tab": "Fig4C", "Description": "Phase 1 strict 6-NN: 9 core spatial associations (Nested LMM, 5,000x Block/Toroidal)"},
            {"Tab": "Fig4D", "Description": "Phase 1 strict 6-NN: 6-patient LOPO stability details for 9 core associations"},
            {"Tab": "Fig4C_4D_6NN_Full", "Description": "All 13 spatial tests (9 core + 4 elim) strict 6-NN"},
            {"Tab": "Fig4D_PatientLevel_DropP10", "Description": "Phase 4 Task 4: Drop-P10 single-level (1|Patient_ID), 6-pt slopes (t/Wilc P), Tor 4,176 vs 221"},
            {"Tab": "Fig5A", "Description": "Phase 1 fixed (28/89 incl. 5 pCR): 4-GEO LOCO Wilson CI, pairwise OR & DeLong AUC"},
            {"Tab": "Fig5A_ICB_89_3GEO_B2", "Description": "89 OOF probs + 3-GEO pure-advanced n=65 + Step 6 B2 concordance (exact 96 bp ADD3)"},
            {"Tab": "Fig5B", "Description": "Track 1: 11 surface ADC/RTK targets (unified 24-target BH-FDR)"},
            {"Tab": "Fig5C", "Description": "Track 2: DepMap 24Q2 NSCLC95/LUAD51 selective audit (DTL 100% & MTOR 98.5% EXCLUDED)"},
            {"Tab": "Fig5D", "Description": "Human primary LUAD bridge for 14 CRISPR hits (unified 24-target BH-FDR)"},
            {"Tab": "Fig5_DepMap_PanEssential", "Description": "DepMap NSCLC95/LUAD51 audit + top 20 genome-wide hits (full 18,443 in .csv.gz)"},
            {"Tab": "Realized_GeneSets_and_Formulas", "Description": "Exact realized gene sets, presence/absence audit (MZB1 absent in TCGA), & custom M3_Ratio +0.05/PDGFRB formula"},
        ]),
        "Fig1A": pd.concat([umi_main[umi_main["Gene"].isin(["QKI", "CD44", "SPP1", "NOTCH3", "DDR1", "PDGFRB", "RGS5", "MMP11"])], umi_p5a[umi_p5a["Scope"] == "tLung_Primary_LUAD"]], ignore_index=True, sort=False),
        "Fig1B": p4_kd,
        "Fig1B_30Gene_Fate_and_eCLIP": build_fig1b_30gene_fate_eclip(),
        "Fig1C": fig1c_df,
        "Fig1D": v2_tcga[v2_tcga["Section"] == "Fig1D_Deconfounding"].copy(),
        "Fig2A": p4_pe,
        "Fig2A_30Exons_Coordinates": fig2a_33,
        "Fig2B": p4_g89_inc[p4_g89_inc["Panel"].isin(["Rebuilt_30g", "Rebuilt_eCLIP6g", "Hist12g"])].copy(),
        "Fig2B_M0_to_M3_EMT_Incr": pd.concat([
            p4_g89_inc.assign(Cohort="GSE81089_n108"),
            s6_tcga_ctrl.assign(Cohort="TCGA_LUAD_n486_Step6Controls"),
            p4_tcga_sup.assign(Cohort="TCGA_LUAD_n486"),
        ], ignore_index=True, sort=False),
        "Fig2B_Sens_HC3_LOEO_Pairwise": s6_f2b_sens,
        "Fig2C": v2_tcga[v2_tcga["Section"].str.startswith("Fig2C_")].copy(),
        "Fig2C_All8_and_CPTAC_Int": pd.concat([v2_tcga[v2_tcga["Section"].str.startswith("Fig2C_")], p5b_int[p5b_int["Cohort"] == "CPTAC3_Proteome"]], ignore_index=True, sort=False),
        "Fig2D": pd.concat([v1_onco[v1_onco["Predictor"] == "QKI_minus_RBM47"], p5a[p5a["Cohort"] == "OncoSG_EastAsian"], p5b_int[p5b_int["Cohort"] == "OncoSG_EastAsian"]], ignore_index=True, sort=False),
        "Fig3A": fig3a_df,
        "Fig3B": fig3b_df,
        "Fig3B_SameModel_PairedDiff": s6_f3b_unr,
        "Fig3C": pd.concat([p4_luca_fn.assign(Section="Funnel"), p4_luca_s[p4_luca_s["Section"].isin(["Regression_Sensitivity", "LeaveOneStudyOut"])]], ignore_index=True, sort=False),
        "Fig3D": pd.concat([
            p4_luca_s[p4_luca_s["Section"].str.startswith("DonorLevel_")].assign(Row_Kind="Summary"),
            s6_luca48.assign(Row_Kind="LuCA_48_Donor_Scatter"),
        ], ignore_index=True, sort=False),
        "Fig4AB_SlideMeta": pd.DataFrame([
            {"Panel": "Fig4A", "Cohort": "DeZuani_2024", "Slide_ID": "P24_T1", "Patient_ID": "P24", "Adjacency": "Strict 6-NN (r=105 um hex)"},
            {"Panel": "Fig4B", "Cohort": "GSE189487_IAC", "Slide_ID": "TD1_IAC", "Patient_ID": "TD1", "Adjacency": "Strict 6-NN (r=105 um hex)"},
        ]),
        "Fig4C": ph1_vis[ph1_vis["Test"].isin(valid_9)].copy(),
        "Fig4D": ph1_lopo[ph1_lopo["Test"].isin(valid_9)].copy(),
        "Fig4C_4D_6NN_Full": ph1_vis.copy(),
        "Fig4D_PatientLevel_DropP10": p4_t4[p4_t4["Section"] == "DropP10_SingleLevel_And_6Pt"].copy(),
        "Fig5A": ph1_icb[ph1_icb["Analysis_Set"] == "4GEO_Corrected_Main (n=89, 28R)"].copy(),
        "Fig5A_ICB_89_3GEO_B2": pd.concat([
            ph1_oof.assign(Table_Section="4GEO_89_OOF"),
            ph1_icb[ph1_icb["Analysis_Set"] == "3GEO_PureAdvanced_DropGSE207422 (n=65, 19R)"].assign(Table_Section="3GEO_PureAdvanced_n65"),
            v2_b2.assign(Table_Section="v2_B2_CrossLayer_Concordance"),
        ], ignore_index=True, sort=False),
        "Fig5B": s1_f5_u24[s1_f5_u24["In_Fig5B_Track1"]].copy(),
        "Fig5C": v2_dm_aud.copy(),
        "Fig5D": s1_f5_u24[s1_f5_u24["In_Fig5D_Track2"]].copy(),
        "Fig5_DepMap_PanEssential": pd.concat([
            v2_dm_aud.assign(Table_Section="Focused_14Hits_plus_6ADC"),
            v2_dm_gw.head(20).assign(Table_Section="Top20_GenomeWide_NSCLC95_Full18443_In_gz"),
        ], ignore_index=True, sort=False),
        "Realized_GeneSets_and_Formulas": s6_gs,
    }
    write_formatted_excel(out_main_xlsx, main_tabs, header_hex="2B5C8F")

    # ==========================================================================
    # 2. Source_Data_SuppFigS1_to_S5.xlsx (21 tabs)
    # ==========================================================================
    s1b_df = v1_nnls[v1_nnls["Outcome"].str.startswith("NNLS_")].copy()
    s1b_df["CD44_v8_10_Loss_Plotted_Beta"] = np.where(s1b_df["Predictor"] == "Exon_v8_10", -s1b_df["beta"], s1b_df["beta"])
    s3a_ge5 = s1_s3a[
        s1_s3a["Row_Type"].str.contains("Sensitivity_Stroma_ge5")
        | ((s1_s3a["Row_Type"] == "Donor_Level") & (s1_s3a["All_Fibro_Lineage"] >= 5))
    ].copy()
    assert len(s3a_ge5) == 22 and not s3a_ge5["Row_Type"].str.contains("All_Donors").any()
    s3c_rawtar = p0_a2[p0_a2["Characteristics"].str.contains("lung adenocarcinoma", case=False, na=False)].copy()
    assert "pt21" not in s3c_rawtar.to_string().lower() and "pt21" not in s1_s3c.to_string().lower()

    supp_tabs = {
        "README": pd.DataFrame([
            {"Tab": "SuppFigS1A", "Description": "GSE131907 tLung 7 pericyte marker UMI lineage specificity"},
            {"Tab": "SuppFigS1B", "Description": "TCGA-LUAD NNLS TME regressions with CD44_v8_10_Loss_Plotted_Beta = -beta"},
            {"Tab": "SuppFigS1C", "Description": "TCGA M1 (n=486) vs M4 (n=187) Rebuilt_30g & Rebuilt_eCLIP6g summary"},
            {"Tab": "SuppFigS1C_n187_M1_M4", "Description": "Matched n=187 parallel M1-M4 across ALL 11 outcomes x 3 panels (132 rows)"},
            {"Tab": "SuppFigS2A", "Description": "Strict 6-NN 4 eliminated spatial endpoints"},
            {"Tab": "SuppFigS2B", "Description": "Strict 6-NN 6-patient LOPO trajectory (P10-driven Pericyte vs C1Q TAM flip)"},
            {"Tab": "SuppFigS2C", "Description": "Strict 6-NN clean NOTCH3-free per-slide Epi-adjusted Spearman"},
            {"Tab": "SuppFigS3A", "Description": "GSE131907 donor-level stroma (11 tLung vs 10 mBrain)"},
            {"Tab": "SuppFigS3A_mBrain_ge5", "Description": "Sensitivity >=5 stromal cells (22 rows; zero All_Donors)"},
            {"Tab": "SuppFigS3B", "Description": "GSE186344 (3 Lung BrM, 18,689 cells) composition counts"},
            {"Tab": "SuppFigS3C", "Description": "GSE179572 (pt15/pt19/pt27, 5,063 spots) clean NOTCH3-free LMM"},
            {"Tab": "SuppFigS3C_RAWtar_Coords", "Description": "GSE179572 LUAD identity & RAW.tar coords audit"},
            {"Tab": "SuppFigS4A", "Description": "SU2C-MARK unified CleanNoNOTCH3 BOR (Ext4GEO 0.4176 & Int153 0.2546 vs Legacy)"},
            {"Tab": "SuppFigS4B", "Description": "SU2C-MARK unified CleanNoNOTCH3 paired DeLong AUC (NSCLC 137 & LUAD 103)"},
            {"Tab": "SuppFigS4C", "Description": "SU2C-MARK unified CleanNoNOTCH3 OS (n=143): medians, HR, MV Cox (142), 24/30/36-mo RMST"},
            {"Tab": "SuppFigS4_SU2C_Unified_Clean", "Description": "Step 6 SU2C table (145 rows; Grambsch-Therneau joint PH, 132/5/11/5 & 67/67/35) + 3x3 reclass matrices"},
            {"Tab": "SuppFigS5A", "Description": "DepMap PRISM 24Q2 drug repurposing screen (LUAD n=53)"},
            {"Tab": "SuppFigS5B", "Description": "Updated cohort provenance incl. independent GSE81089 (317/668 runs) & SU2C 67/67/35"},
            {"Tab": "VIF_CPTAC_Sensitivity", "Description": "CPTAC-3 purity collinearity VIF and single-purity sensitivity"},
            {"Tab": "Realized_GeneSets_and_Formulas", "Description": "Exact realized gene sets, presence/absence audit (MZB1 absent in TCGA), & custom M3_Ratio +0.05/PDGFRB formula"},
        ]),
        "SuppFigS1A": umi_p5a[umi_p5a["Scope"] == "tLung_Primary_LUAD"].copy(),
        "SuppFigS1B": s1b_df,
        "SuppFigS1C": v2_tcga[
            ((v2_tcga["Section"] == "Fig1C_M1_Division") | ((v2_tcga["Section"] == "SuppFigS1C_n187_11Out") & (v2_tcga["Model"] == "M4_Both_5Hist_n187")))
            & v2_tcga["Predictor"].isin(["Rebuilt_30g", "Rebuilt_eCLIP6g"])
        ].copy(),
        "SuppFigS1C_n187_M1_M4": v2_tcga[v2_tcga["Section"] == "SuppFigS1C_n187_11Out"].copy(),
        "SuppFigS2A": ph1_vis[ph1_vis["Test"].isin(elim_tests)].copy(),
        "SuppFigS2B": ph1_lopo[ph1_lopo["Test"] == "Niche_Pericyte_NoNOTCH3_vs_C1Q_TAM"].copy(),
        "SuppFigS2C": ph1_s2c,
        "SuppFigS3A": s1_s3a,
        "SuppFigS3A_mBrain_ge5": s3a_ge5,
        "SuppFigS3B": v5_186,
        "SuppFigS3C": s1_s3c.copy(),
        "SuppFigS3C_RAWtar_Coords": s3c_rawtar,
        "SuppFigS4A": p4_su2c[p4_su2c["Row_Type"].isin(["BOR_Rate_Wilson95", "BOR_Fisher_OR"])].copy(),
        "SuppFigS4B": p4_su2c[p4_su2c["Row_Type"].isin(["BOR_AUC", "BOR_AUC_Diff"])].copy(),
        "SuppFigS4C": p4_su2c[p4_su2c["Row_Type"].str.startswith("OS_")].copy(),
        "SuppFigS4_SU2C_Unified_Clean": pd.concat([
            p4_su2c.assign(Table_Section="Phase4_T3_Unified_BOR_OS"),
            p4_su2c_3x3.assign(Table_Section="3x3_Reclassification_vs_Legacy"),
        ], ignore_index=True, sort=False),
        "SuppFigS5A": v6_prism,
        "SuppFigS5B": build_s5b_provenance(),
        "VIF_CPTAC_Sensitivity": m4_vif,
        "Realized_GeneSets_and_Formulas": s6_gs,
    }
    write_formatted_excel(out_supp_xlsx, supp_tabs, header_hex="8B4570")

    # 3-way exact SHA-256 sync!
    os.makedirs(FP_SD, exist_ok=True)
    for fn, src in [("Source_Data_Fig1_to_Fig5.xlsx", out_main_xlsx), ("Source_Data_SuppFigS1_to_S5.xlsx", out_supp_xlsx)]:
        d_v2 = os.path.join(V2_DIR, fn)
        d_fp = os.path.join(FP_SD, fn)
        shutil.copy2(src, d_v2)
        shutil.copy2(src, d_fp)
        s0, s1, s2 = sha256_file(src), sha256_file(d_v2), sha256_file(d_fp)
        assert s0 == s1 == s2, f"SHA mismatch for {fn}!"
        print(f"[3-WAY SHA MATCH] {fn} -> {s0[:16]}...", flush=True)


if __name__ == "__main__":
    main()
