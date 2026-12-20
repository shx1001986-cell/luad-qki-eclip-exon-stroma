[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SHX1001986-cell/luad-qki-eclip-exon-stroma/blob/main/notebooks/Colab_Independent_Verification.ipynb) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25457320.svg)](https://doi.org/10.5281/zenodo.25457320)

# QKI eCLIP-proximal exon usage tracks PDGFRB-associated stromal expression in primary lung adenocarcinoma

Reproducibility code, de-identified verification input matrices, source data workbooks, and provenance manifests accompanying the manuscript.

## Authors & Affiliations

- **Hongxin Su**† (ORCID: [0000-0002-2739-2521](https://orcid.org/0000-0002-2739-2521), `suhx2024@lzu.edu.cn`) — ¹ Department of Radiation Oncology, The First Hospital of Lanzhou University, Lanzhou 730000, Gansu, China; ² The First Clinical Medical College of Lanzhou University, Lanzhou 730000, Gansu, China
- **Fei Su**† (ORCID: [0000-0002-5498-6130](https://orcid.org/0000-0002-5498-6130), `sufei19881216@163.com`) — ³ Department of Oncology, The First Hospital of Lanzhou University, Lanzhou 730000, Gansu, China
- **Ziying Dai** (`daizy16@lzu.edu.cn`) — ¹ Department of Radiation Oncology, The First Hospital of Lanzhou University, Lanzhou 730000, Gansu, China; ² The First Clinical Medical College of Lanzhou University, Lanzhou 730000, Gansu, China
- **Quanlin Guan**\* (ORCID: [0000-0003-0409-6823](https://orcid.org/0000-0003-0409-6823), `guanql@lzu.edu.cn`) — ⁴ Department of Surgical Oncology, The First Hospital of Lanzhou University, Lanzhou 730000, Gansu, China; ² The First Clinical Medical College of Lanzhou University, Lanzhou 730000, Gansu, China

† Co-first authors. \* Corresponding author.

## Funding

- Gansu Provincial Science Fund for Distinguished Young Scholars (**Grant No. 26JRRA027**)
- Natural Science Foundation of Gansu Province (**Grant No. 26JRRA1459**)

## Repository Structure

```text
luad-qki-eclip-exon-stroma/
├── .gitattributes
├── .gitignore
├── .zenodo.json
├── CITATION.cff
├── LICENSE
├── README.md
├── SHA256SUMS.txt
├── requirements_colab.txt
├── environment_lock_local.txt
├── data/
│   ├── DATA_PROVENANCE_MANIFEST.csv        # Public accessions, URLs, access terms, raw SHA-256
│   ├── Table1_Cohort_Overview_and_Provenance.csv  # Strict 16 x 10 cohort overview table
│   ├── frozen_manuscript_numbers.json      # Step 6 final sealed RFC 8259 reference values
│   ├── source_data/
│   │   ├── Source_Data_Fig1_to_Fig5.xlsx
│   │   ├── Source_Data_SuppFigS1_to_S5.xlsx
│   │   ├── v2_cptac_proteome_9053_full.csv.gz
│   │   └── v2_depmap_crispr_genomewide_NSCLC95_LUAD51.csv.gz
│   └── verification_inputs/                # De-identified derived feature matrices (< 0.3 MB total)
│       ├── gse81089_m0_m3_model_matrix.csv.gz
│       ├── tcga_luad_486_model_matrix.csv.gz
│       ├── luca_fullcell_donor_matrix.csv
│       ├── visium_6nn_summary_and_patient_slopes.csv
│       ├── icb_4geo_89_oof_features.csv
│       └── su2c_mark_clean_nonotch3_audit.csv
├── notebooks/
│   └── Colab_Independent_Verification.ipynb
└── scripts/
    ├── 01_verify_sha256_manifest.py        # SHA-256 integrity audit
    ├── 02_verify_all_headline_results.py   # Independent recomputation of all 8 headline checks
    └── pipeline_reference/                 # Sanitized upstream analysis & figure scripts
```

## Quick Verification

### Option A: One-Click Google Colab

Click the **Open In Colab** badge at the top of this README and run all 4 cells. At completion, download `colab_verification_receipt.json` from the left Files pane.

### Option B: Local Verification (Linux / macOS / Windows)

```bash
git clone https://github.com/SHX1001986-cell/luad-qki-eclip-exon-stroma.git
cd luad-qki-eclip-exon-stroma
pip install -r requirements_colab.txt

# 1. Verify file integrity against SHA256SUMS.txt
python scripts/01_verify_sha256_manifest.py

# 2. Independently recompute all 8 headline quantitative checks
python scripts/02_verify_all_headline_results.py --out verification_receipt.json
```

### Summary of the 8 Independent Checks

1. **Check 1:** 30-gene universe, eCLIP 1 kb Fisher `OR = 6.788 (P = 3.045e-6)`, and HepG2 `QKI` shRNA KD Spearman (`n = 28` expressed & `n = 19` variable, `rho = -0.8404`).
2. **Check 2:** `GSE81089` (`n = 108`) OLS recomputation `M0 -> M1 -> M2 -> M3_EMT`, exact 96 bp `ADD3`, true 6-host mean & 6 separate host genes, HC3 robust SE/P/q8, `Rebuilt_eCLIP6g` stacked over `Rebuilt_30g`, LOEO `-MARK3`, and `TCGA-LUAD` (`n = 486`) `M3_EMT + NNLS_StromalShare`.
3. **Check 3:** `LuCA` 100% full-cell donor models (`n = 53 / 51 / 48`, `0` Kim overlap) and strict LUAD sensitivity (`n = 42`).
4. **Check 4:** Primary Visium 6-NN summaries (`9` core + `4` eliminated), single-level `Drop-P10`, and unrescaled `Fig 3B` paired diffs (`+0.0142` / `+0.0101`).
5. **Check 5:** `LogisticRegression(C=1, solver="lbfgs")` LOCO refit for 4-GEO (`28/89`) and 3-GEO (`19/65`), reproducing 89/89 state assignment, `OR = 5.71`, AUCs `0.773 / 0.762 / 0.749 / 0.402` (`M1 CD8` / `M3 3-State` / `Apriori HotIndex` / `M0 1D Splice`; `M2 CD8+Splice = 0.777`), and paired DeLong `P`.
6. **Check 6:** `SU2C-MARK` unified `CleanNoNOTCH3` dual thresholds (`0.2546` & `0.4176`), `n = 35` `TMB + PD-L1` complete-case overlap, and covariance-joint PH `P`.
7. **Check 7:** `DepMap 24Q2` CRISPR genome-wide BH-FDR (`18,443` rows / `17,931` finite tests), confirming `ITGAV` as the sole `LUAD (n = 51)` hit (`FDR = 0.0330`) and `DTL`/`MTOR` pan-essential exclusion.
8. **Check 8:** `CPTAC-3` proteome (`9,053` modeled, `596` `FDR < 0.05`, `MCAM P = 0.00667` nominal tier) and strict `16 × 10` `Table 1` CSV check.

## Citation & Verified Cloud Archive

If you use this code or derived verification tables, please cite the permanent Zenodo `v1.0.0` release:

- **Permanent archive (Zenodo v1.0.0):** https://doi.org/10.5281/zenodo.25457320 (`DOI: 10.5281/zenodo.25457320`)
- **Citation metadata:** See [CITATION.cff](CITATION.cff) and [.zenodo.json](.zenodo.json).
- **Verified Google Colab run (`colab_verification_receipt.json`):** All 47 archived release files passed cross-platform SHA-256 verification and all 8 headline analytical checks (145 individual metric assertions, tolerance `1e-4`) were independently reproduced in a clean Linux Google Colab environment (`Linux-6.6.159+-x86_64-with-glibc2.39`, `Python 3.13.18`; verified December 20, 2026) via `notebooks/Colab_Independent_Verification.ipynb`. The archived receipt file (`colab_verification_receipt.json`, SHA-256 `4014004a2d9ecd32...`) accompanies the manuscript submission package.

## License & Data Governance

- Code and derived verification tables in this release are distributed under the [MIT License](LICENSE).
- No raw sequencing reads, protected patient identifiers, or controlled-access files are redistributed. Full public accessions, URLs, access terms, and SHA-256 digests of raw inputs are recorded in `data/DATA_PROVENANCE_MANIFEST.csv`.
- **Line endings:** `.gitattributes` enforces LF (`\n`) for all text files to preserve byte-identical `SHA256SUMS.txt` verification across operating systems.
