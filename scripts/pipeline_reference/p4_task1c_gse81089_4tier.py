#!/usr/bin/env python3
"""
Phase 4 Task 1.3: External Swedish GSE81089 (n=108 LUAD) Rebuilt 30g vs Historical 12g
4-Tier Incremental Benchmark + Split QKI/RBM47 + Non-Overlapping EMT + Host-Gene Mean Baseline!

Strict sandbox isolation:
  - Reads local recount3 files READ-ONLY from <raw_dir>/...\recount3_gse81089\
  - Streams ONLY the 18 newly added regulon genes' exon_sums from official recount3 S3 -> phase4_upstream_rebuild/gse81089_full30/
  - Zero edits to E: caches or historical G: files!

Outputs:
  - phase4_T1_rebuilt_exon_coordinates.csv
  - phase4_T1_gse81089_rebuilt_vs_hist_incremental.csv
  - phase4_T1_gse81089_per_exon_replication.csv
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
import re
import json
import gzip
import zlib
import time
import warnings
import requests
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")

R3_DIR = str(_REL_RAW / "recount3_gse81089")
PROJ_G = str(_REL_ROOT)
P4_DIR = os.path.join(PROJ_G, r"planA_phase2_audit\final_freeze\phase4_upstream_rebuild")
G89_DIR = os.path.join(P4_DIR, "gse81089_full30")
RES_DIR = os.path.join(PROJ_G, r"planA_phase2_audit\results")
os.makedirs(G89_DIR, exist_ok=True)

EXON_SUMS_URL = "https://recount-opendata.s3.amazonaws.com/recount3/release/human/data_sources/sra/exon_sums/49/SRP074349/sra.exon_sums.SRP074349.G026.gz"

ALL_30_GENES = [
    "CD44", "FGFR2", "ENAH", "FLNB", "NUMB", "CTNND1", "TJP1", "ADD3", "ITGA6", "MAP3K7",
    "ARHGEF11", "EXOC7", "FN1", "INSR", "KIF13A", "LRRFIP2", "MARK3", "MYO18A", "OSBPL8", "RALGPS2",
    "SCRIB", "SLK", "USO1", "EPB41L2", "PTK2", "TPM1", "CLSTN1", "MACF1", "SORBS1", "NF2",
]
EMT_MES = ["VIM", "ZEB1", "ZEB2", "SNAI1", "SNAI2", "TWIST1", "CDH2"]
EMT_EPI = ["CDH1", "OCLN", "CLDN4", "CLDN7", "DSP", "CRB3"]
EMT_ALL = EMT_MES + EMT_EPI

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
EPI_PUR_GENES = ["EPCAM", "KRT7", "KRT8", "KRT18", "KRT19"]

# HARD DISJOINTNESS ASSERTIONS
assert set(EMT_ALL).isdisjoint(set(ALL_30_GENES)), "EMT overlaps 30 regulon genes!"
assert set(EMT_ALL).isdisjoint(set(OUTCOME_GENES)), "EMT overlaps outcome genes!"
assert set(EMT_ALL).isdisjoint(set(["QKI", "RBM47"] + EPI_PUR_GENES)), "EMT overlaps QKI/RBM47/EpiPurity!"
print("[ASSERT OK] NonOverlap_EMT is strictly disjoint from all 30 regulon, QKI/RBM47, EpiPurity, and outcome genes.", flush=True)


def zscore(s):
    s = pd.to_numeric(s, errors="coerce")
    sd = s.std(ddof=1)
    if pd.isna(sd) or sd == 0:
        return pd.Series(np.nan, index=s.index)
    return (s - s.mean()) / sd


def mscore(expr, genes):
    pres = [g for g in genes if g in expr.index]
    return expr.loc[pres].apply(zscore, axis=1).mean(axis=0)


def lift_hg19_to_hg38(probe, cache):
    if probe in cache:
        v = cache[probe]
        return v[0], int(v[1]), int(v[2]), v[3]
    m = re.match(r"chr([^:]+):(\d+)-(\d+):([+-])", probe)
    chrom, st, en, strand = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
    st_code = 1 if strand == "+" else -1
    url = f"https://rest.ensembl.org/map/human/GRCh37/{chrom}:{st}..{en}:{st_code}/GRCh38?content-type=application/json"
    last_err = None
    for attempt in range(5):
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            maps = r.json().get("mappings", [])
            if not maps:
                return None
            mapped = maps[0]["mapped"]
            res = [f"chr{mapped['seq_region_name']}", int(mapped["start"]), int(mapped["end"]), ("+" if mapped["strand"] == 1 else "-")]
            cache[probe] = res
            return res[0], res[1], res[2], res[3]
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise last_err


def parse_g026_gene_ids(target_genes):
    gene_sym2id = {}
    gene_len = {}
    tset = set(target_genes)
    with gzip.open(os.path.join(R3_DIR, "human.gene_sums.G026.gtf.gz"), "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            attr = parts[8]
            mg = re.search(r'gene_name "([^"]+)"', attr)
            if not mg or mg.group(1) not in tset:
                continue
            gname = mg.group(1)
            mid = re.search(r'gene_id "([^"]+)"', attr)
            if not mid:
                continue
            gid = mid.group(1)
            gene_sym2id[gname] = gid
            gene_len[gid] = max(int(parts[4]) - int(parts[3]) + 1, 1)
    return gene_sym2id, gene_len


def parse_g026_exons_for_genes(reg_gene_ids):
    id_set = set(reg_gene_ids.values())
    id2sym = {v: k for k, v in reg_gene_ids.items()}
    exon_rows = []
    data_row_idx = 0
    with gzip.open(os.path.join(R3_DIR, "human.exon_sums.G026.gtf.gz"), "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 9:
                mid = re.search(r'gene_id "([^"]+)"', parts[8])
                if mid and mid.group(1) in id_set:
                    gid = mid.group(1)
                    exon_rows.append({
                        "gtf_row_idx": data_row_idx, "gene_id": gid, "gene": id2sym[gid],
                        "chr": parts[0], "start": int(parts[3]), "end": int(parts[4]),
                        "len": int(parts[4]) - int(parts[3]) + 1, "strand": parts[6],
                    })
            data_row_idx += 1
    print(f"G026 exon GTF total rows={data_row_idx}; matched {len(exon_rows)} exons for {len(reg_gene_ids)} genes", flush=True)
    return pd.DataFrame(exon_rows)


def stream_missing_exons(target_coord_keys_set):
    cache_p = os.path.join(G89_DIR, "gse81089_new18regulon_exons_raw.parquet")
    if os.path.exists(cache_p):
        print(f"Loaded cached new18 exon slice: {cache_p}", flush=True)
        return pd.read_parquet(cache_p)
    t0 = time.time()
    print(f"Streaming {EXON_SUMS_URL} for {len(target_coord_keys_set)} new18-gene exon keys...", flush=True)
    r = requests.get(EXON_SUMS_URL, stream=True, timeout=60)
    r.raise_for_status()
    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
    buf = b""
    header_cols = None
    kept_rows, kept_keys, kept_row_idx = [], [], []
    data_idx = 0
    bytes_in = 0
    last_log = time.time()
    for chunk in r.iter_content(chunk_size=1024 * 1024):
        if not chunk:
            continue
        bytes_in += len(chunk)
        buf += decomp.decompress(chunk)
        lines = buf.split(b"\n")
        buf = lines.pop()
        for raw_line in lines:
            if not raw_line or raw_line.startswith(b"##"):
                continue
            if header_cols is None:
                header_cols = raw_line.decode("ascii").rstrip("\r").split("\t")
                continue
            tab_i = raw_line.find(b"\t")
            if tab_i > 0:
                ckey = raw_line[:tab_i].decode("ascii")
                if ckey in target_coord_keys_set:
                    vals = np.fromstring(raw_line[tab_i + 1:].decode("ascii"), sep="\t", dtype=np.float64)
                    kept_rows.append(vals)
                    kept_keys.append(ckey)
                    kept_row_idx.append(data_idx)
            data_idx += 1
        if time.time() - last_log > 20:
            print(f"  [{time.time()-t0:5.1f}s] Streamed {bytes_in/1e6:.1f}/649.4 MB | rows={data_idx} | matched={len(kept_rows)}", flush=True)
            last_log = time.time()
    buf += decomp.flush()
    for raw_line in buf.split(b"\n"):
        if not raw_line or raw_line.startswith(b"##"):
            continue
        tab_i = raw_line.find(b"\t")
        if tab_i > 0:
            ckey = raw_line[:tab_i].decode("ascii")
            if ckey in target_coord_keys_set:
                vals = np.fromstring(raw_line[tab_i + 1:].decode("ascii"), sep="\t", dtype=np.float64)
                kept_rows.append(vals)
                kept_keys.append(ckey)
                kept_row_idx.append(data_idx)
        data_idx += 1
    assert decomp.eof, "recount3 exon_sums gzip stream did not reach EOF!"
    srr_cols = header_cols[1:]
    ex_df = pd.DataFrame(np.vstack(kept_rows), columns=srr_cols)
    ex_df.insert(0, "coord_key", kept_keys)
    ex_df.insert(0, "gtf_row_idx", kept_row_idx)
    ex_df.to_parquet(cache_p, index=False)
    print(f"Stream COMPLETE (EOF verified) in {time.time()-t0:.1f}s: {len(ex_df)} exon rows x {len(srr_cols)} SRRs -> {cache_p}", flush=True)
    return ex_df


def fit_model_with_vif(df, outcome, pred, covars):
    cols = [outcome, pred] + covars
    sub = df[cols].dropna().copy()
    n = len(sub)
    if n < 25 or sub[pred].std() == 0 or sub[outcome].std() == 0:
        return {"n": n, "beta": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p": np.nan, "delta_r2": np.nan, "r2_full": np.nan, "vif_pred": np.nan}
    y = zscore(sub[outcome])
    c_dict = {c: zscore(sub[c]) for c in covars if sub[c].std() > 0}
    X_red = sm.add_constant(pd.DataFrame(c_dict, index=sub.index))
    X_full = X_red.copy()
    X_full[pred] = zscore(sub[pred])
    m_red = sm.OLS(y, X_red).fit()
    m_full = sm.OLS(y, X_full).fit()
    b = float(m_full.params[pred])
    se = float(m_full.bse[pred])
    pred_idx = list(X_full.columns).index(pred)
    vif_p = float(variance_inflation_factor(X_full.values, pred_idx))
    return {
        "n": n, "beta": b, "ci_lo": b - 1.96 * se, "ci_hi": b + 1.96 * se,
        "p": float(m_full.pvalues[pred]),
        "delta_r2": float(m_full.rsquared - m_red.rsquared),
        "r2_full": float(m_full.rsquared),
        "vif_pred": vif_p,
    }


def main():
    t_all = time.time()
    # 1. Load Rebuilt 30g & Historical 12g selected probes (from Task 1.2)
    reb = pd.read_csv(os.path.join(P4_DIR, "phase4_T1_rebuilt_selected_exons.csv"))
    hist = pd.read_csv(os.path.join(RES_DIR, "verify1b_tcga_regulon_exon_scan_eclip.csv"))
    hist12 = hist[(hist["Axis_FDR"] < 0.01) & (hist["Axis_beta"].abs() >= 0.15)].drop_duplicates("gene", keep="first").copy()

    print(f"Rebuilt panel: {len(reb)} genes | Hist12g: {len(hist12)} genes", flush=True)
    # Verify whether hist12 probe differs from rebuilt top probe for any of the 12 shared genes
    r_map = dict(zip(reb["gene"], reb["probe"]))
    h_map = dict(zip(hist12["gene"], hist12["probe"]))
    diffs = [(g, h_map[g], r_map[g]) for g in h_map if h_map[g] != r_map.get(g)]
    print(f"Probe differences among 12 overlapping genes (Hist12g vs Rebuilt): {len(diffs)}")
    for d in diffs:
        print("  DIFF:", d)

    # 2. Lift all unique probes (Rebuilt 30 + Hist12 + CD44 v8-v10) GRCh37 -> GRCh38
    old_cache_p = os.path.join(R3_DIR, "lifted_15exons_hg19_to_hg38_cache.json")
    cache = json.load(open(old_cache_p, encoding="utf-8")) if os.path.exists(old_cache_p) else {}
    new_cache_p = os.path.join(G89_DIR, "lifted_all_rebuilt_hg19_to_hg38_cache.json")
    if os.path.exists(new_cache_p):
        cache.update(json.load(open(new_cache_p, encoding="utf-8")))

    lift_targets = {}
    for _, r in reb.iterrows():
        lift_targets[("REBUILT", r["gene"])] = (r["gene"], r["probe"], 1.0 if r["Axis_beta"] > 0 else -1.0, float(r["Axis_beta"]), bool(r["QKI_eCLIP_1kb"]), float(r["QKI_eCLIP_MinDist_bp"]))
    for _, r in hist12.iterrows():
        lift_targets[("HIST12", r["gene"])] = (r["gene"], r["probe"], 1.0 if r["Axis_beta"] > 0 else -1.0, float(r["Axis_beta"]), bool(r["QKI_eCLIP_1kb"]), np.nan)
    for lbl, pr in [("CD44_v8", "chr11:35226059-35226160:+"), ("CD44_v9", "chr11:35229652-35229741:+"), ("CD44_v10", "chr11:35231512-35231715:+")]:
        lift_targets[("CD44V", lbl)] = ("CD44", pr, -1.0, np.nan, False, np.nan)

    lifted_rows = []
    for (pset, lbl), (g, pr, sgn, b, ec, dist) in lift_targets.items():
        m38 = lift_hg19_to_hg38(pr, cache)
        if m38 is None:
            print(f"  WARN lift failed: {pset} {lbl} {pr}")
            continue
        lifted_rows.append({
            "Panel": pset, "Label": lbl, "Gene": g, "hg19_probe": pr, "tcga_sign": sgn,
            "tcga_axis_beta": b, "eCLIP_1kb": ec, "eCLIP_MinDist_bp": dist,
            "chr38": m38[0], "start38": m38[1], "end38": m38[2], "strand38": m38[3],
            "len_hg38": m38[2] - m38[1] + 1,
        })
    with open(new_cache_p, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)
    lift_df = pd.DataFrame(lifted_rows)
    print(f"Lifted {len(lift_df)} probe entries to GRCh38.", flush=True)

    # 3. Parse GSE81089 metadata (n=108 LUAD, histology==2)
    md = pd.read_csv(os.path.join(R3_DIR, "sra.sra.SRP074349.MD.gz"), sep="\t", low_memory=False)
    qc = pd.read_csv(os.path.join(R3_DIR, "sra.recount_qc.SRP074349.MD.gz"), sep="\t", low_memory=False)
    def parse_attr(s):
        out = {}
        for p in str(s).split("|"):
            if ";;" in p:
                k, v = p.split(";;", 1)
                out[k.strip()] = v.strip()
        return out
    attrs = pd.DataFrame([parse_attr(x) for x in md["sample_attributes"]])
    md = pd.concat([md[["external_id", "sample_acc", "sample_title"]], attrs], axis=1)
    qc_map = qc.set_index("external_id")
    auc_col = "bc_auc.all_bx" if "bc_auc.all_bx" in qc_map.columns else [c for c in qc_map.columns if "auc" in c.lower()][0]
    md["auc"] = pd.to_numeric(qc_map.reindex(md["external_id"])[auc_col].values, errors="coerce")
    luad_md = md[(md["source_name"] == "Human NSCLC tissue") & (md["histology"] == "2")].copy()
    luad_samps = sorted(luad_md["sample_acc"].unique())
    assert len(luad_samps) == 108, f"Expected 108 LUAD, got {len(luad_samps)}"
    srr_by_samp = luad_md.groupby("sample_acc")["external_id"].apply(list).to_dict()
    auc_by_samp = luad_md.groupby("sample_acc")["auc"].sum()
    lib_scale = (auc_by_samp.reindex(luad_samps) / 1e9).clip(lower=1e-3)

    # 4. Extract gene expression for ALL 30 regulon + QKI/RBM47 + EMT + EpiPurity + Outcomes
    all_genes_needed = sorted(set(ALL_30_GENES + ["QKI", "RBM47"] + EMT_ALL + EPI_PUR_GENES + OUTCOME_GENES))
    sym2gid, gid2len = parse_g026_gene_ids(all_genes_needed)
    gid2sym = {v: k for k, v in sym2gid.items()}
    print(f"G026 gene_ids found: {len(sym2gid)}/{len(all_genes_needed)} | missing={sorted(set(all_genes_needed)-set(sym2gid))}", flush=True)

    gs_rows = {}
    with gzip.open(os.path.join(R3_DIR, "sra.gene_sums.SRP074349.G026.gz"), "rt") as f:
        for line in f:
            if line.startswith("##"):
                continue
            srr_cols_g = line.rstrip("\n").split("\t")[1:]
            break
        for line in f:
            ti = line.find("\t")
            gid = line[:ti]
            if gid in gid2sym:
                gs_rows[gid2sym[gid]] = np.fromstring(line[ti + 1:], sep="\t", dtype=np.float64)
    g_srr = pd.DataFrame(gs_rows, index=srr_cols_g).T
    g_pat = pd.DataFrame(index=g_srr.index, columns=luad_samps, dtype=float)
    for sa in luad_samps:
        cols = [c for c in srr_by_samp[sa] if c in g_srr.columns]
        g_pat[sa] = g_srr[cols].sum(axis=1)
    lens_kb = pd.Series({g: gid2len[sym2gid[g]] / 1000.0 for g in g_pat.index})
    expr = np.log2(g_pat.div(lens_kb, axis=0).div(lib_scale, axis=1).clip(lower=0) + 1.0)
    print(f"Built GSE81089 gene expr matrix: {expr.shape}", flush=True)

    # 5. Load cached 12g exons + stream missing 18g exons
    reg_gids = {g: sym2gid[g] for g in ALL_30_GENES if g in sym2gid}
    ex_gtf = parse_g026_exons_for_genes(reg_gids)
    ex_gtf["coord_key"] = ex_gtf["chr"].astype(str) + "|" + ex_gtf["start"].astype(str) + "|" + ex_gtf["end"].astype(str) + "|" + ex_gtf["strand"].astype(str)
    ex_gtf_u = ex_gtf.drop_duplicates("coord_key", keep="first").copy()

    ex_old12 = pd.read_parquet(os.path.join(R3_DIR, "gse81089_12regulon_exons_raw.parquet"))
    have_keys = set(ex_old12["coord_key"])
    need_keys = set(ex_gtf_u["coord_key"]) - have_keys
    print(f"G026 unique exons across 30 genes={len(ex_gtf_u)} | in cached 12g={len(have_keys)} | missing to stream={len(need_keys)}", flush=True)
    if len(need_keys) > 0:
        ex_new18 = stream_missing_exons(need_keys)
        ex_all = pd.concat([ex_old12, ex_new18], ignore_index=True).drop_duplicates("coord_key", keep="first")
    else:
        ex_all = ex_old12.copy()

    ex_m = ex_gtf_u.merge(ex_all.drop(columns=["gtf_row_idx"]), on="coord_key", how="inner")
    print(f"Merged 30-gene G026 exon counts: {len(ex_m)} exons across {ex_m['gene'].nunique()}/30 genes", flush=True)
    assert ex_m["gene"].nunique() == 30, f"Missing genes in merged exons: {set(ALL_30_GENES)-set(ex_m['gene'])}"

    # Aggregate exon counts to patient-level -> log2(exon RPKM + 1) -> relative exon inclusion
    ex_pat = np.zeros((len(ex_m), len(luad_samps)), dtype=np.float64)
    for j, sa in enumerate(luad_samps):
        cols = [c for c in srr_by_samp[sa] if c in ex_m.columns]
        ex_pat[:, j] = ex_m[cols].values.sum(axis=1)
    ex_lens_kb = (ex_m["len"].values / 1000.0)[:, None]
    ex_rpkm = (ex_pat / ex_lens_kb) / lib_scale.values[None, :]
    ex_log = pd.DataFrame(np.log2(np.maximum(ex_rpkm, 0.0) + 1.0), index=ex_m.index, columns=luad_samps)
    ex_psi = pd.DataFrame(index=ex_m.index, columns=luad_samps, dtype=float)
    for g, idx in ex_m.groupby("gene").groups.items():
        gmed = ex_log.loc[idx].median(axis=0)
        ex_psi.loc[idx] = ex_log.loc[idx].sub(gmed, axis=1)

    # 6. Build patient clinical + outcome + NonOverlap_EMT dataframe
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
    for oname, ogenes in OUTCOME_DEFS.items():
        pat_df[oname] = mscore(expr, ogenes)

    # 7. Match lifted probes -> G026 with STRICT strand assertion & reciprocal overlap %
    coord_rows = []
    rep_rows = []
    reb_comp, reb_nocd44, hist_comp, hist_nocd44 = [], [], [], []
    reb_host_expr, hist_host_expr = [], []
    reb_eclip_comp = []

    for _, lr in lift_df.iterrows():
        sub_g = ex_m[ex_m["gene"] == lr["Gene"]].copy()
        ov = np.minimum(sub_g["end"].values, lr["end38"]) - np.maximum(sub_g["start"].values, lr["start38"]) + 1
        sub_g["ov"] = ov
        best = sub_g.sort_values("ov", ascending=False).iloc[0]
        ov_bp = int(best["ov"])
        if ov_bp <= 0:
            coord_rows.append({**lr.to_dict(), "G026_Coord38": "NO_OVERLAP", "G026_Strand": "NA", "Overlap_bp": 0, "Recip_Ov_Query_Pct": 0.0, "Recip_Ov_G026_Pct": 0.0, "Min_Recip_Ov_Pct": 0.0, "Strand_Match": False})
            continue
        assert str(best["strand"]) == str(lr["strand38"]), f"Strand mismatch {lr['Panel']} {lr['Label']}: {best['strand']} vs {lr['strand38']}"
        q_pct = 100.0 * ov_bp / max(int(lr["len_hg38"]), 1)
        g_pct = 100.0 * ov_bp / max(int(best["len"]), 1)
        min_pct = min(q_pct, g_pct)
        coord_rows.append({
            **lr.to_dict(),
            "G026_Coord38": f"{best['chr']}:{best['start']}-{best['end']}:{best['strand']}",
            "G026_Len": int(best["len"]), "G026_Strand": str(best["strand"]),
            "Overlap_bp": ov_bp,
            "Recip_Ov_Query_Pct": round(q_pct, 1), "Recip_Ov_G026_Pct": round(g_pct, 1),
            "Min_Recip_Ov_Pct": round(min_pct, 1), "Strand_Match": True,
        })
        pcol = f"PSI_{lr['Panel']}_{lr['Label']}"
        pat_df[pcol] = ex_psi.loc[best.name].values
        zpsi = zscore(pat_df[pcol])
        r_raw, p_raw = stats.spearmanr(pat_df["QKI_minus_RBM47"], pat_df[pcol])
        ols_q = fit_model_with_vif(pat_df, pcol, "QKI_minus_RBM47", ["Epi_Purity", "Stage_High", "Age", "Is_Male", "Ever_Smoker"])
        rep_rows.append({
            "Panel": lr["Panel"], "Label": lr["Label"], "Gene": lr["Gene"], "eCLIP_1kb": lr["eCLIP_1kb"],
            "eCLIP_MinDist_bp": lr["eCLIP_MinDist_bp"], "TCGA_Sign": "+" if lr["tcga_sign"] > 0 else "-",
            "TCGA_Axis_beta": lr["tcga_axis_beta"], "G026_Coord38": f"{best['chr']}:{best['start']}-{best['end']}",
            "Min_Recip_Ov_Pct": round(min_pct, 1), "Raw_rho": round(float(r_raw), 4), "Raw_P": float(p_raw),
            "EpiAdj_beta": round(ols_q["beta"], 4), "EpiAdj_P": ols_q["p"],
            "Dir_Match_TCGA": bool(np.sign(ols_q["beta"]) == np.sign(lr["tcga_sign"])),
        })
        if lr["Panel"] == "REBUILT":
            reb_comp.append(lr["tcga_sign"] * zpsi)
            reb_host_expr.append(zscore(expr.loc[lr["Gene"]]))
            if lr["Gene"] != "CD44":
                reb_nocd44.append(lr["tcga_sign"] * zpsi)
            if lr["eCLIP_1kb"]:
                reb_eclip_comp.append(lr["tcga_sign"] * zpsi)
        elif lr["Panel"] == "HIST12":
            hist_comp.append(lr["tcga_sign"] * zpsi)
            hist_host_expr.append(zscore(expr.loc[lr["Gene"]]))
            if lr["Gene"] != "CD44":
                hist_nocd44.append(lr["tcga_sign"] * zpsi)

    coord_df = pd.DataFrame(coord_rows)
    coord_df.to_csv(os.path.join(P4_DIR, "phase4_T1_rebuilt_exon_coordinates.csv"), index=False)
    rep_df = pd.DataFrame(rep_rows)
    rep_df.to_csv(os.path.join(P4_DIR, "phase4_T1_gse81089_per_exon_replication.csv"), index=False)

    print("\n=== GSE81089 REBUILT 30g PER-EXON REPLICATION SUMMARY ===")
    r_sub = rep_df[rep_df["Panel"] == "REBUILT"].copy()
    r_sub["BH_q30"] = multipletests(r_sub["EpiAdj_P"].fillna(1.0), method="fdr_bh")[1]
    print(f"Matched exons: {len(r_sub)}/30 | Min_Recip_Ov>=50%: {(r_sub['Min_Recip_Ov_Pct']>=50).sum()}/30 | Dir match TCGA: {r_sub['Dir_Match_TCGA'].sum()}/{len(r_sub)} | FDR<0.05 & same-dir: {((r_sub['BH_q30']<0.05) & r_sub['Dir_Match_TCGA']).sum()}/{len(r_sub)}")
    print(r_sub[["Gene", "eCLIP_MinDist_bp", "Min_Recip_Ov_Pct", "TCGA_Sign", "EpiAdj_beta", "EpiAdj_P", "BH_q30", "Dir_Match_TCGA"]].to_string(index=False))

    # Build scores
    pat_df["Rebuilt_30g"] = pd.concat(reb_comp, axis=1).mean(axis=1)
    pat_df["Rebuilt_29g_NoCD44"] = pd.concat(reb_nocd44, axis=1).mean(axis=1)
    pat_df["Rebuilt_eCLIP6g"] = pd.concat(reb_eclip_comp, axis=1).mean(axis=1)
    pat_df["Hist12g"] = pd.concat(hist_comp, axis=1).mean(axis=1)
    pat_df["Hist11g_NoCD44"] = pd.concat(hist_nocd44, axis=1).mean(axis=1)
    pat_df["HostGeneMean_30g"] = pd.concat(reb_host_expr, axis=1).mean(axis=1)
    pat_df["HostGeneMean_12g"] = pd.concat(hist_host_expr, axis=1).mean(axis=1)

    print(f"\nSpearman(Rebuilt_30g, Hist12g) in GSE81089 = {stats.spearmanr(pat_df['Rebuilt_30g'], pat_df['Hist12g'])[0]:.4f}")
    print(f"Spearman(Rebuilt_30g, QKI_minus_RBM47) = {stats.spearmanr(pat_df['Rebuilt_30g'], pat_df['QKI_minus_RBM47'])[0]:.4f}")
    print(f"Spearman(Rebuilt_30g, NonOverlap_EMT) = {stats.spearmanr(pat_df['Rebuilt_30g'], pat_df['NonOverlap_EMT'])[0]:.4f}")

    # 8. 4-Tier Incremental Benchmark + Host-Gene Mean Sensitivity across 8 TME outcomes
    cov_clin = ["Epi_Purity", "Stage_High", "Age", "Is_Male", "Ever_Smoker"]
    tier_defs = [
        ("M0_NoExpr", cov_clin),
        ("M1_Plus_QKIminusRBM47", ["QKI_minus_RBM47"] + cov_clin),
        ("M2_Plus_SplitQKI_RBM47", ["QKI", "RBM47"] + cov_clin),
        ("M3_Plus_Split_NonOverlapEMT", ["QKI", "RBM47", "NonOverlap_EMT"] + cov_clin),
    ]
    panels = ["Rebuilt_30g", "Rebuilt_29g_NoCD44", "Rebuilt_eCLIP6g", "Hist12g", "Hist11g_NoCD44"]
    rows = []
    for pcol in panels:
        host_col = "HostGeneMean_30g" if pcol.startswith("Rebuilt") else "HostGeneMean_12g"
        all_tiers = tier_defs + [
            ("Sens_HostGeneMean", [host_col] + cov_clin),
            ("Sens_Split_EMT_HostGeneMean", ["QKI", "RBM47", "NonOverlap_EMT", host_col] + cov_clin),
        ]
        for tname, covs in all_tiers:
            t_rows = []
            for oname in OUTCOME_DEFS:
                r = fit_model_with_vif(pat_df, oname, pcol, covs)
                t_rows.append({"Panel": pcol, "Model_Tier": tname, "Outcome": oname, **r})
            t_df = pd.DataFrame(t_rows)
            t_df["BH_q8"] = multipletests(t_df["p"].fillna(1.0), method="fdr_bh")[1]
            rows.extend(t_df.to_dict("records"))

    out_df = pd.DataFrame(rows)
    out_p = os.path.join(P4_DIR, "phase4_T1_gse81089_rebuilt_vs_hist_incremental.csv")
    out_df.to_csv(out_p, index=False)
    print(f"\nSAVED {out_p} ({len(out_df)} rows) in {time.time()-t_all:.1f}s")

    # Print decisive headline summary table!
    print("\n=== DECISIVE GSE81089 (n=108) HEADLINE: Rebuilt_30g vs Hist12g across M0–M3 ===")
    sub = out_df[out_df["Panel"].isin(["Rebuilt_30g", "Hist12g"]) & out_df["Model_Tier"].isin(["M0_NoExpr", "M1_Plus_QKIminusRBM47", "M2_Plus_SplitQKI_RBM47", "M3_Plus_Split_NonOverlapEMT"])]
    piv = sub.pivot(index="Outcome", columns=["Model_Tier", "Panel"], values="beta").round(3)
    print("\nBeta:")
    print(piv.to_string())
    piv_q = sub.pivot(index="Outcome", columns=["Model_Tier", "Panel"], values="BH_q8").round(4)
    print("\nBH q (within 8 outcomes):")
    print(piv_q.to_string())
    piv_dr = sub.pivot(index="Outcome", columns=["Model_Tier", "Panel"], values="delta_r2").round(4)
    print("\nNested delta_R2:")
    print(piv_dr.to_string())


if __name__ == "__main__":
    main()
