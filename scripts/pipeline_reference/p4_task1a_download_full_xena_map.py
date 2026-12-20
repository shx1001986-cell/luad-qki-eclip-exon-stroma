#!/usr/bin/env python3
"""
Phase 4 Task 1.1: Download FULL UCSC Xena unc_v2_exon_hg19_probe_TCGA without truncation,
verify integrity across all chromosomes (chr1-chr22 + chrX, >200k probes, 0 malformed rows),
and verify whether Xena HiSeqV2_exon live matrix covers all chromosomes including our 30 genes.
Also checks whether E-drive GSE81089 exon parquet holds only 12 genes or all 30 genes.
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

import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path
import pandas as pd

P4 = _REL_DATA / "audit_ref" / "phase4_upstream_rebuild"
MAP_DIR = P4 / "tcga_full_map"
MAP_DIR.mkdir(parents=True, exist_ok=True)
OUT_MAP = MAP_DIR / "unc_v2_exon_hg19_probe_TCGA_FULL.tsv"
META_JSON = MAP_DIR / "tcga_full_map_provenance.json"

URL = "https://tcga.xenahubs.net/download/unc_v2_exon_hg19_probe_TCGA"
XENA_DATA = "https://tcga.xenahubs.net/data/"
DS = "TCGA.LUAD.sampleMap/HiSeqV2_exon"

REGULON_30 = [
    "CD44", "FGFR2", "ENAH", "FLNB", "NUMB", "CTNND1", "TJP1",
    "ADD3", "ITGA6", "MAP3K7", "ARHGEF11", "EXOC7", "FN1", "INSR",
    "KIF13A", "LRRFIP2", "MARK3", "MYO18A", "OSBPL8", "RALGPS2",
    "SCRIB", "SLK", "USO1", "EPB41L2", "PTK2", "TPM1", "CLSTN1",
    "MACF1", "SORBS1", "NF2",
]

# Download cleanly (NO partial reuse, retry up to 3x if incomplete!)
ok = False
for attempt in range(1, 4):
    if OUT_MAP.exists():
        OUT_MAP.unlink()
    print(f"[Attempt {attempt}] Downloading FULL Xena probemap from {URL} ...", flush=True)
    # Use requests streaming so we catch IncompleteRead strictly!
    import requests
    try:
        with requests.get(URL, stream=True, timeout=(30, 180)) as r:
            r.raise_for_status()
            with OUT_MAP.open("wb") as f:
                total = 0
                for chunk in r.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
                        total += len(chunk)
        print(f"  Stream completed cleanly: {total:,} bytes", flush=True)
        ok = True
        break
    except Exception as e:
        print(f"  Download attempt {attempt} failed: {e!r}", flush=True)
        if attempt == 3:
            raise

assert ok and OUT_MAP.exists(), "Failed to download full Xena probemap!"
raw = OUT_MAP.read_bytes()
sha256 = hashlib.sha256(raw).hexdigest()
text = raw.decode("utf-8")
assert text.endswith("\n"), "File does not end with newline (possible truncation!)"
lines = text.splitlines()
header = lines[0].split("\t")
print(f"Header ({len(header)} cols): {header}")
assert len(header) >= 6, f"Unexpected header: {header}"

malformed = 0
chrom_counts = Counter()
gset = set(REGULON_30)
gene_hits = Counter()
reg_rows = []
for idx, ln in enumerate(lines[1:], 2):
    parts = ln.split("\t")
    if len(parts) != 6:
        malformed += 1
        if malformed <= 5:
            print(f"  Malformed line {idx}: len={len(parts)} -> {ln[:120]!r}")
        continue
    probe, gstr, chrom, start, end, strand = parts
    chrom_counts[chrom] += 1
    gs = [g.strip() for g in gstr.split(",") if g.strip() in gset]
    if gs:
        gene_hits[gs[0]] += 1
        reg_rows.append({
            "probe": probe, "gene": gs[0], "all_genes": gstr,
            "chrom": chrom, "start": int(start), "end": int(end), "strand": strand,
        })

req_chroms = {f"chr{i}" for i in range(1, 23)} | {"chrX"}
missing_chroms = sorted(req_chroms - set(chrom_counts.keys()))
print(f"Total data rows: {len(lines)-1:,} | Malformed: {malformed} | Chroms: {len(chrom_counts)} | Missing std: {missing_chroms}")
print(f"Last line: {lines[-1]!r}")
print("Top 25 chrom counts:", sorted(chrom_counts.items()))
assert malformed == 0, f"Malformed rows found: {malformed}"
assert not missing_chroms, f"Missing chromosomes: {missing_chroms}"
assert len(lines) - 1 > 200000, f"Too few probes: {len(lines)-1}"

reg_df = pd.DataFrame(reg_rows).drop_duplicates("probe")
reg_df.to_csv(MAP_DIR / "regulon30_fullmap_probes_hg19.csv", index=False)
print(f"\nMatched 30-gene regulon in FULL map: {len(reg_df)} probes across {reg_df['gene'].nunique()}/30 genes!")
for g in REGULON_30:
    ch = reg_df.loc[reg_df["gene"] == g, "chrom"].unique().tolist()
    print(f"  {g:10s}: {gene_hits[g]:3d} probes | chrom={ch}")

# Verify Xena HiSeqV2_exon matrix itself covers chr1-chr22 + chrX (query 1 probe per chrom + all regulon probes sample!)
def xena_post(q):
    p = subprocess.run(
        ["curl.exe", "-fsSL", "--retry", "4", "--max-time", "90", "-H", "Content-Type: text/plain", "-X", "POST", "--data-binary", "@-", XENA_DATA],
        input=q.encode("utf-8"), capture_output=True,
    )
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode(errors="replace")[:200])
    return json.loads(p.stdout.decode("utf-8"))

q_all_p = f'(query {{:select [:name] :from [:dataset] :join [:field [:= :dataset.id :dataset_id] :feature [:= :field.id :field_id]] :where [:= :dataset.name "{DS}"]}})'
# Safer: check our 30-gene probes existence using (field-metadata) or fetch 1 sample!
q_s = f'(query {{:select [:code.value] :from [:dataset] :join [:field [:= :dataset.id :dataset_id] :code [:= :field.id :field_id]] :where [:and [:= :dataset.name "{DS}"] [:= :field.name "sampleID"]]}})'
samps = [x["value"] for x in xena_post(q_s)]
print(f"\nXena live {DS}: {len(samps)} samples available")

# Test 1 probe from chr14..chr22, chrX, chrY!
test_probes = []
for ch in [f"chr{i}" for i in range(1, 23)] + ["chrX"]:
    hit = [ln.split("\t")[0] for ln in lines[1:] if ln.startswith(("chr" if False else ""))]
seen_ch = {}
for ln in lines[1:]:
    ps = ln.split("\t")
    if ps[2] in req_chroms and ps[2] not in seen_ch:
        seen_ch[ps[2]] = ps[0]
    if len(seen_ch) == len(req_chroms):
        break
tprobes = [seen_ch[ch] for ch in sorted(seen_ch)]
q_t = f'(fetch [{{:table "{DS}" :columns {json.dumps(tprobes)} :samples {json.dumps(samps[:3])}}}])'
arrs = xena_post(q_t)
if len(arrs) == 1 and isinstance(arrs[0], list) and len(arrs[0]) == len(tprobes):
    arrs = arrs[0]
ds_chr_ok = [ch for ch, a in zip(sorted(seen_ch), arrs) if any(v is not None and v != "NaN" for v in a)]
print(f"Xena live HiSeqV2_exon chrom test: {len(ds_chr_ok)}/{len(tprobes)} std chroms non-null!")

# Check local E-drive GSE81089 exon parquet
gse_pq = _REL_RAW / "recount3_gse81089" / "gse81089_12regulon_exons_raw.parquet"
gse_df = pd.read_parquet(gse_pq)
print(f"\nLocal GSE81089 exon parquet: shape={gse_df.shape}, cols={list(gse_df.columns)[:8]}")
if "gene" in gse_df.columns:
    print("  unique genes:", gse_df["gene"].nunique(), sorted(gse_df["gene"].unique().tolist()))
elif "gene_name" in gse_df.columns:
    print("  unique genes:", gse_df["gene_name"].nunique(), sorted(gse_df["gene_name"].unique().tolist()))
else:
    print("  index sample:", list(gse_df.index[:5]))

prov = {
    "url": URL,
    "bytes": len(raw),
    "sha256": sha256,
    "total_data_rows": len(lines) - 1,
    "malformed_rows": malformed,
    "chrom_count": len(chrom_counts),
    "chrom_counts": dict(sorted(chrom_counts.items())),
    "last_line": lines[-1],
    "regulon30_total_probes": len(reg_df),
    "regulon30_genes_found": int(reg_df["gene"].nunique()),
    "regulon30_per_gene": {g: int(gene_hits[g]) for g in REGULON_30},
    "xena_ds_samples": len(samps),
    "xena_ds_chroms_nonnull": len(ds_chr_ok),
}
META_JSON.write_text(json.dumps(prov, indent=2), encoding="utf-8")
print(f"\n[SAVED] {META_JSON}")
