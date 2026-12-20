#!/usr/bin/env python3
"""
Phase 4 Task 2A: FULL-CELL Unbiased LuCA Core Atlas Extractor (ZERO 250-row window truncation!)
Extracts 100% of ALL eligible Cancer cells + Macrophages + Fibroblasts across ALL 66 primary LUAD
donors (>=30 cancer cells; 69,742 cells total) from CZ CELLxGENE LuCA core atlas h5ad via chunked
HTTP Range CSR reads, strictly tagging dataset/donor_id so Kim_Lee_2020 (11 donors) is 100% auditable!
Uses 8 parallel workers & caches locally to phase4_upstream_rebuild/luca_full/.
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

import io
import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import requests

LUCA_DIR = _REL_RAW / "luca"
OUT_DIR = _REL_OUT
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PQ = OUT_DIR / "luca_full_primary_luad_target_cells_expr.parquet"

URL = "https://datasets.cellxgene.cziscience.com/a6d4c6aa-5d0d-47ba-8f47-76570cfb6246.h5ad"

TARGETS = [
    "QKI", "RBM47", "CD44", "DDR1", "SPP1",
    "MMP11", "CTHRC1", "POSTN", "FAP", "COL11A1",
    "RGS5", "PDGFRB", "MCAM", "NOTCH3", "CSPG4",
    "CD68", "CD163", "TREM2", "C1QA", "C1QB", "C1QC", "VSIG4", "MRC1", "FOLR2", "CD14",
    "CD8A", "PDCD1", "LAG3", "TIGIT", "HAVCR2", "CXCL13",
    "EPCAM", "VIM",
]


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url, size, block_size=1024 * 1024, max_blocks=64):
        self.url = url
        self.sess = requests.Session()
        self.size = size
        self.pos = 0
        self.block_size = block_size
        self.max_blocks = max_blocks
        self.cache = {}
        self.bytes_fetched = 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET: self.pos = offset
        elif whence == io.SEEK_CUR: self.pos += offset
        elif whence == io.SEEK_END: self.pos = self.size + offset
        return self.pos

    def _get_block(self, bidx):
        if bidx not in self.cache:
            start = bidx * self.block_size
            end = min(self.size - 1, start + self.block_size - 1)
            for att in range(5):
                try:
                    r = self.sess.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=60)
                    r.raise_for_status()
                    self.cache[bidx] = r.content
                    self.bytes_fetched += len(r.content)
                    break
                except Exception as e:
                    if att == 4:
                        raise
                    time.sleep(2.0 * (att + 1))
            if len(self.cache) > self.max_blocks:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[bidx]

    def readinto(self, b):
        n = len(b)
        if self.pos >= self.size:
            return 0
        n = min(n, self.size - self.pos)
        out_pos = 0
        while out_pos < n:
            bidx = self.pos // self.block_size
            boff = self.pos % self.block_size
            blk = self._get_block(bidx)
            take = min(n - out_pos, len(blk) - boff)
            b[out_pos:out_pos + take] = blk[boff:boff + take]
            self.pos += take
            out_pos += take
        return n


def main():
    if OUT_PQ.exists() and OUT_PQ.stat().st_size > 1_000_000:
        print(f"Already extracted: {OUT_PQ}", flush=True)
        return
    t0 = time.time()
    obs = pd.read_parquet(LUCA_DIR / "luca_obs.parquet")
    var = pd.read_parquet(LUCA_DIR / "luca_var.parquet")
    indptr = np.load(LUCA_DIR / "luca_X_indptr.npy")
    vmap = dict(zip(var["feature_name"].astype(str), var["col_idx"].astype(int)))
    avail_targets = [g for g in TARGETS if g in vmap]
    missing_targets = [g for g in TARGETS if g not in vmap]
    print(f"Targets found in LuCA var: {len(avail_targets)}/{len(TARGETS)} | missing={missing_targets}", flush=True)
    target_cols = np.array([vmap[g] for g in avail_targets], dtype=np.int64)
    col2pos = {int(c): i for i, c in enumerate(target_cols)}

    # Identify all 66 primary LUAD donors (>=30 cancer cells)
    tp = obs[obs["origin"].astype(str) == "tumor_primary"].copy()
    luad_d = set(tp[tp["disease"].astype(str) == "lung adenocarcinoma"]["donor_id"].astype(str))
    nsclc_tp = tp[tp["disease"].astype(str) == "non-small cell lung carcinoma"]
    nsclc_can = nsclc_tp[nsclc_tp["ann_fine"].astype(str) == "Cancer cells"]
    nsclc_luad_d = {
        str(d) for d, gdf in nsclc_can.groupby("donor_id", observed=True)
        if len(gdf) >= 30 and gdf["cell_type_tumor"].astype(str).str.startswith("Tumor cells LUAD").mean() >= 0.7
    }
    sub_tp = tp[tp["donor_id"].astype(str).isin(luad_d | nsclc_luad_d)].copy()
    can_cnt = sub_tp[sub_tp["ann_fine"].astype(str) == "Cancer cells"].groupby("donor_id", observed=True).size()
    valid_donors = sorted(can_cnt[can_cnt >= 30].index.astype(str))
    sub = sub_tp[sub_tp["donor_id"].astype(str).isin(valid_donors)].copy()

    # Keep 100% ALL Cancer cells + ALL Macrophage + ALL Fibroblast* cells (NO WINDOW CAP!)
    # Also exclude Kim_Lee_2020 right here ONLY? No: keep ALL 66 tagged with dataset so we can report All>=50 AND Zero-overlap>=50 cleanly!
    keep = (
        (sub["ann_fine"].astype(str) == "Cancer cells")
        | (sub["ann_fine"].astype(str) == "Macrophage")
        | (sub["ann_fine"].astype(str).str.startswith("Fibroblast"))
    )
    meta_cols = [c for c in ["row_idx", "donor_id", "dataset", "disease", "ann_fine", "ann_coarse", "cell_type_tumor", "sex", "tumor_stage", "smoking_status", "ever_smoker"] if c in sub.columns]
    picked = sub[keep][meta_cols].sort_values("row_idx").reset_index(drop=True)
    # ALSO check if any row belongs to Kim_Lee_2020!
    print(f"FULL TARGET CELLS: {len(picked)} across {picked['donor_id'].nunique()} donors "
          f"(Cancer={(picked['ann_fine']=='Cancer cells').sum()}, Mac={(picked['ann_fine']=='Macrophage').sum()}, "
          f"Fib={picked['ann_fine'].astype(str).str.startswith('Fibroblast').sum()}, "
          f"Kim_Lee_2020 rows={picked['dataset'].astype(str).str.contains('Kim', case=False).sum()})", flush=True)

    # Partition into ~60 contiguous chunks of <=2.5M nnz each for smooth parallel Range streaming!
    r_arr = picked["row_idx"].values.astype(np.int64)
    chunks = []
    start_i = 0
    for i in range(1, len(r_arr)):
        gap_nnz = int(indptr[r_arr[i]] - indptr[r_arr[i - 1] + 1])
        span_nnz = int(indptr[r_arr[i] + 1] - indptr[r_arr[start_i]])
        if gap_nnz > 500_000 or span_nnz > 2_500_000:
            chunks.append((int(r_arr[start_i]), int(r_arr[i - 1])))
            start_i = i
    chunks.append((int(r_arr[start_i]), int(r_arr[-1])))
    print(f"Built {len(chunks)} CSR chunks (<=2.5M nnz each) for 100% FULL extraction!", flush=True)

    fsize = int(requests.head(URL, timeout=30).headers["Content-Length"])
    print(f"Remote h5ad Content-Length: {fsize/1e9:.2f} GB", flush=True)
    row2pos = {int(r): idx for idx, r in enumerate(r_arr)}
    expr_mat = np.zeros((len(picked), len(avail_targets)), dtype=np.float32)

    lock = threading.Lock()
    done = [0]
    btot = [0]
    # Use a shared chunk queue via thread-safe pop
    chunk_iter = iter(enumerate(chunks))
    iter_lock = threading.Lock()

    def worker(wid):
        rf = HttpRangeFile(URL, fsize, block_size=1024 * 1024, max_blocks=32)
        local_hits = []
        with h5py.File(rf, "r") as f:
            ds_idx = f["X/indices"]
            ds_dat = f["X/data"]
            while True:
                with iter_lock:
                    nxt = next(chunk_iter, None)
                if nxt is None:
                    break
                ci, (lo, hi) = nxt
                p0 = int(indptr[lo])
                p1 = int(indptr[hi + 1])
                # Sub-read in <=400k nnz slices so memory & timeouts stay tiny
                step = 400_000
                for q0 in range(p0, p1, step):
                    q1 = min(p1, q0 + step)
                    c_idx = ds_idx[q0:q1]
                    mask = np.isin(c_idx, target_cols)
                    if mask.any():
                        hpos = np.nonzero(mask)[0]
                        c_dat = ds_dat[q0:q1]
                        hcol = c_idx[hpos]
                        hval = c_dat[hpos]
                        abs_pos = q0 + hpos
                        rloc = np.searchsorted(indptr[lo + 1 : hi + 2], abs_pos, side="right")
                        rows_hit = lo + rloc
                        for rh, hc, hv in zip(rows_hit, hcol, hval):
                            pi = row2pos.get(int(rh))
                            if pi is not None:
                                local_hits.append((pi, col2pos[int(hc)], float(hv)))
                with lock:
                    done[0] += 1
                    if done[0] % 5 == 0 or done[0] == len(chunks):
                        print(f"  [{time.time()-t0:6.1f}s] Chunk {done[0]}/{len(chunks)} done | hits={len(local_hits)} (w{wid})", flush=True)
        with lock:
            btot[0] += rf.bytes_fetched
        return local_hits

    n_workers = 8
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(worker, w) for w in range(n_workers)]
        for fut in as_completed(futs):
            for r_i, c_i, val in fut.result():
                expr_mat[r_i, c_i] = val

    out_df = pd.concat([picked, pd.DataFrame(expr_mat, columns=avail_targets)], axis=1)
    # Verify non-zero extraction sanity!
    assert (out_df["EPCAM"] > 0).sum() > 5000 and (out_df["C1QA"] > 0).sum() > 3000, "Suspiciously low counts!"
    out_df.to_parquet(OUT_PQ, index=False)
    print(f"[SAVED] {OUT_PQ} ({len(out_df)} cells x {len(avail_targets)} genes) in {time.time()-t0:.1f}s ({btot[0]/1e6:.1f} MB fetched)", flush=True)


if __name__ == "__main__":
    main()
