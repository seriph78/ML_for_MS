"""Single-cell preprocessing for the R2 revision (GSE138266, GSE194078).

Replaces `process_adata()` in the old preprocessing notebooks. Order of operations:

    1. read raw 10x counts per sample (GEO per-sample files)
    2. attach metadata from the GEO series matrix (condition, diagnosis, donor, tissue)
    3. QC metrics on RAW counts -> filter cells            (reviewer I4)
    4. doublet scores (scrublet) on raw counts, flag only   (reviewer B5)
    5. keep raw counts in layers["counts"]
    6. X = normalize_total(1e4) + log1p
    7. CellTypist annotation (Immune_All_Low, majority voting) on log data
    8. concatenate samples, drop genes with zero counts, split by tissue, write

QC thresholds are the ones reported in the paper (decision D-03); only the
order changes. For transparency, the old log-space QC is recomputed on the
same cells and compared per sample in the QC report (todo T-06).

Usage:
    python preprocess_r2.py --dataset GSE138266
    python preprocess_r2.py --dataset GSE194078 --no-annotate   # quick run
"""

from __future__ import annotations

import argparse
import gzip
import logging
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.io
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "Dataset"

# Thresholds as stated in the manuscript (Methods, II-B-1-a).
QC = {
    "GSE138266": dict(min_genes=100, max_genes=3700, max_counts=20000, max_pct_mt=6.0),
    "GSE194078": dict(min_genes=100, max_genes=6000, max_counts=35000, max_pct_mt=10.0),
}

# Samples retained. GSE138266: all (MS vs IIH). GSE194078: MS and Normal only;
# the 15 "Ab-mediated IDD" samples are excluded, as in the paper.
KEEP_DIAGNOSIS = {
    "GSE138266": {"Multiple Sclerosis", "idiopathic intracranial hypertension"},
    "GSE194078": {"MS", "Normal"},
}
CONDITION = {  # diagnosis -> model label
    "Multiple Sclerosis": "MS",
    "MS": "MS",
    "idiopathic intracranial hypertension": "CTRL",
    "Normal": "CTRL",
}

SEED = 0
log = logging.getLogger("preprocess_r2")


# --------------------------------------------------------------------------- metadata
def read_series_matrix(path: Path) -> pd.DataFrame:
    """One row per GSM with title, source and every `key: value` characteristic."""
    rows: dict[str, list[list[str]]] = {}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith("!Sample_"):
                key, *vals = line.rstrip("\n").split("\t")
                rows.setdefault(key, []).append([v.strip('"') for v in vals])
    meta = pd.DataFrame(
        {
            "gsm": rows["!Sample_geo_accession"][0],
            "title": rows["!Sample_title"][0],
            "source": rows["!Sample_source_name_ch1"][0],
        }
    )
    for row in rows.get("!Sample_characteristics_ch1", []):
        for i, cell in enumerate(row):
            if ": " in cell:
                k, v = cell.split(": ", 1)
                meta.loc[i, k.strip().lower()] = v.strip()
    return meta.set_index("gsm")


def sample_annotation(dataset: str, row: pd.Series) -> dict:
    """Map GEO metadata to obs columns. `sample` keeps the old convention so the
    existing donor-level splits (manifests, notebooks) still match."""
    if dataset == "GSE138266":
        code, tissue = row["title"].split("_")  # e.g. MS19270_CSF, PST83775_PBMC
        donor = "".join(ch for ch in code if ch.isdigit())  # old `sample` = '19270'
        diagnosis = row["disease condition"]
        sample = donor
    else:  # GSE194078: title e.g. JYJ_CSF
        donor = row["patient id"]
        tissue = row["tissue"]
        diagnosis = row["disease"]
        sample = row["title"]  # old `sample` = 'JYJ_CSF'
    tissue = "PBMC" if tissue.upper().startswith("PBMC") else "CSF"
    return dict(
        dataset=dataset,
        gsm=row.name,
        sample=sample,
        donor=donor,
        tissue=tissue,
        diagnosis=diagnosis,
        condition=CONDITION.get(diagnosis, "EXCLUDED"),  # excluded diagnoses are dropped by the caller
    )


# --------------------------------------------------------------------------- reading
def sample_prefixes(raw_dir: Path) -> dict[str, str]:
    """GSM -> file prefix, from the per-sample *_matrix.mtx.gz files present."""
    out = {}
    for f in sorted(raw_dir.glob("GSM*_matrix.mtx.gz")):
        prefix = f.name[: -len("_matrix.mtx.gz")]
        out[prefix.split("_")[0]] = prefix
    return out


def read_10x_sample(raw_dir: Path, prefix: str) -> ad.AnnData:
    """Read one gzipped 10x sample (v2 `genes.tsv` or v3 `features.tsv`), raw counts."""
    X = sp.csr_matrix(scipy.io.mmread(raw_dir / f"{prefix}_matrix.mtx.gz").T, dtype=np.float32)
    barcodes = pd.read_csv(raw_dir / f"{prefix}_barcodes.tsv.gz", header=None, sep="\t")[0]
    feat_file = raw_dir / f"{prefix}_features.tsv.gz"
    if not feat_file.exists():
        feat_file = raw_dir / f"{prefix}_genes.tsv.gz"
    feats = pd.read_csv(feat_file, header=None, sep="\t")
    var = pd.DataFrame({"gene_ids": feats[0].values}, index=feats[1].values)
    if feats.shape[1] > 2:
        var["feature_types"] = feats[2].values
    a = ad.AnnData(X=X, obs=pd.DataFrame(index=barcodes.values), var=var)
    if "feature_types" in a.var:
        a = a[:, a.var["feature_types"] == "Gene Expression"].copy()
    a.var_names_make_unique()
    return a


# --------------------------------------------------------------------------- QC
def qc_new(a: ad.AnnData, t: dict) -> np.ndarray:
    """Correct QC: metrics on raw counts."""
    a.var["mt"] = a.var_names.str.startswith("MT-")
    sc.pp.calculate_qc_metrics(a, qc_vars=["mt"], inplace=True, percent_top=None, log1p=False)
    o = a.obs
    return (
        (o["n_genes_by_counts"] >= t["min_genes"]).values
        & (o["n_genes_by_counts"] <= t["max_genes"]).values
        & (o["total_counts"] <= t["max_counts"]).values
        & (o["pct_counts_mt"] < t["max_pct_mt"]).values
    )


def qc_old(a: ad.AnnData, t: dict) -> np.ndarray:
    """Old pipeline, reproduced for comparison only: metrics on log-normalised data."""
    b = a.copy()
    sc.pp.normalize_total(b, target_sum=1e4)
    sc.pp.log1p(b)
    b.var["mt"] = b.var_names.str.startswith("MT-")
    sc.pp.calculate_qc_metrics(b, qc_vars=["mt"], inplace=True, percent_top=None, log1p=False)
    o = b.obs
    return (
        (o["n_genes_by_counts"] >= t["min_genes"]).values
        & (o["n_genes_by_counts"] <= t["max_genes"]).values
        & (o["total_counts"] <= t["max_counts"]).values
        & (o["pct_counts_mt"] < t["max_pct_mt"]).values
    )


# --------------------------------------------------------------------------- per sample
def process_sample(a: ad.AnnData, t: dict, doublets: bool, annotate: bool) -> tuple[ad.AnnData, dict]:
    n_raw = a.n_obs
    keep_new = qc_new(a, t)
    keep_old = qc_old(a, t)
    report = dict(
        n_raw=n_raw,
        n_keep_new=int(keep_new.sum()),
        n_keep_old=int(keep_old.sum()),
        kept_only_new=int((keep_new & ~keep_old).sum()),
        kept_only_old=int((~keep_new & keep_old).sum()),
        fail_mt_new=int((a.obs["pct_counts_mt"] >= t["max_pct_mt"]).sum()),
        median_pct_mt_raw=float(a.obs["pct_counts_mt"].median()),
    )
    a = a[keep_new].copy()

    if doublets:
        sc.pp.scrublet(a, random_state=SEED)  # on raw counts; flag only
        report["n_predicted_doublets"] = int(a.obs["predicted_doublet"].sum())

    a.layers["counts"] = a.X.copy()  # RAW counts (old code stored log data here)
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)

    if annotate:
        import celltypist

        pred = celltypist.annotate(a, model="Immune_All_Low.pkl", majority_voting=True)
        a.obs = a.obs.join(pred.predicted_labels)
    return a, report


# --------------------------------------------------------------------------- main
def run(dataset: str, doublets: bool, annotate: bool, out_dir: Path) -> None:
    raw_dir = DATA / "RAW" / dataset
    meta = read_series_matrix(raw_dir / f"{dataset}_series_matrix.txt.gz")
    prefixes = sample_prefixes(raw_dir)
    t = QC[dataset]

    if annotate:
        from celltypist import models

        models.download_models(model="Immune_All_Low.pkl")

    adatas, reports = [], []
    for gsm, row in meta.iterrows():
        info = sample_annotation(dataset, row)
        if info["diagnosis"] not in KEEP_DIAGNOSIS[dataset]:
            continue
        if gsm not in prefixes:
            raise FileNotFoundError(f"{dataset}: raw files for {gsm} ({row['title']}) not found in {raw_dir}")
        a = read_10x_sample(raw_dir, prefixes[gsm])
        for k, v in info.items():
            a.obs[k] = v
        a.obs_names = [f"{info['gsm']}_{bc}" for bc in a.obs_names]  # unique across samples
        a, rep = process_sample(a, t, doublets, annotate)
        reports.append({**info, **rep})
        log.info("%s %s: %d -> %d cells (old QC kept %d)", gsm, row["title"], rep["n_raw"], rep["n_keep_new"], rep["n_keep_old"])
        adatas.append(a)

    full = ad.concat(adatas, join="inner", merge="same")
    expressed = np.asarray(full.layers["counts"].sum(axis=0)).ravel() > 0
    log.info("Dropping %d genes with zero counts", int((~expressed).sum()))
    full = full[:, expressed].copy()
    full.uns["preprocessing"] = dict(script="preprocess_r2.py", qc=t, doublets=doublets, annotate=annotate, seed=SEED)

    out_dir.mkdir(parents=True, exist_ok=True)
    full.write_h5ad(out_dir / f"{dataset}.h5ad", compression="gzip")
    for tissue in ("CSF", "PBMC"):
        sub = full[full.obs["tissue"] == tissue].copy()
        sub.write_h5ad(out_dir / f"{dataset}_{tissue}.h5ad", compression="gzip")
        log.info("%s_%s: %d cells, %d donors", dataset, tissue, sub.n_obs, sub.obs["donor"].nunique())

    report_dir = HERE / "qc_reports"
    report_dir.mkdir(exist_ok=True)
    pd.DataFrame(reports).to_csv(report_dir / f"qc_{dataset}.csv", index=False)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=sorted(QC))
    p.add_argument("--no-doublets", action="store_true", help="skip scrublet")
    p.add_argument("--no-annotate", action="store_true", help="skip CellTypist")
    p.add_argument("--out-dir", type=Path, default=DATA / "PreProcessed_R2")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    np.random.seed(SEED)
    run(args.dataset, not args.no_doublets, not args.no_annotate, args.out_dir)


if __name__ == "__main__":
    main()
