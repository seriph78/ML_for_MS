"""scGen integration for the R2 revision (replaces CSF/PBMC `Integrazione` notebooks).

Per tissue (CSF or PBMC):
    1. read the R2-preprocessed GSE138266 and GSE194078 files (raw counts in
       layers["counts"], X = log-normalised)
    2. keep common genes, drop genes with zero counts            (as old notebooks)
    3. map CellTypist majority-voting labels to broad cell types with ONE shared
       mapping for both tissues (decision D-05; old CSF mapping missed CD16- NK)
    4. write the merged, uncorrected object (input for the B1 sensitivity analysis)
    5. scGen: setup_anndata(batch_key, labels_key="generalized_celltype"),
       default architecture, train(max_epochs=100, batch_size=64,
       early_stopping=True, patience=25)                        (as old notebooks)
    6. batch_removal() -> write corrected object + model + training history

Usage:
    python integrate_r2.py --tissue CSF --batch-key sample [--accelerator mps]
"""

from __future__ import annotations

import argparse
import json
import os
import logging
import platform
import time
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

import scgen_compat  # noqa: F401  (scGen d79e1f0 + scvi-tools 1.5 key names)
import scgen
import scvi

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "Dataset"
SEED = 0

# Shared mapping (D-05): the old PBMC mapping, which is a superset of the CSF one
# except for 'Myelocytes' (CSF: 'Myeloid Progenitors', PBMC: 'Progenitor Cells').
# B and plasma cells stay merged as in the paper.
CELL_TYPE_MAPPING = {
    "Tcm/Naive helper T cells": "CD4 T",
    "Tem/Effector helper T cells": "CD4 T",
    "Regulatory T cells": "CD4 T",
    "Tem/Trm cytotoxic T cells": "CD8 T",
    "Tcm/Naive cytotoxic T cells": "CD8 T",
    "Trm cytotoxic T cells": "CD8 T",
    "Tem/Temra cytotoxic T cells": "CD8 T",
    "CD8a/a": "CD8 T",
    "B cells": "B & Plasma Cells",
    "Memory B cells": "B & Plasma Cells",
    "Naive B cells": "B & Plasma Cells",
    "Age-associated B cells": "B & Plasma Cells",
    "Plasma cells": "B & Plasma Cells",
    "Plasmablasts": "B & Plasma Cells",
    "Transitional B cells": "B & Plasma Cells",
    "CD16- NK cells": "NK cells",
    "NK cells": "NK cells",
    "CD16+ NK cells": "NK cells",
    "Classical monocytes": "Monocytes",
    "Monocytes": "Monocytes",
    "Non-classical monocytes": "Monocytes",
    "Alveolar macrophages": "Macrophages",
    "Macrophages": "Macrophages",
    "Erythrophagocytic macrophages": "Macrophages",
    "DC2": "Dendritic Cells",
    "DC": "Dendritic Cells",
    "DC1": "Dendritic Cells",
    "pDC": "Dendritic Cells",
    "Migratory DCs": "Dendritic Cells",
    "DC3": "Dendritic Cells",
    "MNP": "Monocyte/Macrophage",
    "Mono-mac": "Monocyte/Macrophage",
    "MAIT cells": "Other T cells",
    "NKT cells": "Other T cells",
    "Double-positive thymocytes": "Immature T cells",
    "Myelocytes": "Progenitor Cells",
    "HSC/MPP": "Progenitor Cells",
    "Megakaryocyte precursor": "Progenitor Cells",
    "MEMP": "Progenitor Cells",
    "Late erythroid": "Erythroid cells",
    "Mid erythroid": "Erythroid cells",
    "Megakaryocytes/platelets": "Megakaryocytes/Platelets",
    "Mast cells": "Mast cells",
    "ILC3": "ILCs",
}

log = logging.getLogger("integrate_r2")


def load_merged(tissue: str, out_dir: Path) -> ad.AnnData:
    merged_path = out_dir / f"MERGE_{tissue}.h5ad"
    if merged_path.exists():
        log.info("Reusing %s", merged_path)
        return ad.read_h5ad(merged_path)
    parts = []
    for ds in ("GSE138266", "GSE194078"):
        a = ad.read_h5ad(DATA / "PreProcessed_R2" / f"{ds}_{tissue}.h5ad")
        a.obs["dataset"] = ds.lower()
        parts.append(a)
    merged = ad.concat(parts, join="inner", merge="same")  # common genes
    expressed = np.asarray(merged.layers["counts"].sum(axis=0)).ravel() > 0
    merged = merged[:, expressed].copy()
    labels = merged.obs["majority_voting"].astype(str)
    unmapped = sorted(set(labels) - set(CELL_TYPE_MAPPING))
    if unmapped:
        raise ValueError(f"Labels without a mapping: {unmapped}")
    merged.obs["generalized_celltype"] = pd.Categorical(labels.map(CELL_TYPE_MAPPING))
    merged.obs["sample"] = merged.obs["sample"].astype(str)
    log.info("%s merged: %d cells x %d genes", tissue, merged.n_obs, merged.n_vars)
    log.info("generalized_celltype:\n%s", merged.obs["generalized_celltype"].value_counts().to_string())
    out_dir.mkdir(parents=True, exist_ok=True)
    # Atomic write: the sample- and dataset-keyed runs of one tissue may start in
    # parallel; both build the identical object, the last rename wins.
    tmp = merged_path.with_name(f".{merged_path.name}.{os.getpid()}.tmp")
    merged.write_h5ad(tmp, compression="gzip")
    os.replace(tmp, merged_path)
    return merged


def run(tissue: str, batch_key: str, accelerator: str, out_dir: Path) -> None:
    scvi.settings.seed = SEED
    adata = load_merged(tissue, out_dir)
    tag = f"{tissue}_batch-{batch_key}"

    scgen.SCGEN.setup_anndata(adata, batch_key=batch_key, labels_key="generalized_celltype")
    model = scgen.SCGEN(adata)
    t0 = time.time()
    model.train(
        max_epochs=100,
        batch_size=64,
        early_stopping=True,
        early_stopping_patience=25,
        accelerator=accelerator,
        enable_progress_bar=False,
    )
    train_min = (time.time() - t0) / 60
    history = pd.concat({k: v.iloc[:, 0] for k, v in model.history.items()}, axis=1)
    epochs = len(history)
    log.info("%s: trained %d epochs in %.1f min", tag, epochs, train_min)

    corrected = model.batch_removal()
    corrected.uns["integration"] = dict(
        script="integrate_r2.py",
        tissue=tissue,
        batch_key=batch_key,
        labels_key="generalized_celltype",
        epochs_trained=epochs,
        train_minutes=round(train_min, 1),
        accelerator=accelerator,
        seed=SEED,
    )
    corrected.write_h5ad(out_dir / f"{tag}.h5ad", compression="gzip")
    model.save(out_dir / "models" / tag, overwrite=True)
    history.to_csv(out_dir / f"{tag}_history.csv")
    meta = dict(
        corrected.uns["integration"],
        n_cells=int(corrected.n_obs),
        n_genes=int(corrected.n_vars),
        x_min=float(np.min(corrected.X)),
        x_max=float(np.max(corrected.X)),
        versions={p: version(p) for p in ("scgen", "scvi-tools", "torch", "anndata", "scanpy")},
        python=platform.python_version(),
    )
    (out_dir / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2))
    log.info("%s written: %s", tag, meta)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tissue", required=True, choices=["CSF", "PBMC"])
    p.add_argument("--batch-key", required=True, choices=["sample", "dataset"])
    p.add_argument("--accelerator", default="mps", choices=["mps", "cpu", "gpu"])
    p.add_argument("--out-dir", type=Path, default=DATA / "Integrated_R2")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(a.tissue, a.batch_key, a.accelerator, a.out_dir)


if __name__ == "__main__":
    main()
