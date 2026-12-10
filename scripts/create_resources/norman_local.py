"""Convert a locally downloaded Norman et al. 2019 file into this task's common dataset.

No download happens here: fetch the file yourself (see README, "Real data"), then run

    python scripts/create_resources/norman_local.py \
        --input path/to/file.h5ad \
        --source scfoundation \
        --output resources/datasets/norman/dataset.anndata.zarr

--source scfoundation : gse133344_k562gi_oe_pert227_84986_19264_withtotalcount.h5ad from
                        figshare file 44477939 (the "norman_from_scfoundation" data used for the
                        paper's double-perturbation figure)
--source gears        : data/norman/perturb_processed.h5ad written by gears.PertData.load("norman")

Required in the input: obs["condition"] in GEARS notation ("ctrl", "A+ctrl", "A+B") and
log-normalised expression in X.
"""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

SOURCES = {
  "scfoundation": {
    "dataset_id": "norman_2019_scfoundation",
    "dataset_name": "Norman et al. 2019 (scFoundation-processed)",
    "dataset_url": "https://figshare.com/ndownloader/files/44477939",
  },
  "gears": {
    "dataset_id": "norman_2019_gears",
    "dataset_name": "Norman et al. 2019 (GEARS-processed)",
    "dataset_url": "https://github.com/snap-stanford/GEARS",
  },
}

REFERENCE = """@article{norman2019exploring,
  title = {Exploring genetic interaction manifolds constructed from rich single-cell phenotypes},
  author = {Norman, Thomas M. and Horlbeck, Max A. and Replogle, Joseph M. and Ge, Alex Y. and Xu, Albert and Jost, Marco and Gilbert, Luke A. and Weissman, Jonathan S.},
  journal = {Science},
  volume = {365},
  number = {6455},
  pages = {786--793},
  year = {2019},
  doi = {10.1126/science.aax4438}
}"""


def convert(input_path, source):
  adata = ad.read_h5ad(input_path)
  if "condition" not in adata.obs:
    raise ValueError("Input has no obs['condition'] column (GEARS notation expected)")
  if "gene_name" in adata.var:
    adata.var_names = adata.var["gene_name"].astype(str).values
  adata.var_names_make_unique()

  X = adata.X
  X = X.tocsr() if sp.issparse(X) else np.asarray(X)
  max_val = X.max() if not sp.issparse(X) else X.data.max(initial=0)
  if max_val > 50:
    print(f"Warning: max expression {max_val:.1f} looks like raw counts; X should be log-normalised.")

  meta = SOURCES[source]
  out = ad.AnnData(
    X=X,
    obs=pd.DataFrame({"condition": adata.obs["condition"].astype(str).values}, index=adata.obs_names.astype(str)),
    var=pd.DataFrame(index=adata.var_names.astype(str)),
    uns={
      **meta,
      "dataset_reference": REFERENCE,
      "dataset_summary": "Perturb-seq of single and double CRISPRa perturbations in K562 cells.",
      "dataset_description": (
        "Norman et al. 2019 (GSE133344): CRISPR activation of single genes and gene pairs in K562 "
        f"cells, read out by single-cell RNA-seq. Source file: {Path(input_path).name} ({source})."
      ),
      "dataset_organism": "homo_sapiens",
      "normalization_id": "log_cp10k",
    },
  )
  conds = out.obs["condition"]
  n_double = sum(("+" in c) and ("ctrl" not in c) for c in conds.unique())
  print(f"{out.n_obs} cells, {out.n_vars} genes, {conds.nunique()} conditions ({n_double} doubles)")
  return out


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--input", required=True)
  ap.add_argument("--source", choices=sorted(SOURCES), required=True)
  ap.add_argument("--output", required=True)
  args = ap.parse_args()
  out = convert(args.input, args.source)
  Path(args.output).parent.mkdir(parents=True, exist_ok=True)
  out.write_zarr(args.output)
  print(f"Wrote {args.output}")


if __name__ == "__main__":
  main()
