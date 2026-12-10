import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

## VIASH START
par = {
  'input': 'resources_test/common/norman_toy/dataset.anndata.zarr',
  'output_train': 'train.anndata.zarr',
  'output_test': 'test.anndata.zarr',
  'output_solution': 'solution.anndata.zarr',
  'seed': 1,
  'split_protocol': 'ahlmann_eltze_2025',
  'min_cells': 1,
}
meta = {'name': 'process_dataset'}
## VIASH END

# Double-perturbation benchmark of Ahlmann-Eltze, Huber & Anders,
# Nat Methods 2025 (doi:10.1038/s41592-025-02772-6).
#
# split_protocol = "ahlmann_eltze_2025" re-implements the norman split in
# benchmark/src/prepare_perturbation_data.py of
# github.com/const-ae/linear_perturbation_prediction-Paper:
#   np.random.seed(seed)
#   single_pert     = conditions containing "ctrl" (incl. "ctrl" itself)
#   double_pert     = sorted remaining conditions
#   double_training = random half of double_pert             -> train
#   double_test     = random half of the remaining doubles    -> test
#   double_holdout  = rest                                    -> not used (paper's val set)
# The legacy NumPy RNG and the same call sequence are used, so the same raw
# condition list gives the same split. This has NOT been checked against the
# original script's output on real data.
#
# split_protocol = "all_remaining" puts every remaining double (whose two
# single perturbations were measured) in the test set.

def normalize_condition(c):
  genes = sorted(g for g in str(c).split("+") if g not in ("ctrl", ""))
  return "+".join(genes) if genes else "ctrl"

print("Reading input", flush=True)
adata = ad.read_zarr(par["input"])
raw_cond = adata.obs["condition"].astype(str).values

# ---- split, on raw condition names (as in the original code)
raw_conds = np.array(sorted(set(raw_cond)))
single_raw = [c for c in raw_conds if "ctrl" in c]
double_raw = np.setdiff1d(raw_conds, single_raw)
assert len(double_raw) > 0, "Dataset has no double perturbations"

if par["split_protocol"] == "ahlmann_eltze_2025":
  np.random.seed(par["seed"])
  double_training = np.random.choice(double_raw, size=len(double_raw) // 2, replace=False).tolist()
  remaining = np.setdiff1d(double_raw, double_training)
  double_test = np.random.choice(remaining, size=len(remaining) // 2, replace=False).tolist()
  double_holdout = np.setdiff1d(remaining, double_test).tolist()
elif par["split_protocol"] == "all_remaining":
  rng = np.random.default_rng(par["seed"])
  singles_norm = {normalize_condition(c) for c in single_raw}
  eligible = [d for d in double_raw
              if all(g in singles_norm for g in normalize_condition(d).split("+"))]
  double_training = rng.choice(double_raw, size=len(double_raw) // 2, replace=False).tolist()
  double_test = [d for d in eligible if d not in set(double_training)]
  double_holdout = []
else:
  raise ValueError(f"Unknown split_protocol: {par['split_protocol']}")

train_raw = set(single_raw) | set(double_training)
test_raw = set(double_test)
assert not (train_raw & test_raw), "Train and test conditions overlap"
assert len(test_raw) > 0, "No double perturbations left for testing"

# ---- pseudobulk (mean of log-normalised X per condition)
print("Pseudobulking", flush=True)
keep_cells = np.isin(raw_cond, list(train_raw | test_raw))
cond_norm = np.array([normalize_condition(c) for c in raw_cond[keep_cells]])
X = adata.X[np.where(keep_cells)[0]]
conds, inv, counts = np.unique(cond_norm, return_inverse=True, return_counts=True)
indicator = sp.csr_matrix((np.ones(len(inv)), (inv, np.arange(len(inv)))), shape=(len(conds), len(inv)))
sums = indicator @ X
sums = sums.toarray() if sp.issparse(sums) else np.asarray(sums)
means = sums / counts[:, None]

# Two raw names that normalise to the same condition (e.g. "A+ctrl" and
# "ctrl+A") are merged; make sure that never mixes a train and a test condition.
train_norm = {normalize_condition(c) for c in train_raw}
test_norm = {normalize_condition(c) for c in test_raw}
assert not (train_norm & test_norm), "Train and test overlap after normalising condition names"

keep = counts >= par["min_cells"]
conds, means, counts = conds[keep], means[keep], counts[keep]
assert "ctrl" in conds, "Dataset has no control cells"

ptype = np.array(["control" if c == "ctrl" else ("double" if "+" in c else "single") for c in conds])
targets = np.array(["" if c == "ctrl" else c for c in conds])
pb = ad.AnnData(
  X=means,
  obs=pd.DataFrame({"perturbation_type": ptype, "targets": targets, "n_cells": counts.astype(int)}, index=conds),
  var=pd.DataFrame(index=adata.var_names.astype(str)),
)

is_test = pb.obs_names.isin(list(test_norm))
train = pb[~is_test].copy()
test_pb = pb[is_test].copy()

uns_keys = ["dataset_id", "dataset_name", "dataset_url", "dataset_reference",
            "dataset_summary", "dataset_description", "dataset_organism", "normalization_id"]
base_uns = {k: adata.uns[k] for k in uns_keys if k in adata.uns}
small_uns = {"dataset_id": base_uns["dataset_id"], "normalization_id": base_uns["normalization_id"]}

train.uns = dict(small_uns)
test = ad.AnnData(
  obs=test_pb.obs[["perturbation_type", "targets"]].copy(),
  var=pd.DataFrame(index=pb.var_names),
  uns=dict(small_uns),
)

control_mean = np.asarray(pb[pb.obs_names == "ctrl"].X)[0]
rank = pd.Series(-control_mean).rank(method="first").astype(int).values
solution = ad.AnnData(
  X=test_pb.X,
  obs=test_pb.obs[["targets"]].copy(),
  var=pd.DataFrame({"control_mean": control_mean, "control_expr_rank": rank}, index=pb.var_names),
  uns=base_uns,
)

print(f"split_protocol={par['split_protocol']} seed={par['seed']}: "
      f"train {train.n_obs} conditions ({(train.obs.perturbation_type == 'double').sum()} doubles), "
      f"test {test.n_obs} doubles, unused holdout {len(double_holdout)} doubles", flush=True)
train.write_zarr(par["output_train"])
test.write_zarr(par["output_test"])
solution.write_zarr(par["output_solution"])
