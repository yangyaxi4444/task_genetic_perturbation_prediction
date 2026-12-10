"""End-to-end smoke test on synthetic data. One command, no Docker or Viash needed:

    python scripts/smoke_test.py

1. Generates the synthetic Norman-like dataset (scripts/create_test_resources/norman_toy.py).
2. Runs process_dataset, every control method and method, and the metric.
3. Checks the invariants below and exits non-zero if any fails.
4. Leaves the files in resources_test/, where the Viash component tests expect them.

The numbers are synthetic: they test the plumbing, not method performance.
"""
import json
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import anndata as ad
import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from _run_component import run_component  # noqa: E402

COMMON = ROOT / "resources_test/common/norman_toy"
TASK = ROOT / "resources_test/task_genetic_perturbation_prediction/norman_toy"
METHODS = ["control_methods/ground_truth", "control_methods/no_change",
           "methods/additive", "methods/linear_pca_adapted"]

failures = []


def check(cond, msg):
  print(f"  [{'PASS' if cond else 'FAIL'}] {msg}")
  if not cond:
    failures.append(msg)


def split(seed, protocol, outdir):
  outdir.mkdir(parents=True, exist_ok=True)
  f = {k: str(outdir / f"{k}.anndata.zarr") for k in ["train", "test", "solution"]}
  run_component("data_processors/process_dataset", {
    "input": str(COMMON / "dataset.anndata.zarr"), "output_train": f["train"],
    "output_test": f["test"], "output_solution": f["solution"],
    "seed": seed, "split_protocol": protocol, "min_cells": 1})
  return f


def main():
  for d in (COMMON, TASK):
    if d.exists():
      shutil.rmtree(d)
  COMMON.mkdir(parents=True)
  TASK.mkdir(parents=True)

  print("== 1. Synthetic dataset")
  subprocess.run([sys.executable, str(ROOT / "scripts/create_test_resources/norman_toy.py"),
                  str(COMMON / "dataset.anndata.zarr")], check=True, stdout=subprocess.DEVNULL)

  print("== 2. Data processing (split_protocol=ahlmann_eltze_2025, seed=1)")
  f = split(1, "ahlmann_eltze_2025", TASK)
  train, test, sol = (ad.read_zarr(f[k]) for k in ["train", "test", "solution"])

  print("== 3. Split checks")
  check(len(set(train.obs_names) & set(test.obs_names)) == 0, "train and test conditions are disjoint")
  check("ctrl" in train.obs_names, "control is in the training set")
  check((test.obs["perturbation_type"] == "double").all(), "test contains only double perturbations")
  check(list(sol.obs_names) == list(test.obs_names), "solution conditions match test conditions")
  check(list(sol.var_names) == list(test.var_names) == list(train.var_names), "gene order identical in train/test/solution")
  check(test.X is None, "test file carries no expression")
  n_doubles_total = 60
  n_train_doubles = int((train.obs["perturbation_type"] == "double").sum())
  check(n_train_doubles == n_doubles_total // 2, f"paper split: half of doubles in train ({n_train_doubles})")
  check(test.n_obs == (n_doubles_total - n_doubles_total // 2) // 2,
        f"paper split: half of remaining doubles in test ({test.n_obs})")
  f_again = split(1, "ahlmann_eltze_2025", ROOT / "output/smoke/seed1_again")
  check(list(ad.read_zarr(f_again["test"]).obs_names) == list(test.obs_names), "split is deterministic for a fixed seed")
  f_seed2 = split(2, "ahlmann_eltze_2025", ROOT / "output/smoke/seed2")
  check(list(ad.read_zarr(f_seed2["test"]).obs_names) != list(test.obs_names), "a different seed gives a different split")
  # Compare with the split logic copied verbatim from the paper's
  # benchmark/src/prepare_perturbation_data.py (norman_from_scfoundation branch)
  raw = ad.read_zarr(COMMON / "dataset.anndata.zarr")
  norm = lambda c: "+".join(sorted(g for g in c.split("+") if g != "ctrl"))
  for seed, fs in [(1, f), (2, f_seed2)]:
    np.random.seed(seed)
    conds = raw.obs['condition'].cat.remove_unused_categories().cat.categories.tolist()
    single_pert = [x for x in conds if 'ctrl' in x]
    double_pert = np.setdiff1d(conds, single_pert).tolist()
    double_training = np.random.choice(double_pert, size=len(double_pert) // 2, replace=False).tolist()
    double_test = np.setdiff1d(double_pert, double_training).tolist()
    double_test = np.random.choice(double_test, size=len(double_test) // 2, replace=False).tolist()
    ours_test = set(ad.read_zarr(fs["test"]).obs_names)
    ours_train = {c for c in ad.read_zarr(fs["train"]).obs_names if "+" in c}
    check(ours_test == {norm(x) for x in double_test} and ours_train == {norm(x) for x in double_training},
          f"seed {seed}: split identical to the paper's original split code")
  f_all = split(1, "all_remaining", ROOT / "output/smoke/all_remaining")
  t_all, tr_all = ad.read_zarr(f_all["test"]), ad.read_zarr(f_all["train"])
  check(not (set(t_all.obs_names) & set(tr_all.obs_names)), "all_remaining protocol: train/test disjoint")

  print("== 4. Methods and metric")
  scores = {}
  for m in METHODS:
    name = m.split("/")[-1]
    pred_path = str(ROOT / f"output/smoke/prediction_{name}.anndata.zarr")
    run_component(m, {"input_train": f["train"], "input_test": f["test"], "input_solution": f["solution"],
                      "output": pred_path, "pca_dim": 10, "ridge_penalty": 0.1})
    pred = ad.read_zarr(pred_path)
    check(pred.shape == sol.shape, f"{name}: prediction shape {pred.shape} == solution shape {sol.shape}")
    check(list(pred.obs_names) == list(sol.obs_names) and list(pred.var_names) == list(sol.var_names),
          f"{name}: prediction obs/var names match solution")
    check(np.isfinite(np.asarray(pred.X)).all(), f"{name}: predictions are finite")
    check(pred.uns.get("method_id") == name, f"{name}: uns['method_id'] set")
    score_path = str(ROOT / f"output/smoke/score_{name}.json")
    run_component("metrics/perturbation_metrics", {"input_solution": f["solution"], "input_prediction": pred_path,
                                                   "output": score_path, "n_top_genes": 1000})
    s = json.load(open(score_path))
    vals = dict(zip(s["metric_ids"], s["metric_values"]))
    check(all(np.isfinite(v) for v in vals.values()), f"{name}: all metric values finite")
    scores[name] = vals

  print("== 5. Metric sanity")
  gt = scores["ground_truth"]
  check(abs(gt["l2_top1000"]) < 1e-9, f"ground_truth L2 == 0 (got {gt['l2_top1000']:.2e})")
  check(abs(gt["pearson_delta_top1000"] - 1) < 1e-9, "ground_truth Pearson delta == 1")
  check(scores["no_change"]["pearson_delta_top1000"] == 0, "no_change Pearson delta == 0 (undefined -> 0)")
  check(scores["additive"]["l2_top1000"] < scores["no_change"]["l2_top1000"],
        "additive beats no_change on data simulated with additive effects")

  # Example files referenced by the API (used by the Viash component tests)
  shutil.rmtree(TASK / "prediction.anndata.zarr", ignore_errors=True)
  shutil.copytree(ROOT / "output/smoke/prediction_additive.anndata.zarr", TASK / "prediction.anndata.zarr")
  shutil.copy(ROOT / "output/smoke/score_additive.json", TASK / "score.json")

  print("\n== Synthetic results (seed 1, ahlmann_eltze_2025 split) — plumbing check only")
  print(f"{'method':<20}{'L2':>10}{'Pearson delta':>16}{'Pearson':>10}")
  for name, v in sorted(scores.items(), key=lambda kv: kv[1]["l2_top1000"]):
    print(f"{name:<20}{v['l2_top1000']:>10.3f}{v['pearson_delta_top1000']:>16.3f}{v['pearson_top1000']:>10.3f}")

  if failures:
    print(f"\nSMOKE TEST FAILED: {len(failures)} check(s) failed")
    sys.exit(1)
  print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
  main()
