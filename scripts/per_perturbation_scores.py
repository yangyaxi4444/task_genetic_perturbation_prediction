"""Per-perturbation scores from a finished local run (scripts/run_norman_local.py).

Writes results/per_perturbation_scores.csv with one row per (seed, method, perturbation):
l2, pearson, pearson_delta on the top-n control-expressed genes, defined exactly as in
perturbation_metrics (and in the paper's double_perturbation_analysis.Rmd).

    python scripts/per_perturbation_scores.py --run_dir output/norman
"""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


def rowwise_pearson(a, b):
  a = a - a.mean(axis=1, keepdims=True)
  b = b - b.mean(axis=1, keepdims=True)
  denom = np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
  with np.errstate(invalid="ignore", divide="ignore"):
    return (a * b).sum(axis=1) / denom


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--run_dir", default="output/norman")
  ap.add_argument("--n_top_genes", type=int, default=1000)
  ap.add_argument("--out", default="results/per_perturbation_scores.csv")
  args = ap.parse_args()

  rows = []
  for seed_dir in sorted(Path(args.run_dir).glob("seed_*")):
    seed = int(seed_dir.name.split("_")[1])
    sol = ad.read_zarr(seed_dir / "solution.anndata.zarr")
    top = sol.var["control_expr_rank"].values <= args.n_top_genes
    obs = np.asarray(sol.X, dtype=float)[:, top]
    ctrl = sol.var["control_mean"].values[top]
    for pred_path in sorted(seed_dir.glob("prediction_*.anndata.zarr")):
      method = pred_path.name[len("prediction_"):-len(".anndata.zarr")]
      pred = ad.read_zarr(pred_path)[sol.obs_names, sol.var_names]
      p = np.asarray(pred.X, dtype=float)[:, top]
      l2 = np.sqrt(((p - obs) ** 2).sum(axis=1))
      r = rowwise_pearson(p, obs)
      rd = rowwise_pearson(p - ctrl, obs - ctrl)
      for i, pert in enumerate(sol.obs_names):
        rows.append({"seed": seed, "method": method, "perturbation": pert,
                     "l2": l2[i], "pearson": r[i], "pearson_delta": rd[i]})
  out = pd.DataFrame(rows)
  Path(args.out).parent.mkdir(parents=True, exist_ok=True)
  out.to_csv(args.out, index=False)
  print(f"{len(out)} rows -> {args.out}")
  print(out.groupby("method")[["l2", "pearson", "pearson_delta"]].mean().round(3).to_string())


if __name__ == "__main__":
  main()
