"""Run the full benchmark on a locally downloaded Norman file, without Docker or Viash.

    python scripts/run_norman_local.py --input path/to/file.h5ad --source scfoundation --seeds 1 2 3 4 5

Writes output/norman/<seed>/... and results/norman_results.csv, and prints a summary table.
See README ("Real data") for where to get the file.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from _run_component import run_component  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts" / "create_resources"))
from norman_local import convert  # noqa: E402

METHODS = ["control_methods/ground_truth", "control_methods/no_change",
           "methods/additive", "methods/linear_pca_adapted"]


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--input", required=True, help="Local Norman .h5ad (see README)")
  ap.add_argument("--source", choices=["scfoundation", "gears"], required=True)
  ap.add_argument("--split_protocol", default="ahlmann_eltze_2025",
                  choices=["ahlmann_eltze_2025", "all_remaining"])
  ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
  ap.add_argument("--out_dir", default="output/norman")
  args = ap.parse_args()

  out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
  dataset = out / "dataset.anndata.zarr"
  convert(args.input, args.source).write_zarr(dataset)

  rows = []
  for seed in args.seeds:
    d = out / f"seed_{seed}"; d.mkdir(exist_ok=True)
    f = {k: str(d / f"{k}.anndata.zarr") for k in ["train", "test", "solution"]}
    run_component("data_processors/process_dataset", {
      "input": str(dataset), "output_train": f["train"], "output_test": f["test"],
      "output_solution": f["solution"], "seed": seed,
      "split_protocol": args.split_protocol, "min_cells": 1})
    for m in METHODS:
      name = m.split("/")[-1]
      pred, score = str(d / f"prediction_{name}.anndata.zarr"), str(d / f"score_{name}.json")
      run_component(m, {"input_train": f["train"], "input_test": f["test"],
                        "input_solution": f["solution"], "output": pred,
                        "pca_dim": 10, "ridge_penalty": 0.1})
      run_component("metrics/perturbation_metrics", {
        "input_solution": f["solution"], "input_prediction": pred,
        "output": score, "n_top_genes": 1000})
      s = json.load(open(score))
      rows.append({"seed": seed, "method": name, **dict(zip(s["metric_ids"], s["metric_values"]))})

  res = pd.DataFrame(rows)
  Path("results").mkdir(exist_ok=True)
  res.to_csv("results/norman_results.csv", index=False)
  print(f"\n=== {args.source} Norman, {args.split_protocol}, seeds {args.seeds} (mean) ===")
  print(res.drop(columns="seed").groupby("method").mean().sort_values("l2_top1000").round(3).to_string())


if __name__ == "__main__":
  main()
