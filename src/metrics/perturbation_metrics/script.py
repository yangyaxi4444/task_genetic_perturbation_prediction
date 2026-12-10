import json
import anndata as ad
import numpy as np

## VIASH START
par = {
  'input_solution': 'resources_test/task_genetic_perturbation_prediction/norman_toy/solution.anndata.zarr',
  'input_prediction': 'resources_test/task_genetic_perturbation_prediction/norman_toy/prediction.anndata.zarr',
  'output': 'score.json',
  'n_top_genes': 1000,
}
meta = {'name': 'perturbation_metrics'}
## VIASH END

solution = ad.read_zarr(par['input_solution'])
prediction = ad.read_zarr(par['input_prediction'])
assert set(prediction.obs_names) == set(solution.obs_names), "Predicted conditions do not match solution"
assert set(prediction.var_names) == set(solution.var_names), "Predicted genes do not match solution"
prediction = prediction[solution.obs_names, solution.var_names]

top = solution.var["control_expr_rank"].values <= par['n_top_genes']
obs = np.asarray(solution.X, dtype=float)[:, top]
pred = np.asarray(prediction.X, dtype=float)[:, top]
ctrl = solution.var["control_mean"].values[top]

def rowwise_pearson(a, b):
  a = a - a.mean(axis=1, keepdims=True)
  b = b - b.mean(axis=1, keepdims=True)
  denom = np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
  with np.errstate(invalid="ignore", divide="ignore"):
    return (a * b).sum(axis=1) / denom

l2 = float(np.mean(np.sqrt(((pred - obs) ** 2).sum(axis=1))))
# A prediction with zero change has undefined correlation; score it as 0 (no information)
pd_delta = rowwise_pearson(pred - ctrl, obs - ctrl)
pearson_delta = float(np.mean(np.nan_to_num(pd_delta, nan=0.0)))
pearson = float(np.mean(np.nan_to_num(rowwise_pearson(pred, obs), nan=0.0)))

metric_ids = ["l2_top1000", "pearson_delta_top1000", "pearson_top1000"]
metric_values = [l2, pearson_delta, pearson]
for k, v in zip(metric_ids, metric_values):
  print(f"  {k}: {v:.4f}", flush=True)

with open(par['output'], 'w') as f:
  json.dump({
    'dataset_id': prediction.uns['dataset_id'],
    'normalization_id': prediction.uns['normalization_id'],
    'method_id': prediction.uns['method_id'],
    'metric_ids': metric_ids,
    'metric_values': metric_values,
  }, f, indent=2)
