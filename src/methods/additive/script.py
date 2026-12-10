import anndata as ad
import numpy as np

## VIASH START
par = {
  'input_train': 'resources_test/task_genetic_perturbation_prediction/norman_toy/train.anndata.zarr',
  'input_test': 'resources_test/task_genetic_perturbation_prediction/norman_toy/test.anndata.zarr',
  'output': 'prediction.anndata.zarr',
}
meta = {'name': 'additive'}
## VIASH END

train = ad.read_zarr(par['input_train'])
test = ad.read_zarr(par['input_test'])
X = np.asarray(train.X)
lookup = dict(zip(train.obs_names, X))
control = lookup["ctrl"]

preds = []
n_missing = 0
for targets in test.obs["targets"]:
  pred = control.copy()
  for g in str(targets).split("+"):
    if g in lookup:
      pred += lookup[g] - control
    else:
      n_missing += 1  # unseen single perturbation: assume no effect
  preds.append(pred)
if n_missing:
  print(f"Warning: {n_missing} single perturbations not in training data, assumed no effect", flush=True)

ad.AnnData(
  X=np.vstack(preds), obs=test.obs[[]].copy(), var=test.var[[]].copy(),
  uns={'dataset_id': train.uns['dataset_id'], 'normalization_id': train.uns['normalization_id'],
       'method_id': meta['name']},
).write_zarr(par['output'])
