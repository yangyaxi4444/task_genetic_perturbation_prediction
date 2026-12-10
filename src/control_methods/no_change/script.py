import anndata as ad
import numpy as np

## VIASH START
par = {
  'input_train': 'resources_test/task_genetic_perturbation_prediction/norman_toy/train.anndata.zarr',
  'input_test': 'resources_test/task_genetic_perturbation_prediction/norman_toy/test.anndata.zarr',
  'input_solution': 'resources_test/task_genetic_perturbation_prediction/norman_toy/solution.anndata.zarr',
  'output': 'prediction.anndata.zarr',
}
meta = {'name': 'no_change'}
## VIASH END

train = ad.read_zarr(par['input_train'])
test = ad.read_zarr(par['input_test'])
control = np.asarray(train[train.obs_names == "ctrl"].X)[0]
pred = np.tile(control, (test.n_obs, 1))
ad.AnnData(
  X=pred, obs=test.obs[[]].copy(), var=test.var[[]].copy(),
  uns={'dataset_id': train.uns['dataset_id'], 'normalization_id': train.uns['normalization_id'],
       'method_id': meta['name']},
).write_zarr(par['output'])
