import anndata as ad
import numpy as np

## VIASH START
par = {
  'input_train': 'resources_test/task_genetic_perturbation_prediction/norman_toy/train.anndata.zarr',
  'input_test': 'resources_test/task_genetic_perturbation_prediction/norman_toy/test.anndata.zarr',
  'input_solution': 'resources_test/task_genetic_perturbation_prediction/norman_toy/solution.anndata.zarr',
  'output': 'prediction.anndata.zarr',
}
meta = {'name': 'ground_truth'}
## VIASH END

test = ad.read_zarr(par['input_test'])
solution = ad.read_zarr(par['input_solution'])
solution = solution[test.obs_names, test.var_names]
ad.AnnData(
  X=np.asarray(solution.X), obs=test.obs[[]].copy(), var=test.var[[]].copy(),
  uns={'dataset_id': solution.uns['dataset_id'], 'normalization_id': solution.uns['normalization_id'],
       'method_id': meta['name']},
).write_zarr(par['output'])
