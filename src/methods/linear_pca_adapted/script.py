import anndata as ad
import numpy as np

## VIASH START
par = {
  'input_train': 'resources_test/task_genetic_perturbation_prediction/norman_toy/train.anndata.zarr',
  'input_test': 'resources_test/task_genetic_perturbation_prediction/norman_toy/test.anndata.zarr',
  'output': 'prediction.anndata.zarr',
  'pca_dim': 10,
  'ridge_penalty': 0.1,
}
meta = {'name': 'linear_pca_adapted'}
## VIASH END

train = ad.read_zarr(par['input_train'])
test = ad.read_zarr(par['input_test'])
genes = np.asarray(train.var_names)
gene_idx = {g: i for i, g in enumerate(genes)}

X = np.asarray(train.X, dtype=float)           # conditions x genes
control = X[train.obs_names == "ctrl"][0]
expr = X.T                                       # genes x conditions

# Gene embedding: PCA with genes as observations (prcomp_irlba(assay(train)) in the R code)
k = min(par['pca_dim'], min(expr.shape) - 1)
centered = expr - expr.mean(axis=0, keepdims=True)
U, S, _ = np.linalg.svd(centered, full_matrices=False)
G = U[:, :k] * S[:k]                             # genes x k

def pert_embedding(targets):
  vec = np.zeros(k)
  if targets in ("", "ctrl"):
    return vec
  for g in str(targets).split("+"):
    if g in gene_idx:
      vec += G[gene_idx[g]]
  return vec

# Training targets: change from control, for all training conditions (including ctrl = 0)
Y = (X - control).T                              # genes x conditions
P = np.stack([pert_embedding(t) for t in train.obs["targets"]], axis=1)  # k x conditions

center = Y.mean(axis=1, keepdims=True)
Yc = Y - center
lam = par['ridge_penalty']
A_inv = np.linalg.solve(G.T @ G + lam * np.eye(k), G.T)      # k x genes
B_inv = np.linalg.solve(P @ P.T + lam * np.eye(k), P).T      # conditions x k
W = A_inv @ Yc @ B_inv                                        # k x k

P_test = np.stack([pert_embedding(t) for t in test.obs["targets"]], axis=1)
pred = (G @ W @ P_test + center).T + control                  # test conditions x genes

ad.AnnData(
  X=pred, obs=test.obs[[]].copy(), var=test.var[[]].copy(),
  uns={'dataset_id': train.uns['dataset_id'], 'normalization_id': train.uns['normalization_id'],
       'method_id': meta['name']},
).write_zarr(par['output'])
