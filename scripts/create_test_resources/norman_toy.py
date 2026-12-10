"""Create a small synthetic Norman-like Perturb-seq dataset for component tests.

Doubles are generated as control + effect(A) + effect(B) + a genetic interaction term
on a random subset, so the additive baseline is strong but not perfect.
"""
import sys
import anndata as ad
import numpy as np
import pandas as pd

out = sys.argv[1] if len(sys.argv) > 1 else "resources_test/common/norman_toy/dataset.anndata.zarr"
rng = np.random.default_rng(42)
n_genes, n_targets, n_doubles, cells = 300, 20, 60, 25
genes = [f"G{i:03d}" for i in range(n_genes)]
targets = genes[:n_targets]
base = rng.gamma(2.0, 1.0, n_genes)
loadings = rng.normal(0, 1, (n_genes, 5))
effect = {t: loadings @ rng.normal(0, 0.4, 5) + np.where(np.arange(n_genes) == i, -base[i] * 0.8, 0)
          for i, t in enumerate(targets)}
pairs = set()
while len(pairs) < n_doubles:
  a, b = sorted(rng.choice(targets, 2, replace=False))
  pairs.add((a, b))
conds, means = ["ctrl"], [base]
for t in targets:
  conds.append(f"{t}+ctrl"); means.append(base + effect[t])
for a, b in sorted(pairs):
  inter = rng.normal(0, 0.6, n_genes) * (rng.random() < 0.4)
  conds.append(f"{a}+{b}"); means.append(base + effect[a] + effect[b] + inter)
X, obs = [], []
for c, m in zip(conds, means):
  n = cells * 4 if c == "ctrl" else cells
  X.append(np.clip(m + rng.normal(0, 0.5, (n, n_genes)), 0, None)); obs += [c] * n
adata = ad.AnnData(X=np.vstack(X), obs=pd.DataFrame({"condition": pd.Categorical(obs)}, index=[f"cell{i}" for i in range(len(obs))]),
                   var=pd.DataFrame(index=genes))
adata.uns.update(dataset_id="norman_toy", dataset_name="Norman toy (synthetic)",
                 dataset_summary="Synthetic Norman-like Perturb-seq screen for testing.",
                 dataset_description="Synthetic single and double CRISPRa perturbations with additive effects plus sparse genetic interactions.",
                 dataset_organism="homo_sapiens", normalization_id="log_cp10k")
adata.write_zarr(out)
print(adata)
