# Genetic perturbation prediction (Open Problems task)

An [Open Problems](https://openproblems.bio) task that ports the double-perturbation benchmark of

> Ahlmann-Eltze C, Huber W, Anders S. **Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines.** *Nature Methods* (2025). [doi:10.1038/s41592-025-02772-6](https://doi.org/10.1038/s41592-025-02772-6) · code: [const-ae/linear_perturbation_prediction-Paper](https://github.com/const-ae/linear_perturbation_prediction-Paper)

Built at SpaceHack 5.0 / BioHackathon Germany 2026, **Task 7: porting existing benchmarks to Open Problems**.

> **Status: work in progress.** The pipeline runs end to end on synthetic data and its Viash components pass their tests with the native engine. It has **not** been run on real data, in Docker, or through Nextflow yet. See [What has and has not been tested](#what-has-and-has-not-been-tested).

## Scientific objective

The paper found that none of the deep-learning models it tested (GEARS, scGPT, scFoundation, UCE, scBERT, Geneformer, CPA) predicted the expression effects of unseen **double** gene perturbations better than an **additive** baseline: control plus the sum of the two single-perturbation effects.

This task turns that comparison into a living benchmark. New perturbation predictors and foundation models can be scored against the same simple baselines, on the same splits and metrics.

## Benchmark design

| | |
|---|---|
| **Dataset** | Norman et al. 2019 (K562 CRISPRa, single and double perturbations; GSE133344). The paper used the scFoundation-processed version. |
| **Input to methods** | Pseudobulk (mean log-normalised expression per condition) of control, all single perturbations and the training doubles; the names of the test doubles. |
| **Output** | Predicted pseudobulk expression for each test double. |
| **Split** (`--split_protocol ahlmann_eltze_2025`, default) | Re-implements `prepare_perturbation_data.py` (Norman branch): `np.random.seed(seed)`. Train = all singles + a random half of the doubles. Test = a random half of the remaining doubles. The rest is held out and unused. The paper used seeds 1 to 5. |
| **Metrics** (top 1,000 genes by control expression) | `l2_top1000`: L2 distance between prediction and observation (the paper's main metric). `pearson_delta_top1000`: correlation of predicted vs observed change from control. `pearson_top1000`: correlation on raw expression, inflated by baseline expression and reported for reference only. Each is averaged over test perturbations. |

### Components

| Component | Type | Relation to the paper |
|---|---|---|
| `data_processors/process_dataset` | data processor | Split re-implemented. On synthetic data it gives a split **identical** to the paper's code for the seeds tested (checked in the smoke test). |
| `control_methods/ground_truth` | positive control | Equivalent to the paper's ground truth. |
| `control_methods/no_change` | negative control | The paper's "No Change" baseline. |
| `methods/additive` | method | The paper's additive baseline (`run_additive_model.py`). |
| `methods/linear_pca_adapted` | method | **Adapted, not an exact reproduction.** See below. |
| `metrics/perturbation_metrics` | metric | Same definitions as `notebooks/double_perturbation_analysis.Rmd`. |

### `linear_pca_adapted` is not the paper's model

The paper's linear model (`run_linear_pretrained_model.R`, `solve_y_axb`) was evaluated on unseen **single** perturbations (Adamson, Replogle). For **double** perturbations the paper compared against only two baselines: no change and additive.

`linear_pca_adapted` keeps the paper's bilinear ridge fit: PCA gene embedding from the training data, 10 PCs, ridge penalty 0.1. To apply it to doubles we made several changes of our own:

- A double A+B is embedded as the sum of its genes' embeddings, G[A] + G[B].
- The PCA uses NumPy's SVD instead of `irlba`.
- The training matrix includes the training doubles.

Do not report its scores as the paper's linear model.

## Quickstart

```bash
git clone --recurse-submodules <this repo>
cd task_genetic_perturbation_prediction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/smoke_test.py          # one command, about 1 min, no Docker or Viash needed
```

The smoke test does the following:

1. Generates a synthetic Norman-like dataset.
2. Runs every component.
3. Checks these invariants and exits non-zero if any fails:
   - train and test are disjoint;
   - the split is identical to the paper's original split code;
   - the split is deterministic per seed;
   - prediction and solution dimensions and names match;
   - predictions and all metric values are finite;
   - ground-truth L2 = 0 and Pearson delta = 1.
4. Writes the test resources that the Viash tests use to `resources_test/`.

### Viash component tests

These need [Viash](https://viash.io) 0.9.7 and Java. Run the smoke test first, so that `resources_test/` exists.

```bash
pip install -r requirements-test.txt
# without Docker:
viash ns test --engine native -c '.engines += {type: "native"}'
# with Docker (the intended setup; not yet tested):
viash ns test --parallel
```

### Real data (Norman)

The data has to be downloaded by hand. Either source works:

- **scFoundation version** (used for the paper's figure): figshare file [44477939](https://figshare.com/ndownloader/files/44477939). Unzip it and use `scFoundation/GEARS/data/gse133344_k562gi_oe_pert227_84986_19264_withtotalcount.h5ad`.
- **GEARS version**: `pip install -r requirements-norman.txt`, then `from gears import PertData; PertData("data").load("norman")`. This writes `data/norman/perturb_processed.h5ad`.

```bash
python scripts/run_norman_local.py --input <file.h5ad> --source scfoundation --seeds 1 2 3 4 5
# -> results/norman_results.csv + summary table
# or, to only create the Open Problems common dataset:
python scripts/create_resources/norman_local.py --input <file.h5ad> --source scfoundation \
    --output resources/datasets/norman/dataset.anndata.zarr
```

## Smoke-test results (synthetic data only)

Synthetic data: 300 genes, 20 single perturbations and 60 doubles (30 train, 15 test, 15 held out). Doubles were simulated as additive effects plus sparse interactions. Split: `ahlmann_eltze_2025`, seed 1.

| method | L2 ↓ | Pearson delta ↑ | Pearson ↑ |
|---|---|---|---|
| ground_truth | 0.000 | 1.000 | 1.000 |
| additive | 6.549 | 0.927 | 0.974 |
| linear_pca_adapted | 13.857 | 0.714 | 0.895 |
| no_change | 20.470 | 0.000 | 0.756 |

These numbers show that the pipeline and metrics behave as expected. The data was simulated to be mostly additive, so they say **nothing** about how the methods perform on real data. **No real-data results have been produced yet.**

## What has and has not been tested

| | Status |
|---|---|
| `python scripts/smoke_test.py` (all invariants) | ✅ passed. Python 3.13.18, fresh venv from `requirements.txt` |
| Split identical to the paper's split code (synthetic data, seeds 1 and 2 in the smoke test; also checked seed 3) | ✅ passed |
| `viash ns list`: all 8 configs parse | ✅ passed (Viash 0.9.7) |
| `viash test` native engine, `run_and_check_output.py`, all 6 components | ✅ passed |
| `check_config.py` for the 5 components that have it | ⚠️ All checks pass **except URL reachability**, which could not run in the build environment (no network access to github.com/doi.org); it was skipped. **Known issue:** the two control methods use the task's own repository link from `_viash.yaml` (`github.com/openproblems-bio/task_genetic_perturbation_prediction`), which does not exist yet. This check will fail until the repo is created under that name or `links` in `_viash.yaml` is changed. |
| `viash ns build --runner nextflow`: all 8 configs build | ✅ passed |
| `viash test` with the Docker engine | ❌ not run (no Docker daemon available) |
| `process_datasets` / `run_benchmark` Nextflow workflows | ❌ not run (Nextflow not installed) |
| Real Norman data | ❌ not run (data hosts not reachable from the build environment) |

## Limitations and next steps

1. Create the GitHub repo (or point `links.repository` / `links.issue_tracker` in `_viash.yaml` to the real one) so `check_config.py` URL checks can pass.
2. **Run on real Norman data**, seeds 1 to 5, and compare additive vs no change with the paper's Fig. 1.
3. Run the component tests in Docker, and the Nextflow workflows (`src/workflows/process_datasets/test.sh`, `scripts/run_benchmark/run_test_local.sh`).
4. Upload test resources to LaminDB as other Open Problems tasks do. They are currently regenerated locally by `scripts/smoke_test.py`. Until then, the GitHub Actions test workflow (`.github/workflows/test.yaml`, inherited from the template) will likely fail, because it expects downloadable test resources. CI has not been run.
5. Add a Norman loader to `openproblems-bio/datasets`.
6. Add the single-perturbation setting (Adamson, Replogle K562/RPE1) with the paper's exact linear model.
7. Wrap GEARS / scGPT as methods (GPU).
8. Replace the template `thumbnail.svg`; add author ORCID/GitHub.

## Repository layout

```
src/api/                 file formats and component interfaces
src/data_processors/     process_dataset
src/control_methods/     no_change, ground_truth
src/methods/             additive, linear_pca_adapted
src/metrics/             perturbation_metrics
src/workflows/           process_datasets, run_benchmark (Nextflow)
scripts/smoke_test.py    end-to-end test on synthetic data
scripts/create_test_resources/norman_toy.py
scripts/create_resources/norman_local.py
scripts/run_norman_local.py
common/                  git submodule: openproblems-bio/common_resources @ 223fd56
```

## References

- Ahlmann-Eltze C, Huber W, Anders S (2025). *Nature Methods*. doi:10.1038/s41592-025-02772-6
- Norman TM et al. (2019). Exploring genetic interaction manifolds constructed from rich single-cell phenotypes. *Science* 365:786–793. doi:10.1126/science.aax4438
