# Genetic perturbation prediction (Open Problems task)

An [Open Problems](https://openproblems.bio) task that ports the double-perturbation benchmark of

> Ahlmann-Eltze C, Huber W, Anders S. **Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines.** *Nature Methods* (2025). [doi:10.1038/s41592-025-02772-6](https://doi.org/10.1038/s41592-025-02772-6) · code: [const-ae/linear_perturbation_prediction-Paper](https://github.com/const-ae/linear_perturbation_prediction-Paper)

Built at SpaceHack 5.0 / BioHackathon Germany 2026, **Task 7: porting existing benchmarks to Open Problems**.

> **Status: work in progress.** All 6 components pass the Viash tests in Docker (17/17). On real Norman data the baselines reproduce the paper per perturbation (r 0.94–0.97). Not yet run through the Nextflow workflow; deep-learning methods not ported. See [What has and has not been tested](#what-has-and-has-not-been-tested).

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

## Results on real data (Norman 2019)

Norman 2019 as processed by GEARS (Harvard Dataverse file 6154020), the paper's split protocol, mean ± SD over seeds 1–5, top 1,000 control-expressed genes. Plain Python run of the same components (`scripts/run_norman_local.py`).

| method | L2 ↓ | Pearson delta ↑ | Pearson ↑ |
|---|---|---|---|
| ground_truth | 0.000 | 1.000 | 1.000 |
| additive | 2.628 ± 0.256 | 0.910 ± 0.009 | 0.993 ± 0.001 |
| linear_pca_adapted* | 4.171 ± 0.185 | 0.675 ± 0.034 | 0.984 ± 0.002 |
| no_change | 5.498 ± 0.231 | 0.000 | 0.971 ± 0.003 |

*Our adaptation to double perturbations, not the paper's model.

**Comparison with the paper** (`scripts/per_perturbation_scores.py`, then `scripts/compare_with_paper.py --paper_xlsx <paper repo>/source_data/perturbation_prediction.xlsx`): per perturbation, the port's no_change and additive scores correlate with the paper's at r = 0.970 (L2), 0.947 (Pearson) and 0.939 (Pearson delta) over the 93 shared held-out doubles, despite the different preprocessing of Norman (DEVIATIONS D1).

**Open Problems control scaling:** 0 of the port's 30 scores (2 methods × 5 seeds × 3 metrics) fall outside the no_change–ground_truth range. Of 120 candidate paper scores, 80 have defined controls (8 methods × 5 seeds × L2 and Pearson). **10/80** are outside the control range, all CPA (5 per metric). The other 40 are unscalable because no_change has undefined Pearson delta. The previous 10/120 used a zero substitute for that missing control. The port still uses this convention for its own 30 scores (D5). Plain Pearson has a very narrow control band (0.971–1.000), so small raw differences become large scaled ones.

![Port vs paper and OP QC](results/paper_vs_port.png)

## Smoke-test results (synthetic data only)

Synthetic data: 300 genes, 20 single perturbations and 60 doubles (30 train, 15 test, 15 held out). Doubles were simulated as additive effects plus sparse interactions. Split: `ahlmann_eltze_2025`, seed 1.

| method | L2 ↓ | Pearson delta ↑ | Pearson ↑ |
|---|---|---|---|
| ground_truth | 0.000 | 1.000 | 1.000 |
| additive | 6.549 | 0.927 | 0.974 |
| linear_pca_adapted | 13.857 | 0.714 | 0.895 |
| no_change | 20.470 | 0.000 | 0.756 |

These numbers show that the pipeline and metrics behave as expected. The data was simulated to be mostly additive, so they say **nothing** about how the methods perform on real data.

## What has and has not been tested

| | Status |
|---|---|
| `python scripts/smoke_test.py` (all invariants) | ✅ passed. Python 3.13.18 (fresh venv from `requirements.txt`) and macOS Python 3.9 (`anndata==0.10.9 "zarr<3" "pandas<2.3"`) |
| Split identical to the paper's split code (synthetic data, seeds 1 and 2 in the smoke test; also checked seed 3) | ✅ passed |
| `viash ns list`: all 8 configs parse | ✅ passed (Viash 0.9.7) |
| `viash test` native engine, `run_and_check_output.py`, all 6 components | ✅ passed |
| `viash test` with the Docker engine, all 6 components (`run_and_check_output`, `check_config` incl. URL checks) | ✅ passed 17/17 (Viash 0.9.7, Docker 29.10.1 on Apple Silicon with `DOCKER_DEFAULT_PLATFORM=linux/amd64`, since `openproblems/base_python:1` has no arm64 image) |
| `viash ns build --runner nextflow`: all 8 configs build | ✅ passed |
| `process_datasets` / `run_benchmark` Nextflow workflows | ❌ not run (Nextflow not installed) |
| Real Norman data, seeds 1–5 | ✅ run (plain Python, same components); compared with the paper per perturbation |

## Limitations and next steps

1. Run the Nextflow workflows (`src/workflows/process_datasets/test.sh`, `scripts/run_benchmark/run_test_local.sh`) so real-data scores carry Nextflow provenance.
2. Replace the 0 for no_change's Pearson delta with a random control (DEVIATIONS D5).
3. Use the scFoundation-processed Norman the paper's figure used (needs the authors' forked GEARS preprocessing; DEVIATIONS D1).
4. Upload test resources to LaminDB as other Open Problems tasks do; until then the inherited GitHub Actions test workflow will likely fail. CI has not been run.
5. Add a Norman loader to `openproblems-bio/datasets`.
6. Wrap GEARS / scGPT / CPA as methods (GPU); expect CPA to fall outside the control range.
7. Add the single-perturbation setting (Adamson, Replogle K562/RPE1) with the paper's exact linear model.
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
