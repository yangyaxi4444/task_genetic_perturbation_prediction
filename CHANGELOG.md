# task_genetic_perturbation_prediction 0.1.0 (unreleased)

## NEW FUNCTIONALITY

* Initial task, created from `openproblems-bio/task_template` at SpaceHack 5.0 / BioHackathon Germany 2026 (Task 7).
* `data_processors/process_dataset`: pseudobulk + the Norman split of Ahlmann-Eltze, Huber & Anders (2025) (`--split_protocol ahlmann_eltze_2025`), or all remaining doubles as test (`all_remaining`).
* `control_methods/no_change`, `control_methods/ground_truth`.
* `methods/additive`: the paper's additive baseline.
* `methods/linear_pca_adapted`: the paper's linear model adapted to double perturbations (not an exact reproduction).
* `metrics/perturbation_metrics`: L2, Pearson delta and Pearson on the top 1,000 control-expressed genes.
* `scripts/smoke_test.py`: end-to-end test on synthetic data with invariant checks.
* `scripts/create_resources/norman_local.py`, `scripts/run_norman_local.py`: run on a locally downloaded Norman file.
