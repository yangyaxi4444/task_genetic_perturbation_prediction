# Deviations from the original benchmark

Original: Ahlmann-Eltze, Huber & Anders (2025), *Nature Methods*, doi:10.1038/s41592-025-02772-6,
code: https://github.com/const-ae/linear_perturbation_prediction-Paper (double-perturbation setting, Norman 2019).

Each entry: what differs, why, and whether it can change results.

| ID | Area | Original | This port | Why | Can change results? |
|---|---|---|---|---|---|
| D1 | Data version | Norman as processed by scFoundation's fork of GEARS (figshare 44477939, `norman_from_scfoundation`) | Norman as processed by GEARS 0.1.2 (Harvard Dataverse file 6154020, `perturb_processed.h5ad`) | The scFoundation file needs the authors' forked GEARS (`new_data_process`) to preprocess; not reproduced yet | Yes: absolute values (gene set, normalisation, cells per condition). Rankings expected to hold |
| D2 | Split | `prepare_perturbation_data.py`: legacy `np.random.seed`, half of doubles to train, half of the rest to test, rest to val | Same procedure re-implemented; the val doubles are held out and unused | Val is only needed to tune deep models; none here | No (split verified identical to the original code on synthetic data, seeds 1–3) |
| D3 | Condition names | GEARS names (`A+ctrl`, `A+B`) | Normalised to sorted gene names (`A`, `A+B`) after the split | Readable ids; split is done on the raw names first | No |
| D4 | Linear model | `run_linear_pretrained_model.R` used for unseen **single** perturbations | `linear_pca_adapted`: same bilinear ridge fit, a double A+B embedded as G[A]+G[B]; PCA by NumPy SVD instead of `irlba` | The paper has no linear model for doubles; ours is an extension | Yes; it is **not** the paper's model and must not be reported as such |
| D5 | Undefined Pearson delta | NaN for no_change (constant prediction); the paper reports it as missing | Scored as 0 for `no_change` | Gives OP a negative-control value. **To do:** replace with a random control as `op-platform-reference` recommends; with the paper's NaN, OP cannot scale this metric | Scaled Pearson delta depends on this choice |
| D6 | Deep-learning methods | GEARS, scGPT, scFoundation, UCE, scBERT, Geneformer, CPA | Not ported yet | Time (hackathon); GPU needed | Port covers baselines only |
| D7 | Execution | Snakemake/R/Python scripts | Viash components; Docker tests pass; real-data numbers from a plain Python run of the same components; Nextflow `run_benchmark` not run yet | Time; Apple Silicon needs amd64 emulation for `openproblems/base_python:1` | No for values; provenance not yet via Nextflow trace |
| D8 | Blindness | (op-port-workflow asks ports to be blind to the paper's results) | Not blind: the paper's headline finding (additive ≥ deep models) and the analysis notebook (for metric definitions) were read during porting | The port started before the team workflow was adopted | Risk of confirmation bias; metrics and split were fixed before real-data results were seen |

## Cross-port split checks (D9–D11)

These are audit questions reconstructed from the port comparison notes. They describe what to verify, not measured disagreements with a particular version of another port. The other port's manifests were unavailable for this revision.

| ID | Decision | Reproduction check |
|---|---|---|
| D9 | Condition eligibility before sampling | Compare the raw condition list entering the split, including any Gene Ontology eligibility filter. Filtering after sampling can change membership even with a shared seed. Record excluded IDs and the filter stage. |
| D10 | Double-perturbation branch | Check the configured protocol. For the default Norman branch, compare sorted raw condition IDs and the legacy NumPy draws without replacement, first for training and then for test. The alternative `all_remaining` protocol is a separate setting. |
| D11 | Scoring population | Compare test IDs alone. In the default protocol, remaining validation doubles do not enter scoring. Report test ∪ validation separately if another run pools them. |

For each seed compare set differences in both directions before interpreting metric differences. A synthetic smoke test establishes parity on its fixture only. It cannot establish parity on a different input release.

## Comparison with the paper

`scripts/compare_with_paper.py` matches per-perturbation scores with the paper's source data (`source_data/perturbation_prediction.xlsx`, Panel A): r = 0.970 (L2), 0.947 (Pearson), 0.939 (Pearson delta) over the 93 shared held-out doubles. no_change and additive do not depend on the split, so values are averaged over seeds on both sides. Remaining differences are expected from D1.
