# Privacy-Preserving Attack Detection for LLM Agent Tool-Call Traffic via Federated Learning and Differential Privacy

Code for the article of the same title (Zavrak, *Machine Learning*, under review). The article describes the
detector, the experiments and the results; this file only explains how to run the code.

## Layout

- `detector/`: base detector code (session loading, features, models) and the RAS-Eval download
- `experiments/`: training, privacy attacks, tuning, merges, tables and figures
- `config/`: frozen outer folds (`outer_folds.json`) and frozen tuning design (`tuning_registry.json`)

Run every command from the repository root. Scripts write to `data/`, `cache/`, `results/`, `results_5seeds/`,
`results_e5full/`, `reports/`, `reports_5seed/` and `figures/`.

## Requirements

macOS on Apple silicon, CPU only (all reported runs used an Apple M1 Max), Python 3.12, `git`, and the "Times New
Roman" font for the figures. Set the two environment variables in every shell.

```
python -m pip install -r requirements.txt
export USE_TF=0 TRANSFORMERS_NO_TF=1
```

## Data and encoding cache

Download RAS-Eval (RAS-Eval-v1 at commit 977c528) and build the SBERT encoding cache:

```
python detector/download_datasets.py --dataset ras_eval
python experiments/_cache.py
```

The scripts stop unless the cache MD5 is `8001ab600358da65d39471e610f6a1a9`. A cache rebuilt on other hardware or
library builds can differ slightly; `export PAPER2_ALLOW_REBUILT_CACHE=1` accepts it, and results then match the
article only approximately. The first accepted cache is recorded in `accepted_cache.md5` and runs with any other
cache stop. Do not replace the cache while runs are in progress.

Each result row records a digest of the training code that produced it, and the merge and analysis scripts check it.
Regenerate all results with this code and do not mix in results from other versions.

## Reproduction

In the commands, `<b>` is a budget (`inf`, `clip`, `8`, `4`, `2`, `1`, `0.5`); "for each" means one call per value.

### 1. Privacy attacks (Tables 3 to 6)

Table 3, for `--arch mlp` and `--arch sage`:

```
python experiments/mi_permutation_test.py --arch mlp --mode content --pooled --out results/e1a_v2
```

Table 4, for `--arch mlp` with `--eps` inf, 1, 4, 8 and `--arch sage_dense` with `--eps` inf, 4; the 300-epoch rows
for `--arch mlp` with `--eps` inf, 4; then the analysis:

```
python experiments/lira_train.py --arch mlp --eps 4 --models 64 --epochs 50 --expect-torch 2.12.0 --out results/lira
python experiments/lira_train.py --arch mlp --eps 4 --models 64 --epochs 300 --lr 2e-3 --expect-torch 2.12.0 --out results/lira_tuned
python experiments/lira_analyze.py results/lira/lira_*_eps*.json > results/lira/lira_report_full.txt
python experiments/lira_analyze.py results/lira_tuned/lira_*_eps*.json > results/lira_tuned/lira_report_full.txt
```

Table 5 (the first command prints the table) and Table 6:

```
python experiments/e1b.py --out results/e1b.json
python experiments/e1b_prior_baseline.py --saved results/e1b.json --out results/e1b_prior_baseline.json
python experiments/e1c_gradient_inversion.py --seeds 7 42 123 --fold 0 --batch-sizes 1 2 4 8 16 64 --trials 20 --ig-trials 5 --ig-steps 1000 --ig-lr 0.01 --ig-sigma-ref-eps 4.0 --hidden-dim 128 --clip 1.0 --out results/e1c_gradient_inversion.json
```

Table 3 reports `p_value_two_sided_mc` from the E1a output files.

### 2. Detection, seeds 7, 42, 123

Tables 2 and 7, for `--arch mlp` and `--arch sage_dense`; then the 300-epoch column for each `<b>`:

```
python experiments/dp_supervised.py --arch mlp --mode content --pooled --raw-dir data/raw/ras_eval --epsilons clip 0.5 1 2 4 8 inf --seeds 7 42 123 --epochs 50 --batch-size 64 --lr 1e-3 --hidden-dim 128 --delta 1e-5 --max-grad-norm 1.0 --accountant prv --out results
python experiments/dp_supervised.py --arch mlp --mode content --pooled --raw-dir data/raw/ras_eval --epsilons <b> --seeds 7 42 123 --epochs 300 --batch-size 64 --lr 2e-3 --hidden-dim 128 --delta 1e-5 --max-grad-norm 1.0 --accountant prv --expect-torch 2.12.0 --out results/e2_tuned/eps<b>
```

Tables 8 and 9 at N = 4, for `--arch mlp` and `--arch sage_dense`; at N = 8 and 16 (MLP), the same command for each
`<b>` with `--n-hosts <N> --target-epsilons <b> --out results/fl_E4_N<N>/eps<b>`; isolated hosts:

```
python experiments/fedavg.py --arch mlp --mode content --pooled --partition task --n-hosts 4 --rounds 50 --local-epochs 1 --batch-size 64 --lr 1e-3 --target-epsilons clip 0.5 1 2 4 8 inf --delta 1e-5 --max-grad-norm 1.0 --accountant prv --eps-every 5 --val-cohort per_host --seeds 7 42 123 --out results/fl_E4
python experiments/local_only.py --arch mlp --mode content --pooled --partition task --n-hosts 4 8 16 --rounds 50 --local-epochs 1 --batch-size 64 --lr 1e-3 --seeds 7 42 123 --out results/local_only
```

Table 9, 100-round block, for each `<b>` and N in 4, 8, 16 (`--out` directories `fl_E4_tuned`, `fl_E4_tuned_N8`,
`fl_E4_tuned_N16`):

```
python experiments/fedavg.py --arch mlp --mode content --pooled --partition task --n-hosts 4 --rounds 100 --lr 1e-2 --target-epsilons <b> --seeds 7 42 123 --out results/fl_E4_tuned/eps<b>
```

Table 10: budgets inf, 8, 4 for `--partition task` and `--partition random` (same `--out`); budgets clip, 2, 1, 0.5
for each `<b>`, each seed `<s>` in 7, 42, 123, 456, 789 and both partitions; heterogeneity for `--scheme` tool,
dirichlet, noise:

```
python experiments/fedavg.py --arch mlp --mode content --pooled --partition task --n-hosts 8 --rounds 50 --lr 1e-3 --target-epsilons inf 4 8 --val-cohort common --seeds 7 42 123 --out results/fl_E5
python experiments/fedavg.py --arch mlp --mode content --pooled --partition task --n-hosts 8 --rounds 50 --lr 1e-3 --target-epsilons <b> --val-cohort common --seeds <s> --out results/e5_more_budgets/eps<b>_s<s>
python experiments/fl_S3.py --scheme tool --seeds 7 42 123 --target-epsilons inf 4 --rounds 50 --out results/fl_S3
```

Table C1 for each `<b>`; the tuned isolated hosts of Figure 2 for `<b>` in 4, 8; the host-side overhead:

```
python experiments/local_only_dp.py --arch mlp --mode content --pooled --partition task --target-epsilons <b> --n-hosts 4 8 16 --rounds 50 --local-epochs 1 --batch-size 64 --lr 1e-3 --delta 1e-5 --accountant prv --seeds 7 42 123 --out results/local_only_dp/eps<b>
python experiments/local_only_dp.py --arch mlp --mode content --pooled --partition task --target-epsilons <b> --n-hosts 4 8 16 --rounds 100 --local-epochs 1 --batch-size 64 --lr 1e-2 --delta 1e-5 --accountant prv --seeds 7 42 123 --out results/local_only_dp_lr1e-2_e100/eps<b>
python experiments/s2_overhead.py --out results/s2_overhead.json
```

### 3. Detection, seeds 456 and 789

Repeat the step 2 commands for the 31 files listed in `MANIFEST` of `experiments/merge_seeds.py`, with
`--seeds 456 789` and `--out` under `results/seeds_456_789/` (for example `--out results/seeds_456_789` for
`dp_supervised.py` and `--out results/seeds_456_789/fl_S3` for `fl_S3.py`). The added Table 10 budgets already
cover all five seeds.

### 4. Hyperparameter tuning (Tables B1, B2)

Batch-size screen and reused cells, for each batch `<B>` in 64, 256 and epochs `<E>` in 25, 50, 100; off-grid
cells for (`<lr>`, `<E>`) in (3e-3, 150), (8e-3, 50), (8e-3, 100), (3e-2, 100), with the learning rate written as
shown in the folder name:

```
python experiments/dp_supervised.py --arch mlp --mode content --pooled --raw-dir data/raw/ras_eval --epsilons 4 --seeds 7 42 123 --epochs <E> --batch-size <B> --lr 1e-3 --delta 1e-5 --max-grad-norm 1.0 --accountant prv --val-split task --expect-torch 2.12.0 --out results/tune/b<B>_e<E>
python experiments/dp_supervised.py --arch mlp --mode content --pooled --raw-dir data/raw/ras_eval --epsilons 4 --seeds 7 42 123 --epochs <E> --batch-size 64 --lr <lr> --delta 1e-5 --max-grad-norm 1.0 --accountant prv --val-split task --expect-torch 2.12.0 --out results/tune_ext/lr<lr>_C1.0_e<E>
```

Main grids, selection and completion. If a selector lists pending cells, run
`python experiments/run_tuning_queue.py --machine mac --from-manifest <manifest>` and rerun the selector until both
manifests are final.

```
python experiments/run_tuning_queue.py --machine mac --workers 5 --threads 2 --kind all
mkdir -p results/selection
python experiments/tune_select_central.py results --manifest results/selection/central_manifest_mac.json
python experiments/fl_tune_select.py results --manifest results/selection/fl_manifest_mac.json
python experiments/complete_grid.py
```

Isolated-host grid for the equal-tuning comparison, for each `<lr>` in 1e-3, 3e-3, 1e-2 and `<E>` in 50, 100:

```
python experiments/local_only_dp_val.py --arch mlp --mode content --pooled --partition task --target-epsilons 4 --n-hosts 4 --rounds <E> --local-epochs 1 --batch-size 64 --lr <lr> --delta 1e-5 --accountant prv --seeds 7 42 123 --out results/local_only_dp_grid/lr<lr>_e<E>/eps4
```

### 5. Merge

```
python experiments/merge_seeds.py
python experiments/merge_e5_budgets.py
```

### 6. Tables

In order: Tables 7 to 10, C1, E1 and E2 (cell keys `B3|` = Table C1, `D4|` = Table E1, `D5|` = Table E2); Tables 2
and 6 and the exploratory cells of Tables 7 and 9; the FedAvg curves; the paired contrasts; Table F1 and the
Figure D1 traces; the Table 10 heterogeneity rows; Tables B1 and B2; the batch-size screen; the tuned and planned
centralized curves; the equal-tuning comparison.

```
mkdir -p reports reports_5seed
python experiments/tables_5seed.py --seeds 7 42 123 456 789 --root results_e5full --e5-all --json reports_5seed/tables_5seed.json > reports_5seed/tables_5seed.txt
python experiments/tables_2_6_exploratory.py > reports/tables_2_6_exploratory.txt
python experiments/fl_curves.py results_5seeds --five-seed > reports_5seed/FL_curves_5seed_mac.txt
python experiments/fl_curves.py results > reports/FL_curves_mac.txt
python experiments/contrasts.py --root results_e5full --seeds 7 42 123 456 789 --e5-all --json reports_5seed/contrasts.json > reports_5seed/contrasts.txt
python experiments/small_analyses.py reports_5seed/small_analyses_e5full --five-seed reports_5seed/FL_curves_5seed_mac.txt --e5-all > reports_5seed/small_analyses_e5full_mac.txt
python experiments/s3_analyze.py --five-seed --json reports_5seed/S3_5seed.json > reports_5seed/S3_5seed.txt
python experiments/grid_tables.py results > reports/grid_tables_mac.txt
python experiments/tune_screen.py results/tune > reports/tune_screen_mac.txt
python experiments/e2_tuned_compare.py results > reports/E2_tuned_vs_planned_mac.txt
python experiments/equal_tuning.py results > reports/equal_tuning_mac.txt
```

### 7. Figures

Figure 2, then Figure D1 (`figures/fig_e5_convergence_7panel.pdf`) and the Table B1/B2 LaTeX. Table 1 and
Figure 1 are not generated by code.

```
mkdir -p figures
python experiments/fig_privacy_utility.py figures/figure2.pdf --five-seed
python experiments/appendix.py figures/appendix_grids.tex figures/fig_e5_convergence_3panel.pdf reports_5seed/small_analyses_e5full/E5_convergence_traces.csv --seven-panel figures/fig_e5_convergence_7panel.pdf
```

## License

MIT (see `LICENSE`).
