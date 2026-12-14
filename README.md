# Code for: Privacy-Preserving Attack Detection for LLM Agent Tool-Call Traffic via Federated Learning and Differential Privacy

## What this reproduces

This is the code for the manuscript: a privacy-utility measurement study of a content-aware attack
detector for MCP agent tool-call traffic (an MLP over pooled node features and a dense GraphSAGE
over the session graph, both reused from the base detector code (Zavrak, 2026, arXiv:2605.11053)),
trained on RAS-Eval under centralized DP-SGD, under FedAvg across simulated hosts, and under FedAvg
with per-host DP-SGD, and attacked to measure leakage. Hosts are simulated by partitioning RAS-Eval
across N in {4, 8, 16} by task (`target_index`); secure aggregation is simulated (plaintext
parameter averaging, with each host's realized training-set size visible to the aggregator). The
code covers the leakage experiments (E1a shadow / LiRA membership inference, E1b retrieval-based
embedding inversion, E1c gradient inversion), the detection-utility experiments (E2 centralized
DP-SGD, E3 FedAvg without DP plus local-only baselines, E4 FedAvg with per-host DP-SGD, E5 task
versus random partition and S3 heterogeneity), the host-side cost measurement, the complete DP
tuning grids, and the merge and analysis pipeline. All reported numbers are the Apple M1 Max (CPU)
runs.

### Scope of this package

This package contains the source code (the Python scripts under `paper2/scripts/` named in this
README, plus the base detector code's `scripts/graph_supervised.py` and
`scripts/download_datasets.py`), this file, the MIT `LICENSE`, `paper2/requirements_R1.txt`, and two configuration
files: the frozen outer folds `paper2/splits/outer_folds.json` and the frozen tuning design
`paper2/tuning_registry_R1.json`. It does not contain result files or the SBERT encoding cache. This
README therefore describes the output files as the paths each script *writes*. The route below
reproduces the computational outputs of the manuscript: every reported number of Tables 2 to 10 and
of the appendix tables, and Figures 2 and D1. The AUROC means and sample SDs of Tables 7 to 10, the
operating points of Table E1 and the average precision of Table E2 are computed by
`tables_5seed_R1.py`; Table 6 and the exploratory cells of Tables 7 and 9 are printed by
`tables_2_6_exploratory_R1.py`. Not produced by code: Table 1 and Figure 1 (authored manuscript
content) and the LaTeX typesetting of the tables.

All commands are run from the **project root** (the top level of the repository) unless stated
otherwise. `paper2/` is the folder name of this code within the repository, and the scripts assume
that layout: they reference paths such as `paper2/scripts/`, `paper2/splits/`, and the base detector
code's `scripts/` relative to the project root. Output paths match the `out` arguments the scripts
use.

### Regenerate everything with this code; do not mix code versions

Every reported number must be regenerated from scratch with the code in this release. Do not mix
results produced by this code with results produced by any other version of the scripts. The
federated, local-only, S3 and LiRA trainers write a SHA-1 digest of their own source files
(`SOURCES` in each trainer) on every row; the centralized E2 trainer `dp_supervised.py` writes none,
and the merge refuses a digest on E2 rows. The checks are per trainer family: `merge_seeds_R1.py`
requires the same digest in the old and new rows of each file, `merge_e5_budgets_R1.py` requires one
digest across all E5 rows it merges, `r1_c2_c3.py` requires one digest per FL file, and
`fl_curves_R1.py`, `s3_analyze.py`, `equal_tuning_R1.py` and `fl_tune_select.py` compare each row's
digest with the digest of the current sources of its family.
Because the digest is computed from the source bytes, rows produced by a different copy of the
scripts carry a different digest and these checks stop.

## Platform requirement (macOS)

The reported runs and the full reproduction route require **macOS** (Apple silicon). Two steps
enforce this and have no portable fallback in this package:

- `complete_grid_R1.py` (grid completion) aborts unless the platform is Darwin with the recorded
  CPU PyTorch build and no CUDA.
- `merge_e5_budgets_R1.py` (the seven-setting E5 merge) publishes its output with the macOS
  `renamex_np` system call (atomic no-replace rename).

The analysis and figure scripts also expect the macOS CPU result rows (device `cpu`, the recorded
library pins). Each step below that depends on macOS repeats this note.

## Environment

Recorded versions (result-row `versions` field across 325 of the 339 result files, matching
`paper2/scripts/_pins.py`):

- PyTorch 2.12.0 (CPU build)
- Opacus 1.5.4
- PyTorch Geometric (torch_geometric) 2.7.0

Content encoder: Sentence-Transformers model `all-MiniLM-L6-v2`, run on CPU, each of arguments and
response truncated to the first 512 characters (empty response embedded as the word "empty"); node
feature = concatenation of the two 384-dim halves (768-dim). The loader does not pin a model
revision. Re-encoding every text with the Hugging Face revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41` of `sentence-transformers/all-MiniLM-L6-v2` reproduced
the cached vectors (minimum cosine 0.9999998).

Remaining pins (read from the same Anaconda Python 3.12.2 arm64 environment, not recorded per run):
sentence-transformers 5.4.1, transformers 4.49.0, scikit-learn 1.8.0, NumPy 2.3.5, SciPy 1.17.1,
matplotlib 3.11.0 (both figure scripts import it), psutil 7.2.2 (`s2_overhead.py`). See
`paper2/requirements_R1.txt`. `dp-accounting` 0.7.0 is an optional, separately documented install
used only by the two-order privacy audit; it is not used by the training or analysis pipeline, which
uses the Opacus PRV accountant (`--accountant prv`). Figure 2 and Figure D1 require the "Times New
Roman" system font.

Install the base environment and keep TensorFlow out of the Sentence-Transformers import (in an
environment that also has TensorFlow installed, the import otherwise fails); set the two variables in
every shell used for the steps below:

```
python -m pip install -r paper2/requirements_R1.txt
export USE_TF=0 TRANSFORMERS_NO_TF=1
```

Hardware for all reported runs: Apple M1 Max, CPU only (`s2_overhead.py` records the hardware it
runs on). `dense_sage.py` provides a dense GraphSAGE
because Opacus cannot take per-sample gradients through PyG's scatter-based `SAGEConv`.

## Data preparation

RAS-Eval is downloaded by the base detector code's `scripts/download_datasets.py`, which requires
`git`:

```
python scripts/download_datasets.py --dataset ras_eval
```

This clones `https://github.com/lanzer-tree/RAS-Eval-v1` (blob-less, sparse: `data/` plus top-level
files) into `data/raw/ras_eval/_repo` and checks out commit
`977c528536776312caf294a64b4c9b76a7b248c8`, the commit used for all reported runs. RAS-Eval-v1 is
the original RAS-Eval repository, renamed by its authors in November 2026;
`https://github.com/lanzer-tree/RAS-Eval` now holds a different, newer benchmark and must not be
used to reproduce these results. The downloader stops if an existing `_repo` is at any other commit.
The loader reads task metadata from `data/raw/ras_eval/_repo/data/tasks/attack_tasks.json` and the
benign/attacked logs under `data/raw/ras_eval/logs/` and `data/raw/ras_eval/attacked/`; `--pooled`
pools all 8 benign models (`guard_response.jsonl` is excluded). There is no separate preprocessing
step; the SBERT encoding is built directly by the cache step below.

### The SBERT cache (not included) and how to build it

`paper2/scripts/_pins.py` `check_inputs()` aborts a script unless the frozen folds file and the
SBERT cache `paper2/cache/ras_eval_content_pooled1.pt` are present and match their recorded MD5s
(`FOLDS_MD5 = 780997d5252ffb443329bb529c927513`, `CACHE_MD5 = 8001ab600358da65d39471e610f6a1a9`). The
folds file is included; the cache is not. The folds file `paper2/splits/outer_folds.json` is frozen
and MD5-pinned; its `description` field records how the folds were generated, and `fold_of_task`
gives the task-to-fold assignment that fixes every host partition.

Build the cache once (after the data download), from the project root:

```
python paper2/scripts/_cache.py
```

This writes `paper2/cache/ras_eval_content_pooled1.pt` (graphs + tool vocab + input dim; RAS-Eval,
content features, all 8 benign models pooled, the only configuration the pinned scripts accept) via
`graph_supervised.get_content_embedder()` (`all-MiniLM-L6-v2`) and prints the MD5 of the file it
wrote next to the recorded `CACHE_MD5`. Result rows carry a `split_fingerprint` (hash of the ordered
train/val/test session ids) so analyses can confirm a row came from the frozen split.

The MD5 check runs before the pinned scripts build anything, so the cache must exist before they
run. The encoder is loaded at the verified revision `1110a24`, but a cache rebuilt on another
machine or with other library builds may still not match the recorded `CACHE_MD5` byte for byte,
and such a cache reproduces the reported numbers only approximately. If the rebuilt MD5 differs, set
the opt-in environment variable to accept it:

```
export PAPER2_ALLOW_REBUILT_CACHE=1
```

With this variable set, `check_inputs()` accepts a cache whose MD5 differs from `CACHE_MD5` and
prints a warning that names the rebuilt MD5. Whichever cache is accepted first in a checkout
(pinned or rebuilt) is recorded in `paper2/accepted_cache.md5`, and every later training, resume,
merge or analysis run in that checkout stops if it sees a cache with another MD5, so rows computed
from different embeddings are not mixed. To change caches, delete the results made with the old
one and the record file. Scripts that read the cache bytes a second time compare them with the
accepted MD5. Result rows themselves do not record the cache MD5, so do not replace the cache file
while runs are in progress. The folds MD5 is always checked strictly.

The pinned entry points that require the cache (and folds) are E2 (`dp_supervised.py`), FedAvg
(`fl_R1.py`), local-only (`local_only_R1.py`) and local-only DP (`local_only_dp_R1.py`,
`local_only_dp_val_R1.py`), E1b (`e1b_R1.py`, `e1b_prior_baseline_R1.py`), S3 (`fl_S3.py`), the
host-cost benchmark (`s2_overhead.py`), the LiRA models (`lira_train.py`) and analysis
(`lira_analyze.py`), and the table analysis (`tables_5seed_R1.py`). E1a (`mi_permutation_test.py`)
re-encodes the raw sessions itself; E1c (`e1c_R1_gradient_inversion.py`) also requires the pinned
cache. The tuning design file is read at import by `paper2/scripts/_tune_common.py`.

## Reproduction route (ordered, canonical)

This is the single ordered route that reproduces the computational outputs listed under "Scope of
this package". Table and figure numbers are the current manuscript numbering (by order of appearance; `\label` in
parentheses). Steps that depend on macOS are marked. Each training command uses one representative
configuration; the seed, epsilon and N loops are given in the step. Every argument comes from a
stored `args` dict or the script's argparse.

Create the report directories the figure and analysis steps write into (the figure scripts resolve
their inputs relative to `paper2/paper_springer_R1/final_verification/`; that path is simply the
directory where the manuscript build keeps the generated reports, and is used here only as the
redirect target):

```
mkdir -p paper2/paper_springer_R1/final_verification/reports \
         paper2/paper_springer_R1/final_verification/reports_5seed
O=paper2/paper_springer_R1/final_verification/reports_5seed
```

Table 1 (`tab:positioning`) and Figure 1 (`fig:architecture`) are authored manuscript content, not
code: Table 1 is the related-work comparison written in the article, and Figure 1 is standalone
TikZ. Neither has a generation script in this package.

### Step 1 — Leakage experiments (Tables 3, 4, 5, 6)

**Table 3 (`tab:e1a`) - E1a shadow-model membership inference (no DP).**
`mi_permutation_test.py` re-encodes raw sessions and does not read the cache.
```
python paper2/scripts/mi_permutation_test.py --arch mlp --mode content --pooled \
  --n-shadow 8 --n-perm 1000 --epochs 30 --seed 42 --out paper2/results_R1_local/e1a_v2
```
then `--arch sage`. (`--n-shadow 8`, `--n-perm 1000`, `--epochs 30`, `--seed 42` equal the argparse
defaults and may be omitted.) Writes
`paper2/results_R1_local/e1a_v2/mi_permutation_{mlp,sage}_content.json`. Table 3 uses
`p_value_two_sided_mc`; overall accuracy is derived from the two equal groups.

**Table 4 (`tab:e1a_lira`) - E1a LiRA membership inference (incl. 300-epoch).**
`lira_train.py` trains M shadow models for one budget per call; `lira_analyze.py` scores.
```
python paper2/scripts/lira_train.py --arch mlp --eps 4 --models 64 --epochs 50 \
  --expect-torch 2.12.0 --out paper2/results_R1_local/lira
```
Run for `--eps inf`, `--eps 1`, `--eps 4`, `--eps 8` with `--arch mlp`, and `--eps inf`, `--eps 4`
with `--arch sage_dense` (GraphSAGE only at inf and 4). Files are named by the finite suffix:
`lira_mlp_eps{inf,1.0,4.0,8.0}.json`, `lira_sage_dense_eps{inf,4.0}.json`. 300-epoch tuned models
(mlp, eps inf and 4):
```
python paper2/scripts/lira_train.py --arch mlp --eps 4 --models 64 --epochs 300 --lr 2e-3 \
  --expect-torch 2.12.0 --out paper2/results_R1_local/lira_tuned
```
Analyze (positional file list; redirect stdout for the text report; use the `lira_*_eps*.json` glob
so a rerun does not pick up the analyzer's own `lira_summary.json`):
```
python paper2/scripts/lira_analyze.py paper2/results_R1_local/lira/lira_*_eps*.json \
  > paper2/results_R1_local/lira/lira_report_full.txt
```
(writes `lira_summary.json` next to the first file); likewise for `lira_tuned/`.

**Table 5 (`tab:e1b`) - E1b nearest-neighbor retrieval inversion (incl. tool prior).**
```
python paper2/scripts/e1b_R1.py --out paper2/results_R1_local/e1b_R1.json
python paper2/scripts/e1b_prior_baseline_R1.py --saved paper2/results_R1_local/e1b_R1.json \
  --out paper2/results_R1_local/e1b_prior_baseline_R1.json
```
The prior-baseline script replays the exact draws of `e1b_R1.json` (`replay_matches_saved`) and adds
the tool-field / sensitive-recall medoid and random priors plus candidate-restricted NN. The five
draws, 512-char truncation and corpus construction are fixed inside the scripts (no CLI). The
published Table 5 SDs are the sample SD over the five raw draw rows (the scripts store population SD
under `summary`); both tool-prior columns use `tool_medoid_sens`.

**Table 6 (`tab:e1c`) - E1c gradient inversion against the MLP.**
```
python paper2/scripts/e1c_R1_gradient_inversion.py --seeds 7 42 123 --fold 0 \
  --batch-sizes 1 2 4 8 16 64 --trials 20 --ig-trials 5 --ig-steps 1000 --ig-lr 0.01 \
  --ig-sigma-ref-eps 4.0 --hidden-dim 128 --clip 1.0 \
  --out paper2/results_R1_local/e1c_R1_gradient_inversion.json
```
Per-cell trials in the table: 60 = 20 x 3 seeds (analytic), 15 = 5 x 3 (Inverting Gradients), plus
one FedAvg host update. `tables_2_6_exploratory_R1.py` (Step 6) prints the table from this JSON: each
cell is the fraction of all targets of the cell that were matched (B targets per trial, every host
session for a FedAvg update), with the same fraction for the matched random control in parentheses,
both rounded half up to two decimals from the exact fraction. `e1c_compare.py` is a Mac-vs-Colab
cross-check and is not needed to produce the table.

### Step 2 — Detection training (seeds 7, 42, 123)

The main detection results use five evaluation seeds (7, 42, 123, 456, 789). Step 2 runs seeds
7/42/123 into `paper2/results_R1_local/<family>`; Step 3 adds seeds 456/789. All training steps
require the cache and folds (macOS CPU rows).

**E2 centralized DP-SGD (Table 7; also the E2 fields behind Table 2).**
```
python paper2/scripts/dp_supervised.py --arch mlp --mode content --raw-dir data/raw/ras_eval \
  --pooled --epsilons clip 0.5 1 2 4 8 inf --seeds 7 42 123 --epochs 50 --batch-size 64 \
  --lr 1e-3 --hidden-dim 128 --delta 1e-5 --max-grad-norm 1.0 --accountant prv \
  --out paper2/results_R1_local
```
then `--arch sage_dense`. Writes `e2_dp_{mlp,sage_dense}_content.json`. Table 2 reads the
`noise_multiplier_sigma`, `achieved_epsilon`, `steps_per_epoch` / `optimizer_steps` fields of the E2
MLP rows; `tables_2_6_exploratory_R1.py` (Step 6) prints Table 2 from the five-seed E2 MLP file and
the 300-epoch files, with each value rounded half up to three decimals. The exploratory 300-epoch column of Table 7 (15
runs = 3 seeds) is `dp_supervised.py` with `--epochs 300 --lr 2e-3 --seeds 7 42 123 --expect-torch
2.12.0`, one budget per `--out` directory under `paper2/results_R1_local/e2_tuned/eps*`:
```
python paper2/scripts/dp_supervised.py --arch mlp --mode content --raw-dir data/raw/ras_eval \
  --pooled --epsilons 4 --seeds 7 42 123 --epochs 300 --batch-size 64 --lr 2e-3 --hidden-dim 128 \
  --delta 1e-5 --max-grad-norm 1.0 --accountant prv --expect-torch 2.12.0 \
  --out paper2/results_R1_local/e2_tuned/eps4
```
looped over `--epsilons` `inf`, `clip`, `8`, `4`, `2`, `1`, `0.5` (one value per call, directory
`eps<budget>`). Its means and sample SDs are printed by `tables_2_6_exploratory_R1.py` (Step 6); the
paired comparison with the planned recipe, `e2_tuned_compare.py`, needs the selector manifest of
Step 4 and runs in Step 6.

**E3 FedAvg without DP + local-only (Table 8, `tab:e3`).**
FedAvg (N = 4 sweep; the eps = inf row is part of the E4 sweep below):
```
python paper2/scripts/fl_R1.py --arch mlp --mode content --pooled --partition task --n-hosts 4 \
  --rounds 50 --local-epochs 1 --batch-size 64 --lr 1e-3 --target-epsilons clip 0.5 1 2 4 8 inf \
  --delta 1e-5 --max-grad-norm 1.0 --accountant prv --eps-every 5 --val-cohort per_host \
  --seeds 7 42 123 --out paper2/results_R1_local/fl_E4
```
N = 8 / 16 run per-budget into `fl_E4_N8/eps*/` and `fl_E4_N16/eps*/` (`--n-hosts 8` / `16`, one
value in `--target-epsilons`). Local-only:
```
python paper2/scripts/local_only_R1.py --arch mlp --mode content --pooled --partition task \
  --n-hosts 4 8 16 --rounds 50 --local-epochs 1 --batch-size 64 --lr 1e-3 --seeds 7 42 123 \
  --out paper2/results_R1_local/local_only
```

**E4 FedAvg with per-host DP-SGD (Table 9, `tab:e4`).** The MLP N = 4 full sweep is the E3 command
above; N = 8 / 16 run per-budget. GraphSAGE at N = 4 only:
```
python paper2/scripts/fl_R1.py --arch sage_dense --mode content --pooled --partition task \
  --n-hosts 4 --rounds 50 --local-epochs 1 --batch-size 64 --lr 1e-3 \
  --target-epsilons clip 0.5 1 2 4 8 inf --delta 1e-5 --max-grad-norm 1.0 --accountant prv \
  --eps-every 5 --val-cohort per_host --seeds 7 42 123 --out paper2/results_R1_local/fl_E4
```
(GraphSAGE was not tuned, so the `--` cells of the 100-round block in Table 9 are not run.) The
exploratory 100-round block (lr 1e-2, 15 runs = 3 seeds; selected at N = 4, eps 4):
```
python paper2/scripts/fl_R1.py --arch mlp --mode content --pooled --partition task --n-hosts 4 \
  --rounds 100 --lr 1e-2 --target-epsilons 4 --seeds 7 42 123 \
  --out paper2/results_R1_local/fl_E4_tuned/eps4
```
looped over budgets and N (`fl_E4_tuned/`, `fl_E4_tuned_N8/`, `fl_E4_tuned_N16/`). Its means and
sample SDs are printed by `tables_2_6_exploratory_R1.py` (Step 6).

**E5 task vs random + S3 heterogeneity (Table 10, `tab:e5`).** E5 three main budgets:
```
python paper2/scripts/fl_R1.py --arch mlp --mode content --pooled --partition task --n-hosts 8 \
  --rounds 50 --lr 1e-3 --target-epsilons inf 4 8 --val-cohort common --seeds 7 42 123 \
  --out paper2/results_R1_local/fl_E5
```
then `--partition random` into the same `--out`. E5 remaining four budgets (zero noise, then eps
2/1/0.5), one budget and one seed per output directory so `merge_e5_budgets_R1.py` can validate each
file (both partitions write into the same directory):
```
python paper2/scripts/fl_R1.py --arch mlp --mode content --pooled --partition task --n-hosts 8 \
  --rounds 50 --lr 1e-3 --target-epsilons clip --val-cohort common --seeds 7 \
  --out paper2/results_R1_local/e5_more_budgets/epsclip_s7
```
then `--partition random` into the same `--out`. Loop `--target-epsilons` over `clip`, `2`, `1`,
`0.5` (one value per call) and `--seeds` over `7`, `42`, `123`, `456`, `789` (one value per call),
for both partitions: 40 files, 200 runs, under `e5_more_budgets/eps<budget>_s<seed>/`. S3:
```
python paper2/scripts/fl_S3.py --scheme tool --seeds 7 42 123 --target-epsilons inf 4 \
  --rounds 50 --out paper2/results_R1_local/fl_S3
```
then `--scheme dirichlet` and `--scheme noise` (schemes: tool-inventory skew, Dirichlet(0.5)
label-mix skew, 10%-label-noise on 2/8 hosts; fixed N = 8). The S3 comparator is random for the
Dirichlet condition and task for tool skew and label noise.

**Table C1 (`tab:app_localdp`) - local-only DP.**
```
python paper2/scripts/local_only_dp_R1.py --arch mlp --mode content --pooled --partition task \
  --target-epsilons 4 --n-hosts 4 8 16 --rounds 50 --local-epochs 1 --batch-size 64 --lr 1e-3 \
  --delta 1e-5 --accountant prv --seeds 7 42 123 --out paper2/results_R1_local/local_only_dp/eps4
```
one run per budget directory `eps{clip,0.5,1,2,4,8,inf}` (`--target-epsilons` takes exactly one
value).

**Host-side cost (Section 6.6, Host-Side Overhead).**
```
python paper2/scripts/s2_overhead.py --out paper2/results_R1_local/s2_overhead.json
```
The driver spawns `--worker` subprocesses over arch in {mlp, sage_dense}, threads in {default, 1},
encode in {per_text, batched}; the recorded default thread count was 8. It verifies that re-encoded
vectors match the cache to a tolerance (stored batched cosine 0.99999988). Requires `psutil`.

### Step 3 — Repeat the main detection grid for seeds 456, 789

Seeds 456/789 repeat the Step 2 commands of the 31 files in the `MANIFEST` of `merge_seeds_R1.py`:
E2 (both architectures), E3/E4 FedAvg (`fl_E4`, `fl_E4_N8`, `fl_E4_N16`), local-only, local-only DP
(Table C1), the three main E5 budgets (`fl_E5`, both partitions) and all three S3 schemes. Use
`--seeds 456 789` and point `--out` at the same relative path under
`paper2/results_R1_local/seeds_456_789/`, for example:
```
python paper2/scripts/dp_supervised.py --arch mlp --mode content --raw-dir data/raw/ras_eval \
  --pooled --epsilons clip 0.5 1 2 4 8 inf --seeds 456 789 --epochs 50 --batch-size 64 \
  --lr 1e-3 --hidden-dim 128 --delta 1e-5 --max-grad-norm 1.0 --accountant prv \
  --out paper2/results_R1_local/seeds_456_789
python paper2/scripts/fl_S3.py --scheme tool --seeds 456 789 --target-epsilons inf 4 \
  --rounds 50 --out paper2/results_R1_local/seeds_456_789/fl_S3
```
and likewise `fl_E4_N8/eps4`, `local_only_dp/eps4`, `fl_E5` and the other S3 schemes. The four added
E5 budgets are not repeated here: Step 2 already runs them for all five seeds into
`paper2/results_R1_local/e5_more_budgets/`, the only location `merge_e5_budgets_R1.py` reads. The
leakage experiments (Step 1) keep the seeds and draws given in their own commands. The tuning grids
(Step 4) and the 300-epoch and 100-round exploratory blocks stay at seeds 7/42/123 (the manuscript
reports those at three seeds).

### Step 4 — Tuning grids (Tables B1, B2 and the equal-tuning comparison) [macOS]

The tuning grids were produced by a multi-step workflow with several prerequisites; it is not a
single command. All steps read the frozen tuning registry.

1. **Reused centralized cells** (the queue skips, not trains, these, so they must exist first with 15
   error-free eps-4 rows). The centralized lr 1e-3 cells at 25 / 50 / 100 epochs use `--val-split
   task` (task-disjoint inner validation, unlike the main E2 curve's default random split) and write
   to `tune/b64_e{25,50,100}/e2_dp_mlp_content.json`:
   ```
   python paper2/scripts/dp_supervised.py --arch mlp --mode content --raw-dir data/raw/ras_eval \
     --pooled --epsilons 4 --seeds 7 42 123 --epochs 50 --batch-size 64 --lr 1e-3 --delta 1e-5 \
     --max-grad-norm 1.0 --accountant prv --val-split task --expect-torch 2.12.0 \
     --out paper2/results_R1_local/tune/b64_e50
   ```
   repeat with `--epochs 25` (`tune/b64_e25`) and `--epochs 100` (`tune/b64_e100`). The preliminary
   batch-size screen of Section 5.6 (batch 256 against batch 64 at these three lengths) adds the same
   three runs with `--batch-size 256` into `tune/b256_e{25,50,100}`; `tune_select.py` reports it in
   Step 6. The FedAvg lr 1e-3 / 50 rounds / 1 local epoch cell is the eps-4 rows of `fl_E4/fl_R1_mlp_task.json` (Step 2).
   Four further off-grid centralized cells, `(lr, epochs)` of `(3e-3, 150)`, `(8e-3, 50)`, `(8e-3,
   100)` and `(3e-2, 100)`, also sit outside the queue and the selector grid and write to
   `tune_ext/lr{lr}_C1.0_e{E}/e2_dp_mlp_content.json` (lr folder tags: `3e-3`, `8e-3`, `3e-2`):
   ```
   python paper2/scripts/dp_supervised.py --arch mlp --mode content --raw-dir data/raw/ras_eval \
     --pooled --epsilons 4 --seeds 7 42 123 --epochs 150 --batch-size 64 --lr 3e-3 --delta 1e-5 \
     --max-grad-norm 1.0 --accountant prv --val-split task --expect-torch 2.12.0 \
     --out paper2/results_R1_local/tune_ext/lr3e-3_C1.0_e150
   ```
   and likewise for the other three cells.
2. **Run the queue**:
   `python paper2/scripts/run_tuning_queue.py --machine mac --workers 5 --threads 2 --kind all`
   (`--dry-run` previews). It reads `paper2/tuning_registry_R1.json` and trains the factorial cells
   into `tune_ext/` (centralized) and the FedAvg grid directories.
3. **Select**, writing each selector's manifest directly to the `selection/` directory the
   downstream scripts read (`paper2/results_R1_local/selection/central_manifest_mac.json` and
   `fl_manifest_mac.json`):
   ```
   mkdir -p paper2/results_R1_local/selection
   python paper2/scripts/tune_select_v2.py paper2/results_R1_local \
     --manifest paper2/results_R1_local/selection/central_manifest_mac.json
   python paper2/scripts/fl_tune_select.py paper2/results_R1_local \
     --manifest paper2/results_R1_local/selection/fl_manifest_mac.json
   ```
   If a selector lists pending cells, train them with
   `python paper2/scripts/run_tuning_queue.py --machine mac --from-manifest <manifest>` and rerun
   the selector; repeat until both manifests are final. The grid report of Step 6 checks the exact
   set of boundary cells evaluated, so it passes only if the selections recur as published.
4. **Complete the grids**: `complete_grid_R1.py` trains the 30 post-selection completion cells; it
   reads the two final selector manifests from `paper2/results_R1_local/selection/` and requires
   macOS.
   ```
   python paper2/scripts/complete_grid_R1.py
   ```
5. **Local-DP grid for the equal-tuning comparison (Section 6.4).** The comparison of FL + DP against
   local-only + DP after an equal grid search (lr {1e-3, 3e-3, 1e-2} x local epochs {50, 100}, N = 4,
   eps 4; run in Step 6) reads the six matching FedAvg tuning-grid cells (from items 2 to 4) and six
   validation-scored local-DP files at
   `paper2/results_R1_local/local_only_dp_grid/lr{lr}_e{E}/eps4/local_only_dp_val_R1_mlp_task.json`,
   produced by `local_only_dp_val_R1.py`:
   ```
   python paper2/scripts/local_only_dp_val_R1.py --arch mlp --mode content --pooled \
     --partition task --target-epsilons 4 --n-hosts 4 --rounds 50 --local-epochs 1 --batch-size 64 \
     --lr 1e-3 --delta 1e-5 --accountant prv --seeds 7 42 123 \
     --out paper2/results_R1_local/local_only_dp_grid/lr1e-3_e50/eps4
   ```
   looped over lr in {1e-3, 3e-3, 1e-2} (`--lr`) and local epochs in {50, 100} (`--rounds`), with the
   matching `lr{lr}_e{E}` directory. The three-seed FL curves report (`FL_curves_R1_mac.txt`, needed
   by Figure 2) additionally requires the tuned local-DP files at eps 4 and 8 for each of N = 4, 8,
   16 in the separate `paper2/results_R1_local/local_only_dp_lr1e-2_e100/` family (the tuned recipe
   at larger N), produced by `local_only_dp_R1.py` with `--lr 1e-2 --rounds 100` and the matching
   `local_only_dp_lr1e-2_e100/eps{4,8}` output directories.

### Step 5 — Merge (seeds, then the four extra E5 budgets) [macOS]

```
python paper2/scripts/merge_seeds_R1.py                 # writes paper2/results_R1_5seeds/ (31 files, 1170 + 780 rows)
python paper2/scripts/merge_seeds_R1.py --check-only     # validate the inputs only, writes nothing
python paper2/scripts/merge_e5_budgets_R1.py             # writes paper2/results_R1_e5full/ (five-seed E5 + the 4 extra budgets)
```
`merge_seeds_R1.py` refuses an existing destination; it checks the run grid, recipe, version pins,
recorded source digests and score-vector completeness, and adds `args.merged_from` to each merged
header. `merge_e5_budgets_R1.py` refuses an existing destination (`--check-only` validates the inputs
without writing; `--verify` checks an existing merged tree byte for byte against the inputs) and uses
the macOS `renamex_np` rename. The seven-setting merged tree `paper2/results_R1_e5full` is the only
source for the full Table 10, Figure D1 and the E5 operating-point rows of Table E1.

### Step 6 — Reports

```
# five-seed cell tables for all seven E5 budgets (Tables 7-10, C1, E1, E2; see below)
python paper2/scripts/tables_5seed_R1.py --seeds 7 42 123 456 789 \
  --root paper2/results_R1_e5full --e5-all --json "$O/tables_5seed.json" > "$O/tables_5seed.txt"
# FL curves (five-seed, and the three-seed report Figure 2 reads for the tuned FedAvg curve)
python paper2/scripts/fl_curves_R1.py paper2/results_R1_5seeds --five-seed > "$O/FL_curves_5seed_mac.txt"
python paper2/scripts/fl_curves_R1.py paper2/results_R1_local \
  > paper2/paper_springer_R1/final_verification/reports/FL_curves_R1_mac.txt
# paired contrasts (E5 task-vs-random over all seven settings)
python paper2/scripts/r1_c2_c3.py --root results_R1_e5full --seeds 7 42 123 456 789 --e5-all \
  --json "$O/C2_C3_5seed.json" > "$O/C2_C3_5seed_report.txt"
# convergence traces for all seven budgets (Figure D1 input) + the Table F1 contrasts
python paper2/scripts/small_analyses_R1.py "$O/small_analyses_e5full" \
  --five-seed "$O/FL_curves_5seed_mac.txt" --e5-all > "$O/small_analyses_e5full_mac.txt"
# S3 heterogeneity
python paper2/scripts/s3_analyze.py --five-seed --json "$O/S3_5seed.json" > "$O/S3_heterogeneity_5seed_mac.txt"
# tuning-grid cell means (Tables B1/B2); requires the selector manifests
python paper2/scripts/grid_tables_R1.py paper2/results_R1_local \
  > paper2/paper_springer_R1/final_verification/reports/grid_tables_mac.txt
# Table 6 and the exploratory cells of Tables 7 and 9 (three seeds)
python paper2/scripts/tables_2_6_exploratory_R1.py > "$O/tables_2_6_exploratory.txt"
# preliminary batch-size screen (Section 5.6)
python paper2/scripts/tune_select.py paper2/results_R1_local/tune \
  > paper2/paper_springer_R1/final_verification/reports/tune_screen_mac.txt
# tuned vs planned E2 curve (Section 6.2, exploratory); requires the centralized selector manifest
python paper2/scripts/e2_tuned_compare.py paper2/results_R1_local \
  > paper2/paper_springer_R1/final_verification/reports/E2_tuned_vs_planned_mac.txt
# equal-tuning comparison FL + DP vs local-only + DP (Section 6.4)
python paper2/scripts/equal_tuning_R1.py paper2/results_R1_local \
  > paper2/paper_springer_R1/final_verification/reports/equal_tuning_mac.txt
```
`tables_5seed_R1.py --e5-all` recomputes every AUROC from the saved scores and gives the five-seed
means and sample SDs (25 runs per configuration): Table 7 (E2), Table 8 (E3), Table 9 (E4), Table 10
(E5, all seven budgets, with the paired random - task contrast), Table C1 (local-only + DP, under the
script's own cell key `B3|...`), the
Table E1 operating points (`D4|...` cells) and the Table E2 average precision (`D5|...` cells). The
`D4|...` / `D5|...` tags are the script's own cell keys. `r1_c2_c3.py --e5-all` and
`small_analyses_R1.py --e5-all` read the seven-setting merged tree `paper2/results_R1_e5full`.
`small_analyses_R1.py` section (B) prints the 30 seed-level paired DP-vs-federation contrasts of
Table F1 (`tab:app_dpfed`; df = 4 over five seed means, Holm-adjusted p-values) when run with
`--five-seed`.

### Step 7 — Figures (run from `paper2/paper_springer_R1/`) [macOS, Times New Roman]

```
cd paper2/paper_springer_R1
python ../scripts/fig_privacy_utility_v3_R1.py figure2.pdf --five-seed
python ../scripts/appendix_R1.py appendix_grids.tex fig_e5_convergence_3panel.pdf \
  final_verification/reports_5seed/small_analyses_e5full/E5_convergence_traces.csv \
  --seven-panel fig_e5_convergence_7panel.pdf
```
(`appendix_R1.py` reads the seven-panel convergence CSV written by Step 6.)
Figure 2 (`fig:privacy_utility`) reads exactly three inputs: the five-seed cell table
`reports_5seed/tables_5seed.json` (Step 6), the five-seed FL curves
`reports_5seed/FL_curves_5seed_mac.txt` (Step 6), and the three-seed FL curves
`reports/FL_curves_R1_mac.txt` (Step 6) for the tuned FedAvg curve; with `--five-seed` it prints the
AUROCs read back from the plotted artists. Figure D1 (`fig:app_e5`) is the **seven-panel** PDF
`fig_e5_convergence_7panel.pdf` (the three-panel PDF of inf/8/4 is still written to the second
positional argument). `appendix_R1.py` also reads `final_verification/reports/grid_tables_mac.txt`
(Step 6) for the Table B1/B2 TeX, so it cannot run from the convergence CSV alone. Typesetting the
tables in the article is not part of this code.

## Script roles and classification

Experiment / analysis scripts that produce reported results (all in this package):

- Training: `dp_supervised.py` (E2, Table 7; also the E2 fields behind Table 2), `fl_R1.py`
  (E3/E4/E5 FedAvg), `local_only_R1.py` (E3 local-only), `local_only_dp_R1.py` (Table C1),
  `local_only_dp_val_R1.py` (validation-scored local DP for the equal-tuning comparison), `fl_S3.py`
  (S3 heterogeneity), `mi_permutation_test.py` (E1a, Table 3), `lira_train.py` / `lira_analyze.py`
  (LiRA, Table 4), `e1b_R1.py` / `e1b_prior_baseline_R1.py` (E1b, Table 5),
  `e1c_R1_gradient_inversion.py` (E1c, Table 6), `s2_overhead.py` (host cost).
- Tuning (produce the Table B1/B2 grids and the equal-tuning comparison): `run_tuning_queue.py`
  (trains the frozen selection factorial), `complete_grid_R1.py` (trains the 30 post-selection
  completion cells), `tune_select_v2.py` / `fl_tune_select.py` (centralized / FedAvg selectors, write
  the manifests), `grid_tables_R1.py` (grid cell means; needs the final selector manifests),
  `equal_tuning_R1.py` (FL + DP vs local + DP after equal tuning, Section 6.4), `tune_select.py`
  (preliminary batch-size screen, Section 5.6).
- Aggregation / merge / figures: `merge_seeds_R1.py`, `merge_e5_budgets_R1.py` (merges the four extra
  E5 budgets into `results_R1_e5full` for the seven-setting Table 10 and Figure D1),
  `tables_5seed_R1.py`, `fl_curves_R1.py`, `r1_c2_c3.py`, `small_analyses_R1.py` (incl. the Table F1
  contrasts), `s3_analyze.py`, `e2_tuned_compare.py`, `tables_2_6_exploratory_R1.py` (Table 6 and
  the exploratory cells of Tables 7 and 9), `fig_privacy_utility_v3_R1.py` (Figure 2),
  `appendix_R1.py` (Figure D1 and the Table B1/B2 TeX).
- Cross-checks (Colab cross-checks; not reported in the paper): `compare_runs.py` (E2 Mac vs Colab),
  `e1c_compare.py` (E1c Mac vs Colab), `noise_test.py` (GraphSAGE DP noise-draw test).

Libraries (imported, not run directly):

- `_pins.py` (pinned folds/cache MD5, version pins, lock), `_cache.py` (embedding cache; also the
  standalone cache builder of the Data preparation step), `_splits.py` (frozen GroupKFold and host
  partitions), `_resume.py` (config-checked resume), `_tune_common.py` (tuning-grid helpers),
  `dense_sage.py` (dense GraphSAGE for DP-SGD), `scripts/graph_supervised.py` (the base detector
  code: session loading, feature extraction, model classes; imported read-only).
- `fl_dp_train.py` is a **library**: `fl_R1.py` imports functions from it (`get_state`, `load_state`,
  `weighted_average`, `inner_module`) and includes it in its source digest. It is the only FedAvg
  dependency of the reported runs that `fl_R1.py` imports.

## A note on the five-seed merge and the E2 device field

`merge_seeds_R1.py` accepts the E2 rows of seeds 7/42/123 whether their `device` field is absent or
set to `cpu` (any other value, including `null`, is refused), and requires the seed 456/789 E2 rows to carry `device: cpu`; it verifies CPU
provenance of every E2 row in either case. The current `dp_supervised.py` writes `device: cpu` on
every row, so freshly rerun E2 seeds 7/42/123 pass the merge. Use `--check-only` to validate inputs
without writing.

## Approximate run times (only where recorded)

- Five-seed queue for seeds 456/789 (31 jobs, 780 runs, 5 workers x 2 threads on the Mac): on the
  order of 5 to 7 hours (recorded estimate).
- No reliable per-run wall-clock times are recorded for individual E2/E3/E4/E5 runs beyond the
  `wallclock_s` field saved in each result row, so per-experiment timings are omitted.

## Remaining unverified item

- `mi_permutation_test.py` (Table 3) does not store an `args` dict; the command above is a
  corroborated reconstruction (the output JSONs record seed 42, content mode, 1000 pooled
  permutations, 1000 bootstraps and 99,999 per-class permutations, consistent with the argparse
  defaults, including 30 epochs; the saved run logs confirm CPU, 4,402 pooled sessions and eight
  shadows). The literal launch string was not saved, so the exact flags cannot be read back from the
  output.
