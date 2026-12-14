#!/usr/bin/env python3
"""Preliminary centralized DP screening (batch size x epochs): select per outer fold on validation, then report test results.

usage (project root): python paper2/scripts/tune_select.py <tune_dir> [--pilot --seeds 7]
  tune_dir holds b{B}_e{E}/e2_dp_mlp_content.json for the grid below.

Grid (fixed before any result): eps = 4, batch {64, 256} x epochs {25, 50, 100}, Adam lr 1e-3,
C = 1, delta 1e-5, PRV, pooled RAS-Eval, task-disjoint inner validation (val_frac 0.1), seeds 7 42 123, 5 outer folds.

Every row must be exactly the planned run: full configuration (dp_supervised.run_config), dp_supervised.valid_row,
the recomputed task-disjoint split (fingerprint, sizes, ordered test sessions), labels matching the data in order,
test and validation AUROCs equal to the values recomputed from the saved scores, pinned library versions, and one
producer (torch build) for the whole grid. Inputs (frozen folds, encoding cache) must be the pinned files.

Order of the report: (1) validation grid; (2) the setting chosen in each outer fold by the highest mean validation
AUROC over the seeds (ties -> fewer epochs, then batch 64), locked; (3) test AUROC of the chosen setting vs the
baseline (batch 64, 50 epochs) in each fold, paired by seed; (4) the test means of all candidates, labelled as
descriptive: every candidate was scored on the outer test fold during training, before selection. The five fold
differences share training data and are shown, not tested as independent samples. Epsilon is per fit.
"""
import argparse, json, math, statistics as st, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dp_supervised as dps  # noqa: E402
import _pins  # noqa: E402
from _cache import cached_encode  # noqa: E402
from _splits import centralized_split  # noqa: E402

GRID = [(b, e) for b in (64, 256) for e in (25, 50, 100)]
BASE = (64, 50)
PLANNED_SEEDS, FOLDS, EPS = (7, 42, 123), 5, 4.0

ap = argparse.ArgumentParser()
ap.add_argument("tune_dir")
ap.add_argument("--pilot", action="store_true", help="allow other seeds; output is labelled PILOT, not for the paper")
ap.add_argument("--seeds", type=int, nargs="+", default=list(PLANNED_SEEDS))
A = ap.parse_args()
if len(set(A.seeds)) != len(A.seeds):
    sys.exit("duplicate seeds")
if not A.pilot and tuple(sorted(A.seeds)) != tuple(sorted(PLANNED_SEEDS)):
    sys.exit(f"final report needs exactly seeds {PLANNED_SEEDS}; use --pilot for anything else")
SEEDS = tuple(A.seeds)
LABEL = "PILOT (not for the paper)" if A.pilot else "FINAL"

_pins.check_inputs("data/raw/ras_eval", "content", True)
graphs, _, _ = cached_encode("data/raw/ras_eval", "content", True)
task_ids = np.array([g.task_id for g in graphs])
label_of = {int(g.session_idx): int(g.y.item()) for g in graphs}


def args_for(b, e):
    return SimpleNamespace(arch="mlp", mode="content", raw_dir="data/raw/ras_eval", pooled=True, epochs=e,
                           batch_size=b, lr=1e-3, hidden_dim=128, max_grad_norm=1.0, delta=1e-5, folds=FOLDS,
                           val_frac=0.1, accountant="prv", val_split="task")


expected, val_lab = {}, {}
for b, e in GRID:
    Ab = args_for(b, e)
    for s in SEEDS:
        for f, tr, va, te in centralized_split(task_ids, n_folds=FOLDS, val_frac=0.1, seed=s, val_split="task"):
            fp = dps.split_fingerprint(graphs, tr, va, te)
            expected[(b, e, s, f)] = dps.split_expect(len(tr), len(va), len(te), Ab, EPS, fp,
                                                      [int(graphs[i].session_idx) for i in te])
            val_lab[(b, e, s, f)] = [int(graphs[i].y.item()) for i in va]

runs, producers = {}, set()
for b, e in GRID:
    Ab = args_for(b, e)
    f = Path(A.tune_dir) / f"b{b}_e{e}" / "e2_dp_mlp_content.json"
    for r in json.load(open(f))["results"]:
        if not isinstance(r, dict) or r.get("config") != dps.run_config(Ab) or r.get("target_epsilon") != EPS:
            continue
        k = (b, e, r.get("seed"), r.get("fold"))
        if k not in expected:
            continue
        if "error" in r or not dps.valid_row(r, Ab) or any(r.get(x) != v for x, v in expected[k].items()):
            sys.exit(f"invalid or mismatched run {k}")
        if r["test_labels"] != [label_of[i] for i in r["test_session_idx"]] or r["val_labels"] != val_lab[k]:
            sys.exit(f"run {k}: test or validation labels do not match the recomputed cohorts")
        if not math.isfinite(r["val_final"]["auroc"]):
            sys.exit(f"run {k}: non-finite validation AUROC")
        if abs(roc_auc_score(r["test_labels"], r["test_scores"]) - r["auroc"]) > 1e-9 or \
                abs(roc_auc_score(r["val_labels"], r["val_scores"]) - r["val_final"]["auroc"]) > 1e-9:
            sys.exit(f"run {k}: stored AUROC does not match saved scores")
        v = r.get("versions", {})
        if any(v.get(x) != p for x, p in _pins.PINS.items()):
            sys.exit(f"run {k}: versions {v} violate pins")
        if k in runs:
            sys.exit(f"duplicate run {k}")
        runs[k] = r
        producers.add((_pins.producer_of(r), v.get("torch")))
missing = sorted(set(expected) - set(runs))
if missing:
    sys.exit(f"{len(missing)} planned runs missing, e.g. {missing[:3]}")
if len(producers) != 1 or None in next(iter(producers)):
    sys.exit(f"grid mixes producers {sorted(producers)}")

n_per = len(SEEDS) * FOLDS
val = lambda b, e, s, f: runs[(b, e, s, f)]["val_final"]["auroc"]
test = lambda b, e, s, f: runs[(b, e, s, f)]["auroc"]
rng = lambda xs, fmt: (fmt % min(xs)) if min(xs) == max(xs) else (fmt % min(xs)) + "-" + (fmt % max(xs))

dev, tv = producers.pop()
print(f"[{LABEL}] producer {dev} (torch {tv}), seeds {SEEDS}, {n_per} runs per setting")
print("\n(1) Validation grid (selection data)")
print(f"{'batch':>5} {'epochs':>6} {'steps':>11} {'sigma':>13} {'max eps':>8} {'val AUROC':>10}")
for b, e in GRID:
    R = [runs[(b, e, s, f)] for s in SEEDS for f in range(FOLDS)]
    print(f"{b:5d} {e:6d} {rng([r['optimizer_steps'] for r in R], '%d'):>11} "
          f"{rng([r['noise_multiplier_sigma'] for r in R], '%.3f'):>13} {max(r['achieved_epsilon'] for r in R):8.3f} "
          f"{st.mean(r['val_final']['auroc'] for r in R):10.3f}")

print("\n(2) Locked choice per outer fold (mean validation AUROC over seeds; ties -> fewer epochs, then batch 64)")
choice = {}
for f in range(FOLDS):
    mv = {g: st.mean(val(*g, s, f) for s in SEEDS) for g in GRID}
    choice[f] = max(GRID, key=lambda g: (mv[g], -g[1], -g[0]))
    print(f"fold {f}: batch {choice[f][0]}, {choice[f][1]} epochs (val {mv[choice[f]]:.3f}; baseline 64/50 val {mv[BASE]:.3f})")

print("\n(3) Test AUROC, chosen setting vs baseline 64/50, paired by seed within each fold")
diffs = []
for f in range(FOLDS):
    d = [test(*choice[f], s, f) - test(*BASE, s, f) for s in SEEDS]
    diffs.append(st.mean(d))
    print(f"fold {f}: chosen {st.mean(test(*choice[f], s, f) for s in SEEDS):.3f} vs baseline "
          f"{st.mean(test(*BASE, s, f) for s in SEEDS):.3f} | mean paired diff {diffs[-1]:+.3f}")
print(f"mean over folds {st.mean(diffs):+.3f}; fold range [{min(diffs):+.3f}, {max(diffs):+.3f}]")

print("\n(4) Descriptive only: test AUROC of every candidate (all were scored on test before selection)")
for b, e in GRID:
    print(f"batch {b:4d}, {e:3d} epochs: {st.mean(test(b, e, s, f) for s in SEEDS for f in range(FOLDS)):.3f}")
