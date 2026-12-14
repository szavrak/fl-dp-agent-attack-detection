#!/usr/bin/env python3
"""Noise-sequence test: does the Colab-vs-Mac gap of GraphSAGE under DP persist when only the DP noise draws change?

Background: the E2 cross-check (compare_runs.py) did not meet the criterion for GraphSAGE at eps 1, 2 and 4 (Colab
0.026-0.040 lower), with the 15 (seed, fold) pairs treated as independent. The DP noise generator is seeded by the run
seed only, so each machine has 3 noise sequences, each reused across the 5 folds and all budgets; CPU and CUDA
generators give different sequences.
Runs (fixed before any offset result existed): GraphSAGE (sage_dense), eps 1, 2, 4, seeds 7 42 123, 5 folds, 50 epochs,
--noise-seed-offset 1 and 2 on both machines (offset 0 = the main E2 runs). Within a machine and seed, the offsets keep
initialisation, inner split, Poisson batches and dropout draws fixed and change only the DP noise.
Analysis (fixed before any offset result existed):
  unit = (machine, seed, offset), value = mean test AUROC over the 5 folds (folds share the noise stream).
  Machines are compared within seed blocks (seed s: Colab mean over offsets minus Mac mean over offsets); equal offset
  numbers on CPU and CUDA are not matched draws, so offsets are averaged within each machine and seed.
  PRIMARY = fresh offsets 1 and 2 only (offset 0 selected the budgets under test; it is reported separately).
    CI_noise: conditional on the 3 seeds; uncertainty from offset-to-offset variation within machine x seed (pooled,
              df = 6). Answers: does the gap persist under fresh noise draws for these seeds?
    CI_seed:  paired t over the 3 seed contrasts (df = 2). Answers the same across training seeds; very wide.
  CI_noise is a pooled 95% t interval; it assumes independent, approximately normal offset outcomes with a common
  within-cell variance (two draws per cell give little leverage to check this). CI_seed is exploratory; the all-offsets
  interval is descriptive because offset 0 selected the budgets.
  Criterion per budget (registered rule, applied to the primary estimate with CI_noise): met if |diff| < 0.02 or
  CI_noise contains 0. Separately we state whether the 95% CI_noise for the mean gap over seeds 7, 42 and 123 lies
  within +-0.02, and whether a fresh gap has the sign of the original one (Colab lower).
  The three budgets reuse the same noise streams, so they are one pattern, not three independent confirmations.
  A gap that persists does not identify its cause: dropout streams, torch builds and kernels also differ.
Every row is validated (recorded metadata): pinned cache and folds checked first; full expected config; expected
schedule (dp_supervised.split_expect: steps per epoch, sizes, split fingerprint, ordered test sessions) and the recorded
delta / max_grad_norm / accountant; pinned libraries, a torch build string, one build per machine, explicit device if
recorded; stored AUROC recomputed from the saved scores; sigma equal to Opacus' calibration for the target epsilon and schedule, eps replayed from sigma, sigma, eps and steps identical to the offset-0 row and to the
other machine's matched row; the fresh files may hold no other rows. Offsets count as distinct noise draws only if their
saved test predictions differ from every other offset's (a copied offset would otherwise shrink CI_noise to zero). Exit 0 = criterion met at every budget, 1 = not met at
some budget, 2 = input validation failed.

usage (project root): python paper2/scripts/noise_test.py
"""
import hashlib, io, json, math, statistics as st, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _pins  # noqa: E402
import dp_supervised as dps  # noqa: E402
import fl_R1  # noqa: E402  (replay_eps: epsilon recomputed from sigma, sampling rate and steps)
from lira_train import calibrated_sigma  # noqa: E402  (Opacus' sigma for a target epsilon and schedule)
from _splits import centralized_split  # noqa: E402

ROOT = Path("paper2")
SIDES = {"Colab": ("results_R1", "cuda"), "Mac": ("results_R1_local", "cpu")}
EPS, SEEDS, FOLDS, OFFSETS, FRESH, TOL = (1.0, 2.0, 4.0), (7, 42, 123), range(5), (0, 1, 2), (1, 2), 0.02
SAME_AS_OFFSET0 = ("split_fingerprint", "test_session_idx", "test_labels", "val_labels", "n_train", "n_val", "n_test",
                   "steps_per_epoch", "optimizer_steps", "noise_multiplier_sigma", "achieved_epsilon", "versions")


def fail(msg):
    print("INPUT INVALID:", msg)
    sys.exit(2)


def args_for(offset):
    return SimpleNamespace(arch="sage_dense", mode="content", raw_dir="data/raw/ras_eval", pooled=True, epochs=50,
                           batch_size=64, lr=1e-3, hidden_dim=128, max_grad_norm=1.0, delta=1e-5, folds=5,
                           val_frac=0.1, accountant="prv", noise_seed_offset=offset)


try:
    _pins.check_inputs("data/raw/ras_eval", "content", True)    # pinned cache and frozen folds, before any split
except (SystemExit, Exception) as ex:                         # mismatch, missing file or I/O error
    fail(f"pinned inputs: {ex!r}")
try:                                                          # cache and frozen folds are read again here
    # strict reads of the pinned bytes (an open() of a missing file raises; the graphs come from these bytes, so there is
    # no re-encoding); the split loader may still take its GroupKFold branch, so every test fold is compared with the
    # fold derived from the verified folds bytes below
    with open(_pins.FOLDS, "rb") as fh:
        fb = fh.read()
    with open(_pins.CACHE, "rb") as fh:
        cb = fh.read()
    if hashlib.md5(fb).hexdigest() != _pins.FOLDS_MD5 or hashlib.md5(cb).hexdigest() != _pins.cache_md5():
        raise ValueError("pinned cache or frozen folds changed after the pin check")
    import torch
    graphs = torch.load(io.BytesIO(cb), weights_only=False)["graphs"]
    fold_of_task = json.loads(fb)["fold_of_task"]
    task_ids = np.array([g.task_id for g in graphs])
    label_of = {int(g.session_idx): int(g.y.item()) for g in graphs}
    expected = {}
    for s in SEEDS:
        for fold, tr, va, te in centralized_split(task_ids, n_folds=5, val_frac=0.1, seed=s):
            if not np.array_equal(te, np.flatnonzero([fold_of_task[str(t)] == fold for t in task_ids.tolist()])):
                raise ValueError(f"split loader's test fold {fold} differs from the verified frozen folds")
            fp = dps.split_fingerprint(graphs, tr, va, te)
            for e in EPS:
                expected[(e, s, fold)] = {**dps.split_expect(len(tr), len(va), len(te), args_for(0), e, fp,
                                                             [int(graphs[i].session_idx) for i in te]),
                                          "val_labels": [int(graphs[i].y.item()) for i in va],
                                          "delta": 1e-5, "max_grad_norm": 1.0, "accountant": "prv"}
except (SystemExit, Exception) as ex:
    fail(f"reading the cache or frozen folds: {ex!r}")


def rows(side, offset):
    d, dev = SIDES[side]
    f = ROOT / d / ("e2_dp_sage_dense_content.json" if offset == 0
                    else f"noise_test/off{offset}/e2_dp_sage_dense_content.json")
    A = args_for(offset)
    try:
        if not f.is_file():
            fail(f"missing {f}")
        res = json.load(open(f))["results"]
    except SystemExit:
        raise
    except Exception as ex:
        fail(f"{f}: unreadable ({ex!r})")
    if not isinstance(res, list):
        fail(f"{f}: results is not a list")
    out = {}
    for r in res:
        if not isinstance(r, dict):
            fail(f"{f}: non-dict row")
        k = (r.get("target_epsilon"), r.get("seed"), r.get("fold"))
        if not (isinstance(k[1], int) and isinstance(k[2], int) and not isinstance(k[1], bool)
                and not isinstance(k[2], bool) and (k[0] in ("clip", "inf") or type(k[0]) is float)):
            fail(f"{f}: malformed run key {k!r}")
        in_grid = r.get("config") == dps.run_config(A) and k[0] in EPS and k[1] in SEEDS and k[2] in FOLDS
        if (offset == 0 and not in_grid and "error" not in r and r.get("config") == dps.run_config(A)
                and k[0] in ("clip", "inf", 0.5, 8.0) and k[1] in SEEDS and k[2] in FOLDS):
            continue                                   # the main E2 file also holds the other budgets
        if "error" in r or not in_grid:
            fail(f"{f}: unexpected row {k} (error, other config or outside the grid)")
        if k in out:
            fail(f"{f}: duplicate {k}")
        if not dps.valid_row(r, A):
            fail(f"{f}: {k} fails dp_supervised.valid_row (schedule, eps, arrays)")
        if any(r.get(x) != v for x, v in expected[k].items()):
            fail(f"{f}: {k} does not match the expected split, schedule or DP settings")
        if r["test_labels"] != [label_of[i] for i in r["test_session_idx"]]:
            fail(f"{f}: {k} saved test labels do not match the data")
        sig, ach = r.get("noise_multiplier_sigma"), r.get("achieved_epsilon")
        if not (isinstance(sig, float) and sig >= 0.3 and isinstance(ach, float)
                and sig == calibrated_sigma(k[0], r["n_train"], 64, 50)
                and abs(fl_R1.replay_eps(sig, r["n_train"], r["optimizer_steps"], A) - ach) <= 1e-6):
            fail(f"{f}: {k} sigma {sig} is not the calibration for eps {k[0]} or does not reproduce its epsilon {ach}")
        if abs(roc_auc_score(r["test_labels"], r["test_scores"]) - r["auroc"]) > 1e-9:
            fail(f"{f}: {k} stored AUROC does not match its saved test scores")
        v = r.get("versions")
        if not (isinstance(v, dict) and isinstance(v.get("torch"), str) and v["torch"]
                and all(v.get(x) == p for x, p in _pins.PINS.items())):
            fail(f"{f}: {k} versions {v!r} violate the pins or lack a torch build")
        if _pins.producer_of(r) != dev or r.get("device", dev) != dev or (offset != 0 and r.get("device") != dev):
            fail(f"{f}: {k} not produced on {dev} (fresh rows must record their device)")
        out[k] = r
    missing = [k for k in ((e, s, fo) for e in EPS for s in SEEDS for fo in FOLDS) if k not in out]
    if missing:
        fail(f"{f}: {len(missing)} runs missing, e.g. {missing[:2]}")
    return out


data = {side: {o: rows(side, o) for o in OFFSETS} for side in SIDES}
for side in SIDES:                                     # only the noise stream may differ from offset 0
    for o in FRESH:
        for k, r in data[side][o].items():
            r0 = data[side][0][k]
            bad = [x for x in SAME_AS_OFFSET0 if r.get(x) != r0.get(x)]
            if bad:
                fail(f"{side} offset {o} {k}: {bad} differ from the offset-0 row")
    if len({json.dumps(r["versions"], sort_keys=True) for o in OFFSETS for r in data[side][o].values()}) != 1:
        fail(f"{side}: more than one library build across offsets")
    for k in data[side][0]:                            # offsets must be distinct noise draws
        preds = [tuple(data[side][o][k]["test_scores"]) for o in OFFSETS]
        if len(set(preds)) != len(OFFSETS):
            fail(f"{side} {k}: two offsets have identical test predictions (copied run?)")
for o in OFFSETS:                                      # same schedule and noise multiplier on both machines
    for k in data["Mac"][o]:
        a, b = data["Mac"][o][k], data["Colab"][o][k]
        if any(a.get(x) != b.get(x) for x in ("noise_multiplier_sigma", "optimizer_steps", "steps_per_epoch")):
            fail(f"offset {o} {k}: sigma or schedule differs between machines")

val = {(side, e, s, o): st.mean(data[side][o][(e, s, f)]["auroc"] for f in FOLDS)
       for side in SIDES for e in EPS for s in SEEDS for o in OFFSETS}


def contrast(e, offs):
    """seed-blocked Colab-minus-Mac difference, CI conditional on seeds (offset variation) and CI across seeds"""
    d = [st.mean(val[("Colab", e, s, o)] for o in offs) - st.mean(val[("Mac", e, s, o)] for o in offs) for s in SEEDS]
    diff = st.mean(d)
    t_seed = stats.ttest_1samp(d, 0.0).confidence_interval(0.95)
    ci_noise = None
    if len(offs) > 1:
        cells = [[val[(side, e, s, o)] for o in offs] for side in SIDES for s in SEEDS]
        df = sum(len(c) - 1 for c in cells)
        s2 = sum((len(c) - 1) * st.variance(c) for c in cells) / df
        se = math.sqrt(s2 * 2 / len(offs) / len(SEEDS))   # var(d_s) = 2*s2/len(offs); mean over seeds
        h = stats.t.ppf(0.975, df) * se
        ci_noise = (diff - h, diff + h, math.sqrt(s2))
    return diff, d, (t_seed.low, t_seed.high), ci_noise


met_all = True
print("GraphSAGE under DP, Colab minus Mac, compared within seed blocks; value = mean test AUROC over 5 folds")
print("(the three budgets share noise streams: one pattern, not three independent confirmations)")
for e in EPS:
    diff, d, cs, (lo, hi, sd_noise) = contrast(e, FRESH)
    met = abs(diff) < TOL or lo <= 0 <= hi
    met_all &= met
    within = -TOL <= lo and hi <= TOL
    print(f"\neps {e}  PRIMARY (fresh offsets 1, 2): diff {diff:+.3f}  per seed "
          + " ".join(f"{x:+.3f}" for x in d)
          + f"\n    CI_noise [{lo:+.3f}, {hi:+.3f}] (noise SD within machine x seed {sd_noise:.3f}, df 6)"
          + f"  CI_seed [{cs[0]:+.3f}, {cs[1]:+.3f}] (df 2, exploratory)"
          + f"\n    -> {'met' if met else 'did NOT meet'} the compatibility criterion"
          + ("; 95% CI_noise for the mean gap over seeds 7, 42, 123 lies within +-0.02" if within
             else "; 95% CI_noise for the mean gap over seeds 7, 42, 123 does NOT lie within +-0.02")
          + f"; fresh gap {'has' if diff < 0 else 'does not have'} the original sign (Colab lower)")
    d0, dd0, cs0, _ = contrast(e, (0,))
    print(f"    offset 0 only (selected these budgets): diff {d0:+.3f}  CI_seed [{cs0[0]:+.3f}, {cs0[1]:+.3f}]")
    da, _, _, (la, ha, _) = contrast(e, OFFSETS)
    print(f"    all offsets 0-2 (descriptive): diff {da:+.3f}  CI_noise [{la:+.3f}, {ha:+.3f}] (df 12)")
    for side in SIDES:
        print(f"    {side}: AUROC by seed (offsets 0/1/2): " + "  ".join(
            f"{s}: " + "/".join(f"{val[(side, e, s, o)]:.3f}" for o in OFFSETS) for s in SEEDS))
print("\nOVERALL:", "criterion met at every budget" if met_all else "criterion NOT met at some budget",
      "(this tests whether the gap persists under fresh noise draws; it does not identify a cause)")
sys.exit(0 if met_all else 1)
