#!/usr/bin/env python3
"""Tuned vs planned E2 curve (exploratory follow-up of tuning_registry_R1.json): paired outer-test contrasts on one platform.

Planned E2: MLP, lr 1e-3, 50 epochs, <root>/e2_dp_mlp_content.json. Tuned E2: the global centralized recipe locked in
results_R1_local/selection/central_manifest_mac.json (lr 2e-3, 300 epochs; the manifest must be this selector's final Mac
selection manifest under the current registry: cpu / torch 2.12.0, timestamp, five final fold choices and a global choice on
the registry ladders, no pending cells), <root>/e2_tuned/eps{e}/e2_dp_mlp_content.json. Both: original E2 protocol (random
inner validation), batch 64, C 1, seeds 7 42 123, 5 frozen outer folds, conditions clip 0.5 1 2 4 8 inf.
Inputs: after the pin check, the cache and frozen folds are read as bytes, checked against their pinned MD5s and decoded
from those bytes; the split helper reads the folds file itself, so every recomputed outer test fold must equal the fold of
the verified bytes. Any pin failure, and any read / parse / schema error while the splits are recomputed, exits 2. JSON with duplicate keys is rejected (results files and
manifest).
Rows (as compare_runs.py, plus DP checks): every file holds exactly the rows of its grid (no error rows, no other rows,
type-strict config); the budget is the string 'clip' / 'inf' or a float exactly equal to 0.5, 1, 2, 4 or 8; each row passes
dp_supervised.valid_row and type-strictly matches the recomputed split (fingerprint, sizes, ordered test sessions, steps per
epoch) and its validation / test labels; recorded C 1.0, delta 1e-5, accountant 'prv' (an explicit null at 'inf', no
privacy engine); integer epochs_completed and optimizer_steps; 'clip' sigma exactly float 0.0, 'inf' sigma null; the final validation record is the
last epoch (integer epochs - 1) and its AUROC and the test AUROC equal those recomputed from the saved scores; finite budgets
have sigma equal to Opacus' calibration for (eps, n_train, 64, epochs) and the epsilon replayed from sigma; 'clip' and
'inf' rows record no achieved epsilon (null); versions meet the pins and the device is the platform's (results_R1_local:
cpu, torch 2.12.0; results_R1: cuda, torch 2.14.1+cu130); rows without a device field (all planned rows on both platforms)
are inferred from the torch build. Planned and tuned rows of a key share the recomputed split, so they are paired on the
same outer-test sessions.
Report per condition: outer-test AUROC means (15 runs) for both recipes, the paired difference tuned - planned (grand mean;
the 3 seed means, seeds 7, 42, 123, of the fold-averaged differences; 95% t CI over them, df 2, conditional on the five
frozen folds; better in n/15), and the AUROC drop from each recipe's own eps = inf condition ('clip' is the zero-noise
clipping control). Exploratory: the global recipe was chosen on validation sets that overlap other folds' test sets.
Exit 0 if every input is valid, 2 otherwise.

usage (project root): python paper2/scripts/e2_tuned_compare.py paper2/results_R1_local|paper2/results_R1
"""
import argparse, hashlib, io, json, statistics as st, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dp_supervised as dps  # noqa: E402
import fl_R1  # noqa: E402
import _pins  # noqa: E402
from lira_train import calibrated_sigma  # noqa: E402
from _splits import centralized_split  # noqa: E402
from _tune_common import (SEEDS, FOLDS, REG_SHA, PLATFORM, fail, platform_of, same_json, central_cell_ok,  # noqa: E402
                          is_int)

CONDS = ("clip", "0.5", "1", "2", "4", "8", "inf")
FINITE = {0.5: "0.5", 1.0: "1", 2.0: "2", 4.0: "4", 8.0: "8"}          # exact float budget -> label
MAC_MANIFEST = "paper2/results_R1_local/selection/central_manifest_mac.json"


def no_dup_keys(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError(f"duplicate JSON keys {sorted({k for k in keys if keys.count(k) > 1})}")
    return dict(pairs)


def read_json(path):
    try:
        return json.loads(Path(path).read_bytes(), object_pairs_hook=no_dup_keys)
    except Exception as ex:
        fail(f"{path}: {ex!r}")


def args_for(lr, epochs):
    return SimpleNamespace(arch="mlp", mode="content", raw_dir="data/raw/ras_eval", pooled=True, epochs=epochs, batch_size=64,
                           lr=lr, hidden_dim=128, max_grad_norm=1.0, delta=1e-5, folds=FOLDS, val_frac=0.1,
                           accountant="prv")


def global_recipe():
    """The locked global recipe of the final Mac selection manifest (same content checks as _tune_common.read_locked)."""
    m = read_json(MAC_MANIFEST)
    _, mac_dev, mac_torch = PLATFORM["results_R1_local"]
    try:
        ok = isinstance(m, dict) and m.get("selector") == "tune_select_v2.py" and m.get("platform") == "mac" \
            and "mode" not in m and m.get("device") == mac_dev and m.get("torch") == mac_torch \
            and isinstance(m.get("written"), str) and bool(m["written"].strip()) and m.get("stage") == "final" \
            and m.get("registry_sha256") == REG_SHA and m.get("pending_cells") == [] \
            and isinstance(m.get("nested"), dict) and set(m["nested"]) == {str(f) for f in range(FOLDS)} \
            and all(central_cell_ok(tuple(m["nested"][str(f)]["final"])) for f in range(FOLDS))
        g = tuple(m["global"]["final"]) if ok else None
    except Exception as ex:
        fail(f"{MAC_MANIFEST}: {ex!r}")
    if not ok or not central_cell_ok(g):
        fail(f"{MAC_MANIFEST} is not a final Mac selection manifest under the current registry")
    return g


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("root"); a = ap.parse_args()
    plat, dev, build = platform_of(a.root)
    g = global_recipe()
    recipes = {"planned": (1e-3, 50), "tuned": g}
    try:
        _pins.check_inputs("data/raw/ras_eval", "content", True)
    except (SystemExit, Exception) as ex:                      # the pin checker exits with a message: report as exit 2
        fail(f"pinned inputs: {ex}")
    try:
        fb, cb = Path(_pins.FOLDS).read_bytes(), Path(_pins.CACHE).read_bytes()   # verified bytes from here on
        same = hashlib.md5(fb).hexdigest() == _pins.FOLDS_MD5 and hashlib.md5(cb).hexdigest() == _pins.cache_md5()
        graphs = torch.load(io.BytesIO(cb), weights_only=False)["graphs"] if same else None
        fold_of_task = json.loads(fb)["fold_of_task"] if same else None
    except Exception as ex:
        fail(f"pinned inputs: {ex!r}")
    if not same:
        fail("pinned cache or frozen folds changed after the pin check")
    task_ids = np.array([gr.task_id for gr in graphs])
    outer = {k: np.flatnonzero([fold_of_task[str(t)] == k for t in task_ids.tolist()]) for k in range(FOLDS)}
    label_of = {int(gr.session_idx): int(gr.y.item()) for gr in graphs}
    split = {}
    try:                                   # the split helper rereads the folds file: any read / parse / schema error -> exit 2
        for s in SEEDS:
            for f, tr, va, te in centralized_split(task_ids, n_folds=FOLDS, val_frac=0.1, seed=s):   # original E2: random
                if not np.array_equal(np.sort(te), outer[f]):
                    fail(f"recomputed outer test fold {f} differs from the verified frozen folds")
                split[(s, f)] = (len(tr), len(va), len(te), dps.split_fingerprint(graphs, tr, va, te),
                                 [int(graphs[i].session_idx) for i in te], [int(graphs[i].y.item()) for i in va])
    except Exception as ex:
        fail(f"recomputing the splits from the frozen folds failed: {ex!r}")

    def load(path, recipe, conds):
        A = args_for(*recipe)
        payload = read_json(path)
        res = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(res, list):
            fail(f"{path}: 'results' is not a list")
        rows = {}
        for r in res:
            try:
                if not isinstance(r, dict) or "error" in r or not same_json(r.get("config"), dps.run_config(A)):
                    fail(f"{path}: error row, non-object or row of another configuration")
                e, s, fo = r.get("target_epsilon"), r.get("seed"), r.get("fold")
                lab = e if isinstance(e, str) and e in ("clip", "inf") else (FINITE.get(e) if type(e) is float else None)
                if lab not in conds or not (is_int(s) and s in SEEDS and is_int(fo) and 0 <= fo < FOLDS):
                    fail(f"{path}: row ({e!r}, {s!r}, {fo!r}) is not in the grid")
                k = (lab, s, fo)
                if k in rows:
                    fail(f"{path}: duplicate row {k}")
                n_tr, n_va, n_te, fp, te_ids, va_lab = split[(s, fo)]
                exp = dps.split_expect(n_tr, n_va, n_te, A, e, fp, te_ids)
                if not dps.valid_row(r, A) or not all(same_json(r.get(x), v) for x, v in exp.items()):
                    fail(f"{path}: row {k} fails validation or does not match the recomputed split")
                if not same_json(r["test_labels"], [label_of[i] for i in te_ids]) or not same_json(r["val_labels"], va_lab):
                    fail(f"{path}: row {k} labels do not match the recomputed cohorts")
                if not (same_json(r.get("max_grad_norm"), 1.0) and same_json(r.get("delta"), 1e-5)
                        and same_json(r["accountant"], None if lab == "inf" else "prv")     # key required; null at inf
                        and is_int(r["epochs_completed"]) and is_int(r["optimizer_steps"])):
                    fail(f"{path}: row {k} recorded C, delta, accountant or schedule counters contradict the recipe")
                vf = r.get("val_final")
                if not (isinstance(vf, dict) and is_int(vf.get("epoch")) and vf["epoch"] == recipe[1] - 1
                        and type(vf.get("auroc")) is float
                        and abs(roc_auc_score(r["val_labels"], r["val_scores"]) - vf["auroc"]) <= 1e-9
                        and abs(roc_auc_score(r["test_labels"], r["test_scores"]) - r["auroc"]) <= 1e-9):
                    fail(f"{path}: row {k} final validation record or stored AUROC does not match its saved scores")
                if lab in ("clip", "inf"):
                    if r.get("achieved_epsilon", "absent") is not None or \
                            not same_json(r["noise_multiplier_sigma"], 0.0 if lab == "clip" else None):
                        fail(f"{path}: row {k} records an achieved epsilon or a sigma contradicting a non-private condition")
                else:
                    sig = r["noise_multiplier_sigma"]
                    if sig != calibrated_sigma(e, n_tr, 64, recipe[1]) or \
                            abs(fl_R1.replay_eps(sig, n_tr, r["optimizer_steps"], A) - r["achieved_epsilon"]) > 1e-6:
                        fail(f"{path}: row {k} sigma is not the calibration for eps {e} or does not replay")
                v = r.get("versions")
                d = r["device"] if "device" in r else _pins.producer_of(r)
                if not isinstance(v, dict) or v.get("torch") != build or d != dev \
                        or any(v.get(x) != p for x, p in _pins.PINS.items()):
                    fail(f"{path}: row {k} versions / device violate the pins or the platform ({dev}, {build})")
            except (AttributeError, KeyError, TypeError, ValueError, IndexError, OverflowError, ZeroDivisionError) as ex:
                fail(f"{path}: malformed row: {ex!r}")
            rows[k] = r
        want = {(c, s, f) for c in conds for s in SEEDS for f in range(FOLDS)}
        if set(rows) != want:
            fail(f"{path}: {len(want - set(rows))} grid rows missing")
        return rows

    P = load(Path(a.root) / "e2_dp_mlp_content.json", recipes["planned"], CONDS)
    T = {}
    for c in CONDS:
        T.update(load(Path(a.root) / "e2_tuned" / f"eps{c}" / "e2_dp_mlp_content.json", recipes["tuned"], (c,)))
    au = lambda R, c, s, f: R[(c, s, f)]["auroc"]
    mean15 = lambda R, c: st.mean(au(R, c, s, f) for s in SEEDS for f in range(FOLDS))
    print(f"[E2-tuned] {plat} ({dev}, torch {build}); outer-test AUROC; planned lr 1e-3 / 50 ep vs tuned (global recipe, "
          f"{MAC_MANIFEST}) lr {g[0]:g} / {g[1]} ep; 105 + 105 validated runs, paired on identical recomputed splits")
    print(f"{'eps':>5s} {'planned':>8s} {'tuned':>7s} {'diff':>7s} {'seed means 7/42/123':>24s} {'95% CI (df 2)':>18s}"
          f" {'better':>7s} {'drop from inf, planned':>23s} {'tuned':>7s}")
    for c in CONDS:
        d = {(s, f): au(T, c, s, f) - au(P, c, s, f) for s in SEEDS for f in range(FOLDS)}
        sm = [st.mean(d[(s, f)] for f in range(FOLDS)) for s in SEEDS]
        ci = stats.ttest_1samp(sm, 0).confidence_interval(0.95)
        drop = lambda R: mean15(R, "inf") - mean15(R, c)
        print(f"{c:>5s} {mean15(P, c):8.3f} {mean15(T, c):7.3f} {st.mean(d.values()):+7.3f} "
              f"{' '.join(f'{x:+.3f}' for x in sm):>24s} [{ci.low:+.3f}, {ci.high:+.3f}] {sum(x > 0 for x in d.values()):>4d}/15"
              f" {drop(P):23.3f} {drop(T):7.3f}")
    print("CIs: t over the 3 seed means of fold-averaged paired differences (df 2), conditional on the five frozen folds. "
          "'clip' is the zero-noise clipping control. Exploratory (tuning_registry_R1.json): the global recipe's "
          "validation sets overlap other folds' test sets (3,480 / 4,402); the planned curve stays primary; per-fit "
          "privacy accounting only.")


if __name__ == "__main__":
    main()
