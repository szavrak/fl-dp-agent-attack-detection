#!/usr/bin/env python3
"""Centralized DP tuning, frozen factorial (tuning_registry.json, frozen): selection and report.

Grid: lr {3e-4, 6e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2} x epochs {50, 100, 200, 300, 500}; MLP, eps 4, batch 64, C 1,
task-disjoint inner validation, seeds 7 42 123, 5 frozen outer folds. Cells (lr 1e-3, 50 / 100 ep) come from the screening
grid (tune/b64_e50, tune/b64_e100), as is the outside cell lr 1e-3 / 25 ep (tune/b64_e25); all others, and the other
outside (boundary) cells, from tune_ext/lr{lr}_C1.0_e{E}.
Every file must hold only rows of its cell: config, numeric eps 4.0, integer seed in the registry seeds and fold 0-4, one row
per (seed, fold). Every row: dp_supervised.valid_row, recomputed split (fingerprint, sizes, ordered test sessions) and labels,
test and validation AUROC recomputed from the saved scores, typed finite final-epoch validation record, recorded C / delta /
accountant, sigma equal to Opacus' calibration for eps 4 and the schedule, eps replayed from sigma, pinned versions, and the
platform of the results folder (results: cpu, torch 2.12.0; results_colab: cuda, torch 2.14.1+cu130).
Selection (validation only): NESTED (primary) per outer fold, unrounded mean val_final.auroc over the 3 seeds; GLOBAL recipe
(exploratory tuned curves) over all 15 pairs; ties -> baseline (lr 1e-3, 50 ep), then fewer epochs, then lower lr. Then the
registry boundary procedure (_tune_common.resolve): an edge choice is checked outward up to two ladder steps and
replaced by a strictly better outside cell.
Order: the validation-only manifest (--manifest; all candidate means per fold and global, in-grid and final choices,
boundary dispositions, pending outside cells) is written first. Test values are printed only when nothing is pending:
paired outer-test differences chosen - baseline (per fold and seed, grand mean, 95% t CI over the 3 seed means, df 2,
conditional on these folds) for the final and for the in-grid-only choices, then descriptive test means.
--locked MAC_MANIFEST (replica folder only): no selection; the lock must be this selector's final Mac manifest under the
current registry. Fits of the locked choices still missing on the replica are written as pending cells to --manifest (run
them with run_tuning_queue.py --from-manifest) and the script exits 3; once present, the Mac choices are scored here.
The no-test-output guarantee covers these reports (trainer job logs carry per-fit test metrics and are not read here).
A trainer failure record (exactly the trainer's error-row fields, this cell's config, a registered seed and fold) marks
that fit unfinished: the cell is incomplete (pending if dispatchable) instead of invalid.
Device: rows must record the platform's device; only rows without a device field (older Mac rows) are inferred from the
torch build. Malformed rows exit 2.
Exit 0 complete, 2 invalid or missing grid input, 3 cells pending (listed in the manifest; no test values printed).

usage (project root): python experiments/tune_select_central.py <results_dir> --manifest out.json [--locked mac_manifest.json]
"""
import argparse, json, math, statistics as st, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dp_supervised as dps  # noqa: E402
import fedavg  # noqa: E402
import _pins  # noqa: E402
from lira_train import calibrated_sigma  # noqa: E402
from _cache import cached_encode  # noqa: E402
from _splits import centralized_split  # noqa: E402
from _tune_common import (SEEDS, FOLDS, LRS, LR_LADDER, EPOCHS, EP_LADDER, TAG, fail, platform_of, is_int,  # noqa: E402
                          resolve, write_manifest, read_locked, central_cell_ok, same_json, eps4_ok)

EPS = 4.0
AXES = [("lr", 0, LR_LADDER, LRS), ("epochs", 1, EP_LADDER, EPOCHS)]
BASE = (1e-3, 50)
CELLS = sorted([(lr, E) for lr in LRS for E in EPOCHS], key=lambda c: (c != BASE, c[1], c[0]))   # registry tie order


def path_of(root, c):
    lr, E = c
    if lr == 1e-3 and E in (25, 50, 100):              # screening fits (25 ep = first lower epoch point at lr 1e-3)
        return Path(root) / "tune" / f"b64_e{E}" / "e2_dp_mlp_content.json"
    return Path(root) / "tune_ext" / f"lr{TAG[lr]}_C1.0_e{E}" / "e2_dp_mlp_content.json"


def args_for(c):
    return SimpleNamespace(arch="mlp", mode="content", raw_dir="data/raw/ras_eval", pooled=True, epochs=c[1], batch_size=64,
                           lr=c[0], hidden_dim=128, max_grad_norm=1.0, delta=1e-5, folds=FOLDS, val_frac=0.1,
                           accountant="prv", val_split="task")


name = lambda c: f"lr {c[0]:g}, {c[1]} ep"
ckey = lambda c: f"{c[0]:g}|{c[1]}"


class Cells:
    """Validated cells of one results folder, loaded on demand."""

    def __init__(self, root):
        self.root, (self.plat, self.dev, self.build) = root, platform_of(root)
        try:
            _pins.check_inputs("data/raw/ras_eval", "content", True)
            graphs, _, _ = cached_encode("data/raw/ras_eval", "content", True)
        except (SystemExit, Exception) as ex:
            fail(f"pinned inputs: {ex!r}")
        task_ids = np.array([g.task_id for g in graphs])
        self.label_of = {int(g.session_idx): int(g.y.item()) for g in graphs}
        A = args_for(BASE)                                   # split_expect depends on the batch size only (64 everywhere)
        self.expected, self.val_lab = {}, {}
        for s in SEEDS:
            for f, tr, va, te in centralized_split(task_ids, n_folds=FOLDS, val_frac=0.1, seed=s, val_split="task"):
                fp = dps.split_fingerprint(graphs, tr, va, te)
                self.expected[(s, f)] = dps.split_expect(len(tr), len(va), len(te), A, EPS, fp,
                                                         [int(graphs[i].session_idx) for i in te])
                self.val_lab[(s, f)] = [int(graphs[i].y.item()) for i in va]
        self.cache = {}

    def get(self, c, required=False):
        """{(seed, fold): row} of a complete valid cell; None if absent or incomplete (fatal if required)."""
        if c in self.cache:
            if self.cache[c] is None and required:
                fail(f"{path_of(self.root, c)}: missing or incomplete")
            return self.cache[c]
        A, f = args_for(c), path_of(self.root, c)
        if not f.exists():
            if required:
                fail(f"{f}: missing")
            self.cache[c] = None
            return None
        try:
            res = json.loads(f.read_bytes())["results"]
            assert isinstance(res, list)
        except Exception as ex:
            fail(f"{f}: {ex!r}")
        got = {}
        for r in res:
            try:
                sf = self._check(r, c, A, f, got)
            except (AttributeError, KeyError, TypeError, ValueError, IndexError, OverflowError) as ex:
                fail(f"{f}: malformed row: {ex!r}")
            if sf is not None:
                got[sf] = r
        if len(got) != len(SEEDS) * FOLDS:
            if required:
                fail(f"{f}: {len(got)} of {len(SEEDS) * FOLDS} runs")
            got = None
        self.cache[c] = got
        return got

    def _check(self, r, c, A, f, got):
        """Validate one row of cell c (exit 2 on any problem); returns its (seed, fold), or None for a failure record."""
        if not isinstance(r, dict):
            fail(f"{f}: row is not an object")
        s_, fo = r.get("seed"), r.get("fold")
        if not (eps4_ok(r.get("target_epsilon"), "error" in r) and is_int(s_) and s_ in SEEDS and is_int(fo)
                and 0 <= fo < FOLDS and same_json(r.get("config"), dps.run_config(A))):
            fail(f"{f}: row {(r.get('target_epsilon'), s_, fo)} is not a row of this cell (key types, eps 4, config)")
        sf = (s_, fo)
        if "error" in r:                             # the trainer's failure record: this fit is unfinished (re-queue it)
            if set(r) != {"fold", "seed", "target_epsilon", "config", "error"} or not isinstance(r["error"], str):
                fail(f"{f}: malformed failure record {sf}")
            return None
        if sf in got:
            fail(f"{f}: duplicate row {sf}")
        if not dps.valid_row(r, A) or any(r.get(x) != v for x, v in self.expected[sf].items()):
            fail(f"{f}: invalid or mismatched row {sf}")
        vf = r.get("val_final")
        if not (isinstance(vf, dict) and is_int(vf.get("epoch")) and isinstance(vf.get("auroc"), float)
                and math.isfinite(vf["auroc"])) or vf["epoch"] != c[1] - 1:
            fail(f"{f}: row {sf}: final validation record missing, mistyped or not the final epoch")
        if (r.get("max_grad_norm"), r.get("delta"), r.get("accountant")) != (1.0, 1e-5, "prv"):
            fail(f"{f}: row {sf}: recorded C, delta or accountant contradict the config")
        if r["test_labels"] != [self.label_of[i] for i in r["test_session_idx"]] or r["val_labels"] != self.val_lab[sf]:
            fail(f"{f}: row {sf}: labels do not match the recomputed cohorts")
        if abs(roc_auc_score(r["val_labels"], r["val_scores"]) - vf["auroc"]) > 1e-9 or \
                abs(roc_auc_score(r["test_labels"], r["test_scores"]) - r["auroc"]) > 1e-9:
            fail(f"{f}: row {sf}: stored AUROC does not match the saved scores")
        sig = r["noise_multiplier_sigma"]
        if sig != calibrated_sigma(EPS, r["n_train"], 64, c[1]) or \
                abs(fedavg.replay_eps(sig, r["n_train"], r["optimizer_steps"], A) - r["achieved_epsilon"]) > 1e-6:
            fail(f"{f}: row {sf}: sigma is not the calibration for eps 4 or does not reproduce the recorded epsilon")
        v = r.get("versions")
        dev = r["device"] if "device" in r else _pins.producer_of(r)     # inference only for rows without the field
        if not isinstance(v, dict) or any(v.get(x) != p for x, p in _pins.PINS.items()) or v.get("torch") != self.build \
                or dev != self.dev:
            fail(f"{f}: row {sf}: versions {v} / device {dev} violate the pins or the platform "
                 f"({self.dev}, torch {self.build})")
        return sf


def val(C, c, s, f):
    return C.get(c)[(s, f)]["val_final"]["auroc"]


def test(C, c, s, f):
    return C.get(c)[(s, f)]["auroc"]


def paired(C, choice, label):
    """choice: fold -> cell. Paired outer-test differences against the baseline."""
    print(f"\n{label}")
    d = {(s, f): test(C, choice[f], s, f) - test(C, BASE, s, f) for s in SEEDS for f in range(FOLDS)}
    for f in range(FOLDS):
        print(f"   fold {f}: {name(choice[f])}: {st.mean(test(C, choice[f], s, f) for s in SEEDS):.3f} vs baseline "
              f"{st.mean(test(C, BASE, s, f) for s in SEEDS):.3f} | diff {st.mean(d[(s, f)] for s in SEEDS):+.3f}")
    sd = [st.mean(d[(s, f)] for f in range(FOLDS)) for s in SEEDS]
    ci = stats.ttest_1samp(sd, 0).confidence_interval(0.95)
    print(f"   grand mean {st.mean(d.values()):+.4f}; seed means " + " ".join(f"{x:+.4f}" for x in sd)
          + f"; 95% CI over seed means [{ci.low:+.4f}, {ci.high:+.4f}] (df 2, conditional on these folds); "
          f"better in {sum(x > 0 for x in d.values())}/{len(d)}")


def locked(C, path, manifest):
    m, choice, glob = read_locked(path, "tune_select_central.py", central_cell_ok, C.plat, manifest)
    missing = sorted(c for c in {BASE, glob, *choice.values()} if C.get(c) is None)   # baseline too (tune/b64_e50)
    write_manifest(manifest, {
        "selector": "tune_select_central.py", "mode": "locked", "locked_from": str(path), "locked_written": m["written"],
        "platform": C.plat, "device": C.dev, "torch": C.build, "stage": "pending" if missing else "final",
        "nested": {str(f): {"final": list(choice[f])} for f in range(FOLDS)}, "global": {"final": list(glob)},
        "pending_cells": [{"kind": "central", "lr": c[0], "epochs": c[1]} for c in missing]})
    if missing:
        print("Mac-locked fits missing on this replica (run with run_tuning_queue.py --from-manifest " + manifest + "): "
              + ", ".join(name(c) for c in missing))
        sys.exit(3)
    print(f"[S4-final, LOCKED] Mac choices from {path} (written {m['written']}) scored on {C.plat} ({C.dev}, torch {C.build})")
    paired(C, choice, "Paired outer-test differences, Mac-locked nested choice - baseline (lr 1e-3, 50 ep)")
    print(f"\nMac-locked global recipe {name(glob)}: test mean {st.mean(test(C, glob, s, f) for s in SEEDS for f in range(FOLDS)):.3f}"
          f" vs baseline {st.mean(test(C, BASE, s, f) for s in SEEDS for f in range(FOLDS)):.3f} (descriptive)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--manifest", required=True, help="validation-only choice manifest written before any test output "
                                                       "(with --locked: the replica's pending / final record)")
    ap.add_argument("--locked", help="final Mac manifest: score its choices on this folder, no selection")
    a = ap.parse_args()
    C = Cells(a.root)
    if a.locked:
        return locked(C, a.locked, a.manifest)
    for c in CELLS:
        C.get(c, required=True)
    fs = lambda f: (lambda c: None if C.get(c) is None else st.mean(val(C, c, s, f) for s in SEEDS))
    gs = lambda c: None if C.get(c) is None else st.mean(val(C, c, s, f) for s in SEEDS for f in range(FOLDS))
    ingrid, final, disp, pending = {}, {}, {}, set()
    for f in range(FOLDS):
        ingrid[f] = max(CELLS, key=lambda c: (fs(f)(c), -CELLS.index(c)))
        final[f], disp[f], p = resolve(ingrid[f], AXES, fs(f))
        pending.update(p)
    gin = max(CELLS, key=lambda c: (gs(c), -CELLS.index(c)))
    gfin, gdisp, p = resolve(gin, AXES, gs)
    pending.update(p)
    done = sorted(c for c, v in C.cache.items() if v is not None)
    lst = lambda c: None if c is None else list(c)
    write_manifest(a.manifest, {
        "selector": "tune_select_central.py", "platform": C.plat, "device": C.dev, "torch": C.build,
        "stage": "pending" if pending else "final",
        "nested": {str(f): {"in_grid": list(ingrid[f]), "final": lst(final[f]), "boundary": disp[f]} for f in range(FOLDS)},
        "global": {"in_grid": list(gin), "final": lst(gfin), "boundary": gdisp},
        "pending_cells": [{"kind": "central", "lr": c[0], "epochs": c[1]} for c in sorted(pending)],
        "val_means": {ckey(c): {"folds": [fs(f)(c) for f in range(FOLDS)], "global": gs(c)} for c in done}})

    print(f"[S4-final] centralized factorial on {C.plat} ({C.dev}, torch {C.build}); {len(CELLS)} grid cells x 15 runs; "
          f"manifest {a.manifest} written before any test value")
    print("\n(1) Validation means (15 pairs); rows lr, columns epochs " + " ".join(f"{E:>7d}" for E in EPOCHS))
    for lr in LRS:
        print(f"   lr {lr:<7g}" + " ".join(f"{gs((lr, E)):7.3f}" for E in EPOCHS))
    print("\n(2) Nested selection (each fold, own validation only)")
    for f in range(FOLDS):
        print(f"   fold {f}: in grid {name(ingrid[f])} (val {fs(f)(ingrid[f]):.4f}; baseline {fs(f)(BASE):.4f}) -> final "
              f"{name(final[f]) if final[f] else 'PENDING'} | " + "; ".join(disp[f]))
    print(f"\n(3) Global recipe (exploratory curves only): in grid {name(gin)} (mean val {gs(gin):.4f}) -> final "
          f"{name(gfin) if gfin else 'PENDING'} | " + "; ".join(gdisp))
    if pending:
        print("\nOutside cells to run before any test value is shown: " + ", ".join(name(c) for c in sorted(pending)))
        sys.exit(3)
    paired(C, final, "(4) Paired outer-test differences, final nested choice - baseline (lr 1e-3, 50 ep)")
    if final != ingrid:
        paired(C, ingrid, "(4b) Same for the in-grid choices only (main-grid stage)")
    print("\n(5) Descriptive test means (all cells were scored on test during training); rows lr, columns epochs")
    for lr in LRS:
        print(f"   lr {lr:<7g}" + " ".join(f"{st.mean(test(C, (lr, E), s, f) for s in SEEDS for f in range(FOLDS)):7.3f}"
                                         for E in EPOCHS))
    for c in done:
        if c not in CELLS:
            print(f"   outside {name(c)}: {st.mean(test(C, c, s, f) for s in SEEDS for f in range(FOLDS)):.3f}")


if __name__ == "__main__":
    main()
