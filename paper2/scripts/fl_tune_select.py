#!/usr/bin/env python3
"""Federated DP tuning, frozen factorial (tuning_registry_R1.json, frozen, amendment 1): selection and report.

Main grid: lr {3e-4, 6e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2} x total local epochs T {50, 100, 200, 300} x local epochs per
round L {1, 2, 5} (rounds = T / L), batch 64, C 1; E4 setting (N = 4, task partition, MLP, eps 4, per-host validation
cohort), seeds 7 42 123, 5 frozen outer folds. The planned cell (lr 1e-3, T 50, L 1) is read from fl_E4/fl_R1_mlp_task.json
(every row of that file must be the planned config, 4 hosts, a registered seed and fold, at an E4 budget: clip, 0.5, 1, 2, 4,
8, inf; every row with an error field must be an exact trainer failure record; its eps-4 rows are used);
all others, outside (boundary) cells and screen follow-ups from
fl_tune/lr{lr}_B{B}_C{C}_T{T}_L{L}/fl_R1_mlp_task.json, which must hold only rows of their cell.
Screen: batch {32, 64, 128} x C {0.1, 1, 2} at lr 3e-3, T 100, L 1 (B 64 / C 1 is the main-grid cell).
Every row is validated: key types (numeric eps 4, 4 hosts, integer seed and fold), one row per (seed, fold), expected
configuration, recomputed split and validation cohort (fingerprint, test and validation session order), host sizes and Opacus
steps (fl_R1.host_expect), fl_R1.valid_row with the platform producer (device, and the source digest of the current FL
trainer for every row), torch build of the platform, pinned versions, host sigmas equal to Opacus' calibration for eps 4 and
the host's schedule (B, T epochs).
Selection metric: round_trace[-1].val_auroc (final round, global model, union of the hosts' held-out sessions), unrounded mean
over the 3 seeds per fold (NESTED, primary) or over all 15 pairs (GLOBAL recipe, exploratory tuned E4 curve).
Order (registry amendment 1): main grid (ties: baseline, shorter T, fewer rounds, lower lr) -> boundary procedure
(_tune_common.resolve; lr, then T, then L; L = 1 is the physical lower bound) -> screen: best batch / C pair (ties: (64, 1),
then smaller batch, then smaller C); if it is not (64, 1), the pair at the resolved lr and schedule (an identical fit is
reused) replaces the choice only if its validation mean is strictly higher. Per fold and globally.
The validation-only manifest (--manifest; candidate means per fold and global, every stage's choice, dispositions, pending
cells) is written first; test values are printed only when nothing is pending: paired outer-test differences final choice -
baseline (per fold and seed, grand mean, 95% t CI over the 3 seed means, df 2), the same for the main-grid-only choice, and
descriptive test means. --locked MAC_MANIFEST (replica folder only): no selection; the lock must be this selector's final Mac
manifest under the current registry and FL trainer digest. Fits of the locked choices still missing on the replica are
written as pending cells to --manifest (run_tuning_queue.py --from-manifest) and the script exits 3; once present, the Mac
choices are scored here. The no-test-output guarantee covers these reports (trainer job logs carry per-fit test metrics and
are not read here). FL rows always record their device (no build-based inference). In fl_E4 the baseline slice (its config, numeric eps 4) is selected first, then validated like any file.
A trainer failure record (exactly the trainer's error-row fields, this cell's config, a registered seed and fold) marks
that fit unfinished: the cell is incomplete (pending if dispatchable) instead of invalid.
Exit 0 complete, 2 invalid, malformed or missing grid input, 3 cells pending (no test values printed).

usage (project root): python paper2/scripts/fl_tune_select.py <results_dir> --manifest out.json [--locked mac_manifest.json]
"""
import argparse, json, statistics as st, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fl_R1  # noqa: E402
import _pins  # noqa: E402
from lira_train import calibrated_sigma  # noqa: E402
from _cache import cached_encode  # noqa: E402
from _splits import federated_split  # noqa: E402
from _tune_common import (FZ, SEEDS, FOLDS, LRS, LR_LADDER, TS, LS, T_LADDER, L_LADDER, TAG, fail, platform_of,  # noqa: E402
                          is_int, resolve, write_manifest, read_locked, fl_cell_ok, same_json, eps4_ok)

EPS = 4.0
E4_BUDGETS = (0.5, 1.0, 2.0, 4.0, 8.0)          # numeric E4 budgets (plus 'clip' and 'inf') in fl_E4/fl_R1_mlp_task.json
AXES = [("lr", 0, LR_LADDER, LRS), ("T", 3, T_LADDER, TS), ("L", 4, L_LADDER, LS)]
BASE = (1e-3, 64, 1.0, 50, 1)
MAIN = sorted([(lr, 64, 1.0, T, L) for lr in LRS for T in TS for L in LS],
              key=lambda c: (c != BASE, c[3], c[3] // c[4], c[0]))          # registry tie order
SA = FZ["screen"]["anchor"]
SCREEN = [(SA["lr"], B, C, SA["total_local_epochs"], SA["local_epochs_per_round"])
          for B in FZ["screen"]["batch_size"] for C in FZ["screen"]["max_grad_norm"]]
DIGEST = _pins.source_digest(fl_R1.SOURCES)


def is_failure(r):
    """Exactly the FL trainer's failure-record shape (fl_R1.py: key fields, config and a string error)."""
    return set(r) == {"target_epsilon", "n_hosts", "seed", "fold", "config", "error"} and isinstance(r["error"], str)


def path_of(root, c):
    if c == BASE:
        return Path(root) / "fl_E4" / "fl_R1_mlp_task.json"
    lr, B, C, T, L = c
    return Path(root) / "fl_tune" / f"lr{TAG[lr]}_B{B}_C{C}_T{T}_L{L}" / "fl_R1_mlp_task.json"


def args_for(c):
    lr, B, C, T, L = c
    return SimpleNamespace(arch="mlp", mode="content", raw_dir="data/raw/ras_eval", pooled=True, partition="task",
                           rounds=T // L, local_epochs=L, batch_size=B, lr=lr, hidden_dim=128, folds=FOLDS, val_frac=0.1,
                           delta=1e-5, max_grad_norm=C, accountant="prv", eps_every=5, val_cohort="per_host")


name = lambda c: f"lr {c[0]:g}, B {c[1]}, C {c[2]:g}, T {c[3]}, L {c[4]} ({c[3] // c[4]} rounds)"
ckey = lambda c: "|".join(f"{x:g}" for x in c)
lst = lambda c: None if c is None else list(c)


class Cells:
    """Validated cells of one results folder, loaded on demand."""

    def __init__(self, root):
        self.root, (self.plat, self.dev, self.build) = root, platform_of(root)
        try:
            _pins.check_inputs("data/raw/ras_eval", "content", True)
            self.graphs, _, _ = cached_encode("data/raw/ras_eval", "content", True)
        except (SystemExit, Exception) as ex:
            fail(f"pinned inputs: {ex!r}")
        task_ids = np.array([g.task_id for g in self.graphs])
        self.label_of = {int(g.session_idx): int(g.y.item()) for g in self.graphs}
        self.splits = {(s, f): (ph, te) for s in SEEDS
                       for f, ph, te in federated_split(task_ids, FOLDS, 4, 0.1, s, partition="task")}
        self.cache = {}

    def get(self, c, required=False):
        """{(seed, fold): row} of a complete valid cell; None if absent or incomplete (fatal if required)."""
        if c in self.cache:
            if self.cache[c] is None and required:
                fail(f"{path_of(self.root, c)}: missing or incomplete")
            return self.cache[c]
        A, f, g = args_for(c), path_of(self.root, c), self.graphs
        if c[3] % c[4]:
            fail(f"invalid schedule {c}")
        if not f.exists():
            if required:
                fail(f"{f}: missing")
            self.cache[c] = None
            return None
        try:
            rows = json.loads(f.read_bytes())["results"]
            assert isinstance(rows, list)
        except Exception as ex:
            fail(f"{f}: {ex!r}")
        if c == BASE:                      # shared E4 file: every row is the planned config at one of the seven E4 budgets
            other = []
            for r in rows:
                e = r.get("target_epsilon") if isinstance(r, dict) else None
                legit = isinstance(r, dict) and same_json(r.get("config"), fl_R1.run_config(A)) \
                    and is_int(r.get("n_hosts")) and r["n_hosts"] == 4 \
                    and is_int(r.get("seed")) and r["seed"] in SEEDS and is_int(r.get("fold")) and 0 <= r["fold"] < FOLDS \
                    and ("error" not in r or is_failure(r)) and (
                        e in ("clip", "inf") and isinstance(e, str) or isinstance(e, float) and e in E4_BUDGETS
                        or is_failure(r) and is_int(e) and e in E4_BUDGETS)
                if not legit:
                    fail(f"{f}: row with budget {e!r} is not a planned-config row at an E4 budget")
                if e != 4:
                    other.append(r)
            rows = [r for r in rows if not any(r is o for o in other)]   # the eps-4 slice, validated below
        got = {}
        for r in rows:
            try:
                sf = self._check(r, c, A, f, g, got)
            except (AttributeError, KeyError, TypeError, ValueError, IndexError, OverflowError, ZeroDivisionError) as ex:
                fail(f"{f}: malformed row: {ex!r}")
            if sf is not None:
                got[sf] = r
        if len(got) != len(SEEDS) * FOLDS:
            if required:
                fail(f"{f}: {len(got)} of {len(SEEDS) * FOLDS} runs")
            got = None
        self.cache[c] = got
        return got

    def _check(self, r, c, A, f, g, got):
        """Validate one row of cell c (exit 2 on any problem); returns its (seed, fold), or None for a failure record."""
        if not isinstance(r, dict):
            fail(f"{f}: row is not an object")
        s_, fo = r.get("seed"), r.get("fold")
        if not (eps4_ok(r.get("target_epsilon"), "error" in r) and is_int(r.get("n_hosts")) and r["n_hosts"] == 4
                and is_int(s_) and s_ in SEEDS and is_int(fo) and 0 <= fo < FOLDS
                and same_json(r.get("config"), fl_R1.run_config(A))):
            fail(f"{f}: row {(r.get('target_epsilon'), r.get('n_hosts'), s_, fo)} is not a row of this cell "
                 "(key types, eps 4, hosts, config)")
        sf = (s_, fo)
        if "error" in r:                             # the trainer's failure record: this fit is unfinished (re-queue it)
            if not is_failure(r):
                fail(f"{f}: malformed failure record {sf}")
            return None
        if sf in got:
            fail(f"{f}: duplicate row {sf}")
        ph, te = self.splits[sf]
        val_ids = [i for ht, hv in ph if len(ht) for i in hv]
        exp = {"split_fingerprint": fl_R1.fingerprint(g, ph, te), "n_test": len(te), "n_val": len(val_ids),
               "test_session_idx": [int(g[i].session_idx) for i in te],
               "val_session_idx": [int(g[i].session_idx) for i in val_ids], **fl_R1.host_expect(ph, A, EPS)}
        if r.get("host_sigma") != [calibrated_sigma(EPS, n, c[1], c[3]) for n in exp["host_sizes"]]:   # before any replay
            fail(f"{f}: row {sf}: host sigmas are not the calibration for eps 4")
        v = r.get("versions")
        if not isinstance(v, dict) or v.get("torch") != self.build or any(v.get(x) != p for x, p in _pins.PINS.items()) \
                or not fl_R1.valid_row(r, A, exp, self.label_of, {"device": self.dev, "source_digest": DIGEST}):
            fail(f"{f}: row {sf} fails validation (platform {self.dev} / torch {self.build} / digest {DIGEST[:10]})")
        return sf


def val(C, c, s, f):
    return C.get(c)[(s, f)]["round_trace"][-1]["val_auroc"]


def test(C, c, s, f):
    return C.get(c)[(s, f)]["auroc"]


def paired(C, choice, label):
    print(f"\n{label}")
    d = {(s, f): test(C, choice[f], s, f) - test(C, BASE, s, f) for s in SEEDS for f in range(FOLDS)}
    for f in range(FOLDS):
        print(f"   fold {f}: {name(choice[f])}: {st.mean(test(C, choice[f], s, f) for s in SEEDS):.3f} vs baseline "
              f"{st.mean(test(C, BASE, s, f) for s in SEEDS):.3f} | diff {st.mean(d[(s, f)] for s in SEEDS):+.3f}")
    sd = [st.mean(d[(s, f)] for f in range(FOLDS)) for s in SEEDS]
    ci = stats.ttest_1samp(sd, 0).confidence_interval(0.95)
    print(f"   grand mean {st.mean(d.values()):+.4f}; seed means " + " ".join(f"{x:+.4f}" for x in sd)
          + f"; 95% CI over seed means [{ci.low:+.4f}, {ci.high:+.4f}] (df 2); better in "
          f"{sum(x > 0 for x in d.values())}/{len(d)}")


def screen_stage(C, b, score):
    """Registry screen rule for the boundary-resolved choice b. Returns (winning pair, follow-up cell or None, final or None)."""
    w = max(SCREEN, key=lambda c: (score(c), c[1:3] == (64, 1.0), -c[1], -c[2]))
    if w[1:3] == (64, 1.0):
        return w[1:3], None, b
    fc = (b[0], w[1], w[2], b[3], b[4])
    s = score(fc)
    if s is None:
        return w[1:3], fc, None
    return w[1:3], fc, (fc if s > score(b) else b)


def locked(C, path, manifest):
    m, choice, glob = read_locked(path, "fl_tune_select.py", fl_cell_ok, C.plat, manifest, fl_digest=DIGEST)
    C.get(BASE, required=True)                       # planned cell in the shared E4 file: never dispatched from a manifest
    missing = sorted(c for c in {glob, *choice.values()} if C.get(c) is None)
    write_manifest(manifest, {
        "selector": "fl_tune_select.py", "mode": "locked", "locked_from": str(path), "locked_written": m["written"],
        "platform": C.plat, "device": C.dev, "torch": C.build, "fl_digest": DIGEST, "stage": "pending" if missing else "final",
        "nested": {str(f): {"final": list(choice[f])} for f in range(FOLDS)}, "global": {"final": list(glob)},
        "pending_cells": [{"kind": "fl", "lr": c[0], "B": c[1], "C": c[2], "T": c[3], "L": c[4]} for c in missing]})
    if missing:
        print("Mac-locked fits missing on this replica (run with run_tuning_queue.py --from-manifest " + manifest + "): "
              + ", ".join(name(c) for c in missing))
        sys.exit(3)
    print(f"[FL-tune, LOCKED] Mac choices from {path} (written {m['written']}) scored on {C.plat} ({C.dev}, torch {C.build})")
    paired(C, choice, "Paired outer-test differences, Mac-locked nested choice - baseline (lr 1e-3, T 50, L 1)")
    print(f"\nMac-locked global recipe {name(glob)}: test mean "
          f"{st.mean(test(C, glob, s, f) for s in SEEDS for f in range(FOLDS)):.3f} vs baseline "
          f"{st.mean(test(C, BASE, s, f) for s in SEEDS for f in range(FOLDS)):.3f} (descriptive)")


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
    for c in MAIN + SCREEN:
        C.get(c, required=True)
    fs = lambda f: (lambda c: None if C.get(c) is None else st.mean(val(C, c, s, f) for s in SEEDS))
    gs = lambda c: None if C.get(c) is None else st.mean(val(C, c, s, f) for s in SEEDS for f in range(FOLDS))
    pending, stages = set(), {}
    for unit, score in [(str(f), fs(f)) for f in range(FOLDS)] + [("global", gs)]:
        g = max(MAIN, key=lambda c: (score(c), -MAIN.index(c)))
        b, disp, p = resolve(g, AXES, score)
        pending.update(p)
        pair, fc, fin = (None, None, None) if b is None else screen_stage(C, b, score)
        if fc is not None and fin is None:
            pending.add(fc)
        stages[unit] = {"in_grid": g, "boundary_resolved": b, "boundary": disp, "screen_pair": pair, "follow_up": fc,
                        "final": fin}
    done = sorted(c for c, v in C.cache.items() if v is not None)
    js = lambda u: {k: (lst(v) if isinstance(v, tuple) and k != "screen_pair" else v) for k, v in stages[u].items()}
    write_manifest(a.manifest, {
        "selector": "fl_tune_select.py", "platform": C.plat, "device": C.dev, "torch": C.build, "fl_digest": DIGEST,
        "stage": "pending" if pending else "final",
        "nested": {str(f): js(str(f)) for f in range(FOLDS)}, "global": js("global"),
        "pending_cells": [{"kind": "fl", "lr": c[0], "B": c[1], "C": c[2], "T": c[3], "L": c[4]} for c in sorted(pending)],
        "val_means": {ckey(c): {"folds": [fs(f)(c) for f in range(FOLDS)], "global": gs(c)} for c in done}})

    print(f"[FL-tune] {C.plat} ({C.dev}, torch {C.build}, FL digest {DIGEST[:10]}); main grid {len(MAIN)} cells, screen "
          f"{len(SCREEN)} cells, 15 runs each; manifest {a.manifest} written before any test value")
    print("\n(1) Main-grid validation means (15 pairs); rows lr, columns T/L")
    cols = [(T, L) for T in TS for L in LS]
    print("   " + " " * 10 + " ".join(f"{T:>4d}/{L:<2d}" for T, L in cols))
    for lr in LRS:
        print(f"   lr {lr:<6g}" + " ".join(f"{gs((lr, 64, 1.0, T, L)):7.3f}" for T, L in cols))
    print("\n(2) Screen (lr 3e-3, T 100, L 1): validation means by batch x C (15 pairs)")
    for B in FZ["screen"]["batch_size"]:
        print(f"   batch {B:>3d}: " + "  ".join(f"C {C_:g}: {gs((SA['lr'], B, C_, 100, 1)):.3f}"
                                             for C_ in FZ["screen"]["max_grad_norm"]))
    print("\n(3) Choices per fold (own validation only) and global recipe (exploratory tuned E4 curve)")
    for u, x in stages.items():
        sc = fs(int(u)) if u != "global" else gs
        print(f"   {u}: in grid {name(x['in_grid'])} (val {sc(x['in_grid']):.4f}; baseline {sc(BASE):.4f}) | "
              + "; ".join(x["boundary"]))
        if x["boundary_resolved"] is not None:
            print(f"      boundary-resolved {name(x['boundary_resolved'])}; screen pair B {x['screen_pair'][0]}, "
                  f"C {x['screen_pair'][1]:g}" + (f"; follow-up {name(x['follow_up'])}" if x["follow_up"] else "")
                  + f" -> final {name(x['final']) if x['final'] else 'PENDING'}")
    if pending:
        print("\nCells to run before any test value is shown: " + ", ".join(name(c) for c in sorted(pending)))
        sys.exit(3)
    final = {f: stages[str(f)]["final"] for f in range(FOLDS)}
    ingrid = {f: stages[str(f)]["in_grid"] for f in range(FOLDS)}
    paired(C, final, "(4) Paired outer-test differences, final nested choice - baseline (lr 1e-3, T 50, L 1)")
    if final != ingrid:
        paired(C, ingrid, "(4b) Same for the main-grid choices only (before boundary and screen stages)")
    print("\n(5) Descriptive test means (scored during training); rows lr, columns T/L")
    for lr in LRS:
        print(f"   lr {lr:<6g}" + " ".join(f"{st.mean(test(C, (lr, 64, 1.0, T, L), s, f) for s in SEEDS for f in range(FOLDS)):7.3f}"
                                        for T, L in cols))
    for c in done:
        if c not in MAIN:
            print(f"   {'screen' if c in SCREEN else 'outside/follow-up'} {name(c)}: "
                  f"{st.mean(test(C, c, s, f) for s in SEEDS for f in range(FOLDS)):.3f}")


if __name__ == "__main__":
    main()
