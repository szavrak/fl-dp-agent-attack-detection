#!/usr/bin/env python3
"""FL + DP vs local-only + DP after EQUAL tuning, Mac, N = 4 hosts, eps = 4. Analysis only.

Shared grid (both methods): lr {1e-3, 3e-3, 1e-2} x local epochs {50, 100} (FL: rounds x 1 local epoch), batch 64, C 1,
delta 1e-5, PRV, MLP, task partition, per-host validation cohort, seeds 7 42 123, 5 frozen outer folds.
  FL: the six cells of the FL tuning grid, each file read ONCE and its eps-4 rows validated row by row with
      fl_tune_select.Cells._check (lr 1e-3 / 50 = the eps-4 rows of fl_E4). Local-only + DP: <root>/local_only_dp_grid/lr{lr}_e{E}/eps4/local_only_dp_val_R1_mlp_task.json,
      validated by local_only_dp_val_R1.valid_row (training = local_only_dp_R1) against the recomputed split,
      with the platform's device / torch / pins and the script's current source digest.
Input guards: a local file must hold exactly one row per (seed, fold) (any duplicate key -> exit 2), and every
validation and test AUROC used here is RECOMPUTED from the saved predictions (FL: final global model's val_scores /
test_scores; local: each host's scores, the ensemble = host probabilities averaged), never read from stored summaries.
Selection (same rule for every arm): within each outer fold, the cell with the highest unrounded mean validation AUROC
over the 3 seeds; ties -> fewer epochs, then lower lr. Arms: FL (final global model), local ensemble (ensemble validation
AUROC), local mean host (mean of the hosts' validation AUROCs). Report: validation and test means per cell and arm;
per-fold choices; paired test contrasts on identical splits (FL vs local rows share the split fingerprint): selected FL
minus selected local ensemble / mean host, each arm's selected cell minus its lr 1e-3 / 50 cell, and per-cell matched
contrasts FL minus local (descriptive). Each contrast: grand mean, 3 seed means of fold-averaged differences, 95% t CI
(df 2, conditional on the five folds), better in n/15 (difference > 1e-12). Exit 2 on any invalid or missing input.

usage (project root): python paper2/scripts/equal_tuning_R1.py paper2/results_R1_local
"""
import argparse, json, statistics as st, sys
from pathlib import Path


def _early_fail(msg):
    print("INPUT INVALID:", msg)
    sys.exit(2)


if Path.cwd().resolve() != Path(__file__).resolve().parent.parent.parent:
    _early_fail("run from the project root of this checkout (the folder that contains paper2/)")
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import numpy as np  # noqa: E402
    import torch  # noqa: E402
    from scipy import stats  # noqa: E402
    from sklearn.metrics import roc_auc_score  # noqa: E402
    from types import SimpleNamespace  # noqa: E402
    import fl_R1 as FL  # noqa: E402
    import fl_tune_select as FTS  # noqa: E402
    import local_only_dp_val_R1 as LV  # noqa: E402
    import _pins  # noqa: E402
    from _cache import cached_encode  # noqa: E402
    from _splits import federated_split  # noqa: E402
    from _tune_common import SEEDS, FOLDS, fail, platform_of, same_json, is_int  # noqa: E402
    import _tune_common as _TC  # noqa: E402

    def _no_dup(pairs):
        keys = [k for k, _ in pairs]
        if len(keys) != len(set(keys)):
            raise ValueError(f"duplicate JSON keys {sorted({k for k in keys if keys.count(k) > 1})}")
        return dict(pairs)
    json.loads(_TC.REG_PATH.read_bytes(), object_pairs_hook=_no_dup)   # the registry itself: no duplicate keys
except (SystemExit, Exception) as ex:
    _early_fail(f"loading the analysis modules / tuning registry failed: {ex!r}")

if not (is_int(FOLDS) and FOLDS == 5 and len(SEEDS) == 3 and all(is_int(x) for x in SEEDS)
        and tuple(SEEDS) == (7, 42, 123)):                          # the registry's design (typed); df 2 relies on it
    _early_fail(f"registry seeds {SEEDS} / folds {FOLDS} are not the frozen 7, 42, 123 / 5")
LRS, EPOCHS = (1e-3, 3e-3, 1e-2), (50, 100)
CELLS = [(lr, E) for E in EPOCHS for lr in LRS]                    # tie order: fewer epochs, then lower lr
TAGS = {1e-3: "1e-3", 3e-3: "3e-3", 1e-2: "1e-2"}
TIE = 1e-12
KEYS = [(s, f) for s in SEEDS for f in range(FOLDS)]


def no_dup_keys(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError(f"duplicate JSON keys {sorted({k for k in keys if keys.count(k) > 1})}")
    return dict(pairs)


def local_args(lr, E):
    return SimpleNamespace(arch="mlp", mode="content", raw_dir="data/raw/ras_eval", pooled=True, partition="task",
                           rounds=E, local_epochs=1, batch_size=64, lr=lr, hidden_dim=128, folds=FOLDS, val_frac=0.1,
                           max_grad_norm=1.0, delta=1e-5, accountant="prv")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("root"); a = ap.parse_args()
    plat, dev, build = platform_of(a.root)
    C = FTS.Cells(a.root)                                         # pins checked inside (exit 2 on failure)
    graphs, label_of = C.graphs, C.label_of
    try:
        digest = _pins.source_digest(LV.SOURCES)
    except Exception as ex:
        fail(f"source digest: {ex!r}")
    task_ids = np.array([g.task_id for g in graphs])
    split = {(s, f): (ph, te) for s in SEEDS for f, ph, te in federated_split(task_ids, FOLDS, 4, 0.1, s, partition="task")}
    for (s, f), (ph, te) in split.items():                       # same split the FL validator uses
        if C.splits[(s, f)][1].tolist() != te.tolist():
            fail(f"split ({s}, {f}) differs from the FL validator's")

    def auc(lab, sc):
        return float(roc_auc_score(lab, sc))

    fl_val, fl_test, lo = {}, {}, {}
    for lr, E in CELLS:
        c = (lr, 64, 1.0, E, 1)
        fpath = FTS.path_of(a.root, c)                           # ONE read: the same parsed rows are checked,
        try:                                                     # validated and scored
            raw = json.loads(fpath.read_bytes(), object_pairs_hook=no_dup_keys)["results"]
            assert isinstance(raw, list) and all(isinstance(r, dict) for r in raw)
        except Exception as ex:
            fail(f"{fpath}: {ex!r}")
        A_fl = FTS.args_for(c)
        is4 = lambda r: (type(r.get("target_epsilon")) is float or (FTS.is_failure(r) and is_int(r.get("target_epsilon")))) \
            and r.get("target_epsilon") == 4                      # the selector's eps-4 typing (eps4_ok)
        if c == FTS.BASE:                                         # shared E4 file: EVERY row must be a planned-config row
            for r in raw:                                         # at an E4 budget (the selector's eligibility check)
                e = r.get("target_epsilon")
                legit = same_json(r.get("config"), FL.run_config(A_fl)) and is_int(r.get("n_hosts")) \
                    and r["n_hosts"] == 4 and is_int(r.get("seed")) and r["seed"] in SEEDS and is_int(r.get("fold")) \
                    and 0 <= r["fold"] < FOLDS and ("error" not in r or FTS.is_failure(r)) and (
                        e in ("clip", "inf") and isinstance(e, str) or type(e) is float and e in FTS.E4_BUDGETS
                        or FTS.is_failure(r) and is_int(e) and e in FTS.E4_BUDGETS)
                if not legit:
                    fail(f"{fpath}: row with budget {e!r} is not a planned-config row at an E4 budget")
        elif not all(is4(r) for r in raw):                        # fl_tune cells hold eps-4 rows only
            fail(f"{fpath}: rows at other budgets or with mistyped budgets in a tuning cell")
        eps4 = [r for r in raw if is4(r)]
        ks = [(r.get("seed"), r.get("fold")) for r in eps4]
        if len(ks) != len(set(ks)) or set(ks) != set(KEYS):
            fail(f"{fpath}: the eps-4 rows are not exactly one per (seed, fold) (duplicates, failure records beside "
                 "a success, or missing)")
        rows = {}
        for r in eps4:                                           # the selector's own per-row validation
            try:
                sf = C._check(r, c, A_fl, fpath, graphs, rows)
            except (AttributeError, KeyError, TypeError, ValueError, IndexError, OverflowError, ZeroDivisionError) as ex:
                fail(f"{fpath}: malformed row: {ex!r}")
            if sf is None:
                fail(f"{fpath}: failure record for {(r.get('seed'), r.get('fold'))}")
            rows[sf] = r
        for k in KEYS:
            r = rows[k]
            fl_val[(lr, E, *k)] = auc(r["val_labels"], r["val_scores"])
            fl_test[(lr, E, *k)] = auc(r["test_labels"], r["test_scores"])
        A = local_args(lr, E)
        path = Path(a.root) / "local_only_dp_grid" / f"lr{TAGS[lr]}_e{E}" / "eps4" / "local_only_dp_val_R1_mlp_task.json"
        try:
            res = json.loads(path.read_bytes(), object_pairs_hook=no_dup_keys)["results"]
            assert isinstance(res, list)
        except Exception as ex:
            fail(f"{path}: {ex!r}")
        seen = set()
        for r in res:
            try:
                k = LV.key_of(r)
                if k is None or k[0] != "4.0" or k[1] != 4 or (k[2], k[3]) not in split or (k[2], k[3]) in seen:
                    fail(f"{path}: row {k} is not in the grid or is a duplicate key")
                s, f = k[2], k[3]
                seen.add((s, f))
                ph, te = split[(s, f)]
                hx = FL.host_expect(ph, A, 4.0)
                exp = {"base": {"split_fingerprint": FL.fingerprint(graphs, ph, te), "n_test": len(te),
                                "test_session_idx": [int(graphs[i].session_idx) for i in te],
                                "host_ids": hx["host_ids"], "host_sizes": hx["host_sizes"]},
                       "host_steps_per_epoch": hx["host_steps_per_epoch"],
                       "val_session_idx": [int(graphs[i].session_idx) for i in LV.val_ids_of(ph)]}
                v = r.get("versions")
                if not (isinstance(v, dict) and v.get("torch") == build
                        and all(v.get(x) == p for x, p in _pins.PINS.items())) \
                        or not LV.valid_row(r, A, exp, label_of, {"device": dev, "source_digest": digest}):
                    fail(f"{path}: row {k} fails validation (platform {dev} / torch {build} / digest {digest[:10]})")
                fr = rows[(s, f)]
                if not (same_json(fr["test_session_idx"], r["test_session_idx"])
                        and same_json(fr["val_session_idx"], r["val_session_idx"])
                        and fr["split_fingerprint"] == r["split_fingerprint"]):
                    fail(f"{path}: row {k} is not on the FL row's split")
            except SystemExit:
                raise
            except Exception as ex:
                fail(f"{path}: malformed row: {ex!r}")
            HV, HT = r["host_val_scores"], r["host_test_scores"]
            lo[(lr, E, s, f)] = {"ens_val": auc(r["val_labels"], np.mean(HV, axis=0)),
                                 "ens_test": auc(r["test_labels"], np.mean(HT, axis=0)),
                                 "host_val": st.mean(auc(r["val_labels"], x) for x in HV),
                                 "host_test": st.mean(auc(r["test_labels"], x) for x in HT)}
        if seen != set(KEYS):
            fail(f"{path}: {len(set(KEYS) - seen)} (seed, fold) rows missing")

    arms = {"FL": (lambda c, s, f: fl_val[(*c, s, f)], lambda c, s, f: fl_test[(*c, s, f)]),
            "local ensemble": (lambda c, s, f: lo[(*c, s, f)]["ens_val"], lambda c, s, f: lo[(*c, s, f)]["ens_test"]),
            "local mean host": (lambda c, s, f: lo[(*c, s, f)]["host_val"], lambda c, s, f: lo[(*c, s, f)]["host_test"])}
    choice = {}
    for arm, (vf, _) in arms.items():
        for f in range(FOLDS):
            best = None
            for c in CELLS:                                       # strict > keeps the earlier cell on ties
                m = st.mean(vf(c, s, f) for s in SEEDS)
                if best is None or m > best[1]:
                    best = (c, m)
            choice[(arm, f)] = best[0]

    def contrast(x, y):
        d = {k: x[k] - y[k] for k in KEYS}
        sm = [st.mean(d[(s, f)] for f in range(FOLDS)) for s in SEEDS]
        ci = stats.ttest_1samp(sm, 0).confidence_interval(0.95)
        return (f"{st.mean(d.values()):+7.3f}  {' '.join(f'{v:+.3f}' for v in sm):>20s}  [{ci.low:+.4f}, {ci.high:+.4f}]"
                f"  {sum(v > TIE for v in d.values()):>2d}/15")

    sel_test = lambda arm: {(s, f): arms[arm][1](choice[(arm, f)], s, f) for s, f in KEYS}
    cell_test = lambda arm, c: {(s, f): arms[arm][1](c, s, f) for s, f in KEYS}
    name = lambda c: f"lr {c[0]:g} / {c[1]} ep"
    print(f"[equal-tuning] {plat} ({dev}, torch {build}); N = 4, eps = 4; FL vs local-only + DP on the shared grid "
          f"lr {{1e-3, 3e-3, 1e-2}} x {{50, 100}} epochs; all AUROCs recomputed from saved predictions; 90 FL + 90 local runs")
    print("\n(1) Mean AUROC per cell (15 runs): validation / test")
    print(f"{'cell':>18s} {'FL':>15s} {'local ensemble':>17s} {'local mean host':>17s}")
    for c in CELLS:
        cols = [f"{st.mean(arms[arm][0](c, s, f) for s, f in KEYS):.3f} / {st.mean(arms[arm][1](c, s, f) for s, f in KEYS):.3f}"
                for arm in arms]
        print(f"{name(c):>18s} {cols[0]:>15s} {cols[1]:>17s} {cols[2]:>17s}")
    print("\n(2) Per-fold choices (validation, mean over 3 seeds; ties -> fewer epochs, then lower lr)")
    for arm in arms:
        print(f"  {arm:>16s}: " + "; ".join(f"f{f} {name(choice[(arm, f)])}" for f in range(FOLDS)))
    hdr = f"{'':34s}{'diff':>7s}  {'seed means ' + '/'.join(map(str, SEEDS)):>20s}  {'95% CI (df 2)':>16s}  better"
    print("\n(3) Paired test contrasts after equal tuning\n" + hdr)
    print(f"{'FL - local ensemble':>34s} " + contrast(sel_test("FL"), sel_test("local ensemble")))
    print(f"{'FL - local mean host':>34s} " + contrast(sel_test("FL"), sel_test("local mean host")))
    for arm in arms:
        print(f"{arm + ' selected - lr 1e-3 / 50':>34s} " + contrast(sel_test(arm), cell_test(arm, (1e-3, 50))))
    print("\n(4) Matched schedule, FL minus local (descriptive, every cell)\n" + hdr)
    for c in CELLS:
        print(f"{name(c) + ', FL - ensemble':>34s} " + contrast(cell_test("FL", c), cell_test("local ensemble", c)))
        print(f"{name(c) + ', FL - mean host':>34s} " + contrast(cell_test("FL", c), cell_test("local mean host", c)))
    print("\nCIs: t over the 3 seed means of fold-averaged paired differences (df 2), conditional on the five frozen "
          "folds. For selected arms (3) the intervals hold the observed fold choices fixed: the same seeds select and "
          "test, so they omit the uncertainty of repeating the selection (nominal, seed-level). Matched-cell intervals "
          "(4) are pointwise. Per-fit privacy accounting only; the selection is not privacy-accounted (for either "
          "method). Better = difference > 1e-12.")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException as ex:
        fail(f"unexpected error: {ex!r}")
