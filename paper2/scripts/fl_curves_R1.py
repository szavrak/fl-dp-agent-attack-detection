#!/usr/bin/env python3
"""FL curves on one platform (Mac primary): original vs tuned recipe, N = 4 / 8 / 16 hosts, FL vs
local-only. Analysis only; nothing is trained.

Inputs (<root> = paper2/results_R1_local or paper2/results_R1), MLP, task partition, per-host validation, batch 64, C 1,
seeds 7 42 123, 5 frozen outer folds, budgets clip 0.5 1 2 4 8 inf:
  original recipe (lr 1e-3, 50 rounds x 1 local epoch): N=4 <root>/fl_E4/fl_R1_mlp_task.json;
      N=8 / 16 <root>/fl_E4_N{8,16}/eps{e}/fl_R1_mlp_task.json
  tuned recipe = the global FL choice locked in results_R1_local/selection/fl_manifest_mac.json (final Mac selection
      manifest of fl_tune_select.py under the current registry, no pending cells): <root>/fl_E4_tuned{,_N8,_N16}/eps{e}/...
  local-only (no aggregation, no DP, original recipe): <root>/local_only/local_only_R1_mlp_task.json, N = 4 / 8 / 16.
  local-only + DP (no aggregation, FL's per-host DP-SGD, original recipe; scripts/local_only_dp_R1.py):
      <root>/local_only_dp/eps{e}/local_only_dp_R1_mlp_task.json, N = 4 / 8 / 16 per budget; and at the tuned FL
      recipe (lr 1e-2, 100 local epochs), eps 4 / 8: <root>/local_only_dp_lr1e-2_e100/eps{4,8}/ (section 6).
Pinned cache and frozen folds are read as verified bytes; every recomputed outer test fold must equal the frozen fold.
Rows: every file holds exactly the rows of its grid (no error rows, no other rows; type-strict config; JSON duplicate
keys rejected). FL rows pass fl_R1.valid_row against the recomputed split (fingerprint, cohorts, host roster, sizes,
steps, per-round trace, final per-host epsilon replay, labels, AUROCs from the saved scores; split fields, labels,
counters, round numbers, AUROC and sigmas also type-strict), the platform's device / torch build /
library pins / current FL source digest, and for finite budgets host sigmas equal to Opacus' calibration for (eps, host
size, 64, rounds x local epochs). Local-only rows pass local_only_R1.valid_row against the recomputed split, with the
platform's producer and the current local-only source digest. Local-only + DP rows pass local_only_dp_R1.valid_row
(type-strict split, labels, counters; local_only_R1.valid_row; sigma = PRV calibration for the row's budget; final eps
replay) with the current local-only-DP source digest, and for each matched eps = inf fit its host test-score arrays
must equal the local-only fit's exactly
(same host test scores). Exit 2 on any invalid or missing input, or any unexpected error.
Report: (1) mean outer-test AUROC (15 runs) per N x recipe x budget; (2) tuned - original per N and budget; (3) N = 8 and
N = 16 minus N = 4 per recipe and budget; (4) FL (original recipe) at each budget minus local-only (mean host AUROC; and
the ensemble of the host models, i.e. host probabilities averaged at evaluation), same N. Local-only training uses no model
averaging and no DP: at finite eps the contrast includes the effect of DP; eps = inf is the matched no-DP comparison; (5) FL (original recipe) minus local-only + DP at the SAME budget and N
(at finite eps the same accounted per-fit, per-host PRV bound; 'clip' and 'inf' are controls without a finite
guarantee; mean host AUROC and ensemble). Paired on (seed, fold): identical outer-test sessions
(FL vs FL), identical split fingerprint (FL vs local-only, local-only + DP). Each contrast: grand mean, the 3 seed means
of fold-averaged differences, 95% t CI over them (df 2, conditional on the five frozen folds), better in n/15, where a
difference is a win only if it exceeds 1e-12; a tie has |difference| <= 1e-12. Every AUROC used in the tables and
contrasts is recomputed from the saved scores (FL: test scores; local: each host's test scores, the ensemble = their
mean), never read from the stored summaries.

usage (project root): python paper2/scripts/fl_curves_R1.py paper2/results_R1_local
Five-seed mode: python paper2/scripts/fl_curves_R1.py paper2/results_R1_5seeds --five-seed
  reads the merged folder of scripts/merge_seeds_R1.py (seeds 7, 42, 123 from results_R1_local plus 456, 789), checks the
  rows exactly as above with the Mac platform and the seeds 7, 42, 123, 456, 789, and reports only the original recipe,
  local-only and local-only + DP (sections 1, 3, 4, 5); the tuned recipe (sections 2, 6) stays at the registry's three
  seeds and is not read. CIs then use the five seed means (df 4).
"""
import argparse, hashlib, io, json, statistics as st, sys
from pathlib import Path
from types import SimpleNamespace

def _early_fail(msg):
    print("INPUT INVALID:", msg)
    sys.exit(2)


if Path.cwd().resolve() != Path(__file__).resolve().parent.parent.parent:  # noqa: E305
    _early_fail("run from the project root of this checkout (the folder that contains paper2/)")
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:                                       # _tune_common reads the registry at import: a failure is an input error
    import numpy as np  # noqa: E402
    import torch  # noqa: E402
    from scipy import stats  # noqa: E402
    import fl_R1  # noqa: E402
    import local_only_dp_R1 as LD  # noqa: E402
    import local_only_R1 as LO  # noqa: E402
    import _pins  # noqa: E402
    from lira_train import calibrated_sigma  # noqa: E402
    from _splits import federated_split  # noqa: E402
    from _tune_common import (SEEDS, FOLDS, REG_SHA, PLATFORM, fail, platform_of, same_json, fl_cell_ok,  # noqa: E402
                              is_int)
except (SystemExit, Exception) as ex:
    _early_fail(f"loading the analysis modules / tuning registry failed: {ex!r}")

if tuple(SEEDS) != (7, 42, 123) or FOLDS != 5:                     # the registry's design; df 2 relies on it
    _early_fail(f"registry seeds {SEEDS} / folds {FOLDS} are not the frozen 7, 42, 123 / 5")
CONDS = ("clip", "0.5", "1", "2", "4", "8", "inf")
FINITE = {0.5: "0.5", 1.0: "1", 2.0: "2", 4.0: "4", 8.0: "8"}          # exact float budget -> label
NS = (4, 8, 16)
TIE = 1e-12                                                            # |difference| <= TIE: a tie, not a win
FL_MANIFEST = "paper2/results_R1_local/selection/fl_manifest_mac.json"
ORIGINAL = (1e-3, 64, 1.0, 50, 1)                                      # lr, B, C, T (total local epochs), L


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


def fl_args(c):
    lr, B, C, T, L = c
    return SimpleNamespace(arch="mlp", mode="content", raw_dir="data/raw/ras_eval", pooled=True, partition="task",
                           rounds=T // L, local_epochs=L, batch_size=B, lr=lr, hidden_dim=128, folds=FOLDS, val_frac=0.1,
                           delta=1e-5, max_grad_norm=C, accountant="prv", eps_every=5, val_cohort="per_host")


def lo_args():
    return SimpleNamespace(arch="mlp", mode="content", raw_dir="data/raw/ras_eval", pooled=True, partition="task",
                           rounds=50, local_epochs=1, batch_size=64, lr=1e-3, hidden_dim=128, folds=FOLDS, val_frac=0.1)


def tuned_recipe(digest_fl):
    """Global choice of the final Mac FL selection manifest; the manifest must also hold five valid fold-final choices and
    the current FL source digest (as _tune_common.read_locked checks). Only the global choice is used."""
    m = read_json(FL_MANIFEST)
    _, mac_dev, mac_torch = PLATFORM["results_R1_local"]
    try:
        ok = isinstance(m, dict) and m.get("selector") == "fl_tune_select.py" and m.get("platform") == "mac" \
            and "mode" not in m and m.get("device") == mac_dev and m.get("torch") == mac_torch \
            and isinstance(m.get("written"), str) and bool(m["written"].strip()) and m.get("stage") == "final" \
            and m.get("registry_sha256") == REG_SHA and m.get("pending_cells") == [] \
            and m.get("fl_digest") == digest_fl and isinstance(m.get("nested"), dict) \
            and set(m["nested"]) == {str(f) for f in range(FOLDS)} \
            and all(fl_cell_ok(tuple(m["nested"][str(f)]["final"])) for f in range(FOLDS))
        g = tuple(m["global"]["final"]) if ok else None
    except Exception as ex:
        fail(f"{FL_MANIFEST}: {ex!r}")
    if not ok or not isinstance(g, tuple) or not fl_cell_ok(g):
        fail(f"{FL_MANIFEST} is not a final Mac FL selection manifest under the current registry")
    return g


def main():
    global SEEDS
    ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("--five-seed", action="store_true")
    a = ap.parse_args()
    FIVE = a.five_seed
    if FIVE:
        if Path(a.root) != Path("paper2/results_R1_5seeds"):
            fail("--five-seed reads paper2/results_R1_5seeds (scripts/merge_seeds_R1.py)")
        SEEDS = (7, 42, 123, 456, 789)
        plat, dev, build = platform_of("paper2/results_R1_local")     # merged rows are Mac rows
    else:
        plat, dev, build = platform_of(a.root)
    try:
        digest_fl, digest_lo = _pins.source_digest(fl_R1.SOURCES), _pins.source_digest(LO.SOURCES)
    except Exception as ex:
        fail(f"source digests: {ex!r}")
    tuned = None if FIVE else tuned_recipe(digest_fl)          # the tuning manifest is not read in five-seed mode
    recipes = {"original": ORIGINAL} if FIVE else {"original": ORIGINAL, "tuned": tuned}
    try:
        _pins.check_inputs("data/raw/ras_eval", "content", True)
    except (SystemExit, Exception) as ex:
        fail(f"pinned inputs: {ex}")
    try:
        fb, cb = Path(_pins.FOLDS).read_bytes(), Path(_pins.CACHE).read_bytes()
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
    try:
        for n in NS:
            for s in SEEDS:
                for f, ph, te in federated_split(task_ids, FOLDS, n, 0.1, s, partition="task"):
                    if not np.array_equal(np.sort(te), outer[f]):
                        fail(f"recomputed outer test fold {f} (N={n}) differs from the verified frozen folds")
                    split[(n, s, f)] = (ph, te)
    except Exception as ex:
        fail(f"recomputing the splits from the frozen folds failed: {ex!r}")

    def versions_ok(r):
        v = r.get("versions")
        return isinstance(v, dict) and v.get("torch") == build and all(v.get(x) == p for x, p in _pins.PINS.items())

    def load_fl(path, c, n, conds):
        A = fl_args(c)
        payload = read_json(path)
        res = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(res, list):
            fail(f"{path}: 'results' is not a list")
        rows = {}
        for r in res:
            try:
                if not isinstance(r, dict) or "error" in r or not same_json(r.get("config"), fl_R1.run_config(A)):
                    fail(f"{path}: error row, non-object or row of another configuration")
                e, nh, s, fo = r.get("target_epsilon"), r.get("n_hosts"), r.get("seed"), r.get("fold")
                lab = e if isinstance(e, str) and e in ("clip", "inf") else (FINITE.get(e) if type(e) is float else None)
                if lab not in conds or not (is_int(nh) and nh == n and is_int(s) and s in SEEDS and is_int(fo)
                                            and 0 <= fo < FOLDS):
                    fail(f"{path}: row ({e!r}, {nh!r}, {s!r}, {fo!r}) is not in the grid")
                k = (lab, s, fo)
                if k in rows:
                    fail(f"{path}: duplicate row {k}")
                ph, te = split[(n, s, fo)]
                val_ids = [i for ht, hv in ph if len(ht) for i in hv]
                try:
                    exp = {"split_fingerprint": fl_R1.fingerprint(graphs, ph, te), "n_test": len(te),
                           "n_val": len(val_ids), "test_session_idx": [int(graphs[i].session_idx) for i in te],
                           "val_session_idx": [int(graphs[i].session_idx) for i in val_ids],
                           **fl_R1.host_expect(ph, A, float("inf") if lab == "inf" else ("clip" if lab == "clip" else e))}
                except SystemExit as ex:                  # host_expect exits with a message on an impossible schedule
                    fail(f"{path}: row {k}: {ex}")
                nh = len(exp["host_ids"])
                strict = all(same_json(r.get(x), v) for x, v in exp.items()) \
                    and same_json(r.get("host_steps"), [A.rounds * A.local_epochs * x for x in exp["host_steps_per_epoch"]]) \
                    and same_json(r.get("test_labels"), [label_of[i] for i in exp["test_session_idx"]]) \
                    and same_json(r.get("val_labels"), [label_of[i] for i in exp["val_session_idx"]]) \
                    and isinstance(r.get("round_trace"), list) \
                    and same_json([t.get("round") if isinstance(t, dict) else None for t in r["round_trace"]],
                                  list(range(1, A.rounds + 1))) \
                    and type(r.get("auroc")) is float and 0.0 <= r["auroc"] <= 1.0
                if lab == "clip":
                    strict = strict and same_json(r.get("host_sigma"), [0.0] * nh) \
                        and same_json(r.get("host_final_eps"), [None] * nh)
                elif lab == "inf":
                    strict = strict and same_json(r.get("host_sigma"), [None] * nh) \
                        and same_json(r.get("host_final_eps"), [None] * nh)
                else:
                    strict = strict and same_json(r.get("host_sigma"),
                                                  [calibrated_sigma(e, sz, c[1], c[3]) for sz in exp["host_sizes"]])
                if not strict:
                    fail(f"{path}: row {k}: split, labels, counters, rounds, AUROC or sigmas are not exactly "
                         "(type-strict) the recomputed values")
                if not versions_ok(r) or not fl_R1.valid_row(r, A, exp, label_of,
                                                             {"device": dev, "source_digest": digest_fl}):
                    fail(f"{path}: row {k} fails validation (platform {dev} / torch {build} / FL digest {digest_fl[:10]})")
            except (AttributeError, KeyError, TypeError, ValueError, IndexError, OverflowError, ZeroDivisionError) as ex:
                fail(f"{path}: malformed row: {ex!r}")
            rows[k] = r
        want = {(cd, s, f) for cd in conds for s in SEEDS for f in range(FOLDS)}
        if set(rows) != want:
            fail(f"{path}: {len(want - set(rows))} grid rows missing")
        return rows

    R = a.root
    FLR = {}                                                    # (recipe, N) -> {(cond, seed, fold): row}
    FLR[("original", 4)] = load_fl(Path(R) / "fl_E4" / "fl_R1_mlp_task.json", ORIGINAL, 4, CONDS)
    for rec, base in (("original", "fl_E4"), ("tuned", "fl_E4_tuned")):
        if rec not in recipes:
            continue
        for n in NS:
            if (rec, n) in FLR:
                continue
            d = {}
            folder = base if n == 4 else f"{base}_N{n}"
            for cd in CONDS:
                d.update(load_fl(Path(R) / folder / f"eps{cd}" / "fl_R1_mlp_task.json", recipes[rec], n, (cd,)))
            FLR[(rec, n)] = d

    LA = lo_args()
    lo_path = Path(R) / "local_only" / "local_only_R1_mlp_task.json"
    payload = read_json(lo_path)
    res = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(res, list):
        fail(f"{lo_path}: 'results' is not a list")
    LOR = {}
    for r in res:
        try:
            if not isinstance(r, dict) or "error" in r or not same_json(r.get("config"), LO.run_config(LA)):
                fail(f"{lo_path}: error row, non-object or row of another configuration")
            k = LO.key_of(r)
            if k is None or k[0] not in NS or k[1] not in SEEDS or not 0 <= k[2] < FOLDS or k in LOR:
                fail(f"{lo_path}: row {k} is not in the grid or duplicated")
            ph, te = split[k]
            exp = {"split_fingerprint": fl_R1.fingerprint(graphs, ph, te), "n_test": len(te),
                   "test_session_idx": [int(graphs[i].session_idx) for i in te],
                   "host_ids": [h for h, (ht, _) in enumerate(ph) if len(ht)],
                   "host_sizes": [len(ht) for ht, _ in ph if len(ht)]}
            strict = all(same_json(r.get(x), v) for x, v in exp.items()) \
                and same_json(r.get("host_steps"), [LA.rounds * LA.local_epochs * -(-sz // LA.batch_size)
                                                    for sz in exp["host_sizes"]]) \
                and same_json(r.get("test_labels"), [label_of[i] for i in exp["test_session_idx"]]) \
                and all(type(r.get(x)) is float and 0.0 <= r[x] <= 1.0 for x in ("mean_host_auroc", "ensemble_auroc"))
            if not strict:
                fail(f"{lo_path}: row {k}: split, labels, counters or AUROCs are not exactly (type-strict) the "
                     "recomputed values")
            if not versions_ok(r) or not LO.valid_row(r, LA, exp, label_of,
                                                       {"device": dev, "source_digest": digest_lo}):
                fail(f"{lo_path}: row {k} fails validation (platform {dev} / torch {build} / digest {digest_lo[:10]})")
        except (AttributeError, KeyError, TypeError, ValueError, IndexError, OverflowError, ZeroDivisionError) as ex:
            fail(f"{lo_path}: malformed row: {ex!r}")
        LOR[k] = r
    if set(LOR) != {(n, s, f) for n in NS for s in SEEDS for f in range(FOLDS)}:
        fail(f"{lo_path}: grid rows missing")

    LDA = SimpleNamespace(**vars(LA), max_grad_norm=1.0, delta=1e-5, accountant="prv")
    try:
        digest_ld = _pins.source_digest(LD.SOURCES)
    except Exception as ex:
        fail(f"local-only-DP source digest: {ex!r}")
    def load_ldp(folder, A_ld, conds, inf_check):
        """Validated local-only + DP rows {(cond, N, seed, fold): row} of <root>/<folder>/eps{cond}/ for recipe A_ld."""
        out = {}
        for cd in conds:
            path = Path(R) / folder / f"eps{cd}" / "local_only_dp_R1_mlp_task.json"
            payload = read_json(path)
            res = payload.get("results") if isinstance(payload, dict) else None
            if not isinstance(res, list):
                fail(f"{path}: 'results' is not a list")
            got = set()
            for r in res:
                try:
                    if not isinstance(r, dict) or "error" in r or not same_json(r.get("config"), LD.run_config(A_ld)):
                        fail(f"{path}: error row, non-object or row of another configuration")
                    k = LD.key_of(r)
                    e = LD.budget(r.get("target_epsilon"))
                    lab = e if e in ("clip", "inf") else FINITE.get(e)
                    if k is None or lab != cd or k[1] not in NS or k[2] not in SEEDS or not 0 <= k[3] < FOLDS \
                            or (cd, *k[1:]) in out:
                        fail(f"{path}: row {k} is not in this budget's grid or duplicated")
                    n, s, f = k[1:]
                    ph, te = split[(n, s, f)]
                    try:
                        hx = fl_R1.host_expect(ph, A_ld, float("inf") if cd == "inf" else ("clip" if cd == "clip" else e))
                    except SystemExit as ex:
                        fail(f"{path}: row {k}: {ex}")
                    exp = {"base": {"split_fingerprint": fl_R1.fingerprint(graphs, ph, te), "n_test": len(te),
                                    "test_session_idx": [int(graphs[i].session_idx) for i in te],
                                    "host_ids": hx["host_ids"], "host_sizes": hx["host_sizes"]},
                           "host_steps_per_epoch": hx["host_steps_per_epoch"]}
                    if not versions_ok(r) or not LD.valid_row(r, A_ld, exp, label_of,
                                                               {"device": dev, "source_digest": digest_ld}):
                        fail(f"{path}: row {k} fails validation (platform {dev} / torch {build} / digest {digest_ld[:10]})")
                    if inf_check and cd == "inf" and \
                            not same_json(r["host_test_scores"], LOR[(n, s, f)]["host_test_scores"]):
                        fail(f"{path}: eps = inf row {k}: host test scores differ from the local-only row")
                except (AttributeError, KeyError, TypeError, ValueError, IndexError, OverflowError,
                        ZeroDivisionError) as ex:
                    fail(f"{path}: malformed row: {ex!r}")
                out[(cd, n, s, f)] = r
                got.add((n, s, f))
            if got != {(n, s, f) for n in NS for s in SEEDS for f in range(FOLDS)}:
                fail(f"{path}: grid rows missing")
        return out

    LDR = load_ldp("local_only_dp", LDA, CONDS, True)            # (cond, N, seed, fold) -> row, original recipe
    TCONDS = ("4", "8")                                          # local + DP at the tuned FL recipe (same lr, schedule)
    if not FIVE and (tuned[1] != 64 or tuned[2] != 1.0):
        fail(f"tuned FL recipe {tuned}: batch / C differ from the local-only + DP runs (64 / 1.0)")
    LDA_T = None if FIVE else SimpleNamespace(**{**vars(LDA), "lr": tuned[0], "rounds": tuned[3] // tuned[4],
                                                 "local_epochs": tuned[4]})
    LDT = {} if FIVE else load_ldp("local_only_dp_lr1e-2_e100" if tuned == (1e-2, 64, 1.0, 100, 1)
                                   else "missing_tuned_folder", LDA_T, TCONDS, False)

    def contrast(x, y):
        """x, y: {(seed, fold): value} -> (grand mean, seed means, CI, n better)."""
        d = {k: x[k] - y[k] for k in x}
        sm = [st.mean(d[(s, f)] for f in range(FOLDS)) for s in SEEDS]
        ci = stats.ttest_1samp(sm, 0).confidence_interval(0.95)
        return st.mean(d.values()), sm, ci, sum(v > TIE for v in d.values())

    def fmt(c):
        g, sm, ci, nb = c
        return f"{g:+7.3f}  {' '.join(f'{x:+.3f}' for x in sm):>20s}  [{ci.low:+.4f}, {ci.high:+.4f}]  {nb:>2d}/{len(SEEDS) * FOLDS}"

    from sklearn.metrics import roc_auc_score                   # every AUROC recomputed from the saved scores
    rauc = lambda lab, sc: float(roc_auc_score(lab, sc))
    FLA = {(rec, m, cd, s, f): rauc(r["test_labels"], r["test_scores"])
           for (rec, m), D in FLR.items() for (cd, s, f), r in D.items()}

    def local_aucs(r):
        H = r["host_test_scores"]
        return {"mean_host_auroc": float(st.mean(rauc(r["test_labels"], x) for x in H)),
                "ensemble_auroc": rauc(r["test_labels"], np.mean(H, axis=0))}
    LOA = {k: local_aucs(r) for k, r in LOR.items()}
    LDA_ = {k: local_aucs(r) for k, r in LDR.items()}
    LDT_ = {k: local_aucs(r) for k, r in LDT.items()}
    au = lambda D, cd: {(s, f): FLA[(*next(k for k, v in FLR.items() if v is D), cd, s, f)]
                        for s in SEEDS for f in range(FOLDS)}
    keys = [(s, f) for s in SEEDS for f in range(FOLDS)]
    for n in NS:                                                # pairing identity across N and recipes
        for (s, f) in keys:
            ids = {json.dumps(D[(cd, s, f)]["test_session_idx"]) for (rec, m), D in FLR.items() for cd in CONDS}
            if len(ids) != 1 or json.dumps(LOR[(n, s, f)]["test_session_idx"]) not in ids:
                fail(f"rows of (seed {s}, fold {f}) do not share the outer-test sessions")
            for cd in CONDS:
                if FLR[("original", n)][(cd, s, f)]["split_fingerprint"] != LOR[(n, s, f)]["split_fingerprint"] or \
                        LDR[(cd, n, s, f)]["split_fingerprint"] != LOR[(n, s, f)]["split_fingerprint"] or \
                        (not FIVE and FLR[("tuned", n)][(cd, s, f)]["split_fingerprint"] !=
                         LOR[(n, s, f)]["split_fingerprint"]):
                    fail(f"FL, local-only and local-only + DP rows of (N {n}, seed {s}, fold {f}) differ in split")
            for cd in (() if FIVE else TCONDS):
                if LDT[(cd, n, s, f)]["split_fingerprint"] != LOR[(n, s, f)]["split_fingerprint"]:
                    fail(f"tuned-recipe local-only + DP row of (N {n}, seed {s}, fold {f}) differs in split")

    sl = "/".join(map(str, SEEDS))
    hdr = f"{'':7s}{'diff':>7s}  {'seed means ' + sl:>20s}  {f'95% CI (df {len(SEEDS) - 1})':>16s}  better"
    print(f"[FL-curves] {plat} ({dev}, torch {build}); outer-test AUROC, MLP, task partition; original recipe lr 1e-3 / "
          f"50 rounds x 1 local epoch; " + ("tuned recipe not read (five-seed mode); " if FIVE else
          f"tuned = global FL choice of {FL_MANIFEST}: lr {tuned[0]:g}, B {tuned[1]}, "
          f"C {tuned[2]:g}, {tuned[3] // tuned[4]} rounds x {tuned[4]} local epoch(s); ") +
          f"{sum(len(D) for D in FLR.values())} FL + {len(LOR)} local-only + {len(LDR) + len(LDT)} local-only + DP "
          "validated runs")
    print(f"\n(1) Mean outer-test AUROC ({len(SEEDS) * FOLDS} runs)")
    print(f"{'N':>3s} {'recipe':>9s} " + " ".join(f"{c:>6s}" for c in CONDS))
    for n in NS:
        for rec in recipes:
            print(f"{n:>3d} {rec:>9s} " + " ".join(f"{st.mean(au(FLR[(rec, n)], c).values()):6.3f}" for c in CONDS))
        lo = st.mean(LOA[(n, s, f)]["mean_host_auroc"] for s, f in keys)
        en = st.mean(LOA[(n, s, f)]["ensemble_auroc"] for s, f in keys)
        print(f"{n:>3d} {'local':>9s} mean host AUROC {lo:.3f}, ensemble of hosts {en:.3f} "
              "(no model averaging during training, no DP)")
        for what, nm in (("mean_host_auroc", "lDP host"), ("ensemble_auroc", "lDP ens")):
            print(f"{n:>3d} {nm:>9s} " + " ".join(
                f"{st.mean(LDA_[(c, n, s, f)][what] for s, f in keys):6.3f}" for c in CONDS))
    if not FIVE:
        print("\n(2) Tuned minus original")
    for n in (() if FIVE else NS):
        print(f"N = {n}\n{hdr}")
        for c in CONDS:
            print(f"{c:>6s} " + fmt(contrast(au(FLR[('tuned', n)], c), au(FLR[('original', n)], c))))
    print("\n(3) More hosts: N minus N = 4")
    for rec in recipes:
        for n in (8, 16):
            print(f"{rec}, N = {n} minus N = 4\n{hdr}")
            for c in CONDS:
                print(f"{c:>6s} " + fmt(contrast(au(FLR[(rec, n)], c), au(FLR[(rec, 4)], c))))
    print("\n(4) FL (original recipe) minus local-only, same N and split (local-only: no model averaging during training, "
          "no DP; ensemble = host probabilities averaged at evaluation; at finite eps the contrast includes the effect "
          "of DP, eps = inf is the matched no-DP comparison)")
    for n in NS:
        for what in ("mean_host_auroc", "ensemble_auroc"):
            lo = {(s, f): LOA[(n, s, f)][what] for s, f in keys}
            print(f"N = {n}, FL minus local {'mean host' if what == 'mean_host_auroc' else 'ensemble'}\n{hdr}")
            for c in CONDS:
                print(f"{c:>6s} " + fmt(contrast(au(FLR[('original', n)], c), lo)))
    print("\n(5) FL (original recipe) minus local-only + DP at the same budget, same N and split (at finite eps the "
          "same accounted per-fit, per-host PRV bound; clip and inf are controls without a finite guarantee; "
          "local-only + DP: FL's per-host DP-SGD, no model averaging)")
    for n in NS:
        for what in ("mean_host_auroc", "ensemble_auroc"):
            print(f"N = {n}, FL minus local + DP {'mean host' if what == 'mean_host_auroc' else 'ensemble'}\n{hdr}")
            for c in CONDS:
                lo = {(s, f): LDA_[(c, n, s, f)][what] for s, f in keys}
                print(f"{c:>6s} " + fmt(contrast(au(FLR[('original', n)], c), lo)))
    if FIVE:
        print(f"\nCIs: t over the {len(SEEDS)} seed means of fold-averaged paired differences (df {len(SEEDS) - 1}), "
              "conditional on the five frozen folds. 'clip' is the zero-noise clipping control. Five-seed mode: original "
              "recipe only (tuned recipe at three seeds in the three-seed report). Per-fit privacy accounting only. "
              "A win requires difference > 1e-12. All AUROCs recomputed from the saved scores.")
        return
    print("\n(6) Tuned FL recipe vs local-only + DP at the SAME recipe (lr, rounds x local epochs = local epochs, B, C), "
          "eps 4 and 8, same N and split; the recipe was selected at N = 4, eps 4 on FL validation (exploratory; at "
          "N = 8 / 16 neither method is tuned)")
    print(f"{'N':>3s} {'eps':>4s} {'FL':>6s} {'lDP host':>9s} {'lDP ens':>8s}")
    for n in NS:
        for c in TCONDS:
            print(f"{n:>3d} {c:>4s} {st.mean(au(FLR[('tuned', n)], c).values()):6.3f} "
                  f"{st.mean(LDT_[(c, n, s, f)]['mean_host_auroc'] for s, f in keys):9.3f} "
                  f"{st.mean(LDT_[(c, n, s, f)]['ensemble_auroc'] for s, f in keys):8.3f}")
    for n in NS:
        for what in ("mean_host_auroc", "ensemble_auroc"):
            print(f"N = {n}, tuned FL minus local + DP at the same recipe, "
                  f"{'mean host' if what == 'mean_host_auroc' else 'ensemble'}\n{hdr}")
            for c in TCONDS:
                lo = {(s, f): LDT_[(c, n, s, f)][what] for s, f in keys}
                print(f"{c:>6s} " + fmt(contrast(au(FLR[('tuned', n)], c), lo)))
    print("\nCIs: t over the 3 seed means of fold-averaged paired differences (df 2), conditional on the five frozen "
          "folds. 'clip' is the zero-noise clipping control. Tuned curves are exploratory (global FL choice; its "
          "validation sessions overlap other folds' test sets); the original recipe stays primary. N = 8 / 16 use the "
          "N = 4 recipes unchanged. Per-fit privacy accounting only. 'lDP host' / 'lDP ens' = local-only + DP mean "
          "host AUROC / ensemble AUROC. A win requires difference > 1e-12; a tie has |difference| <= 1e-12. All AUROCs "
          "recomputed from the saved scores.")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException as ex:                                 # any unexpected error (e.g. a lazy import) -> exit 2
        fail(f"unexpected error: {ex!r}")
