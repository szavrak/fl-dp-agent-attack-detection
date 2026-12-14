"""Main-table cells of the manuscript from the saved scores of the original-recipe runs (lr 1e-3, 50 epochs / rounds x 1 local
epoch, batch 64, C 1), for a chosen seed set. Analysis only; nothing is trained. Every AUROC is recomputed from the saved
test scores and checked against the stored value (1e-9).

Self-test: with --root paper2/results_R1_local --seeds 7 42 123 the output reproduces the three-seed cells (267 cells); save it with
--json and later runs can be compared to it cell by cell with --compare (any difference above 1e-12 stops the script).
With --seeds 7 42 123 456 789 (default root paper2/results_R1_5seeds, written by scripts/merge_seeds_R1.py) it gives the
five-seed cells (25 runs per configuration). Every file must hold exactly its planned grid (budget x host count x fold)
for seeds 7 42 123 or 7 42 123 456 789, before any seed subset is taken: error rows, unplanned or duplicate rows, keys of
the wrong type and budgets other than the producers' exact encodings stop the script. Every row's saved test-session IDs
must be exactly its frozen outer fold (pinned cache and folds) with the sessions' labels, and every score vector must be
aligned to them; stored AUROCs and local-only summaries must be finite and equal the saved scores (1e-9), and the
recomputed values are the ones aggregated. The full row validation
(split recomputation, fingerprints, sigma calibration, digests) is done by the validating loaders (r1_c2_c3.py --root,
small_analyses_R1.py / fl_curves_R1.py / s3_analyze.py --five-seed) and by the merge check.

Cells (mean +- sample SD over runs unless noted):
  T7  E2 centralized: MLP and GraphSAGE AUROC per budget; MLP test TPR / FPR at the validation-selected threshold (means)
  T8  E3: FedAvg (eps inf) and local-only mean host / ensemble AUROC at N = 4, 8, 16
  T9  E4 upper block: FedAvg MLP at N = 4, 8, 16 and GraphSAGE at N = 4, per budget
  T10 E5 task / random at N = 8 (inf, 8, 4) and random - task (paired, seed-blocked 95% t CI); heterogeneity arms at inf, 4
  B3  local-only + DP mean host / ensemble AUROC (means) per budget and N
  D4  validation-selected TPR / FPR (means): E2 GraphSAGE, E4 N = 4 MLP and GraphSAGE, E5 task / random
  D5  benign-positive average precision (means): E2 MLP / GraphSAGE, E4 N = 4 MLP / GraphSAGE
  GEN generator check: E2 test scores restricted to glm-4-flash sessions in both classes (no DP and eps 4)

usage (project root): python paper2/scripts/tables_5seed_R1.py --seeds 7 42 123 [456 789] [--root DIR] [--json out.json]
                      [--compare ref.json] [--e5-all]
--e5-all (opt-in): --root must hold E5 files with all seven budgets (paper2/results_R1_e5full, written by
scripts/merge_e5_budgets_R1.py); T10 then prints E5 task / random and random - task for inf, clip, 8, 4, 2, 1, 0.5 (json
keys T10|inf ... T10|0.5) and D4 prints the E5 cells of the new budgets. Without it nothing changes.
"""
import argparse, hashlib, io, json, math, statistics as st, sys
from pathlib import Path
import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

R = Path("paper2/results_R1_5seeds")             # replaced by --root
SESSION_ORDER_SHA1 = "c03e1b67988adce4dd60c63769b52a4c9fd3045e"   # [label, model] of benign + attacked, pooled RAS-Eval
CONDS = ("clip", "0.5", "1", "2", "4", "8", "inf")
FOLDS = range(5)
SEED_SETS = ((7, 42, 123), (7, 42, 123, 456, 789))
NUM = {0.5: "0.5", 1.0: "1", 2.0: "2", 4.0: "4", 8.0: "8"}
FOLD_IDS, LABEL_OF = {}, {}                         # frozen outer-fold session IDs and labels (set by frozen())


def lab(e):
    """Budget label from the producers' exact encodings ("clip", "inf", floats 0.5-8, absent); else ValueError."""
    if e is None or (type(e) is str and e in ("clip", "inf")):
        return e
    if type(e) is float and e in NUM:
        return NUM[e]
    raise ValueError(f"target_epsilon {e!r}")


def frozen():
    """Session IDs of each frozen outer test fold and each session's label, from the pinned cache and folds."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import _pins, torch
    _pins.check_inputs("data/raw/ras_eval", "content", True)
    fb, cb = Path(_pins.FOLDS).read_bytes(), Path(_pins.CACHE).read_bytes()
    if hashlib.md5(fb).hexdigest() != _pins.FOLDS_MD5 or hashlib.md5(cb).hexdigest() != _pins.cache_md5():
        sys.exit("pinned cache or frozen folds changed after the pin check")
    graphs = torch.load(io.BytesIO(cb), weights_only=False)["graphs"]
    fot = json.loads(fb)["fold_of_task"]
    sid = [int(g.session_idx) for g in graphs]
    if len(set(sid)) != len(sid):
        sys.exit("pinned cache: repeated session IDs")
    FOLD_IDS.update({k: sorted(i for i, g in zip(sid, graphs) if fot[str(g.task_id)] == k) for k in FOLDS})
    LABEL_OF.update({i: int(g.y.item()) for i, g in zip(sid, graphs)})
    if sum(map(len, FOLD_IDS.values())) != len(sid):
        sys.exit("pinned folds do not cover every session once")


def nodup(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"duplicate JSON key {k!r}")
        d[k] = v
    return d


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def check_ids(path, k, r, vectors):
    """Saved test-session IDs = the frozen outer fold (as a set, no repeats), labels match, vectors aligned."""
    ids, y = r.get("test_session_idx"), r.get("test_labels")
    if not isinstance(ids, list) or any(type(i) is not int for i in ids) or sorted(ids) != FOLD_IDS[r["fold"]]:
        sys.exit(f"{path} {k}: saved test sessions are not the frozen outer fold {r['fold']}")
    if y != [LABEL_OF[i] for i in ids]:
        sys.exit(f"{path} {k}: saved labels do not match the sessions' labels")
    if any(not isinstance(v, list) or len(v) != len(ids) or not all(finite(x) for x in v) for v in vectors):
        sys.exit(f"{path} {k}: score vectors missing, not aligned or not finite")


def auc_ok(y, sc, stored, what):
    a = roc_auc_score(y, sc)
    if not (math.isfinite(a) and finite(stored)) or abs(a - stored) > 1e-9:
        sys.exit(f"{what}: stored AUROC {stored} differs from the saved scores ({a})")
    return float(a)


def grid(path, seeds, conds, hosts, row_key):
    """Rows of one result file for the chosen seeds, keyed by row_key(budget, N, seed, fold). The whole file (every
    row, before the seed subset) must be exactly the planned grid for seeds 7 42 123 or 7 42 123 456 789."""
    try:
        with open(path) as fh:
            rows = json.load(fh, object_pairs_hook=nodup)["results"]
    except Exception as ex:
        sys.exit(f"{path}: unreadable ({ex})")
    full = {}
    for r in rows:
        if not isinstance(r, dict) or "error" in r:
            sys.exit(f"{path}: error row or non-object result")
        s, f, n = r.get("seed"), r.get("fold"), r.get("n_hosts")
        try:
            c = lab(r.get("target_epsilon"))
        except ValueError as ex:
            sys.exit(f"{path}: {ex}")
        if type(s) is not int or type(f) is not int or not (n is None or type(n) is int):
            sys.exit(f"{path}: key types seed={s!r} fold={f!r} n_hosts={n!r}")
        if s not in SEED_SETS[1] or c not in conds or n not in hosts or f not in FOLDS:
            sys.exit(f"{path}: unplanned row (eps {c}, N {n}, seed {s}, fold {f})")
        if (c, n, s, f) in full:
            sys.exit(f"{path}: duplicate (eps {c}, N {n}, seed {s}, fold {f})")
        full[(c, n, s, f)] = r
    fs = tuple(sorted({k[2] for k in full}))
    if fs not in SEED_SETS or set(full) != {(c, n, s, f) for c in conds for n in hosts for s in fs for f in FOLDS}:
        sys.exit(f"{path}: not the planned grid (seeds {fs}, {len(full)} rows)")
    if not set(seeds) <= set(fs):
        sys.exit(f"{path}: holds seeds {fs}, not {seeds}")
    return {row_key(*k4): r for k4, r in full.items() if k4[2] in seeds}


def rows_of(path, seeds, conds, n=None):
    """(budget, seed, fold) -> row for a single-N file; every AUROC is recomputed from the saved test scores, checked
    against the stored value and used in place of it."""
    out = grid(path, seeds, conds, (n,), lambda c, n_, s, f: (c, s, f))
    for k, r in out.items():
        check_ids(path, k, r, [r.get("test_scores")])
        r["auroc"] = auc_ok(r["test_labels"], r["test_scores"], r.get("auroc"), f"{path} {k}")
    return out


def msd(v):
    return f"{st.mean(v):.3f} +- {st.stdev(v):.3f}"


def op(r):
    vs, vl = np.array(r["val_scores"]), np.array(r["val_labels"])
    fpr, tpr, thr = roc_curve(vl, vs)
    t = float(thr[int(np.argmax(tpr - fpr))])
    ts, tl = np.array(r["test_scores"]), np.array(r["test_labels"])
    pred = ts >= t
    return pred[tl == 1].mean(), pred[tl == 0].mean()


def ap_benign(r):
    return average_precision_score([1 - y for y in r["test_labels"]], [-x for x in r["test_scores"]])


def local(path, k, r):
    """Mean-host and ensemble AUROC recomputed from one aligned score vector per host, checked against the stored ones."""
    H, y = r.get("host_test_scores"), r["test_labels"]
    if not isinstance(H, list) or not isinstance(r.get("host_ids"), list) or len(H) != r["n_hosts"] or len(r["host_ids"]) != len(H):
        sys.exit(f"{path} {k}: not one score vector per host")
    check_ids(path, k, r, H)
    mh = st.mean(roc_auc_score(y, h) for h in H)
    en = roc_auc_score(y, np.mean(H, axis=0))
    if not (finite(r.get("mean_host_auroc")) and finite(r.get("ensemble_auroc")) and math.isfinite(mh) and math.isfinite(en)) \
            or abs(mh - r["mean_host_auroc"]) > 1e-9 or abs(en - r["ensemble_auroc"]) > 1e-9:
        sys.exit(f"{path} {k}: local-only summaries differ from the saved scores or are not finite")
    return float(mh), float(en)


def local_rows(path, seeds, cond):
    rows = grid(path, seeds, (cond,), (4, 8, 16), lambda c, n, s, f: (n, s, f))
    return {k: local(path, k, r) for k, r in rows.items()}


def seed_ci(d, seeds):
    sm = [st.mean(d[(s, f)] for f in FOLDS) for s in seeds]
    ci = stats.ttest_1samp(sm, 0).confidence_interval(0.95)
    return st.mean(d.values()), ci.low, ci.high


def main():
    global R
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--root", default=str(R)); ap.add_argument("--json"); ap.add_argument("--compare")
    ap.add_argument("--e5-all", action="store_true"); a = ap.parse_args()
    S = tuple(a.seeds); out = {}; R = Path(a.root)
    if len(set(S)) != len(S) or tuple(sorted(S)) not in SEED_SETS:
        sys.exit("--seeds must be 7 42 123 or 7 42 123 456 789, each once")
    ref = None
    if a.compare:                                 # read and validate the reference before anything is written
        if a.json and Path(a.json).resolve() == Path(a.compare).resolve():
            sys.exit("--json and --compare name the same file")
        try:
            with open(a.compare) as fh:
                ref = json.load(fh, object_pairs_hook=nodup)["cells"]
        except Exception as ex:
            sys.exit(f"[compare] reference unreadable ({ex})")
        if not isinstance(ref, dict) or not all(isinstance(v, list) and all(isinstance(x, str) or finite(x) for x in v)
                                                for v in ref.values()):
            sys.exit("[compare] reference cells must be lists of strings or finite numbers")
    print(f"[tables] seeds {S}: {len(S) * 5} runs per configuration; source {R}")
    frozen()

    E2 = {a_: rows_of(R / f"e2_dp_{a_}_content.json", S, CONDS) for a_ in ("mlp", "sage_dense")}
    print("\n[T7] E2 centralized")
    for c in ("inf", "clip", "8", "4", "2", "1", "0.5"):
        rm = [E2["mlp"][(c, s, f)] for s in S for f in FOLDS]; rs = [E2["sage_dense"][(c, s, f)] for s in S for f in FOLDS]
        tp, fp = zip(*map(op, rm))
        out[f"T7|{c}"] = [st.mean(r["auroc"] for r in rm), st.stdev(r["auroc"] for r in rm), st.mean(tp), st.mean(fp),
                          st.mean(r["auroc"] for r in rs), st.stdev(r["auroc"] for r in rs)]
        print(f"  {c:>4}: MLP {msd([r['auroc'] for r in rm])}  TPR {st.mean(tp):.3f} FPR {st.mean(fp):.3f} | "
              f"GraphSAGE {msd([r['auroc'] for r in rs])}")

    FL = {(4, "mlp"): rows_of(R / "fl_E4/fl_R1_mlp_task.json", S, CONDS, 4),
          (4, "sage_dense"): rows_of(R / "fl_E4/fl_R1_sage_dense_task.json", S, CONDS, 4)}
    for n in (8, 16):
        d = {}
        for c in CONDS:                       # one file per budget; each must hold only its own budget
            d.update(rows_of(R / f"fl_E4_N{n}/eps{c}/fl_R1_mlp_task.json", S, (c,), n))
        FL[(n, "mlp")] = d
    LO = local_rows(R / "local_only/local_only_R1_mlp_task.json", S, None)
    print("\n[T8] E3 (no DP): FedAvg, local-only mean host, ensemble")
    for n in (4, 8, 16):
        fa = [FL[(n, "mlp")][("inf", s, f)]["auroc"] for s in S for f in FOLDS]
        mh = [LO[(n, s, f)][0] for s in S for f in FOLDS]; en = [LO[(n, s, f)][1] for s in S for f in FOLDS]
        out[f"T8|{n}"] = [st.mean(fa), st.stdev(fa), st.mean(mh), st.stdev(mh), st.mean(en), st.stdev(en)]
        print(f"  N={n:>2}: FedAvg {msd(fa)} | mean host {msd(mh)} | ensemble {msd(en)}")
    print("\n[T9] E4 upper block (lr 1e-3, 50 rounds)")
    for c in ("inf", "clip", "8", "4", "2", "1", "0.5"):
        cells = []
        for k in ((4, "mlp"), (8, "mlp"), (16, "mlp"), (4, "sage_dense")):
            v = [FL[k][(c, s, f)]["auroc"] for s in S for f in FOLDS]; cells.append(msd(v))
            out[f"T9|{c}|{k[0]}|{k[1]}"] = [st.mean(v), st.stdev(v)]
        print(f"  {c:>4}: " + " | ".join(cells))

    e5_conds = ("inf", "clip", "8", "4", "2", "1", "0.5") if a.e5_all else ("inf", "8", "4")
    E5 = {p: rows_of(R / f"fl_E5/fl_R1_mlp_{p}.json", S, e5_conds, 8) for p in ("task", "random")}
    for k in E5["task"]:                      # the paired contrast needs the same test sessions in both arms
        if E5["task"][k]["test_session_idx"] != E5["random"][k]["test_session_idx"]:
            sys.exit(f"E5 {k}: task and random arms have different test sessions")
    print("\n[T10] E5 N = 8: task, random, random - task [seed CI]")
    for c in e5_conds:
        t = [E5["task"][(c, s, f)]["auroc"] for s in S for f in FOLDS]; r_ = [E5["random"][(c, s, f)]["auroc"] for s in S for f in FOLDS]
        d = {(s, f): E5["random"][(c, s, f)]["auroc"] - E5["task"][(c, s, f)]["auroc"] for s in S for f in FOLDS}
        m, lo, hi = seed_ci(d, S); out[f"T10|{c}"] = [st.mean(t), st.stdev(t), st.mean(r_), st.stdev(r_), m, lo, hi]
        print(f"  {c:>4}: task {msd(t)} | random {msd(r_)} | diff {m:.3f} [{lo:.3f}, {hi:.3f}]")
    print("  heterogeneity (tool, label-mix = dirichlet, label noise):")
    for c in ("inf", "4"):
        cells = []
        for arm in ("tool", "dirichlet", "noise"):
            rr = {k: v for k, v in rows_of(R / f"fl_S3/fl_S3_mlp_{arm}.json", S, ("inf", "4"), 8).items() if k[0] == c}
            v = [rr[(c, s, f)]["auroc"] for s in S for f in FOLDS]; cells.append(msd(v)); out[f"T10het|{c}|{arm}"] = [st.mean(v), st.stdev(v)]
        print(f"  {c:>4}: " + " | ".join(cells))

    print("\n[B3] local-only + DP: mean host / ensemble (means)")
    for c in CONDS:
        LD = local_rows(R / f"local_only_dp/eps{c}/local_only_dp_R1_mlp_task.json", S, c)
        mh = [st.mean(LD[(n, s, f)][0] for s in S for f in FOLDS) for n in (4, 8, 16)]
        en = [st.mean(LD[(n, s, f)][1] for s in S for f in FOLDS) for n in (4, 8, 16)]
        out[f"B3|{c}"] = mh + en
        print(f"  {c:>4}: mean host " + " ".join(f"{x:.3f}" for x in mh) + " | ensemble " + " ".join(f"{x:.3f}" for x in en))

    print("\n[D4] validation-selected TPR / FPR (means): E2 GraphSAGE | E4 N=4 MLP | E4 N=4 GraphSAGE | E5 task | E5 random")
    for c in ("inf", "clip", "8", "4", "2", "1", "0.5"):
        cells = []
        for src in (E2["sage_dense"], FL[(4, "mlp")], FL[(4, "sage_dense")], E5["task"], E5["random"]):
            if (c, S[0], 0) not in src:
                cells.append("  --    --  "); continue
            tp, fp = zip(*(op(src[(c, s, f)]) for s in S for f in FOLDS)); cells.append(f"{st.mean(tp):.3f} {st.mean(fp):.3f}")
        out[f"D4|{c}"] = cells
        print(f"  {c:>4}: " + " | ".join(cells))
    print("\n[D5] benign-positive average precision (means): E2 MLP | E2 GraphSAGE | E4 N=4 MLP | E4 N=4 GraphSAGE")
    for c in ("inf", "clip", "8", "4", "2", "1", "0.5"):
        v = [st.mean(ap_benign(src[(c, s, f)]) for s in S for f in FOLDS)
             for src in (E2["mlp"], E2["sage_dense"], FL[(4, "mlp")], FL[(4, "sage_dense")])]
        out[f"D5|{c}"] = v
        print(f"  {c:>4}: " + " ".join(f"{x:.3f}" for x in v))

    sys.path.insert(0, "scripts")
    from graph_supervised import load_sessions
    benign, attacked = load_sessions("data/raw/ras_eval", pooled=True)
    model_of = [s_.get("model", "glm-4-flash") for s_ in benign + attacked]; label_of = [s_["label"] for s_ in benign + attacked]
    if hashlib.sha1(json.dumps([[y, m] for y, m in zip(label_of, model_of)]).encode()).hexdigest() != SESSION_ORDER_SHA1:
        sys.exit("[GEN] session order / labels / generators differ from the pinned RAS-Eval load")
    if {j: y for j, y in enumerate(label_of)} != LABEL_OF:      # session IDs of the cache index this load
        sys.exit("[GEN] the cache's session IDs do not index the loaded sessions")
    print("\n[GEN] E2 restricted to glm-4-flash sessions (both classes): full vs glm-only mean AUROC")
    for a_ in ("mlp", "sage_dense"):
        for c in ("inf", "4"):
            full, glm, nb = [], [], []
            for s in S:
                for f in FOLDS:
                    r = E2[a_][(c, s, f)]            # IDs, labels and scores already checked by check_ids
                    keep = [i for i, j in enumerate(r["test_session_idx"]) if model_of[j] == "glm-4-flash"]
                    y = [r["test_labels"][i] for i in keep]; nb.append(y.count(0))
                    full.append(r["auroc"]); glm.append(roc_auc_score(y, [r["test_scores"][i] for i in keep]))
            out[f"GEN|{a_}|{c}"] = [st.mean(full), st.mean(glm), min(nb), max(nb)]
            print(f"  {a_:10s} {c:>3}: full {st.mean(full):.3f} | glm-only {st.mean(glm):.3f} (benign per fold {min(nb)}-{max(nb)})")
    now = json.loads(json.dumps(out))
    if ref is not None:
        bad = []
        if set(ref) != set(now):
            sys.exit(f"[compare] cell sets differ: {sorted(set(ref) ^ set(now))[:5]}")
        for k in ref:
            if len(ref[k]) != len(now[k]):
                bad.append(f"{k}: {len(ref[k])} values -> {len(now[k])}"); continue
            for i, (x, y) in enumerate(zip(ref[k], now[k])):
                if isinstance(x, str) or isinstance(y, str):
                    if x != y:
                        bad.append(f"{k}[{i}] {x} -> {y}")
                elif not (finite(y) and abs(x - y) <= 1e-12):
                    bad.append(f"{k}[{i}] {x} -> {y}")
        print(f"[compare] {len(bad)} cells differ from {a.compare}" + "".join(f"\n  {b}" for b in bad[:20]))
        if bad:
            sys.exit(1)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump({"seeds": list(S), "root": str(R), "cells": out}, fh, indent=1)


if __name__ == "__main__":
    main()
