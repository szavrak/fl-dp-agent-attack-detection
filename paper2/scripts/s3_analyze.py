#!/usr/bin/env python3
"""S3 analysis: stronger heterogeneity (fl_S3.py) vs the paired E5 baselines (fl_R1.py, N = 8, common validation cohort).

Inputs (one machine, Mac): results_R1_local/fl_S3/fl_S3_mlp_{tool,dirichlet,noise}.json and
results_R1_local/fl_E5/fl_R1_mlp_{task,random}.json. Every row is re-derived: S3 rows must match fl_S3's recomputed
partition (host_split), diagnostics, split fingerprint, fl_R1.valid_row and Opacus' sigma calibration; E5 rows must match
fl_R1's common-cohort split and fl_R1.valid_row; exactly one row per (eps, seed, fold); one source digest per file; inputs
pinned; every row must carry the producing code's SHA-1 digest, equal to the digest of the current sources (fl_S3.SOURCES
for S3, fl_R1.SOURCES for E5) and the pinned library versions; no error or malformed rows; S3 diagnostics (tool
inventories, clean and trained class counts, flipped sessions) must equal the recomputed ones; E5 files may contain only
their 15 eps-8 rows beyond the compared keys, each validated the same way. Test sessions are identical across all arms of
a (seed, fold) (checked).
Contrasts (A - B, paired by seed and fold, seed-blocked 95% t CI over the 3 seed means, df 2; all-pairs CI descriptive):
  tool - E5 task;  noise - E5 task (identical hosts, only the flipped labels differ);  dirichlet - E5 random (both split
  tasks across hosts; primary comparator), dirichlet - E5 task (secondary). For eps inf and 4.
Heterogeneity summary per arm (mean over the 15 partitions): mean pairwise Jaccard of the hosts' observed tool sets,
range of host benign share before label flips (clean) and as trained (after flips), host size, and the share of the
training pool with flipped labels.

usage (project root): python paper2/scripts/s3_analyze.py [--json out.json]
Five seeds: add --five-seed to read paper2/results_R1_5seeds (scripts/merge_seeds_R1.py) with seeds
7, 42, 123, 456, 789 (25 runs per arm; CIs over five seed means, df 4).
"""
import argparse, collections, itertools, json, statistics as st, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fl_R1  # noqa: E402
import fl_S3  # noqa: E402
import _pins  # noqa: E402
from lira_train import calibrated_sigma  # noqa: E402
from _cache import cached_encode  # noqa: E402
from _splits import outer_task_split, inner_train_val_split  # noqa: E402
from graph_supervised import load_sessions  # noqa: E402

ROOT = Path("paper2/results_R1_local")
SEEDS, FOLDS, EPS = (7, 42, 123), range(5), ("inf", "4.0")


def args_for(partition):
    return SimpleNamespace(arch="mlp", mode="content", raw_dir="data/raw/ras_eval", pooled=True, partition=partition,
                           rounds=50, local_epochs=1, batch_size=64, lr=1e-3, hidden_dim=128, folds=5, val_frac=0.1,
                           delta=1e-5, max_grad_norm=1.0, accountant="prv", eps_every=5, val_cohort="common")


def main():
    global ROOT, SEEDS
    ap = argparse.ArgumentParser(); ap.add_argument("--json"); ap.add_argument("--five-seed", action="store_true")
    cli = ap.parse_args()
    if cli.five_seed:
        ROOT, SEEDS = Path("paper2/results_R1_5seeds"), (7, 42, 123, 456, 789)
    NR = len(SEEDS) * len(FOLDS)
    _pins.check_inputs("data/raw/ras_eval", "content", True)
    graphs, _, _ = cached_encode("data/raw/ras_eval", "content", True)
    task_ids = np.array([g.task_id for g in graphs])
    labels = np.array([int(g.y.item()) for g in graphs])
    label_of = {int(g.session_idx): int(g.y.item()) for g in graphs}
    benign, attacked = load_sessions("data/raw/ras_eval", pooled=True)
    tools_of = [[c["tool_name"] for c in s["calls"]] for s in benign + attacked]
    if __import__("hashlib").sha1(json.dumps(tools_of).encode()).hexdigest() != fl_S3.TOOLS_SHA1:
        sys.exit("raw tool-name manifest differs from the pinned one")

    def load(arm):
        if arm in fl_S3.SCHEMES:
            f, A, n = ROOT / "fl_S3" / f"fl_S3_mlp_{arm}.json", args_for(fl_S3.SCHEMES[arm]), fl_S3.N_HOSTS
        else:
            f, A, n = ROOT / "fl_E5" / f"fl_R1_mlp_{arm}.json", args_for(arm), 8
        rows = json.load(open(f))["results"]
        if not rows or any(not isinstance(r, dict) or "error" in r for r in rows):
            sys.exit(f"{f}: empty, malformed or error rows")
        want_digest = _pins.source_digest(fl_S3.SOURCES if arm in fl_S3.SCHEMES else fl_R1.SOURCES)
        for r in rows:
            v = r.get("versions") or {}
            if r.get("source_digest") != want_digest or r.get("device") != "cpu" or not isinstance(v.get("torch"), str) \
                    or not v["torch"].strip() \
                    or any(v.get(k) != pin for k, pin in _pins.PINS.items()):
                sys.exit(f"{f}: row from another code version, machine or library build")
        out, diag_all = {}, {}
        for seed in SEEDS:
            for fold, (tr, te) in enumerate(outer_task_split(task_ids, 5)):
                pseed = seed * 1_000_003 + fold
                tr_in, va = inner_train_val_split(tr, 0.1, pseed)
                if arm in fl_S3.SCHEMES:
                    tt = collections.defaultdict(collections.Counter)
                    for i in tr_in:
                        tt[int(task_ids[i])].update(tools_of[i])
                    hosts, flipped = fl_S3.host_split(arm, tr_in, task_ids, labels, tt, pseed)
                else:
                    hosts = [h for h, _ in next(x[1] for x in fl_R1.common_cohort_split(task_ids, 5, n, 0.1, seed, arm)
                                                if x[0] == fold)]
                    flipped = []
                per_host = [(h, np.array([], dtype=int)) for h in hosts]
                diag_all[(seed, fold)] = (hosts, flipped)
                trained = labels.copy()
                trained[flipped] = 1 - trained[flipped]
                diag = {"host_tools": [sorted({t for i in h for t in tools_of[i]}) for h in hosts],
                        "host_class_counts_clean": [[int((labels[h] == 0).sum()), int((labels[h] == 1).sum())] for h in hosts],
                        "host_class_counts_trained": [[int((trained[h] == 0).sum()), int((trained[h] == 1).sum())] for h in hosts],
                        "flipped_session_idx": [int(graphs[i].session_idx) for i in flipped]}
                for e in (EPS + ("8.0",) if arm in ("task", "random") else EPS):
                    ee = fl_R1.parse_eps("inf" if e == "inf" else e)
                    key = (e, n, seed, fold)
                    exp = {"split_fingerprint": fl_R1.fingerprint(graphs, per_host + [(va, [])], te), "n_test": len(te),
                           "n_val": len(va), "test_session_idx": [int(graphs[i].session_idx) for i in te],
                           "val_session_idx": [int(graphs[i].session_idx) for i in va],
                           **fl_R1.host_expect(per_host, A, ee)}
                    m = [r for r in rows if fl_R1.key_of(r) == key]
                    if len(m) != 1:
                        sys.exit(f"{f}: {len(m)} rows for {key}")
                    r = m[0]
                    if r.get("config") != fl_R1.run_config(A) or \
                            not fl_R1.valid_row(r, A, exp, label_of, {"device": "cpu"}):
                        sys.exit(f"{f}: {key} fails validation")
                    if e != "inf" and r["host_sigma"] != [calibrated_sigma(float(e), k, 64, 50) for k in exp["host_sizes"]]:
                        sys.exit(f"{f}: {key} host sigmas are not the calibration for eps {e}")
                    if arm in fl_S3.SCHEMES and r.get("diagnostics") != diag:
                        sys.exit(f"{f}: {key} stored diagnostics differ from the recomputed partition")
                    if e in EPS:
                        out[(e, seed, fold)] = r
        n_planned = len(out) + (NR if arm in ("task", "random") else 0)     # E5: plus its validated eps-8 rows (one per run)
        if len(rows) != n_planned:
            sys.exit(f"{f}: {len(rows)} rows for {n_planned} planned (validated, unique) keys")
        return out, diag_all

    data, parts = {}, {}
    for arm in ("task", "random", "tool", "dirichlet", "noise"):
        data[arm], parts[arm] = load(arm)
    for k in data["task"]:
        if len({tuple(data[a][k]["test_session_idx"]) for a in data}) != 1:
            sys.exit(f"{k}: arms evaluated on different test sessions")

    print(f"Heterogeneity (mean over {NR} partitions; host benign share and size ranges over all partitions)")
    het = {}
    for arm, P in parts.items():
        jac, bshare, bshare_tr, sizes, flipfrac = [], [], [], [], []
        for hosts, flipped in P.values():
            T = [{t for i in h for t in tools_of[i]} for h in hosts if len(h)]
            jac.append(np.mean([len(a & b) / len(a | b) for a, b in itertools.combinations(T, 2)]))
            bshare += [float((labels[h] == 0).mean()) for h in hosts if len(h)]
            tr = labels.copy(); tr[flipped] = 1 - tr[flipped]
            bshare_tr += [float((tr[h] == 0).mean()) for h in hosts if len(h)]
            sizes += [len(h) for h in hosts if len(h)]
            flipfrac.append(len(flipped) / sum(len(h) for h in hosts))
        het[arm] = {"tool_jaccard": float(np.mean(jac)), "benign_share_clean": [min(bshare), max(bshare)],
                    "benign_share_trained": [min(bshare_tr), max(bshare_tr)],
                    "host_size": [min(sizes), max(sizes)], "flipped_share": [min(flipfrac), max(flipfrac)]}
        print(f"  {arm:9s} tool Jaccard {het[arm]['tool_jaccard']:.3f} | benign share clean {min(bshare):.3f}-{max(bshare):.3f}"
              f" trained {min(bshare_tr):.3f}-{max(bshare_tr):.3f} "
              f"| host size {min(sizes)}-{max(sizes)} | flipped {min(flipfrac):.3f}-{max(flipfrac):.3f}")

    print(f"\nAUROC (mean over {NR} runs) and paired contrasts A - B (seed-blocked 95% CI, df {len(SEEDS) - 1}; all-pairs CI descriptive)")
    res = {"heterogeneity": het, "means": {}, "contrasts": {}}
    for e in EPS:
        for arm in data:
            v = [data[arm][(e, s, f)]["auroc"] for s in SEEDS for f in FOLDS]
            res["means"][f"{arm}|{e}"] = [st.mean(v), st.pstdev(v)]
            print(f"  eps {e:>4} {arm:9s} {st.mean(v):.3f} ({'population sd, not the sample SD of Table 10' if cli.five_seed else 'sd'} "
                  f"{st.pstdev(v):.3f})")
        for A, B in (("tool", "task"), ("noise", "task"), ("dirichlet", "random"), ("dirichlet", "task")):
            d = {(s, f): data[A][(e, s, f)]["auroc"] - data[B][(e, s, f)]["auroc"] for s in SEEDS for f in FOLDS}
            sd = [st.mean(d[(s, f)] for f in FOLDS) for s in SEEDS]
            ci = stats.ttest_1samp(sd, 0).confidence_interval(0.95)
            ca = stats.ttest_1samp(list(d.values()), 0).confidence_interval(0.95)
            res["contrasts"][f"{A}-{B}|{e}"] = {"diff": st.mean(d.values()), "per_seed": sd, "ci_seed": [ci.low, ci.high],
                                                "wins": sum(x > 0 for x in d.values()), "ci_allpairs": [ca.low, ca.high]}
            print(f"  eps {e:>4} {A + ' - ' + B:18s} {st.mean(d.values()):+.3f}  seeds " + " ".join(f"{x:+.3f}" for x in sd)
                  + f"  CI_seed [{ci.low:+.3f}, {ci.high:+.3f}]  wins {sum(x > 0 for x in d.values())}/{NR}"
                  + f"  (all-pairs [{ca.low:+.3f}, {ca.high:+.3f}])")
    if cli.json:
        json.dump(res, open(cli.json, "w"), indent=1)


if __name__ == "__main__":
    main()
