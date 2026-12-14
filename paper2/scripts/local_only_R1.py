#!/usr/bin/env python3
"""Local-only baseline: every host of the FL task partition trains ALONE, no aggregation.

This is FL at eps = inf WITHOUT the averaging step, with the
same random-number schedule: fl_R1.py's split (federated_split, task partition, per-host validation held out of each host's
training data, as E4 with --val-cohort per_host); torch.manual_seed(seed) and np.random.seed(seed); host loaders with FL's
shuffle generator (seed*1000+10+h); the global model built first, then every host model built and loaded with its weights
(FL's order); fl_R1.setup_host without DP (Adam, lr; persisted per host); then for each round, hosts in order, each runs
--local-epochs fl_R1.local_epoch passes on its own weights (no global state is loaded: no averaging), and one validation
pass (fl_R1.score on the pooled per-host validation cohort, as FL scores its global model each round; its output is
discarded) keeps the global RNG stream aligned with FL's. Each host then scores the shared outer test fold. Reported per (N, seed, fold): every host's test scores and AUROC,
the mean host AUROC, and the ensemble (mean of the host probabilities) AUROC. Rows are paired with FL rows of the same
(N, seed, fold) through the identical split fingerprint (fl_R1.fingerprint).
Rows carry config, device, versions and source digest; resume keeps only rows whose config, split, host sizes, steps and
recomputed AUROCs check out. One writer per output file (lock). Exit 1 if the grid is incomplete or inconsistent.

usage (project root): python paper2/scripts/local_only_R1.py --pooled --n-hosts 4 8 16 --seeds 7 42 123 \
                      --out paper2/results_R1_local/local_only
"""
import argparse, collections, math, statistics as st, sys, time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fl_R1 as FL  # noqa: E402
import _pins  # noqa: E402
from _cache import cached_encode  # noqa: E402
from _splits import federated_split  # noqa: E402
from _resume import save_results  # noqa: E402

SOURCES = [Path(__file__).resolve(), Path(__file__).resolve().parent / "_resume.py"] + list(FL.SOURCES)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["mlp"], default="mlp")
    p.add_argument("--mode", default="content")
    p.add_argument("--raw-dir", default="data/raw/ras_eval")
    p.add_argument("--pooled", action="store_true")
    p.add_argument("--partition", choices=["task"], default="task")
    p.add_argument("--n-hosts", type=int, nargs="+", default=[4, 8, 16])
    p.add_argument("--rounds", type=int, default=50, help="FL rounds being mirrored")
    p.add_argument("--local-epochs", type=int, default=1, help="local epochs per round (FL's --local-epochs)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 123])
    p.add_argument("--out", required=True)
    return p.parse_args()


def run_config(a):
    keys = ("arch", "mode", "raw_dir", "pooled", "partition", "rounds", "local_epochs", "batch_size", "lr", "hidden_dim",
            "folds", "val_frac")
    cfg = {k: getattr(a, k) for k in keys}
    cfg["val_cohort"] = "per_host"
    cfg["run_format"] = "R1local_v2"
    return cfg


def run_one(a, n_hosts, seed, fold, per_host, te, graphs, in_dim, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    hosts = []
    for h, (ht, hv) in enumerate(per_host):
        if len(ht) == 0:
            continue
        g = torch.Generator().manual_seed(seed * 1000 + 10 + h)                     # FL's host sampling stream
        hosts.append({"h": h, "n": len(ht), "val": [graphs[i] for i in hv],
                      "loader": DataLoader([graphs[i] for i in ht], batch_size=a.batch_size, shuffle=True, generator=g)})
    val_graphs = [x for H in hosts for x in H["val"]]                                # FL's pooled per-host cohort
    test_graphs = [graphs[i] for i in te]
    init = FL.get_state(FL.build_model(a.arch, in_dim, a.hidden_dim).to(device))   # FL's global model, built first
    for H in hosts:                                                                  # then every host model (FL's order)
        base = FL.build_model(a.arch, in_dim, a.hidden_dim).to(device)
        FL.load_state(base, init, device)
        H["model"], H["opt"], H["dl"], _ = FL.setup_host(base, H["loader"], a, float("inf"),
                                                         a.rounds * a.local_epochs, seed, H["h"], device)
        H["steps"] = 0
    for _ in range(a.rounds):
        for H in hosts:                                                              # no global state loaded: no averaging
            for _ in range(a.local_epochs):
                H["steps"] += FL.local_epoch(H["model"], H["opt"], H["dl"], device)
        FL.score(hosts[0]["model"], val_graphs, a.batch_size, device)                # FL's per-round validation pass (RNG)
    scored = [FL.score(H["model"], test_graphs, a.batch_size, device) for H in hosts]
    labels = scored[0][1]
    if any(tl != labels for _, tl in scored):
        raise RuntimeError("hosts scored different test label orders")
    host_scores = [tp for tp, _ in scored]
    ens = np.mean(host_scores, axis=0).tolist()
    host_au = [float(roc_auc_score(labels, tp)) for tp in host_scores]
    return {"n_hosts": n_hosts, "seed": seed, "fold": fold,
            "host_ids": [H["h"] for H in hosts], "host_sizes": [H["n"] for H in hosts],
            "host_steps": [H["steps"] for H in hosts], "host_aurocs": host_au,
            "mean_host_auroc": float(st.mean(host_au)), "ensemble_auroc": float(roc_auc_score(labels, ens)),
            "n_test": len(test_graphs), "test_session_idx": [int(graphs[i].session_idx) for i in te],
            "test_labels": labels, "host_test_scores": host_scores, "ensemble_scores": ens}


def key_of(r):
    if not isinstance(r, dict):
        return None
    k = (r.get("n_hosts"), r.get("seed"), r.get("fold"))
    return k if all(isinstance(x, int) and not isinstance(x, bool) for x in k) else None


def valid_row(r, a, exp, label_of, producer):
    """A finished row that can be trusted: config, producer, split identity, exact host roster, steps, finite scores in
    [0, 1] of the right shapes, and AUROCs (per host and ensemble) recomputed from the saved scores."""
    try:
        if "error" in r or r.get("config") != run_config(a) or any(r.get(k) != v for k, v in producer.items()):
            return False
        if any(r.get(k) != v for k, v in exp.items()):
            return False
        k = len(exp["host_ids"])
        if not (isinstance(r.get("host_ids"), list) and all(isinstance(x, int) and not isinstance(x, bool) for x in r["host_ids"])):
            return False
        if r["host_steps"] != [a.rounds * a.local_epochs * math.ceil(n / a.batch_size) for n in exp["host_sizes"]]:
            return False
        lab, S = r["test_labels"], r["host_test_scores"]
        if lab != [label_of[i] for i in r["test_session_idx"]] or not set(lab) <= {0, 1} or len(set(lab)) != 2:
            return False
        if not (isinstance(S, list) and len(S) == k and len(r["host_aurocs"]) == k
                and all(isinstance(x, list) and len(x) == len(lab) for x in S)):
            return False
        prob = lambda v: isinstance(v, float) and math.isfinite(v) and 0.0 <= v <= 1.0
        E = r["ensemble_scores"]
        if not (all(prob(v) for x in S for v in x) and all(prob(v) for v in r["host_aurocs"])
                and isinstance(E, list) and len(E) == len(lab) and all(prob(v) for v in E)
                and prob(r["mean_host_auroc"]) and prob(r["ensemble_auroc"])):
            return False                                     # flat, finite, in [0, 1], typed before any comparison
        au = [roc_auc_score(lab, x) for x in S]
        ens = np.mean(S, axis=0)
        return (all(abs(x - y) <= 1e-9 for x, y in zip(au, r["host_aurocs"]))
                and abs(st.mean(au) - r["mean_host_auroc"]) <= 1e-9
                and np.allclose(ens, E, rtol=0.0, atol=1e-12)
                and roc_auc_score(lab, ens) == r["ensemble_auroc"]                # exact: same floats, same computation
                and roc_auc_score(lab, E) == r["ensemble_auroc"])                 # the saved vector itself, too
    except (KeyError, TypeError, ValueError, IndexError):
        return False


def main():
    a = parse_args()
    if not a.pooled:
        sys.exit("[LOCAL-R1] --pooled is required")
    if a.rounds < 1 or a.local_epochs < 1 or not 0 < a.val_frac < 1:
        sys.exit("[LOCAL-R1] --rounds and --local-epochs must be >= 1 and --val-frac in (0, 1) (as FL's E4)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    import opacus, torch_geometric
    versions = {"torch": torch.__version__, "opacus": opacus.__version__, "torch_geometric": torch_geometric.__version__}
    _pins.check_inputs(a.raw_dir, a.mode, a.pooled)
    if any(versions[k] != v for k, v in _pins.PINS.items()):
        sys.exit(f"[LOCAL-R1] library versions {versions} violate the pins {_pins.PINS}")
    producer = {"device": device.type, "versions": versions, "source_digest": _pins.source_digest(SOURCES)}
    graphs, _, in_dim = cached_encode(a.raw_dir, a.mode, a.pooled)
    task_ids = np.array([g.task_id for g in graphs])
    label_of = {int(g.session_idx): int(g.y.item()) for g in graphs}
    out = Path(a.out) / f"local_only_R1_{a.arch}_{a.partition}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = run_config(a)
    _pins.acquire_lock(out)
    existing = _pins.read_results(out)
    foreign = {r.get("device") for r in existing if isinstance(r, dict) and r.get("device") not in (None, device.type)}
    if foreign:
        sys.exit(f"[LOCAL-R1] {out} holds rows produced on {sorted(foreign)}, this run is on {device.type}; "
                 "use the machine's own output folder")
    rows = [r for r in existing if isinstance(r, dict) and not (r.get("config") == cfg and key_of(r) is None)]
    last_saved = list(existing)                                     # what is on disk; compared by identity at the end
    jobs, expected = [], {}
    for n in a.n_hosts:
        for seed in a.seeds:
            for fold, per_host, te in federated_split(task_ids, a.folds, n, a.val_frac, seed, partition=a.partition):
                key = (n, seed, fold)
                expected[key] = {"split_fingerprint": FL.fingerprint(graphs, per_host, te), "n_test": len(te),
                                 "test_session_idx": [int(graphs[i].session_idx) for i in te],
                                 "host_ids": [h for h, (ht, _) in enumerate(per_host) if len(ht)],
                                 "host_sizes": [len(ht) for ht, _ in per_host if len(ht)]}
                if len({label_of[int(graphs[i].session_idx)] for ht, hv in per_host if len(ht) for i in hv}) < 2:
                    sys.exit(f"[LOCAL-R1] split {key}: pooled validation cohort lacks one of the classes")
                jobs.append((key, per_host, te))
    any_run = False
    for key, per_host, te in jobs:
        ok = [r for r in rows if r.get("config") == cfg and key_of(r) == key
              and valid_row(r, a, expected[key], label_of, producer)]
        if len(ok) == 1 or (ok and all(x["host_test_scores"] == ok[0]["host_test_scores"] for x in ok)):
            rows = [r for r in rows if r is ok[0] or not (r.get("config") == cfg and key_of(r) == key)]
            continue                                                 # (disagreeing valid copies are rerun below)
        rows = [r for r in rows if not (r.get("config") == cfg and key_of(r) == key)]
        t0 = time.time()
        try:
            r = run_one(a, *key, per_host, te, graphs, in_dim, device)
            r.update({"config": cfg, **producer, "split_fingerprint": expected[key]["split_fingerprint"],
                      "wallclock_s": round(time.time() - t0, 1)})
            print(f"[LOCAL-R1] N={key[0]} seed={key[1]} fold={key[2]} mean host AUROC={r['mean_host_auroc']:.3f} "
                  f"ensemble={r['ensemble_auroc']:.3f} ({r['wallclock_s']}s)", flush=True)
        except Exception as ex:
            r = {"n_hosts": key[0], "seed": key[1], "fold": key[2], "config": cfg, "error": repr(ex)}
            print(f"[LOCAL-R1] FAIL {key}: {ex!r}", flush=True)
        rows.append(r)
        any_run = True
        save_results(out, a, rows)
        last_saved = list(rows)
    if [id(r) for r in rows] != [id(r) for r in last_saved]:     # persist any cleanup made after the last checkpoint
        save_results(out, a, rows)
        any_run = True
    mine = [r for r in rows if r.get("config") == cfg and key_of(r) in expected]
    good = [r for r in mine if valid_row(r, a, expected[key_of(r)], label_of, producer)]
    got, want = collections.Counter(key_of(r) for r in good), collections.Counter(expected.keys())
    print(f"[LOCAL-R1] {'wrote' if any_run else 'unchanged'} {out}; check: {sum(got.values())} valid for "
          f"{sum(want.values())} requested, missing={sum((want - got).values())}, invalid={len(mine) - len(good)}", flush=True)
    if want != got or len(mine) != len(good):
        sys.exit("[LOCAL-R1] INCOMPLETE OR INCONSISTENT RESULTS")
    for n in a.n_hosts:
        g = [r for r in good if r["n_hosts"] == n]
        print(f"[LOCAL-R1] summary N={n} n={len(g)} mean host AUROC={st.mean(r['mean_host_auroc'] for r in g):.3f} "
              f"ensemble AUROC={st.mean(r['ensemble_auroc'] for r in g):.3f}", flush=True)


if __name__ == "__main__":
    main()
