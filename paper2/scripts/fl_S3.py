#!/usr/bin/env python3
"""S3: stronger cross-host heterogeneity at N = 8 hosts (tool inventories, label-noise
regimes, traffic distributions). MLP, FedAvg (+ DP-SGD per host), 50 rounds, eps inf and 4, seeds 7 42 123, 5 folds.

Same outer folds, common validation cohort and training pool as E5 (fl_R1.py --val-cohort common, N = 8): for outer fold f
and seed s, pseed = s * 1_000_003 + f, the cohort is inner_train_val_split(train_f, 0.1, pseed) and the remaining
training sessions are partitioned across the 8 hosts by one of:
  tool        tool-inventory skew: each task's primary tool (most frequent tool_name over its training sessions; ties
              -> alphabetical) defines its tool family; families are shuffled (rng(pseed)) and assigned largest-first to
              the host with the fewest sessions, so hosts see largely disjoint tool sets. Tasks stay whole.
  dirichlet   label (traffic-mix) skew: for each class, host proportions p ~ Dirichlet(0.5 * 1_8) (rng(pseed)); the
              class's sessions, shuffled, are cut at round(cumsum(p) * n_class). Tasks may be split across hosts.
  noise       label-noise regime: the E5 task partition (host_partition_by_task, as fl_R1 common cohort), and 2 of the
              8 hosts (rng(pseed + 7)) have 10% of their training labels flipped (rng(pseed + 8)); validation and test
              labels are never changed.
E5's task and random partitions (results_R1*/fl_E5/) are the paired baselines (identical folds, cohort and seeds).
Training, scoring, accounting and row validation are fl_R1's (run_one, host_expect, valid_row) unchanged; the scheme is
recorded as the run's "partition". Rows record the hosts' tool inventories, clean (pre-flip) and trained class counts and
the flipped sessions. Every scheme must leave all 8 hosts non-empty; finite-eps host sigmas must equal Opacus'
calibration for the target and the host's schedule; the raw per-session tool names must match a pinned manifest (SHA-1
of the ordered tool-name lists, cache order). A result file must end with exactly one validated row per planned key.
Label noise: 10% of each noisy host's sessions (rounded), i.e. 0.6-4.4% of the whole training pool depending on host sizes.

usage (project root): python paper2/scripts/fl_S3.py --scheme tool --out paper2/results_R1_local/fl_S3
"""
import argparse, collections, json, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fl_R1  # noqa: E402
import _pins  # noqa: E402
from _cache import cached_encode  # noqa: E402
from _splits import outer_task_split, inner_train_val_split, host_partition_by_task  # noqa: E402
from _resume import save_results  # noqa: E402
from graph_supervised import load_sessions  # noqa: E402
from lira_train import calibrated_sigma  # noqa: E402

SCHEMES = {"tool": "tool", "dirichlet": "dirichlet_a0.5", "noise": "noise_p0.1_h2"}
N_HOSTS, ALPHA, NOISE_FRAC, NOISY_HOSTS = 8, 0.5, 0.1, 2
TOOLS_SHA1 = "4d7b3c794125447abb48b7dc1c504b32c6f95619"   # json.dumps([[tool_name per call] per session]), cache order
SOURCES = fl_R1.SOURCES + [Path(__file__).resolve()]


def host_split(scheme, tr_in, task_ids, labels, task_tools, pseed):
    """List of N_HOSTS index arrays (into the cache order) and, for 'noise', the flipped session indices."""
    flipped = []
    if scheme == "tool":
        tr_tasks = sorted(set(task_ids[tr_in].tolist()))
        fam = collections.defaultdict(list)
        for t in tr_tasks:
            cnt = task_tools[t]
            fam[min(cnt, key=lambda k: (-cnt[k], k))].append(t)
        order = list(fam)
        np.random.default_rng(pseed).shuffle(order)
        size = {f: int(np.isin(task_ids[tr_in], fam[f]).sum()) for f in order}
        order.sort(key=lambda f: -size[f])                    # stable: shuffled order breaks ties
        load, host_tasks = [0] * N_HOSTS, [[] for _ in range(N_HOSTS)]
        for f in order:
            h = int(np.argmin(load))
            host_tasks[h] += fam[f]
            load[h] += size[f]
        hosts = [np.sort(tr_in[np.isin(task_ids[tr_in], ht)]) for ht in host_tasks]
    elif scheme == "dirichlet":
        rng = np.random.default_rng(pseed)
        parts = [[] for _ in range(N_HOSTS)]
        for c in (0, 1):
            idx = tr_in[labels[tr_in] == c]
            idx = idx[rng.permutation(len(idx))]
            p = rng.dirichlet(ALPHA * np.ones(N_HOSTS))
            cuts = np.round(np.cumsum(p)[:-1] * len(idx)).astype(int)
            for h, chunk in enumerate(np.split(idx, cuts)):
                parts[h] += chunk.tolist()
        hosts = [np.sort(np.array(p_, dtype=int)) for p_ in parts]
    elif scheme == "noise":
        hosts = host_partition_by_task(tr_in, task_ids, N_HOSTS, pseed)
        noisy = np.random.default_rng(pseed + 7).choice(N_HOSTS, NOISY_HOSTS, replace=False)
        rng = np.random.default_rng(pseed + 8)
        for h in sorted(noisy.tolist()):
            k = int(round(NOISE_FRAC * len(hosts[h])))
            flipped += sorted(rng.choice(hosts[h], k, replace=False).tolist())
    else:
        raise ValueError(scheme)
    if any(len(h) == 0 for h in hosts):
        raise SystemExit(f"{scheme}: an empty host (all {N_HOSTS} hosts must hold sessions)")
    if sorted(np.concatenate(hosts).tolist()) != sorted(tr_in.tolist()):
        raise SystemExit(f"{scheme}: host partition does not cover the training pool exactly once")
    return hosts, flipped


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scheme", choices=list(SCHEMES), required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 123])
    p.add_argument("--target-epsilons", nargs="+", default=["inf", "4"])
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args = SimpleNamespace(arch="mlp", mode="content", raw_dir="data/raw/ras_eval", pooled=True,
                           partition=SCHEMES[a.scheme], rounds=a.rounds, local_epochs=1, batch_size=64, lr=1e-3,
                           hidden_dim=128, folds=5, val_frac=0.1, delta=1e-5, max_grad_norm=1.0, accountant="prv",
                           eps_every=5, val_cohort="common", seeds=a.seeds, target_epsilons=a.target_epsilons,
                           n_hosts=[N_HOSTS], out=a.out, scheme=a.scheme)
    import opacus, torch_geometric
    versions = {"torch": torch.__version__, "opacus": opacus.__version__, "torch_geometric": torch_geometric.__version__}
    if any(versions[k] != v for k, v in _pins.PINS.items()):
        sys.exit(f"[S3] library versions {versions} violate the pins {_pins.PINS}")
    _pins.check_inputs(args.raw_dir, args.mode, args.pooled)
    producer = {"device": device.type, "versions": versions, "source_digest": _pins.source_digest(SOURCES)}
    graphs, _, in_dim = cached_encode(args.raw_dir, args.mode, args.pooled)
    task_ids = np.array([g.task_id for g in graphs])
    labels = np.array([int(g.y.item()) for g in graphs])
    label_of = {int(g.session_idx): int(g.y.item()) for g in graphs}
    benign, attacked = load_sessions(args.raw_dir, pooled=True)
    sessions = benign + attacked
    if len(sessions) != len(graphs) or any(int(g.task_id) != int(s["task_id"]) or int(g.y.item()) != s["label"]
                                           or g.x.shape[0] != len(s["calls"]) for g, s in zip(graphs, sessions)):
        sys.exit("[S3] raw sessions are not aligned with the encoding cache")
    tools_of = [[c["tool_name"] for c in s["calls"]] for s in sessions]
    import hashlib
    if hashlib.sha1(json.dumps(tools_of).encode()).hexdigest() != TOOLS_SHA1:
        sys.exit("[S3] raw tool-name manifest differs from the pinned one")

    out = Path(a.out) / f"fl_S3_mlp_{a.scheme}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = fl_R1.run_config(args)
    _pins.acquire_lock(out)
    rows = _pins.read_results(out)
    if any(not isinstance(r, dict) or r.get("config") != cfg or r.get("device") != device.type for r in rows):
        sys.exit(f"[S3] {out} holds rows of another configuration or machine; use a fresh output file")
    jobs, expected = [], {}
    for e in [fl_R1.parse_eps(x) for x in a.target_epsilons]:
        for seed in a.seeds:
            for fold, (tr, te) in enumerate(outer_task_split(task_ids, args.folds)):
                pseed = seed * 1_000_003 + fold
                tr_in, va = inner_train_val_split(tr, args.val_frac, pseed)     # = fl_R1.common_cohort_split
                task_tools = collections.defaultdict(collections.Counter)
                for i in tr_in:
                    task_tools[int(task_ids[i])].update(tools_of[i])
                hosts, flipped = host_split(a.scheme, tr_in, task_ids, labels, task_tools, pseed)
                per_host = [(h, np.array([], dtype=int)) for h in hosts]
                key = (str(fl_R1.eps_label(e)), N_HOSTS, seed, fold)
                fp = fl_R1.fingerprint(graphs, per_host + [(va, [])], te)
                expected[key] = {"split_fingerprint": fp, "n_test": len(te), "n_val": len(va),
                                 "test_session_idx": [int(graphs[i].session_idx) for i in te],
                                 "val_session_idx": [int(graphs[i].session_idx) for i in va],
                                 **fl_R1.host_expect(per_host, args, e)}
                trained = labels.copy()
                trained[flipped] = 1 - trained[flipped]
                diag = {"host_tools": [sorted({t for i in h for t in tools_of[i]}) for h in hosts],
                        "host_class_counts_clean": [[int((labels[h] == 0).sum()), int((labels[h] == 1).sum())] for h in hosts],
                        "host_class_counts_trained": [[int((trained[h] == 0).sum()), int((trained[h] == 1).sum())] for h in hosts],
                        "flipped_session_idx": [int(graphs[i].session_idx) for i in flipped]}
                jobs.append((key, e, seed, fold, per_host, te, va, flipped, fp, diag))
    print(f"[S3] scheme={a.scheme} ({args.partition}) N={N_HOSTS} jobs={len(jobs)} device={device}", flush=True)

    def good(r, key, diag):
        if not (r.get("config") == cfg and fl_R1.key_of(r) == key and r.get("diagnostics") == diag
                and fl_R1.valid_row(r, args, expected[key], label_of, producer)):
            return False
        if key[0] in ("inf", "clip"):
            return True
        return r["host_sigma"] == [calibrated_sigma(float(key[0]), n_h, args.batch_size, args.rounds * args.local_epochs)
                                   for n_h in expected[key]["host_sizes"]]

    for key, e, seed, fold, per_host, te, va, flipped, fp, diag in jobs:
        ok = [r for r in rows if good(r, key, diag)]
        if ok:                                            # keep exactly one validated row for the key
            rows = [r for r in rows if fl_R1.key_of(r) != key] + ok[:1]
            continue
        rows = [r for r in rows if fl_R1.key_of(r) != key]
        g_used = list(graphs)
        for i in flipped:                                    # training copies only; val/test indices are disjoint
            g = graphs[i].clone()
            g.y = 1 - g.y
            g_used[i] = g
        t0 = time.time()
        r = fl_R1.run_one(args, e, N_HOSTS, seed, fold, per_host, te, g_used, in_dim, device, common_val=va)
        r.update({"config": cfg, **producer, "split_fingerprint": fp, "diagnostics": diag,
                  "wallclock_s": round(time.time() - t0, 1)})
        if not good(r, key, diag):
            sys.exit(f"[S3] {key}: finished row fails validation (fl_R1.valid_row or sigma calibration)")
        rows.append(r)
        save_results(out, args, rows)
        print(f"[S3] {a.scheme} eps={key[0]:>4} seed={seed} fold={fold} AUROC={r['auroc']:.3f} "
              f"val@last={r['round_trace'][-1]['val_auroc']:.3f} ({r['wallclock_s']}s)", flush=True)
    save_results(out, args, rows)
    diags = {j[0]: j[9] for j in jobs}
    keys = collections.Counter(fl_R1.key_of(r) for r in rows)
    if set(keys) != set(expected) or any(v != 1 for v in keys.values()) or \
            not all(good(r, fl_R1.key_of(r), diags[fl_R1.key_of(r)]) for r in rows):
        sys.exit(f"[S3] {out}: INCOMPLETE OR INCONSISTENT ({len(rows)} rows for {len(expected)} planned keys)")
    print(f"[S3] {out}: {len(rows)} of {len(expected)} runs, one validated row per planned key", flush=True)


if __name__ == "__main__":
    main()
