#!/usr/bin/env python3
"""Federated training with per-host DP-SGD (E3, E4 and E5).

Same protocol as fl_dp_train.py (whose helper functions it imports): FedAvg, E=1 local epoch per
round, Adam (lr 1e-3, persisted per host across rounds), per-host Opacus engine persisted across rounds,
weights proportional to host training size, frozen outer folds (splits/outer_folds.json).
Additional options beyond the base FedAvg recipe:
  --arch sage_dense   dense GraphSAGE (exact per-graph gradients; see dense_sage.py)
  --partition         task (disjoint tasks per host, as E3/E4) or random (IID; E5 sensitivity)
  eps "clip"          Poisson sampling + per-sample clipping, zero noise (control)
  PRV accountant explicit; per-host sampling and noise generators; empty Poisson draw -> noise-only step
  per-round validation AUROC of the global model on the pooled host validation sets, and every
  --eps-every rounds the hosts' cumulative epsilon (convergence evidence)
  per-row config, split fingerprint, test/val scores; split-aware resume; strict completion check.
"""
import argparse
import collections
import hashlib
import json
import math
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from graph_supervised import MLPClassifier  # noqa: E402
from dense_sage import DenseSAGEClassifier  # noqa: E402
from _cache import cached_encode  # noqa: E402
from _splits import federated_split, outer_task_split, inner_train_val_split, host_partition_by_task  # noqa: E402
from _resume import save_results  # noqa: E402
from fl_dp_train import get_state, load_state, weighted_average, inner_module  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402
import _pins  # noqa: E402

SOURCES = [Path(__file__).resolve()] + [Path(__file__).resolve().parent / f for f in
           ("fl_dp_train.py", "_splits.py", "dense_sage.py", "_cache.py", "_pins.py")] + \
          [Path(__file__).resolve().parent.parent.parent / "scripts" / "graph_supervised.py"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["mlp", "sage_dense"], default="mlp")
    p.add_argument("--mode", choices=["content"], default="content")
    p.add_argument("--raw-dir", default="data/raw/ras_eval")
    p.add_argument("--pooled", action="store_true")
    p.add_argument("--partition", choices=["task", "random"], default="task")
    p.add_argument("--n-hosts", type=int, nargs="+", default=[4])
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 123])
    p.add_argument("--target-epsilons", nargs="+", default=["clip", "0.5", "1", "2", "4", "8", "inf"])
    p.add_argument("--delta", type=float, default=1e-5)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--accountant", choices=["prv", "rdp"], default="prv")
    p.add_argument("--eps-every", type=int, default=5)
    p.add_argument("--val-cohort", choices=["per_host", "common"], default="per_host",
                   help="per_host: each host holds out val_frac of its sessions (E3/E4 protocol). common: one "
                        "validation cohort is held out of the outer training fold first, then the rest is "
                        "partitioned; identical validation sessions for task and random arms (E5 curves).")
    p.add_argument("--out", default="paper2/results_R1")
    return p.parse_args()


def run_config(args):
    keys = ("arch", "mode", "raw_dir", "pooled", "partition", "rounds", "local_epochs", "batch_size", "lr",
            "hidden_dim", "folds", "val_frac", "delta", "max_grad_norm", "accountant", "eps_every", "val_cohort")
    cfg = {k: getattr(args, k) for k in keys}
    cfg["run_format"] = "R1fl_v3"
    return cfg


def parse_eps(s):
    """'clip' and 'inf' are the only non-numeric budgets; numeric budgets must be finite and > 0."""
    if s == "clip":
        return "clip"
    if s == "inf":
        return float("inf")
    v = float(s)
    if not (math.isfinite(v) and v > 0):
        raise SystemExit(f"invalid epsilon {s!r}")
    return v


def common_cohort_split(task_ids, n_folds, n_hosts, val_frac, seed, partition):
    """Outer fold -> one common validation cohort -> partition of the remaining sessions across hosts.
    Yields (fold, [(host_train, empty_val), ...], test_idx, val_idx)."""
    for fold, (tr, te) in enumerate(outer_task_split(task_ids, n_folds)):
        pseed = seed * 1_000_003 + fold
        tr_in, va = inner_train_val_split(tr, val_frac, pseed)
        if partition == "task":
            hosts = host_partition_by_task(tr_in, task_ids, n_hosts, pseed)
        else:
            perm = np.random.default_rng(pseed).permutation(len(tr_in))
            hosts = [np.sort(tr_in[part]) for part in np.array_split(perm, n_hosts)]
        yield fold, [(h, np.array([], dtype=int)) for h in hosts], te, va


def eps_label(e):
    return e if e == "clip" else ("inf" if e == float("inf") else e)


def key_of(r):
    if not isinstance(r, dict):
        return None
    e, n, s_, f = r.get("target_epsilon"), r.get("n_hosts"), r.get("seed"), r.get("fold")
    if not isinstance(e, (str, int, float)) or isinstance(e, bool):
        return None
    if any(not isinstance(x, int) or isinstance(x, bool) for x in (n, s_, f)):
        return None
    return (str(e), n, s_, f)


def build_model(arch, in_dim, hidden):
    return MLPClassifier(in_dim, hidden) if arch == "mlp" else DenseSAGEClassifier(in_dim, hidden)


def fingerprint(graphs, per_host, te):
    ids = [[[int(graphs[i].session_idx) for i in part] for part in hv] for hv in per_host]
    ids.append([int(graphs[i].session_idx) for i in te])
    return hashlib.sha1(json.dumps(ids).encode()).hexdigest()


@torch.no_grad()
def score(model, graphs, bs, device):
    model.eval()
    probs, labels = [], []
    for b in DataLoader(graphs, batch_size=bs, shuffle=False):
        b = b.to(device)
        probs += F.softmax(model(b), dim=1)[:, 1].cpu().tolist()
        labels += b.y.view(-1).cpu().tolist()
    return probs, labels


def setup_host(model, loader, args, target_eps, steps_epochs, seed, h, device):
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    if target_eps == float("inf"):
        return model, opt, loader, None
    from opacus import PrivacyEngine
    pe = PrivacyEngine(accountant=args.accountant)
    if target_eps == "clip":
        model, opt, loader = pe.make_private(module=model, optimizer=opt, data_loader=loader,
                                             noise_multiplier=0.0, max_grad_norm=args.max_grad_norm)
    else:
        model, opt, loader = pe.make_private_with_epsilon(module=model, optimizer=opt, data_loader=loader,
                                                          epochs=steps_epochs, target_epsilon=target_eps,
                                                          target_delta=args.delta, max_grad_norm=args.max_grad_norm)
    opt.generator = torch.Generator(device=device).manual_seed(seed * 1000 + 100 + h)  # host noise stream
    collate = loader.collate_fn
    loader.collate_fn = lambda b: None if len(b) == 0 else collate(b)
    return model, opt, loader, pe


def local_epoch(model, opt, loader, device):
    model.train()
    n = 0
    for b in loader:
        if b is None:  # empty Poisson draw: noise-only step, still accounted
            opt.zero_grad()
            for prm in model.parameters():
                if prm.requires_grad:
                    prm.grad_sample = torch.zeros((0, *prm.shape), device=prm.device)
            opt.step()
            n += 1
            continue
        b = b.to(device)
        opt.zero_grad()
        F.cross_entropy(model(b), b.y.view(-1)).backward()
        opt.step()
        n += 1
    return n


def run_one(args, target_eps, n_hosts, seed, fold, per_host, te, graphs, in_dim, device, common_val=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    hosts = []
    for h, (ht, hv) in enumerate(per_host):
        if len(ht) == 0:
            continue
        g = torch.Generator().manual_seed(seed * 1000 + 10 + h)  # host sampling stream
        hosts.append({"h": h, "n": len(ht), "loader": DataLoader([graphs[i] for i in ht], batch_size=args.batch_size,
                                                                 shuffle=True, generator=g),
                      "val": [graphs[i] for i in hv]})
    val_graphs = [graphs[i] for i in common_val] if common_val is not None else [x for H in hosts for x in H["val"]]
    test_graphs = [graphs[i] for i in te]
    glob = build_model(args.arch, in_dim, args.hidden_dim).to(device)
    init = get_state(glob)
    for H in hosts:
        base = build_model(args.arch, in_dim, args.hidden_dim).to(device)
        load_state(base, init, device)
        H["model"], H["opt"], H["dl"], H["pe"] = setup_host(base, H["loader"], args, target_eps,
                                                           args.rounds * args.local_epochs, seed, H["h"], device)
        H["steps"] = 0
    trace = []
    for rnd in range(1, args.rounds + 1):
        gs = get_state(glob)
        states, weights = [], []
        for H in hosts:
            load_state(inner_module(H["model"]), gs, device)
            for _ in range(args.local_epochs):
                H["steps"] += local_epoch(H["model"], H["opt"], H["dl"], device)
            states.append(get_state(inner_module(H["model"])))
            weights.append(H["n"])
        load_state(glob, weighted_average(states, weights), device)
        vp, vl = score(glob, val_graphs, args.batch_size, device)   # last round's pass is the one saved below
        t = {"round": rnd, "val_auroc": float(roc_auc_score(vl, vp)) if len(set(vl)) > 1 else None}
        if target_eps not in (float("inf"), "clip") and (rnd % args.eps_every == 0 or rnd == args.rounds):
            t["host_eps"] = [float(H["pe"].get_epsilon(args.delta)) for H in hosts]
        trace.append(t)
    tp, tl = score(glob, test_graphs, args.batch_size, device)
    final_eps = [float(H["pe"].get_epsilon(args.delta)) if H["pe"] is not None and target_eps != "clip" else None
                 for H in hosts]
    return {
        "target_epsilon": eps_label(target_eps), "n_hosts": n_hosts, "seed": seed, "fold": fold,
        "auroc": float(roc_auc_score(tl, tp)),
        "host_ids": [H["h"] for H in hosts], "host_sizes": [H["n"] for H in hosts],
        "host_steps": [H["steps"] for H in hosts],
        "host_steps_per_epoch": [len(H["dl"]) for H in hosts],
        "host_sigma": [float(H["opt"].noise_multiplier) if H["pe"] is not None else None for H in hosts],
        "host_final_eps": final_eps,
        "n_test": len(test_graphs), "n_val": len(val_graphs),
        "test_scores": tp, "test_labels": tl, "val_scores": vp, "val_labels": vl,
        "test_session_idx": [int(graphs[i].session_idx) for i in te],
        "val_session_idx": [int(g.session_idx) for g in val_graphs],
        "round_trace": trace,
    }


def host_expect(per_host, args, target_eps):
    """Active hosts, sizes and Opacus steps per epoch recomputed from the split."""
    ids, sizes, spe = [], [], []
    for h, (ht, hv) in enumerate(per_host):
        if len(ht) == 0:
            continue
        L = int(np.ceil(len(ht) / args.batch_size))
        if target_eps != float("inf") and int(1 / (1 / L)) != L:
            raise SystemExit(f"[FL-R1] host {h} ({len(ht)} sessions, batch {args.batch_size}): Opacus would draw "
                             f"{int(1 / (1 / L))} batches per epoch but calibrate for {L}; choose another batch size")
        ids.append(h); sizes.append(len(ht)); spe.append(L)
    return {"host_ids": ids, "host_sizes": sizes, "host_steps_per_epoch": spe}


def replay_eps(sigma, n_train, steps, args):
    """Recompute a host's epsilon from its own sigma, sampling rate and step count (PRV, as Opacus)."""
    from opacus.accountants import create_accountant
    acc = create_accountant(args.accountant)
    acc.history = [(sigma, 1 / int(np.ceil(n_train / args.batch_size)), steps)]
    return float(acc.get_epsilon(args.delta))


def valid_row(r, args, exp, label_of, producer):
    try:
        if "error" in r or r.get("config") != run_config(args):
            return False
        if any(r.get(k) != v for k, v in producer.items()):   # same device type, versions and training code
            return False
        if any(r.get(k) != v for k, v in exp.items()):
            return False
        nh = len(exp["host_ids"])
        if r["host_steps"] != [args.rounds * args.local_epochs * x for x in exp["host_steps_per_epoch"]]:
            return False
        if not (len(r["host_sigma"]) == len(r["host_final_eps"]) == nh):
            return False
        e = r["target_epsilon"]
        for sig, fe in zip(r["host_sigma"], r["host_final_eps"]):
            if e == "inf" and (sig is not None or fe is not None):
                return False
            if e == "clip" and (sig != 0.0 or fe is not None):
                return False
            if e not in ("inf", "clip") and not (isinstance(sig, float) and math.isfinite(sig) and sig > 0
                                                 and isinstance(fe, float) and math.isfinite(fe) and 0 < fe <= float(e)):
                return False
        if e not in ("inf", "clip"):
            for sig, n, st_, fe in zip(r["host_sigma"], exp["host_sizes"], r["host_steps"], r["host_final_eps"]):
                if abs(replay_eps(sig, n, st_, args) - fe) > 1e-6:   # catches a reset or stale accountant
                    return False
        tr = r["round_trace"]
        if [t.get("round") for t in tr] != list(range(1, args.rounds + 1)):
            return False
        for t in tr:
            v = t.get("val_auroc")
            if not (isinstance(v, float) and math.isfinite(v) and 0 <= v <= 1):
                return False
            due = e not in ("inf", "clip") and (t["round"] % args.eps_every == 0 or t["round"] == args.rounds)
            if due != ("host_eps" in t):
                return False
            if due and not (len(t["host_eps"]) == nh and all(isinstance(x, float) and math.isfinite(x) and 0 < x <= float(e)
                                                              for x in t["host_eps"])):
                return False
        if e not in ("inf", "clip"):
            if tr[-1]["host_eps"] != r["host_final_eps"]:
                return False
            seq = [t["host_eps"] for t in tr if "host_eps" in t]
            if any(b < a - 1e-12 for s0, s1 in zip(seq, seq[1:]) for a, b in zip(s0, s1)):   # cumulative eps never falls
                return False
        if r["val_labels"] != [label_of[i] for i in r["val_session_idx"]]:
            return False
        vau = roc_auc_score(r["val_labels"], r["val_scores"])
        if not (math.isfinite(vau) and abs(vau - tr[-1]["val_auroc"]) <= 1e-9):
            return False
        for S, L, n in ((r["test_scores"], r["test_labels"], r["n_test"]), (r["val_scores"], r["val_labels"], r["n_val"])):
            if len(S) != n or len(L) != n or not all(isinstance(x, float) and math.isfinite(x) and 0 <= x <= 1 for x in S) \
                    or not set(L) <= {0, 1}:
                return False
        if r["test_labels"] != [label_of[i] for i in r["test_session_idx"]]:
            return False
        au = roc_auc_score(r["test_labels"], r["test_scores"])
        if not (math.isfinite(au) and abs(au - r["auroc"]) <= 1e-9):
            return False
        return True
    except (KeyError, TypeError, ValueError, IndexError):
        return False


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    import opacus, torch_geometric
    versions = {"torch": torch.__version__, "opacus": opacus.__version__, "torch_geometric": torch_geometric.__version__}
    print(f"[FL-R1] device={device} arch={args.arch} partition={args.partition} N={args.n_hosts}", flush=True)
    if not args.pooled:
        sys.exit("[FL-R1] --pooled is required (all 605 benign sessions)")
    if args.local_epochs < 1 or args.rounds < 1 or args.eps_every < 1:
        sys.exit("[FL-R1] --rounds, --local-epochs and --eps-every must be >= 1")
    if not 0 < args.val_frac < 1:
        sys.exit("[FL-R1] --val-frac must be in (0, 1): every round is validated")
    _pins.check_inputs(args.raw_dir, args.mode, args.pooled)
    if any(versions[k] != v for k, v in _pins.PINS.items()):
        sys.exit(f"[FL-R1] library versions {versions} violate the pins {_pins.PINS}")
    producer = {"device": device.type, "versions": versions, "source_digest": _pins.source_digest(SOURCES)}
    graphs, _, in_dim = cached_encode(args.raw_dir, args.mode, args.pooled)
    task_ids = np.array([g.task_id for g in graphs])
    label_of = {int(g.session_idx): int(g.y.item()) for g in graphs}
    out = Path(args.out) / f"fl_R1_{args.arch}_{args.partition}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = run_config(args)
    _pins.acquire_lock(out)
    existing = _pins.read_results(out)
    foreign = {r.get("device") for r in existing if isinstance(r, dict)          # whole file, any config
               and r.get("device") not in (None, device.type)}
    if foreign:
        sys.exit(f"[FL-R1] {out} holds rows produced on {sorted(foreign)}, this run is on {device.type}; "
                 "use the machine's own output folder (Colab results_R1/..., Mac results_R1_local/...)")
    rows = [r for r in existing if isinstance(r, dict) and not (r.get("config") == cfg and key_of(r) is None)]
    expected, n_skip = {}, 0
    jobs, any_run = [], False
    for e in [parse_eps(x) for x in args.target_epsilons]:
        for n in args.n_hosts:
            for seed in args.seeds:
                if args.val_cohort == "per_host":
                    splits = ((f, ph, te, None) for f, ph, te in
                              federated_split(task_ids, args.folds, n, args.val_frac, seed, partition=args.partition))
                else:
                    splits = common_cohort_split(task_ids, args.folds, n, args.val_frac, seed, args.partition)
                for fold, per_host, te, cval in splits:
                    key = (str(eps_label(e)), n, seed, fold)
                    fp = fingerprint(graphs, per_host + ([(cval, [])] if cval is not None else []), te)
                    n_val = len(cval) if cval is not None else sum(len(hv) for ht, hv in per_host if len(ht))
                    val_ids = (list(cval) if cval is not None
                               else [i for ht, hv in per_host if len(ht) for i in hv])
                    expected[key] = {"split_fingerprint": fp, "n_test": len(te), "n_val": n_val,
                                     "test_session_idx": [int(graphs[i].session_idx) for i in te],
                                     "val_session_idx": [int(graphs[i].session_idx) for i in val_ids],
                                     **host_expect(per_host, args, e)}
                    if len({label_of[i] for i in expected[key]["val_session_idx"]}) < 2:
                        sys.exit(f"[FL-R1] split {key}: validation cohort lacks one of the classes")
                    jobs.append((key, e, n, seed, fold, per_host, te, cval, fp))
    # every requested split and schedule has been checked above; nothing is trained or written before this point
    for key, e, n, seed, fold, per_host, te, cval, fp in jobs:
        ok = [r for r in rows if r.get("config") == cfg and key_of(r) == key
              and valid_row(r, args, expected[key], label_of, producer)]
        if ok:
            rows = [r for r in rows if r is ok[0] or not (r.get("config") == cfg and key_of(r) == key)]
            n_skip += 1
            continue
        rows = [r for r in rows if not (r.get("config") == cfg and key_of(r) == key)]
        t0 = time.time()
        try:
            r = run_one(args, e, n, seed, fold, per_host, te, graphs, in_dim, device, common_val=cval)
            r.update({"config": cfg, **producer, "split_fingerprint": fp,
                      "wallclock_s": round(time.time() - t0, 1)})
            print(f"[FL-R1] eps={key[0]:>4} N={n} seed={seed} fold={fold} AUROC={r['auroc']:.3f} "
                  f"val@last={r['round_trace'][-1]['val_auroc']} ({r['wallclock_s']}s)", flush=True)
        except Exception as ex:  # recorded, never counted as complete
            r = {"target_epsilon": key[0] if key[0] in ("inf", "clip") else e, "n_hosts": n, "seed": seed,
                 "fold": fold, "config": cfg, "error": repr(ex)}
            print(f"[FL-R1] FAIL {key}: {ex!r}", flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        rows.append(r)
        any_run = True
        save_results(out, args, rows)
    if any_run or len(rows) != len(existing):
        save_results(out, args, rows)
    mine = [r for r in rows if r.get("config") == cfg and key_of(r) in expected]   # this campaign's grid only
    good = [r for r in mine if valid_row(r, args, expected[key_of(r)], label_of, producer)]
    got = collections.Counter(key_of(r) for r in good)
    want = collections.Counter(expected.keys())
    print(f"[FL-R1] {'wrote' if (any_run or len(rows) != len(existing)) else 'unchanged'} {out} (resumed {n_skip}); check: {sum(got.values())} valid for {sum(want.values())} "
          f"requested, missing={sum((want - got).values())}, extra={sum((got - want).values())}, "
          f"invalid={len(mine) - len(good)}", flush=True)
    if want != got or len(mine) != len(good):
        sys.exit("[FL-R1] INCOMPLETE OR INCONSISTENT RESULTS")
    by = collections.defaultdict(list)
    for r in good:
        by[(r["n_hosts"], str(r["target_epsilon"]))].append(r["auroc"])
    for k in sorted(by, key=str):
        print(f"[FL-R1] summary {args.arch} {args.partition} N={k[0]} eps={k[1]:>4} n={len(by[k])} "
              f"AUROC={st.mean(by[k]):.3f} (sd ddof0 {st.pstdev(by[k]):.3f})", flush=True)


if __name__ == "__main__":
    main()
