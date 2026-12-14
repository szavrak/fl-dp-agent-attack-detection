#!/usr/bin/env python3
"""A3: reference models for LiRA membership inference (Carlini et al., 2022), E2 training recipe.

Universe: all 4,402 RAS-Eval sessions (pooled cache, pinned). Membership unit = input group: sessions are merged
(union-find) when the detector cannot tell their inputs apart: identical MLP input (exact mean and max pool of node
features, see mlp_key) or equal sage_key (everything dense GraphSAGE can compute; covers identical graphs and node
reordering).
Split design: group membership must change neither training size nor class mix (otherwise training size
alone reveals the membership of large groups), and no group may be tied to a fixed partner (otherwise the partner's
content, e.g. its task, reveals membership). Groups are classed by exact label composition (n_benign, n_attack). Classes
with fewer than CLASS_MIN = 10 groups, and the odd group of every other class, are IN for every model and are not
evaluated (75 groups, 1,656 sessions, including all groups with both labels). Within each
remaining class a fresh random permutation per draw is cut into pairs and a coin decides which group of each pair is IN,
so a group's partner changes from draw to draw: over random draws, the membership correlation of two groups of a class
with K groups is -1/(K-1), at most 1/9 in magnitude here; the realised correlations of 32 draws scatter around it.
Every model trains on exactly the same number of sessions with the same class composition; every evaluated group is IN
for exactly M/2 models (models 2p and 2p+1 take the two halves of draw p, numpy default_rng(SPLIT_SEED + p)).
Training is dp_supervised.run_train_eval unchanged (model, Adam, Opacus DP-SGD with Poisson sampling, PRV accountant,
fixed epochs, own noise stream), seed MODEL_SEED + m, no validation set, the universe passed as the "test" set; its
scoring function is replaced by the logit margin z1 - z0 (probabilities saturate in float32). Each row stores the margins of
all sessions in cache order and fingerprints of the universe and of its training mask.
A result file holds exactly one configuration from one machine and one code version; resume skips only rows that match
all of these and the requested schedule, otherwise it stops.

usage (project root): python paper2/scripts/lira_train.py --arch mlp --eps 4 --models 64 --out paper2/results_R1_local/lira
"""
import argparse, collections, functools, hashlib, json, math, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dp_supervised as dps  # noqa: E402
import _pins  # noqa: E402
from _cache import cached_encode  # noqa: E402
from _resume import save_results  # noqa: E402

SPLIT_SEED, MODEL_SEED, CLASS_MIN = 20261204, 10_000, 10
SIGMA_FLOOR = 0.3   # far below any sigma that meets eps <= 8 on this schedule (0.69 at eps 4); also keeps the PRV
                    # replay away from tiny sigmas, where it runs out of memory
SOURCES = [Path(__file__).resolve(), Path(dps.__file__).resolve()] + [Path(__file__).resolve().parent / f for f in
           ("dense_sage.py", "_cache.py", "_pins.py")] + \
          [Path(__file__).resolve().parent.parent.parent / "scripts" / "graph_supervised.py"]


def _sha(*arrays):
    h = hashlib.sha1()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def sage_key(x, ei, rounds=2):
    """Invariant of everything a mean-aggregation GNN with `rounds` layers and mean/max readout can compute (dense
    GraphSAGE: 2 layers, in-neighbour mean with edge multiplicity, mean and max pooling): mean-based colour refinement,
    where a node's new colour = (its colour, proportions of its in-neighbours' colours), and the graph key = proportions
    of the final colours. Equal keys imply equal GraphSAGE outputs; graph identity and node reordering are special cases."""
    from fractions import Fraction
    n = x.shape[0]
    col = [hashlib.sha1(r.tobytes()).hexdigest() for r in x]
    nbrs = [[] for _ in range(n)]
    for s_, d in ei.T:                       # edge s -> d: d aggregates s
        nbrs[d].append(s_)
    for _ in range(rounds):
        new = []
        for i in range(n):
            cnt = collections.Counter(col[j] for j in nbrs[i])
            props = sorted((c, str(Fraction(k, len(nbrs[i])))) for c, k in cnt.items())
            new.append(hashlib.sha1(json.dumps([col[i], props]).encode()).hexdigest())
        col = new
    cnt = collections.Counter(col)
    return hashlib.sha1(json.dumps(sorted((c, str(Fraction(k, n))) for c, k in cnt.items())).encode()).hexdigest()


def mlp_key(x):
    """Exact MLP input: per-dimension mean as an exact rational (math.fsum of the float32 values is correctly rounded,
    and exact for these magnitudes, then divided by the node count as a Fraction) and the max; independent of the
    floating-point summation order."""
    from fractions import Fraction
    xs = x.astype(np.float64)
    n = xs.shape[0]
    means = [str(Fraction(math.fsum(col)) / n) for col in xs.T]
    return hashlib.sha1(json.dumps(means).encode() + x.max(0).tobytes()).hexdigest()


def content_groups(graphs):
    """Group index per session, numbered by first appearance. Sessions are merged (union-find) when a detector cannot
    tell their inputs apart: identical MLP input (mean and max pool of node features) or equal sage_key."""
    par = list(range(len(graphs)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    first = {}
    for i, g in enumerate(graphs):
        x, ei = g.x.numpy(), g.edge_index.numpy()
        for k in ("p" + mlp_key(x), "s" + sage_key(x, ei)):
            if k in first:
                par[find(i)] = find(first[k])
            else:
                first[k] = i
    roots = [find(i) for i in range(len(graphs))]
    num = {r: j for j, r in enumerate(dict.fromkeys(roots))}
    return np.array([num[r] for r in roots]), len(num)


def design(graphs):
    """gids, number of groups, composition class of each group, leftover (always-IN, not evaluated) mask."""
    gids, n = content_groups(graphs)
    y = np.array([int(g.y.item()) for g in graphs])
    comp = [(int(((gids == j) & (y == 0)).sum()), int(((gids == j) & (y == 1)).sum())) for j in range(n)]
    fixed = np.zeros(n, dtype=bool)
    by = collections.defaultdict(list)
    for j, c in enumerate(comp):
        by[c].append(j)
    for c in by:
        if len(by[c]) < CLASS_MIN:
            fixed[by[c]] = True              # small class: a group would be tied to few possible partners
        elif len(by[c]) % 2:
            fixed[by[c][-1]] = True          # deterministic leftover: the last group of the class in cache order
    return gids, n, comp, fixed


def in_groups(model_id, n, comp, fixed):
    """Boolean IN mask over groups for model m."""
    rng = np.random.default_rng(SPLIT_SEED + model_id // 2)
    half = np.zeros(n, dtype=bool)
    by = collections.defaultdict(list)
    for j in range(n):
        if not fixed[j]:
            by[comp[j]].append(j)
    for c in sorted(by):
        g = np.array(by[c])[rng.permutation(len(by[c]))]
        for a in range(0, len(g), 2):
            half[g[a] if rng.random() < 0.5 else g[a + 1]] = True
    return fixed | (half if model_id % 2 == 0 else ~half & ~fixed)


def universe_fingerprint(graphs, gids):
    return hashlib.sha1(json.dumps([[int(g.session_idx) for g in graphs], gids.tolist()]).encode()).hexdigest()


@torch.no_grad()
def margin_score(model, loader, device):
    """Replacement for dp_supervised._score: logit margin z1 - z0 instead of the class-1 probability."""
    model.eval()
    m, labels = [], []
    for batch in loader:
        batch = batch.to(device)
        out = model(batch)
        m.extend((out[:, 1] - out[:, 0]).cpu().numpy())
        labels.extend(batch.y.view(-1).cpu().numpy())
    return np.array(m, dtype=np.float64), np.array(labels)


def run_config(a):
    return {"arch": a.arch, "eps": str(a.eps), "models": a.models, "epochs": a.epochs, "batch_size": a.batch_size,
            "lr": a.lr, "hidden_dim": a.hidden_dim, "max_grad_norm": a.max_grad_norm, "delta": a.delta,
            "accountant": "prv", "split_seed": SPLIT_SEED, "model_seed": MODEL_SEED, "unit": "input_group",
            "split": "composition_matched_pairs", "class_min": CLASS_MIN, "score": "logit_margin",
            "run_format": "LiRA-R1v3"}


def expected_row(m, cfg, gids, n, comp, fixed):
    """What model m's row must record: its split and the Opacus schedule for its training size."""
    gm = in_groups(m, n, comp, fixed)
    n_tr = int(gm[gids].sum())
    L = int(np.ceil(n_tr / cfg["batch_size"]))
    spe = L if cfg["eps"] == "inf" else int(1 / (1 / L))
    return {"model_id": m, "split_fingerprint": _sha(gm), "n_train": n_tr, "steps_per_epoch": spe,
            "optimizer_steps": cfg["epochs"] * spe, "epochs_completed": cfg["epochs"], "seed": MODEL_SEED + m}


@functools.lru_cache(maxsize=None)
def calibrated_sigma(target_eps, n_train, batch_size, epochs, delta=1e-5):
    """The noise multiplier Opacus' make_private_with_epsilon chooses (PRV, sample rate 1 / original loader length)."""
    from opacus.accountants.utils import get_noise_multiplier
    return float(get_noise_multiplier(target_epsilon=target_eps, target_delta=delta,
                                      sample_rate=1 / int(np.ceil(n_train / batch_size)), epochs=epochs, accountant="prv"))


def replay_eps(sigma, n_train, steps, cfg):
    """Epsilon recomputed from the row's sigma, sampling rate and steps (PRV, as Opacus)."""
    from opacus.accountants import create_accountant
    acc = create_accountant("prv")
    acc.history = [(sigma, 1 / int(np.ceil(n_train / cfg["batch_size"])), steps)]
    return float(acc.get_epsilon(cfg["delta"]))


def row_ok(r, cfg, producer, exp, n_sessions):
    """A finished, consistent row: config, provenance, split, schedule and (finite eps) sigma/epsilon."""
    try:
        if r.get("config") != cfg or "error" in r:
            return False
        if any(r.get(k) != v for k, v in producer.items()):
            return False
        v = r.get("versions")
        if not (isinstance(v, dict) and isinstance(v.get("torch"), str) and v["torch"]
                and all(v.get(k) == pin for k, pin in _pins.PINS.items()) and r.get("source_digest")):
            return False
        if any(r.get(k) != val for k, val in exp.items()):
            return False
        mg = r.get("margins")
        if not (isinstance(mg, list) and len(mg) == n_sessions and all(isinstance(z, float) and math.isfinite(z) for z in mg)):
            return False
        sig, e = r.get("sigma"), r.get("achieved_epsilon")
        if cfg["eps"] == "inf":
            return sig is None and e is None
        if not (isinstance(sig, float) and math.isfinite(sig) and sig >= SIGMA_FLOOR
                and isinstance(e, float) and math.isfinite(e) and 0 < e <= float(cfg["eps"])):
            return False
        if sig != calibrated_sigma(float(cfg["eps"]), r["n_train"], cfg["batch_size"], cfg["epochs"], cfg["delta"]):
            return False                                # sigma of another budget, even if its own epsilon replays
        return abs(replay_eps(sig, r["n_train"], r["optimizer_steps"], cfg) - e) <= 1e-6
    except (KeyError, TypeError, ValueError):
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["mlp", "sage_dense"], required=True)
    p.add_argument("--eps", required=True, help="inf or a finite target epsilon (per model, record-level)")
    p.add_argument("--models", type=int, default=64)
    p.add_argument("--ids", default=None, help="optional subset a:b of model ids (sharding); default all")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--delta", type=float, default=1e-5)
    p.add_argument("--expect-torch", default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.models < 8 or a.models % 2:
        sys.exit("--models must be even and >= 8 (leave-pair-out attack)")
    eps = dps.parse_eps(a.eps)
    if eps == "clip":
        sys.exit("clip is not part of the LiRA grid")
    a.eps = "inf" if eps == float("inf") else eps
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.expect_torch is not None and dps.VERSIONS["torch"] != a.expect_torch:
        sys.exit(f"torch {dps.VERSIONS['torch']} but --expect-torch {a.expect_torch}")
    if any(dps.VERSIONS[k] != v for k, v in _pins.PINS.items()):
        sys.exit(f"library versions {dps.VERSIONS} violate the pins {_pins.PINS}")
    _pins.check_inputs("data/raw/ras_eval", "content", True)
    graphs, _, _ = cached_encode("data/raw/ras_eval", "content", True)
    gids, n, comp, fixed = design(graphs)
    labels = [int(g.y.item()) for g in graphs]
    n_tr = {int(in_groups(m, n, comp, fixed)[gids].sum()) for m in range(a.models)}
    L = int(np.ceil(n_tr.pop() / a.batch_size)) if len(n_tr) == 1 else sys.exit("training sizes differ between models")
    if a.eps != "inf" and int(1 / (1 / L)) != L:
        sys.exit(f"batch size {a.batch_size}: Opacus would draw {int(1 / (1 / L))} batches per epoch but calibrate for {L}")
    lo, hi = (0, a.models) if a.ids is None else map(int, a.ids.split(":"))
    if not 0 <= lo < hi <= a.models:
        sys.exit(f"--ids {a.ids} outside 0:{a.models}")

    out = Path(a.out) / f"lira_{a.arch}_eps{a.eps}.json"
    cfg = run_config(a)
    producer = {"device": device.type, "versions": dps.VERSIONS, "source_digest": _pins.source_digest(SOURCES),
                "universe_fingerprint": universe_fingerprint(graphs, gids)}
    _pins.acquire_lock(out)
    rows = _pins.read_results(out)
    ids = [r.get("model_id") for r in rows]
    bad = [i for i, r in zip(ids, rows) if not (isinstance(i, int) and 0 <= i < a.models
                                                 and row_ok(r, cfg, producer, expected_row(i, cfg, gids, n, comp, fixed), len(graphs)))]
    if bad or len(set(ids)) != len(ids):
        sys.exit(f"{out} holds rows from another configuration, machine, code version, split or schedule, or duplicate "
                 f"model ids (e.g. model {bad[0] if bad else ids}); use a fresh output file")
    done = set(ids)
    targs = SimpleNamespace(arch=a.arch, mode="content", raw_dir="data/raw/ras_eval", pooled=True, epochs=a.epochs,
                            batch_size=a.batch_size, lr=a.lr, hidden_dim=a.hidden_dim, max_grad_norm=a.max_grad_norm,
                            delta=a.delta, folds=0, val_frac=0.0, accountant="prv", noise_seed_offset=0)
    dps._score = margin_score   # run_train_eval looks up _score at call time
    print(f"[LiRA] {a.arch} eps={a.eps} models {lo}:{hi} of {a.models}; {n} groups, {int((~fixed).sum())} evaluated, "
          f"device={device}", flush=True)
    for m in range(lo, hi):
        if m in done:
            continue
        gmask = in_groups(m, n, comp, fixed)
        mask = gmask[gids]
        train = [g for g, i in zip(graphs, mask) if i]
        t0 = time.time()
        r = dps.run_train_eval(targs, eps, MODEL_SEED + m, 0, train, [], graphs, device)
        margins = np.array(r["test_scores"])
        if r["test_labels"] != labels or len(margins) != len(graphs) or not np.all(np.isfinite(margins)):
            sys.exit(f"model {m}: scores not aligned with the universe or not finite")
        row = {"model_id": m, "pair": m // 2, "side": m % 2, "seed": MODEL_SEED + m,
               "n_train": int(mask.sum()), "split_fingerprint": _sha(gmask), "sigma": r["noise_multiplier_sigma"],
               "achieved_epsilon": r["achieved_epsilon"], "optimizer_steps": r["optimizer_steps"],
               "epochs_completed": r["epochs_completed"], "steps_per_epoch": r["steps_per_epoch"],
               "out_auroc": float(roc_auc_score(np.array(labels)[~mask], margins[~mask])),
               "margins": [float(x) for x in margins], "config": cfg, **producer,
               "wallclock_s": round(time.time() - t0, 1)}
        if not row_ok(row, cfg, producer, expected_row(m, cfg, gids, n, comp, fixed), len(graphs)):
            sys.exit(f"model {m}: finished row fails its own checks (schedule or epsilon)")
        rows.append(row)
        save_results(out, a, rows)
        print(f"[LiRA] model {m}: n_train {row['n_train']} sigma {row['sigma']} eps {row['achieved_epsilon']} "
              f"OUT-AUROC {row['out_auroc']:.3f} ({row['wallclock_s']}s)", flush=True)
    print(f"[LiRA] {out}: {len(rows)} of {a.models} models present", flush=True)


if __name__ == "__main__":
    main()
