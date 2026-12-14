#!/usr/bin/env python3
"""E1c (v2): gradient inversion by a curious aggregator.

Threat model and observations (one outer fold f, seeds s)
  Targets are sessions of ONE host: host 0 of the N=4 task partition (federated_split), i.e. what a
  host would send. The model checkpoints the aggregator knows are random init, after 1 epoch and after
  50 epochs of plain (non-private) centralized Adam training: stand-ins for global models at different
  stages. Per trial, B host sessions are drawn and per-session gradients are computed ONCE (train mode,
  dropout on, the host's real computation). From these same realised gradients:
    grad       mean of the per-session gradients (a plain minibatch gradient)
    clip       each session clipped to C, summed, divided by B (DP-SGD without noise)
    sigma=x    clip + Gaussian noise x*C on the sum, divided by B (one DP-SGD step release)
  sigma values are those of the E2 reference schedule (PRV, q=0.02, 2,500 steps, delta 1e-5) for
  eps 8 / 4 / 1. The single released step does not itself carry that eps (different sampling); results
  are labelled by sigma, with eps only as a reference.
    grad_eval  minibatch gradient with dropout OFF: positive control for IG (matched forward pass)
    fedavg     one host's parameter delta after one local epoch of fresh Adam (lr 1e-3, batch 64,
               dropout on) from the checkpoint. This is plain FedAvg WITHOUT secure aggregation; the
               analytic row ratio on an Adam delta is a heuristic, not an exact inversion.

Attacks
  analytic  first linear layer with bias (Geiping et al. 2020, Prop. 3.1; Phong et al. 2018):
            row i of dL/dW1 / dL/db1[i] = input for B=1; signed mixtures for B>1. Up to 128 candidates.
  idlg      label = argmin of the last-layer bias gradient (Zhao et al. 2020), B=1.
  ig        known-label adaptation of Inverting Gradients (Geiping et al. 2020): unregularised
            gradient-cosine matching, Adam, B candidates, initialised from the training-pool
            per-dimension mean/std (assumption: attacker has comparable traffic statistics).

Metrics per target session x_b (pooled MLP input, 1,536-d)
  best_cos       max over candidates of cos(candidate, x_b)  (oracle max; a candidate may serve several targets)
  exact_id       some candidate's nearest neighbour in the training pool has the same content as x_b
  distinct_frac  distinct candidates used as best matches / B
Gradient-free controls, matched in candidate count K, for every observation:
  ctrl_best_cos  best_cos of K random pool sessions whose content differs from every target
  ctrl_exact_id  exact_id of K random pool sessions (duplicates of a target may be drawn by chance)
  baseline_cos   cos(pool mean, x_b)
GraphSAGE (dense): analytic attack on conv1.lin_l at B=1, scored against each node's incoming-neighbour
mean; single-node and multi-node sessions reported separately, with a K-matched control from other sessions.
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from graph_supervised import MLPClassifier  # noqa: E402
from dense_sage import DenseSAGEClassifier  # noqa: E402
from _cache import cached_encode  # noqa: E402
import _pins  # noqa: E402
from _splits import centralized_split, federated_split  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402
from torch_geometric.nn import global_max_pool, global_mean_pool  # noqa: E402
from torch_geometric.utils import to_dense_adj, to_dense_batch  # noqa: E402

REF_EPS = [8.0, 4.0, 1.0]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", default="data/raw/ras_eval")
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 123])
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 64])
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--ig-trials", type=int, default=5)
    p.add_argument("--ig-steps", type=int, default=1000)
    p.add_argument("--ig-lr", type=float, default=0.01)
    p.add_argument("--ig-sigma-ref-eps", type=float, default=4.0, help="IG also runs on this noise level")
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--out", default="paper2/results_R1/e1c_R1_gradient_inversion.json")
    return p.parse_args()


def pooled(batch):
    return torch.cat([global_mean_pool(batch.x, batch.batch), global_max_pool(batch.x, batch.batch)], 1)


def one(g, device):
    return next(iter(DataLoader([g], batch_size=1))).to(device)


def mlp_head(model, z):
    h = F.elu(model.lin1(z))
    h = F.elu(model.lin2(h))
    return model.lin3(h)


def train_plain(model, graphs, epochs, seed, device):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(graphs, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(seed))
    for _ in range(epochs):
        model.train()
        for b in loader:
            b = b.to(device)
            opt.zero_grad()
            F.cross_entropy(model(b), b.y.view(-1)).backward()
            opt.step()
    return model


def grads_of(model, batch, train_mode):
    model.train(train_mode)
    model.zero_grad()
    F.cross_entropy(model(batch), batch.y.view(-1)).backward()
    return {n: p.grad.detach().clone() for n, p in model.named_parameters()}


def observations(model, sessions, sigmas, clip, noise_gen, device):
    """All releases from ONE set of realised per-session gradients."""
    per = [grads_of(model, one(g, device), True) for g in sessions]
    B = len(per)
    mean = {k: sum(p[k] for p in per) / B for k in per[0]}
    clipped = []
    for p in per:
        norm = math.sqrt(sum(float((v ** 2).sum()) for v in p.values()))
        f = min(1.0, clip / (norm + 1e-12))
        clipped.append({k: v * f for k, v in p.items()})
    csum = {k: sum(c[k] for c in clipped) for k in per[0]}
    obs = {"grad": mean, "clip": {k: v / B for k, v in csum.items()}}
    for e, s in sigmas.items():
        obs[f"sigma={s:.4f}"] = {k: (v + torch.randn(v.shape, generator=noise_gen, device=v.device) * s * clip) / B
                                 for k, v in csum.items()}
    batch = next(iter(DataLoader(sessions, batch_size=B))).to(device)
    obs["grad_eval"] = grads_of(model, batch, False)
    return obs, batch


def analytic_rows(gW, gb):
    m = gb.abs().max()
    if not torch.isfinite(m) or m == 0:
        return gW[:0]
    keep = gb.abs() > 1e-9 * m
    return gW[keep] / gb[keep].unsqueeze(1)


def same_content(a, b):
    return torch.isclose(a, b, atol=1e-6, rtol=0).all(-1)


def exact_hits(cands, x_true, pool):
    """Nearest-neighbour rule shared by attack and control: map each candidate to its nearest pool
    session (cosine); a target counts as identified if some mapped session has identical content."""
    hits = pool[(F.normalize(cands, dim=1) @ F.normalize(pool, dim=1).T).argmax(1)]
    return [int(same_content(hits, x.unsqueeze(0)).any()) for x in x_true]


def label_matched(idx_pool, pool_y, y_true, K, gen):
    """K draws from idx_pool whose labels follow the targets' labels (labels known to the attacker)."""
    out = []
    ys = [y_true.tolist()[int(j)] for j in torch.randperm(len(y_true), generator=gen)]
    for i in range(K):
        y = ys[i % len(ys)]          # exact label counts when K == B; proportional (cycled) otherwise
        cand = idx_pool[pool_y[idx_pool] == y]
        if len(cand) == 0:
            cand = idx_pool
        out.append(cand[int(torch.randint(len(cand), (1,), generator=gen))])
    return torch.stack(out)


def score(cands, x_true, y_true, pool, pool_y, pool_mean, ctrl_gen):
    """Metrics for candidates plus K-matched, label-matched gradient-free controls."""
    K = len(cands)
    eligible = [int(same_content(pool, x.unsqueeze(0)).any()) for x in x_true]  # target content exists in pool
    if K == 0 or not torch.isfinite(cands).all():
        return {"failed": True, "K": K, "eligible": eligible}
    poolN = F.normalize(pool, dim=1)
    xt = F.normalize(x_true, dim=1)
    cN = F.normalize(cands, dim=1)
    best, arg = (xt @ cN.T).max(1)
    exact = exact_hits(cands, x_true, pool)
    # cosine control: K label-matched pool sessions whose content differs from every target
    is_target = torch.zeros(len(pool), dtype=torch.bool, device=pool.device)
    for x in x_true:
        is_target |= same_content(pool, x.unsqueeze(0))
    allidx = torch.arange(len(pool), device=pool.device)
    pick = label_matched(allidx[~is_target], pool_y, y_true, K, ctrl_gen)
    ctrl_best = (xt @ poolN[pick].T).max(1).values
    # identification control: K label-matched pool sessions (duplicates of a target may occur by chance)
    pick_any = label_matched(allidx, pool_y, y_true, K, ctrl_gen)
    ctrl_exact = exact_hits(pool[pick_any], x_true, pool)
    return {"failed": False, "K": K, "best_cos": best.tolist(), "exact_id": exact, "eligible": eligible,
            "distinct_frac": len(set(arg.tolist())) / len(x_true),
            "ctrl_best_cos": ctrl_best.tolist(), "ctrl_exact_id": ctrl_exact,
            "baseline_cos": F.cosine_similarity(pool_mean.unsqueeze(0), x_true, dim=1).tolist()}


def ig_loss(model, z, labels, target, params):
    gd = torch.autograd.grad(F.cross_entropy(mlp_head(model, z), labels), params)
    return float(1 - F.cosine_similarity(torch.cat([x.flatten() for x in gd]), target, dim=0))


def ig_attack(model, obs, labels, mu, sd, steps, lr, seed, device):
    """Known-label IG adaptation: maximise cos(grad(dummy), observed). Dummy forward has no dropout."""
    g = torch.Generator(device=device).manual_seed(seed)
    z = (mu + sd * torch.randn(len(labels), mu.shape[0], generator=g, device=device)).requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr)
    model.eval()
    params = [p for _, p in model.named_parameters()]
    target = torch.cat([obs[n].flatten() for n, _ in model.named_parameters()])
    z0 = z.detach().clone()
    hist = []
    for i in range(steps):
        opt.zero_grad()
        gd = torch.autograd.grad(F.cross_entropy(mlp_head(model, z), labels), params, create_graph=True)
        loss = 1 - F.cosine_similarity(torch.cat([x.flatten() for x in gd]), target, dim=0)
        loss.backward()
        opt.step()
        if i == 0:
            hist.append(float(loss))
    hist.append(ig_loss(model, z.detach().requires_grad_(True), labels, target, params))  # at the returned z
    return z.detach(), z0, hist


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _pins.check_inputs(args.raw_dir, "content", True)   # the pinned cache (built by _cache.py) and frozen folds
    graphs, _, in_dim = cached_encode(args.raw_dir, "content", True)
    task_ids = np.array([g.task_id for g in graphs])
    from opacus.accountants.utils import get_noise_multiplier
    sigmas = {e: get_noise_multiplier(target_epsilon=e, target_delta=1e-5, sample_rate=0.02, steps=2500,
                                      accountant="prv") for e in REF_EPS}
    print("[E1c] sigma for reference eps:", {k: round(v, 4) for k, v in sigmas.items()}, flush=True)
    ig_sigma_key = f"sigma={sigmas[args.ig_sigma_ref_eps]:.4f}"

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, meta = [], {"args": vars(args), "sigmas_by_ref_eps": sigmas, "device": str(device),
                      "torch": torch.__version__}
    t0 = time.time()

    def save():
        json.dump({**meta, "rows": rows}, open(str(out) + ".tmp", "w"))
        Path(str(out) + ".tmp").replace(out)

    for seed in args.seeds:
        _, tr, _, _ = [s for s in centralized_split(task_ids, n_folds=5, val_frac=0.1, seed=seed) if s[0] == args.fold][0]
        train = [graphs[i] for i in tr]
        pool_batch = next(iter(DataLoader(train, batch_size=len(train)))).to(device)
        X_pool, y_pool = pooled(pool_batch), pool_batch.y.view(-1)
        x_mean, x_sd = X_pool.mean(0), X_pool.std(0)
        host_idx = [s for s in federated_split(task_ids, 5, 4, 0.1, seed) if s[0] == args.fold][0][1][0][0]
        host = [graphs[i] for i in host_idx]
        majority = max(np.mean([g.y.item() for g in host]), 1 - np.mean([g.y.item() for g in host]))
        meta.setdefault("host_info", {})[seed] = {"n_host_sessions": len(host), "majority_label_rate": majority}

        torch.manual_seed(seed)
        init = MLPClassifier(in_dim, args.hidden_dim).to(device)
        states = {"random": copy.deepcopy(init),
                  "epoch1": train_plain(copy.deepcopy(init), train, 1, seed, device),
                  "trained": train_plain(copy.deepcopy(init), train, 50, seed, device)}
        for si, (sname, model) in enumerate(states.items()):
            for B in args.batch_sizes:
                # same targets, dropout masks, noise and IG starts for every model state (paired comparison)
                rng = np.random.default_rng([seed, B])
                noise_gen = torch.Generator(device=device).manual_seed(seed * 7919 + B)
                ctrl_gen = torch.Generator().manual_seed(seed * 104729 + si * 13 + B)
                for t in range(args.trials):
                    idx = rng.choice(len(host), size=B, replace=False)
                    sess = [host[i] for i in idx]
                    torch.manual_seed(seed * 1_000_003 + B * 101 + t)  # dropout masks of this trial
                    obs, batch = observations(model, sess, sigmas, args.clip, noise_gen, device)
                    x_true = pooled(batch)
                    for oname, g in obs.items():
                        base = {"seed": seed, "state": sname, "obs": oname, "B": B, "trial": t, "arch": "mlp"}
                        if oname != "grad_eval":
                            r = {**base, "attack": "analytic",
                                 **score(analytic_rows(g["lin1.weight"], g["lin1.bias"]), x_true, batch.y, X_pool, y_pool, x_mean, ctrl_gen)}
                            if B == 1:
                                r["idlg_label_correct"] = int(g["lin3.bias"].argmin().item() == batch.y.item())
                            rows.append(r)
                        if t < args.ig_trials and oname in ("grad", "grad_eval", ig_sigma_key):
                            z, z0, hist = ig_attack(model, g, batch.y.view(-1), x_mean, x_sd, args.ig_steps,
                                                    args.ig_lr, seed * 100_003 + B * 31 + t, device)
                            r = {**base, "attack": "ig", "ig_loss_first_final": hist,
                                 **score(z, x_true, batch.y, X_pool, y_pool, x_mean, ctrl_gen)}
                            r["init_best_cos"] = score(z0, x_true, batch.y, X_pool, y_pool, x_mean, ctrl_gen).get("best_cos")
                            if oname == "grad_eval":   # objective value at the true input (matched forward pass)
                                tgt = torch.cat([g[n].flatten() for n, _ in model.named_parameters()])
                                r["ig_loss_at_true_input"] = ig_loss(model, x_true.clone().requires_grad_(True),
                                                                     batch.y.view(-1), tgt, [p for p in model.parameters()])
                            rows.append(r)
                print(f"[E1c] seed={seed} state={sname} B={B} done ({time.time() - t0:.0f}s)", flush=True)

            # plain FedAvg host delta (no secure aggregation), heuristic row ratio
            local = train_plain(copy.deepcopy(model), host, 1, seed + 1, device)
            delta = {n: (pl.detach() - p0.detach()) for (n, pl), (_, p0) in
                     zip(local.named_parameters(), model.named_parameters())}
            hb = next(iter(DataLoader(host, batch_size=len(host)))).to(device)
            rows.append({"seed": seed, "state": sname, "obs": "fedavg_host_delta", "B": len(host), "arch": "mlp",
                         "attack": "analytic_heuristic",
                         **score(analytic_rows(delta["lin1.weight"], delta["lin1.bias"]), pooled(hb), hb.y, X_pool, y_pool, x_mean,
                                 torch.Generator().manual_seed(seed + si))})
            save()

        # GraphSAGE (dense) conv1.lin_l analytic attack, B = 1
        torch.manual_seed(seed)
        sinit = DenseSAGEClassifier(in_dim, args.hidden_dim).to(device)
        sstates = {"random": copy.deepcopy(sinit),
                   "epoch1": train_plain(copy.deepcopy(sinit), train, 1, seed, device),
                   "trained": train_plain(copy.deepcopy(sinit), train, 50, seed, device)}

        def neigh_means(b):
            x, _ = to_dense_batch(b.x, b.batch)
            adj = to_dense_adj(b.edge_index[[1, 0]], b.batch, max_num_nodes=x.size(1))
            return (torch.bmm(adj, x) / adj.sum(-1, keepdim=True).clamp(min=1))[0]

        # node-level neighbour means of every pool session, for the K-matched control
        pool_nodes = torch.cat([neigh_means(one(gj, device)) for gj in train])
        for si, (sname, model) in enumerate(sstates.items()):
            rng = np.random.default_rng([seed, 99])                      # same target sessions for every state
            crng = torch.Generator().manual_seed(seed * 31337 + si)      # control draws, independent of targets
            for t in range(args.trials):
                g1 = host[int(rng.integers(len(host)))]
                b = one(g1, device)
                torch.manual_seed(seed * 1_000_003 + 77 * t)
                g = grads_of(model, b, True)
                recs = analytic_rows(g["conv1.lin_l.weight"], g["conv1.lin_l.bias"])
                agg = neigh_means(b)
                r = {"seed": seed, "state": sname, "obs": "grad", "B": 1, "trial": t, "arch": "sage_dense",
                     "attack": "analytic", "n_nodes": int(b.num_nodes), "K": len(recs)}
                if len(recs) == 0 or not torch.isfinite(recs).all():
                    r["failed"] = True
                else:
                    r["failed"] = False
                    # control: exactly K node vectors from sessions whose content differs from the target
                    # exclude only node vectors identical to a target node vector (not whole sessions)
                    other = torch.ones(len(pool_nodes), dtype=torch.bool, device=pool_nodes.device)
                    for a in agg:
                        other &= ~same_content(pool_nodes, a.unsqueeze(0))
                    cand = torch.nonzero(other).flatten()
                    ctrl = pool_nodes[cand[torch.randint(len(cand), (len(recs),), generator=crng).to(cand.device)]]
                    for name, C in (("", recs), ("ctrl_", ctrl)):
                        r[name + "best_cos_per_node"] = (F.normalize(agg, dim=1) @ F.normalize(C, dim=1).T).max(1).values.tolist()
                        A64, C64 = agg.double(), C.double()      # float64: float32 cdist misjudges exact matches
                        relerr = torch.cdist(A64, C64).min(1).values / A64.norm(dim=1).clamp(min=1e-12)
                        r[name + "min_rel_err_per_node"] = relerr.tolist()   # < 1e-3 = vector recovered
                rows.append(r)
            print(f"[E1c] seed={seed} sage state={sname} done ({time.time() - t0:.0f}s)", flush=True)
        save()
    print(f"[E1c] wrote {out} ({len(rows)} rows, {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
