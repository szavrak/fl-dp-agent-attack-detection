#!/usr/bin/env python3
"""E4 — Federated training of the content-aware attack detector with DP-SGD per host.

Same FedAvg structure as the no-DP FedAvg baseline, but each host
trains locally with Opacus DP-SGD. The privacy budget per host covers
`rounds * local_epochs` total local SGD passes.

Privacy semantics:
  - Each host has its OWN (epsilon, delta) guarantee on ITS OWN data.
  - ONE PrivacyEngine per host lives across all FL rounds, so Opacus's
    RDP accountant composes correctly. `pe.get_epsilon(delta)` queried
    once after the final round returns the cumulative ε spent over the
    full run, which we record as `per_host_cumulative_epsilon`.
  - The aggregator sees only the noised parameter average (simulated
    secure aggregation). It never sees per-host gradients.
  - The released global model carries each host's per-record DP
    guarantee under FedAvg + post-processing.

Pair with E3 (no DP) and E2 (centralized
DP) for the privacy-utility curve. Same outer GroupKFold(5) on tasks as
E2/E3 by construction.

Resumable: results stream incrementally to the output JSON; on restart
the script skips configs already complete. Run from project root.

Usage:
    python paper2/scripts/fl_dp_train.py \
        --arch mlp --mode content --pooled \
        --n-hosts 8 --rounds 50 --local-epochs 1 \
        --target-epsilons 4 --delta 1e-5 \
        --seeds 42
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, recall_score, roc_auc_score

# base detector code read-only imports
PAPER1_SCRIPTS = Path(__file__).resolve().parent.parent.parent / "scripts"
sys.path.insert(0, str(PAPER1_SCRIPTS))
from graph_supervised import GNNClassifier, MLPClassifier  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402

# Shared splits + cache
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _splits import federated_split  # noqa: E402
from _cache import cached_encode  # noqa: E402
from _resume import done_keys, load_existing, save_results  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["mlp", "sage", "gat", "gcn"], default="mlp")
    p.add_argument("--mode", choices=["content", "metadata", "both"], default="content")
    p.add_argument("--raw-dir", default="data/raw/ras_eval")
    p.add_argument("--n-hosts", type=int, nargs="+", default=[8])
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 123])
    p.add_argument("--pooled", action="store_true")
    # DP knobs (E4-specific)
    p.add_argument("--target-epsilons", type=str, nargs="+",
                   default=["0.5", "1", "2", "4", "8", "inf"],
                   help="Per-host privacy budgets to sweep. 'inf' falls back to E3 (no DP).")
    p.add_argument("--delta", type=float, default=1e-5)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--out", default="paper2/results")
    return p.parse_args()


def parse_eps(s):
    return float("inf") if s.lower() in ("inf", "infty", "∞") else float(s)


def set_all_seeds(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(arch, in_dim, hidden_dim):
    if arch == "mlp":
        return MLPClassifier(in_dim, hidden_dim)
    return GNNClassifier(in_dim, hidden_dim, arch=arch)


def get_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def load_state(model, state, device):
    model.load_state_dict({k: v.to(device) for k, v in state.items()})


def weighted_average(states, weights):
    weights = np.asarray(weights, dtype=np.float64)
    if weights.sum() == 0:
        raise ValueError("All host weights are zero — cannot aggregate.")
    weights = weights / weights.sum()
    avg = {}
    for key in states[0].keys():
        stacked = torch.stack([s[key].float() for s in states])
        w = torch.tensor(weights, dtype=stacked.dtype).view(-1, *([1] * (stacked.dim() - 1)))
        avg[key] = (stacked * w).sum(dim=0).to(states[0][key].dtype)
    return avg


# ---------------------------------------------------------------------------
# Per-host DP setup (one-time) + per-round local training step
# ---------------------------------------------------------------------------

def setup_host_dp(model, loader, args, target_eps, total_local_epochs):
    """Wrap one host's (model, optimizer, loader) with Opacus once per FL run.

    A SINGLE PrivacyEngine per host lives across all FL rounds, so the RDP
    accountant composes correctly and `pe.get_epsilon(delta)` returns the
    cumulative ε spent across rounds (not per-round).

    Returns: (wrapped_model, optimizer, train_loader, pe). For target_eps=inf
    `pe` is None and the loader is the original (no Poisson sampling).
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    if target_eps == float("inf"):
        return model, optimizer, loader, None

    try:
        from opacus import PrivacyEngine
    except ImportError as e:
        raise ImportError("Opacus is required for finite-epsilon FL. `pip install opacus`.") from e

    if args.arch != "mlp":
        # Opacus + PyG message-passing is unsupported (variable-node per-sample
        # gradients cannot be stacked, no GradSample hooks for SAGE/GAT/GCN conv
        # layers). Fail fast rather than emit hundreds of identical errors.
        raise NotImplementedError(
            f"DP-SGD on PyG GNN '{args.arch}' is not supported by current Opacus. "
            "Use --arch mlp for finite epsilon, or pass --target-epsilons inf to "
            "fall back to the non-private FL baseline. See the repository README."
        )

    pe = PrivacyEngine()
    wrapped_model, optimizer, dp_loader = pe.make_private_with_epsilon(
        module=model,
        optimizer=optimizer,
        data_loader=loader,
        epochs=total_local_epochs,
        target_epsilon=target_eps,
        target_delta=args.delta,
        max_grad_norm=args.max_grad_norm,
    )
    return wrapped_model, optimizer, dp_loader, pe


def local_train_step(wrapped_model, optimizer, train_loader, args, device):
    """Run `args.local_epochs` epochs of (DP-)SGD for one FL round.

    Mutates the wrapped model and optimizer state in place. The Opacus
    accountant (if any) is advanced as a side effect of optimizer.step().
    """
    wrapped_model.train()
    for _ in range(args.local_epochs):
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = wrapped_model(batch)
            loss = F.cross_entropy(out, batch.y.view(-1))
            loss.backward()
            optimizer.step()


def inner_module(wrapped_model):
    """Unwrap GradSampleModule if present, otherwise return the model."""
    return getattr(wrapped_model, "_module", wrapped_model)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    probs, labels = [], []
    for batch in loader:
        batch = batch.to(device)
        out = model(batch)
        p = F.softmax(out, dim=1)[:, 1]
        probs.extend(p.cpu().numpy())
        labels.extend(batch.y.view(-1).cpu().numpy())
    probs = np.asarray(probs)
    labels = np.asarray(labels)
    preds = (probs > 0.5).astype(int)
    return {
        "auroc": float(roc_auc_score(labels, probs)) if len(set(labels)) > 1 else float("nan"),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
    }


# ---------------------------------------------------------------------------
# Per-(target_eps, n_hosts, seed, fold) FL+DP run
# ---------------------------------------------------------------------------

def run_fl_dp(args, target_eps, n_hosts, seed, fold_idx, host_partitions,
              test_graphs, graphs, in_dim, device):
    set_all_seeds(seed)

    host_loaders = []
    host_weights = []
    for ht_idx in host_partitions:
        if len(ht_idx) == 0:
            host_loaders.append(None)
            host_weights.append(0)
            continue
        ht_graphs = [graphs[i] for i in ht_idx]
        host_loaders.append(DataLoader(ht_graphs, batch_size=args.batch_size, shuffle=True))
        host_weights.append(len(ht_graphs))

    test_loader = DataLoader(test_graphs, batch_size=args.batch_size, shuffle=False)

    global_model = build_model(args.arch, in_dim, args.hidden_dim).to(device)
    initial_state = get_state(global_model)
    total_local_epochs = args.rounds * args.local_epochs

    # One-time per-host Opacus setup. Each host's underlying module is
    # initialised from the SAME global state so all hosts agree at round 0.
    host_dp = []  # list of (wrapped_model, optimizer, dp_loader, pe) or None
    for h, loader in enumerate(host_loaders):
        if loader is None or host_weights[h] == 0:
            host_dp.append(None)
            continue
        base = build_model(args.arch, in_dim, args.hidden_dim).to(device)
        load_state(base, initial_state, device)
        host_dp.append(setup_host_dp(base, loader, args, target_eps, total_local_epochs))

    for _round_idx in range(args.rounds):
        global_state = get_state(global_model)
        new_states = []
        active_weights = []
        for h, hst in enumerate(host_dp):
            if hst is None:
                continue
            wrapped_model, optimizer, train_loader, _pe = hst
            # Reset host's parameters to the latest global state. Opacus's
            # accountant + optimizer state (Adam moments, RDP steps so far)
            # persist across rounds — that is the point of this design.
            load_state(inner_module(wrapped_model), global_state, device)
            local_train_step(wrapped_model, optimizer, train_loader, args, device)
            new_states.append(get_state(inner_module(wrapped_model)))
            active_weights.append(host_weights[h])

        avg_state = weighted_average(new_states, active_weights)
        load_state(global_model, avg_state, device)

    # Cumulative ε per host: queried ONCE at the end, after all rounds.
    per_host_sigmas = []
    per_host_cum_eps = []
    for hst in host_dp:
        if hst is None:
            continue
        _, optimizer, _, pe = hst
        per_host_sigmas.append(
            float(getattr(optimizer, "noise_multiplier", float("nan"))) if pe is not None else None
        )
        if pe is not None:
            try:
                per_host_cum_eps.append(float(pe.get_epsilon(args.delta)))
            except Exception:
                per_host_cum_eps.append(None)
        else:
            per_host_cum_eps.append(None)

    test_metrics = evaluate(global_model, test_loader, device)

    result = {
        "target_epsilon": "inf" if target_eps == float("inf") else target_eps,
        "n_hosts": n_hosts,
        "seed": seed,
        "fold": fold_idx,
        "rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "delta": args.delta,
        "host_sizes": host_weights,
        "n_active_hosts": sum(1 for w in host_weights if w > 0),
        "n_test": len(test_graphs),
        **test_metrics,
        "per_host_sigmas": per_host_sigmas,
        "per_host_cumulative_epsilon": per_host_cum_eps,
    }

    # Free per-host DP state before returning. Without this, every host's
    # GradSampleModule + Adam moments + Opacus accountant tensors stay pinned on
    # GPU and accumulate across configs, OOM'ing on the second or third (eps, N,
    # seed, fold) on a 14 GiB T4 with N up to 16.
    del host_dp, host_loaders, host_weights, global_model, test_loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[E4] device={device} arch={args.arch} mode={args.mode} pooled={args.pooled}")

    print("[E4] loading + encoding RAS-Eval sessions (with cache)...")
    graphs, _tool_vocab, in_dim = cached_encode(args.raw_dir, args.mode, args.pooled)
    task_ids = np.array([g.task_id for g in graphs])

    epsilons = [parse_eps(s) for s in args.target_epsilons]
    out_file = out_dir / f"e4_fl_dp_{args.arch}_{args.mode}.json"

    # Resume: load any prior results and skip configs already complete.
    all_results = load_existing(out_file)
    done = done_keys(all_results, ("target_epsilon", "n_hosts", "seed", "fold"))
    if done:
        print(f"[E4] resume: {len(done)} configs already complete in {out_file}; skipping them")

    for target_eps in epsilons:
        for n_hosts in args.n_hosts:
            for seed in args.seeds:
                for fold_idx, per_host, te_idx in federated_split(
                    task_ids, n_folds=args.folds, n_hosts=n_hosts,
                    val_frac=args.val_frac, seed=seed,
                ):
                    eps_disp = "inf" if target_eps == float("inf") else f"{target_eps}"
                    eps_key = "inf" if target_eps == float("inf") else target_eps
                    key = (eps_key, n_hosts, seed, fold_idx)
                    if key in done:
                        continue

                    t0 = time.time()
                    host_partitions = [ht for ht, _ in per_host]
                    test_graphs = [graphs[i] for i in te_idx]
                    try:
                        result = run_fl_dp(
                            args, target_eps, n_hosts, seed, fold_idx,
                            host_partitions, test_graphs, graphs, in_dim, device,
                        )
                        result["wallclock_s"] = round(time.time() - t0, 1)
                        print(
                            f"[E4] eps={eps_disp:>4s} N={n_hosts} seed={seed} "
                            f"fold={fold_idx} AUROC={result['auroc']:.3f} "
                            f"active={result['n_active_hosts']}/{n_hosts} "
                            f"({result['wallclock_s']}s)"
                        )
                        all_results.append(result)
                    except Exception as e:
                        print(f"[E4] FAIL eps={eps_disp} N={n_hosts} seed={seed} fold={fold_idx}: {e}")
                        all_results.append({
                            "target_epsilon": eps_key,
                            "n_hosts": n_hosts, "seed": seed, "fold": fold_idx,
                            "error": str(e),
                        })
                        # Recover GPU memory after an OOM so the next config has a
                        # clean slate; otherwise one OOM cascades through every
                        # remaining config in the sweep.
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    # Incremental flush so a Colab kill loses at most one config.
                    save_results(out_file, args, all_results)

    save_results(out_file, args, all_results)
    print(f"[E4] wrote {out_file}")


if __name__ == "__main__":
    main()
