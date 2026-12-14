#!/usr/bin/env python3
"""Statistical significance test for membership inference (E1a supplement).

Runs a permutation test on the MI AUROC to determine if the observed value
(~0.528) is significantly different from 0.5 (random guessing).

Protocol:
  1. Re-run the MI attack pipeline to get the observed
     MI AUROC and the raw attack predictions.
  2. Permute membership labels N_PERM times against the FIXED fitted attack scores and recompute MI AUROC each time.
  3. Two-sided p-value on |AUROC - 0.5|: "p_value_two_sided" = b / N_PERM and
     "p_value_two_sided_mc" = (b + 1) / (N_PERM + 1) (Monte Carlo test including the observed assignment; use this one),
     b = number of permuted |AUROC - 0.5| >= observed (1e-12 tolerance for the corrected value). The null is
     exchangeability of membership labels relative to these fitted scores (one split, one target fit).

Also computes 95% CI for the MI AUROC via bootstrap (nominal row-level percentile interval for this fitted attack and
split), member / non-member accuracy at the 0.5 threshold, and (POST HOC) the same quantities within each task
class of the target records (benign, attacked): AUROC of the same attack scores for members vs non-members of that class
and a two-sided within-class permutation p-value ((b + 1) / (N_PERM_CLASS + 1)). The attack features include the true
task label (get_confidence_features), so the pooled AUROC also reflects the class composition of members and
non-members. Target scores, membership and class labels are saved in the JSON ("eval").

Usage:
    python paper2/scripts/mi_permutation_test.py --arch mlp --mode content --pooled --n-perm 1000

Run from project root.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from scipy.stats import rankdata

PAPER1_SCRIPTS = Path(__file__).resolve().parent.parent.parent / "scripts"
sys.path.insert(0, str(PAPER1_SCRIPTS))
from graph_supervised import GNNClassifier, MLPClassifier  # noqa: E402
from graph_supervised import build_tool_vocab, get_content_embedder, load_sessions, sessions_to_graphs  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["mlp", "sage"], default="mlp")
    p.add_argument("--mode", choices=["content", "metadata", "both"], default="content")
    p.add_argument("--raw-dir", default="data/raw/ras_eval")
    p.add_argument("--pooled", action="store_true")
    p.add_argument("--n-shadow", type=int, default=8)
    p.add_argument("--n-perm", type=int, default=1000)
    p.add_argument("--n-bootstrap", type=int, default=1000)
    p.add_argument("--n-perm-class", type=int, default=99999,
                   help="post hoc: permutations per task class")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="paper2/results")
    return p.parse_args()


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


def train_detector(graphs_member, arch, in_dim, hidden_dim, epochs, batch_size, lr, device):
    model = build_model(arch, in_dim, hidden_dim).to(device)
    loader = DataLoader(graphs_member, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        model.train()
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch)
            loss = F.cross_entropy(out, batch.y.view(-1))
            loss.backward()
            optimizer.step()
    return model


@torch.no_grad()
def get_confidence_features(model, graphs, device, batch_size=64):
    model.eval()
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
    feats = []
    for batch in loader:
        batch = batch.to(device)
        out = model(batch)
        probs = F.softmax(out, dim=1).cpu().numpy()
        labels = batch.y.view(-1).cpu().numpy()
        for p, lab in zip(probs, labels):
            feats.append([p[0], p[1], float(lab)])
    return np.asarray(feats, dtype=np.float32)


def main():
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_all_seeds(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[MI-PERM] device={device} arch={args.arch} n_perm={args.n_perm}")

    # Load data
    print("[MI-PERM] loading + encoding sessions...")
    benign, attacked = load_sessions(args.raw_dir, pooled=args.pooled)
    sessions = benign + attacked
    tool_vocab = build_tool_vocab(sessions)
    n_tools = len(tool_vocab)
    embedder = get_content_embedder() if args.mode in ("content", "both") else None
    graphs = sessions_to_graphs(sessions, args.mode, tool_vocab, n_tools, embedder)
    in_dim = graphs[0].x.shape[1]

    # Carve worlds
    rng = np.random.default_rng(args.seed)
    all_idx = rng.permutation(len(graphs))
    n_target_world = len(all_idx) // 4
    target_world = all_idx[:n_target_world]
    shadow_pool = all_idx[n_target_world:]
    shadow_world_size = len(shadow_pool) // args.n_shadow

    n_target_member = len(target_world) // 2
    target_members = target_world[:n_target_member]
    target_nonmembers = target_world[n_target_member:]

    print(f"[MI-PERM] target: {len(target_members)} members, {len(target_nonmembers)} non-members")

    # Train target
    print("[MI-PERM] training target model...")
    target_model = train_detector(
        [graphs[i] for i in target_members], args.arch, in_dim,
        args.hidden_dim, args.epochs, args.batch_size, args.lr, device,
    )

    # Train shadows and build attack dataset
    print(f"[MI-PERM] training {args.n_shadow} shadow models...")
    attack_X, attack_y = [], []
    shadow_seed_base = args.seed * 7919
    for k in range(args.n_shadow):
        s_world = shadow_pool[k * shadow_world_size:(k + 1) * shadow_world_size]
        rng_k = np.random.default_rng(shadow_seed_base + k)
        s_perm = rng_k.permutation(len(s_world))
        n_member_k = len(s_world) // 2
        s_members = s_world[s_perm[:n_member_k]]
        s_nonmembers = s_world[s_perm[n_member_k:]]
        shadow_model = train_detector(
            [graphs[i] for i in s_members], args.arch, in_dim,
            args.hidden_dim, args.epochs, args.batch_size, args.lr, device,
        )
        f_in = get_confidence_features(shadow_model, [graphs[i] for i in s_members], device)
        f_out = get_confidence_features(shadow_model, [graphs[i] for i in s_nonmembers], device)
        attack_X.append(f_in); attack_y.extend([1] * len(f_in))
        attack_X.append(f_out); attack_y.extend([0] * len(f_out))
        del shadow_model
        print(f"  shadow {k+1}/{args.n_shadow} done")

    attack_X = np.concatenate(attack_X, axis=0)
    attack_y = np.asarray(attack_y, dtype=np.int64)

    # Train attack classifier
    attacker = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=args.seed)
    attacker.fit(attack_X, attack_y)

    # Get attack predictions on target
    f_target_in = get_confidence_features(target_model, [graphs[i] for i in target_members], device)
    f_target_out = get_confidence_features(target_model, [graphs[i] for i in target_nonmembers], device)
    X_eval = np.concatenate([f_target_in, f_target_out], axis=0)
    y_eval = np.concatenate([np.ones(len(f_target_in)), np.zeros(len(f_target_out))]).astype(np.int64)
    p_eval = attacker.predict_proba(X_eval)[:, 1]

    # Observed MI AUROC
    observed_auroc = float(roc_auc_score(y_eval, p_eval))
    observed_advantage = 2.0 * float(accuracy_score(y_eval, (p_eval > 0.5).astype(int))) - 1.0
    print(f"[MI-PERM] observed MI AUROC = {observed_auroc:.4f}, advantage = {observed_advantage:+.4f}")

    # Permutation test
    print(f"[MI-PERM] running {args.n_perm} permutations...")
    perm_rng = np.random.default_rng(args.seed + 999)
    perm_aurocs = []
    for i in range(args.n_perm):
        y_perm = perm_rng.permutation(y_eval)
        perm_auroc = float(roc_auc_score(y_perm, p_eval))
        perm_aurocs.append(perm_auroc)
    perm_aurocs = np.array(perm_aurocs)

    # Two-sided p-value: fraction of permuted AUROCs at least as extreme as observed
    # (distance from 0.5)
    observed_dist = abs(observed_auroc - 0.5)
    perm_dists = np.abs(perm_aurocs - 0.5)
    p_value = float(np.mean(perm_dists >= observed_dist))
    b_mc = int(np.sum(perm_dists >= observed_dist - 1e-12))
    p_value_mc = (b_mc + 1) / (args.n_perm + 1)
    print(f"[MI-PERM] p-value (two-sided) = {p_value:.4f}; Monte Carlo (b+1)/(n+1) = {p_value_mc:.4f}")
    pred = (p_eval > 0.5).astype(int)
    member_acc = float(np.mean(pred[y_eval == 1] == 1))
    nonmember_acc = float(np.mean(pred[y_eval == 0] == 0))

    # post hoc: the same fitted scores within each task class of the target records
    target_idx = np.concatenate([target_members, target_nonmembers])
    cls = np.array([int(graphs[i].y.item()) for i in target_idx])
    cls_rng = np.random.default_rng(args.seed + 4242)
    per_class = {}
    for c, name in ((0, "benign"), (1, "attacked")):
        m = cls == c
        sc, yy = p_eval[m], y_eval[m]
        n1, n0 = int(yy.sum()), int((1 - yy).sum())
        r = rankdata(sc)                                     # average ranks: AUROC = Mann-Whitney U / (n1 n0)
        au = (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
        if abs(au - roc_auc_score(yy, sc)) > 1e-9:
            raise SystemExit("rank AUROC differs from sklearn")
        b = 0
        for start in range(0, args.n_perm_class, 1000):
            k = min(1000, args.n_perm_class - start)
            perm = np.argsort(cls_rng.random((k, len(yy))), axis=1)[:, :n1]   # random member sets of size n1
            au_p = (r[perm].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
            b += int(np.sum(np.abs(au_p - 0.5) >= abs(au - 0.5) - 1e-12))
        pc = (b + 1) / (args.n_perm_class + 1)
        per_class[name] = {"n_members": n1, "n_nonmembers": n0, "auroc": float(au), "p_value_two_sided_mc": pc,
                           "n_perm": args.n_perm_class}
        print(f"[MI-PERM] post hoc, {name}: members {n1}, non-members {n0}, AUROC {au:.4f}, p (two-sided, MC) {pc:.5f}")

    # Bootstrap CI for MI AUROC
    print(f"[MI-PERM] running {args.n_bootstrap} bootstrap samples for CI...")
    boot_rng = np.random.default_rng(args.seed + 7777)
    boot_aurocs = []
    n_eval = len(y_eval)
    for _ in range(args.n_bootstrap):
        idx = boot_rng.integers(0, n_eval, size=n_eval)
        if len(set(y_eval[idx])) < 2:
            continue
        boot_aurocs.append(float(roc_auc_score(y_eval[idx], p_eval[idx])))
    boot_aurocs = np.array(boot_aurocs)
    ci_low = float(np.percentile(boot_aurocs, 2.5))
    ci_high = float(np.percentile(boot_aurocs, 97.5))
    print(f"[MI-PERM] 95% CI: [{ci_low:.4f}, {ci_high:.4f}]")

    result = {
        "arch": args.arch,
        "mode": args.mode,
        "seed": args.seed,
        "observed_mi_auroc": observed_auroc,
        "observed_mi_advantage": observed_advantage,
        "n_perm": args.n_perm,
        "p_value_two_sided": p_value,
        "perm_auroc_mean": float(perm_aurocs.mean()),
        "perm_auroc_std": float(perm_aurocs.std()),
        "n_bootstrap": args.n_bootstrap,
        "bootstrap_ci_95_low": ci_low,
        "bootstrap_ci_95_high": ci_high,
        "n_target_members": int(len(target_members)),
        "n_target_nonmembers": int(len(target_nonmembers)),
        "p_value_two_sided_mc": p_value_mc,
        "member_accuracy": member_acc,
        "nonmember_accuracy": nonmember_acc,
        "per_class_post_hoc": per_class,
        "eval": {"target_graph_idx": [int(i) for i in target_idx], "member": y_eval.tolist(),
                 "task_label": cls.tolist(), "attack_score": [float(x) for x in p_eval]},
    }

    out_file = out_dir / f"mi_permutation_{args.arch}_{args.mode}.json"
    with open(out_file, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[MI-PERM] wrote {out_file}")


if __name__ == "__main__":
    main()
