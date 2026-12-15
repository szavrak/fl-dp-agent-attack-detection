#!/usr/bin/env python3
"""E2 — Centralized DP-SGD training of the content-aware attack detector.

Scope: this file is E2 only — *centralized* DP-SGD on a single machine. It is
NOT federated learning. FL is E3 (no DP) and E4 (FL+DP), in separate scripts.

Reuses the base detector code's data pipeline (load_sessions, build_tool_vocab,
sessions_to_graphs, MLPClassifier, GNNClassifier) via sys.path import.

Sweeps epsilon ∈ {0.5, 1, 2, 4, 8, ∞} (∞ = no DP, baseline) at fixed
delta = 1e-5, on RAS-Eval, task-stratified GroupKFold. Each fold is further
split into train / val (val is for monitoring only — we deliberately do NOT
early-stop on val because every val query would consume privacy budget).

Dataset coverage:
- RAS-Eval works directly: --raw-dir data/raw/ras_eval (default).
- ATBench is NOT supported by this entry point — its loader is different.
  Add a parallel `load_sessions_atbench` integration when running E2 on ATBench.

GNN + Opacus has known per-sample-gradient friction with PyG conv layers
(SAGEConv/GATConv/GCNConv use scatter ops without grad-sample hooks). MLP
works out of the box; GNN is wired through but will likely raise inside
`make_private_with_epsilon`. Paths forward in such case: (a) custom
grad-sample hooks for PyG conv layers, (b) functorch.vmap-based per-sample
gradients. See the repository README.

Usage (project root):
    python experiments/dp_supervised.py --arch mlp --mode content --pooled --epsilons clip 0.5 1 2 4 8 inf --seeds 7 42 123

Run from project root so the base detector code's raw-data paths resolve.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, f1_score, recall_score

# --- import the base detector code's utilities without modifying its directory ---
DETECTOR_DIR = Path(__file__).resolve().parent.parent / "detector"
sys.path.insert(0, str(DETECTOR_DIR))
from graph_supervised import GNNClassifier, MLPClassifier  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402

# Shared helpers: splits, encoding cache, resume.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _splits import centralized_split  # noqa: E402
from _cache import cached_encode  # noqa: E402
from _resume import save_results  # noqa: E402
from dense_sage import DenseSAGEClassifier  # noqa: E402  (GraphSAGE under DP)
import _pins  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["mlp", "sage", "sage_dense", "gat", "gcn"], default="mlp")
    p.add_argument("--mode", choices=["content", "metadata", "both"], default="content")
    p.add_argument("--raw-dir", default="data/raw/ras_eval")
    p.add_argument("--epsilons", type=str, nargs="+",
                   default=["0.5", "1", "2", "4", "8", "inf"],
                   help="Privacy budgets. Use 'inf' for the non-private baseline.")
    p.add_argument("--delta", type=float, default=1e-5)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 123])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--pooled", action="store_true",
                   help="Use all benign models (matches the base detector code's default for headline numbers).")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--val-frac", type=float, default=0.1,
                   help="Fraction of the train fold held out for validation monitoring "
                        "(NOT used for early stopping under DP — peek-and-stop would "
                        "consume privacy budget).")
    p.add_argument("--noise-seed-offset", type=int, default=0,
                   help="noise-sequence test: shifts only the DP noise generator seed (0 = all main runs)")
    p.add_argument("--expect-torch", default=None,
                   help="stop unless the running torch build is exactly this (keeps every cell of a grid on one build)")
    p.add_argument("--val-split", choices=["random", "task"], default="random",
                   help="inner validation: random sessions (default, all E2 runs) or whole tasks (DP tuning)")
    p.add_argument("--accountant", choices=["prv", "rdp"], default="prv",
                   help="Opacus accountant (prv = Opacus 1.5 default, used for all reported runs).")
    p.add_argument("--out", default="results_colab")
    return p.parse_args()


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Determinism flags — accept some perf cost for reproducibility of DP runs.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_config(args):
    """Settings that define a run. Resume only skips rows with an identical config."""
    keys = ("arch", "mode", "raw_dir", "pooled", "epochs", "batch_size", "lr",
            "hidden_dim", "max_grad_norm", "delta", "folds", "val_frac", "accountant")
    cfg = {k: getattr(args, k) for k in keys}
    cfg["run_format"] = "v2"  # rows from earlier code versions never match (no val arrays, old RNG scheme)
    if getattr(args, "val_split", "random") != "random":   # key only added for non-default, so existing rows still match
        cfg["val_split"] = args.val_split
    if getattr(args, "noise_seed_offset", 0) != 0:
        cfg["noise_seed_offset"] = args.noise_seed_offset
    return cfg


def valid_row(r, args):
    """A finished row that can be trusted: full schedule, finite eps where required, sane aligned arrays."""
    import math
    try:
        if "error" in r or r.get("config") != run_config(args):
            return False
        if r["epochs_completed"] != args.epochs:
            return False
        spe = r["steps_per_epoch"]
        if r["optimizer_steps"] != args.epochs * spe:
            return False
        if r["target_epsilon"] == "inf" and spe != int(np.ceil(r["n_train"] / args.batch_size)):
            return False
        if not (isinstance(r["auroc"], float) and 0.0 <= r["auroc"] <= 1.0):
            return False
        sig = r["noise_multiplier_sigma"]
        if r["target_epsilon"] == "inf":
            if sig is not None:
                return False
        elif r["target_epsilon"] == "clip":
            if sig != 0.0:
                return False
        else:
            e = r["achieved_epsilon"]
            if not (isinstance(e, float) and math.isfinite(e) and 0 < e <= float(r["target_epsilon"])):
                return False
            if not (isinstance(sig, float) and math.isfinite(sig) and sig > 0):
                return False
        for sc, lb, n in (("test_scores", "test_labels", r["n_test"]), ("val_scores", "val_labels", r["n_val"])):
            if n == 0 and sc == "val_scores":
                continue
            S, L = r[sc], r[lb]
            if len(S) != n or len(L) != n or not all(math.isfinite(x) and 0.0 <= x <= 1.0 for x in S) \
                    or not set(L) <= {0, 1}:
                return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def _versions():
    import opacus
    import torch_geometric
    return {"torch": torch.__version__, "opacus": opacus.__version__,
            "torch_geometric": torch_geometric.__version__}


VERSIONS = _versions()


def split_fingerprint(graphs, tr, va, te):
    """Hash of the ordered train/val/test session ids: identifies the exact split, not just its sizes."""
    import hashlib
    ids = [[int(graphs[i].session_idx) for i in part] for part in (tr, va, te)]
    return hashlib.sha1(json.dumps(ids).encode()).hexdigest()


def split_expect(n_tr, n_va, n_te, args, eps_key, fingerprint, test_ids):
    """What a row for this split must report. Opacus' Poisson loader has int(1 / (1 / L)) draws per epoch."""
    L = int(np.ceil(n_tr / args.batch_size))
    spe = L if eps_key == "inf" else int(1 / (1 / L))
    return {"n_train": n_tr, "n_val": n_va, "n_test": n_te, "steps_per_epoch": spe, "split_fingerprint": fingerprint,
            "test_session_idx": test_ids}


def key_of(r):
    """(eps, seed, fold) of a row, or None if the row is malformed (wrong types included)."""
    if not isinstance(r, dict):
        return None
    e, s_, f = r.get("target_epsilon"), r.get("seed"), r.get("fold")
    if not (isinstance(e, (str, int, float)) and not isinstance(e, bool)):
        return None
    if not (isinstance(s_, int) and isinstance(f, int)) or isinstance(s_, bool) or isinstance(f, bool):
        return None
    return (str(e), s_, f)


def parse_eps(s):
    # "clip" = control run: Poisson sampling + per-sample clipping, zero noise (no privacy).
    if s.lower() == "clip":
        return "clip"
    return float("inf") if s.lower() in ("inf", "infty", "∞") else float(s)


def eps_label(target_eps):
    return target_eps if target_eps == "clip" else ("inf" if target_eps == float("inf") else target_eps)


# ---------------------------------------------------------------------------
# Build a fresh model per (epsilon, seed, fold)
# ---------------------------------------------------------------------------

def build_model(arch, in_dim, hidden_dim):
    if arch == "mlp":
        return MLPClassifier(in_dim, hidden_dim)
    if arch == "sage_dense":
        return DenseSAGEClassifier(in_dim, hidden_dim)
    return GNNClassifier(in_dim, hidden_dim, arch=arch)


# ---------------------------------------------------------------------------
# DP training loop
# ---------------------------------------------------------------------------

def train_with_dp(model, train_loader, args, target_eps, device, seed=0):
    """Wrap model+optimizer+loader for DP-SGD via Opacus, or pass through if eps=inf.

    target_eps == inf  →  vanilla Adam (no privacy), used as the non-private baseline.
    target_eps finite  →  Opacus PrivacyEngine, PRV accountant (default; --accountant). Opacus picks sigma to
                          hit target_eps over the *fixed* `epochs` budget. We then
                          consume exactly that budget (no early stopping).
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    if target_eps == float("inf"):
        return model, optimizer, train_loader, None

    try:
        from opacus import PrivacyEngine
    except ImportError as e:
        raise ImportError(
            "Opacus is required for finite-epsilon runs. `pip install opacus`."
        ) from e

    if args.arch not in ("mlp", "sage_dense"):
        # Opacus's GradSampleModule cannot extract per-sample gradients from PyG's
        # message-passing layers (scatter-based, variable per-graph node counts).
        # Empirically this raises a stack-shape error inside the first backward.
        # We fail fast rather than burn an hour producing 90 identical errors.
        raise NotImplementedError(
            f"DP-SGD on PyG GNN '{args.arch}' is not supported by current Opacus "
            "(GradSampleModule has no per-sample-grad hooks for SAGE/GAT/GCN conv "
            "layers, and per-sample tensors have variable node counts that cannot "
            "be stacked). Use --arch mlp for finite epsilon, or run --epsilons inf "
            "to get the non-private GNN baseline. See the repository README."
        )

    privacy_engine = PrivacyEngine(accountant=args.accountant)
    if target_eps == "clip":
        model, optimizer, train_loader = privacy_engine.make_private(
            module=model, optimizer=optimizer, data_loader=train_loader,
            noise_multiplier=0.0, max_grad_norm=args.max_grad_norm,
        )
        optimizer.generator = torch.Generator(device=device).manual_seed(seed * 1000 + 2 + 7919 * args.noise_seed_offset)
        opacus_collate = train_loader.collate_fn
        train_loader.collate_fn = lambda b: None if len(b) == 0 else opacus_collate(b)
        return model, optimizer, train_loader, privacy_engine
    model, optimizer, train_loader = privacy_engine.make_private_with_epsilon(
        module=model,
        optimizer=optimizer,
        data_loader=train_loader,
        epochs=args.epochs,
        target_epsilon=target_eps,
        target_delta=args.delta,
        max_grad_norm=args.max_grad_norm,
    )
    # Own noise stream, so clip (no noise draws) and finite-eps runs see the same batches and dropout masks.
    optimizer.generator = torch.Generator(device=device).manual_seed(seed * 1000 + 2 + 7919 * args.noise_seed_offset)
    opacus_collate = train_loader.collate_fn
    train_loader.collate_fn = lambda b: None if len(b) == 0 else opacus_collate(b)
    return model, optimizer, train_loader, privacy_engine


@torch.no_grad()
def _score(model, loader, device):
    model.eval()
    probs, labels = [], []
    for batch in loader:
        batch = batch.to(device)
        out = model(batch)
        p = F.softmax(out, dim=1)[:, 1]
        probs.extend(p.cpu().numpy())
        labels.extend(batch.y.view(-1).cpu().numpy())
    return np.array(probs), np.array(labels)


def _metrics(probs, labels):
    preds = (probs > 0.5).astype(int)
    return {
        "auroc": float(roc_auc_score(labels, probs)) if len(set(labels)) > 1 else float("nan"),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
    }


def run_train_eval(args, target_eps, seed, fold_idx, train_graphs, val_graphs, test_graphs, device):
    """One (eps, seed, fold) run: train on train, monitor val, evaluate on test.

    Inputs are pre-split by centralized_split() in main(). This function does
    no further splitting — that responsibility lives entirely in _splits.py
    so E2 / E3 / E4 share the same outer test sets by construction.
    """
    set_all_seeds(seed)

    in_dim = train_graphs[0].x.shape[1]
    model = build_model(args.arch, in_dim, args.hidden_dim).to(device)

    sampling_gen = torch.Generator().manual_seed(seed * 1000 + 1)  # Poisson sampling (finite eps, clip) or shuffling (inf)
    train_loader = DataLoader(train_graphs, batch_size=args.batch_size, shuffle=True, generator=sampling_gen)
    val_loader = (
        DataLoader(val_graphs, batch_size=args.batch_size, shuffle=False)
        if val_graphs else None
    )
    test_loader = DataLoader(test_graphs, batch_size=args.batch_size, shuffle=False)

    model, optimizer, dp_loader, engine = train_with_dp(
        model, train_loader, args, target_eps, device, seed=seed
    )

    # --- training loop: fixed epochs, NO early stopping (DP budget is pre-allocated) ---
    val_trace = []
    n_steps = 0
    epochs_done = 0
    v_probs = v_labels = None
    for epoch in range(args.epochs):
        model.train()
        for batch in dp_loader:
            if batch is None:
                # Empty Poisson draw: zero per-sample gradients, so the DP optimizer
                # still adds noise and the accountant still counts the step.
                optimizer.zero_grad()
                for prm in model.parameters():
                    if prm.requires_grad:
                        prm.grad_sample = torch.zeros((0, *prm.shape), device=prm.device)
                optimizer.step()
                n_steps += 1
                continue
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch)
            loss = F.cross_entropy(out, batch.y.view(-1))
            loss.backward()
            optimizer.step()
            n_steps += 1

        # Val monitoring is "free" in the *deployment* sense (val is the host's own
        # data) but in a strict DP analysis each query of val data via the model
        # under training would consume budget. We log val only at end-of-epoch and
        # do NOT condition any optimization decision on it.
        epochs_done += 1
        if val_loader is not None:
            v_probs, v_labels = _score(model, val_loader, device)
            v = _metrics(v_probs, v_labels)
            val_trace.append({"epoch": epoch, **v})

    # --- final test evaluation (held-out, DP-free) ---
    t_probs, t_labels = _score(model, test_loader, device)
    test_metrics = _metrics(t_probs, t_labels)

    achieved_eps = None
    sigma = None
    if engine is not None:
        if target_eps != "clip":  # sigma = 0 has no finite epsilon
            achieved_eps = float(engine.get_epsilon(args.delta))  # raise on failure
        # sigma is on the wrapped optimizer
        sigma = float(getattr(optimizer, "noise_multiplier", float("nan")))

    return {
        "fold": fold_idx,
        "seed": seed,
        "target_epsilon": eps_label(target_eps),
        "achieved_epsilon": achieved_eps,
        "noise_multiplier_sigma": sigma,
        "delta": args.delta,
        "max_grad_norm": args.max_grad_norm,
        **test_metrics,
        "val_final": val_trace[-1] if val_trace else None,
        "epochs_completed": epochs_done,
        "optimizer_steps": n_steps,
        "steps_per_epoch": len(dp_loader),  # Opacus Poisson draws (DP, clip) or batches (inf)
        "accountant": args.accountant if engine is not None else None,
        "config": run_config(args),
        "versions": VERSIONS,
        "test_scores": [float(x) for x in t_probs],
        "test_labels": [int(x) for x in t_labels],
        "val_scores": [float(x) for x in v_probs] if v_probs is not None else None,  # final epoch
        "val_labels": [int(x) for x in v_labels] if v_labels is not None else None,
        "n_train": len(train_graphs),
        "n_val": len(val_graphs) if val_graphs else 0,
        "n_test": len(test_graphs),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[E2] device={device} arch={args.arch} mode={args.mode}")

    _pins.check_inputs(args.raw_dir, args.mode, args.pooled)   # frozen folds + the exact cache that will be loaded
    # 1. Load and graph-encode the data once (slow on first call; cached afterward).
    print("[E2] loading + encoding RAS-Eval sessions (with cache)...")
    graphs, _tool_vocab, _in_dim = cached_encode(args.raw_dir, args.mode, args.pooled)
    task_ids = np.array([g.task_id for g in graphs])

    # 2. Sweep over (epsilon, seed, fold). Outer fold + inner train/val split
    # come from centralized_split — same primitive E3/E4 use, so the outer
    # test set is identical across protocols.
    epsilons = [parse_eps(s) for s in args.epsilons]
    out_file = out_dir / f"e2_dp_{args.arch}_{args.mode}.json"
    if any(VERSIONS[k] != v for k, v in _pins.PINS.items()):
        sys.exit(f"[E2] library versions {VERSIONS} violate the pins {_pins.PINS}")
    if args.expect_torch is not None and VERSIONS["torch"] != args.expect_torch:
        sys.exit(f"[E2] torch {VERSIONS['torch']} but --expect-torch {args.expect_torch}")
    _pins.acquire_lock(out_file)
    all_results = _pins.read_results(out_file)
    n_loaded = len(all_results)
    cfg = run_config(args)
    foreign = {_pins.producer_of(r) for r in all_results if isinstance(r, dict) and "error" not in r} - {device.type}
    if foreign:
        sys.exit(f"[E2] {out_file} holds rows produced on {sorted(map(str, foreign))}, this run is on {device.type}; "
                 "use the machine's own output folder (Colab results_colab/..., Mac results/...)")
    builds = {json.dumps(r.get("versions"), sort_keys=True) for r in all_results
              if isinstance(r, dict) and "error" not in r and r.get("config") == cfg} - {json.dumps(VERSIONS, sort_keys=True)}
    if builds:
        sys.exit(f"[E2] {out_file} holds rows from other library versions {sorted(builds)}, this run uses "
                 f"{VERSIONS}; a campaign must not mix versions")
    changed = False
    # rows of this config without a usable (eps, seed, fold) key cannot be verified: drop them
    all_results = [r for r in all_results
                   if isinstance(r, dict) and not (r.get("config") == cfg and key_of(r) is None)]
    expected = {}
    n_skip = 0

    for target_eps in epsilons:
        for seed in args.seeds:
            for fold_idx, tr_inner, va_inner, te_idx in centralized_split(
                task_ids, n_folds=args.folds, val_frac=args.val_frac, seed=seed, val_split=args.val_split,
            ):
                eps_key = eps_label(target_eps)
                eps_disp = str(eps_key)
                key = (str(eps_key), seed, fold_idx)
                fp = split_fingerprint(graphs, tr_inner, va_inner, te_idx)
                expected[key] = split_expect(len(tr_inner), len(va_inner), len(te_idx), args, eps_key, fp,
                                             [int(graphs[i].session_idx) for i in te_idx])
                ok = [r for r in all_results if r.get("config") == cfg and "error" not in r and key_of(r) == key
                      and valid_row(r, args) and all(r.get(k) == v for k, v in expected[key].items())]
                if ok:
                    # keep exactly one verified row; drop failures, invalid rows and duplicates of this key
                    keep = ok[0]
                    before = len(all_results)
                    all_results = [r for r in all_results
                                   if r is keep or not (r.get("config") == cfg and key_of(r) == key)]
                    changed |= len(all_results) != before
                    n_skip += 1
                    continue
                # drop every earlier row of this config and key (invalid, failed or duplicated), then retrain
                all_results = [r for r in all_results if not (r.get("config") == cfg and key_of(r) == key)]
                changed = True

                t0 = time.time()
                train_graphs = [graphs[i] for i in tr_inner]
                val_graphs = [graphs[i] for i in va_inner]
                test_graphs = [graphs[i] for i in te_idx]
                try:
                    result = run_train_eval(
                        args, target_eps, seed, fold_idx,
                        train_graphs, val_graphs, test_graphs, device,
                    )
                    result["wallclock_s"] = round(time.time() - t0, 1)
                    result["test_session_idx"] = [int(graphs[i].session_idx) for i in te_idx]
                    result["split_fingerprint"] = fp
                    result["device"] = device.type
                    sigma_disp = (f" sigma={result['noise_multiplier_sigma']:.2f}"
                                  if result.get("noise_multiplier_sigma") is not None
                                  and not np.isnan(result["noise_multiplier_sigma"])
                                  else "")
                    print(
                        f"[E2] eps={eps_disp:>4s} seed={seed} fold={fold_idx} "
                        f"AUROC={result['auroc']:.3f} F1={result['f1']:.3f}"
                        f"{sigma_disp} ({result['wallclock_s']}s)"
                    )
                    all_results.append(result)
                except Exception as e:
                    print(f"[E2] FAIL eps={eps_disp} seed={seed} fold={fold_idx}: {e}")
                    all_results.append({
                        "fold": fold_idx, "seed": seed,
                        "target_epsilon": eps_key,
                        "config": cfg,
                        "error": str(e),
                    })
                save_results(out_file, args, all_results)

    changed |= len(all_results) != n_loaded
    if changed:
        save_results(out_file, args, all_results)
    print(f"[E2] {'wrote' if changed else 'unchanged (nothing to write)'} {out_file} (resumed {n_skip} verified rows)")

    # Completion check for this config: every (eps, seed, fold) once, full schedule, finite eps where expected.
    # Expected optimizer steps: DP/clip runs take one step per Poisson draw (len(loader) draws per epoch);
    # inf runs take ceil(n_train / batch) steps per epoch. Checked per row below.
    import collections
    want = collections.Counter(expected.keys())
    mine = [r for r in all_results if r.get("config") == cfg and key_of(r) in expected]   # requested keys only
    good = [r for r in mine if "error" not in r and valid_row(r, args)
            and all(r.get(k) == v for k, v in expected[key_of(r)].items())]
    got = collections.Counter(key_of(r) for r in good)
    missing, extra = want - got, got - want
    print(f"[E2] check: {sum(got.values())} valid rows for {sum(want.values())} requested; "
          f"missing={sum(missing.values())} extra/duplicate={sum(extra.values())} invalid={len(mine) - len(good)}")
    if missing or extra or len(mine) != len(good):
        sys.exit("[E2] INCOMPLETE OR INCONSISTENT RESULTS")
    # summary of exactly the validated rows of this config and grid
    import statistics as st
    by = collections.defaultdict(list)
    for r in good:
        by[str(r["target_epsilon"])].append(r)
    for k in sorted(by, key=lambda x: (x == "inf", x == "clip", float(x) if x not in ("inf", "clip") else 0)):
        v = by[k]
        sd = f"{st.stdev(x['auroc'] for x in v):.3f}" if len(v) > 1 else "n/a"
        print(f"[E2] summary {args.arch} eps={k:>4} n={len(v)} AUROC={st.mean(x['auroc'] for x in v):.3f} "
              f"(sample sd {sd}) steps={sorted({x['optimizer_steps'] for x in v})} "
              f"sigma={sorted({round(x['noise_multiplier_sigma'], 4) for x in v if x['noise_multiplier_sigma'] is not None})}")


if __name__ == "__main__":
    main()
