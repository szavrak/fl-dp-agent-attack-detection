#!/usr/bin/env python3
"""Cells of the manuscript that no other script prints: Table 2 (DP accounting of the centralized MLP), Table 6 (E1c
gradient inversion) and the exploratory cells of Table 7 (centralized, lr 2e-3, 300 epochs) and Table 9 (FedAvg,
lr 1e-2, 100 rounds). Analysis only; reads result files and checks that each file is the requested run.

Table 2: per budget, the noise multiplier and achieved epsilon shared by all runs of the cell (25 runs of the five-seed
E2 MLP file at 50 epochs; 15 runs of e2_tuned at 300 epochs), rounded half up to three decimals.
Table 6: for each (attack, observation, B) row and training state, match rate = targets matched / all targets of the
cell, pooled over seeds 7, 42, 123 and their trials (20 analytic trials and 5 IG trials per seed, B targets per trial; a
FedAvg host update scores every session of the host, one row per seed). The control in parentheses is the same fraction
for the matched random control (ctrl_exact_id). Both are rounded half up to two decimals from the exact fraction.
Exploratory cells: mean and sample SD (n - 1) of the test AUROC over the 15 runs (seeds 7, 42, 123 x folds 0-4) of each
budget, recomputed from the saved test scores (and checked against the stored AUROC), rounded half up to three decimals.

usage (project root): python experiments/tables_2_6_exploratory.py [--root results]
                      [--five-seed-root results_5seeds]
"""
import argparse, json, statistics, sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from sklearn.metrics import roc_auc_score

SEEDS, FOLDS = (7, 42, 123), range(5)
STATES = ("random", "epoch1", "trained")              # random initialization, 1 epoch, 50 epochs
BUDGETS = ("inf", "clip", "8", "4", "2", "1", "0.5")
DP_BUDGETS = ("0.5", "1", "2", "4", "8")
E1C_ARGS = {"seeds": [7, 42, 123], "fold": 0, "batch_sizes": [1, 2, 4, 8, 16, 64], "trials": 20, "ig_trials": 5,
            "ig_steps": 1000, "ig_lr": 0.01, "ig_sigma_ref_eps": 4.0, "hidden_dim": 128, "clip": 1.0}
E1C_ROWS = [("analytic", "grad", 1), ("analytic", "grad", 4), ("analytic", "grad", 16), ("analytic", "grad", 64),
            ("analytic", "clip", 4), ("analytic", "sigma=1.3062", 1), ("analytic", "sigma=1.3062", 4),
            ("ig", "grad", 1), ("ig", "sigma=1.3062", 1)]
E2_TUNED = {"arch": "mlp", "epochs": 300, "lr": 0.002, "batch_size": 64, "hidden_dim": 128, "max_grad_norm": 1.0,
            "pooled": True, "seeds": list(SEEDS), "val_split": "random"}
E2_PLANNED = {"arch": "mlp", "epochs": 50, "lr": 0.001, "batch_size": 64, "hidden_dim": 128, "max_grad_norm": 1.0,
              "pooled": True}
FL_TUNED = {"arch": "mlp", "partition": "task", "rounds": 100, "local_epochs": 1, "lr": 0.01, "batch_size": 64,
            "hidden_dim": 128, "max_grad_norm": 1.0, "pooled": True, "val_cohort": "per_host", "seeds": list(SEEDS)}
ROW_KEYS = ("arch", "epochs", "rounds", "local_epochs", "lr", "batch_size", "hidden_dim", "max_grad_norm", "pooled",
            "partition", "val_cohort", "val_split")  # training-recipe fields each row's config must share with the cell
ROW_DEFAULTS = {"val_split": "random"}           # the trainer stores val_split only when it is not the default


def half_up(x, places):
    return Decimal(x).quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP)


def frac(num, den, places):
    return half_up(Decimal(num) / Decimal(den), places)


def fail(msg):
    sys.exit(f"[tables_2_6_exploratory] {msg}")


def encoded(b):
    """The producers' budget encoding in result rows: the strings 'inf' / 'clip', otherwise a float."""
    return b if b in ("inf", "clip") else float(b)


def load(path, want_args):
    d = json.loads(Path(path).read_text())
    a = d.get("args", {})
    bad = {k: (a.get(k), v) for k, v in want_args.items() if a.get(k) != v}
    if bad:
        fail(f"{path}: run arguments differ from the requested cell (got, want): {bad}")
    rows = [r for r in d["results"] if "error" not in r]
    for r in rows:
        cfg = r.get("config") or {}
        bad = {k: (cfg.get(k, ROW_DEFAULTS.get(k)), want_args[k]) for k in ROW_KEYS
               if k in want_args and cfg.get(k, ROW_DEFAULTS.get(k)) != want_args[k]}
        if bad:
            fail(f"{path}: seed {r.get('seed')} fold {r.get('fold')}: row config differs from the requested cell: {bad}")
    return rows


def table2(five_root, root):
    print("Table 2: sigma / achieved epsilon, 50 epochs | 300 epochs")
    planned = load(five_root / "e2_dp_mlp_content.json", {**E2_PLANNED, "seeds": [7, 42, 123, 456, 789]})
    for b in DP_BUDGETS:
        cells = []
        for rows, n in ((planned, 25),
                        (load(root / "e2_tuned" / f"eps{b}" / "e2_dp_mlp_content.json", {**E2_TUNED, "epsilons": [b]}), 15)):
            sel = [r for r in rows if r.get("target_epsilon") == encoded(b)]
            sig, ach = {r["noise_multiplier_sigma"] for r in sel}, {r["achieved_epsilon"] for r in sel}
            if len(sel) != n or len(sig) != 1 or len(ach) != 1:
                fail(f"Table 2 eps {b}: {len(sel)} runs (want {n}), {len(sig)} sigmas, {len(ach)} achieved values")
            cells.append(f"{half_up(sig.pop(), 3)} / {half_up(ach.pop(), 3)}")
        print(f"  eps {b:>4}: " + " | ".join(cells))


def table6(path):
    d = json.loads(Path(path).read_text())
    bad = {k: (d["args"].get(k), v) for k, v in E1C_ARGS.items() if d["args"].get(k) != v}
    if (d.get("device"), d.get("torch")) != ("cpu", "2.12.0"):
        bad["device, torch"] = ((d.get("device"), d.get("torch")), ("cpu", "2.12.0"))
    if bad:
        fail(f"{path}: campaign arguments differ (got, want): {bad}")
    rows = [r for r in d["rows"] if r["arch"] == "mlp"]
    if any(r["failed"] for r in rows):
        fail(f"{path}: failed rows present")
    print("Table 6 (E1c): match rate (control) at random init. / 1 epoch / 50 epochs")
    for att, obs, B in E1C_ROWS:
        cells = []
        for st in STATES:
            sel = [r for r in rows if (r["attack"], r["obs"], r["B"], r["state"]) == (att, obs, B, st)]
            n_tr = E1C_ARGS["trials"] if att == "analytic" else E1C_ARGS["ig_trials"]
            keys = sorted((r["seed"], r["trial"]) for r in sel)
            if keys != sorted((s, t) for s in SEEDS for t in range(n_tr)):
                fail(f"{att} {obs} B={B} {st}: (seed, trial) records are not seeds {SEEDS} x trials 0-{n_tr - 1}")
            if any(len(r["exact_id"]) != B or len(r["ctrl_exact_id"]) != B for r in sel):
                fail(f"{att} {obs} B={B} {st}: a target or control vector does not have B = {B} entries")
            n = B * len(sel)
            hit, ctrl = sum(sum(r["exact_id"]) for r in sel), sum(sum(r["ctrl_exact_id"]) for r in sel)
            cells.append(f"{frac(hit, n, 2)} ({frac(ctrl, n, 2)})")
        print(f"  {att:9s} {obs:13s} B={B:<3d} " + " | ".join(cells))
    for seed in sorted(SEEDS, key=lambda s: d["host_info"][str(s)]["n_host_sessions"]):
        n_host = d["host_info"][str(seed)]["n_host_sessions"]
        cells = []
        for st in STATES:
            sel = [r for r in rows if r["attack"] == "analytic_heuristic" and r["seed"] == seed and r["state"] == st]
            if len(sel) != 1 or len(sel[0]["exact_id"]) != n_host or len(sel[0]["ctrl_exact_id"]) != n_host:
                fail(f"FedAvg update seed {seed} {st}: expected one row scoring all {n_host} host sessions")
            r = sel[0]
            cells.append(f"{frac(sum(r['exact_id']), n_host, 2)} ({frac(sum(r['ctrl_exact_id']), n_host, 2)})")
        print(f"  FedAvg update  n={n_host:<5d} " + " | ".join(cells))


def cell(path, want_args, b, n_hosts=None):
    rows = load(path, want_args)
    keys = sorted((r["seed"], r["fold"]) for r in rows)
    if keys != sorted((s, f) for s in SEEDS for f in FOLDS):
        fail(f"{path}: runs {keys} are not seeds {SEEDS} x folds 0-4")
    if any(r.get("target_epsilon") != encoded(b) or r.get("n_hosts") != n_hosts for r in rows):
        fail(f"{path}: a row is not budget {b} with n_hosts {n_hosts}")
    au = []
    for r in rows:
        a = roc_auc_score(r["test_labels"], r["test_scores"])
        if abs(a - r["auroc"]) > 1e-9:
            fail(f"{path}: seed {r['seed']} fold {r['fold']}: stored AUROC {r['auroc']} != recomputed {a}")
        au.append(a)
    return f"{half_up(repr(statistics.mean(au)), 3)} +- {half_up(repr(statistics.stdev(au)), 3)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--five-seed-root", default="results_5seeds")
    a = ap.parse_args()
    root = Path(a.root)
    table2(Path(a.five_seed_root), root)
    print()
    table6(root / "e1c_gradient_inversion.json")
    print("\nTable 7, exploratory column (MLP, lr 2e-3, 300 epochs; 15 runs)")
    for b in BUDGETS:
        f = root / "e2_tuned" / f"eps{b}" / "e2_dp_mlp_content.json"
        print(f"  eps {b:>4}: {cell(f, {**E2_TUNED, 'epsilons': [b]}, b)}")
    print("\nTable 9, exploratory block (MLP, lr 1e-2, 100 rounds; 15 runs): N = 4 | N = 8 | N = 16")
    for b in BUDGETS:
        cells = [cell(root / f"fl_E4_tuned{sfx}" / f"eps{b}" / "fl_mlp_task.json",
                      {**FL_TUNED, "n_hosts": [n], "target_epsilons": [b]}, b, n)
                 for sfx, n in (("", 4), ("_N8", 8), ("_N16", 16))]
        print(f"  eps {b:>4}: " + " | ".join(cells))


if __name__ == "__main__":
    main()
