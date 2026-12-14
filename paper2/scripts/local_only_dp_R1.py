#!/usr/bin/env python3
"""Local-only baseline WITH DP: every host of the FL task partition trains alone, under the same per-host
DP-SGD as FL, with no aggregation. Equal-privacy comparison for FL + DP (E4 / N = 8 / 16).

This is local_only_R1.py (same split, RNG schedule and host order, i.e. FL without the averaging step) with
one change: each host is set up with fl_R1.setup_host at the target budget (Opacus PrivacyEngine, Poisson sampling,
make_private_with_epsilon for rounds x local epochs epochs, C, delta, PRV accountant, host noise stream
seed*1000+100+h; 'clip' = noise 0 with clipping; 'inf' = no engine, i.e. local_only_R1.py exactly).
Privacy scope: for a finite budget each local host runs exactly the DP-SGD steps of the corresponding FL host (same
sigma, sampling rate and step count), so both arms have the same accounted per-host (epsilon, delta) PRV upper bound for
the trained model on the same fixed partition and schedule: the FL host's per-round updates are covered by adaptive
composition, the local host's final model is post-processing of its noisy steps. This is a matched-budget utility
comparison in a reproducible simulation (fixed, recorded seeds drive sampling and noise; a deployed guarantee needs
private randomness); 'clip' and 'inf' carry no finite guarantee; the saved results (test predictions, labels, split
metadata) are outside the training accountant.
Each row adds to the local_only_R1.py row: target_epsilon, host_steps_per_epoch, host_sigma, host_final_eps.
Rows are paired with FL rows of the same (budget, N, seed, fold) through the identical split fingerprint.
The privacy unit is one training session within a host.
One budget per run and output folder. Before training: every existing row of the output file must belong to the requested
grid (this config, the requested budget, N, seeds and folds), otherwise exit; for finite budgets every host's Opacus
calibration step count (int(epochs / sample rate)) must equal the executed steps (rounds x local epochs x batches per
epoch), otherwise exit. Resume keeps only rows that pass valid_row: type-strict config, split fields, labels and counters;
local_only_R1.valid_row on the row with its base configuration (roster, scores, per-host and ensemble AUROCs); the DP
fields ('inf': null / null; 'clip': 0.0 / null; finite: each host sigma equal to Opacus' PRV calibration for the row's
budget, host size, batch size, rounds x local epochs and delta, checked before any replay; final eps a float in
(0, budget] equal to the PRV replay of the host's sigma, sample rate and steps). One writer per output file (lock).
Exit 1 if the grid is incomplete or inconsistent.

usage (project root): python paper2/scripts/local_only_dp_R1.py --pooled --target-epsilons 4 --n-hosts 4 8 16 \
                      --seeds 7 42 123 --out paper2/results_R1_local/local_only_dp/eps4
"""
import argparse, collections, json, math, statistics as st, sys, time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fl_R1 as FL  # noqa: E402
import local_only_R1 as LO  # noqa: E402
import _pins  # noqa: E402
from _cache import cached_encode  # noqa: E402
from _splits import federated_split  # noqa: E402
from _resume import save_results  # noqa: E402
from lira_train import calibrated_sigma  # noqa: E402   (Opacus' make_private_with_epsilon calibration, PRV)

SOURCES = [Path(__file__).resolve()] + list(LO.SOURCES)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["mlp"], default="mlp")
    p.add_argument("--mode", default="content")
    p.add_argument("--raw-dir", default="data/raw/ras_eval")
    p.add_argument("--pooled", action="store_true")
    p.add_argument("--partition", choices=["task"], default="task")
    p.add_argument("--target-epsilons", nargs=1, required=True,
                   help="ONE budget per run and output folder: 'clip', 'inf' or finite > 0")
    p.add_argument("--n-hosts", type=int, nargs="+", default=[4, 8, 16])
    p.add_argument("--rounds", type=int, default=50, help="FL rounds being mirrored")
    p.add_argument("--local-epochs", type=int, default=1, help="local epochs per round (FL's --local-epochs)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--delta", type=float, default=1e-5)
    p.add_argument("--accountant", choices=["prv"], default="prv")     # validation calibrates with PRV
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 123])
    p.add_argument("--out", required=True)
    return p.parse_args()


def run_config(a):
    cfg = LO.run_config(a)
    cfg.update({"max_grad_norm": a.max_grad_norm, "delta": a.delta, "accountant": a.accountant,
                "run_format": "R1localdp_v1"})
    return cfg


def same_json(x, y):
    """Type-strict equality of JSON values (1 != true, 1 != 1.0)."""
    return json.dumps(x, sort_keys=True) == json.dumps(y, sort_keys=True)


def budget(e):
    """The one budget parser: the strings 'clip' / 'inf', or a positive finite JSON float (FL's row convention);
    anything else (numeric infinity, ints, bools, other strings) -> None."""
    if isinstance(e, str):
        return e if e in ("clip", "inf") else None
    return e if type(e) is float and math.isfinite(e) and e > 0 else None


def key_of(r):
    """(budget label, N, seed, fold); the label is str() of the parsed budget ('clip', 'inf', '4.0')."""
    if not isinstance(r, dict):
        return None
    e, k = budget(r.get("target_epsilon")), LO.key_of(r)
    if e is None or k is None:
        return None
    return (str(e), *k)


def run_one(a, target_eps, n_hosts, seed, fold, per_host, te, graphs, in_dim, device, return_states=False):
    """local_only_R1.run_one with FL's per-host DP setup at target_eps (identical for target_eps = inf)."""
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
        H["model"], H["opt"], H["dl"], H["pe"] = FL.setup_host(base, H["loader"], a, target_eps,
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
    row = {"target_epsilon": FL.eps_label(target_eps), "n_hosts": n_hosts, "seed": seed, "fold": fold,
           "host_ids": [H["h"] for H in hosts], "host_sizes": [H["n"] for H in hosts],
           "host_steps": [H["steps"] for H in hosts], "host_steps_per_epoch": [len(H["dl"]) for H in hosts],
           "host_sigma": [float(H["opt"].noise_multiplier) if H["pe"] is not None else None for H in hosts],
           "host_final_eps": [float(H["pe"].get_epsilon(a.delta)) if H["pe"] is not None and target_eps != "clip"
                              else None for H in hosts],
           "host_aurocs": host_au,
           "mean_host_auroc": float(st.mean(host_au)), "ensemble_auroc": float(roc_auc_score(labels, ens)),
           "n_test": len(test_graphs), "test_session_idx": [int(graphs[i].session_idx) for i in te],
           "test_labels": labels, "host_test_scores": host_scores, "ensemble_scores": ens}
    if return_states:                                                                # tests only
        return row, [(H["n"], FL.get_state(FL.inner_module(H["model"]))) for H in hosts]
    return row


def valid_row(r, a, exp, label_of, producer):
    """Type-strict config, split fields, labels and counters; local_only_R1.valid_row on the base part (roster, scores,
    per-host and ensemble AUROCs); the DP fields: sigma equal to Opacus' calibration for the row's own budget (checked
    before any replay), final epsilon <= budget and equal to the PRV replay."""
    try:
        if not isinstance(r, dict) or "error" in r or not same_json(r.get("config"), run_config(a)):
            return False
        e = budget(r.get("target_epsilon"))
        if e is None:
            return False
        b, nh = exp["base"], len(exp["base"]["host_ids"])
        if not (all(same_json(r.get(x), v) for x, v in b.items())
                and same_json(r.get("host_steps_per_epoch"), exp["host_steps_per_epoch"])
                and same_json(r.get("host_steps"), [a.rounds * a.local_epochs * x for x in exp["host_steps_per_epoch"]])
                and same_json(r.get("test_labels"), [label_of[i] for i in b["test_session_idx"]])):
            return False
        if not LO.valid_row(dict(r, config=LO.run_config(a)), a, b, label_of, producer):
            return False
        sig, fe = r["host_sigma"], r["host_final_eps"]
        if e == "inf":
            return same_json(sig, [None] * nh) and same_json(fe, [None] * nh)
        if e == "clip":
            return same_json(sig, [0.0] * nh) and same_json(fe, [None] * nh)
        epochs = a.rounds * a.local_epochs
        if not same_json(sig, [calibrated_sigma(e, n, a.batch_size, epochs, a.delta) for n in b["host_sizes"]]):
            return False                                                  # the requested budget's noise, before replay
        if not (isinstance(fe, list) and len(fe) == nh
                and all(type(f_) is float and math.isfinite(f_) and 0 < f_ <= e for f_ in fe)):
            return False
        return all(abs(FL.replay_eps(s_, n, st_, a) - f_) <= 1e-6
                   for s_, n, st_, f_ in zip(sig, b["host_sizes"], r["host_steps"], fe))
    except (KeyError, TypeError, ValueError, IndexError, OverflowError, ZeroDivisionError):
        return False


def main():
    a = parse_args()
    if not a.pooled:
        sys.exit("[LOCALDP-R1] --pooled is required")
    if a.rounds < 1 or a.local_epochs < 1 or not 0 < a.val_frac < 1:
        sys.exit("[LOCALDP-R1] --rounds and --local-epochs must be >= 1 and --val-frac in (0, 1) (as FL's E4)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    import opacus, torch_geometric
    versions = {"torch": torch.__version__, "opacus": opacus.__version__, "torch_geometric": torch_geometric.__version__}
    _pins.check_inputs(a.raw_dir, a.mode, a.pooled)
    if any(versions[k] != v for k, v in _pins.PINS.items()):
        sys.exit(f"[LOCALDP-R1] library versions {versions} violate the pins {_pins.PINS}")
    producer = {"device": device.type, "versions": versions, "source_digest": _pins.source_digest(SOURCES)}
    graphs, _, in_dim = cached_encode(a.raw_dir, a.mode, a.pooled)
    task_ids = np.array([g.task_id for g in graphs])
    label_of = {int(g.session_idx): int(g.y.item()) for g in graphs}
    out = Path(a.out) / f"local_only_dp_R1_{a.arch}_{a.partition}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = run_config(a)
    _pins.acquire_lock(out)
    existing = _pins.read_results(out)
    foreign = {r.get("device") for r in existing if isinstance(r, dict) and r.get("device") not in (None, device.type)}
    if foreign:
        sys.exit(f"[LOCALDP-R1] {out} holds rows produced on {sorted(foreign)}, this run is on {device.type}; "
                 "use the machine's own output folder")
    rows = list(existing)
    last_saved = list(existing)
    jobs, expected = [], {}
    for e in [FL.parse_eps(x) for x in a.target_epsilons]:
        for n in a.n_hosts:
            for seed in a.seeds:
                for fold, per_host, te in federated_split(task_ids, a.folds, n, a.val_frac, seed, partition=a.partition):
                    key = (str(FL.eps_label(e)), n, seed, fold)
                    hx = FL.host_expect(per_host, a, e)                     # exits on an Opacus batch-count mismatch
                    if e not in ("clip", float("inf")) and any(
                            int(a.rounds * a.local_epochs / (1 / L)) != a.rounds * a.local_epochs * L
                            for L in hx["host_steps_per_epoch"]):
                        sys.exit(f"[LOCALDP-R1] split {(e, n, seed, fold)}: Opacus would calibrate for a different "
                                 "total step count than the run executes; choose another schedule")
                    expected[key] = {"base": {"split_fingerprint": FL.fingerprint(graphs, per_host, te),
                                              "n_test": len(te),
                                              "test_session_idx": [int(graphs[i].session_idx) for i in te],
                                              "host_ids": hx["host_ids"], "host_sizes": hx["host_sizes"]},
                                     "host_steps_per_epoch": hx["host_steps_per_epoch"]}
                    if len({label_of[int(graphs[i].session_idx)] for ht, hv in per_host if len(ht) for i in hv}) < 2:
                        sys.exit(f"[LOCALDP-R1] split {key}: pooled validation cohort lacks one of the classes")
                    jobs.append((key, e, per_host, te))
    foreign = [r for r in existing if not (isinstance(r, dict) and same_json(r.get("config"), cfg)
                                           and key_of(r) in expected)]
    if foreign:                                       # one output folder holds exactly this run's grid (partial is fine)
        sys.exit(f"[LOCALDP-R1] {out} holds {len(foreign)} rows outside the requested grid (other recipe, budget, N, "
                 "seed, fold or a malformed key); use one output folder per budget and recipe")
    # every requested split and schedule has been checked above; nothing is trained or written before this point
    any_run = False
    for key, e, per_host, te in jobs:
        ok = [r for r in rows if r.get("config") == cfg and key_of(r) == key
              and valid_row(r, a, expected[key], label_of, producer)]
        if len(ok) == 1 or (ok and all(x["host_test_scores"] == ok[0]["host_test_scores"] for x in ok)):
            rows = [r for r in rows if r is ok[0] or not (r.get("config") == cfg and key_of(r) == key)]
            continue                                                 # (disagreeing valid copies are rerun below)
        rows = [r for r in rows if not (r.get("config") == cfg and key_of(r) == key)]
        t0 = time.time()
        try:
            r = run_one(a, e, *key[1:], per_host, te, graphs, in_dim, device)
            r.update({"config": cfg, **producer, "split_fingerprint": expected[key]["base"]["split_fingerprint"],
                      "wallclock_s": round(time.time() - t0, 1)})
            print(f"[LOCALDP-R1] eps={key[0]:>4} N={key[1]} seed={key[2]} fold={key[3]} mean host AUROC="
                  f"{r['mean_host_auroc']:.3f} ensemble={r['ensemble_auroc']:.3f} ({r['wallclock_s']}s)", flush=True)
        except Exception as ex:
            r = {"target_epsilon": key[0] if key[0] in ("inf", "clip") else e, "n_hosts": key[1], "seed": key[2],
                 "fold": key[3], "config": cfg, "error": repr(ex)}
            print(f"[LOCALDP-R1] FAIL {key}: {ex!r}", flush=True)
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
    print(f"[LOCALDP-R1] {'wrote' if any_run else 'unchanged'} {out}; check: {sum(got.values())} valid for "
          f"{sum(want.values())} requested, missing={sum((want - got).values())}, invalid={len(mine) - len(good)}",
          flush=True)
    if want != got or len(mine) != len(good):
        sys.exit("[LOCALDP-R1] INCOMPLETE OR INCONSISTENT RESULTS")
    for k in sorted({(x[0], x[1]) for x in expected}, key=str):
        g = [r for r in good if key_of(r)[:2] == k]
        print(f"[LOCALDP-R1] summary eps={k[0]:>4} N={k[1]} n={len(g)} mean host AUROC="
              f"{st.mean(r['mean_host_auroc'] for r in g):.3f} ensemble AUROC={st.mean(r['ensemble_auroc'] for r in g):.3f}",
              flush=True)


if __name__ == "__main__":
    main()
