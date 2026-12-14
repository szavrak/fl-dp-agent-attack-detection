#!/usr/bin/env python3
"""Local-only + DP WITH validation scores, for selecting the local-DP schedule on validation exactly as the
FL schedule was selected (grid at eps 4, N 4).

Training is local_only_dp_R1.run_one unchanged: every host trains alone under FL's per-host DP-SGD. After
training, each host's final model (its weights rebuilt into a fresh model of the same architecture, evaluation mode) also
scores the pooled per-host validation cohort, i.e. FL's per_host validation cohort: the union, in host order, of the
held-out sessions of every host with training data. FL selects on its final global model's AUROC on this same cohort.
Each row = the local_only_dp_R1 row plus: val_session_idx, val_labels, host_val_scores, host_val_aurocs,
mean_host_val_auroc, ensemble_val_scores (host probabilities averaged), ensemble_val_auroc. Validation scoring happens
after test scoring and uses no random numbers, so the test fields equal local_only_dp_R1's for the same run.
valid_row = local_only_dp_R1.valid_row on the row with its base configuration (all its training, split, DP and test
checks) plus type-strict validation identity and labels, scores in [0, 1] of the right shapes, and every validation AUROC
recomputed from the saved scores (ensemble exactly, as local_only_R1 does for test).
Privacy: as local_only_dp_R1 (accounted per-host PRV bound for the trained models, privacy unit one training session
within a host); validation sessions are held out of training; the selection itself is not privacy-accounted (as for FL).
One budget per run and output folder; the same pre-training checks as local_only_dp_R1 (existing rows must belong to
the requested grid; Opacus calibration steps = executed steps). Exit 1 if the grid is incomplete or inconsistent.

usage (project root): python paper2/scripts/local_only_dp_val_R1.py --pooled --target-epsilons 4 --n-hosts 4 \
    --seeds 7 42 123 --lr 0.003 --rounds 100 --out paper2/results_R1_local/local_only_dp_grid/lr3e-3_e100/eps4
"""
import collections, math, statistics as st, sys, time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fl_R1 as FL  # noqa: E402
import local_only_dp_R1 as LD  # noqa: E402
import _pins  # noqa: E402
from _cache import cached_encode  # noqa: E402
from _splits import federated_split  # noqa: E402
from _resume import save_results  # noqa: E402

SOURCES = [Path(__file__).resolve()] + list(LD.SOURCES)
parse_args, budget, key_of, same_json = LD.parse_args, LD.budget, LD.key_of, LD.same_json


def run_config(a):
    cfg = LD.run_config(a)
    cfg["run_format"] = "R1localdpval_v1"
    return cfg


def val_ids_of(per_host):
    return [i for ht, hv in per_host if len(ht) for i in hv]


def run_one(a, target_eps, n_hosts, seed, fold, per_host, te, graphs, in_dim, device):
    row, states = LD.run_one(a, target_eps, n_hosts, seed, fold, per_host, te, graphs, in_dim, device,
                             return_states=True)
    val_graphs = [graphs[i] for i in val_ids_of(per_host)]
    scored = []
    for _, state in states:                                         # host order, as in the row
        m = FL.build_model(a.arch, in_dim, a.hidden_dim).to(device)
        FL.load_state(m, state, device)
        scored.append(FL.score(m, val_graphs, a.batch_size, device))
    labels = scored[0][1]
    if any(vl != labels for _, vl in scored):
        raise RuntimeError("hosts scored different validation label orders")
    hv = [vp for vp, _ in scored]
    ens = np.mean(hv, axis=0).tolist()
    hau = [float(roc_auc_score(labels, vp)) for vp in hv]
    row.update({"val_session_idx": [int(g.session_idx) for g in val_graphs], "val_labels": labels,
                "host_val_scores": hv, "host_val_aurocs": hau, "mean_host_val_auroc": float(st.mean(hau)),
                "ensemble_val_scores": ens, "ensemble_val_auroc": float(roc_auc_score(labels, ens))})
    return row


def valid_row(r, a, exp, label_of, producer):
    """local_only_dp_R1.valid_row (base config) plus the validation fields."""
    try:
        if not isinstance(r, dict) or "error" in r or not same_json(r.get("config"), run_config(a)):
            return False
        if not LD.valid_row(dict(r, config=LD.run_config(a)), a, exp, label_of, producer):
            return False
        nh, vids = len(exp["base"]["host_ids"]), exp["val_session_idx"]
        lab = [label_of[i] for i in vids]
        if not (same_json(r.get("val_session_idx"), vids) and same_json(r.get("val_labels"), lab)
                and len(set(lab)) == 2):
            return False
        S, E = r["host_val_scores"], r["ensemble_val_scores"]
        prob = lambda v: type(v) is float and math.isfinite(v) and 0.0 <= v <= 1.0
        if not (isinstance(S, list) and len(S) == nh and all(isinstance(x, list) and len(x) == len(lab) for x in S)
                and all(prob(v) for x in S for v in x) and isinstance(E, list) and len(E) == len(lab)
                and all(prob(v) for v in E) and isinstance(r["host_val_aurocs"], list)
                and len(r["host_val_aurocs"]) == nh and all(prob(v) for v in r["host_val_aurocs"])
                and prob(r["mean_host_val_auroc"]) and prob(r["ensemble_val_auroc"])):
            return False
        au = [roc_auc_score(lab, x) for x in S]
        ens = np.mean(S, axis=0)
        return (all(abs(x - y) <= 1e-9 for x, y in zip(au, r["host_val_aurocs"]))
                and abs(st.mean(au) - r["mean_host_val_auroc"]) <= 1e-9
                and np.allclose(ens, E, rtol=0.0, atol=1e-12)
                and roc_auc_score(lab, ens) == r["ensemble_val_auroc"]
                and roc_auc_score(lab, E) == r["ensemble_val_auroc"])
    except (KeyError, TypeError, ValueError, IndexError, OverflowError, ZeroDivisionError):
        return False


def main():
    a = parse_args()
    if not a.pooled:
        sys.exit("[LOCALDPVAL-R1] --pooled is required")
    if a.rounds < 1 or a.local_epochs < 1 or not 0 < a.val_frac < 1:
        sys.exit("[LOCALDPVAL-R1] --rounds and --local-epochs must be >= 1 and --val-frac in (0, 1)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    import opacus, torch_geometric
    versions = {"torch": torch.__version__, "opacus": opacus.__version__, "torch_geometric": torch_geometric.__version__}
    _pins.check_inputs(a.raw_dir, a.mode, a.pooled)
    if any(versions[k] != v for k, v in _pins.PINS.items()):
        sys.exit(f"[LOCALDPVAL-R1] library versions {versions} violate the pins {_pins.PINS}")
    producer = {"device": device.type, "versions": versions, "source_digest": _pins.source_digest(SOURCES)}
    graphs, _, in_dim = cached_encode(a.raw_dir, a.mode, a.pooled)
    task_ids = np.array([g.task_id for g in graphs])
    label_of = {int(g.session_idx): int(g.y.item()) for g in graphs}
    out = Path(a.out) / f"local_only_dp_val_R1_{a.arch}_{a.partition}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = run_config(a)
    _pins.acquire_lock(out)
    existing = _pins.read_results(out)
    foreign_dev = {r.get("device") for r in existing if isinstance(r, dict) and r.get("device") not in (None, device.type)}
    if foreign_dev:
        sys.exit(f"[LOCALDPVAL-R1] {out} holds rows produced on {sorted(foreign_dev)}, this run is on {device.type}")
    rows = list(existing)
    last_saved = list(existing)
    jobs, expected = [], {}
    for e in [FL.parse_eps(x) for x in a.target_epsilons]:
        for n in a.n_hosts:
            for seed in a.seeds:
                for fold, per_host, te in federated_split(task_ids, a.folds, n, a.val_frac, seed, partition=a.partition):
                    key = (str(FL.eps_label(e)), n, seed, fold)
                    hx = FL.host_expect(per_host, a, e)
                    if e not in ("clip", float("inf")) and any(
                            int(a.rounds * a.local_epochs / (1 / L)) != a.rounds * a.local_epochs * L
                            for L in hx["host_steps_per_epoch"]):
                        sys.exit(f"[LOCALDPVAL-R1] split {(e, n, seed, fold)}: Opacus would calibrate for a different "
                                 "total step count than the run executes; choose another schedule")
                    vids = [int(graphs[i].session_idx) for i in val_ids_of(per_host)]
                    if len({label_of[i] for i in vids}) < 2:
                        sys.exit(f"[LOCALDPVAL-R1] split {key}: pooled validation cohort lacks one of the classes")
                    expected[key] = {"base": {"split_fingerprint": FL.fingerprint(graphs, per_host, te),
                                              "n_test": len(te),
                                              "test_session_idx": [int(graphs[i].session_idx) for i in te],
                                              "host_ids": hx["host_ids"], "host_sizes": hx["host_sizes"]},
                                     "host_steps_per_epoch": hx["host_steps_per_epoch"], "val_session_idx": vids}
                    jobs.append((key, e, per_host, te))
    foreign = [r for r in existing if not (isinstance(r, dict) and same_json(r.get("config"), cfg)
                                           and key_of(r) in expected)]
    if foreign:
        sys.exit(f"[LOCALDPVAL-R1] {out} holds {len(foreign)} rows outside the requested grid (other recipe, budget, "
                 "N, seed, fold or a malformed key); use one output folder per budget and recipe")
    # every requested split and schedule has been checked above; nothing is trained or written before this point
    any_run = False
    for key, e, per_host, te in jobs:
        ok = [r for r in rows if r.get("config") == cfg and key_of(r) == key
              and valid_row(r, a, expected[key], label_of, producer)]
        if len(ok) == 1 or (ok and all(x["host_test_scores"] == ok[0]["host_test_scores"] for x in ok)):
            rows = [r for r in rows if r is ok[0] or not (r.get("config") == cfg and key_of(r) == key)]
            continue
        rows = [r for r in rows if not (r.get("config") == cfg and key_of(r) == key)]
        t0 = time.time()
        try:
            r = run_one(a, e, *key[1:], per_host, te, graphs, in_dim, device)
            r.update({"config": cfg, **producer, "split_fingerprint": expected[key]["base"]["split_fingerprint"],
                      "wallclock_s": round(time.time() - t0, 1)})
            print(f"[LOCALDPVAL-R1] eps={key[0]:>4} N={key[1]} seed={key[2]} fold={key[3]} test mean host "
                  f"{r['mean_host_auroc']:.3f} ensemble {r['ensemble_auroc']:.3f} | val mean host "
                  f"{r['mean_host_val_auroc']:.3f} ensemble {r['ensemble_val_auroc']:.3f} ({r['wallclock_s']}s)", flush=True)
        except Exception as ex:
            r = {"target_epsilon": key[0] if key[0] in ("inf", "clip") else e, "n_hosts": key[1], "seed": key[2],
                 "fold": key[3], "config": cfg, "error": repr(ex)}
            print(f"[LOCALDPVAL-R1] FAIL {key}: {ex!r}", flush=True)
        rows.append(r)
        any_run = True
        save_results(out, a, rows)
        last_saved = list(rows)
    if [id(r) for r in rows] != [id(r) for r in last_saved]:
        save_results(out, a, rows)
        any_run = True
    mine = [r for r in rows if r.get("config") == cfg and key_of(r) in expected]
    good = [r for r in mine if valid_row(r, a, expected[key_of(r)], label_of, producer)]
    got, want = collections.Counter(key_of(r) for r in good), collections.Counter(expected.keys())
    print(f"[LOCALDPVAL-R1] {'wrote' if any_run else 'unchanged'} {out}; check: {sum(got.values())} valid for "
          f"{sum(want.values())} requested, missing={sum((want - got).values())}, invalid={len(mine) - len(good)}",
          flush=True)
    if want != got or len(mine) != len(good):
        sys.exit("[LOCALDPVAL-R1] INCOMPLETE OR INCONSISTENT RESULTS")
    for k in sorted({(x[0], x[1]) for x in expected}, key=str):
        g = [r for r in good if key_of(r)[:2] == k]
        print(f"[LOCALDPVAL-R1] summary eps={k[0]:>4} N={k[1]} n={len(g)} test mean host "
              f"{st.mean(r['mean_host_auroc'] for r in g):.3f} ensemble {st.mean(r['ensemble_auroc'] for r in g):.3f} | "
              f"val mean host {st.mean(r['mean_host_val_auroc'] for r in g):.3f} ensemble "
              f"{st.mean(r['ensemble_val_auroc'] for r in g):.3f}", flush=True)


if __name__ == "__main__":
    main()
