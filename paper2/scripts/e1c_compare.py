#!/usr/bin/env python3
"""Cross-check of E1c (e1c_R1_gradient_inversion.py) between the Mac (CPU) and Colab (CUDA) runs.

Criterion (fixed before any run): per (state, observation, B, attack) cell, the same qualitative
outcome and |mean best_cos difference| < 0.05. Cells are keyed (arch, attack, state, obs, B); GraphSAGE rows use their
per-node lists.
"Qualitative outcome" was not defined in the plan. The operational rule below was set AFTER both runs existed
(post hoc) and is a descriptive effect-size rule, not an equivalence test:
  MLP cells: exact-identification advantage = mean(exact_id) - mean(ctrl_exact_id); "above" if >= 0.10, "below" if <= -0.10,
             otherwise "near" (a band, no equivalence claim).
  GraphSAGE cells (no exact_id): cosine advantage = mean(best_cos) - mean(ctrl_best_cos) with the same 0.10 bands; reported
             as a separate metric.
The report prints both advantages per cell, so readers can apply another margin.
Input checks: both files have the same arguments, sigmas and host information, one device each (cpu / cuda), no failed
rows. The file's arguments and reference sigmas must equal the reported campaign in value and type (CAMPAIGN, REF_SIGMA: the
exact eps 8 / 4 / 1 noise multipliers), with host information for exactly the campaign seeds; record identifiers must be integers (B >= 1). The complete planned set of cells and (seed, trial)
records is derived from the arguments (states random / epoch1 /
trained; MLP analytic: grad, clip and one noisy observation per reference sigma, x batch sizes x 'trials'; IG: grad,
grad_eval and the IG reference sigma, x batch sizes x 'ig_trials'; one host-delta record per state and seed, keyed by that
seed's host size; GraphSAGE analytic: grad, B = 1, x 'trials'), and each file must hold exactly that set, each record
once. Metric arrays: MLP best_cos / ctrl_best_cos finite with B values, exact_id / ctrl_exact_id binary with B values;
GraphSAGE per-node cosines finite with n_nodes values. Any schema error is invalid input (exit 2). Exit 0 if every cell meets the criterion, 1 otherwise, 2 for invalid input.

usage (project root): python paper2/scripts/e1c_compare.py
"""
import json, math, statistics as st, sys
from collections import defaultdict
from pathlib import Path

FILES = {"Mac": ("paper2/results_R1_local/e1c_R1_gradient_inversion.json", "cpu"),
         "Colab": ("paper2/results_R1/e1c_R1_gradient_inversion.json", "cuda")}
TOL, MARGIN = 0.05, 0.10


def fail(msg):
    print("INPUT INVALID:", msg)
    sys.exit(2)


STATES = ("random", "epoch1", "trained")
# The E1c campaign (Mac command): a file's header must match this independently.
CAMPAIGN = {"raw_dir": "data/raw/ras_eval", "seeds": [7, 42, 123], "fold": 0, "batch_sizes": [1, 2, 4, 8, 16, 64],
            "trials": 20, "ig_trials": 5, "ig_steps": 1000, "ig_lr": 0.01, "ig_sigma_ref_eps": 4.0, "hidden_dim": 128,
            "clip": 1.0}
REF_SIGMA = {"8.0": 0.89447021484375, "4.0": 1.30615234375, "1.0": 3.8671875}   # Opacus PRV calibration of the reported campaign


def same_typed(x, y):
    """Equality that also requires identical types (JSON true is not 1, 0.0 is not 0), recursively."""
    if type(x) is not type(y):
        return False
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(same_typed(x[k], y[k]) for k in x)
    if isinstance(x, list):
        return len(x) == len(y) and all(same_typed(a, b) for a, b in zip(x, y))
    return x == y


def planned(d):
    """Every (arch, attack, state, obs, B) cell and its (seed, trial) set, derived from the campaign arguments."""
    a, sig = d["args"], d["sigmas_by_ref_eps"]
    if not same_typed({k: v for k, v in a.items() if k != "out"}, CAMPAIGN):
        fail(f"campaign arguments differ from the reported campaign (values or types): {a}")
    if not same_typed(sig, REF_SIGMA):
        fail(f"reference sigmas differ from the reported campaign: {sig}")
    if set(d["host_info"]) != {str(x) for x in CAMPAIGN["seeds"]}:
        fail("host information does not cover exactly the campaign seeds")
    sobs = lambda x: f"sigma={x:.4f}"
    seeds = list(a["seeds"])
    cells = {}
    for st_ in STATES:
        for B in a["batch_sizes"]:
            for obs in ["grad", "clip"] + [sobs(v) for v in sig.values()]:
                cells[("mlp", "analytic", st_, obs, B)] = {(sd, t) for sd in seeds for t in range(a["trials"])}
            for obs in ("grad", "grad_eval", sobs(sig[str(float(a["ig_sigma_ref_eps"]))])):
                cells[("mlp", "ig", st_, obs, B)] = {(sd, t) for sd in seeds for t in range(a["ig_trials"])}
        for sd, h in d["host_info"].items():             # accumulate: two seeds may share a host size
            cells.setdefault(("mlp", "analytic_heuristic", st_, "fedavg_host_delta", h["n_host_sessions"]), set()).add(
                (int(sd), None))
        cells[("sage_dense", "analytic", st_, "grad", 1)] = {(sd, t) for sd in seeds for t in range(a["trials"])}
    return cells


def load(side):
    f, dev = FILES[side]
    try:
        d = json.load(open(f))
        if d.get("device") != dev:
            fail(f"{f}: device {d.get('device')} != {dev}")
        if not d.get("rows") or any(r.get("failed") for r in d["rows"]):
            fail(f"{f}: no rows or failed rows")
        plan = planned(d)
        cells = defaultdict(lambda: defaultdict(list))
        seen = defaultdict(list)
        ident = {}
        for r in d["rows"]:
            t_ = r.get("trial")
            if type(r["B"]) is not int or r["B"] < 1 or type(r["seed"]) is not int or not (t_ is None or type(t_) is int):
                fail(f"{f}: non-integer or non-positive record identifiers in {r.get('arch')} {r.get('attack')} row")
            k = (r["arch"], r["attack"], r["state"], r["obs"], r["B"])
            if k not in plan:
                fail(f"{f}: unplanned cell {k}")
            rid = k + (r["seed"], r.get("trial"))
            if rid in ident:
                fail(f"{f}: duplicate row {rid}")
            seen[k].append((r["seed"], r.get("trial")))
            if r["arch"] == "mlp":
                n = r["B"]
                arrs = {x: r[x] for x in ("best_cos", "ctrl_best_cos", "exact_id", "ctrl_exact_id")}
                ok = all(isinstance(v, list) and len(v) == n for v in arrs.values()) and \
                    all(isinstance(x, (int, float)) and math.isfinite(x) for x in arrs["best_cos"] + arrs["ctrl_best_cos"]) and \
                    all(x in (0, 1) and not isinstance(x, float) or x in (0.0, 1.0) for x in arrs["exact_id"] + arrs["ctrl_exact_id"])
            else:
                n = r["n_nodes"]
                arrs = {x: r[x] for x in ("best_cos_per_node", "ctrl_best_cos_per_node")}
                ok = isinstance(n, int) and n > 0 and all(isinstance(v, list) and len(v) == n for v in arrs.values()) and \
                    all(isinstance(x, (int, float)) and math.isfinite(x) for v in arrs.values() for x in v)
            if not ok:
                fail(f"{f}: row {rid} has missing, non-finite, non-binary or wrongly sized metric arrays")
            ident[rid] = n
            c = cells[k]
            if r["arch"] == "mlp":
                c["cos"] += arrs["best_cos"]; c["ccos"] += arrs["ctrl_best_cos"]
                c["ex"] += [float(x) for x in arrs["exact_id"]]; c["cex"] += [float(x) for x in arrs["ctrl_exact_id"]]
            else:
                c["cos"] += arrs["best_cos_per_node"]; c["ccos"] += arrs["ctrl_best_cos_per_node"]
        if set(seen) != set(plan):
            fail(f"{f}: missing cells {sorted(set(plan) - set(seen), key=str)[:3]}")
        for k, want in plan.items():
            if len(seen[k]) != len(want) or set(seen[k]) != want:
                fail(f"{f}: cell {k} does not hold exactly its planned (seed, trial) records")
    except SystemExit:
        raise
    except Exception as ex:                                 # schema errors are invalid input, not a scientific verdict
        fail(f"{f}: malformed input ({ex!r})")
    return d, cells, ident


def advantage(c):
    return st.mean(c["ex"]) - st.mean(c["cex"]) if c["ex"] else st.mean(c["cos"]) - st.mean(c["ccos"])


def outcome(c):
    diff = advantage(c)
    return "above" if diff >= MARGIN else "below" if diff <= -MARGIN else "near"


(dm, M, IM), (dc, C, IC) = load("Mac"), load("Colab")
if IM != IC:
    fail(f"row identities or metric array lengths differ between machines "
         f"(e.g. {sorted(set(IM) ^ set(IC), key=str)[:3] or 'array lengths'})")
for k in ("args", "sigmas_by_ref_eps", "host_info"):
    a, b = dict(dm[k]), dict(dc[k])
    if k == "args":
        a.pop("out", None); b.pop("out", None)
    if a != b:
        fail(f"{k} differ between machines: {a} vs {b}")
if set(M) != set(C):
    fail(f"cell keys differ: {sorted(set(M) ^ set(C))[:5]}")
ok_all, n_bad = True, 0
print(f"{len(M)} cells, {len(IM)} rows per machine; criterion |mean best_cos diff| < {TOL} (planned) and same outcome "
      f"(above / near / below matched control, margin {MARGIN}; POST HOC rule, see docstring). Advantage = exact-ID minus "
      f"control for MLP, best_cos minus control for GraphSAGE (separate metric).")
for k in sorted(M, key=str):
    m, c = M[k], C[k]
    if len(m["cos"]) != len(c["cos"]):
        fail(f"{k}: different numbers of targets")
    dcos = st.mean(c["cos"]) - st.mean(m["cos"])
    om, oc = outcome(m), outcome(c)
    ok = abs(dcos) < TOL and om == oc
    ok_all &= ok
    if not ok:
        n_bad += 1
    print(f"{'OK  ' if ok else 'FAIL'} {k}: best_cos Mac {st.mean(m['cos']):.3f} Colab {st.mean(c['cos']):.3f} "
          f"(diff {dcos:+.3f}) | advantage Mac {advantage(m):+.4f}, Colab {advantage(c):+.4f} "
          f"({'exact-ID' if m['ex'] else 'cosine'}) | outcome Mac {om}, Colab {oc}"
          + (f" | exact Mac {st.mean(m['ex']):.2f} Colab {st.mean(c['ex']):.2f}" if m["ex"] else ""))
print(f"\nOVERALL: {'all cells met the criterion' if ok_all else f'{n_bad} of {len(M)} cells did NOT meet the criterion'}"
      f" (qualitative rule post hoc)")
sys.exit(0 if ok_all else 1)
