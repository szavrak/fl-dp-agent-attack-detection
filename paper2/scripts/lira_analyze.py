#!/usr/bin/env python3
"""A3: LiRA membership inference from the reference models of lira_train.py.

Queries = (input group, label) of the evaluated groups (the always-IN leftover groups are excluded); a group that occurs
with both labels gives two queries sharing one membership bit, so pooled results are query-weighted.
phi = (2y - 1) * (z1 - z0). Each model in turn is the target; the references are all models outside the target's pair
(leave-pair-out), so every query has exactly M/2 - 1 IN and M/2 - 1 OUT references whatever the target's membership:
  online  = log N(phi; mu_in, v_in) - log N(phi; mu_out, v_out); per-query means, global variances pooled within queries
            ("fixed variance", Carlini et al. 2022)
  offline = phi - mu_out (unscaled OUT residual; uses OUT references only)
  global  = phi (confidence threshold, no references)
phi of a query is the mean over its sessions. For the MLP these margins agree within numerical tolerance (checked, 1e-4); for GraphSAGE, groups
merged because their pooled MLP inputs coincide can score differently, and the largest spread is reported.
Reported: pooled ROC over all (target, query) pairs: AUROC, max(TPR - FPR), and at FPR caps 0.1% / 1% / 10% the TPR
with the achieved FPR, false-positive count and the number of targets contributing false positives. These pooled
points are descriptive: the pairs share groups and reference models, and each target alone has 611 negatives (360 among
singletons), so a single false positive of one target already exceeds 0.1% (0.278% among singletons). Also per-target AUROC (mean, sd; descriptive) and
singleton queries (groups of one session) vs larger groups. The excluded (always-IN) groups and sessions are counted in
the output. Cohort controls: the same three attacks run on scores that contain no model output, only how many sessions of OTHER
groups sharing the query's task ("task"), or its task and label ("task+label"), were in the target's training set
(standardised per query); their AUROC shows how much membership the split design alone reveals through task-mates.
Residual cohort effects can contribute to the measured signal: the result is a descriptive membership measurement under
this protocol, not an isolated measure of memorisation. Results are empirical membership measurements; the DP
accountant's guarantee applies to its own training mechanism (record level) and is not restated per group here.

usage (project root): python paper2/scripts/lira_analyze.py <result.json> [<result.json> ...]
"""
import json, math, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lira_train as lt  # noqa: E402
import _pins  # noqa: E402

FPRS = (0.001, 0.01, 0.1)


def load(path, graphs, gids, n, comp, fixed):
    d = json.load(open(path))
    rows = d["results"]
    if any("error" in r for r in rows):
        sys.exit(f"{path}: error rows present")
    for key in ("config", "device", "versions", "source_digest", "universe_fingerprint"):
        if len({json.dumps(r.get(key), sort_keys=True) for r in rows}) != 1:
            sys.exit(f"{path}: rows differ in {key}")
    cfg = rows[0]["config"]
    a = d.get("args", {})                               # the trainer's own arguments must describe the same run
    try:
        want = lt.run_config(SimpleNamespace(**{**a, "eps": "inf" if str(a["eps"]) == "inf" else float(a["eps"])}))
    except (KeyError, TypeError, ValueError, AttributeError):
        sys.exit(f"{path}: saved run arguments missing or malformed")
    if cfg != want:
        sys.exit(f"{path}: row configuration does not match the saved run arguments")
    if rows[0]["universe_fingerprint"] != lt.universe_fingerprint(graphs, gids):
        sys.exit(f"{path}: universe (session order or groups) differs from the current cache")
    M = cfg["models"]
    if M < 8 or M % 2:
        sys.exit(f"{path}: {M} models; leave-pair-out needs >= 8")
    if sorted(r["model_id"] for r in rows) != list(range(M)):
        sys.exit(f"{path}: models present {len(rows)} of {M} (or duplicates)")
    rows.sort(key=lambda r: r["model_id"])
    if rows[0]["device"] not in ("cpu", "cuda"):
        sys.exit(f"{path}: device {rows[0]['device']!r} not recorded")
    if cfg.get("run_format") != "LiRA-R1v3" or cfg.get("class_min") != lt.CLASS_MIN:
        sys.exit(f"{path}: produced by another version of the split design")
    IN = np.array([lt.in_groups(m, n, comp, fixed) for m in range(M)])
    prod = {k: rows[0][k] for k in ("device", "versions", "source_digest", "universe_fingerprint")}
    n_tr = {r["n_train"] for r in rows}
    L = int(np.ceil(n_tr.pop() / cfg["batch_size"])) if len(n_tr) == 1 else sys.exit(f"{path}: training sizes differ")
    if cfg["eps"] != "inf" and int(1 / (1 / L)) != L:   # same rule the trainer applies before training
        sys.exit(f"{path}: Opacus draws {int(1 / (1 / L))} batches per epoch but calibrated for {L}")
    for r in rows:
        m = r["model_id"]
        if not lt.row_ok(r, cfg, prod, lt.expected_row(m, cfg, gids, n, comp, fixed), len(graphs)):
            sys.exit(f"{path}: model {m} provenance, split, schedule or sigma/epsilon does not check out")
    Z = np.array([r["margins"] for r in rows], dtype=np.float64)
    if Z.shape != (M, len(graphs)) or not np.all(np.isfinite(Z)):
        sys.exit(f"{path}: margin matrix {Z.shape} malformed")
    return rows, cfg, Z, IN


def capped(y, s, t, alpha):
    fpr, tpr, thr = roc_curve(y, s, drop_intermediate=False)
    i = int(np.where(fpr <= alpha)[0][-1])            # fpr is non-decreasing: last admissible point has max TPR
    sel = s >= thr[i]
    fp = sel & (y == 0)
    return {"tpr": float(tpr[i]), "fpr": float(fpr[i]), "fp": int(fp.sum()), "fp_targets": int(len(set(t[fp])))}


def metrics(y, s, t):
    fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
    neg_per_t = [int(((t == k) & (y == 0)).sum()) for k in np.unique(t)]
    out = {"auroc": float(roc_auc_score(y, s)), "adv": float((tpr - fpr).max()), "n_pos": int(y.sum()),
           "n_neg": int((1 - y).sum()), "neg_per_target": [min(neg_per_t), max(neg_per_t)]}
    out.update({f"at{a}": capped(y, s, t, a) for a in FPRS})
    return out


def analyse(path, graphs, gids, n, comp, fixed):
    rows, cfg, Z, IN = load(path, graphs, gids, n, comp, fixed)
    y = np.array([int(g.y.item()) for g in graphs])
    queries = sorted({(int(g), int(l)) for g, l in zip(gids, y) if not fixed[g]})
    sess = {q: np.where((gids == q[0]) & (y == q[1]))[0] for q in queries}
    spread = max(float(np.ptp(Z[:, idx], axis=1).max()) for idx in sess.values())
    if cfg["arch"] == "mlp" and spread > 1e-4:     # merged MLP inputs are identical, so margins must be too
        sys.exit(f"{path}: indistinguishable inputs got different margins (max spread {spread:.2e})")
    qg = np.array([q[0] for q in queries])
    sign = np.array([2 * q[1] - 1 for q in queries], dtype=np.float64)
    single = np.array([np.sum(gids == q[0]) == 1 for q in queries])
    PHI = np.stack([Z[:, sess[q]].mean(1) for q in queries], axis=1) * sign     # M x queries (query mean; see spread)
    MEM = IN[:, qg]
    M, Q = PHI.shape
    S = score_all(PHI, MEM)
    task = np.array([g.task_id for g in graphs])
    sess_in = IN[:, gids]
    prox, prox_l = np.zeros((M, Q)), np.zeros((M, Q))
    for qi, q in enumerate(queries):
        mates = np.isin(task, list(set(task[gids == q[0]]))) & (gids != q[0])
        prox[:, qi] = sess_in[:, mates].sum(1)
        prox_l[:, qi] = sess_in[:, mates & (y == q[1])].sum(1)
    S_ctrl = {c: score_all((v - v.mean(0)) / np.where(v.std(0) > 0, v.std(0), 1), MEM)
              for c, v in (("task", prox), ("task+label", prox_l))}
    Y = MEM.astype(int).ravel()                         # target-major, matches the concatenation in score_all
    T = np.repeat(np.arange(M), Q)
    SG = np.tile(single, M)
    sig = [r["sigma"] for r in rows if r["sigma"] is not None]
    res = {"file": str(path), "config": cfg, "models": M, "queries": Q, "singleton_queries": int(single.sum()),
           "excluded_groups": int(fixed.sum()), "excluded_sessions": int(fixed[gids].sum()),
           "excluded_mixed_label_groups": int(sum(1 for j in range(n) if fixed[j] and len(set(y[gids == j])) > 1)),
           "sigma": [min(sig), max(sig)] if sig else None,
           "achieved_eps_max": max((r["achieved_epsilon"] or 0) for r in rows) or None,
           "utility_out_auroc_mean": float(np.mean([roc_auc_score(y[~IN[m][gids]], Z[m][~IN[m][gids]])
                                                     for m in range(M)])),      # recomputed from margins and masks
           "n_train": sorted({r["n_train"] for r in rows}), "max_within_query_margin_spread": spread}
    for name in S:
        s = S[name]
        if s is None:
            res[name] = "degenerate (zero fitted variance)"
            continue
        per_t = [roc_auc_score(Y[T == k], s[T == k]) for k in range(M)]
        res[name] = {"all": metrics(Y, s, T), "singleton": metrics(Y[SG], s[SG], T[SG]),
                     "group>1": metrics(Y[~SG], s[~SG], T[~SG]),
                     "per_target_auroc": [float(np.mean(per_t)), float(np.std(per_t))]}
        res["cohort_control_" + name] = {
            f"{c} {part}": (float(roc_auc_score(Y[sel], S_ctrl[c][name][sel])) if S_ctrl[c][name] is not None else None)
            for c in S_ctrl for part, sel in (("all", np.ones_like(SG)), ("singleton", SG), ("group>1", ~SG))}
    return res


def score_all(PHI, MEM):
    """online / offline / global scores for every (target, query), leave-pair-out references; target-major order."""
    M, Q = PHI.shape
    S = {"online": [], "offline": [], "global": []}
    for t in range(M):
        ref = np.arange(M) // 2 != t // 2
        P, I = PHI[ref], MEM[ref]
        mu_in = (P * I).sum(0) / I.sum(0)
        mu_out = (P * ~I).sum(0) / (~I).sum(0)
        v_in = (((P - mu_in) ** 2) * I).sum() / (I.sum() - Q)
        v_out = (((P - mu_out) ** 2) * ~I).sum() / ((~I).sum() - Q)
        phi = PHI[t]
        if v_in <= 0 or v_out <= 0:
            S["online"].append(np.full(Q, np.nan)); S["offline"].append(phi - mu_out); S["global"].append(phi)
            continue
        S["online"].append((-(phi - mu_in) ** 2 / (2 * v_in) - 0.5 * math.log(v_in))
                           - (-(phi - mu_out) ** 2 / (2 * v_out) - 0.5 * math.log(v_out)))
        S["offline"].append(phi - mu_out)
        S["global"].append(phi)
    out = {k: np.concatenate(v) for k, v in S.items()}
    if not np.all(np.isfinite(out["online"])):
        out["online"] = None                            # a zero variance makes the Gaussian fit degenerate
    return out


def main():
    from _cache import cached_encode
    _pins.check_inputs("data/raw/ras_eval", "content", True)
    graphs, _, _ = cached_encode("data/raw/ras_eval", "content", True)
    gids, n, comp, fixed = lt.design(graphs)
    allres = []
    for f in sys.argv[1:]:
        r = analyse(Path(f), graphs, gids, n, comp, fixed)
        allres.append(r)
        c = r["config"]
        print(f"\n== {c['arch']} eps={c['eps']}  M={r['models']} queries={r['queries']} (singletons {r['singleton_queries']}) "
              f"sigma={r['sigma']} eps_max={r['achieved_eps_max']} n_train {r['n_train']} "
              f"OUT-utility AUROC {r['utility_out_auroc_mean']:.3f}   [pooled ROC points are descriptive, query-weighted]\n"
              f"  excluded (IN for every model, not scored): {r['excluded_groups']} groups, {r['excluded_sessions']} of "
              f"{len(gids)} sessions ({100 * r['excluded_sessions'] / len(gids):.1f}%), incl. {r['excluded_mixed_label_groups']} "
              f"mixed-label groups")
        for name in ("online", "offline", "global"):
            if isinstance(r[name], str):
                print(f"  {name:7s} {r[name]}")
                continue
            for part in ("all", "singleton", "group>1"):
                m = r[name][part]
                print(f"  {name:7s} {part:9s} AUROC {m['auroc']:.3f} adv {m['adv']:.3f} | " + " | ".join(
                    f"FPR<={a:g}: TPR {m[f'at{a}']['tpr']:.4f} (FPR {m[f'at{a}']['fpr']:.4f}, FP {m[f'at{a}']['fp']} "
                    f"from {m[f'at{a}']['fp_targets']} targets)" for a in FPRS)
                      + f"  [pos {m['n_pos']}, neg {m['n_neg']}, neg/target {m['neg_per_target']}]")
            print(f"  {name:7s} per-target AUROC {r[name]['per_target_auroc'][0]:.3f} sd {r[name]['per_target_auroc'][1]:.3f}"
                  f" | cohort control (no model output) AUROC " + " ".join(
                      f"{k} {v:.3f}" if v is not None else f"{k} n/a" for k, v in r["cohort_control_" + name].items()))
    out = Path(sys.argv[1]).parent / "lira_summary.json"
    json.dump(allres, open(out, "w"), indent=1)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
