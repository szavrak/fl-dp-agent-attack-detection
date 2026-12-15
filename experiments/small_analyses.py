#!/usr/bin/env python3
"""Four small analyses on the Mac results (analysis only; nothing is trained).

(A) E5 convergence: per-round validation AUROC traces of the E5 runs (FL, MLP, N = 8, lr 1e-3, 50 rounds x 1
    local epoch, common validation cohort; task vs random partition; eps inf / 8 / 4). Per (partition, eps): mean trace
    over the 15 runs (the common cohort holds sessions of TRAINING tasks, so this shows a within-training-task validation
    plateau over the 50 observed rounds; the outer test is scored only at round 50); first round from which the mean trace stays within 0.01 of its round-50 value; largest change of
    the mean trace over rounds 41-50. Random - task difference per round (paired on seed and fold; seed-blocked 95% CI,
    df 2, pointwise) at rounds 5, 10, 20, 30, 40, 50, and (descriptive) the first round from which the sign of the mean
    difference never changes through round 50. Writes the mean traces (and the seed-level CI of the difference) to CSV and
    a PNG preview (bands = +-1 sample SD over the 15 runs).
(B) DP cost vs federation cost, MLP, lr 1e-3, 50 epochs / rounds, task partition, per (seed, fold) on identical
    outer-test sessions. c = centralized (E2), f = FL with N hosts (E4 / N8 / N16):
      DP cost centralized   c_inf - c_eps        federation cost without DP   c_inf - f_inf
      DP cost within FL     f_inf - f_eps        federation cost under DP     c_eps - f_eps
    Order-specific contrasts, each A - B with CI_seed (pointwise, 3 seed means, these frozen folds):
      DP first:         (c_inf - c_eps) - (c_eps - f_eps)    DP cost, then the federation cost added under DP
      federation first: (f_inf - f_eps) - (c_inf - f_inf)    DP cost within FL vs the federation cost without DP
    and their average f_inf - c_eps (= DP cost centralized - federation cost without DP). "DP cost" includes clipping,
    Poisson sampling and noise; "federation cost" includes the change from a centralized to per-host validation holdout
    (outer-test sessions are identical and paired).
(C) C3 check: decomposition of the full-minus-unseen AUROC gap (under DP the unseen-content AUROC is mostly higher). Same weighting as the
    C3 result of contrasts.py (each of the 15 runs weighs equally). Per run, seen = content group occurs in the model's training sessions
    (contrasts mask). Per run: full AUROC = w * A(all benign vs seen attacked) + (1 - w) * A(all benign vs unseen
    attacked), w = seen-attacked share of benign-attacked pairs (checked to 1e-9); the run's gap full - unseen splits into
    attacked side  full - A(all benign vs unseen attacked)                (removing seen attacked sessions) and
    benign side    A(all benign vs unseen attacked) - A(unseen benign vs unseen attacked)   (removing seen benign).
    Printed: means over the 15 runs. Also full and unseen AUROC per fold (mean over 3 seeds).
(D) O1: outer-fold content overlap on the frozen folds: per fold, test sessions whose content group (lira_train
    .content_groups) occurs in the other four folds, by label, and how many of them have a duplicate in the other four folds of
    the opposite label only / both labels / the same label only (detector-input grouping; the four-fold pool includes
    inner-validation sessions, so this is not the model's training set); plus the size (number of tool calls) of seen vs unseen
    attacked sessions.

Rows are loaded with the validating loaders of contrasts.py (E2 load_e2, E4 / E5 load_fl: config, split, fingerprint,
labels, stored AUROC from saved scores, sigma calibration, library pins). N = 8 / 16 FL rows (fl_E4_N{8,16}/eps*/) are
validated like contrasts.load_fl (fedavg.valid_row against the split recomputed from the frozen folds for the row's seed and
fold: config, fingerprint, cohorts, host roster, sizes, steps, per-round trace, DP fields and final per-host epsilon
replay, labels, AUROC from the saved scores; host sigmas equal to the calibration for the budget; library pins; device),
plus: seed/fold grid complete and unique, test sessions in the E2 order, one source digest per file equal to E4's and their cell
means must reproduce table (1) of FL_curves_mac.txt to 3 decimals.

usage (project root): USE_TF=0 TRANSFORMERS_NO_TF=1 python experiments/small_analyses.py OUT_DIR
Five seeds: ... small_analyses.py OUT_DIR --five-seed FLCURVES_5SEED_REPORT
  reads results_5seeds (experiments/merge_seeds.py) with seeds 7, 42, 123, 456, 789 (contrasts --root/--seeds);
  the cell means are checked against table (1) of the given five-seed fl_curves.py --five-seed report instead of the
  three-seed constants below. CIs then use the five seed means (df 4); "15 runs" below reads "25 runs". Section (B) then
  also prints, for exactly its 30 DP-first and federation-first contrasts (2 orders x N 4, 8, 16 x 5 budgets), the
  two-sided seed-level t-test p-values at full precision and their Holm adjustment across those 30 (family-wise 5%).
All-E5-budgets (opt-in): ... small_analyses.py OUT_DIR --five-seed FLCURVES_5SEED_REPORT --e5-all
  as the five-seed mode but reads results_e5full (experiments/merge_e5_budgets.py, via contrasts --e5-all); E5 is
  then expected to hold all seven budgets and section (A) reports / plots all seven (inf, clip, 8, 4, 2, 1, 0.5).
  Sections (B), (C), (D) use no E5 rows and are unchanged. Without it nothing changes.
"""
import json, math, statistics as st, sys
from pathlib import Path

_USAGE = "usage: small_analyses.py OUT_DIR [--five-seed FLCURVES_5SEED_REPORT [--e5-all]]"
_a = sys.argv[1:]
if len(_a) == 1 and not _a[0].startswith("-"):
    OUT, FIVE, FLC5, E5ALL = Path(_a[0]), False, None, False
elif len(_a) in (3, 4) and not _a[0].startswith("-") and _a[1] == "--five-seed" and not _a[2].startswith("-"):
    OUT, FIVE, FLC5 = Path(_a[0]), True, Path(_a[2])
    E5ALL = len(_a) == 4 and _a[3] == "--e5-all"
    if len(_a) == 4 and not E5ALL:              # a fourth argument may only be the exact --e5-all flag
        sys.exit(_USAGE)
else:
    sys.exit(_USAGE)
_FIVE_ROOT = "results_e5full" if E5ALL else "results_5seeds"
sys.argv = [sys.argv[0]] + ((["--root", _FIVE_ROOT, "--seeds", "7", "42", "123", "456", "789"]
                             + (["--e5-all"] if E5ALL else [])) if FIVE else [])
# contrasts parses argv at import: its defaults (seeds 7 42 123, both machines) or the five-seed Mac folder
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
import contrasts as C  # noqa: E402

R = C.ROOT / (_FIVE_ROOT if FIVE else "results")
SEEDS, FOLDS = C.SEEDS, tuple(C.FOLDS)
E5_EPS = ("inf", "clip", "8.0", "4.0", "2.0", "1.0", "0.5") if E5ALL else ("inf", "8.0", "4.0")
OUT.mkdir(parents=True, exist_ok=True)
FLCURVES_N = {   # table (1) of FL_curves_mac.txt, original recipe (lr 1e-3 / 50 rounds), MLP, task partition
    8: {"inf": 0.867, "8.0": 0.622, "4.0": 0.617, "2.0": 0.615, "1.0": 0.610, "0.5": 0.605},
    16: {"inf": 0.798, "8.0": 0.609, "4.0": 0.606, "2.0": 0.606, "1.0": 0.604, "0.5": 0.597}}
FLCURVES_4 = {"inf": 0.899, "8.0": 0.635, "4.0": 0.628, "2.0": 0.616, "1.0": 0.613, "0.5": 0.602}
DP_EPS = ("8.0", "4.0", "2.0", "1.0", "0.5")
NRUNS = len(SEEDS) * len(FOLDS)
if FIVE:                                         # table (1) of the five-seed fl_curves report replaces the constants
    _cols, _tab = None, {}
    for _line in FLC5.read_text().splitlines():
        _t = _line.split()
        if len(_t) >= 3 and _t[0] == "N" and _t[1] == "recipe":
            _cols = _t[2:]
        elif _cols and len(_t) == len(_cols) + 2 and _t[1] == "original" and _t[0] in ("4", "8", "16"):
            _tab[int(_t[0])] = dict(zip(_cols, map(float, _t[2:])))
    _lab = {"inf": "inf", "8.0": "8", "4.0": "4", "2.0": "2", "1.0": "1", "0.5": "0.5"}
    if set(_tab) != {4, 8, 16} or "(1) Mean outer-test AUROC (25 runs)" not in FLC5.read_text():
        sys.exit(f"{FLC5}: not a five-seed fl_curves report with table (1) for N = 4, 8, 16")
    FLCURVES_4 = {e: _tab[4][l] for e, l in _lab.items()}
    FLCURVES_N = {n: {e: _tab[n][l] for e, l in _lab.items()} for n in (8, 16)}


def ci_seed(per):
    """per: {(seed, fold): value} complete -> mean, seed means, 95% t CI over seed means, n > 0"""
    if set(per) != {(s, f) for s in SEEDS for f in FOLDS} or any(not math.isfinite(v) for v in per.values()):
        sys.exit("incomplete or non-finite paired values")
    sm = [st.mean(per[(s, f)] for f in FOLDS) for s in SEEDS]
    ci = stats.ttest_1samp(sm, 0).confidence_interval(0.95)
    return st.mean(per.values()), sm, (ci.low, ci.high), sum(v > 1e-12 for v in per.values())


def fmt(label, res):
    m, sm, (lo, hi), w = res
    p = 4 if min(abs(lo), abs(hi)) <= 0.001 else 3        # article: a bound within 0.001 of zero gets four decimals
    return (f"{label:58s} {m:+.3f}  seeds " + " ".join(f"{x:+.3f}" for x in sm)
            + f"  CI_seed [{lo:+.{p}f}, {hi:+.{p}f}]  A>B {w}/{len(SEEDS) * len(FOLDS)}")


# ---------------------------------------------------------------- loading (Mac only)
E2 = {a: C.cells(C.load_e2(R / f"e2_dp_{f}_content.json", a, "cpu")) for a, f in (("mlp", "mlp"), ("sage_dense", "sage_dense"))}
E4 = {a: C.cells(C.load_fl(R / f"fl_E4/fl_{a}_task.json", a, "task", 4, False, "cpu")) for a in ("mlp", "sage_dense")}
E5RAW = {p: json.load(open(R / f"fl_E5/fl_mlp_{p}.json"))["results"] for p in ("task", "random")}   # parsed once
E5 = {p: C.cells(C.load_fl(R / f"fl_E5/fl_mlp_{p}.json", "mlp", p, 8, True, "cpu", res=E5RAW[p])) for p in ("task", "random")}
for name, cs in [("E2 mlp", E2["mlp"]), ("E2 sage", E2["sage_dense"]), ("E4 mlp", E4["mlp"]), ("E4 sage", E4["sage_dense"])]:
    if set(cs) != set(C.EPS):
        sys.exit(f"{name}: incomplete cells {sorted(cs)}")
for p in E5:
    if set(E5[p]) != set(E5_EPS):
        sys.exit(f"E5 {p}: incomplete cells")
if E5ALL:                                        # before any filtering: exactly one row per (budget, seed, fold), no errors
    want5 = {(e, s, f) for e in E5_EPS for s in SEEDS for f in FOLDS}
    for p in ("task", "random"):
        keys = C.e5_raw_keys(R / f"fl_E5/fl_mlp_{p}.json", E5RAW[p])   # exact encodings, integer keys, no error row
        if len(keys) != 175 or len(set(keys)) != 175 or set(keys) != want5:
            sys.exit(f"E5 {p}: expected exactly 175 rows, one per (budget, seed, fold); got {len(keys)}")
for e, v in FLCURVES_4.items():                  # E4 N=4 MLP as loaded here = FL_curves table (1)
    if round(st.mean(r["auroc"] for r in E4["mlp"][e].values()), 3) != v:
        sys.exit(f"E4 N=4 eps {e}: mean differs from FL_curves table (1)")

# E2 test order per (seed, fold): the FL test sessions must be the same sessions in the same order
TE = {k: r["_te"] for k, r in E2["mlp"]["inf"].items()}
digest4 = {r["source_digest"] for r in json.load(open(R / "fl_E4/fl_mlp_task.json"))["results"] if "error" not in r}
if len(digest4) != 1:
    sys.exit("E4 file carries more than one source digest")
from types import SimpleNamespace  # noqa: E402
ROW_ARGS = SimpleNamespace(arch="mlp", mode="content", raw_dir="data/raw/ras_eval", pooled=True, partition="task",
                           rounds=50, local_epochs=1, batch_size=64, lr=1e-3, hidden_dim=128, folds=5, val_frac=0.1,
                           delta=1e-5, max_grad_norm=1.0, accountant="prv", eps_every=5, val_cohort="per_host")
ROW_CFG = C.fedavg.run_config(ROW_ARGS)
LABEL_OF = {int(g.session_idx): int(g.y.item()) for g in C.graphs}
FP, SPL = {}, {}                                  # (n, seed, fold) -> recomputed split fingerprint / (per_host, test)
for _n in (8, 16):
    for _s in SEEDS:
        for _fo, _ph, _te in C.federated_split(C.task_ids, 5, _n, 0.1, _s, partition="task"):
            FP[(_n, _s, _fo)] = C.fedavg.fingerprint(C.graphs, _ph, _te)
            SPL[(_n, _s, _fo)] = (_ph, _te)


def load_fl_n(n):
    """lighter loader for the N = 8 / 16 planned FL rows -> {eps: {(seed, fold): auroc}}"""
    out = {}
    for e in ("inf",) + DP_EPS:
        lab = {"inf": "inf", "8.0": "8", "4.0": "4", "2.0": "2", "1.0": "1", "0.5": "0.5"}[e]
        d = json.load(open(R / f"fl_E4_N{n}/eps{lab}/fl_mlp_task.json"))
        rows = [r for r in d["results"] if "error" not in r]
        if len(rows) != len(d["results"]) or len(rows) != NRUNS:
            sys.exit(f"N={n} eps {e}: expected exactly {NRUNS} rows without errors")
        if {r["source_digest"] for r in rows} != digest4:
            sys.exit(f"N={n} eps {e}: source digest differs from E4")
        cell = {}
        for r in rows:
            cfg = r["config"]
            if cfg != ROW_CFG or r["n_hosts"] != n or r["device"] != "cpu" or \
                    any((r.get("versions") or {}).get(k) != v for k, v in C._pins.PINS.items()):
                sys.exit(f"N={n} eps {e}: unexpected config, device or library versions")
            if not (isinstance(r.get("auroc"), float) and math.isfinite(r["auroc"])):
                sys.exit(f"N={n} eps {e}: stored AUROC missing or not finite")
            ph, te_s = SPL[(n, r["seed"], r["fold"])]
            ee = C.fedavg.parse_eps(str(r["target_epsilon"]))
            val_ids = [int(C.graphs[i].session_idx) for ht, hv in ph if len(ht) for i in hv]
            exp = {"split_fingerprint": FP[(n, r["seed"], r["fold"])], "n_test": len(te_s), "n_val": len(val_ids),
                   "test_session_idx": [int(C.graphs[i].session_idx) for i in te_s], "val_session_idx": val_ids,
                   **C.fedavg.host_expect(ph, ROW_ARGS, ee)}
            if e != "inf" and r.get("host_sigma") != [C.calibrated_sigma(float(e), n_h, 64, 50) for n_h in exp["host_sizes"]]:
                sys.exit(f"N={n} eps {e}: host sigmas are not the calibration for this budget")
            if not C.fedavg.valid_row(r, ROW_ARGS, exp, LABEL_OF, {"device": "cpu"}):
                sys.exit(f"N={n} eps {e} {(r['seed'], r['fold'])}: unfinished or inconsistent run (fedavg.valid_row)")
            te_ = float("inf") if e == "inf" else float(e)
            if (str(r["target_epsilon"]) != "inf" if e == "inf" else float(r["target_epsilon"]) != te_):
                sys.exit(f"N={n} eps {e}: row budget {r['target_epsilon']}")
            k = (r["seed"], r["fold"])
            if k in cell or k not in TE:
                sys.exit(f"N={n} eps {e}: duplicate or unexpected (seed, fold) {k}")
            if r["split_fingerprint"] != FP[(n, r["seed"], r["fold"])]:
                sys.exit(f"N={n} eps {e} {k}: split fingerprint differs from the frozen-fold split of this seed")
            te = [C.idx_of[s] for s in r["test_session_idx"]]
            if te != TE[k] or r["test_labels"] != C.Y[te].tolist():
                sys.exit(f"N={n} eps {e} {k}: test sessions or labels differ from E2")
            au = roc_auc_score(r["test_labels"], r["test_scores"])
            if abs(au - r["auroc"]) > 1e-9:
                sys.exit(f"N={n} eps {e} {k}: stored AUROC differs from the saved scores")
            cell[k] = au
        if round(st.mean(cell.values()), 3) != FLCURVES_N[n][e]:
            sys.exit(f"N={n} eps {e}: mean {st.mean(cell.values()):.4f} differs from FL_curves table (1)")
        out[e] = cell
    return out


FLN = {4: {e: {k: r["auroc"] for k, r in E4["mlp"][e].items()} for e in ("inf",) + DP_EPS}}
for n in (8, 16):
    FLN[n] = load_fl_n(n)
for e in ("inf",) + DP_EPS:                       # pairing: same test sessions in the same order
    for k, r in E4["mlp"][e].items():
        if r["_te"] != TE[k]:
            sys.exit("E4 test order differs from E2")
CEN = {e: {k: r["auroc"] for k, r in E2["mlp"][e].items()} for e in ("inf",) + DP_EPS}
print("[ok] loaded and validated: E2 mlp/sage, E4 mlp/sage (N=4), E5 task/random (N=8), FL N=8/16 (lighter check)")

# ---------------------------------------------------------------- (A) E5 convergence
print("\n=== (A) E5 convergence: per-round validation AUROC (common cohort = held-out sessions of TRAINING tasks), MLP, "
      "N=8, lr 1e-3, 50 rounds; outer test only at round 50")
raw5 = {}
for p in ("task", "random"):
    for r in E5RAW[p]:                           # the same parsed rows that load_fl validated
        if "error" in r:
            continue
        e = str(r["target_epsilon"])
        e = e if e in ("inf", "clip") else f"{float(e):.1f}"
        k = (r["seed"], r["fold"])
        if e in E5[p] and k in E5[p][e]:
            tr = r["round_trace"]
            if [t["round"] for t in tr] != list(range(1, 51)) or \
                    not all(math.isfinite(t["val_auroc"]) and 0.0 <= t["val_auroc"] <= 1.0 for t in tr):
                sys.exit(f"E5 {p} {e} {k}: trace is not rounds 1..50")
            if (p, e, k) in raw5:
                sys.exit(f"E5 {p} {e} {k}: duplicate row")
            if abs(tr[-1]["val_auroc"] - roc_auc_score(r["val_labels"], r["val_scores"])) > 1e-9:
                sys.exit(f"E5 {p} {e} {k}: round-50 trace value differs from the final validation scores")
            raw5[(p, e, k)] = np.array([t["val_auroc"] for t in tr])
csv = ["partition,eps,round,mean_val_auroc,sd_val_auroc"]
diff_csv = ["eps,round,random_minus_task,ci_low,ci_high"]
for e in E5_EPS:
    M = {}
    for p in ("task", "random"):
        T = np.stack([raw5[(p, e, (s, f))] for s in SEEDS for f in FOLDS])
        M[p] = T.mean(0)
        for i in range(50):
            csv.append(f"{p},{e},{i + 1},{T[:, i].mean():.6f},{T[:, i].std(ddof=1):.6f}")
        final = M[p][-1]
        stable = next(i + 1 for i in range(50) if np.all(np.abs(M[p][i:] - final) <= 0.01))
        late = float(M[p][40:].max() - M[p][40:].min())
        test = st.mean(r["auroc"] for r in E5[p][e].values())
        print(f"eps {e:>4} {p:6s}: val AUROC round 1 {M[p][0]:.3f}, 10 {M[p][9]:.3f}, 20 {M[p][19]:.3f}, 50 {final:.3f} | "
              f"within 0.01 of round 50 from round {stable} | range over rounds 41-50 {late:.4f} | test (round 50) {test:.3f}")
    D = M["random"] - M["task"]
    flip = max([i + 1 for i in range(1, 50) if np.sign(D[i]) != np.sign(D[i - 1])], default=1)
    for rd in range(1, 51):
        res = ci_seed({(s, f): float(raw5[("random", e, (s, f))][rd - 1] - raw5[("task", e, (s, f))][rd - 1])
                       for s in SEEDS for f in FOLDS})
        diff_csv.append(f"{e},{rd},{res[0]:.6f},{res[2][0]:.6f},{res[2][1]:.6f}")
        if rd in (5, 10, 20, 30, 40, 50):
            print("   " + fmt(f"eps {e} round {rd}: random - task (validation)", res))
    print(f"   (descriptive) sign of mean random - task (validation) constant from round {flip} through round 50")
    print("   " + fmt(f"eps {e}: random - task (outer test, round 50)",
                      ci_seed({k: E5["random"][e][k]["auroc"] - E5["task"][e][k]["auroc"] for k in E5["task"][e]})))
(OUT / "E5_convergence_traces.csv").write_text("\n".join(csv) + "\n")
(OUT / "E5_random_minus_task.csv").write_text("\n".join(diff_csv) + "\n")
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(E5_EPS), figsize=(11, 3.2), sharey=False)
    for j, e in enumerate(E5_EPS):
        for p, c in (("task", "C0"), ("random", "C1")):
            T = np.stack([raw5[(p, e, (s, f))] for s in SEEDS for f in FOLDS])
            m, sd = T.mean(0), T.std(0, ddof=1)
            ax[j].plot(range(1, 51), m, c, label=p)
            ax[j].fill_between(range(1, 51), m - sd, m + sd, color=c, alpha=.15)   # +-1 sample SD over NRUNS runs
        ax[j].set_title("no DP" if e == "inf" else "zero noise" if e == "clip" else f"eps = {float(e):g}")
        ax[j].set_xlabel("round"); ax[j].set_ylabel("validation AUROC (training tasks)")
    ax[0].legend(title=f"band: +-1 SD, {NRUNS} runs")
    fig.tight_layout(); fig.savefig(OUT / "E5_convergence_preview.png", dpi=130)
    PNG = "E5_convergence_preview.png"
except ImportError:
    PNG = "(no PNG: matplotlib not available)"
    print("matplotlib not available: no preview figure")

# ---------------------------------------------------------------- (B) DP cost vs federation cost
print("\n=== (B) DP cost vs federation cost, MLP, lr 1e-3, 50 epochs / rounds; paired on seed and fold (A - B)")
for n in (4, 8, 16):
    f = FLN[n]
    print(fmt(f"N={n}: federation cost without DP (c_inf - f_inf)", ci_seed({k: CEN["inf"][k] - f["inf"][k] for k in TE})))
    for e in DP_EPS:
        dpc = {k: CEN["inf"][k] - CEN[e][k] for k in TE}
        fc0 = {k: CEN["inf"][k] - f["inf"][k] for k in TE}
        dpf = {k: f["inf"][k] - f[e][k] for k in TE}
        fce = {k: CEN[e][k] - f[e][k] for k in TE}
        print(f" N={n} eps {e}: DP cost centralized {st.mean(dpc.values()):+.3f}, within FL {st.mean(dpf.values()):+.3f}; "
              f"federation cost under DP {st.mean(fce.values()):+.3f}; total c_inf - f_eps "
              f"{st.mean(CEN['inf'][k] - f[e][k] for k in TE):+.3f}")
        print("   " + fmt(f"N={n} eps {e}: DP first  (c_inf-c_eps) - (c_eps-f_eps)", ci_seed({k: dpc[k] - fce[k] for k in TE})))
        print("   " + fmt(f"N={n} eps {e}: fed. first (f_inf-f_eps) - (c_inf-f_inf)", ci_seed({k: dpf[k] - fc0[k] for k in TE})))
        print("   " + fmt(f"N={n} eps {e}: average of both orders (= f_inf - c_eps)", ci_seed({k: dpc[k] - fc0[k] for k in TE})))

if FIVE:                                         # Holm across the 30 order contrasts of (B), seed-level t tests (df 4)
    P = []
    for n in (4, 8, 16):
        f = FLN[n]
        for e in DP_EPS:
            dpc = {k: CEN["inf"][k] - CEN[e][k] for k in TE}; fc0 = {k: CEN["inf"][k] - f["inf"][k] for k in TE}
            dpf = {k: f["inf"][k] - f[e][k] for k in TE}; fce = {k: CEN[e][k] - f[e][k] for k in TE}
            for order, per in (("DP first", {k: dpc[k] - fce[k] for k in TE}), ("fed. first", {k: dpf[k] - fc0[k] for k in TE})):
                ci_seed(per)                     # same completeness / finiteness checks as the printed contrasts
                sm = [st.mean(per[(s_, f_)] for f_ in FOLDS) for s_ in SEEDS]
                pv = 1.0 if all(x == 0 for x in sm) else float(stats.ttest_1samp(sm, 0).pvalue)  # all-zero: no evidence
                P.append((f"N={n} eps {e}: {order}", st.mean(per.values()), pv))
    if len(P) != 30 or not all(math.isfinite(x[2]) and 0 <= x[2] <= 1 for x in P):
        sys.exit("Holm family: expected 30 contrasts with finite p-values in [0, 1]")
    order = sorted(range(len(P)), key=lambda i: P[i][2]); adj, run = [0.0] * len(P), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(P) - rank) * P[i][2])); adj[i] = run
    print(f"\n=== (B, Holm) the 30 contrasts above (DP first / fed. first), two-sided t over {len(SEEDS)} seed means "
          f"(df {len(SEEDS) - 1}); Holm step-down across these 30; * = adjusted p < 0.05")
    for i in order:
        print(f"  {P[i][0]:32s} mean {P[i][1]:+.4f}  p {P[i][2]!r}  Holm p {adj[i]!r}" + ("  *" if adj[i] < 0.05 else ""))

# ---------------------------------------------------------------- (C) C3 check
SIZE = np.array([int(g.x.shape[0]) for g in C.graphs])
print(f"\n=== (C) C3: per-run decomposition of full - unseen AUROC (each of the {NRUNS} runs weighs equally, as in C3). The mixture\n"
      "    full = w*A(ben vs seen-att) + (1-w)*A(ben vs unseen-att) holds WITHIN each run (checked to 1e-9); the columns are\n"
      "    means over runs, so combining the printed means does not reproduce the printed full AUROC")
print("family      eps  | full  unseen  gap   | A(ben vs seen-att) A(ben vs unseen-att) w_seen | gap: attacked side"
      "  benign side")


def auc2(sc_neg, sc_pos):
    return roc_auc_score(np.r_[np.zeros(len(sc_neg)), np.ones(len(sc_pos))], np.r_[sc_neg, sc_pos])


for name, cs in [("E2 mlp", E2["mlp"]), ("E2 sage", E2["sage_dense"]), ("E4 mlp", E4["mlp"]), ("E4 sage", E4["sage_dense"])]:
    for e in C.EPS:
        acc = []
        for r in cs[e].values():
            ts, tl, un = r["_ts"], r["_tl"], r["_unseen"]
            ben, sa, ua = tl == 0, (tl == 1) & ~un, (tl == 1) & un
            if not sa.any() or not ua.any() or not (ben & un).any():
                sys.exit(f"{name} eps {e}: a run without seen attacked, unseen attacked or unseen benign sessions")
            a_s, a_u = auc2(ts[ben], ts[sa]), auc2(ts[ben], ts[ua])
            a_uu = auc2(ts[ben & un], ts[ua])
            w = sa.sum() / (sa.sum() + ua.sum())          # same benign set in both terms: pair share = attacked share
            if abs(w * a_s + (1 - w) * a_u - r["auroc"]) > 1e-9 or abs(a_uu - r["auroc_unseen"]) > 1e-9:
                sys.exit(f"{name} eps {e}: decomposition does not reproduce the stored full / unseen AUROC")
            acc.append((r["auroc"], r["auroc_unseen"], r["auroc"] - r["auroc_unseen"], a_s, a_u, w,
                        r["auroc"] - a_u, a_u - a_uu))
        m = np.mean(np.array(acc, dtype=float), 0)
        print(f"{name:8s} {e:>5} | {m[0]:.3f} {m[1]:.3f} {m[2]:+.3f} |      {m[3]:.3f}              {m[4]:.3f}         "
              f"{m[5]:.3f} |       {m[6]:+.3f}           {m[7]:+.3f}")
for name, cs in [("E2 mlp", E2["mlp"]), ("E4 mlp", E4["mlp"])]:
    for e in ("inf", "4.0"):
        line = []
        for fo in FOLDS:
            rs = [cs[e][(s_, fo)] for s_ in SEEDS]
            line.append(f"f{fo} {st.mean(r['auroc'] for r in rs):.3f}/{st.mean(r['auroc_unseen'] for r in rs):.3f}"
                        f" (seen att {st.mean(int(((r['_tl'] == 1) & ~r['_unseen']).sum()) for r in rs):.0f})")
        print(f"per fold, {name} eps {e}, full/unseen AUROC: " + "; ".join(line))

# ---------------------------------------------------------------- (D) O1 content overlap on the frozen folds
print("\n=== (D) O1: outer-test sessions whose content group occurs in the other four folds (frozen folds)")
gids, Y, OUTER = C.gids, C.Y, C.OUTER
sizes = SIZE
tot = np.zeros(6, dtype=int)
for k in range(5):
    te = OUTER[k]
    tr = np.setdiff1d(np.arange(len(Y)), te)
    lab_tr = {}
    for i in tr:
        lab_tr.setdefault(int(gids[i]), set()).add(int(Y[i]))
    seen = np.array([int(gids[i]) in lab_tr for i in te])
    opp = same = both = 0
    for i in te[seen]:
        L = lab_tr[int(gids[i])]
        if L == {int(Y[i])}:
            same += 1
        elif L == {1 - int(Y[i])}:
            opp += 1
        else:
            both += 1
    sb, sa = int((seen & (Y[te] == 0)).sum()), int((seen & (Y[te] == 1)).sum())
    tot += [len(te), seen.sum(), sb, sa, opp, both]
    att = Y[te] == 1
    print(f"fold {k}: test {len(te)}, in other folds {seen.sum()} (benign {sb}, attacked {sa}); label of the duplicates in the other four folds: "
          f"same only {same}, opposite only {opp}, both {both} | tool calls (mean): seen attacked "
          f"{sizes[te][seen & att].mean():.2f}, unseen attacked {sizes[te][~seen & att].mean():.2f}, "
          f"benign {sizes[te][~att].mean():.2f}")
print(f"total: test {tot[0]}, in other folds {tot[1]} ({tot[1] / tot[0]:.1%}; benign {tot[2]}, attacked {tot[3]}); "
      f"opposite-label-only duplicates {tot[4]}, both labels {tot[5]}")
mixed = {}
for i, g in enumerate(gids):
    mixed.setdefault(int(g), set()).add(int(Y[i]))
print(f"content groups: {len(mixed)}; with both labels {sum(len(v) == 2 for v in mixed.values())}; "
      f"sessions in groups of size > 1: {int(sum(np.bincount(gids)[gids] > 1))} of {len(gids)}")
print(f"\nwrote {OUT}/E5_convergence_traces.csv, E5_random_minus_task.csv, {PNG}")
