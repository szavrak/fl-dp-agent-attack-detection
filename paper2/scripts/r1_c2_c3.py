#!/usr/bin/env python3
"""C2 + C3: paired contrasts and unseen-content / operating-point metrics from the saved result rows.

Sources (each machine separately; a missing file is reported and skipped, an incomplete cell is skipped):
  E2  e2_dp_{mlp,sage_dense}_content.json       centralized, 5 folds x seeds 7 42 123
  E4  fl_E4/fl_R1_{mlp,sage_dense}_task.json    FL(+DP), N=4, per-host validation
  E5  fl_E5/fl_R1_mlp_{task,random}.json        FL(+DP), N=8, common validation cohort
Every row is re-derived: it must carry the expected configuration of its file (architecture, schedule, partition, host
count, validation cohort) and come from the expected machine; its split is recomputed from the frozen folds and must
match the stored fingerprint, test order and (FL) validation cohort order; its stored AUROC must equal the AUROC of its
saved scores. A file with no row of the expected configuration stops the script.

C3, per row:
  auroc_unseen  AUROC on the test sessions whose detector input does not occur in the sessions the model was trained
                on (E2: inner train; FL: union of host train sets); "same input" = lira_train.content_groups (identical
                graph, identical MLP input, or graph equal up to node order). Validation sessions are not trained on and
                do not count as seen.
  validation-selected operating point (threshold maximising TPR - FPR on the row's own final validation scores; only
                36-61 benign validation sessions, so this is not a calibrated FPR):
                test TPR, FPR, balanced accuracy, attack-class F1, macro F1; the same at 0.5; and the attack-class F1
                of predicting "attack" for every session (the trivial all-attack reference for the F1 numbers).
C2, per contrast (A - B, paired by seed and fold on identical test sessions; for auroc_unseen both arms are scored on
  the test sessions unseen by BOTH models):
  mean difference; per-seed mean differences; 95% t CI over the 3 seed means (df 2: folds of one seed share the
  initialisation and noise stream, so the seed is the independent unit); folds favouring A; and, descriptive only,
  the all-pairs paired t CI (treats folds as independent, anti-conservative). Run for auroc and auroc_unseen.

usage (project root): python paper2/scripts/r1_c2_c3.py [--json out.json]
Five seeds: python paper2/scripts/r1_c2_c3.py --root results_R1_5seeds --seeds 7 42 123 456 789
  (--root replaces both machines by this one Mac folder under paper2/; merged by scripts/merge_seeds_R1.py)
  With --root results_R1_5seeds the run is strict: the seeds must be exactly 7 42 123 456 789, all six files must exist,
  every planned budget cell must be complete (E2, E4: all seven; E5: inf, 8, 4), every row of each file must be one of
  those validated runs (no error, foreign-config, foreign-seed or extra-budget row is filtered out silently), and every
  planned AUROC contrast must be computable; otherwise the script stops. An auroc_unseen contrast that cannot be computed is reported, not skipped.
--e5-all (opt-in): requires --root results_R1_e5full (scripts/merge_e5_budgets_R1.py); E5 is then expected to hold all
  seven budgets (inf, clip, 8, 4, 2, 1, 0.5), so the E5 completeness check and the random - task contrasts cover all
  seven. Without it nothing changes.
"""
import argparse, hashlib, io, json, math, re, statistics as st, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import stats
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dp_supervised as dps  # noqa: E402
import fl_R1  # noqa: E402
import _pins  # noqa: E402
from lira_train import content_groups, calibrated_sigma  # noqa: E402
import torch  # noqa: E402
from _splits import centralized_split, federated_split  # noqa: E402

ROOT = Path("paper2")
MACHINES = {"Mac": "results_R1_local", "Colab": "results_R1"}
_ap = argparse.ArgumentParser()
_ap.add_argument("--json")
_ap.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 123],
                 help="seed set of every cell and contrast (pairs = 5 x seeds, seed-level df = seeds - 1)")
_ap.add_argument("--root", default=None,
                 help="one Mac results folder under paper2/ used instead of both machines (e.g. results_R1_5seeds)")
_ap.add_argument("--e5-all", action="store_true",
                 help="E5 holds all seven budgets; requires --root results_R1_e5full")
cli = _ap.parse_args()
if cli.root is not None:
    if cli.root not in ("results_R1_local", "results_R1_5seeds", "results_R1_e5full"):
        sys.exit("--root must be results_R1_local, results_R1_5seeds or results_R1_e5full")
    MACHINES = {"Mac": cli.root}
if cli.e5_all and cli.root != "results_R1_e5full":
    sys.exit("--e5-all requires --root results_R1_e5full")
SEEDS, FOLDS = tuple(cli.seeds), range(5)
if len(set(SEEDS)) != len(SEEDS) or len(SEEDS) < 2:
    sys.exit("--seeds must be at least two distinct seeds")
STRICT = cli.root in ("results_R1_5seeds", "results_R1_e5full")
if STRICT and tuple(sorted(SEEDS)) != (7, 42, 123, 456, 789):
    sys.exit(f"--root {cli.root} needs --seeds 7 42 123 456 789")
EPS = ("inf", "clip", "8.0", "4.0", "2.0", "1.0", "0.5")

_pins.check_inputs("data/raw/ras_eval", "content", True)      # pinned cache and frozen folds before any split
with open(_pins.FOLDS, "rb") as _fh:                          # use exactly the verified bytes from here on
    _fb = _fh.read()
with open(_pins.CACHE, "rb") as _fh:
    _cb = _fh.read()
if hashlib.md5(_fb).hexdigest() != _pins.FOLDS_MD5 or hashlib.md5(_cb).hexdigest() != _pins.cache_md5():
    sys.exit("pinned cache or frozen folds changed after the pin check")
graphs = torch.load(io.BytesIO(_cb), weights_only=False)["graphs"]
task_ids = np.array([g.task_id for g in graphs])
_fold_of_task = json.loads(_fb)["fold_of_task"]
OUTER = {k: np.flatnonzero([_fold_of_task[str(t)] == k for t in task_ids.tolist()]) for k in range(5)}
gids, _ = content_groups(graphs)
idx_of = {int(g.session_idx): i for i, g in enumerate(graphs)}
Y = np.array([int(g.y.item()) for g in graphs])


def op_metrics(scores, labels, thr):
    pred = (scores >= thr).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum()); fp = int(((pred == 1) & (labels == 0)).sum())
    tpr = tp / max(int(labels.sum()), 1); fpr = fp / max(int((labels == 0).sum()), 1)
    return {"tpr": tpr, "fpr": fpr, "bal_acc": (tpr + 1 - fpr) / 2,
            "f1_attack": float(f1_score(labels, pred, zero_division=0)),
            "f1_macro": float(f1_score(labels, pred, average="macro", zero_division=0))}


def derive(r, train_idx, te, val_scores, val_labels):
    """C3 quantities of one validated row."""
    ts, tl = np.array(r["test_scores"]), np.array(r["test_labels"])
    seen = set(gids[train_idx].tolist())
    unseen = np.array([gids[i] not in seen for i in te])
    vs, vl = np.array(val_scores), np.array(val_labels)
    fpr_v, tpr_v, thr_v = roc_curve(vl, vs)
    thr = float(thr_v[int(np.argmax(tpr_v - fpr_v))])
    return {"auroc": r["auroc"], "_te": list(te), "_ts": ts, "_tl": tl, "_unseen": unseen,
            "n_val_benign": int((vl == 0).sum()),
            "auroc_unseen": float(roc_auc_score(tl[unseen], ts[unseen])) if len(set(tl[unseen])) == 2 else float("nan"),
            "n_test": len(te), "n_unseen": int(unseen.sum()), "n_unseen_benign": int((tl[unseen] == 0).sum()),
            "val_thr": thr, "at_val_thr": op_metrics(ts, tl, thr), "at_0.5": op_metrics(ts, tl, 0.5),
            "f1_all_attack": float(f1_score(tl, np.ones_like(tl)))}


def check_common(r, te, f):
    if not np.array_equal(np.sort(te), OUTER[r["fold"]]):      # the split loader used the verified folds
        sys.exit(f"{f}: fold {r['fold']}: outer test fold differs from the verified frozen folds")
    if [idx_of[s] for s in r["test_session_idx"]] != list(te):
        sys.exit(f"{f}: {r['target_epsilon']} seed {r['seed']} fold {r['fold']}: test sessions differ from the recomputed split")
    if r["test_labels"] != Y[te].tolist() or abs(roc_auc_score(r["test_labels"], r["test_scores"]) - r["auroc"]) > 1e-9:
        sys.exit(f"{f}: {r['target_epsilon']} seed {r['seed']} fold {r['fold']}: labels or stored AUROC inconsistent")


def load_e2(f, arch, device):
    out = {}
    A = SimpleNamespace(arch=arch, mode="content", raw_dir="data/raw/ras_eval", pooled=True, epochs=50, batch_size=64,
                        lr=1e-3, hidden_dim=128, max_grad_norm=1.0, delta=1e-5, folds=5, val_frac=0.1, accountant="prv")
    cfg = dps.run_config(A)
    splits = {(s, fo): (tr, va, te) for s in SEEDS for fo, tr, va, te in centralized_split(task_ids, 5, 0.1, s)}
    for r in json.load(open(f))["results"]:
        if "error" in r or r.get("config") != cfg:
            continue
        if _pins.producer_of(r) != device:
            sys.exit(f"{f}: row not produced on {device}")
        if (r.get("seed"), r.get("fold")) not in splits:
            continue                                   # seed outside the requested set
        tr, va, te = splits[(r["seed"], r["fold"])]
        fp = dps.split_fingerprint(graphs, tr, va, te)
        exp = dps.split_expect(len(tr), len(va), len(te), A, r["target_epsilon"], fp, [int(graphs[i].session_idx) for i in te])
        e = r["target_epsilon"]
        if any(r.get("versions", {}).get(k) != pin for k, pin in _pins.PINS.items()):
            sys.exit(f"{f}: {e} seed {r['seed']} fold {r['fold']}: recorded library versions violate the pins")
        exp.update({"delta": A.delta, "max_grad_norm": A.max_grad_norm, "accountant": None if e == "inf" else "prv"})
        if not dps.valid_row(r, A) or any(r.get(x) != v for x, v in exp.items()) or r.get("device", device) != device:
            sys.exit(f"{f}: {e} seed {r['seed']} fold {r['fold']}: unfinished or inconsistent run")
        if e not in ("inf", "clip"):
            sig = r["noise_multiplier_sigma"]
            if not (sig == calibrated_sigma(float(e), r["n_train"], 64, 50)
                    and abs(fl_R1.replay_eps(sig, r["n_train"], r["optimizer_steps"], A) - r["achieved_epsilon"]) <= 1e-6):
                sys.exit(f"{f}: {e} seed {r['seed']} fold {r['fold']}: sigma is not the calibration for eps {e} "
                         "or does not reproduce the recorded epsilon")
        va_au, va_st = roc_auc_score(r["val_labels"], r["val_scores"]), r["val_final"].get("auroc")
        if not (isinstance(va_st, float) and math.isfinite(va_st) and abs(va_au - va_st) <= 1e-9):
            sys.exit(f"{f}: {e} seed {r['seed']} fold {r['fold']}: validation scores do not match the final validation AUROC")
        check_common(r, te, f)
        if r["val_labels"] != Y[va].tolist():
            sys.exit(f"{f}: validation labels out of order")
        k = (str(r["target_epsilon"]), r["seed"], r["fold"])
        if k in out:
            sys.exit(f"{f}: duplicate {k}")
        out[k] = derive(r, tr, te, r["val_scores"], r["val_labels"])
    if not out:
        sys.exit(f"{f}: no row of the expected configuration ({arch})")
    return out


def fl_args(arch, part, common):
    """the producer arguments of the reported FL runs; fl_R1.run_config(fl_args(...)) is the expected row config"""
    return SimpleNamespace(arch=arch, mode="content", raw_dir="data/raw/ras_eval", pooled=True, partition=part, rounds=50,
                           local_epochs=1, batch_size=64, lr=1e-3, hidden_dim=128, folds=5, val_frac=0.1, delta=1e-5,
                           max_grad_norm=1.0, accountant="prv", eps_every=5, val_cohort="common" if common else "per_host")


def load_fl(f, arch, part, n, common, device, res=None):
    """res: optional already-parsed results list of f (callers that check raw rows pass the same parsed list)"""
    out = {}
    A = fl_args(arch, part, common)
    cfg = fl_R1.run_config(A)
    label_of = {int(g.session_idx): int(g.y.item()) for g in graphs}
    if res is None:
        res = json.load(open(f))["results"]
    dlist = [r.get("source_digest") for r in res if isinstance(r, dict) and "error" not in r]
    if not all(isinstance(dg, str) and re.fullmatch(r"[0-9a-f]{40}", dg) for dg in dlist):
        sys.exit(f"{f}: every row must carry a SHA-1 source digest")
    digests = set(dlist)
    if len(digests) != 1:
        sys.exit(f"{f}: rows must carry one SHA-1 source digest file-wide (found {len(digests)})")
    for r in res:
        if "error" in r or r.get("config") != cfg or r.get("n_hosts") != n or r.get("seed") not in SEEDS:
            continue
        if any((r.get("versions") or {}).get(k) != pin for k, pin in _pins.PINS.items()):
            sys.exit(f"{f}: row without pinned library versions")
        if r.get("device") != device:
            sys.exit(f"{f}: row not produced on {device}")
        if common:
            sp = {fo: (ph, te, va) for fo, ph, te, va in fl_R1.common_cohort_split(task_ids, 5, n, 0.1, r["seed"], part)}
            ph, te, va = sp[r["fold"]]
            fp = fl_R1.fingerprint(graphs, ph + [(va, [])], te)
            val_ids = [int(graphs[i].session_idx) for i in va]
        else:
            sp = {fo: (ph, te) for fo, ph, te in federated_split(task_ids, 5, n, 0.1, r["seed"], partition=part)}
            ph, te = sp[r["fold"]]
            fp = fl_R1.fingerprint(graphs, ph, te)
            val_ids = [int(graphs[i].session_idx) for ht, hv in ph if len(ht) for i in hv]
        if r["split_fingerprint"] != fp:
            sys.exit(f"{f}: split fingerprint mismatch")
        check_common(r, te, f)
        if r["val_session_idx"] != val_ids or r["val_labels"] != [int(Y[idx_of[s]]) for s in val_ids]:
            sys.exit(f"{f}: validation cohort differs from the recomputed one")
        e = fl_R1.parse_eps(str(r["target_epsilon"]))
        exp = {"split_fingerprint": fp, "n_test": len(te), "n_val": len(val_ids),
               "test_session_idx": [int(graphs[i].session_idx) for i in te], "val_session_idx": val_ids,
               **fl_R1.host_expect(ph, A, e)}
        if r["target_epsilon"] not in ("inf", "clip") and r.get("host_sigma") != [calibrated_sigma(float(e), n_h, 64, 50)
                                                                for n_h in exp["host_sizes"]]:
            sys.exit(f"{f}: {r['target_epsilon']} seed {r['seed']} fold {r['fold']}: host sigmas are not the "
                     "calibration for this budget")                 # also keeps tiny sigmas out of the PRV replay
        if not fl_R1.valid_row(r, A, exp, label_of, {"device": device}):
            sys.exit(f"{f}: {r['target_epsilon']} seed {r['seed']} fold {r['fold']}: unfinished or inconsistent run")
        train = np.concatenate([ht for ht, _ in ph if len(ht)])
        k = (str(r["target_epsilon"]), r["seed"], r["fold"])
        if k in out:
            sys.exit(f"{f}: duplicate {k}")
        out[k] = derive(r, train, te, r["val_scores"], r["val_labels"])
    if not out:
        sys.exit(f"{f}: no row of the expected configuration ({arch}, {part}, N={n})")
    return out


def e5_raw_keys(p, res=None):
    """--e5-all: exact raw keys of an E5 file before any filtering (producer encodings: the strings "inf" / "clip" or
    the floats 8.0 / 4.0 / 2.0 / 1.0 / 0.5; integer seed, fold and n_hosts == 8; no error row); exits otherwise."""
    keys = []
    for r in (json.load(open(p))["results"] if res is None else res):
        e, s, fo, n = r.get("target_epsilon"), r.get("seed"), r.get("fold"), r.get("n_hosts")
        if "error" in r or not (type(e) is str and e in ("inf", "clip") or type(e) is float and e in (8.0, 4.0, 2.0, 1.0, 0.5)) \
                or type(s) is not int or type(fo) is not int or type(n) is not int or n != 8:
            sys.exit(f"{p}: E5 row with an error or a malformed key (eps {e!r}, seed {s!r}, fold {fo!r}, n_hosts {n!r})")
        keys.append((str(e), s, fo))
    return keys


def cells(rows):
    """complete (eps) cells only: every (seed, fold) of the requested seed set"""
    return {e: {(s, fo): rows[(e, s, fo)] for s in SEEDS for fo in FOLDS}
            for e in EPS if all((e, s, fo) in rows for s in SEEDS for fo in FOLDS)}


def paired_value(a, b, metric):
    if a["_te"] != b["_te"]:
        sys.exit("contrast pairs runs with different test sessions")
    if metric == "auroc":
        return a["auroc"] - b["auroc"]
    m = a["_unseen"] & b["_unseen"]                   # sessions unseen by both models
    if len(set(a["_tl"][m])) < 2:
        return float("nan")
    return roc_auc_score(a["_tl"][m], a["_ts"][m]) - roc_auc_score(b["_tl"][m], b["_ts"][m])


def contrast(A, B, metric):
    pairs = [(k, v) for k in A if k in B and not math.isnan(v := paired_value(A[k], B[k], metric))]
    if len(pairs) != len(SEEDS) * len(FOLDS):
        return None
    d = [x for _, x in pairs]
    seed_d = [st.mean(x for (s, _), x in pairs if s == sd) for sd in SEEDS]
    ci_s = stats.ttest_1samp(seed_d, 0).confidence_interval(0.95)
    ci_f = stats.ttest_1samp(d, 0).confidence_interval(0.95)
    return {"diff": st.mean(d), "per_seed": seed_d, "ci_seed": [ci_s.low, ci_s.high], "wins": sum(x > 0 for x in d),
            "ci_allpairs_descriptive": [ci_f.low, ci_f.high]}


def main():
    data = {}
    for mach, d in MACHINES.items():
        dev = "cuda" if mach == "Colab" else "cpu"
        for name, f, arch, part, n in [("E2 mlp", "e2_dp_mlp_content.json", "mlp", None, None),
                                       ("E2 sage", "e2_dp_sage_dense_content.json", "sage_dense", None, None),
                                       ("E4 mlp", "fl_E4/fl_R1_mlp_task.json", "mlp", "task", 4),
                                       ("E4 sage", "fl_E4/fl_R1_sage_dense_task.json", "sage_dense", "task", 4),
                                       ("E5 task", "fl_E5/fl_R1_mlp_task.json", "mlp", "task", 8),
                                       ("E5 random", "fl_E5/fl_R1_mlp_random.json", "mlp", "random", 8)]:
            p = ROOT / d / f
            if not p.is_file():
                if STRICT:
                    sys.exit(f"{p} not present")
                print(f"[skip] {mach} {name}: {p} not present"); continue
            res = None
            if cli.e5_all and name.startswith("E5"):       # parse once: the checked rows are the rows analysed
                res = json.load(open(p))["results"]
                k5 = e5_raw_keys(p, res)
                if len(k5) != len(set(k5)) or set(k5) != {(e, s, fo) for e in EPS for s in SEEDS for fo in FOLDS}:
                    sys.exit(f"{p}: --e5-all needs exactly one row per (budget, seed, fold) ({len(k5)} rows)")
            rows = load_e2(p, arch, dev) if part is None else \
                load_fl(p, arch, part, n, name.startswith("E5"), dev, res=res)
            data[(mach, name)] = cells(rows)
            want = (set(EPS) if cli.e5_all else {"inf", "8.0", "4.0"}) if name.startswith("E5") else set(EPS)
            if STRICT:
                n_file = len(json.load(open(p))["results"] if res is None else res)
                if set(data[(mach, name)]) != want or {k[0] for k in rows} != want or \
                        len(rows) != len(want) * len(SEEDS) * len(FOLDS) or n_file != len(rows):
                    sys.exit(f"{p}: not exactly the planned validated runs ({n_file} rows in the file, {len(rows)} "
                             f"validated, budgets {sorted({k[0] for k in rows})}, complete cells {sorted(data[(mach, name)])})")
            print(f"[ok] {mach} {name}: complete cells {list(data[(mach, name)])}")

    print(f"\n=== C3: full-test vs unseen-content AUROC (each model's own unseen set); validation-selected operating point "
          f"(mean over {len(SEEDS) * len(FOLDS)} runs)")
    c3 = {}
    for (mach, name), cs in data.items():
        for e, runs in cs.items():
            v = list(runs.values())
            m = lambda key, sub=None: st.mean((x[sub][key] if sub else x[key]) for x in v)
            c3[f"{mach}|{name}|{e}"] = row = {
                "auroc": m("auroc"), "auroc_unseen": m("auroc_unseen"), "n_unseen": m("n_unseen"), "n_test": m("n_test"),
                "n_unseen_benign": m("n_unseen_benign"), "n_val_benign": m("n_val_benign"), **{f"val_{k}": m(k, "at_val_thr") for k in ("tpr", "fpr", "bal_acc", "f1_attack", "f1_macro")},
                **{f"t05_{k}": m(k, "at_0.5") for k in ("tpr", "fpr", "f1_attack")}, "f1_all_attack": m("f1_all_attack")}
            print(f"{mach:5s} {name:9s} eps {e:>4}: AUROC {row['auroc']:.3f} unseen {row['auroc_unseen']:.3f} "
                  f"(n {row['n_unseen']:.0f}/{row['n_test']:.0f}, benign {row['n_unseen_benign']:.0f}) | val-sel ({row['n_val_benign']:.0f} benign val) TPR {row['val_tpr']:.3f} "
                  f"FPR {row['val_fpr']:.3f} bal {row['val_bal_acc']:.3f} F1att {row['val_f1_attack']:.3f} F1mac {row['val_f1_macro']:.3f} | "
                  f"@0.5 TPR {row['t05_tpr']:.3f} FPR {row['t05_fpr']:.3f} | all-attack F1 {row['f1_all_attack']:.3f}")

    print(f"\n=== C2: paired contrasts A - B (seed-blocked 95% CI, df {len(SEEDS) - 1}; all-pairs CI descriptive only)")
    out2 = {}

    def show(label, A, B):
        for metric in ("auroc", "auroc_unseen"):
            c = contrast(A, B, metric)
            if c is None:
                if STRICT and metric == "auroc":
                    sys.exit(f"{label}: AUROC contrast incomplete")
                if STRICT:
                    print(f"{label:52s} {metric:12s} not computable (an unseen set lacks one class)")
                continue
            out2[f"{label}|{metric}"] = c
            print(f"{label:52s} {metric:12s} {c['diff']:+.3f}  seeds " + " ".join(f"{x:+.3f}" for x in c["per_seed"])
                  + f"  CI_seed [{c['ci_seed'][0]:+.3f}, {c['ci_seed'][1]:+.3f}]  wins {c['wins']}/{len(SEEDS) * len(FOLDS)}"
                  + f"  (all-pairs [{c['ci_allpairs_descriptive'][0]:+.3f}, {c['ci_allpairs_descriptive'][1]:+.3f}])")

    for mach in MACHINES:
        for arch in ("mlp", "sage"):
            cs = data.get((mach, f"E2 {arch}"), {})
            for e1, e2 in [("inf", "clip"), ("clip", "8.0"), ("8.0", "4.0"), ("4.0", "2.0"), ("2.0", "1.0"), ("1.0", "0.5")]:
                if e1 in cs and e2 in cs:
                    show(f"{mach} E2 {arch}: eps {e1} - eps {e2}", cs[e1], cs[e2])
        for fam in ("E2", "E4"):
            a, b = data.get((mach, f"{fam} sage"), {}), data.get((mach, f"{fam} mlp"), {})
            for e in EPS:
                if e in a and e in b:
                    show(f"{mach} {fam} eps {e}: sage - mlp", a[e], b[e])
        for arch in ("mlp", "sage"):
            a, b = data.get((mach, f"E4 {arch}"), {}), data.get((mach, f"E2 {arch}"), {})
            for e in EPS:
                if e in a and e in b:
                    show(f"{mach} {arch} eps {e}: FL N=4 - centralized", a[e], b[e])
        a, b = data.get((mach, "E5 random"), {}), data.get((mach, "E5 task"), {})
        for e in EPS:
            if e in a and e in b:
                show(f"{mach} E5 N=8 eps {e}: random - task", a[e], b[e])
    if cli.json:
        json.dump({"seeds": list(SEEDS), "folds": list(FOLDS), "c3": c3, "c2": out2}, open(cli.json, "w"), indent=1)
        print(f"\nwrote {cli.json}")


if __name__ == "__main__":
    main()
