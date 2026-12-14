#!/usr/bin/env python3
"""Cross-check two independent E2 result sets (Colab vs local); fixed agreement tolerance 0.02.

usage (from the project root):
  python paper2/scripts/compare_runs.py <colab_dir> <local_dir> --archs mlp sage_dense \
      --epsilons clip 0.5 1 2 4 8 inf --seeds 7 42 123 --folds 5 --epochs 50   (tolerance fixed at 0.02)

Nothing in the result files is trusted on its own. For every architecture the expected configuration is rebuilt
from the command-line settings, and the expected split of every (eps, seed, fold) is recomputed from the data cache
and the frozen folds (splits/outer_folds.json). Each side must then contain exactly one row per key of the grid and
no other row, each row must pass dp_supervised.valid_row() and match the recomputed split (fingerprint, sizes, ordered
test sessions, steps per epoch), its stored AUROC must equal the AUROC recomputed from its saved test scores, and it
must carry version metadata. Files with duplicate JSON keys or a non-list "results" are rejected, as is passing the
same directory twice. Exit 0 only if all of that holds and every (arch, eps) group meets the agreement criterion:
|mean paired AUROC difference| < tol, or the 95% CI of the paired mean difference contains 0.
"""
import argparse, glob, json, math, os, statistics as st, sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dp_supervised as dps  # noqa: E402
import _pins  # noqa: E402
from _cache import cached_encode  # noqa: E402
from _splits import centralized_split  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("colab"); p.add_argument("local")
p.add_argument("--archs", nargs="+", required=True)
p.add_argument("--epsilons", nargs="+", required=True, help="as passed to dp_supervised.py, e.g. clip 0.5 1 2 4 8 inf")
p.add_argument("--seeds", type=int, nargs="+", required=True)
p.add_argument("--folds", type=int, required=True)
p.add_argument("--epochs", type=int, required=True)
p.add_argument("--batch-size", type=int, default=64)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--hidden-dim", type=int, default=128)
p.add_argument("--max-grad-norm", type=float, default=1.0)
p.add_argument("--delta", type=float, default=1e-5)
p.add_argument("--val-frac", type=float, default=0.1)
p.add_argument("--raw-dir", default="data/raw/ras_eval")
TOL = 0.02   # fixed agreement tolerance; not a command-line option
a = p.parse_args()


def fail(msg):
    print("NOT COMPATIBLE:", msg); sys.exit(1)


if os.path.realpath(a.colab) == os.path.realpath(a.local):
    fail("the two result directories are the same")
_pins.check_inputs(a.raw_dir, "content", True)   # folds and the cache the loader opens must be the pinned files
a.tol = TOL
print(f"agreement tolerance {TOL} (fixed)")
PINS = _pins.PINS
if len(set(a.archs)) != len(a.archs):
    fail(f"duplicate architecture names {a.archs}")
if len(set(a.seeds)) != len(a.seeds):
    fail("duplicate seeds on the command line")


def strict_eps(tok):
    """'clip' and 'inf' are the only non-numeric budgets; numeric budgets must be finite and > 0."""
    if tok in ("clip", "inf"):
        return dps.parse_eps(tok)
    v = float(tok)
    if not (math.isfinite(v) and v > 0):
        fail(f"invalid epsilon {tok!r} on the command line")
    return v


def no_dup_keys(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError(f"duplicate JSON keys {sorted({k for k in keys if keys.count(k) > 1})}")
    return dict(pairs)


# expected configuration per architecture, built exactly as dp_supervised.run_config() builds it
def args_for(arch):
    return SimpleNamespace(arch=arch, mode="content", raw_dir=a.raw_dir, pooled=True, epochs=a.epochs,
                           batch_size=a.batch_size, lr=a.lr, hidden_dim=a.hidden_dim, max_grad_norm=a.max_grad_norm,
                           delta=a.delta, folds=a.folds, val_frac=a.val_frac, accountant="prv")


# recompute every expected split from the data and the frozen folds
if len({str(dps.eps_label(strict_eps(x))) for x in a.epsilons}) != len(a.epsilons):
    fail(f"duplicate epsilons on the command line (after parsing): {a.epsilons}")
graphs, _, _ = cached_encode(a.raw_dir, "content", True)
task_ids = np.array([g.task_id for g in graphs])
label_of = {int(g.session_idx): int(g.y.item()) for g in graphs}
expected, val_labels = {}, {}
for arch in a.archs:
    A = args_for(arch)
    for e in [strict_eps(x) for x in a.epsilons]:
        lab = dps.eps_label(e)
        for seed in a.seeds:
            for fold, tr, va, te in centralized_split(task_ids, n_folds=a.folds, val_frac=a.val_frac, seed=seed):
                fp = dps.split_fingerprint(graphs, tr, va, te)
                expected[(arch, str(lab), seed, fold)] = dps.split_expect(
                    len(tr), len(va), len(te), A, lab, fp, [int(graphs[i].session_idx) for i in te])
                val_labels[(arch, str(lab), seed, fold)] = [int(graphs[i].y.item()) for i in va]
if not expected:
    fail("empty grid")


def load(d, cuda_side):
    files = [(arch, os.path.join(d, f"e2_dp_{arch}_content.json")) for arch in a.archs]   # only requested models
    for _, f in files:
        if not os.path.isfile(f):
            fail(f"missing result file {f}")
    rows = {}
    for file_arch, f in files:
        try:
            payload = json.load(open(f), object_pairs_hook=no_dup_keys)
        except ValueError as ex:
            fail(f"{f}: {ex}")
        res = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(res, list):
            fail(f"{f}: 'results' is not a list")
        for r in res:
            if not isinstance(r, dict):
                fail(f"{f}: non-dict row")
            if "error" in r:
                fail(f"{f}: error row {r.get('target_epsilon')} seed {r.get('seed')} fold {r.get('fold')}")
            cfg = r.get("config")
            arch = cfg.get("arch") if isinstance(cfg, dict) else None
            if arch != file_arch:
                fail(f"{f}: row of architecture {arch!r} in the {file_arch} file (swapped or mixed files?)")
            A = args_for(arch)
            if cfg != dps.run_config(A):
                fail(f"{f}: row config differs from the expected configuration for {arch}")
            k = dps.key_of(r)
            eps = r.get("target_epsilon")
            if k is None or not (eps in ("clip", "inf") or (isinstance(eps, float) and math.isfinite(eps))):
                fail(f"{f}: malformed key {r.get('target_epsilon')!r} {r.get('seed')!r} {r.get('fold')!r}")
            key = (arch,) + k
            if key not in expected:
                fail(f"{f}: row {key} is not in the requested grid")
            if key in rows:
                fail(f"{f}: duplicate row {key}")
            if not dps.valid_row(r, A) or any(r.get(x) != v for x, v in expected[key].items()):
                fail(f"{f}: row {key} fails validation or does not match the recomputed split")
            if r["test_labels"] != [label_of[i] for i in r["test_session_idx"]]:
                fail(f"{f}: row {key} saved labels do not match the data in test-session order")
            if r["val_labels"] != val_labels[key]:
                fail(f"{f}: row {key} saved validation labels do not match the validation cohort in order")
            vau = roc_auc_score(r["val_labels"], r["val_scores"])
            if not (math.isfinite(vau) and isinstance(r.get("val_final"), dict)
                    and abs(vau - r["val_final"].get("auroc", -1)) <= 1e-9):
                fail(f"{f}: row {key} saved validation scores do not match its final validation AUROC")
            au = roc_auc_score(r["test_labels"], r["test_scores"])
            if not (math.isfinite(au) and abs(au - r["auroc"]) <= 1e-9):
                fail(f"{f}: row {key} stored AUROC does not match its saved test scores")
            v = r.get("versions")
            if not (isinstance(v, dict) and isinstance(v.get("torch"), str)
                    and all(v.get(x) == pin for x, pin in PINS.items())):
                fail(f"{f}: row {key} versions {v!r} violate the pins {PINS}")
            if _pins.producer_of(r) != ("cuda" if cuda_side else "cpu"):
                fail(f"{f}: row {key} torch {v['torch']} is not from the expected machine "
                     f"({'CUDA/Colab' if cuda_side else 'CPU/Mac'}); copied results?")
            rows[key] = r
    missing = set(expected) - set(rows)
    if missing:
        fail(f"{d}: {len(missing)} grid keys missing, e.g. {sorted(missing)[:2]}")
    return rows


C, L = load(a.colab, cuda_side=True), load(a.local, cuda_side=False)
keys = sorted(expected, key=str)
print(f"{len(keys)} paired runs; every row validated and matched to the recomputed split on both sides")
for side, R in (("colab", C), ("local", L)):
    print(f"{side}: torch versions {sorted({r['versions']['torch'] for r in R.values()})}, opacus/pyg pinned {PINS}")
groups = {}
for k in keys:
    groups.setdefault((k[0], k[1]), []).append(k)
ok_all = True
print(f"{'arch':11s} {'eps':>5s} {'n':>3s} {'colab':>7s} {'local':>7s} {'diff':>7s} {'95% CI':>17s}  verdict")
for (arch, eps), ks in sorted(groups.items(), key=str):
    c = [C[k]["auroc"] for k in ks]; l = [L[k]["auroc"] for k in ks]; d = [x - y for x, y in zip(c, l)]
    m, n = st.mean(d), len(d)
    if n > 1 and st.stdev(d) > 0:
        h = stats.t.ppf(0.975, n - 1) * st.stdev(d) / n ** 0.5; lo, hi = m - h, m + h
    else:
        lo = hi = m
    ok = abs(m) < a.tol or lo <= 0 <= hi
    ok_all &= ok
    print(f"{arch:11s} {eps:>5s} {n:3d} {st.mean(c):7.3f} {st.mean(l):7.3f} {m:+7.3f} [{lo:+.3f}, {hi:+.3f}]  {'PASS' if ok else 'FAIL'}")
# conclusions: orderings must not reverse between machines where both sides show a meaningful gap (> tol)
def contrast(R, k1, k2):
    return st.mean(R[x]["auroc"] for x in k1) - st.mean(R[x]["auroc"] for x in k2)
checks = []
labels = sorted({k[1] for k in keys}, key=str)
if len(a.archs) == 2:
    for e in labels:
        k1 = [k for k in keys if k[0] == a.archs[0] and k[1] == e]; k2 = [k for k in keys if k[0] == a.archs[1] and k[1] == e]
        checks.append((f"{a.archs[0]} - {a.archs[1]} at eps={e}", k1, k2))
finite = sorted((e for e in labels if e not in ("inf", "clip")), key=float, reverse=True)
for arch in a.archs:
    pairs = [("inf", "clip")] + [("clip", e) for e in finite] + list(zip(finite, finite[1:]))  # incl. adjacent budgets
    for e1, e2 in pairs:
        if e1 in labels and e2 in labels:
            checks.append((f"{arch}: {e1} - {e2}", [k for k in keys if k[0] == arch and k[1] == e1],
                           [k for k in keys if k[0] == arch and k[1] == e2]))
print("ordering checks (colab | local):")
for name, k1, k2 in checks:
    c, l = contrast(C, k1, k2), contrast(L, k1, k2)
    rev = c * l < 0 and abs(c) > a.tol and abs(l) > a.tol
    ok_all &= not rev
    print(f"  {name:28s} {c:+.3f} | {l:+.3f}  {'REVERSED' if rev else 'consistent'}")
if not ok_all:
    fail("at least one group outside the agreement criteria or a reversed ordering")
print("OVERALL: COMPATIBLE")
