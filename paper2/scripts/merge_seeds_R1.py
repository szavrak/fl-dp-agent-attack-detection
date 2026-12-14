"""Merge the seeds 7, 42, 123 results (paper2/results_R1_local) with the seeds 456, 789 results
(paper2/results_R1_local/seeds_456_789) into paper2/results_R1_5seeds, one file per original file, same
relative paths. Successful rows are copied unchanged; nothing in either source folder is modified.

The 31 files and the design of each (budgets x host counts x folds 0-4) are listed explicitly in MANIFEST, independent
of the data. Refuses to write (exit 2) unless, for every file:
  - both inputs exist, parse as JSON without duplicate object keys, and have no .lock sibling (no writer active);
  - every result is an object; the new file has no error rows; old error rows (none exist at present) are dropped,
    never published; every successful row has its family's completion fields (finite AUROC and aligned saved scores,
    or for local-only one aligned score vector per host and finite summaries);
  - budgets are exactly the producers' encodings: the strings "clip" and "inf", the floats 0.5, 1, 2, 4, 8, or absent
    (local-only without DP); anything else (4.000001, -inf, 4 as a string) is refused;
  - every (seed, budget, host count, fold) key of the design has exactly one successful row, in the old file for
    seeds 7, 42, 123 and in the new file for seeds 456, 789, and no row lies outside the design (key types checked);
  - the original recipe (RECIPE: lr 1e-3, batch 64, hidden 128, 5 folds, val 0.1, 50 epochs or 50 rounds x 1 local
    epoch, C 1, delta 1e-5, PRV) and the file's architecture are what every row's config and both headers' args state;
    library versions are exactly the Mac pins (VERSIONS); every row ran on the Mac CPU (old E2 rows record no device,
    so theirs is inferred from the torch build by _pins.producer_of; new E2 rows must state "cpu");
  - config and versions are identical across old and new rows; source_digest is a 40-hex SHA-1, identical across old and
    new rows, for every family except E2, whose producer never recorded one (E2 reproducibility was checked by re-running
    seed 7 with identical test scores);
  - the run arguments are identical apart from seeds and out (and, for E2, the three E2-only arguments, which
    must be absent or at their defaults on each side: noise_seed_offset 0, val_split "random", expect_torch None).
A lock file (O_EXCL) admits one merge at a time; output is written to a staging folder owned by this run and renamed to
paper2/results_R1_5seeds in one step; the destination must not exist (checked again just before the rename).
The merged file's "args" is the old file's args with seeds [7, 42, 123, 456, 789] and a "merged_from" record.

usage (project root): python paper2/scripts/merge_seeds_R1.py [--check-only]
"""
import argparse, json, math, os, re, shutil, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _pins import producer_of

OLD = Path("paper2/results_R1_local"); NEW = OLD / "seeds_456_789"; OUT = Path("paper2/results_R1_5seeds")
LOCK = OUT.with_name(OUT.name + ".merge.lock")
OLD_SEEDS, NEW_SEEDS = (7, 42, 123), (456, 789)
FOLDS = range(5)
ALL = ("inf", "clip", "8", "4", "2", "1", "0.5")
NUM = {0.5: "0.5", 1.0: "1", 2.0: "2", 4.0: "4", 8.0: "8"}
VERSIONS = {"opacus": "1.5.4", "torch": "2.12.0", "torch_geometric": "2.7.0"}
RECIPE = {"mode": "content", "raw_dir": "data/raw/ras_eval", "pooled": True, "batch_size": 64, "lr": 0.001,
          "hidden_dim": 128, "folds": 5, "val_frac": 0.1}
DP_RECIPE = {"max_grad_norm": 1.0, "delta": 1e-05, "accountant": "prv"}

# relative path -> (budgets, host counts); None = field not used by that family
MANIFEST = {
    "e2_dp_mlp_content.json": (ALL, (None,)),
    "e2_dp_sage_dense_content.json": (ALL, (None,)),
    "fl_E4/fl_R1_mlp_task.json": (ALL, (4,)),
    "fl_E4/fl_R1_sage_dense_task.json": (ALL, (4,)),
    **{f"fl_E4_N{n}/eps{c}/fl_R1_mlp_task.json": ((c,), (n,)) for n in (8, 16) for c in ALL},
    "fl_E5/fl_R1_mlp_task.json": (("inf", "8", "4"), (8,)),
    "fl_E5/fl_R1_mlp_random.json": (("inf", "8", "4"), (8,)),
    **{f"fl_S3/fl_S3_mlp_{arm}.json": (("inf", "4"), (8,)) for arm in ("tool", "dirichlet", "noise")},
    "local_only/local_only_R1_mlp_task.json": ((None,), (4, 8, 16)),
    **{f"local_only_dp/eps{c}/local_only_dp_R1_mlp_task.json": ((c,), (4, 8, 16)) for c in ALL},
}
E2 = {"e2_dp_mlp_content.json", "e2_dp_sage_dense_content.json"}
E2_LATE_ARGS = {"noise_seed_offset": 0, "val_split": "random", "expect_torch": None}


def fail(msg):
    print(f"[merge] FAIL: {msg}", file=sys.stderr); sys.exit(2)


def budget(e):
    """Budget label from the producers' exact encodings; anything else is a schema error."""
    if e is None or (type(e) is str and e in ("clip", "inf")):
        return e
    if type(e) is float and e in NUM:
        return NUM[e]
    raise ValueError(f"target_epsilon {e!r}")


def key(r):
    s, f, n = r.get("seed"), r.get("fold"), r.get("n_hosts")
    if type(s) is not int or type(f) is not int or not (n is None or type(n) is int):
        raise ValueError(f"key types seed={s!r} fold={f!r} n_hosts={n!r}")
    return (s, budget(r.get("target_epsilon")), n, f)


def _no_dup_keys(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"duplicate JSON key {k!r}")
        d[k] = v
    return d


def load(path):
    if not path.exists():
        fail(f"{path} missing")
    if Path(str(path) + ".lock").exists():
        fail(f"{path}.lock exists (a writer may be active)")
    try:
        with open(path) as fh:
            d = json.load(fh, object_pairs_hook=_no_dup_keys)
        if not isinstance(d, dict) or not isinstance(d.get("args"), dict) or not isinstance(d.get("results"), list):
            raise ValueError("no args dict or results list")
        if not all(isinstance(r, dict) for r in d["results"]):
            raise ValueError("a result is not an object")
        return d
    except Exception as ex:
        fail(f"{path} unreadable ({ex})")


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def complete(rel, r):
    """Completion fields of one successful row (raises ValueError)."""
    y = r.get("test_labels")
    if not isinstance(y, list) or not y:
        raise ValueError("no test labels")
    if rel.startswith("local_only"):
        H = r.get("host_test_scores")
        if not isinstance(H, list) or len(H) != r["n_hosts"] or any(not isinstance(h, list) or len(h) != len(y) for h in H):
            raise ValueError("host score vectors missing or not aligned")
        if not (finite(r.get("mean_host_auroc")) and finite(r.get("ensemble_auroc"))):
            raise ValueError("non-finite local summaries")
    else:
        sc = r.get("test_scores")
        if not isinstance(sc, list) or len(sc) != len(y) or not finite(r.get("auroc")):
            raise ValueError("scores missing or not aligned, or AUROC not finite")


def recipe(rel):
    """Expected original-recipe fields of this file's runs."""
    want = {**RECIPE, "arch": "sage_dense" if "sage_dense" in rel else "mlp"}
    want.update({"epochs": 50} if rel in E2 else {"rounds": 50, "local_epochs": 1})
    if not rel.startswith("local_only/"):
        want.update(DP_RECIPE)
    return want


def check_recipe(rel, what, d):
    if not isinstance(d, dict):
        fail(f"{rel}: {what} is not an object")
    bad = {k: d.get(k, "ABSENT") for k, v in recipe(rel).items() if d.get(k, "ABSENT") != v or type(d.get(k)) is not type(v)}
    if bad:
        fail(f"{rel}: {what} is not the original recipe: {bad}")


def check_grid(rel, rows, seeds, budgets, hosts):
    want = {(s, c, n, f) for s in seeds for c in budgets for n in hosts for f in FOLDS}
    got = []
    for r in rows:
        try:
            got.append(key(r))
        except (ValueError, KeyError) as ex:
            fail(f"{rel}: bad row ({ex})")
    if len(got) != len(set(got)):
        fail(f"{rel}: duplicate keys for seeds {seeds}")
    if set(got) != want:
        fail(f"{rel}: seeds {seeds}: {len(want - set(got))} planned runs missing, {len(set(got) - want)} unplanned")


def same(rel, field, ro, rn):
    vo = {json.dumps(r.get(field), sort_keys=True) for r in ro}
    vn = {json.dumps(r.get(field), sort_keys=True) for r in rn}
    if "null" in vo | vn:
        fail(f"{rel}: '{field}' missing on some rows")
    if len(vo) != 1 or vn != vo:
        fail(f"{rel}: '{field}' differs (old {sorted(vo)[:2]}, new {sorted(vn)[:2]})")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--check-only", action="store_true"); a = ap.parse_args()
    if len(MANIFEST) != 31:
        fail(f"manifest has {len(MANIFEST)} files, expected 31")
    if not a.check_only:
        try:
            os.close(os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            fail(f"{LOCK} exists: another merge is running (or crashed; remove the lock after checking)")
        if OUT.exists():
            os.remove(LOCK); fail(f"{OUT} exists; remove it first")
    try:
        publish(a.check_only)
    finally:
        if not a.check_only:
            os.remove(LOCK)


def publish(check_only):
    plan = []
    for rel, (budgets, hosts) in MANIFEST.items():
        fo, fn = OLD / rel, NEW / rel
        old, new = load(fo), load(fn)
        ro, rn = old["results"], new["results"]
        if any("error" in r for r in rn):
            fail(f"{fn}: error rows present")
        ro_ok = [r for r in ro if "error" not in r]
        check_grid(rel, ro_ok, OLD_SEEDS, budgets, hosts)
        check_grid(rel, rn, NEW_SEEDS, budgets, hosts)
        for r in ro_ok + rn:
            try:
                complete(rel, r)
            except (ValueError, KeyError, TypeError) as ex:
                fail(f"{rel}: row seed {r.get('seed')} fold {r.get('fold')} incomplete ({ex})")
            check_recipe(rel, f"config of seed {r.get('seed')} fold {r.get('fold')}", r.get("config"))
            if r.get("versions") != VERSIONS:
                fail(f"{rel}: versions {r.get('versions')} are not the Mac pins {VERSIONS}")
        check_recipe(rel, "old args", old["args"]); check_recipe(rel, "new args", new["args"])
        for field in ("config", "versions"):
            same(rel, field, ro_ok, rn)
        if rel in E2:
            if any("device" in r and r["device"] != "cpu" for r in ro_ok) or any(r.get("device") != "cpu" for r in rn):
                fail(f"{rel}: E2 rows for seeds 7/42/123 must have device absent or 'cpu' and seeds 456/789 device 'cpu'")
            if {producer_of(r) for r in ro_ok} != {"cpu"}:
                fail(f"{rel}: old E2 rows were not produced on the Mac CPU build")
            if any("source_digest" in r for r in ro_ok + rn):
                fail(f"{rel}: unexpected source_digest on E2 rows")
        else:
            if any(r.get("device") != "cpu" for r in ro_ok + rn):
                fail(f"{rel}: device is not 'cpu' on every row")
            if any(not (type(r.get("source_digest")) is str and re.fullmatch(r"[0-9a-f]{40}", r["source_digest"]))
                   for r in ro_ok + rn):
                fail(f"{rel}: source_digest missing or not a SHA-1")
            same(rel, "source_digest", ro_ok, rn)
        ao, an = dict(old["args"]), dict(new["args"])
        for k in ("seeds", "out"):
            ao.pop(k, None); an.pop(k, None)
        if rel in E2:
            for k, v in E2_LATE_ARGS.items():
                for side, h in (("old", ao), ("new", an)):
                    if k in h and (h[k] != v or type(h[k]) is not type(v)):
                        fail(f"{rel}: {side} args {k}={h[k]!r}, only the default {v!r} is accepted")
                    h.pop(k, None)
        if ao != an:
            fail(f"{rel}: run arguments differ: {sorted(k for k in set(ao) | set(an) if ao.get(k) != an.get(k))}")
        args = dict(old["args"]); args["seeds"] = list(OLD_SEEDS + NEW_SEEDS)
        args["merged_from"] = {"seeds_7_42_123": str(fo), "seeds_456_789": str(fn)}
        plan.append((rel, {"args": args, "results": ro_ok + rn}))
        print(f"[merge] ok {rel}: {len(ro_ok)} + {len(rn)} rows" + (f" ({len(ro) - len(ro_ok)} old error rows dropped)" if len(ro) > len(ro_ok) else ""))
    if check_only:
        print(f"[merge] check only: {len(plan)} files pass; nothing written"); return
    stage = Path(tempfile.mkdtemp(prefix=OUT.name + ".staging.", dir=OUT.parent))   # owned by this run only
    try:
        for rel, payload in plan:
            out = stage / rel; out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w") as fh:
                json.dump(payload, fh, indent=2)
        if OUT.exists():
            raise FileExistsError(f"{OUT} appeared during the merge")
        os.rename(stage, OUT)
    except Exception as ex:
        shutil.rmtree(stage, ignore_errors=True)
        fail(f"writing failed ({ex}); nothing published")
    print(f"[merge] wrote {len(plan)} files to {OUT}")


if __name__ == "__main__":
    main()
