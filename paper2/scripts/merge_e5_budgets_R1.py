"""Merge the verified five-seed results (paper2/results_R1_5seeds, written by scripts/merge_seeds_R1.py) with the added
E5 budgets (paper2/results_R1_local/e5_more_budgets: zero noise "clip" and eps 2, 1, 0.5, task and random, seeds
7 42 123 456 789, folds 0-4) into paper2/results_R1_e5full.

The output is an exact copy of all 31 files of paper2/results_R1_5seeds, byte-identical (checked by SHA-256 after the
copy), EXCEPT the two E5 files fl_E5/fl_R1_mlp_{task,random}.json. Each of those becomes the stored 75 rows (unchanged,
budgets inf / 8 / 4 x 5 seeds x 5 folds) plus the 100 new rows of that partition (budgets clip / 2 / 1 / 0.5 x 5 seeds x
5 folds). The merged file's "args" is the stored file's args with target_epsilons ["inf", "4", "8", "clip", "0.5", "1",
"2"] (stored budgets first, then the new ones in the order they were run) and a "merged_from" record pointing at the
five-seed file and the e5_more_budgets directory; nothing in either source is modified.

Every row of both E5 files -- stored and new -- is validated with the loader r1_c2_c3.load_fl, which recomputes
the common-cohort split from the pinned cache and frozen folds and checks config, device, library pins, split
fingerprint, test/validation cohorts and labels, host roster / sizes / steps, per-host sigma (calibrated for finite
budgets, 0.0 for clip, absent for inf) and epsilon replay, the round 1..50 trace with round-50 validation AUROC equal to
the saved validation scores, and the test AUROC recomputed from the saved test scores. In addition this script refuses to
write (exit 2) unless:
  - both the stored file and every new-budget file parse without duplicate object keys and have no .lock sibling;
  - the stored tree's JSON files are exactly the 31 relative paths of merge_seeds_R1.MANIFEST;
  - the stored header declares seeds 7 42 123 456 789 (ints), n_hosts [8], target_epsilons inf / 4 / 8, its partition and
    the row config recipe; every stored row has device "cpu", exactly the Mac library pins and a config identical in
    keys, types and values to the producer config fl_R1.run_config(r1_c2_c3.fl_args("mlp", partition, common=True));
  - the stored file is exactly its planned grid (inf / 8 / 4 x seeds 7 42 123 456 789 x folds 0-4), with integer seed /
    fold / n_hosts keys, exact budget encodings, no error / duplicate / unplanned row, and its rows agree on the split
    fields within each (seed, fold);
  - every new-budget file's header args equal the stored E5 args apart from seeds / target_epsilons / out / merged_from,
    and in addition declare seeds == [its seed], target_epsilons == [its budget], partition == its arm, n_hosts == [8]
    and out == its job directory;
  - every new-budget file holds exactly folds 0-4 for its one seed and its one budget (no error / duplicate / extra /
    foreign row), with integer keys, the producer's exact budget encoding (the string "clip" or the floats 0.5 / 1.0 /
    2.0), n_hosts 8, device "cpu", versions equal to the Mac pins, config identical to the stored E5 rows' config of the
    same partition, and split fields identical to the stored row of the same (partition, seed, fold);
  - one SHA-1 source_digest spans every row of both stored files and all forty new-budget files;
  - the new rows form the full grid {clip, 2, 1, 0.5} x 5 seeds x 5 folds per partition with no duplicates, and the task
    and random arms carry identical test_session_idx for every (seed, fold, budget).
A lock file (O_EXCL) admits one merge at a time; output is written to a staging folder owned by this run, then
the complete staging folder becomes paper2/results_R1_e5full in one atomic no-replace rename (macOS renamex_np with
RENAME_EXCL), so the destination never holds a partial tree and is never replaced; staging is removed in a finally clause.
Every file is parsed once: the rows checked here and by r1_c2_c3.load_fl (res=...) are the rows that are published.

--check-only validates the inputs and builds the plan without writing. --verify additionally requires that an existing
paper2/results_R1_e5full is byte-for-byte the merge of the current inputs (to reuse an existing output on a rerun instead
of failing or trusting it blindly).

usage (project root): python paper2/scripts/merge_e5_budgets_R1.py [--check-only | --verify]
"""
import argparse, ctypes, errno, hashlib, json, math, os, re, shutil, sys, tempfile
from pathlib import Path

from sklearn.metrics import roc_auc_score

ROOT = Path("paper2")
STORED = ROOT / "results_R1_5seeds"
BUD = ROOT / "results_R1_local" / "e5_more_budgets"
OUT = ROOT / "results_R1_e5full"
LOCK = OUT.with_name(OUT.name + ".merge.lock")
SEEDS = (7, 42, 123, 456, 789)
FOLDS = range(5)
E5_REL = {"task": "fl_E5/fl_R1_mlp_task.json", "random": "fl_E5/fl_R1_mlp_random.json"}
STORED_BUDGETS = ("inf", "8", "4")                       # label encodings present in the stored E5 files
NEW_BUDGETS = ("clip", "2", "1", "0.5")                  # directory labels of the added budgets
FL_EPS_STR = {"clip": "clip", "2": "2.0", "1": "1.0", "0.5": "0.5"}   # str(target_epsilon) used by r1_c2_c3.load_fl keys
OUT_TARGET_EPS = ["inf", "4", "8", "clip", "0.5", "1", "2"]   # stored order then run order
VERSIONS = {"opacus": "1.5.4", "torch": "2.12.0", "torch_geometric": "2.7.0"}
SPLIT_FIELDS = ("split_fingerprint", "test_session_idx", "test_labels", "val_session_idx", "host_ids", "host_sizes")
ARGS_IGNORE = ("seeds", "target_epsilons", "out", "merged_from")
NUM = {0.5: "0.5", 1.0: "1", 2.0: "2", 4.0: "4", 8.0: "8"}
RECIPE = ("arch", "mode", "raw_dir", "pooled", "partition", "rounds", "local_epochs", "batch_size", "lr", "hidden_dim",
          "folds", "val_frac", "delta", "max_grad_norm", "accountant", "eps_every", "val_cohort")   # header args == row config


def fail(msg):
    print(f"[merge-e5] FAIL: {msg}", file=sys.stderr); sys.exit(2)


def is_int(x):
    return type(x) is int                                # rejects bool and float (e.g. 789.0)


def lab(e):
    """Budget label from the producers' exact encodings ("clip", "inf", floats 0.5-8); anything else is a schema error."""
    if type(e) is str and e in ("clip", "inf"):
        return e
    if type(e) is float and e in NUM:
        return NUM[e]
    raise ValueError(f"target_epsilon {e!r}")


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
    except SystemExit:
        raise
    except Exception as ex:
        fail(f"{path} unreadable ({ex})")


def int_list(x, want):
    """header list of exact ints (rejects [7.0], [True])"""
    return type(x) is list and all(is_int(v) for v in x) and x == list(want)


def same(x, y):
    """type-exact deep equality (JSON text distinguishes true from 1 and 50 from 50.0)"""
    return json.dumps(x, sort_keys=True) == json.dumps(y, sort_keys=True)


def header_matches_config(a, cfg):
    return all(k in a and k in cfg and a[k] == cfg[k] and type(a[k]) is type(cfg[k]) for k in RECIPE)


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def row_key(what, r):
    """Exact integer (seed, n_hosts, fold) and exact budget label; anything else stops the merge."""
    s, n, f = r.get("seed"), r.get("n_hosts"), r.get("fold")
    if not (is_int(s) and is_int(n) and is_int(f)):
        fail(f"{what}: non-integer key seed={s!r} n_hosts={n!r} fold={f!r}")
    if n != 8:
        fail(f"{what}: n_hosts {n!r} is not 8")
    try:
        c = lab(r.get("target_epsilon"))
    except ValueError as ex:
        fail(f"{what}: {ex}")
    return (c, s, f)


def digests_of(d):
    return {r.get("source_digest") for r in d["results"] if "error" not in r}


def stored_e5(part, C):
    """Validate one stored E5 file (validating loader + grid); return (args, config, raw rows, {(seed, fold): split sig})."""
    rel = E5_REL[part]
    d = load(STORED / rel)
    rows = d["results"]
    if any("error" in r for r in rows):
        fail(f"stored E5 {part}: error row present")
    got = [row_key(f"stored E5 {part}", r) for r in rows]
    want = {(c, s, f) for c in STORED_BUDGETS for s in SEEDS for f in FOLDS}
    if len(got) != len(set(got)) or set(got) != want:
        fail(f"stored E5 {part}: not the planned grid inf/8/4 x 5 seeds x 5 folds ({len(rows)} rows)")
    want_cfg = C.fl_R1.run_config(C.fl_args("mlp", part, True))     # the expected producer config, type-exact
    if not all(same(r.get("config"), want_cfg) for r in rows):
        fail(f"stored E5 {part}: a row config is not exactly the producer config {want_cfg}")
    a = d["args"]
    if not (int_list(a.get("seeds"), SEEDS) and int_list(a.get("n_hosts"), [8]) and a.get("partition") == part
            and a.get("target_epsilons") == ["inf", "4", "8"]
            and header_matches_config(a, want_cfg)):
        fail(f"stored E5 {part}: header args do not declare its grid (seeds, n_hosts 8, inf/4/8, {part}) and row config")
    for r in rows:
        if r.get("device") != "cpu" or r.get("versions") != VERSIONS:
            fail(f"stored E5 {part} {row_key('stored', r)}: device/versions are not cpu + the Mac pins {VERSIONS}")
    val = C.load_fl(STORED / rel, "mlp", part, 8, True, "cpu", res=rows)   # validation of these parsed rows
    if len(val) != len(rows):
        fail(f"stored E5 {part}: the loader validated {len(val)} of {len(rows)} rows")
    canon = {}
    for r in rows:
        k = (r["seed"], r["fold"])
        sig = {fld: r.get(fld) for fld in SPLIT_FIELDS}
        if k in canon and canon[k] != sig:
            fail(f"stored E5 {part} seed {r['seed']} fold {r['fold']}: split fields differ across budgets")
        canon.setdefault(k, sig)
    return d["args"], want_cfg, rows, canon


def new_file(part, budlabel, seed, cfg, args_stored, canon, C):
    """Validate one new-budget file (validating loader + header/grid/key checks); return its 5 raw rows and the digest set."""
    rel = f"eps{budlabel}_s{seed}/fl_R1_mlp_{part}.json"
    path = BUD / rel
    d = load(path)
    rows = d["results"]
    a = d["args"]
    # header args: the stored recipe apart from the ignored fields, then the job-specific fields pinned to this run
    an = {k: v for k, v in a.items() if k not in ARGS_IGNORE}
    ao = {k: v for k, v in args_stored.items() if k not in ARGS_IGNORE}
    if an != ao:
        fail(f"{rel}: header args differ from stored E5 {part}: "
             f"{sorted(k for k in set(an) | set(ao) if an.get(k) != ao.get(k))}")
    if not int_list(a.get("seeds"), [seed]):
        fail(f"{rel}: header seeds {a.get('seeds')!r} is not [{seed}]")
    if a.get("target_epsilons") != [budlabel]:
        fail(f"{rel}: header target_epsilons {a.get('target_epsilons')!r} is not [{budlabel!r}]")
    if a.get("partition") != part:
        fail(f"{rel}: header partition {a.get('partition')!r} is not {part!r}")
    if not header_matches_config(a, cfg):
        fail(f"{rel}: header recipe differs from the row config")
    if not int_list(a.get("n_hosts"), [8]):
        fail(f"{rel}: header n_hosts {a.get('n_hosts')!r} is not [8]")
    if a.get("out") != f"paper2/results_R1_local/e5_more_budgets/eps{budlabel}_s{seed}":
        fail(f"{rel}: header out {a.get('out')!r} is not this job's directory")
    if any("error" in r for r in rows):
        fail(f"{rel}: error row present")
    got, out = [], {}
    for r in rows:
        c, s, f = row_key(rel, r)
        if s != seed or c != budlabel:
            fail(f"{rel}: foreign row (budget {c}, seed {s}) in the eps {budlabel} seed {seed} file")
        if r.get("device") != "cpu":
            fail(f"{rel}: device {r.get('device')!r} is not 'cpu'")
        if r.get("versions") != VERSIONS:
            fail(f"{rel}: versions {r.get('versions')} are not the Mac pins {VERSIONS}")
        if not same(r.get("config"), cfg):                    # cfg = the type-exact producer config (stored_e5)
            fail(f"{rel}: config is not exactly the stored E5 {part} producer config")
        sig = {fld: r.get(fld) for fld in SPLIT_FIELDS}
        if sig != canon[(s, f)]:
            bad = [fld for fld in SPLIT_FIELDS if r.get(fld) != canon[(s, f)][fld]]
            fail(f"{rel} fold {f}: split fields {bad} differ from the stored E5 {part} row")
        got.append((c, s, f)); out[(c, s, f)] = r
    if len(got) != len(set(got)) or set(got) != {(budlabel, seed, f) for f in FOLDS}:
        fail(f"{rel}: not exactly folds 0-4 for budget {budlabel} seed {seed} (got {sorted(got)})")
    val = C.load_fl(path, "mlp", part, 8, True, "cpu", res=rows)   # validation of these same parsed rows
    if set(val) != {(FL_EPS_STR[budlabel], seed, f) for f in FOLDS}:
        fail(f"{rel}: loader validated {sorted(val)}, not budget {budlabel} seed {seed} folds 0-4")
    return out, digests_of(d)


def publish(mode):
    if mode == "write" and OUT.exists():
        fail(f"{OUT} already exists; remove it first (or use --verify to compare it to the inputs)")
    if mode == "verify" and not OUT.exists():
        fail(f"{OUT} does not exist; nothing to verify")
    saved_argv = sys.argv
    sys.argv = [saved_argv[0], "--root", "results_R1_5seeds", "--seeds", "7", "42", "123", "456", "789"]
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import merge_seeds_R1 as MS
        import r1_c2_c3 as C                                     # parses this argv at import; loads the pinned cache
    finally:
        sys.argv = saved_argv

    manifest = set(MS.MANIFEST)
    if len(manifest) != 31 or set(E5_REL.values()) - manifest:
        fail(f"merge_seeds_R1.MANIFEST is not the expected 31 paths including the two E5 files")
    tree = {p.relative_to(STORED).as_posix() for p in STORED.rglob("*.json")}
    if tree != manifest:
        fail(f"stored tree is not exactly the 31 MANIFEST paths: "
             f"{sorted(tree ^ manifest)[:5]}")

    stored, new, digests = {}, {}, set()
    for part in ("task", "random"):
        args, cfg, srows, canon = stored_e5(part, C)
        digests |= digests_of({"results": srows})
        rowmap = {}
        for budlabel in NEW_BUDGETS:
            for seed in SEEDS:
                rows, dg = new_file(part, budlabel, seed, cfg, args, canon, C)
                rowmap.update(rows); digests |= dg
        if set(rowmap) != {(c, s, f) for c in NEW_BUDGETS for s in SEEDS for f in FOLDS} or len(rowmap) != 100:
            fail(f"E5 {part}: new rows are not the full grid {{clip,2,1,0.5}} x 5 seeds x 5 folds ({len(rowmap)} rows)")
        stored[part] = (args, srows); new[part] = rowmap
    if not (len(digests) == 1 and re.fullmatch(r"[0-9a-f]{40}", next(iter(digests)) or "")):
        fail(f"rows must carry one SHA-1 source_digest across both partitions and all new files (found {digests})")
    for k in new["task"]:
        if new["task"][k]["test_session_idx"] != new["random"][k]["test_session_idx"]:
            fail(f"E5 {k}: task and random new rows have different test sessions")

    plan = {rel: None for rel in manifest}                      # None marks a byte copy of the stored file
    for part, rel in E5_REL.items():
        args, srows = stored[part]
        order = sorted(new[part], key=lambda k: (NEW_BUDGETS.index(k[0]), SEEDS.index(k[1]), k[2]))
        out_args = dict(args)
        out_args["target_epsilons"] = list(OUT_TARGET_EPS)
        out_args["merged_from"] = {"five_seed": str(STORED / rel), "new_budgets": str(BUD)}
        plan[rel] = {"args": out_args, "results": list(srows) + [new[part][k] for k in order]}
        print(f"[merge-e5] ok {rel}: {len(srows)} stored + {len(order)} new rows")
    if mode == "check":
        print(f"[merge-e5] check only: {len(plan)} files pass (29 to copy, 2 E5 merged); nothing written"); return
    if mode == "verify":
        cur = {p.relative_to(OUT).as_posix() for p in OUT.rglob("*.json")}
        if cur != manifest:
            fail(f"existing {OUT} is not the 31 expected files: {sorted(cur ^ manifest)[:5]}")
        bad = [rel for rel, payload in plan.items()
               if (OUT / rel).read_bytes() != ((STORED / rel).read_bytes() if payload is None
                                               else json.dumps(payload, indent=2).encode())]
        if bad:
            fail(f"existing {OUT} differs from the merge of the current inputs: {bad}")
        print(f"[merge-e5] verify: existing {OUT} is byte-for-byte the merge of the current inputs ({len(plan)} files)")
        return

    stage = Path(tempfile.mkdtemp(prefix=OUT.name + ".staging.", dir=OUT.parent))
    try:
        for rel, payload in plan.items():
            dst = stage / rel; dst.parent.mkdir(parents=True, exist_ok=True)
            if payload is None:
                src = STORED / rel
                shutil.copyfile(src, dst)
                if hashlib.sha256(src.read_bytes()).hexdigest() != hashlib.sha256(dst.read_bytes()).hexdigest():
                    raise ValueError(f"copy of {rel} is not byte-identical")
            else:
                with open(dst, "w") as fh:
                    json.dump(payload, fh, indent=2)
        # one atomic no-replace rename of the complete staging folder (macOS renamex_np + RENAME_EXCL): the destination
        # either does not exist or holds all 31 files; an existing destination is never replaced
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.renamex_np(os.fsencode(stage), os.fsencode(OUT), 0x00000004) != 0:      # RENAME_EXCL
            en = ctypes.get_errno()
            raise FileExistsError(OUT) if en == errno.EEXIST else OSError(en, os.strerror(en), str(OUT))
    except FileExistsError:
        fail(f"{OUT} already exists; remove it first")
    except Exception as ex:
        fail(f"writing failed ({ex}); nothing published")
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    print(f"[merge-e5] wrote {len(plan)} files to {OUT}")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check-only", action="store_true"); g.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    mode = "check" if a.check_only else "verify" if a.verify else "write"
    if mode == "write":
        try:
            os.close(os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            fail(f"{LOCK} exists: another merge is running (or crashed; remove the lock after checking)")
    try:
        publish(mode)
    finally:
        if mode == "write":
            os.remove(LOCK)


if __name__ == "__main__":
    main()
