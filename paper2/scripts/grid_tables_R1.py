#!/usr/bin/env python3
"""Full tuning grids for the paper (Mac, eps = 4, MLP) and the exceedance check (no completion cell may exceed the
selected settings in validation AUROC).
Analysis only.

Grids (no empty cells): centralized lr {3e-4, 6e-4, 1e-3, 2e-3, 3e-3, 5e-3, 8e-3, 1e-2, 3e-2} x epochs {25, 50, 100,
150, 200, 300, 500} (batch 64, C 1); FL (4 hosts) lr {3e-4, 6e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2, 3e-2} x total local
epochs T {50, 100, 200, 300} x local epochs per round L {1, 2, 5} (batch 64, C 1). Every cell is read and validated by
the selectors' own row validators (tune_select_v2.Cells._check / fl_tune_select.Cells._check) on ONE
parse of each file (duplicate JSON members rejected; exactly one eps-4 record per (seed, fold) in the raw file; the
shared fl_E4 file's rows must all pass the selector's eligibility rule), with the folder tag of lr 8e-3 added as in
complete_grid_R1.py. Every AUROC is RECOMPUTED EXACTLY (rational Mann-Whitney with average ranks) from the saved scores
(final-epoch / final-round validation scores; test scores). The manifests must be the final Mac selection manifests
of the current registry (selector, platform, device / torch, stage, registry SHA-256, no pending cells, typed fold and
global choices inside the grid, FL source digest), and their frozen val_means references must reconcile with the
recomputed means within 1e-9. Printed: mean validation and mean test
AUROC per cell (15 runs). Exceedance check (strict >, recomputed values): (a) the cell with the highest mean validation
AUROC over all 15 pairs must be the global choice of the final Mac manifest; (b) within each outer fold, no cell may have
a higher mean validation AUROC over the 3 seeds than that fold's final choice. Exit 0 = both hold; 1 = an exceedance
(reported); 2 = invalid or missing input.

usage (project root): python paper2/scripts/grid_tables_R1.py paper2/results_R1_local
"""
import argparse, json, statistics as st, sys
from pathlib import Path


def _early_fail(msg):
    print("INPUT INVALID:", msg)
    sys.exit(2)


if Path.cwd().resolve() != Path(__file__).resolve().parent.parent.parent:
    _early_fail("run from the project root of this checkout (the folder that contains paper2/)")
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from sklearn.metrics import roc_auc_score  # noqa: E402
    import tune_select_v2 as TS  # noqa: E402
    import fl_tune_select as FTS  # noqa: E402
    from fractions import Fraction  # noqa: E402
    from _tune_common import (TAG, SEEDS, FOLDS, REG_SHA, PLATFORM, fail, is_int, platform_of, same_json,  # noqa: E402
                              central_cell_ok, fl_cell_ok, eps4_ok)
    import _tune_common as _TC  # noqa: E402

    def _no_dup(pairs):
        keys = [k for k, _ in pairs]
        if len(keys) != len(set(keys)):
            raise ValueError(f"duplicate JSON keys {sorted({k for k in keys if keys.count(k) > 1})}")
        return dict(pairs)
    json.loads(_TC._REG_BYTES, object_pairs_hook=_no_dup)     # the very registry bytes _tune_common decoded
except (SystemExit, Exception) as ex:
    _early_fail(f"loading the analysis modules / tuning registry failed: {ex!r}")
if not (is_int(FOLDS) and FOLDS == 5 and len(SEEDS) == 3 and all(is_int(x) for x in SEEDS)
        and tuple(SEEDS) == (7, 42, 123)):
    _early_fail(f"registry seeds {SEEDS} / folds {FOLDS} are not the frozen 7, 42, 123 / 5")
TAG.setdefault(8e-3, "8e-3")                                   # folder name of the lr 8e-3 cells (as complete_grid_R1)

C_LRS = (3e-4, 6e-4, 1e-3, 2e-3, 3e-3, 5e-3, 8e-3, 1e-2, 3e-2)
C_EP = (25, 50, 100, 150, 200, 300, 500)
F_LRS = (3e-4, 6e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2, 3e-2)
F_TL = tuple((T, L) for T in (50, 100, 200, 300) for L in (1, 2, 5))
MANIFESTS = {"centralized": "selection/central_manifest_mac.json", "FL": "selection/fl_manifest_mac.json"}
KEYS = [(s, f) for s in SEEDS for f in range(FOLDS)]
# cells the selection evaluated (registry factorials + the boundary points it ran), i.e. the cells that must carry a
# frozen val_means entry; the other displayed cells have no frozen selection entry (screening-stage cells such as
# lr 8e-3 at 50 / 100 epochs, and the 30 completion cells)
FROZEN = {"centralized": {(lr, E) for lr in (3e-4, 6e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2) for E in (50, 100, 200, 300, 500)}
          | {(5e-3, 25), (1e-2, 25), (3e-2, 50)},
          "FL": {(lr, 64, 1.0, T, L) for lr in (3e-4, 6e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2)
                 for T in (50, 100, 200, 300) for L in (1, 2, 5)} | {(3e-2, 64, 1.0, 100, 1), (3e-2, 64, 1.0, 200, 1)}}


def exact_auc(labels, scores):
    """AUROC as an exact rational (Mann-Whitney with average ranks for tied scores)."""
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    rank, i = [Fraction(0)] * len(scores), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            rank[order[k]] = Fraction(i + j + 2, 2)               # average of the 1-based ranks i+1 .. j+1
        i = j + 1
    pos = [r for r, y in zip(rank, labels) if y == 1]
    n_pos, n_neg = len(pos), len(labels) - len(pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC needs both classes")
    return (sum(pos) - Fraction(n_pos * (n_pos + 1), 2)) / (n_pos * n_neg)


OWN = Path(__file__).resolve().parent.parent / "results_R1_local"      # this checkout's own Mac results folder


def inside_own(path):
    """The file the path really points to must lie inside OWN (no link out of it), else exit 2."""
    rp = Path(path).resolve()
    if OWN.is_symlink() or OWN.resolve() not in rp.parents:
        fail(f"{path} resolves to {rp}, outside this checkout's results folder {OWN}")
    return rp


def read_raw(path):
    """Parse a results file once (its real path inside OWN), rejecting duplicate JSON members anywhere."""
    path = inside_own(path)
    try:
        res = json.loads(Path(path).read_bytes(), object_pairs_hook=_no_dup)["results"]
        assert isinstance(res, list) and all(isinstance(r, dict) for r in res)
        return res
    except Exception as ex:
        fail(f"{path}: {ex!r}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("root"); a = ap.parse_args()
    plat, dev, build = platform_of(a.root)
    own = OWN
    if plat != "mac" or own.is_symlink() or not own.is_dir() or Path(a.root).resolve() != own:
        fail("the reported grids are this checkout's own Mac results folder paper2/results_R1_local (not a link)")
    grids = {"centralized": {}, "FL": {}}
    CC, FC = TS.Cells(a.root), FTS.Cells(a.root)
    is4 = lambda r: eps4_ok(r.get("target_epsilon"), "error" in r)
    for kind, cells in (("centralized", [(lr, E) for lr in C_LRS for E in C_EP]),
                        ("FL", [(lr, 64, 1.0, T, L) for lr in F_LRS for T, L in F_TL])):
        for c in cells:                                           # ONE parse per file; checked, validated, scored
            path = TS.path_of(a.root, c) if kind == "centralized" else FTS.path_of(a.root, c)
            raw = read_raw(path)
            if kind == "FL" and c == FTS.BASE:                    # shared E4 file: every row eligible (selector rule)
                A0 = FTS.args_for(c)
                for r in raw:
                    e = r.get("target_epsilon")
                    legit = same_json(r.get("config"), FTS.fl_R1.run_config(A0)) and is_int(r.get("n_hosts")) \
                        and r["n_hosts"] == 4 and is_int(r.get("seed")) and r["seed"] in SEEDS \
                        and is_int(r.get("fold")) and 0 <= r["fold"] < FOLDS and ("error" not in r or FTS.is_failure(r)) \
                        and (e in ("clip", "inf") and isinstance(e, str) or type(e) is float and e in FTS.E4_BUDGETS
                             or FTS.is_failure(r) and is_int(e) and e in FTS.E4_BUDGETS)
                    if not legit:
                        fail(f"{path}: row with budget {e!r} is not a planned-config row at an E4 budget")
                raw = [r for r in raw if is4(r)]
            elif not all(is4(r) for r in raw):
                fail(f"{path}: rows at other budgets or with mistyped budgets")
            ks = [(r.get("seed"), r.get("fold")) for r in raw]   # raw roster: one eps-4 record per (seed, fold)
            if len(ks) != len(set(ks)) or set(ks) != set(KEYS):
                fail(f"{path}: the eps-4 records are not exactly one per (seed, fold) (duplicates, a failure record "
                     "beside a success, or missing)")
            rows = {}
            for r in raw:
                try:
                    if kind == "centralized":
                        sf = CC._check(r, c, TS.args_for(c), path, rows)
                    else:
                        sf = FC._check(r, c, FTS.args_for(c), path, FC.graphs, rows)
                except (AttributeError, KeyError, TypeError, ValueError, IndexError, OverflowError,
                        ZeroDivisionError) as ex:
                    fail(f"{path}: malformed row: {ex!r}")
                if sf is None:
                    fail(f"{path}: failure record for {(r.get('seed'), r.get('fold'))}")
                rows[sf] = r
            grids[kind][c] = rows
    val, test = {}, {}
    for kind, g in grids.items():
        for c, rows in g.items():
            for k in KEYS:
                r = rows[k]
                val[(kind, c, *k)] = exact_auc(r["val_labels"], r["val_scores"])
                test[(kind, c, *k)] = exact_auc(r["test_labels"], r["test_scores"])
    m15 = lambda D, kind, c: sum(D[(kind, c, s, f)] for s, f in KEYS) / len(KEYS)          # exact rationals
    m3 = lambda D, kind, c, f: sum(D[(kind, c, s, f)] for s in SEEDS) / len(SEEDS)
    exceed, lines = False, ["\nExceedance check (validation, exact rational AUROC means, strict >)"]
    _, mac_dev, mac_torch = PLATFORM["results_R1_local"]
    for kind, mp in MANIFESTS.items():
        sel, cell_ok = ("tune_select_v2.py", central_cell_ok) if kind == "centralized" else ("fl_tune_select.py", fl_cell_ok)
        path = Path(a.root) / mp
        try:
            m = json.loads(inside_own(path).read_bytes(), object_pairs_hook=_no_dup)
            ok = isinstance(m, dict) and m.get("selector") == sel and m.get("platform") == "mac" and "mode" not in m \
                and m.get("device") == mac_dev and m.get("torch") == mac_torch and m.get("stage") == "final" \
                and m.get("registry_sha256") == REG_SHA and m.get("pending_cells") == [] \
                and isinstance(m.get("written"), str) and bool(m["written"].strip()) \
                and isinstance(m.get("nested"), dict) and set(m["nested"]) == {str(f) for f in range(FOLDS)} \
                and (kind == "centralized" or m.get("fl_digest") == FTS.DIGEST)
            g = tuple(m["global"]["final"]) if ok else None
            fc = {f: tuple(m["nested"][str(f)]["final"]) for f in range(FOLDS)} if ok else {}
            vm = m["val_means"] if ok else {}
        except Exception as ex:
            fail(f"{mp}: {ex!r}")
        if not ok or not cell_ok(g) or not all(cell_ok(c) for c in fc.values()) or g not in grids[kind] \
                or any(c not in grids[kind] for c in fc.values()):
            fail(f"{mp}: not a final {sel} Mac manifest of the current registry (typed choices in the reported grid, "
                 "no pending cells)")
        key = (lambda c: f"{c[0]:g}|{c[1]}") if kind == "centralized" else (lambda c: "|".join(f"{x:g}" for x in c))
        try:                                                      # frozen references reconcile with the recomputation
            refs = [(vm[key(g)]["global"], m15(val, kind, g))] + \
                   [(vm[key(fc[f])]["folds"][f], m3(val, kind, fc[f], f)) for f in range(FOLDS)]
        except Exception as ex:
            fail(f"{mp}: frozen val_means references missing: {ex!r}")
        if not all(type(x) is float and abs(x - float(y)) <= 1e-9 for x, y in refs):
            fail(f"{mp}: frozen val_means references do not match the recomputed validation means")
        frozen = {c for c in grids[kind] if key(c) in vm}        # exactly the cells the selection evaluated
        if frozen != FROZEN[kind]:
            fail(f"{mp}: frozen val_means cover {len(frozen)} displayed cells, expected exactly {len(FROZEN[kind])} "
                 f"(missing {sorted(FROZEN[kind] - frozen)[:5]}, unexpected {sorted(frozen - FROZEN[kind])[:5]})")
        n_rec = 0                                                 # every one of them reconciles
        for c in sorted(frozen):
            ent = vm[key(c)]
            if not (isinstance(ent, dict) and type(ent.get("global")) is float
                    and abs(ent["global"] - float(m15(val, kind, c))) <= 1e-9 and isinstance(ent.get("folds"), list)
                    and len(ent["folds"]) == FOLDS and all(type(x) is float for x in ent["folds"])
                    and all(abs(ent["folds"][f] - float(m3(val, kind, c, f))) <= 1e-9 for f in range(FOLDS))):
                fail(f"{mp}: frozen val_means of cell {c} do not match the recomputed validation means")
            n_rec += 1
        gv = m15(val, kind, g)
        above = [(c, m15(val, kind, c)) for c in grids[kind] if c != g and m15(val, kind, c) > gv]
        lines.append(f"  {kind}: global choice {g}, mean validation {float(gv):.6f} (frozen {refs[0][0]:.6f}; "
                     f"{n_rec} cells with frozen entries reconciled); cells above it: "
                     + (", ".join(f"{c} {float(v):.6f}" for c, v in above) if above else "none"))
        exceed |= bool(above)
        for f in range(FOLDS):
            fv = m3(val, kind, fc[f], f)
            above = [(c, m3(val, kind, c, f)) for c in grids[kind] if c != fc[f] and m3(val, kind, c, f) > fv]
            lines.append(f"    fold {f}: choice {fc[f]}, mean validation {float(fv):.6f}; cells above it: "
                         + (", ".join(f"{c} {float(v):.6f}" for c, v in above) if above else "none"))
            exceed |= bool(above)
    print(f"[grid-tables] {a.root} ({dev}, torch {build}); eps 4, MLP, batch 64, C 1; mean AUROC over 15 runs (3 seeds "
          f"x 5 folds), recomputed exactly from the saved scores; {len(grids['centralized'])} centralized + "
          f"{len(grids['FL'])} FL cells, all validated")
    for name, D in (("VALIDATION", val), ("TEST", test)):
        print(f"\nCentralized, {name} AUROC; rows lr, columns epochs")
        print(f"{'lr':>6s} " + " ".join(f"{E:>6d}" for E in C_EP))
        for lr in C_LRS:
            print(f"{TAG[lr]:>6s} " + " ".join(f"{float(m15(D, 'centralized', (lr, E))):6.3f}" for E in C_EP))
    for name, D in (("VALIDATION", val), ("TEST", test)):
        print(f"\nFL (4 hosts), {name} AUROC; rows lr, columns T/L (total local epochs / local epochs per round)")
        print(f"{'lr':>6s} " + " ".join(f"{f'{T}/{L}':>6s}" for T, L in F_TL))
        for lr in F_LRS:
            print(f"{TAG[lr]:>6s} " + " ".join(f"{float(m15(D, 'FL', (lr, 64, 1.0, T, L))):6.3f}" for T, L in F_TL))
    print("\n".join(lines))              # tables and check lines only after both manifests are validated
    print("\nRESULT: " + ("EXCEEDANCE FOUND (report it)" if exceed else
                          "no cell of the complete grids exceeds the selected settings on validation"))
    sys.exit(1 if exceed else 0)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException as ex:
        fail(f"unexpected error: {ex!r}")
