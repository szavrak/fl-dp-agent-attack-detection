#!/usr/bin/env python3
"""Grid completion (after selection; reporting only).

Runs the 30 completion cells (fixed list below) so that the reported grids have no empty cells: centralized lr
{3e-4, 6e-4, 1e-3, 2e-3, 3e-3, 5e-3, 8e-3, 1e-2, 3e-2} x epochs {25, 50, 100, 150, 200, 300, 500} (batch 64, C 1, eps 4)
and FL lr {3e-4, ..., 1e-2, 3e-2} x T {50, 100, 200, 300} x L {1, 2, 5} (batch 64, C 1, eps 4, 4 hosts). Commands and
output folders are exactly those of run_tuning_queue.py (central_job, fl_job). Mac only.
Preflight (nothing starts otherwise, exit 2): run from this checkout's project root; Darwin, torch 2.12.0, no CUDA (the
FL trainer picks CUDA when present); both Mac selection manifests final, no pending cells, current registry SHA-256, with
the global and five fold-final choices and their finite unrounded validation means.
A completion cell is skipped only when the selectors' validators (tune_select_v2.Cells / fl_tune_select.Cells) find all 15
valid eps-4 runs of its configuration; otherwise its command is dispatched and the trainer resumes it. Afterwards every
completion cell is validated again: exit 0 only if all 30 are complete, 1 otherwise. Registry and manifests are only read.

usage (project root): python paper2/scripts/complete_grid_R1.py [--workers 5] [--threads 2] [--dry-run]
"""
import argparse, json, os, platform, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

def die(msg):
    print(f"[complete] {msg}", file=sys.stderr, flush=True)
    sys.exit(2)


if Path.cwd().resolve() != Path(__file__).resolve().parent.parent.parent:
    die("run from the project root of this checkout (the folder that contains paper2/)")
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:                               # both read the registry at import: a failure is a preflight failure (exit 2)
    import run_tuning_queue as Q  # noqa: E402
    from _tune_common import TAG, REG_SHA, central_cell_ok, fl_cell_ok  # noqa: E402
except (SystemExit, Exception) as ex:
    die(f"preflight: loading the queue / registry failed: {ex!r}")

TAG.setdefault(8e-3, "8e-3")       # same folder name as the screening cells lr8e-3_C1.0_e{50,100}; ladders unchanged
ROOT = "paper2/results_R1_local"
CENTRAL = [(3e-4, 25), (3e-4, 150), (6e-4, 25), (6e-4, 150), (1e-3, 150), (2e-3, 25), (2e-3, 150), (3e-3, 25),
           (5e-3, 150), (8e-3, 25), (8e-3, 150), (8e-3, 200), (8e-3, 300), (8e-3, 500), (1e-2, 150),
           (3e-2, 25), (3e-2, 150), (3e-2, 200), (3e-2, 300), (3e-2, 500)]
FL = [(3e-2, 64, 1.0, T, L) for T in (50, 100, 200, 300) for L in (1, 2, 5) if (T, L) not in ((100, 1), (200, 1))]
MANIFESTS = {"central_manifest_mac.json": ("tune_select_v2.py", central_cell_ok),
             "fl_manifest_mac.json": ("fl_tune_select.py", fl_cell_ok)}


def guarded(what, fn):
    """Run a setup step; any failure (exception, or an exit other than the validators' exit 2) becomes exit 2."""
    try:
        return fn()
    except SystemExit as ex:                                  # always a diagnostic on stderr, always exit 2
        die(f"{what}: exit {ex.code!r}")
    except Exception as ex:
        die(f"{what}: {ex!r}")


def ckey(c):
    return "|".join(f"{x:g}" for x in c)                      # the selectors' val_means key (lr|E, lr|B|C|T|L)


def preflight():
    """Platform, and both Mac manifests final with the global and five fold choices and their unrounded validation means
    (the references of the exceedance check in grid_tables_R1.py). Any failure: exit 2, nothing starts."""
    import math
    try:
        import torch
    except (SystemExit, Exception) as ex:
        die(f"preflight: importing torch failed: {ex!r}")
    if platform.system() != "Darwin" or torch.__version__ != Q.TORCH["mac"] or torch.cuda.is_available():
        die(f"preflight: needs Darwin, torch {Q.TORCH['mac']}, no CUDA "
            f"(got {platform.system()}, {torch.__version__}, cuda={torch.cuda.is_available()})")
    fin = lambda x: isinstance(x, float) and math.isfinite(x)
    for name, (sel, cell_ok) in MANIFESTS.items():
        p = Path(ROOT) / "selection" / name
        try:
            m = json.loads(p.read_bytes())
            ok = m.get("selector") == sel and m.get("platform") == "mac" and m.get("stage") == "final" \
                and m.get("pending_cells") == [] and m.get("registry_sha256") == REG_SHA
            gc = tuple(m["global"]["final"])
            fc = [tuple(m["nested"][str(f)]["final"]) for f in range(5)]
            if not (cell_ok(gc) and all(cell_ok(c) for c in fc)):        # exact registry cells before any key lookup
                die(f"preflight: {p}: a final choice is not a registry cell")
            vm = m["val_means"]
            g = vm[ckey(gc)]["global"]
            folds = [vm[ckey(c)]["folds"][f] for f, c in enumerate(fc)]
            ok = ok and fin(g) and len(m["nested"]) == 5 and all(fin(x) for x in folds)
        except Exception as ex:
            die(f"preflight: {p}: {ex!r}")
        if not ok:
            die(f"preflight: {p} is not a final Mac selection manifest of the current registry with the global and "
                "five fold choices and their validation means")


def complete(validators):
    """{cell: True/False}: all 15 valid eps-4 runs present (selector validators; malformed rows exit 2)."""
    C, F = validators
    return {**{("central", c): C.get(c) is not None for c in CENTRAL}, **{("fl", c): F.get(c) is not None for c in FL}}


def validators():
    import tune_select_v2, fl_tune_select
    return tune_select_v2.Cells(ROOT), fl_tune_select.Cells(ROOT)


def main():
    ap = argparse.ArgumentParser()
    def positive(x):
        v = int(x)
        if v < 1:
            raise argparse.ArgumentTypeError("must be >= 1")
        return v
    ap.add_argument("--workers", type=positive, default=5)          # argparse errors exit 2
    ap.add_argument("--threads", type=positive, default=2)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    guarded("preflight", preflight)
    done = guarded("validating the completion cells", lambda: complete(validators()))
    J = [Q.central_job("mac", *c) for c in CENTRAL if not done[("central", c)]] + \
        [Q.fl_job("mac", *c) for c in FL if not done[("fl", c)]]
    J.sort(key=lambda j: -j[2])                                  # longest first
    print(f"[complete] {len(CENTRAL) + len(FL)} completion cells, {sum(done.values())} already complete; dispatching "
          f"{len(J)} ({sum(j[0] == 'central' for j in J)} centralized, {sum(j[0] == 'fl' for j in J)} federated); "
          f"{a.workers} workers x {a.threads} threads", flush=True)
    if a.dry_run:
        for j in J:
            print(j[0], j[1], " ".join(j[3]))
        return
    logdir = Path(ROOT) / "logs/tuning_queue"
    guarded("creating the log folder", lambda: logdir.mkdir(parents=True, exist_ok=True))
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads))

    def run(j):
        kind, tag, _, cmd = j
        t0 = time.time()
        try:
            with open(logdir / f"{kind}_{tag}.log", "a") as fh:
                rc = subprocess.run([sys.executable, "-u", *cmd], stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
        except OSError as ex:
            print(f"[complete] could not start {kind} {tag}: {ex!r}", flush=True)
            rc = -1
        print(f"[complete] {'done' if rc == 0 else f'FAILED rc={rc}'} {kind} {tag} ({(time.time() - t0) / 60:.0f} min)",
              flush=True)
        return rc

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(run, J))
    done = guarded("validating the completion cells", lambda: complete(validators()))   # fresh validation
    bad = [k for k, v in done.items() if not v]
    print(f"[complete] finished: {len(done) - len(bad)} of {len(done)} completion cells complete"
          + (f"; incomplete: {bad}" if bad else ""), flush=True)
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
