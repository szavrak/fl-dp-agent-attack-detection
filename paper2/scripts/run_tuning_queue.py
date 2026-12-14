#!/usr/bin/env python3
"""Run the frozen tuning factorials (tuning_registry_R1.json) on one machine with K parallel workers.

Builds every job of the registry (centralized lr x epochs; federated lr x total local epochs x local epochs; federated
batch x C screen), skips cells whose results exist elsewhere (centralized lr 1e-3 at 50/100 epochs live in tune/b64_e50,
b64_e100; the planned FL cell lr 1e-3 / 50 / 1 lives in fl_E4), and runs the rest through the trainers
(dp_supervised.py, fl_R1.py), centralized jobs first, longest first. The trainers resume, lock their output files and
check their own rows, so a restarted queue continues where it stopped. Each job writes its own log; a status line per
finished job goes to stdout.

Before launch (not in --dry-run) a preflight checks the torch build (Mac 2.12.0; Colab 2.14.1+cu130 with an active CUDA L4,
because fl_R1.py falls back to CPU without CUDA) and that the reused cells of the selected --kind exist with 15 error-free
float eps-4 rows of the planned configuration (FL: 4 hosts) for exactly the registered 15 (seed, fold) keys (trainer failure records and other configurations
ignored; the selectors validate every row); otherwise exit 2 and nothing is started.
--from-manifest M runs instead the pending cells of a selector manifest (tune_select_v2.py / fl_tune_select.py, selection or
--locked mode; same registry SHA-256; its platform must be --machine; centralized cells only from tune_select_v2.py, FL
cells only from fl_tune_select.py): every cell must be one the registry can request (_tune_common.central_cell_ok /
fl_cell_ok), duplicates are dropped, --kind must not exclude any of them, and they use the same commands, settings and
output paths as the grid (centralized lr 1e-3 at 25 / 50 / 100 ep resume in tune/b64_e{E}; the planned FL cell is never
pending). Reused files that the manifest's jobs repair are exempt from the preflight completeness check. Exit 1 if any job failed (the other
jobs still finish), 0 if all succeeded.

usage (project root): python paper2/scripts/run_tuning_queue.py --machine mac --workers 5 [--threads 2] [--kind all|central|fl]
       [--dry-run]   (Colab: --machine colab writes to results_R1/ and expects torch 2.14.1+cu130 on an L4)
"""
import argparse, json, os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REG = json.load(open(Path(__file__).resolve().parent.parent / "tuning_registry_R1.json"))
TORCH = {"mac": "2.12.0", "colab": "2.14.1+cu130"}
REUSED = {"central": {"tune/b64_e50/e2_dp_mlp_content.json": (1e-3, 50), "tune/b64_e100/e2_dp_mlp_content.json": (1e-3, 100)},
          "fl": {"fl_E4/fl_R1_mlp_task.json": (1e-3, 64, 1.0, 50, 1)}}      # reused file -> its planned cell
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _tune_common import TAG, REG_SHA, SEEDS, FOLDS, is_int, central_cell_ok, fl_cell_ok  # noqa: E402   (incl. the registry's outside points)


def root_of(machine):
    return "paper2/results_R1_local" if machine == "mac" else "paper2/results_R1"


def central_job(machine, lr, E):
    tag = f"lr{TAG[lr]}_C1.0_e{E}"
    out = f"tune/b64_e{E}" if lr == 1e-3 and E in (25, 50, 100) else f"tune_ext/{tag}"   # screening fits live in tune/
    cmd = ["paper2/scripts/dp_supervised.py", "--arch", "mlp", "--mode", "content", "--pooled", "--epsilons", "4",
           "--seeds", "7", "42", "123", "--epochs", str(E), "--batch-size", "64", "--lr", str(lr),
           "--max-grad-norm", "1.0", "--val-split", "task", "--expect-torch", TORCH[machine],
           "--out", f"{root_of(machine)}/{out}"]
    return ("central", tag, E * 1.0, cmd)


def fl_job(machine, lr, B, C, T, L):
    if T % L:
        sys.exit(f"invalid FL schedule T={T} L={L}")
    tag = f"lr{TAG[lr]}_B{B}_C{C}_T{T}_L{L}"
    cmd = ["paper2/scripts/fl_R1.py", "--arch", "mlp", "--pooled", "--partition", "task", "--val-cohort", "per_host",
           "--n-hosts", "4", "--rounds", str(T // L), "--local-epochs", str(L), "--lr", str(lr), "--batch-size", str(B),
           "--max-grad-norm", str(C), "--seeds", "7", "42", "123", "--target-epsilons", "4",
           "--out", f"{root_of(machine)}/fl_tune/{tag}"]
    return ("fl", tag, T * 1.06, cmd)


def jobs(machine):
    out = []
    cz = REG["centralized"]
    for lr in REG["learning_rates"]:
        for E in cz["epochs"]:
            if lr == 1e-3 and E in (50, 100):
                continue                                   # tune/b64_e50, tune/b64_e100
            out.append(central_job(machine, lr, E))
    fz = REG["federated"]
    fl = lambda *c: fl_job(machine, *c)
    for lr in REG["learning_rates"]:
        for T in fz["total_local_epochs"]:
            for L in fz["local_epochs_per_round"]:
                if (lr, T, L) == (1e-3, 50, 1):
                    continue                               # planned E4 cell (fl_E4)
                out.append(fl(lr, 64, 1.0, T, L))
    sc = fz["screen"]
    for B in sc["batch_size"]:
        for C in sc["max_grad_norm"]:
            if (B, C) == (64, 1.0):
                continue                                   # main-grid cell
            a = sc["anchor"]
            out.append(fl(a["lr"], B, C, a["total_local_epochs"], a["local_epochs_per_round"]))
    # centralized first, then federated; longest first within each group
    return sorted(out, key=lambda j: (j[0] != "central", -j[2]))


def manifest_jobs(machine, path):
    """Pending cells of a selector manifest (outside points, screen follow-ups), longest first."""
    try:
        m = json.loads(Path(path).read_bytes())
        kinds = {"tune_select_v2.py": "central", "fl_tune_select.py": "fl"}
        ok = isinstance(m, dict) and m.get("registry_sha256") == REG_SHA and m.get("stage") == "pending" \
            and m.get("selector") in kinds and m.get("platform") == machine and isinstance(m.get("pending_cells"), list) \
            and len(m["pending_cells"]) > 0
    except Exception as ex:
        sys.exit(f"[queue] {path}: {ex!r}")
    if not ok:
        sys.exit(f"[queue] {path}: not a pending selector manifest of the current registry for --machine {machine}")
    want = kinds[m["selector"]]
    cells = []
    for p in m["pending_cells"]:
        if not (isinstance(p, dict) and p.get("kind") == want):
            sys.exit(f"[queue] {path}: pending cell {p} does not belong to {m['selector']}")
        if isinstance(p, dict) and p.get("kind") == "central" and set(p) == {"kind", "lr", "epochs"} \
                and central_cell_ok((p["lr"], p["epochs"])):
            c = ("central", p["lr"], p["epochs"])
        elif isinstance(p, dict) and p.get("kind") == "fl" and set(p) == {"kind", "lr", "B", "C", "T", "L"} \
                and fl_cell_ok((p["lr"], p["B"], p["C"], p["T"], p["L"])) \
                and (p["lr"], p["B"], p["C"], p["T"], p["L"]) != (1e-3, 64, 1.0, 50, 1):
            c = ("fl", p["lr"], p["B"], p["C"], p["T"], p["L"])
        else:
            sys.exit(f"[queue] {path}: pending cell {p} is malformed or not on the registry ladders")
        if c not in cells:
            cells.append(c)
    out = [central_job(machine, *c[1:]) if c[0] == "central" else fl_job(machine, *c[1:]) for c in cells]
    return sorted(out, key=lambda j: (j[0] != "central", -j[2]))


def preflight(machine, kind, repaired=()):
    import torch
    import dp_supervised, fl_R1, tune_select_v2, fl_tune_select       # planned configs of the reused cells
    from _tune_common import same_json
    if torch.__version__ != TORCH[machine]:
        sys.exit(f"[queue] preflight: torch {torch.__version__}, expected {TORCH[machine]}")
    if machine == "colab" and not (torch.cuda.is_available()
                                   and re.search(r"(?<![A-Za-z0-9])L4(?![A-Za-z0-9])", torch.cuda.get_device_name(0))):
        sys.exit("[queue] preflight: CUDA device 0 is not an L4")
    root = Path("paper2/results_R1_local" if machine == "mac" else "paper2/results_R1")
    for k in ("central", "fl"):
        if kind not in ("all", k):
            continue
        for p, cell in REUSED[k].items():
            if str(root / Path(p).parent) in repaired:   # this run resumes it
                continue
            try:
                rows = [r for r in json.load(open(root / p))["results"] if isinstance(r, dict)
                        and isinstance(r.get("target_epsilon"), (int, float)) and not isinstance(r["target_epsilon"], bool)
                        and r["target_epsilon"] == 4]
            except Exception as ex:
                sys.exit(f"[queue] preflight: reused cell {root / p}: {ex!r}")
            cfg = dp_supervised.run_config(tune_select_v2.args_for(cell)) if k == "central" \
                else fl_R1.run_config(fl_tune_select.args_for(cell))
            rows = [r for r in rows if "error" not in r and same_json(r.get("config"), cfg)]   # planned fits only;
            # trainer failure records beside a successful retry are ignored (the selectors validate every row)
            ok = all(isinstance(r["target_epsilon"], float) and is_int(r.get("seed")) and is_int(r.get("fold"))
                     and (k == "central" or (is_int(r.get("n_hosts")) and r["n_hosts"] == 4)) for r in rows)
            roster = sorted((s, f) for s in SEEDS for f in range(FOLDS))
            if not ok or sorted((r["seed"], r["fold"]) for r in rows) != roster:     # exactly the registered 15 keys
                sys.exit(f"[queue] preflight: reused cell {root / p} lacks 15 complete eps-4 rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", choices=["mac", "colab"], required=True)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--kind", choices=["all", "central", "fl"], default="all", help="run only this part of the queue")
    ap.add_argument("--from-manifest", help="run the pending cells of this selector manifest instead of the grid")
    a = ap.parse_args()
    try:
        J0 = manifest_jobs(a.machine, a.from_manifest) if a.from_manifest else jobs(a.machine)
    except SystemExit as ex:                                 # invalid manifest or schedule: nothing started
        print(ex, flush=True)
        sys.exit(2)
    J = [j for j in J0 if a.kind in ("all", j[0])]
    if a.from_manifest and len(J) != len(J0):
        print(f"[queue] --kind {a.kind} would skip {len(J0) - len(J)} pending cells of {a.from_manifest}", flush=True)
        sys.exit(2)
    print(f"[queue] {len(J)} jobs ({sum(j[0] == 'central' for j in J)} centralized, {sum(j[0] == 'fl' for j in J)} federated); "
          f"{a.workers} workers x {a.threads} threads", flush=True)
    if a.dry_run:
        for j in J:
            print(j[0], j[1], " ".join(j[3]))
        return
    try:
        preflight(a.machine, a.kind, {j[3][j[3].index("--out") + 1] for j in J} if a.from_manifest else ())
    except SystemExit as ex:
        print(ex, flush=True)
        sys.exit(2)
    except Exception as ex:                                  # torch import or CUDA query failure: nothing started
        print(f"[queue] preflight: {ex!r}", flush=True)
        sys.exit(2)
    logdir = Path("paper2/results_R1_local/logs/tuning_queue" if a.machine == "mac" else "paper2/results_R1/logs/tuning_queue")
    logdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads))

    def run(j):
        kind, tag, _, cmd = j
        t0 = time.time()
        try:
            with open(logdir / f"{kind}_{tag}.log", "a") as fh:
                rc = subprocess.run([sys.executable, "-u", *cmd], stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
        except OSError as ex:                                # this job could not start; the others still run
            print(f"[queue] could not start {kind} {tag}: {ex!r}", flush=True)
            rc = -1
        print(f"[queue] {'done' if rc == 0 else f'FAILED rc={rc}'} {kind} {tag} ({(time.time() - t0) / 60:.0f} min)", flush=True)
        return rc

    with ThreadPoolExecutor(a.workers) as ex:
        rcs = list(ex.map(run, J))
    print(f"[queue] finished: {sum(r == 0 for r in rcs)} ok, {sum(r != 0 for r in rcs)} failed", flush=True)
    if any(rcs):
        sys.exit(1)


if __name__ == "__main__":
    main()
