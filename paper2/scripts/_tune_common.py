"""Shared pieces of the tuning selectors (tune_select_v2.py, fl_tune_select.py): the frozen registry with its
amendment 1, platform binding of a results folder, the registry's boundary procedure and the validation-only choice
manifest that is written before any test value is printed. The no-test-output guarantee covers the selector reports; the
trainers themselves log each fit's outer-test metrics to their job logs, which are never read for selection.
Disposition labels: 'bracketed' (the outside step is not strictly better) also covers the original rule's 'plateau'
(equal score); amendment 1 governs."""
import datetime, hashlib, json, os, sys, tempfile
from pathlib import Path

REG_PATH = Path(__file__).resolve().parent.parent / "tuning_registry_R1.json"
_REG_BYTES = REG_PATH.read_bytes()
REG = json.loads(_REG_BYTES)
REG_SHA = hashlib.sha256(_REG_BYTES).hexdigest()
O1 = REG["boundary_rule"]["first_outside_points"]
O2 = REG["amendments"][0]["second_outside_points"]
SEEDS, FOLDS = tuple(REG["common"]["seeds"]), REG["common"]["outer_folds"]
LRS = REG["learning_rates"]
LR_LADDER = [O2["lr_low"], O1["lr_low"]] + LRS + [O1["lr_high"], O2["lr_high"]]
EPOCHS = REG["centralized"]["epochs"]
EP_LADDER = [O2["centralized_epochs_low"], O1["centralized_epochs_low"]] + EPOCHS + \
            [O1["centralized_epochs_high"], O2["centralized_epochs_high"]]
FZ = REG["federated"]
TS, LS = FZ["total_local_epochs"], FZ["local_epochs_per_round"]
T_LADDER = [O2["fl_total_low"], O1["fl_total_low"]] + TS + [O1["fl_total_high"], O2["fl_total_high"]]
L_LADDER = LS + [O1["fl_local_high"], O2["fl_local_high"]]
SCREEN_B, SCREEN_C = FZ["screen"]["batch_size"], FZ["screen"]["max_grad_norm"]
TAG = {3e-5: "3e-5", 1e-4: "1e-4", 3e-4: "3e-4", 6e-4: "6e-4", 1e-3: "1e-3", 2e-3: "2e-3", 3e-3: "3e-3", 5e-3: "5e-3",
       1e-2: "1e-2", 3e-2: "3e-2", 0.1: "1e-1"}
# results folder -> (platform, device, torch build)
PLATFORM = {"results_R1_local": ("mac", "cpu", "2.12.0"), "results_R1": ("colab", "cuda", "2.14.1+cu130")}


def fail(msg):
    print("INPUT INVALID:", msg)
    sys.exit(2)


def platform_of(root):
    name = Path(root).resolve().name
    if name not in PLATFORM:
        fail("root must be paper2/results_R1_local (Mac, cpu) or paper2/results_R1 (Colab L4, cuda)")
    return PLATFORM[name]


def is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def same_json(a, b):
    """Type-strict equality of JSON values (1 != true, 1 != 1.0), unlike Python's ==."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def eps4_ok(e, failure_record):
    """eps 4 as the trainers write it (float 4.0); a failure record may also carry the integer 4. Never bool or str."""
    return (isinstance(e, float) or (failure_record and is_int(e))) and e == 4


def central_cell_ok(c):
    """A centralized cell the registry can ever request: (float lr, int epochs) on the ladders, at most one coordinate
    outside the factorial (the boundary procedure moves one coordinate at a time and never continues around a replacement)."""
    return isinstance(c, tuple) and len(c) == 2 and isinstance(c[0], float) and c[0] in LR_LADDER and is_int(c[1]) \
        and c[1] in EP_LADDER and (c[0] not in LRS) + (c[1] not in EPOCHS) <= 1


def fl_cell_ok(c):
    """An FL cell the registry can ever request: (float lr, int B, float C, int T, int L) on the ladders and screen sets,
    integer rounds, at most one of lr / T / L outside the factorial; any screen batch / C pair (screen follow-ups keep the
    resolved schedule)."""
    return isinstance(c, tuple) and len(c) == 5 and isinstance(c[0], float) and c[0] in LR_LADDER and is_int(c[1]) \
        and c[1] in SCREEN_B and isinstance(c[2], float) and c[2] in SCREEN_C and is_int(c[3]) and c[3] in T_LADDER \
        and is_int(c[4]) and c[4] in L_LADDER and c[3] % c[4] == 0 \
        and (c[0] not in LRS) + (c[3] not in TS) + (c[4] not in LS) <= 1


def resolve(c, axes, score):
    """Registry boundary procedure (amendment 1) for the in-grid choice c.
    axes: [(name, index in the cell tuple, ladder, grid values)] in the registry's tie order between directions.
    score(cell): unrounded validation mean, or None if that cell is not (yet) complete.
    Returns (final cell or None while a needed outside cell is missing, dispositions, pending cells)."""
    s0, disp, pend, best = score(c), [], [], [c]
    for name, i, ladder, grid in axes:
        for side, edge, step in (("low", grid[0], -1), ("high", grid[-1], 1)):
            if c[i] != edge:
                continue
            j = ladder.index(edge)
            if not 0 <= j + step < len(ladder):
                disp.append(f"{name} at the physical {side} bound {edge:g} (no check)")
                continue
            c1 = c[:i] + (ladder[j + step],) + c[i + 1:]
            s1 = score(c1)
            if s1 is None:
                pend.append(c1)
                disp.append(f"{name} {side} edge: step 1 ({c1[i]:g}) pending")
                continue
            if not s1 > s0:
                disp.append(f"{name} {side} edge: bracketed at step 1 ({c1[i]:g}: {s1:.4f} vs {s0:.4f})")
                continue
            c2 = c[:i] + (ladder[j + 2 * step],) + c[i + 1:]
            s2 = score(c2)
            if s2 is None:
                pend.append(c2)
                disp.append(f"{name} {side} edge: step 1 ({c1[i]:g}: {s1:.4f}) better than {s0:.4f}; step 2 ({c2[i]:g}) pending")
                continue
            if s2 > s1:
                best.append(c2)
                disp.append(f"{name} {side} edge: UNRESOLVED, still rising at step 2 ({c1[i]:g}: {s1:.4f}, {c2[i]:g}: {s2:.4f})")
            else:
                best.append(c1)
                disp.append(f"{name} {side} edge: bracketed at step 2 ({c1[i]:g}: {s1:.4f} best, {c2[i]:g}: {s2:.4f})")
    disp = disp or ["interior"]
    if pend:
        return None, disp, pend
    return max(best, key=score), disp, []          # max keeps the first of equal values: c, then the axes order


def write_manifest(path, obj):
    """Validation-only manifest, written (and synced) before any test value is printed."""
    obj = {"registry": str(REG_PATH.name), "registry_sha256": REG_SHA,
           "written": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), **obj}
    d = Path(path).resolve().parent
    fd, tmp = tempfile.mkstemp(prefix=Path(path).name + ".", suffix=".tmp", dir=d)   # unique per writer
    with os.fdopen(fd, "w") as fh:
        json.dump(obj, fh, indent=1)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    dfd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def read_locked(path, selector, cell_ok, dest_platform, out_manifest, **match):
    """The final Mac selection manifest of this selector under the current registry: (manifest, fold -> cell, global cell)."""
    if dest_platform == "mac":
        fail("--locked scores the Mac choices on the replica; use it on paper2/results_R1")
    if Path(path).resolve() == Path(out_manifest).resolve() or \
            (Path(out_manifest).exists() and Path(path).exists() and os.path.samefile(path, out_manifest)):
        fail("--manifest must not be the --locked file")   # samefile: case-insensitive volumes, links
    _, mac_dev, mac_torch = PLATFORM["results_R1_local"]
    try:
        m = json.loads(Path(path).read_bytes())
        ok = isinstance(m, dict) and m.get("selector") == selector and m.get("platform") == "mac" and "mode" not in m \
            and m.get("device") == mac_dev and m.get("torch") == mac_torch \
            and isinstance(m.get("written"), str) and bool(m["written"].strip()) \
            and m.get("stage") == "final" and m.get("registry_sha256") == REG_SHA and m.get("pending_cells") == [] \
            and all(m.get(k) == v for k, v in match.items()) and isinstance(m.get("nested"), dict) \
            and set(m["nested"]) == {str(f) for f in range(FOLDS)}
        choice = {f: tuple(m["nested"][str(f)]["final"]) for f in range(FOLDS)} if ok else {}
        glob = tuple(m["global"]["final"]) if ok else None
    except Exception as ex:
        fail(f"locked manifest {path}: {ex!r}")
    if not ok or not all(cell_ok(c) for c in [*choice.values(), glob]):
        fail(f"locked manifest {path} must be a final {selector} Mac manifest (no pending cells, five fold choices and a "
             f"global choice on the registry ladders) written under registry sha256 {REG_SHA[:12]}"
             + (f" with {match}" if match else ""))
    return m, choice, glob
