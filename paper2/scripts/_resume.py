"""Resume helpers for long-running paper2 experiments.

Each training script writes its results JSON incrementally and, on restart,
loads completed configs from the existing JSON and skips them. This survives
Colab session kills and lets parallel notebooks share progress through Drive.

Usage in a script:

    out_file = ...
    existing = load_existing(out_file)              # list of result dicts
    done = done_keys(existing, key_fields)           # set of tuples
    results = list(existing)
    for cfg in configs:
        key = tuple(cfg[k] for k in key_fields)
        if key in done:
            print(f"[skip] already done: {key}"); continue
        r = run(cfg)
        results.append(r)
        save_results(out_file, args, results)        # incremental flush
"""
import json
from pathlib import Path


def load_existing(out_file):
    """Read completed result entries from `out_file`. Returns [] if missing/corrupt."""
    p = Path(out_file)
    if not p.exists():
        return []
    try:
        return json.load(p.open()).get("results", [])
    except (json.JSONDecodeError, OSError):
        return []


def done_keys(results, key_fields):
    """Build a set of completed-config keys from a results list.

    Skips entries that have `error` set or NaN AUROC — those are retried.
    """
    done = set()
    for r in results:
        if "error" in r:
            continue
        auroc = r.get("auroc")
        if auroc is None or auroc != auroc:  # NaN
            continue
        try:
            key = tuple(r[f] for f in key_fields)
        except KeyError:
            continue
        done.add(key)
    return done


def save_results(out_file, args, results):
    """Write the consolidated JSON to `out_file` atomically."""
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    args_dict = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    payload = {"args": args_dict, "results": results}
    tmp = out_file.with_suffix(out_file.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(payload, f, indent=2)
    tmp.replace(out_file)
