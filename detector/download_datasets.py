#!/usr/bin/env python3
"""Download RAS-Eval (the original RAS-Eval-v1 repository at the pinned commit) into data/raw/ras_eval.

Usage:
    python detector/download_datasets.py --dataset ras_eval
"""
import argparse
import filecmp
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile


DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")


RAS_EVAL_REPO = "https://github.com/lanzer-tree/RAS-Eval-v1.git"
RAS_EVAL_COMMIT = "977c528536776312caf294a64b4c9b76a7b248c8"


def _raise(error):
    raise error


def tree(root):
    """Relative paths of every file and directory under root (directories end in '/')."""
    out = []
    for d, ds, fs in os.walk(root, onerror=_raise):
        out += [os.path.relpath(os.path.join(d, x), root).replace(os.sep, "/") + "/" for x in ds]
        out += [os.path.relpath(os.path.join(d, x), root).replace(os.sep, "/") for x in fs]
    return sorted(out)


def same_tree(a, b):
    """True if directories a and b hold the same files and directories, with identical file bytes."""
    ta = tree(a)
    return ta == tree(b) and all(filecmp.cmp(os.path.join(a, p), os.path.join(b, p), shallow=False)
                                 for p in ta if not p.endswith("/"))


def checkout_matches_pin(clone_dir):
    """True if _repo/data holds exactly the pinned commit's files and directories under data/, with the pinned
    blob hashes."""
    listing = subprocess.run(["git", "-C", clone_dir, "ls-tree", "-r", "-z", RAS_EVAL_COMMIT, "--", "data"],
                             check=True, capture_output=True).stdout.decode().split("\0")
    want = {}
    for entry in filter(None, listing):
        meta, path = entry.split("\t", 1)
        want[path] = meta.split()[2]
    data_dir = os.path.join(clone_dir, "data")
    dirs = {"/".join(p.split("/")[1:i]) + "/" for p in want for i in range(2, p.count("/") + 1)}
    if tree(data_dir) != sorted(dirs | {p[len("data/"):] for p in want}):
        return False
    for path, sha in want.items():
        with open(os.path.join(clone_dir, path), "rb") as fh:
            body = fh.read()
        if hashlib.sha1(b"blob %d\0" % len(body) + body).hexdigest() != sha:
            return False
    return True


def download_ras_eval():
    out_dir = os.path.join(DATA_DIR, "ras_eval")
    os.makedirs(out_dir, exist_ok=True)
    clone_dir = os.path.join(out_dir, "_repo")
    if not os.path.exists(clone_dir):
        print(f"  Cloning RAS-Eval-v1 at {RAS_EVAL_COMMIT[:7]} (sparse checkout of data/)...")
        subprocess.run(["git", "clone", "--filter=blob:none", "--sparse", "--no-checkout",
                        RAS_EVAL_REPO, clone_dir], check=True)
        subprocess.run(["git", "-C", clone_dir, "sparse-checkout", "set", "data"], check=True)
        subprocess.run(["git", "-C", clone_dir, "checkout", RAS_EVAL_COMMIT], check=True)
    head = subprocess.run(["git", "-C", clone_dir, "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()
    if head != RAS_EVAL_COMMIT:
        sys.exit(f"{clone_dir} is at {head}, not the pinned RAS-Eval commit {RAS_EVAL_COMMIT}; "
                 f"remove {clone_dir} (and {out_dir}/logs, {out_dir}/attacked) and rerun")
    if not checkout_matches_pin(clone_dir):
        sys.exit(f"{clone_dir}/data does not match the pinned commit (modified, missing or extra files); "
                 f"remove {clone_dir} and rerun")
    for subdir in ["logs", "attacked"]:
        src = os.path.join(clone_dir, "data", subdir)
        dst = os.path.join(out_dir, subdir)
        if os.path.exists(dst):
            if not same_tree(src, dst):
                sys.exit(f"{dst} differs from the pinned RAS-Eval data; move it aside and rerun")
            continue
        tmp = tempfile.mkdtemp(prefix=subdir + ".partial.", dir=out_dir)
        try:
            shutil.copytree(src, os.path.join(tmp, subdir))
            if os.path.exists(dst):          # another run published first: keep it only if identical
                if not same_tree(src, dst):
                    sys.exit(f"{dst} differs from the pinned RAS-Eval data; move it aside and rerun")
                continue
            try:
                os.rename(os.path.join(tmp, subdir), dst)
            except OSError:                  # another run published in between: accept only an identical copy
                if not (os.path.exists(dst) and same_tree(src, dst)):
                    raise
                continue
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        print(f"  Copied {subdir}/")
    print(f"RAS-Eval data available at {out_dir}/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["ras_eval"], required=True)
    parser.parse_args()
    print("Downloading RAS-Eval...")
    download_ras_eval()
    print("\nDone!")


if __name__ == "__main__":
    main()
