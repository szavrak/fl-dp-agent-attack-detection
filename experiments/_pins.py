"""Pinned identities for the reported runs."""
import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # repository root
FOLDS = ROOT / "config" / "outer_folds.json"
CACHE = ROOT / "cache" / "ras_eval_content_pooled1.pt"
FOLDS_MD5 = "780997d5252ffb443329bb529c927513"  # frozen Mac-native GroupKFold assignment
CACHE_MD5 = "8001ab600358da65d39471e610f6a1a9"  # SBERT content cache, pooled RAS-Eval
PINS = {"opacus": "1.5.4", "torch_geometric": "2.7.0"}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


CACHE_RECORD = ROOT / "accepted_cache.md5"   # MD5 of the one cache (pinned or rebuilt) accepted in this checkout
_accepted = []                               # cache MD5 accepted by check_inputs() in this process


def bind_cache(got):
    """Bind this checkout to one cache: the first cache accepted (pinned or rebuilt) is recorded, and any later run that
    sees a cache with another MD5 stops, so training, resume, merge and analysis never mix rows computed from different
    embeddings. The record is written completely to a private file and then linked into place, which fails if a
    record already exists, so concurrent runs never see a partial record."""
    if not CACHE_RECORD.exists():
        import torch                             # only a cache that loads completely may become the recorded one
        try:
            payload = torch.load(CACHE, weights_only=False)
            ok = isinstance(payload, dict) and {"graphs", "tool_vocab", "in_dim"} <= set(payload) and payload["graphs"]
        except Exception as ex:
            raise SystemExit(f"cache {CACHE} cannot be loaded ({ex!r}); rebuild it with experiments/_cache.py")
        if not ok:
            raise SystemExit(f"cache {CACHE} is not a complete encoding cache; rebuild it with experiments/_cache.py")
        if md5(CACHE) != got:
            raise SystemExit(f"cache {CACHE} changed while it was being checked")
        tmp = CACHE_RECORD.with_name(f"{CACHE_RECORD.name}.{os.getpid()}.tmp")
        tmp.write_text(f"{got}\n")
        try:
            os.link(tmp, CACHE_RECORD)
        except FileExistsError:
            pass                                 # another run recorded first; compared below
        finally:
            tmp.unlink()
    first = CACHE_RECORD.read_text().strip()
    if first != got:
        raise SystemExit(f"cache md5 {got} differs from the cache {first} accepted earlier in this checkout "
                         f"({CACHE_RECORD}); results from the two would mix embeddings. Delete every result produced "
                         f"with the earlier cache and {CACHE_RECORD}, then start again")


def check_inputs(raw_dir="data/raw/ras_eval", mode="content", pooled=True):
    """Raise unless the frozen folds and the encoding cache are exactly the pinned files. The cache is checked at the
    path _cache.cached_encode() opens (relative to the working directory), which must be the pinned file itself.
    With PAPER2_ALLOW_REBUILT_CACHE=1 a cache with another MD5 is accepted; either way the accepted cache must be the
    one recorded for this checkout (bind_cache). The folds are always checked strictly."""
    loaded = Path.cwd() / "cache" / f"{Path(raw_dir).name}_{mode}_pooled{int(bool(pooled))}.pt"
    if not loaded.exists() or loaded.resolve() != CACHE.resolve():
        raise SystemExit(f"the cache the loader would open ({loaded}) is not the pinned cache {CACHE}; "
                         "run from the project root with --raw-dir data/raw/ras_eval and --pooled")
    for p, want in ((FOLDS, FOLDS_MD5), (CACHE, CACHE_MD5)):
        if not p.exists():
            raise SystemExit(f"pinned input missing: {p}")
        got = md5(p)
        if got != want:
            if not (p == CACHE and os.environ.get("PAPER2_ALLOW_REBUILT_CACHE") == "1"):
                raise SystemExit(f"pinned input changed: {p} md5 {got} != {want}")
            print(f"WARNING: using a rebuilt SBERT cache: {p} md5 {got} != pinned {want}; "
                  "reproduced numbers can differ from the reported runs")
        if p == CACHE:
            bind_cache(got)
            _accepted[:] = [got]


def cache_md5():
    """The cache MD5 that check_inputs() accepted in this process (CACHE_MD5 unless a rebuilt cache was accepted);
    scripts that read the cache bytes again compare them with this value."""
    if not _accepted:
        raise SystemExit("check_inputs() must run before the cache is read")
    return _accepted[0]


def source_digest(files):
    """Digest of the training code actually used (catches stale staged scripts)."""
    h = hashlib.sha1()
    for f in files:
        h.update(Path(f).read_bytes())
    return h.hexdigest()


def producer_of(row):
    """Device that produced a result row: the recorded 'device', or for older rows the torch build
    (a CUDA build '+cu' -> cuda; Colab runs were also checked for an L4 at launch)."""
    d = row.get("device")
    if d in ("cuda", "cpu"):
        return d
    t = (row.get("versions") or {}).get("torch")
    if not isinstance(t, str):
        return None
    return "cuda" if "+cu" in t else "cpu"


def read_results(path):
    """Rows of an existing result file; [] if absent; stop (never treat as empty) if it exists but is unreadable."""
    import json
    path = Path(path)
    try:
        with open(path) as fh:                      # open directly: only a missing file counts as empty
            rows = json.load(fh).get("results")
    except FileNotFoundError:
        return []
    except Exception as ex:
        raise SystemExit(f"existing result file {path} is unreadable ({ex}); not overwriting it")
    if not isinstance(rows, list):
        raise SystemExit(f"existing result file {path} has no results list; not overwriting it")
    return rows


def acquire_lock(out_path):
    """One writer per result file: create <file>.lock exclusively; removed at normal exit.
    A stale lock after a crash must be removed by hand after checking that no run is writing."""
    import atexit, os
    lock = Path(str(out_path) + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"{lock} exists: another run is writing to {out_path} (or a crashed run left it; "
                         "remove it only after checking)")
    os.write(fd, f"pid {os.getpid()}\n".encode()); os.close(fd)
    atexit.register(lambda: lock.exists() and lock.unlink())
