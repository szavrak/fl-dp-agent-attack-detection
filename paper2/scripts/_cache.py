"""Disk cache for SBERT-encoded session graphs.

Skips ~3 minutes of SBERT encoding on every script invocation. Cache key:
dataset basename + mode + pooled flag. The pinned scripts accept only the cache recorded for this checkout
(_pins.bind_cache); see the README before replacing it.
"""
import sys
import time
from pathlib import Path

import torch

PAPER1_SCRIPTS = Path(__file__).resolve().parent.parent.parent / "scripts"
if str(PAPER1_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(PAPER1_SCRIPTS))

from graph_supervised import (  # noqa: E402
    build_tool_vocab,
    get_content_embedder,
    load_sessions,
    sessions_to_graphs,
)


def cached_encode(raw_dir, mode, pooled, cache_dir="paper2/cache"):
    """Load + encode session graphs with a disk cache.

    Returns: (graphs, tool_vocab, in_dim).
    """
    raw_dir = Path(raw_dir)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = f"{raw_dir.name}_{mode}_pooled{int(bool(pooled))}.pt"
    cache_path = cache_dir / key

    if cache_path.exists():
        print(f"[cache] hit: {cache_path}")
        payload = torch.load(cache_path, weights_only=False)
        return payload["graphs"], payload["tool_vocab"], payload["in_dim"]

    print(f"[cache] miss: encoding -> {cache_path}")
    t0 = time.time()
    benign, attacked = load_sessions(str(raw_dir), pooled=pooled)
    sessions = benign + attacked
    tool_vocab = build_tool_vocab(sessions)
    n_tools = len(tool_vocab)
    embedder = get_content_embedder() if mode in ("content", "both") else None
    graphs = sessions_to_graphs(sessions, mode, tool_vocab, n_tools, embedder)
    in_dim = graphs[0].x.shape[1]

    torch.save(
        {"graphs": graphs, "tool_vocab": tool_vocab, "in_dim": in_dim},
        cache_path,
    )
    print(f"[cache] wrote {cache_path} in {time.time() - t0:.1f}s")
    return graphs, tool_vocab, in_dim


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="Build the SBERT encoding cache the pinned scripts require (RAS-Eval, content features, all 8 "
                    "benign models pooled), then print its MD5. Run from the project root; takes no options."
    )
    ap.parse_args()
    raw_dir, mode, pooled = "data/raw/ras_eval", "content", True
    graphs, tool_vocab, in_dim = cached_encode(raw_dir, mode, pooled)
    import _pins

    path = Path("paper2/cache") / f"{Path(raw_dir).name}_{mode}_pooled{int(pooled)}.pt"
    print(f"[cache] {path}: {len(graphs)} graphs (in_dim {in_dim}); "
          f"md5 {_pins.md5(path)} (pinned {_pins.CACHE_MD5})")
