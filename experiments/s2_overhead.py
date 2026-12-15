#!/usr/bin/env python3
"""S2: host-side cost of the detector: content encoding (MiniLM) plus classifier inference per
session on the author's laptop CPU (Apple M1 Max, 10 cores, 32 GB; no GPU). Run on an otherwise idle machine.

Parent (default mode): checks the pinned inputs, samples 520 sessions (numpy default_rng(0); 20 warm-up + 500 measured),
verifies that re-encoding their texts with the same model reproduces the cached detector features (cosine >= 0.9999;
this check runs here, not in the timed processes), writes only those sessions' tool calls to a small JSON, and starts one
FRESH process per configuration:
  classifier {mlp, sage_dense} x torch threads {default, 1} x encoding {per_text, batched}
  per_text = one encode call per text, exactly the paper's code path (graph_supervised.content_features);
  batched  = all texts of a session in one encode call (a deployment optimisation).
Worker (--worker): loads MiniLM, one freshly initialised classifier (hidden 128; weights do not change cost) and the
sampled calls only. Per session it times one uninterrupted path: text preparation -> encoding -> node features ->
graph_supervised.build_edges -> batch -> forward pass -> attack probability. Reported: mean / p50 / p95 latency per
session, latency per tool call, throughput = measured sessions / elapsed wall time of the measured pass, current resident
memory after loading the models and data (psutil, before timing) and the process peak (macOS ru_maxrss), both in MiB,
parameter counts. Energy is not measured. The parent's cached-feature check compares, per input slot and encoding path,
array shape, finiteness, vector norm (within 1e-4 of the cached one) and cosine (>= 0.9999); scratch files live in a
per-run temporary directory that is removed afterwards.

usage (project root): python experiments/s2_overhead.py --out results/s2_overhead.json
"""
import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
import argparse, json, platform, resource, shutil, subprocess, sys, tempfile, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "detector"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

N_SESS, WARMUP = 500, 20


def texts_of(calls):
    out = []
    for c in calls:
        out += [c["args_str"][:512], c["response_str"][:512] if c["response_str"] else "empty"]
    return out


def peak_rss_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20      # macOS: bytes


def current_rss_mib():
    import psutil
    return psutil.Process().memory_info().rss / 2 ** 20


def worker(a):
    import torch
    from sentence_transformers import SentenceTransformer
    from graph_supervised import build_edges, MLPClassifier
    from dense_sage import DenseSAGEClassifier
    from torch_geometric.data import Data, Batch
    torch.set_num_threads(a.threads)
    enc = SentenceTransformer("all-MiniLM-L6-v2", device="cpu", revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
    torch.manual_seed(0)
    clf = (MLPClassifier(768, 128) if a.arch == "mlp" else DenseSAGEClassifier(768, 128)).eval()
    sessions = json.load(open(a.sessions))
    rss_loaded = current_rss_mib()

    def detect(calls):
        tx = texts_of(calls)
        v = enc.encode(tx, batch_size=64, show_progress_bar=False) if a.encode == "batched" else \
            np.stack([enc.encode(t, show_progress_bar=False) for t in tx])
        x = torch.tensor(np.concatenate([v[0::2], v[1::2]], axis=1), dtype=torch.float)
        b = Batch.from_data_list([Data(x=x, edge_index=build_edges(calls))])
        with torch.no_grad():
            return float(torch.softmax(clf(b), dim=1)[0, 1])

    for s in sessions[:WARMUP]:
        detect(s)
    lat, calls = [], 0
    t_start = time.perf_counter()
    for s in sessions[WARMUP:]:
        t0 = time.perf_counter()
        detect(s)
        lat.append(time.perf_counter() - t0)
        calls += len(s)
    elapsed = time.perf_counter() - t_start
    ms = np.array(lat) * 1000
    out = {"arch": a.arch, "threads": a.threads, "encode": a.encode, "sessions": len(lat), "tool_calls": calls,
           "latency_ms": {"mean": float(ms.mean()), "p50": float(np.percentile(ms, 50)), "p95": float(np.percentile(ms, 95))},
           "ms_per_tool_call": float(elapsed * 1000 / calls), "throughput_sessions_per_s": float(len(lat) / elapsed),
           "rss_after_load_mib": rss_loaded, "peak_rss_mib": peak_rss_mib(),
           "params": {"minilm": sum(p.numel() for p in enc.parameters()), "classifier": sum(p.numel() for p in clf.parameters())},
           "torch": torch.__version__}
    json.dump(out, open(a.out, "w"), indent=1)


def parent(a):
    import _pins
    from _cache import cached_encode
    from graph_supervised import load_sessions
    from sentence_transformers import SentenceTransformer
    import torch
    _pins.check_inputs("data/raw/ras_eval", "content", True)
    graphs, _, _ = cached_encode("data/raw/ras_eval", "content", True)
    benign, attacked = load_sessions("data/raw/ras_eval", pooled=True)
    sessions = benign + attacked
    if len(sessions) != len(graphs) or any(g.x.shape[0] != len(s["calls"]) for g, s in zip(graphs, sessions)):
        sys.exit("raw sessions are not aligned with the encoding cache")
    idx = np.random.default_rng(0).choice(len(sessions), WARMUP + N_SESS, replace=False)
    enc = SentenceTransformer("all-MiniLM-L6-v2", device="cpu", revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
    check = {}
    for mode in ("per_text", "batched"):                 # both encoding paths reproduce the cached features
        cos, dn = [], []
        for i in idx:
            tx = texts_of(sessions[i]["calls"])
            v = np.stack([enc.encode(t, show_progress_bar=False) for t in tx]) if mode == "per_text" else \
                np.asarray(enc.encode(tx, batch_size=64, show_progress_bar=False))
            x = graphs[i].x.numpy().reshape(-1, 384)
            if v.shape != x.shape or not (np.all(np.isfinite(v)) and np.all(np.isfinite(x))):
                sys.exit(f"session {i}: re-encoded features have shape {v.shape} vs cached {x.shape} or are not finite")
            nv, nx = np.linalg.norm(v, axis=1), np.linalg.norm(x, axis=1)
            if not (np.all(nv > 0) and np.all(nx > 0)):
                sys.exit(f"session {i}: zero-norm vector, cosine undefined")
            c_ = (v * x).sum(1) / (nv * nx)
            if not np.all(np.isfinite(c_)):
                sys.exit(f"session {i}: non-finite cosine")
            cos += list(c_); dn += list(np.abs(nv - nx))
        check[mode] = {"input_slots": len(cos), "min_cosine": float(min(cos)), "max_norm_diff": float(max(dn))}
        if not (min(cos) >= 0.9999 and max(dn) <= 1e-4):
            sys.exit(f"{mode}: re-encoded vectors differ from the cache {check[mode]}")
    default_threads = torch.get_num_threads()
    keep = ("args_str", "response_str")
    sampled = [[{k: c[k] for k in keep} for c in sessions[i]["calls"]] for i in idx]
    del graphs, sessions, enc
    import psutil
    try:                                                 # the machine this benchmark actually ran on
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                             check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        cpu = platform.processor() or platform.machine()
    res = {"machine": {"cpu": f"{cpu} ({os.cpu_count()} cores)",
                       "memory_gb": round(psutil.virtual_memory().total / 2 ** 30), "platform": platform.platform(),
                       "default_threads": default_threads},
           "encoder_check": check, "configs": []}
    work = Path(tempfile.mkdtemp(prefix="s2_"))
    try:
        tmp = work / "sessions.json"
        with open(tmp, "w") as fh:                       # inside the cleanup scope: a partial write is removed too
            json.dump(sampled, fh)
        for arch in ("mlp", "sage_dense"):
            for th in (8, 1):                                 # the reported settings (8 = the Mac default)
                for mode in ("per_text", "batched"):
                    part = work / f"{arch}.t{th}.{mode}.json"
                    subprocess.run([sys.executable, __file__, "--worker", "--arch", arch, "--threads", str(th),
                                    "--encode", mode, "--sessions", str(tmp), "--out", str(part)], check=True)
                    r = json.load(open(part))
                    res["configs"].append(r)
                    print(f"[S2] {arch:10s} threads {th:2d} {mode:8s}: p50 {r['latency_ms']['p50']:.1f} ms, "
                          f"p95 {r['latency_ms']['p95']:.1f} ms, {r['throughput_sessions_per_s']:.1f} sessions/s, "
                          f"{r['ms_per_tool_call']:.1f} ms/call, RSS after load {r['rss_after_load_mib']:.0f} MiB, "
                          f"peak {r['peak_rss_mib']:.0f} MiB", flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"[S2] encoder check {check}; wrote {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--arch", choices=["mlp", "sage_dense"])
    ap.add_argument("--threads", type=int)
    ap.add_argument("--encode", choices=["per_text", "batched"])
    ap.add_argument("--sessions")
    a = ap.parse_args()
    worker(a) if a.worker else parent(a)
