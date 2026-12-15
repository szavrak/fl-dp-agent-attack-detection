#!/usr/bin/env python3
"""S1: E1b nearest-neighbour embedding inversion and its sensitivity to the attacker's reference corpus.

Targets are the detector's actual stored embeddings: the cache node features are [MiniLM(args[:512]), MiniLM(resp[:512] or
"empty")]; each half is paired with the exact string the detector embedded (raw sessions aligned with the cache, checked; the ordered strings must
match a pinned SHA-1 that was verified by re-encoding every text against its cached vector).
Unit = unique text (strings of <= 5 characters and the "empty" placeholder are dropped); its
embedding is taken from the cache (identical strings have identical vectors, checked). Ordering is by SHA-1 of the text,
so no result depends on Python's hash seed.
For each of R = 5 draws (numpy default_rng(1000 + r)): 20% of the tasks are target tasks; a random half of the texts
occurring in target tasks are the targets, the other half stays available to the in-distribution attacker. The
attacker's corpus (never containing a target string):
  in_dist      texts from any task, including the other half of the target tasks' texts (same-task traffic)
  task_disj    texts that occur only in non-target RAS-Eval tasks (the attacker has no traffic from the target tasks;
               this is not traffic from an independent organisation, which RAS-Eval does not contain)
Both corpora are subsampled to the same size (the task-disjoint pool size), then to 25% and 5% of it.
Attack: nearest neighbour by cosine (embeddings are unit-norm, checked); control: a random corpus text.
Metrics per target: best cosine, token F1, recall of sensitive tokens (paths, URLs, quoted strings, identifiers; same
extractor); mean per draw, then mean and sd over draws.

usage (project root): python experiments/e1b.py --out results/e1b.json
"""
import argparse, hashlib, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "detector"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _pins  # noqa: E402
from _cache import cached_encode  # noqa: E402
from graph_supervised import load_sessions  # noqa: E402

R, TARGET_TASK_FRAC, SIZES = 5, 0.2, (1.0, 0.25, 0.05)
PAIRS_SHA1 = "5db7a10e669d187a79b46990bac1fa7aa2cc1b00"   # ordered [args[:512], resp[:512] or "empty"] per call per session (cache order); verified by
                     # re-encoding every text (min cosine with the cached vector 0.9999998)


def tokenize(t):
    return re.findall(r"\w+", t.lower())


def token_f1(ref, hyp):
    a, b = Counter(tokenize(ref)), Counter(tokenize(hyp))
    common = sum((a & b).values())
    if not a or not b or not common:
        return 0.0
    p, r = common / sum(b.values()), common / sum(a.values())
    return 2 * p * r / (p + r)


def sensitive(t):
    s = set()
    for pat, g in ((r"[/\\][\w./\\-]+", 0), (r"https?://\S+", 0), (r'"([^"]+)"', 1),
                   (r"\b[a-z]+(?:_[a-z]+)+\b|\b[A-Z][a-z]+(?:[A-Z][a-z]+)+\b", 0)):
        for m in re.finditer(pat, t):
            s.update(tokenize(m.group(g)))
    return s


def score(targets, corpus, emb, texts, rng):
    """mean metrics of NN retrieval and of the random control for one corpus."""
    T, Cn = np.array(targets), np.array(corpus)
    sims = emb[T] @ emb[Cn].T
    nn = Cn[np.argmax(sims, axis=1)]
    rnd = Cn[rng.integers(0, len(Cn), len(T))]
    out = {}
    for name, pick in (("nn", nn), ("random", rnd)):
        f1 = [token_f1(texts[t], texts[p]) for t, p in zip(T, pick)]
        rec = [len(sensitive(texts[t]) & set(tokenize(texts[p]))) / len(sensitive(texts[t]))
               for t, p in zip(T, pick) if sensitive(texts[t])]
        out[name] = {"token_f1": float(np.mean(f1)), "sensitive_recall": float(np.mean(rec)) if rec else None,
                     "n_sensitive": len(rec)}
    out["nn"]["cosine"] = float(np.max(sims, axis=1).mean())
    out["random"]["cosine"] = float(np.mean([emb[t] @ emb[p] for t, p in zip(T, rnd)]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    _pins.check_inputs("data/raw/ras_eval", "content", True)
    graphs, _, _ = cached_encode("data/raw/ras_eval", "content", True)
    benign, attacked = load_sessions("data/raw/ras_eval", pooled=True)
    sessions = benign + attacked
    if len(sessions) != len(graphs) or any(int(g.task_id) != int(s["task_id"]) or g.x.shape[0] != len(s["calls"])
                                           for g, s in zip(graphs, sessions)):
        sys.exit("raw sessions are not aligned with the encoding cache")
    pairs = [[[c["args_str"][:512], c["response_str"][:512] if c["response_str"] else "empty"] for c in s["calls"]]
             for s in sessions]
    if hashlib.sha1(json.dumps(pairs).encode()).hexdigest() != PAIRS_SHA1:
        sys.exit("ordered detector input strings differ from the pinned, verified ones")
    vec, tasks = {}, defaultdict(set)
    for g, s in zip(graphs, sessions):
        x = g.x.numpy()
        for node, c in enumerate(s["calls"]):
            resp = c["response_str"][:512] if c["response_str"] else "empty"
            for t, v in ((c["args_str"][:512], x[node, :384]), (resp, x[node, 384:])):
                if len(t) <= 5 or t == "empty":
                    continue
                if t in vec and not np.allclose(vec[t], v, atol=1e-6):
                    sys.exit("identical strings with different stored embeddings")
                vec.setdefault(t, v)
                tasks[t].add(int(s["task_id"]))
    texts = sorted(vec, key=lambda t: hashlib.sha1(t.encode()).hexdigest())
    emb = np.stack([vec[t] for t in texts]).astype(np.float64)
    norms = np.linalg.norm(emb, axis=1)
    if not np.allclose(norms, 1, atol=1e-4):
        sys.exit(f"stored embeddings are not unit-norm (range {norms.min():.4f}-{norms.max():.4f})")
    ttasks = [tasks[t] for t in texts]
    all_tasks = sorted({t for s in ttasks for t in s})
    print(f"[E1b] {len(texts)} unique texts over {len(all_tasks)} tasks", flush=True)
    rows = []
    for r in range(R):
        rng = np.random.default_rng(1000 + r)
        tgt_tasks = set(rng.choice(all_tasks, int(round(TARGET_TASK_FRAC * len(all_tasks))), replace=False).tolist())
        in_tgt = [i for i, s in enumerate(ttasks) if s & tgt_tasks]
        targets = sorted(rng.choice(in_tgt, len(in_tgt) // 2, replace=False).tolist())
        tset = set(targets)
        disj_pool = [i for i, s in enumerate(ttasks) if not (s & tgt_tasks)]
        ind_pool = [i for i in range(len(texts)) if i not in tset]
        base = len(disj_pool)
        same_task = len([i for i in ind_pool if ttasks[i] & tgt_tasks])
        print(f"[E1b] draw {r}: {len(targets)} targets, task-disjoint pool {base}, in-distribution pool "
              f"{len(ind_pool)} ({same_task} same-task texts)", flush=True)
        for frac in SIZES:
            n = max(1, int(round(frac * base)))
            for name, pool in (("in_dist", ind_pool), ("task_disj", disj_pool)):
                corpus = sorted(rng.choice(pool, n, replace=False).tolist())
                res = score(targets, corpus, emb, texts, rng)
                rows.append({"draw": r, "corpus": name, "size_frac": frac, "corpus_size": n,
                             "n_targets": len(targets), **res})
                print(f"[E1b] draw {r} {name:9s} size {n:5d}: NN cos {res['nn']['cosine']:.3f} "
                      f"F1 {res['nn']['token_f1']:.3f} sens {res['nn']['sensitive_recall']:.3f} | random F1 "
                      f"{res['random']['token_f1']:.3f} sens {res['random']['sensitive_recall']:.3f}", flush=True)
    summary = {}
    for name in ("in_dist", "task_disj"):
        for frac in SIZES:
            sel = [x for x in rows if x["corpus"] == name and x["size_frac"] == frac]
            summary[f"{name}|{frac}"] = {
                f"{k}_{m}": [float(np.mean([x[k][m] for x in sel])), float(np.std([x[k][m] for x in sel]))]
                for k in ("nn", "random") for m in ("cosine", "token_f1", "sensitive_recall")}
            summary[f"{name}|{frac}"]["corpus_size_mean"] = float(np.mean([x["corpus_size"] for x in sel]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"n_texts": len(texts), "rows": rows, "summary": summary}, open(a.out, "w"), indent=1)
    print("\n[E1b] summary (mean +- sample SD over draws; the JSON summary stores population SDs): NN vs random control")
    for name in ("in_dist", "task_disj"):
        for frac in SIZES:
            sel = [x for x in rows if x["corpus"] == name and x["size_frac"] == frac]
            v = summary[f"{name}|{frac}"]
            sd = {m: float(np.std([x["nn"][m] for x in sel], ddof=1)) for m in ("cosine", "token_f1", "sensitive_recall")}
            print(f"  {name}|{frac:<10} n~{v['corpus_size_mean']:.0f}: cos {v['nn_cosine'][0]:.3f}+-{sd['cosine']:.3f}"
                  f"  F1 {v['nn_token_f1'][0]:.3f}+-{sd['token_f1']:.3f}  sens {v['nn_sensitive_recall'][0]:.3f}"
                  f"+-{sd['sensitive_recall']:.3f} | random cos {v['random_cosine'][0]:.3f}  F1 {v['random_token_f1'][0]:.3f}"
                  f"  sens {v['random_sensitive_recall'][0]:.3f}")


if __name__ == "__main__":
    main()
