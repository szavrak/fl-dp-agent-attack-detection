#!/usr/bin/env python3
"""E1b text-prior baselines: does retrieval measure embedding leakage or template redundancy?

Replays the exact draws, targets and corpora of e1b_R1.py (same rng calls in the same order, same score() function) and
asserts that the nearest-neighbour and random-control results equal the saved e1b_R1.json rows. It then adds two
attackers that do NOT use the target's embedding; they know only the tool and the field (arguments or response) of the
target call, which a store of per-call embeddings would typically keep as metadata:
  tool_medoid  the corpus text of the same (tool, field) group with the highest mean token F1 to the other corpus texts
               of that group (the best single guess from the attacker's corpus alone); if the group has no corpus text,
               the medoid of all corpus texts of the same field (counted as a fallback)
  tool_random  a random corpus text of the same (tool, field) group (same fallback); separate rng, so the replayed draws
               are unaffected
  tool_medoid_sens  as tool_medoid, but the candidate maximizes the leave-one-out mean sensitive-token recall of the
               other group texts (texts with sensitive tokens only; F1 medoid if none has any)
  nn_in_group  nearest neighbour by cosine restricted to the same candidate group (and fallback) as the priors: tests
               whether the stored vector selects a better text among the same candidates
The target's context is observed metadata: the most frequent (tool, field) among the target text's occurrences in the
selected target tasks of the draw (ties: sorted order). A corpus text belongs to every group it occurs in (the attacker
is assumed to hold context annotations for its own corpus).

usage (project root): python paper2/scripts/e1b_prior_baseline_R1.py --saved paper2/results_R1_local/e1b_R1.json \
                        --out paper2/results_R1_local/e1b_prior_baseline_R1.json
"""
import argparse, hashlib, json, math, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _pins  # noqa: E402
from _cache import cached_encode  # noqa: E402
from graph_supervised import load_sessions  # noqa: E402
import e1b_R1 as E  # noqa: E402


def f1_counts(a, b):
    common = sum((a & b).values())
    if not a or not b or not common:
        return 0.0
    p, r = common / sum(b.values()), common / sum(a.values())
    return 2 * p * r / (p + r)


def medoid(members, toks):
    if len(members) == 1:
        return members[0]
    best, best_s = None, -1.0
    for i in members:
        s = np.mean([f1_counts(toks[j], toks[i]) for j in members if j != i])
        if s > best_s:
            best, best_s = i, s
    return best


def sens_medoid(members, sens, tokset):
    with_s = [j for j in members if sens[j]]
    if not with_s:
        return None
    best, best_s = None, -1.0
    for i in members:
        others = [j for j in with_s if j != i]
        if not others:
            continue
        s = np.mean([len(sens[j] & tokset[i]) / len(sens[j]) for j in others])
        if s > best_s:
            best, best_s = i, s
    return best


def metrics(T, pick, emb, texts):
    f1 = [E.token_f1(texts[t], texts[p]) for t, p in zip(T, pick)]
    rec = [len(E.sensitive(texts[t]) & set(E.tokenize(texts[p]))) / len(E.sensitive(texts[t]))
           for t, p in zip(T, pick) if E.sensitive(texts[t])]
    return {"cosine": float(np.mean([emb[t] @ emb[p] for t, p in zip(T, pick)])), "token_f1": float(np.mean(f1)),
            "sensitive_recall": float(np.mean(rec)), "n_sensitive": len(rec)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saved", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    saved = json.load(open(a.saved))
    _pins.check_inputs("data/raw/ras_eval", "content", True)
    graphs, _, _ = cached_encode("data/raw/ras_eval", "content", True)
    benign, attacked = load_sessions("data/raw/ras_eval", pooled=True)
    sessions = benign + attacked
    if len(sessions) != len(graphs) or any(int(g.task_id) != int(s["task_id"]) or g.x.shape[0] != len(s["calls"])
                                           for g, s in zip(graphs, sessions)):
        sys.exit("raw sessions are not aligned with the encoding cache")
    pairs = [[[c["args_str"][:512], c["response_str"][:512] if c["response_str"] else "empty"] for c in s["calls"]]
             for s in sessions]
    if hashlib.sha1(json.dumps(pairs).encode()).hexdigest() != E.PAIRS_SHA1:
        sys.exit("ordered detector input strings differ from the pinned, verified ones")
    vec, tasks, ctx, ctx_task = {}, defaultdict(set), defaultdict(Counter), defaultdict(lambda: defaultdict(Counter))
    for g, s in zip(graphs, sessions):
        x = g.x.numpy()
        for node, c in enumerate(s["calls"]):
            resp = c["response_str"][:512] if c["response_str"] else "empty"
            for field, t, v in (("args", c["args_str"][:512], x[node, :384]), ("resp", resp, x[node, 384:])):
                if len(t) <= 5 or t == "empty":
                    continue
                if t in vec and not np.allclose(vec[t], v, atol=1e-6):
                    sys.exit("identical strings with different stored embeddings")
                vec.setdefault(t, v)
                tasks[t].add(int(s["task_id"]))
                ctx[t][(c["tool_name"], field)] += 1
                ctx_task[t][int(s["task_id"])][(c["tool_name"], field)] += 1
    texts = sorted(vec, key=lambda t: hashlib.sha1(t.encode()).hexdigest())
    if len(texts) != saved["n_texts"]:
        sys.exit("unique-text count differs from the saved E1b run")
    emb = np.stack([vec[t] for t in texts]).astype(np.float64)
    ttasks = [tasks[t] for t in texts]
    all_tasks = sorted({t for s in ttasks for t in s})
    toks = [Counter(E.tokenize(t)) for t in texts]
    sens = [E.sensitive(t) for t in texts]
    tokset = [set(E.tokenize(t)) for t in texts]
    keys_all = [set(ctx[t]) for t in texts]
    n_multi = sum(len(k) > 1 for k in keys_all)
    print(f"[prior] {len(texts)} texts; {n_multi} occur in more than one (tool, field) context", flush=True)

    rows, saved_rows, k = [], saved["rows"], 0
    for r in range(E.R):
        rng = np.random.default_rng(1000 + r)
        rng2 = np.random.default_rng(5000 + r)
        tgt_tasks = set(rng.choice(all_tasks, int(round(E.TARGET_TASK_FRAC * len(all_tasks))), replace=False).tolist())
        in_tgt = [i for i, s in enumerate(ttasks) if s & tgt_tasks]
        targets = sorted(rng.choice(in_tgt, len(in_tgt) // 2, replace=False).tolist())
        tset = set(targets)
        disj_pool = [i for i, s in enumerate(ttasks) if not (s & tgt_tasks)]
        ind_pool = [i for i in range(len(texts)) if i not in tset]
        base = len(disj_pool)
        for frac in E.SIZES:
            n = max(1, int(round(frac * base)))
            for name, pool in (("in_dist", ind_pool), ("task_disj", disj_pool)):
                corpus = sorted(rng.choice(pool, n, replace=False).tolist())
                res = E.score(targets, corpus, emb, texts, rng)
                sr = saved_rows[k]; k += 1
                if (sr["draw"], sr["corpus"], sr["size_frac"], sr["corpus_size"], sr["n_targets"]) != \
                        (r, name, frac, n, len(targets)):
                    sys.exit(f"row order differs from the saved run at row {k - 1}")
                for att in ("nn", "random"):
                    if res[att]["n_sensitive"] != sr[att]["n_sensitive"]:
                        sys.exit(f"replay differs from saved E1b: row {k - 1} {att} n_sensitive")
                    for m in ("cosine", "token_f1", "sensitive_recall"):
                        if not (math.isfinite(res[att][m]) and math.isfinite(sr[att][m])) or \
                                abs(res[att][m] - sr[att][m]) > 1e-9:
                            sys.exit(f"replay differs from saved E1b: row {k - 1} {att} {m}")
                key = {}
                for t in targets:
                    cnt = Counter()
                    for tk in ttasks[t] & tgt_tasks:
                        cnt.update(ctx_task[texts[t]][tk])
                    if not cnt:
                        sys.exit("target text without an occurrence in the selected target tasks")
                    key[t] = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
                groups, fgroups = defaultdict(list), defaultdict(list)
                for i in corpus:
                    for kk in keys_all[i]:
                        groups[kk].append(i)
                        fgroups[kk[1]].append(i)
                fgroups = {f: sorted(set(v)) for f, v in fgroups.items()}
                med_cache, smed_cache, fb, pick_m, pick_s, pick_r, pick_g = {}, {}, 0, [], [], [], []
                for t in targets:
                    g = groups.get(key[t])
                    if not g:
                        fb += 1
                        g = fgroups[key[t][1]]
                    gk = tuple(g)
                    if gk not in med_cache:
                        med_cache[gk] = medoid(g, toks)
                        sm = sens_medoid(g, sens, tokset)
                        smed_cache[gk] = med_cache[gk] if sm is None else sm
                    pick_m.append(med_cache[gk])
                    pick_s.append(smed_cache[gk])
                    pick_r.append(g[int(rng2.integers(0, len(g)))])
                    pick_g.append(g[int(np.argmax(emb[g] @ emb[t]))])
                row = {"draw": r, "corpus": name, "size_frac": frac, "corpus_size": n, "n_targets": len(targets),
                       "nn": res["nn"], "random": res["random"],
                       "tool_medoid": metrics(targets, pick_m, emb, texts),
                       "tool_random": metrics(targets, pick_r, emb, texts),
                       "tool_medoid_sens": metrics(targets, pick_s, emb, texts),
                       "nn_in_group": metrics(targets, pick_g, emb, texts),
                       "fallback_targets": fb,
                       "nn_same_group": float(np.mean([any(kk in keys_all[c] for kk in [key[t]])
                                                       for t, c in zip(targets, np.array(corpus)[np.argmax(
                                                           emb[targets] @ emb[corpus].T, axis=1)])]))}
                rows.append(row)
                print(f"[prior] draw {r} {name:9s} n {n:4d}: NN F1 {res['nn']['token_f1']:.3f} sens "
                      f"{res['nn']['sensitive_recall']:.3f} | medoid F1 {row['tool_medoid']['token_f1']:.3f} sens "
                      f"{row['tool_medoid']['sensitive_recall']:.3f} | tool-random F1 "
                      f"{row['tool_random']['token_f1']:.3f} sens {row['tool_random']['sensitive_recall']:.3f} "
                      f"| fallback {fb}", flush=True)
    if k != len(saved_rows):
        sys.exit("number of replayed rows differs from the saved run")
    summary = {}
    for name in ("in_dist", "task_disj"):
        for frac in E.SIZES:
            sel = [x for x in rows if x["corpus"] == name and x["size_frac"] == frac]
            summary[f"{name}|{frac}"] = {
                f"{att}_{m}": [float(np.mean([x[att][m] for x in sel])), float(np.std([x[att][m] for x in sel]))]
                for att in ("nn", "random", "tool_medoid", "tool_random", "tool_medoid_sens", "nn_in_group") for m in ("cosine", "token_f1", "sensitive_recall")}
            summary[f"{name}|{frac}"]["fallback_share"] = float(np.mean([x["fallback_targets"] / x["n_targets"] for x in sel]))
            summary[f"{name}|{frac}"]["nn_same_group"] = float(np.mean([x["nn_same_group"] for x in sel]))
            summary[f"{name}|{frac}"]["corpus_size_mean"] = float(np.mean([x["corpus_size"] for x in sel]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"n_texts": len(texts), "n_multi_context": n_multi, "replay_matches_saved": True, "rows": rows,
               "summary": summary}, open(a.out, "w"), indent=1)
    print("\n[prior] replay of all saved E1b rows matched (NN and random control).")
    print("[prior] summary, mean +- population sd over 5 draws: token F1 / sensitive recall")
    for kk, v in summary.items():
        print(f"  {kk:16s} n~{v['corpus_size_mean']:.0f}: NN {v['nn_token_f1'][0]:.3f}/{v['nn_sensitive_recall'][0]:.3f}"
              f"  tool-medoid {v['tool_medoid_token_f1'][0]:.3f}/{v['tool_medoid_sensitive_recall'][0]:.3f}"
              f"  tool-random {v['tool_random_token_f1'][0]:.3f}/{v['tool_random_sensitive_recall'][0]:.3f}"
              f"  sens-medoid {v['tool_medoid_sens_token_f1'][0]:.3f}/{v['tool_medoid_sens_sensitive_recall'][0]:.3f}"
              f"  NN-in-group {v['nn_in_group_token_f1'][0]:.3f}/{v['nn_in_group_sensitive_recall'][0]:.3f}"
              f"  random {v['random_token_f1'][0]:.3f}/{v['random_sensitive_recall'][0]:.3f}"
              f"  fallback {v['fallback_share']:.3f}  NN same group {v['nn_same_group']:.3f}")


if __name__ == "__main__":
    main()
