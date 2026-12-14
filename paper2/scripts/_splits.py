"""Shared splitting utilities for paper2 experiments (E2, E3, E4).

All centralized-vs-FL comparisons MUST go through these functions so the
outer test set is provably identical across protocols. If E2 and E4 use
even slightly different outer folds, AUROC differences between centralized
and federated runs become impossible to attribute to the protocol vs the
split.

Three layers of splitting, applied in this order:

    Layer 1.  outer_task_split            → (train_idx, test_idx)   per fold
    Layer 2a. host_partition_by_task      → list of host indices    (FL only)
    Layer 2b. inner_train_val_split       → (train_idx, val_idx)    per host (or
                                                                     per fold for
                                                                     centralized)

Inputs are sequences of task IDs (one per session). Outputs are numpy
index arrays into the original sequence.
"""
from __future__ import annotations

from typing import Iterator, List, Sequence, Tuple

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold


# ---------------------------------------------------------------------------
# Layer 1 — outer task-stratified fold
# ---------------------------------------------------------------------------

def outer_task_split(
    task_ids: Sequence,
    n_folds: int = 5,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, test_idx) for n_folds task-stratified outer folds.

    Test-fold tasks are disjoint from train-fold tasks (matches the base detector code's
    task-stratified GroupKFold protocol).

    Deterministic given n_folds and the input order of task_ids. Does NOT
    take a seed: seed-driven variation belongs inside the train fold
    (model init, inner val split, DP noise, host partition), not in the
    outer fold assignment, so that all seeds share the same outer test set.
    """
    task_ids = np.asarray(task_ids)
    n = len(task_ids)
    if n == 0:
        raise ValueError("task_ids is empty")
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    # folds are read from a frozen task -> fold file when it exists, because GroupKFold's
    # assignment differs between sklearn versions (1.6.1 on Colab vs 1.8.0 locally gave different folds).
    frozen = Path(__file__).resolve().parent.parent / "splits" / "outer_folds.json"
    if frozen.exists():
        spec = json.load(open(frozen))
        fold_of_task = spec["fold_of_task"]
        missing = {str(t) for t in task_ids.tolist()} - set(fold_of_task)
        if missing or set(fold_of_task.values()) != set(range(n_folds)):
            raise ValueError(f"frozen folds do not match the data: missing tasks {sorted(missing)[:5]}, "
                             f"folds in file {sorted(set(fold_of_task.values()))}, requested {n_folds}")
        fold = np.array([fold_of_task[str(t)] for t in task_ids.tolist()])
        for f in range(n_folds):
            yield np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        return

    gkf = GroupKFold(n_splits=n_folds)
    dummy = np.zeros(n)
    for tr, te in gkf.split(dummy, dummy, groups=task_ids):
        yield tr, te


# ---------------------------------------------------------------------------
# Layer 2a — host partitioning by disjoint tasks (FL only)
# ---------------------------------------------------------------------------

def host_partition_by_task(
    train_idx: np.ndarray,
    task_ids: Sequence,
    n_hosts: int,
    seed: int,
) -> List[np.ndarray]:
    """Partition `train_idx` across `n_hosts` so each host owns disjoint tasks.

    All sessions belonging to a given task end up on a single host. This
    matches the realistic FL scenario: different orgs handle different
    task distributions, and a single task is not split across orgs.

    Task → host assignment is reproducibly random (seeded), then round-robin
    over the shuffled task list to keep per-host task counts balanced
    (off by at most one).

    Hosts may end up with imbalanced session counts and class ratios —
    this is intentional (different orgs see different attack exposure).

    Returns a list of `n_hosts` numpy index arrays into the original
    `task_ids` sequence. Some entries may be empty if `n_hosts` exceeds
    the number of unique train tasks.
    """
    task_ids = np.asarray(task_ids)
    train_idx = np.asarray(train_idx)
    if n_hosts < 1:
        raise ValueError(f"n_hosts must be >= 1, got {n_hosts}")

    train_tasks = np.unique(task_ids[train_idx])
    rng = np.random.default_rng(seed)
    rng.shuffle(train_tasks)

    if len(train_tasks) < n_hosts:
        # Not fatal — some hosts get nothing — but worth surfacing.
        # Caller decides whether to lower n_hosts or accept empties.
        pass

    host_task_sets: List[set] = [set() for _ in range(n_hosts)]
    for i, t in enumerate(train_tasks):
        host_task_sets[i % n_hosts].add(t)

    partitions: List[np.ndarray] = []
    for h in range(n_hosts):
        if not host_task_sets[h]:
            partitions.append(np.array([], dtype=train_idx.dtype))
            continue
        mask = np.isin(task_ids[train_idx], np.array(list(host_task_sets[h])))
        partitions.append(train_idx[mask])
    return partitions


# ---------------------------------------------------------------------------
# Layer 2b — inner train/val split (used by E2 and per-host in E3/E4)
# ---------------------------------------------------------------------------

def inner_train_val_split(
    train_idx: np.ndarray,
    val_frac: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Random session-level split inside a train fold (or a single host's data).

    Returns (train_local, val_local), both as numpy index arrays into the
    original sequence (not into train_idx).

    Why not task-disjoint inside the train fold? Because the train fold
    has only ~80% of tasks (~16 tasks per fold for RAS-Eval at n_folds=5);
    splitting those further by task would starve val. Random session-level
    splitting is fine here: the outer fold already guarantees test tasks
    are disjoint from train tasks, which is the generalization claim.

    Val is for monitoring only — under DP, peeking-and-stopping consumes
    privacy budget that the accountant did not anticipate.
    """
    train_idx = np.asarray(train_idx)
    if val_frac < 0 or val_frac >= 1:
        raise ValueError(f"val_frac must be in [0, 1), got {val_frac}")
    if val_frac == 0 or len(train_idx) == 0:
        return train_idx, np.array([], dtype=train_idx.dtype)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train_idx))
    n_val = max(1, int(round(val_frac * len(train_idx))))
    val_local = perm[:n_val]
    train_local = perm[n_val:]
    return train_idx[train_local], train_idx[val_local]


def inner_task_val_split(train_idx, task_ids, val_frac, seed):
    """DP tuning: task-disjoint inner validation. Whole tasks of the training fold, in a seeded random
    order, are moved to validation until at least val_frac of the fold's sessions are held out."""
    train_idx = np.asarray(train_idx)
    task_ids = np.asarray(task_ids)
    if val_frac == 0 or len(train_idx) == 0:
        return train_idx, np.array([], dtype=train_idx.dtype)
    tasks = np.unique(task_ids[train_idx])
    np.random.default_rng(seed).shuffle(tasks)
    target = max(1, int(round(val_frac * len(train_idx))))
    val_tasks, n = set(), 0
    for t in tasks:
        if n >= target:
            break
        val_tasks.add(t)
        n += int(np.sum(task_ids[train_idx] == t))
    in_val = np.isin(task_ids[train_idx], list(val_tasks))
    return train_idx[~in_val], train_idx[in_val]


# ---------------------------------------------------------------------------
# Convenience: end-to-end split for a single (fold, seed) configuration
# ---------------------------------------------------------------------------

def centralized_split(
    task_ids: Sequence,
    n_folds: int,
    val_frac: float,
    seed: int,
    val_split: str = "random",
) -> Iterator[Tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """Convenience for E2: yield (fold_idx, train_idx, val_idx, test_idx).
    val_split="random" (default; all E2 runs) or "task" (DP tuning: task-disjoint inner validation).

    Uses outer_task_split for the outer fold, then inner_train_val_split
    for the inner train/val split. Centralized — no host partitioning.
    """
    for fold_idx, (tr, te) in enumerate(outer_task_split(task_ids, n_folds)):
        rng_seed = seed * 1_000_003 + fold_idx  # decorrelate seed across folds
        if val_split == "task":
            tr_inner, va_inner = inner_task_val_split(tr, task_ids, val_frac, rng_seed)
        else:
            tr_inner, va_inner = inner_train_val_split(tr, val_frac, rng_seed)
        yield fold_idx, tr_inner, va_inner, te


def federated_split(
    task_ids: Sequence,
    n_folds: int,
    n_hosts: int,
    val_frac: float,
    seed: int,
    partition: str = "task",
) -> Iterator[Tuple[int, List[Tuple[np.ndarray, np.ndarray]], np.ndarray]]:
    """Convenience for E3/E4: yield (fold_idx, [(host_train, host_val), ...], test_idx).

    partition="task" (default; E3/E4): each host owns disjoint tasks. partition="random" (E5):
    sessions of the outer training fold are split uniformly at random (IID) across hosts. Both use the
    same outer folds and the same per-host inner train/val split.

    Uses outer_task_split (same as centralized_split — guaranteeing identical
    outer test sets), then host_partition_by_task, then per-host
    inner_train_val_split.
    """
    for fold_idx, (tr, te) in enumerate(outer_task_split(task_ids, n_folds)):
        partition_seed = seed * 1_000_003 + fold_idx
        if partition == "task":
            host_partitions = host_partition_by_task(tr, task_ids, n_hosts, partition_seed)
        elif partition == "random":
            perm = np.random.default_rng(partition_seed).permutation(len(tr))
            host_partitions = [np.sort(tr[part]) for part in np.array_split(perm, n_hosts)]
        else:
            raise ValueError(f"unknown partition {partition!r}")
        per_host: List[Tuple[np.ndarray, np.ndarray]] = []
        for h, host_idx in enumerate(host_partitions):
            host_seed = partition_seed * 1_000_003 + h
            ht, hv = inner_train_val_split(host_idx, val_frac, host_seed)
            per_host.append((ht, hv))
        yield fold_idx, per_host, te
