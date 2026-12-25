from hashlib import sha256
from json import dumps
from math import isfinite, sqrt
from statistics import fmean

import numpy as np


def variance_cost(signals, weights):
    # Squared norm of each weighted interval sum via a Gram matrix.
    mass = np.r_[0.0, weights.cumsum()]
    first = np.pad(np.cumsum(signals * weights, axis=1), ((0, 0), (1, 0)))
    gram = first.T @ first
    norm = gram.diagonal()[:, None] + gram.diagonal()[None, :] - 2 * gram
    second = np.r_[0.0, np.cumsum(weights * np.sum(signals**2, axis=0))]
    return np.maximum(
        0.0,
        second[None, :] - second[:, None] - norm / np.maximum(1e-15, mass[None, :] - mass[:, None]),
    )


def minimize(cost, k):
    """cost[a,b] is the cost of [a,b). The earliest last cut wins ties."""
    n = len(cost) - 1
    assert 1 <= k <= n
    prev = np.full(n + 1, np.inf)
    prev[0] = 0
    back = np.zeros((k + 1, n + 1), dtype=int)
    for count in range(1, k + 1):
        cur = np.full(n + 1, np.inf)
        for b in range(count, n + 1):
            a = count - 1 + int(np.argmin(prev[count - 1 : b] + cost[count - 1 : b, b]))
            cur[b] = prev[a] + cost[a, b]
            back[count, b] = a
        prev = cur
    groups = []
    b = n
    for count in range(k, 0, -1):
        a = back[count, b]
        groups.append(list(range(a, b)))
        b = a
    assert b == 0
    return groups[::-1]


def curves(z, w, orders):
    n = len(w)
    # Each permutation changes both mass and row order. Interval SSE via 2-D prefix sums.
    W = w[orders]
    G = (z @ z.T) * w[:, None] * w[None, :]
    M = np.pad(W.cumsum(1), ((0, 0), (1, 0)))
    S = np.pad(
        G[orders[:, :, None], orders[:, None, :]].cumsum(1).cumsum(2), ((0, 0), (1, 0), (1, 0))
    )
    diagonal = np.diagonal(S, axis1=1, axis2=2)
    length = M[:, None, :] - M[:, :, None]
    d = diagonal[:, None, :] + diagonal[:, :, None] - 2 * S
    cost = np.maximum(length - d / np.maximum(length, 1e-12), 0)
    cost /= np.maximum(cost[:, 0, -1], 1e-12)[:, None, None]
    cost[:, np.tril_indices(n + 1)[0], np.tril_indices(n + 1)[1]] = np.inf
    cost[:, np.arange(n), np.arange(n) + 1] = 0
    cost[:, 0, -1] = 1
    q = cost[:, 0, :].copy()
    result = [q[:, -1]]
    for k in range(2, n + 1):
        q = (q[:, k - 1 : n, None] + cost[:, k - 1 : n, k:]).min(axis=1)
        result.append(q[:, -1])
        q = np.pad(q, ((0, 0), (k, 0)), constant_values=np.inf)
    return np.stack(result, axis=1)


def partition(dataset, parent, embeddings, lengths):
    """Return half-open unit intervals in source order."""
    z = np.asarray(embeddings, dtype=float)
    w = np.asarray(lengths, dtype=float)
    if z.ndim != 2 or not len(z) or w.shape != (len(z),) or not np.all(w > 0):
        raise ValueError("Expected one positive token length per unit")
    norm = np.linalg.norm(z, axis=1, keepdims=True)
    if not np.all(np.isfinite(norm) & (norm > 0)) or not np.all(np.isfinite(w)):
        raise ValueError("Invalid embeddings or lengths")
    z = z / norm
    w = w / w.sum()
    cost = variance_cost(z.T, w)
    n = len(w)
    if n <= 2 or cost[0, -1] <= 1e-12:
        return [(0, n)]
    key = dumps(["20261221", dataset, parent], ensure_ascii=False, separators=(",", ":"))
    rng = np.random.default_rng(int(sha256(key.encode()).hexdigest()[:16], 16))
    orders = np.array([np.arange(n)] + [rng.permutation(n) for _ in range(32)])
    res = curves(z, w, orders)
    gap = (1 - res[0]) - (1 - res[1:].mean(axis=0))
    k = int(np.argmax(gap.round(10))) + 1
    return [(g[0], g[-1] + 1) for g in minimize(cost / cost[0, -1], k)]


def margins(groups, p, scores, lengths):
    if not scores:
        return {}, {}, {}
    assert len(p) == len(groups) > 0

    def mean(g):
        return sum(scores[v] * lengths[v] for v in g) / sum(lengths[v] for v in g)

    pool = mean(scores)
    mid = fmean(p)
    a = {v: s - pool for v, s in scores.items()}
    b = {}
    local = {}
    for g, parent in zip(groups, p, strict=True):
        m = mean(g)
        for v in g:
            local[v] = scores[v] - m
            b[v] = local[v] + (parent - mid)
    assert a.keys() == b.keys()
    return a, b, local


def compute(parts, p, s, mass, deps):
    if not s:
        return {}, {}, 0.0
    s = {v: float(x) for v, x in s.items()}
    a, b, local = margins(parts, p, s, mass)
    sd = sqrt(sum(mass[v] * a[v] ** 2 for v in s) / sum(mass[v] for v in s))
    # Each group must be wholly in the current public scope.
    direct = {}
    z = {}
    for v in s:
        g = (v, *deps.get(v, ()))
        if all(w in s for w in g):
            direct[v] = max(max(a[w], local[w]) for w in g)
            z[v] = max(max(a[w], b[w]) for w in g) / sd if sd > 1e-12 else float("inf")
    return direct, z, sd


def choose(d, t):
    return {v for v, margin in d.items() if margin >= t}


def calibrate(workloads):
    """Each workload yields (reference margins, normalized margins, required IDs)."""
    limits = []
    for workload in workloads:
        levels = []
        target = 0
        for direct, z, need in workload:
            need = set(need)
            if need and need <= z.keys():
                target += need <= choose(direct, -1e-12)
                levels.append(min(z[v] for v in need))
        if target:
            t = sorted(levels, reverse=True)[target - 1]
            if isfinite(t):
                limits.append(t)
    return min(limits, default=0.0)


def select(groups, parent_scores, scores, lengths, dependencies, threshold=-0.1617692260601263):
    """Supply each dependency group as the full set of peers for each member."""
    _, z, _ = compute(groups, parent_scores, scores, lengths, dependencies)
    return [v for v in scores if v in z and z[v] >= threshold]


def cosines(query, candidates):
    """Each candidate holds View IDs, normalized View rows and a normalized parent vector."""
    q = np.array(query, dtype=np.float32)
    q /= np.linalg.norm(q)
    groups, parents, scores = [], [], {}
    for ids, rows, parent in candidates:
        groups.append(ids)
        parents.append(float(parent @ q))
        scores.update(zip(ids, rows @ q, strict=True))
    return groups, parents, scores


def pack(selected, records):
    """Collapse complete records in source order, using the first ID as the atom key."""
    representatives = {v: group[0] for group in records for v in group}
    members = {group[0]: group for group in records}
    order = tuple(dict.fromkeys(representatives.get(v, v) for v in selected))
    if tuple(v for a in order for v in members.get(a, (a,))) != tuple(selected):
        raise ValueError("Incomplete or unordered record")
    return order
