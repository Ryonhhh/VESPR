import ctypes as ct
import heapq
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

native = ct.CDLL(str(Path(__file__).resolve().with_name("planner.so")))
INT, P = ct.c_int, ct.c_void_p
for name, args, result in [
    ("index_new", [INT] * 3 + [P] * 3, P),
    ("index_free", [P], None),
    ("index_write", [P, INT, P, P, INT, P], INT),
    ("anchors", [P, INT, P, P, INT], INT),
    ("list_index", [P, INT, P], INT),
    ("pairs", [INT, INT, P, P], None),
    ("depth_route", [INT] * 5 + [P] * 5 + [INT] + [P] * 2, ct.c_double),
]:
    f = getattr(native, name)
    f.argtypes = args
    f.restype = result


def geometry(bits):
    """Jaccard Laplacian. Project a stable ID vector to resolve tied eigenspaces."""
    n, w = bits.shape
    a = np.empty((n, n))
    native.pairs(n, w, bits.ctypes.data, a.ctypes.data)
    union = a.diagonal()[:, None] + a.diagonal()[None, :] - a
    a /= np.maximum(union, 1.0)
    y = np.arange(n, dtype=float)
    # Separate connected components (zero-degree nodes are singletons).
    seen = np.zeros(n, bool)
    result = []
    for i in range(n):
        if seen[i]:
            continue
        group = a[i] > 0
        group[i] = True
        while True:
            hits = group | np.any(a[group] > 0, axis=0)
            if np.array_equal(hits, group):
                break
            group = hits
        seen |= group
        loc = np.flatnonzero(group)
        if len(loc) > 2:
            mat = a[np.ix_(loc, loc)]
            lam, vec = np.linalg.eigh(np.diag(mat.sum(axis=1)) - mat)
            basis = vec[:, 1:][:, np.isclose(lam[1:], lam[1], rtol=1e-10, atol=1e-12)]
            x = basis @ (basis.T @ y[loc])
            if np.linalg.norm(x) < 1e-9:
                x = basis @ basis[np.argmax((basis * basis).sum(axis=1))]
            loc = loc[np.argsort(x.round(9), kind="stable")]
        result.extend(loc)
    return np.asarray(result, np.int32)


def isotonic(writes, reads):
    """L2 monotone projection weighted by block counts. Left extension in support gaps."""
    stack = []
    for i, w in enumerate(writes):
        if not w:
            continue
        stack.append([i, int(reads[i]), int(w)])
        while len(stack) > 1 and stack[-2][1] * stack[-1][2] >= stack[-1][1] * stack[-2][2]:
            _, r, k = stack.pop()
            stack[-1][1] += r
            stack[-1][2] += k
    p = np.zeros(len(writes))
    for j, (i, r, k) in enumerate(stack):
        p[i : stack[j + 1][0] if j + 1 < len(stack) else len(p)] = r / k
    return p


def project(cols, sizes, head, b, obs, at):
    """Sort eligible requests by their deepest resident alternative."""
    words = (obs + 63) // 64
    size = words * 8
    raw = np.frombuffer(b"".join(col.to_bytes(size, "little") for col in cols), np.uint8)
    X = np.unpackbits(raw.reshape(len(cols), size), axis=1, bitorder="little")[:, :obs]
    possible = (head + sizes @ X) // b
    seen = 0
    olddepth = np.full(obs, head // b, np.int32)
    for d in sorted(at, reverse=True):
        new = at[d] & ~seen
        if not new:
            continue
        v = np.frombuffer(new.to_bytes(size, "little"), np.uint8)
        eligible = np.unpackbits(v, bitorder="little")[:obs].view(bool)
        olddepth[eligible] = d
        seen |= new
    gap = possible - olddepth
    active = np.flatnonzero(gap > 0)
    ids = active[np.argsort(olddepth[active], kind="stable")]
    depth = olddepth[ids]
    # rank[0] stores the size of the empty-prefix cohort. Depths start at one.
    top = (head + int(sizes.sum())) // b
    rank = np.searchsorted(depth, np.arange(top + 1), side="left").astype(np.int32)
    rank[0] = len(ids)
    packed = np.zeros((len(cols), max(1, (len(ids) + 63) // 64)), np.uint64)
    features = X[:, ids]
    dest = np.packbits(features, axis=1, bitorder="little")
    packed.view(np.uint8)[:, : dest.shape[1]] = dest
    return packed, rank


class Witnesses:
    """For each ordered material prefix store its last still resident block.
    All parent prefixes have their own witnesses. A hit can stop inside a View.
    """

    def __init__(self):
        self.root = {}
        self.keys = {}

    def write(self, order, keys, gone, head, sizes, b):
        for key in gone:
            for node in self.keys.pop(int(key), ()):
                while node[1] and node[1][-1] not in self.keys:
                    node[1].pop()
                if not node[1]:
                    node[0].pop(node[3], None)
        tree = self.root
        for v in order:
            lo = head // b
            head += sizes[v]
            hi = head // b
            node = tree.setdefault(v, [tree, [], {}, v, lo])
            if hi > lo:
                span = node[1]
                for pos in range(lo + len(span), hi):
                    key = keys[pos]
                    self.keys.setdefault(key, []).append(node)
                    span.append(key)
            tree = node[2]


class Incremental(Witnesses):
    def __init__(self, post):
        super().__init__()
        self.post = post
        self.claim = {}  # physical last block -> (depth, bitset of prior demands)
        self.at = {}

    def assign(self, depth, key, mask):
        d, m = self.claim.get(key, (depth, 0))
        assert depth == d
        self.claim[key] = (depth, m | mask)
        self.at[depth] = self.at.get(depth, 0) | mask

    def write(self, order, keys, gone, head, sizes, b):
        lost = {}
        for k in gone:
            item = self.claim.pop(int(k), None)
            if item:
                d, bits = item
                lost[d] = lost.get(d, 0) | bits
                self.at[d] &= ~bits
        super().write(order, keys, gone, head, sizes, b)
        # post includes the new demand. Its own chain already reaches the
        # full material depth, so no latent alternative could improve it yet.
        mask = -1
        for v in order:
            lo = head // b
            head += sizes[v]
            mask &= self.post[v]
            d = head // b
            if d > lo:
                self.assign(d, keys[d - 1], mask)
        if not lost:
            return
        damaged = surviving = 0
        for d in sorted(self.at, reverse=True):
            surviving |= self.at[d]
            damaged |= lost.get(d, 0) & ~surviving
        if not damaged:
            return
        todo = [(self.root, damaged)]
        while todo:
            tree, mask = todo.pop()
            for v, (_, span, child, _, lo) in tree.items():
                common = mask & self.post[v]
                if common and span:
                    self.assign(lo + len(span), span[-1], common)
                if common and child:
                    todo.append((child, common))


def block_path(keys, data, block):
    parent = 0
    path = []
    raw = data.tobytes()
    for i in range(0, len(data) - block + 1, block):
        parent = keys.setdefault((parent, raw[4 * i : 4 * (i + block)]), len(keys) + 1)
        path.append(parent)
    return path


def tokens(values):
    data = np.array(values, dtype=np.int32, order="C")
    if data.ndim != 1:
        raise ValueError("Expected a flat sequence of token IDs")
    return data


class Planner:
    """One library, one cache, one chronological stream."""

    def __init__(self, header, atoms, history, capacity, prices, policy="lru", block=16):
        if not isinstance(block, int) or not isinstance(capacity, int):
            raise TypeError("Integer cache settings required")
        if policy not in {"lru", "lru2", "support"} or capacity < 1 or block < 1:
            raise ValueError("Invalid cache settings")
        self.header = tokens(header)
        self.atoms = {v: tokens(a) for v, a in atoms.items()}
        self.ids = {v: i for i, v in enumerate(atoms)}
        self.sizes = {v: len(a) for v, a in self.atoms.items()}
        if any(n == 0 for n in self.sizes.values()):
            raise ValueError("Empty atom")
        self.block, self.capacity, self.policy = block, capacity, policy
        self.post = defaultdict(int)
        for i, order in enumerate(history):
            for v in order:
                self.post[v] |= 1 << i
        self.initial = dict(self.post)
        self.witness = Incremental(self.post)
        self.n = len(history)
        self.t = 0
        self.training = prices is None
        if self.training:
            prices = np.minimum(1.0, np.arange(self.n + 1) / max(1, self.n - 1))
        self.prices = np.ascontiguousarray(prices, dtype=float)
        if (
            self.prices.ndim != 1
            or not len(self.prices)
            or not (
                0 <= self.prices[0] and self.prices[-1] <= 1 and (np.diff(self.prices) >= 0).all()
            )
        ):
            raise ValueError("Expected nondecreasing read probabilities")
        self.keys = {}
        self.live = {}
        self.children = Counter()
        self.last = {}
        self.heap = []
        flat = np.concatenate(list(self.atoms.values())) if atoms else tokens([])
        offsets = np.cumsum([0, *self.sizes.values()], dtype=np.int32)
        self.index = native.index_new(
            block,
            len(atoms),
            len(self.header),
            self.header.ctypes.data,
            flat.ctypes.data,
            offsets.ctypes.data,
        )

    def close(self):
        if self.index:
            native.index_free(self.index)
            self.index = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _order(self, selected, legend):
        s = sorted(selected)
        n = len(s)
        if not n:
            return ()
        if n > 128 or n != len(set(s)):
            raise ValueError("Expected at most 128 distinct atoms")
        ids = tokens([self.ids[v] for v in s])
        count = native.anchors(self.index, n, ids.ctypes.data, legend.ctypes.data, len(legend))
        live = np.empty((count, n + 2), np.int32)
        if native.list_index(self.index, n, live.ctypes.data) != count:
            raise RuntimeError("Invalid anchor count")
        h, b = len(self.header), self.block
        sizes = tokens([self.sizes[v] for v in s])
        cols = [self.post[v] for v in s]
        if self.training:
            width = 8 * ((self.n + 63) // 64)
            mask = ~(1 << self.t)
            packed = b"".join((c & mask).to_bytes(width, "little") for c in cols)
            bits = np.frombuffer(packed, np.uint64).reshape(n, -1)
            rank = np.full((h + sizes.sum()) // b + 1, self.n, np.int32)
        else:
            bits, rank = project(cols, sizes, h, b, self.n + self.t, self.witness.at)
        coord = geometry(bits)
        out = np.empty(n, np.int32)
        native.depth_route(
            n,
            bits.shape[1],
            b,
            h,
            count,
            live.ctypes.data,
            coord.ctypes.data,
            sizes.ctypes.data,
            bits.ctypes.data,
            rank.ctypes.data,
            len(self.prices) - 1,
            self.prices.ctypes.data,
            out.ctypes.data,
        )
        return tuple(s[i] for i in out)

    def _update(self, order, data):
        b = self.block
        path = block_path(self.keys, data, b)
        if len(path) > self.capacity:
            raise ValueError("Request exceeds the cache capacity")
        hit = next((j for j, k in enumerate(path) if k not in self.live), len(path))
        protected = set(path[:hit])
        gone = []
        while len(self.live) + len(path) - hit > self.capacity:
            entry = heapq.heappop(self.heap)
            k = entry[-2]
            if k in protected or self.children[k] or self.live.get(k) != entry:
                continue
            parent = entry[-1]
            gone.append(k)
            del self.live[k]
            self.children[parent] -= 1
            if parent and not self.children[parent]:
                heapq.heappush(self.heap, self.live[parent])
        mask = (1 << self.n) - 1 if self.policy == "support" else 0
        offset = len(self.header)
        pos = parent = 0
        for depth, k in enumerate(path, 1):
            if depth > hit:
                self.children[parent] += 1
            credit = 0
            if self.policy == "support":
                while offset < depth * b and pos < len(order):
                    v = order[pos]
                    mask &= self.initial.get(v, 0)
                    offset += self.sizes[v]
                    pos += 1
                if offset >= depth * b:
                    credit = mask.bit_count()
            prev = self.last.get(k, 0) if self.policy != "lru" else 0
            self.last[k] = self.t + 1
            self.live[k] = (credit, prev, self.t + 1, -depth, k, parent)
            parent = k
        if path and not self.children[parent]:
            heapq.heappush(self.heap, self.live[parent])
        ids, removed = tokens(path), tokens(gone)
        size = native.index_write(
            self.index, len(path), ids.ctypes.data, data.ctypes.data, len(gone), removed.ctypes.data
        )
        if size != len(self.live):
            raise RuntimeError("Inconsistent cache index")
        if not self.training:
            for v in order:
                self.post[v] |= 1 << (self.n + self.t)
            self.witness.write(order, path, gone, len(self.header), self.sizes, b)
        self.t += 1
        return min(hit, (len(data) - 1) // b) * b, path, gone

    def serve(self, selected, legend, query, *, fixed=False):
        """Return the atom order, prompt length and reused token count."""
        if not self.index or not len(query) or (self.training and self.t >= self.n):
            raise ValueError("Closed planner, empty query or exhausted history")
        suffix = tokens(legend)
        order = tuple(selected) if fixed else self._order(selected, suffix)
        data = np.concatenate([self.header, *(self.atoms[v] for v in order), suffix, tokens(query)])
        self.prompt = data
        hit, self.path, self.gone = self._update(order, data)
        return order, len(data), hit


def fit(header, atoms, history, capacity, block=16):
    """Estimate first reads from (atom IDs, source legend, query) triples."""
    n = len(history)
    if n < 2:
        raise ValueError("At least two historical requests are required")
    writes = np.zeros(n + 1, np.int64)
    reads = np.zeros_like(writes)
    pending = {}
    with Planner(header, atoms, [r[0] for r in history], capacity, None, block=block) as model:
        for i, request in enumerate(history):
            order, _, hit = model.serve(*request)
            for key in model.path[: hit // block]:
                group = pending.pop(key, None)
                if group is not None:
                    reads[group] += 1
            for key in model.gone:
                pending.pop(key, None)
            offset = len(header)
            pos = max(offset, hit) // block
            mask = ~(1 << i)
            for v in order:
                mask &= model.post[v]
                offset += model.sizes[v]
                end = offset // block
                if end > pos:
                    group = mask.bit_count()
                    writes[group] += end - pos
                    for key in model.path[pos:end]:
                        pending[key] = group
                    pos = end
    return isotonic(writes, reads)


def cost(header, atoms, history, capacity, block=16):
    freq = Counter(v for selected, _, _ in history for v in selected)
    weight = {v: n * len(atoms[v]) for v, n in freq.items()}
    total = 0
    with Planner(header, atoms, [], capacity, [0.0], block=block) as model:
        for selected, legend, query in history:
            order = sorted(selected, key=lambda v: -weight[v])
            _, length, hit = model.serve(order, legend, query, fixed=True)
            total += length - hit
    return total


def tree_size(header, atoms, history, block=16):
    """Count distinct complete blocks along historical input paths."""
    paths = {}
    for selected, legend, query in history:
        data = np.concatenate(
            [tokens(header), *(tokens(atoms[v]) for v in selected), tokens(legend), tokens(query)]
        )
        block_path(paths, data, block)
    return len(paths)


def train(header, views, parents, capacity=None, block=16, policy="lru"):
    """Each rendering supplies its atom table and historical triples."""
    if len(views[1]) != len(parents[1]):
        raise ValueError("Both renderings require the same history")
    if capacity is None:
        capacity = tree_size(header, *views, block) // 20
    prices = fit(header, *views, capacity, block)
    fine = cost(header, *views, capacity, block)
    coarse = cost(header, *parents, capacity, block)
    name, (atoms, history) = ("views", views) if fine < coarse else ("parents", parents)
    return name, Planner(header, atoms, [r[0] for r in history], capacity, prices, policy, block)
