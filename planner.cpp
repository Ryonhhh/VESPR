#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>
using namespace std;
using W = uint64_t;

namespace folded {
using Atom = vector<int>;
struct Block {
    int up;
    Atom data;
    bool operator==(const Block &x) const { return up == x.up && data == x.data; }
};
struct Hash {
    size_t operator()(const Block &x) const {
        uint64_t z = x.up;
        for (int w : x.data)
            z = z * 0x9e3779b1u + unsigned(w);
        return z;
    }
};
struct Entry {
    Atom row;
    int k;
};
struct Index {
    int b, root = 0;
    vector<Atom> words;
    unordered_map<Block, int, Hash> lookup;
    unordered_map<int, Block> inverse;
    // No readable child implies no completion of a partially filled
    // block, even if many zero-block atoms or the legend would fit next.
    unordered_map<int, int> children;
    vector<Entry> access;
    Atom legend;
    explicit Index(int width, int n, int head, const int *p0, const int *tokens, const int *off)
        : b(width) {
        words.emplace_back(p0, p0 + head);
        for (int i = 0; i < n; ++i)
            words.emplace_back(tokens + off[i], tokens + off[i + 1]);
    }
    void commit(int m, const int *ids, const int *tokens, int drop, const int *removed) {
        for (int j = 0; j < drop; ++j) {
            auto it = inverse.find(removed[j]);
            assert(it != inverse.end());
            auto count = children.find(it->second.up);
            assert(count != children.end() && count->second > 0);
            if (!--count->second)
                children.erase(count);
            auto n = lookup.erase(it->second);
            assert(n == 1);
            inverse.erase(it);
        }
        int i = m - 1;
        while (i >= 0 && inverse.find(ids[i]) == inverse.end())
            --i;
        for (++i; i < m; ++i) {
            Block node{i ? ids[i - 1] : 0, Atom(tokens + i * b, tokens + (i + 1) * b)};
            ++children[node.up];
            auto a = lookup.emplace(node, ids[i]);
            assert(a.second);
            auto w = inverse.emplace(ids[i], std::move(node));
            assert(w.second);
        }
    }
    // A partial token block is part of the DFS state even when a whole
    // atom does not produce an edge. Never skip an unfilled physical block.
    int extend(Block &scratch, const Atom &word, int &r) {
        int n = int(word.size());
        int emit = 0;
        for (int i = 0; i < n;) {
            int take = min(b - r, n - i);
            memcpy(scratch.data.data() + r, word.data() + i, take * sizeof(int));
            i += take;
            r += take;
            if (r != b)
                continue;
            auto it = lookup.find(scratch);
            if (it == lookup.end())
                return emit;
            scratch.up = it->second;
            r = 0;
            ++emit;
        }
        return emit;
    }
    void visit(const int *ids, int n, int depth, const Block &cur, int tail, Atom &row,
               __uint128_t left) {
        if (!children.count(cur.up))
            return;
        Block cursor{0, Atom(b)};
        for (auto bits = left; bits; bits &= bits - 1) {
            int v = uint64_t(bits) ? __builtin_ctzll(uint64_t(bits))
                                   : 64 + __builtin_ctzll(uint64_t(bits >> 64));
            cursor.up = cur.up;
            if (tail)
                memcpy(cursor.data.data(), cur.data.data(), tail * sizeof(int));
            int end = tail;
            int j = extend(cursor, words[1 + ids[v]], end);
            if (!j && end == b)
                continue;
            bool full = end != b && int(row.size()) + 1 == n;
            row.push_back(v);
            if (j || full) {
                if (full)
                    j += extend(cursor, legend, end);
                access.push_back({row, depth + j});
            }
            if (end != b && !full)
                visit(ids, n, depth + j, cursor, end, row, left ^ (__uint128_t(1) << v));
            row.pop_back();
        }
    }
    int collect(int n, const int *ids, const int *suffix, int size) {
        assert(0 < n && n <= 128);
        Block cursor{0, Atom(b)};
        int partial = 0;
        root = extend(cursor, words[0], partial);
        access.clear();
        legend.assign(suffix, suffix + size);
        access.push_back({{}, root});
        if (partial != b) {
            Atom row;
            visit(ids, n, root, cursor, partial, row, ~__uint128_t(0) >> (128 - n));
        }
        return access.size();
    }
};
} // namespace folded
using folded::Index;
extern "C" {
Index *index_new(int b, int n, int head, const int *p, const int *v, const int *off) {
    return new Index(b, n, head, p, v, off);
}
void index_free(Index *x) { delete x; }
int index_write(Index *x, int m, const int *ids, const int *tokens, int r, const int *gone) {
    x->commit(m, ids, tokens, r, gone);
    return x->lookup.size();
}
int anchors(Index *x, int n, const int *ids, const int *legend, int size) {
    return x->collect(n, ids, legend, size);
}
int list_index(Index *x, int n, int *data) {
    if (n < 0 || any_of(x->access.begin(), x->access.end(),
                        [n](const auto &a) { return a.row.size() > size_t(n); }))
        return -1;
    for (auto &a : x->access) {
        data[0] = a.row.size();
        data[1] = a.k;
        copy(a.row.begin(), a.row.end(), data + 2);
        data += n + 2;
    }
    return x->access.size();
}
}

extern "C" void pairs(int n, int m, const W *masks, double *mat) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j <= i; ++j) {
            int s = 0;
            for (int t = 0; t < m; ++t)
                s += __builtin_popcountll(masks[i * m + t] & masks[j * m + t]);
            mat[i * n + j] = mat[j * n + i] = s;
        }
}

struct Price {
    const int *rank;
    const double *phi;
    int cap;
    inline double p(int count) const { return phi[min(cap, count)]; }
    // Number of consumers in the current prefix who still need block d.
    inline int deficit(const W *x, int d, int count, int lo, int hi) const {
        int k = rank[d], w = k / 64;
        if (w < lo)
            return 0;
        if (w >= hi)
            return count;
        int part = k % 64;
        if (w - lo < hi - w) {
            int r = __builtin_popcountll(x[w] & ((W(1) << part) - 1));
            for (int j = lo; j < w; ++j)
                r += __builtin_popcountll(x[j]);
            return r;
        }
        int r = count - __builtin_popcountll(x[w] >> part);
        for (int j = w + 1; j < hi; ++j)
            r -= __builtin_popcountll(x[j]);
        return r;
    }
    inline double value(const W *bits, int l, int r, int count, int lo, int hi) const {
        if (r <= l)
            return 0;
        if (!count || rank[r] <= 64 * lo)
            return (r - l) * phi[0];
        if (rank[l + 1] >= 64 * hi)
            return (r - l) * p(count);
        int x = deficit(bits, r, count, lo, hi);
        if (!x || rank[r] == rank[l + 1])
            return (r - l) * p(x);
        double sum = p(x);
        for (int d = r - 1; d > l; --d) {
            if (rank[d] != rank[d + 1])
                x = deficit(bits, d, count, lo, hi);
            if (!x)
                return sum + (d - l) * phi[0];
            sum += p(x);
        }
        return sum;
    }
};
extern "C" double depth_route(int n, int m, int b, int head, int na, const int *entries,
                              const int *coord, const int *len, const W *masks, const int *rank,
                              int limit, const double *prob, int *result) {
    Price tariff{rank, prob, limit};
    vector<W> chain((n + 1) * m, ~W(0)), state(m);
    vector<int> count(n + 1, rank[0]), hl(n + 1, head), left(n + 1), right(n + 1, m);
    vector<int> cut(n * n), depth(n * n), pref(n + 1), winner;
    vector<double> dp(n * n);
    vector<int> rem, out;
    vector<char> used(n);
    int bestk = -1, shared = 0, total = head, maxread = 0;
    double best = -1;
    for (int j = 0; j < n; ++j)
        total += len[j];
    for (int j = 0; j < na; j++)
        maxread = max(maxread, entries[j * (n + 2) + 1]);
    const int *previous = nullptr;
    int previous_length = 0;
    for (int t = 0; t < na; ++t) {
        const int *a = entries + t * (n + 2);
        int r = a[0], k = a[1];
        const int *order = a + 2;
        shared = 0;
        while (shared < min(previous_length, r) && previous[shared] == order[shared])
            ++shared;
        for (int j = shared; j < r; ++j) {
            int v = order[j];
            hl[j + 1] = hl[j] + len[v];
            const W *src = masks + v * m;
            W *dest = chain.data() + m * (j + 1);
            int lo = left[j], hi = right[j], cnt = 0;
            for (int i = lo; i < hi; ++i)
                cnt += __builtin_popcountll(dest[i] = dest[i - m] & src[i]);
            while (lo < hi && !dest[lo])
                ++lo;
            while (lo < hi && !dest[hi - 1])
                --hi;
            count[j + 1] = cnt;
            left[j + 1] = lo;
            right[j + 1] = hi;
        }
        previous = order;
        previous_length = r;
        int h = hl[r], d0 = max(k, h / b);
        if (r)
            assert(hl[r - 1] / b <= k);
        const W *common = chain.data() + m * r;
        double score = k + tariff.value(common, max(k, head / b), d0, count[r], left[r], right[r]);
#ifndef UNPRUNED
        // A deeper block cannot have more customers than the whole current cohort.
        if (score + max(0, total / b - d0) * tariff.p(count[r]) + 1e-8 < max(best, double(maxread)))
            continue;
#endif
        fill(used.begin(), used.end(), 0);
        for (int i = 0; i < r; ++i)
            used[order[i]] = 1;
        rem.clear();
        for (int i = 0; i < n; ++i)
            if (!used[coord[i]])
                rem.push_back(coord[i]);
        const int l = rem.size();
        for (int j = 0; j < l; ++j)
            pref[j + 1] = pref[j] + len[rem[j]];
#ifndef UNPRUNED
        // Drop all outside alternatives, then relax each conjunction to a singleton.
        // This monotone upper envelope permits fractional atom charging.
        double bound = 0, mx = 0;
        for (int v : rem) {
            int cnt = 0;
            for (int i = left[r]; i < right[r]; ++i)
                cnt += __builtin_popcountll(common[i] & masks[v * m + i]);
            double p = tariff.p(cnt);
            bound += p * len[v];
            mx = max(mx, p);
        }
        if (score + (bound + mx * (h % b)) / b + 1e-8 < max(best, double(maxread)))
            continue;
#endif
        for (int i = l - 1; i >= 0; --i) {
            int lo = left[r], hi = right[r];
            copy(common + lo, common + hi, state.begin() + lo);
            for (int j = i; j < l; ++j) {
                int cnt = 0;
                const W *v = masks + rem[j] * m;
                for (int t = lo; t < hi; ++t)
                    cnt += __builtin_popcountll(state[t] &= v[t]);
                while (lo < hi && !state[lo])
                    ++lo;
                while (lo < hi && !state[hi - 1])
                    --hi;
                int u = i * l + j, d = depth[u] = max(k, (h + pref[j + 1] - pref[i]) / b);
                if (i == j) {
                    dp[u] = tariff.value(state.data(), d0, d, cnt, lo, hi);
                    cut[u] = i;
                    continue;
                }
                int dl = depth[u + l], dr = depth[u - 1], a = max(dl, dr);
                double both = tariff.value(state.data(), a, d, cnt, lo, hi);
                double diff = tariff.value(state.data(), min(dl, dr), a, cnt, lo, hi);
                double x = dp[u + l] + (dl < a ? diff : 0.), y = dp[u - 1] + (dr < a ? diff : 0.);
                if (x > y + 1e-11) {
                    dp[u] = x + both;
                    cut[u] = i;
                } else {
                    dp[u] = y + both;
                    cut[u] = j;
                }
            }
        }
        if (l)
            score += dp[l - 1];
        if (score < best - 1e-10 || (abs(score - best) <= 1e-10 && k < bestk))
            continue;
        out.assign(order, order + r);
        out.resize(n);
        int i = 0, j = l - 1;
        for (int pos = n - 1; pos >= r; --pos) {
            int z = cut[i * l + j];
            out[pos] = rem[z];
            if (z == i)
                ++i;
            else
                --j;
        }
        if (score > best + 1e-10 || k > bestk || out < winner) {
            winner = out;
            best = score;
            bestk = k;
        }
    }
    assert(bestk >= 0);
    copy(winner.begin(), winner.end(), result);
    return best;
}
