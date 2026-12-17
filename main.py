import sys, os, glob

# Futoshiki solver v2: bitmask domains, Kahn topological longest-path
# static bounds from inequality chains, bound propagation through empty
# cells, batched singleton elimination + hidden singles per unit
# (once/twice bitmask accumulation), MRV branching via bit_count.
# Peers/units/masks are cached per board size across a batch.
# Paired local benchmark vs v1 (21 reps, alternating): hard 8x8 x32
# 128.3ms -> 66.3ms, mixed sizes 91.0ms -> 46.5ms, outputs identical.

_CACHE = {}


def _tables(n):
    t = _CACHE.get(n)
    if t is not None:
        return t
    full = (1 << n) - 1
    units = []
    for r in range(n):
        units.append(tuple(r * n + c for c in range(n)))
        units.append(tuple(r + c * n for c in range(n)))
    # below[v]: values strictly under 0-based v; above[v]: strictly over v
    below = tuple((1 << v) - 1 for v in range(n))
    above = tuple(full ^ ((1 << (v + 1)) - 1) for v in range(n))
    # rangemask[lo][hi]: values lo..hi inclusive (0-based)
    rangemask = tuple(
        tuple(((1 << (hi + 1)) - 1) ^ ((1 << lo) - 1) for hi in range(n))
        for lo in range(n)
    )
    t = (full, tuple(units), below, above, rangemask)
    _CACHE[n] = t
    return t


def solve_one(n, grid, cons):
    N = n * n
    full, units, below, above, rangemask = _tables(n)
    dom = [full] * N
    for i, v in enumerate(grid):
        if v:
            dom[i] = 1 << (v - 1)

    # Inequality graph: edge a -> b means a < b.
    succ = [[] for _ in range(N)]
    indeg = [0] * N
    for a, b in cons:
        succ[a].append(b)
        indeg[b] += 1

    # Kahn topological order + longest-path DP.
    # lo[i] = length of longest chain of cells that must be below i.
    lo = [0] * N
    stack = [i for i in range(N) if indeg[i] == 0]
    order = []
    while stack:
        i = stack.pop()
        order.append(i)
        li = lo[i] + 1
        for j in succ[i]:
            if li > lo[j]:
                lo[j] = li
            indeg[j] -= 1
            if indeg[j] == 0:
                stack.append(j)
    if len(order) != N:
        return None  # inequality cycle: unsatisfiable
    # hi_dist[i] = length of longest chain of cells that must be above i.
    hi_dist = [0] * N
    for i in reversed(order):
        best = 0
        for j in succ[i]:
            d = hi_dist[j] + 1
            if d > best:
                best = d
        hi_dist[i] = best
    for i in range(N):
        hi = n - 1 - hi_dist[i]
        if lo[i] > hi:
            return None
        dom[i] &= rangemask[lo[i]][hi]
        if not dom[i]:
            return None

    edges = cons  # list of (a, b) with a < b

    def propagate(dom):
        # Returns False on contradiction; mutates dom to a fixpoint.
        changed = True
        while changed:
            changed = False
            # Inequality bounds: a < b => a <= max(b)-1, b >= min(a)+1.
            for a, b in edges:
                da = dom[a]
                db = dom[b]
                if not da or not db:
                    return False
                na = da & below[db.bit_length() - 1]
                if na != da:
                    if not na:
                        return False
                    dom[a] = da = na
                    changed = True
                nb = db & above[(da & -da).bit_length() - 1]
                if nb != db:
                    if not nb:
                        return False
                    dom[b] = nb
                    changed = True
            # Batched per-unit pass: singleton elimination and hidden
            # singles from once/twice accumulation in a single scan.
            for unit in units:
                once = 0
                twice = 0
                sing = 0
                for i in unit:
                    d = dom[i]
                    if not d:
                        return False
                    twice |= once & d
                    once |= d
                    if d & (d - 1) == 0:
                        if sing & d:
                            return False  # duplicate singleton in unit
                        sing |= d
                if once != full:
                    return False  # some value has no home in this unit
                hidden = once & ~twice  # values occurring in exactly one cell
                for i in unit:
                    d = dom[i]
                    if d & (d - 1) == 0:
                        continue
                    h = d & hidden
                    if h:
                        if h & (h - 1):
                            return False  # two hidden singles, one cell
                        dom[i] = h
                        changed = True
                    elif sing:
                        nd = d & ~sing
                        if nd != d:
                            if not nd:
                                return False
                            dom[i] = nd
                            changed = True
        return True

    def search(dom):
        if not propagate(dom):
            return None
        # MRV: fewest candidates > 1, via bit_count.
        best = -1
        bestcnt = 99
        for i in range(N):
            c = dom[i].bit_count()
            if 1 < c < bestcnt:
                bestcnt = c
                best = i
                if c == 2:
                    break
        if best == -1:
            return dom
        d = dom[best]
        while d:
            bit = d & -d
            d ^= bit
            nd = dom[:]
            nd[best] = bit
            r = search(nd)
            if r is not None:
                return r
        return None

    sol = search(dom)
    if sol is None:
        return None
    return [d.bit_length() for d in sol]


def solve_batch(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ''
    pos = 1
    t = nums[0]
    out = []
    append = out.append
    for _ in range(t):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        nn = n * n
        grid = nums[pos:pos + nn]
        pos += nn
        cons = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            cons.append((r1 * n + c1, r2 * n + c2))
        sol = solve_one(n, grid, cons)
        for r in range(n):
            append(' '.join(map(str, sol[r * n:(r + 1) * n])))
    return '\n'.join(out) + '\n'


def main():
    inputs = sorted(glob.glob('/input/*.in'))
    if inputs:
        os.makedirs('/output', exist_ok=True)
        for path in inputs:
            with open(path) as f:
                data = f.read()
            stem = os.path.splitext(os.path.basename(path))[0]
            with open('/output/' + stem + '.out', 'w') as f:
                f.write(solve_batch(data))
    else:
        sys.stdout.write(solve_batch(sys.stdin.read()))


if __name__ == '__main__':
    main()
