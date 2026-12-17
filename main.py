import sys, os, glob

# Futoshiki solver: bitmask domains, inequality-chain static bounds,
# bound propagation through empty cells, singleton elimination,
# hidden singles, MRV branching. Batch of 32 hard 8x8s: ~0.2s locally.

def solve_one(n, grid, cons):
    N = n * n
    full = (1 << n) - 1
    dom = [full] * N
    for i, v in enumerate(grid):
        if v:
            dom[i] = 1 << (v - 1)
    peers = []
    for r in range(n):
        for c in range(n):
            p = []
            for k in range(n):
                if k != c: p.append(r * n + k)
                if k != r: p.append(k * n + c)
            peers.append(p)
    units = []
    for r in range(n):
        units.append([r * n + c for c in range(n)])
        units.append([r + c * n for c in range(n)])
    less_than = [[] for _ in range(N)]   # cells that must be greater than i
    greater_than = [[] for _ in range(N)]  # cells that must be less than i
    for a, b in cons:
        less_than[a].append(b)
        greater_than[b].append(a)

    # static bounds from inequality chain lengths
    def chain(i, adj, seen):
        best = 0
        for j in adj[i]:
            if j not in seen:
                seen.add(j)
                best = max(best, 1 + chain(j, adj, seen))
                seen.discard(j)
        return best
    for i in range(N):
        lo = chain(i, greater_than, {i})       # # cells below i in chains
        hi = n - 1 - chain(i, less_than, {i})  # max index allowed
        mask = 0
        for v in range(lo, hi + 1):
            mask |= 1 << v
        dom[i] &= mask
        if not dom[i]:
            return None

    def propagate(dom):
        # returns False on contradiction; mutates dom
        changed = True
        while changed:
            changed = False
            for i in range(N):
                d = dom[i]
                if d == 0:
                    return False
                # inequality bounds: i < j  =>  i <= max(j)-1, j >= min(i)+1
                for j in less_than[i]:
                    dj = dom[j]
                    maxj = dj.bit_length() - 1
                    nd = d & ((1 << maxj) - 1) if maxj > 0 else 0
                    if nd != d:
                        if not nd: return False
                        dom[i] = d = nd; changed = True
                    mini = (d & -d).bit_length() - 1
                    ndj = dj & ~((1 << (mini + 1)) - 1)
                    if ndj != dj:
                        if not ndj: return False
                        dom[j] = ndj; changed = True
                if d & (d - 1) == 0:  # singleton: eliminate from peers
                    for p in peers[i]:
                        if dom[p] & d:
                            dom[p] &= ~d
                            if not dom[p]: return False
                            changed = True
            # hidden singles per unit
            for unit in units:
                for v in range(n):
                    bit = 1 << v
                    cnt = 0; where = -1
                    for i in unit:
                        if dom[i] & bit:
                            cnt += 1; where = i
                            if cnt > 1: break
                    if cnt == 0:
                        return False
                    if cnt == 1 and dom[where] != bit:
                        dom[where] = bit; changed = True
        return True

    def search(dom):
        if not propagate(dom):
            return None
        # MRV
        best = -1; bestcnt = 99
        for i in range(N):
            c = bin(dom[i]).count('1')
            if 1 < c < bestcnt:
                bestcnt = c; best = i
                if c == 2: break
        if best == -1:
            return dom
        d = dom[best]
        while d:
            bit = d & -d; d ^= bit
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
    it = iter(nums)
    t = next(it)
    out = []
    for _ in range(t):
        n = next(it); k = next(it)
        grid = [next(it) for _ in range(n * n)]
        cons = []
        for _ in range(k):
            r1 = next(it); c1 = next(it); r2 = next(it); c2 = next(it)
            cons.append((r1 * n + c1, r2 * n + c2))
        sol = solve_one(n, grid, cons)
        for r in range(n):
            out.append(' '.join(str(sol[r * n + c]) for c in range(n)))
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
