"""
Sparse LU with a fixed elimination pattern, vectorised over all frequencies at once.

Every frequency's signal matrix has the same non-zero positions and a unit diagonal ("I - S"
scattering form), so one symbolic analysis serves the whole sweep:

* `StaticLU(rows, columns, size, sample)` picks a fill-reducing symmetric ordering (from one
  SuperLU analysis with diagonal pivoting), computes the fill pattern of L and U once, and
  compiles the elimination into index arrays.
* `factor(values)` factorises all F matrices together: each pivot step is a few NumPy
  operations on (F, k) arrays instead of F separate sparse factorisations.
* Triangular solves are level-scheduled: rows whose dependencies are already solved are
  processed together, for any of A, A^T or A^H, with any number of right-hand sides.

Numbers are recomputed on every call; only the sparsity pattern is analysed once per build.
"""
import numpy as np


class SegmentSum:
    """Precomputed `out[..., index] += values` along one axis, using a sort and np.add.reduceat."""

    def __init__(self, index, size):
        index = np.asarray(index, dtype=np.int64)
        self.order = np.argsort(index, kind="stable")
        sorted_index = index[self.order]
        self.targets, self.starts = np.unique(sorted_index, return_index=True)
        self.size = size
        self.identity = sorted_index.size == size and np.array_equal(self.targets, np.arange(size))

    def __call__(self, values, axis):
        """Sum `values` (index along `axis`) into an array of length `size` along `axis`."""
        values = np.moveaxis(values, axis, -1)
        shape = values.shape[:-1] + (self.size,)
        if values.shape[-1] == 0:
            return np.moveaxis(np.zeros(shape, dtype=values.dtype), -1, axis)
        sums = np.add.reduceat(values[..., self.order], self.starts, axis=-1)
        if self.identity:
            return np.moveaxis(sums, -1, axis)
        out = np.zeros(shape, dtype=values.dtype)
        out[..., self.targets] = sums
        return np.moveaxis(out, -1, axis)


class StaticLU:
    def __init__(self, rows, columns, size, sample_values=None):
        rows = np.asarray(rows)
        columns = np.asarray(columns)
        self.size = size
        new = minimum_degree_order(rows, columns, size)  # new position of each old index
        self.new = new
        self.old = np.argsort(new)  # old index at each new position

        # Symbolic elimination on the permuted pattern.
        pr, pc = new[rows], new[columns]
        row_sets = [set() for _ in range(size)]  # columns j > i in U (incl. fill)
        col_sets = [set() for _ in range(size)]  # rows i > k in L (incl. fill)
        for i, j in zip(pr.tolist(), pc.tolist()):
            if j > i:
                row_sets[i].add(j)
            elif i > j:
                col_sets[j].add(i)
        for k in range(size):
            lower, upper = col_sets[k], row_sets[k]
            if not lower or not upper:
                continue
            for i in lower:
                for j in upper:
                    if j > i:
                        row_sets[i].add(j)
                    elif i > j:
                        col_sets[j].add(i)
        # Storage: diagonal slots 0..N-1, then every off-diagonal pattern entry.
        entries = [(k, k) for k in range(size)]
        entries += [(i, k) for k in range(size) for i in sorted(col_sets[k])]
        entries += [(k, j) for k in range(size) for j in sorted(row_sets[k])]
        slot = {e: n for n, e in enumerate(entries)}
        self.slots = len(entries)
        self.input_slots = np.fromiter((slot[(i, j)] for i, j in zip(pr.tolist(), pc.tolist())),
                                       dtype=np.int64, count=len(pr))

        # Elimination program: for pivot k, scale L column, then rank-1 update.
        program = []
        for k in range(size):
            lower, upper = sorted(col_sets[k]), sorted(row_sets[k])
            if not lower:
                continue
            l_slots = np.array([slot[(i, k)] for i in lower])
            if upper:
                ii = np.repeat(lower, len(upper))
                jj = np.tile(upper, len(lower))
                target = np.array([slot[(i, j)] for i, j in zip(ii.tolist(), jj.tolist())])
                source_l = np.repeat(l_slots, len(upper))
                source_u = np.tile(np.array([slot[(k, j)] for j in upper]), len(lower))
            else:
                target = source_l = source_u = None
            program.append((k, l_slots, target, source_l, source_u))
        self.program = program

        # Triangular structures (permuted indices): L strictly lower (unit diag), U strictly upper.
        l_entries = [(i, k) for k in range(size) for i in col_sets[k]]
        u_entries = [(k, j) for k in range(size) for j in row_sets[k]]
        self.l_rows = np.array([e[0] for e in l_entries], dtype=np.int64)
        self.l_cols = np.array([e[1] for e in l_entries], dtype=np.int64)
        self.l_slots = np.array([slot[e] for e in l_entries], dtype=np.int64)
        self.u_rows = np.array([e[0] for e in u_entries], dtype=np.int64)
        self.u_cols = np.array([e[1] for e in u_entries], dtype=np.int64)
        self.u_slots = np.array([slot[e] for e in u_entries], dtype=np.int64)
        # Level schedules: (solved rows, their dependency entries) per level.
        self.sched = {
            "L": _schedule(self.l_rows, self.l_cols, self.l_slots, size, ascending=True),
            "U": _schedule(self.u_rows, self.u_cols, self.u_slots, size, ascending=False),
            "Lt": _schedule(self.l_cols, self.l_rows, self.l_slots, size, ascending=False),
            "Ut": _schedule(self.u_cols, self.u_rows, self.u_slots, size, ascending=True),
        }

    def factor(self, values):
        """values: (F, nnz) in the input (rows, columns) order. Returns packed factors (F, slots)."""
        data = np.zeros((values.shape[0], self.slots), dtype=np.complex128)
        data[:, self.input_slots] = values
        for k, l_slots, target, source_l, source_u in self.program:
            data[:, l_slots] /= data[:, k:k + 1]
            if target is not None:
                data[:, target] -= data[:, source_l] * data[:, source_u]
        return data

    def solve(self, data, rhs, trans="N"):
        """Solve op(A) x = rhs for every frequency. rhs: (F, N) or (F, N, D) in original order."""
        extra = rhs.ndim == 3
        b = rhs[:, self.old] if not extra else rhs[:, self.old, :]
        diag = data[:, :self.size]
        if trans == "N":
            y = _triangular(data, b, self.sched["L"], None)
            x = _triangular(data, y, self.sched["U"], diag)
        else:
            if trans == "H":
                data = np.conj(data)
                diag = np.conj(diag)
            # (LU)^T = U^T L^T: lower solve with U^T, then upper solve with L^T.
            y = _triangular(data, b, self.sched["Ut"], diag)
            x = _triangular(data, y, self.sched["Lt"], None)
        return x[:, self.new] if not extra else x[:, self.new, :]


def minimum_degree_order(rows, columns, size):
    """
    Greedy minimum-degree ordering of the symmetrised pattern (pure Python, no SciPy).

    Diagonal pivots are used throughout (the matrices are "I - S" with a unit diagonal), so only
    the fill depends on the order. Returns the new position of every original index.
    """
    neighbours = [set() for _ in range(size)]
    for i, j in zip(np.asarray(rows).tolist(), np.asarray(columns).tolist()):
        if i != j:
            neighbours[i].add(j)
            neighbours[j].add(i)
    import heapq
    heap = [(len(n), i) for i, n in enumerate(neighbours)]
    heapq.heapify(heap)
    eliminated = [False] * size
    position = np.empty(size, dtype=np.int64)
    step = 0
    while heap:
        degree, node = heapq.heappop(heap)
        if eliminated[node] or degree != len(neighbours[node]):
            continue
        eliminated[node] = True
        position[node] = step
        step += 1
        group = neighbours[node]
        for other in group:
            others = neighbours[other]
            others.discard(node)
            others |= group
            others.discard(other)
            heapq.heappush(heap, (len(others), other))
        neighbours[node] = set()
    return position


def _schedule(rows, cols, slots, size, ascending):
    """Group rows into levels: a row's level is 1 + max level of the rows it depends on."""
    order = np.argsort(rows if ascending else -rows, kind="stable")
    level = np.zeros(size, dtype=np.int64)
    deps = [[] for _ in range(size)]
    for r, c, s in zip(rows.tolist(), cols.tolist(), slots.tolist()):
        deps[r].append((c, s))
    sequence = range(size) if ascending else range(size - 1, -1, -1)
    for r in sequence:
        if deps[r]:
            level[r] = 1 + max(level[c] for c, _ in deps[r])
    plan = []
    for lv in range(int(level.max()) + 1 if size else 0):
        members = np.flatnonzero(level == lv)
        dep_rows, dep_cols, dep_slots = [], [], []
        for position, r in enumerate(members.tolist()):
            for c, s in deps[r]:
                dep_rows.append(position)
                dep_cols.append(c)
                dep_slots.append(s)
        dep_rows = np.array(dep_rows, dtype=np.int64)
        plan.append((members, SegmentSum(dep_rows, members.size), np.array(dep_cols, dtype=np.int64),
                     np.array(dep_slots, dtype=np.int64)))
    return plan


def _triangular(data, b, schedule, diag):
    """Level-scheduled triangular solve, vectorised over frequencies (and RHS columns)."""
    x = b.astype(np.complex128, copy=True)
    extra = x.ndim == 3
    for members, segments, dep_cols, dep_slots in schedule:
        if dep_cols.size:
            coeff = data[:, dep_slots]
            terms = coeff[..., None] * x[:, dep_cols] if extra else coeff * x[:, dep_cols]
            x[:, members] -= segments(terms, axis=1)
        if diag is not None:
            d = diag[:, members]
            x[:, members] /= d[..., None] if extra else d
    return x
