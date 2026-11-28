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

try:  # optional C kernel (built by `pip install -e .`); NumPy fallback otherwise
    from differometor import _lu_kernel as _kernel
except ImportError:  # pragma: no cover - depends on the build environment
    _kernel = None


class SegmentSum:
    """Precomputed `out[..., index] += values` along one axis, using a sort and np.add.reduceat."""

    def __init__(self, index, size):
        index = np.asarray(index, dtype=np.int64)
        if index.size and np.all(index[1:] >= index[:-1]):
            self.order = np.arange(index.size)  # already sorted: no argsort needed
            sorted_index = index
        else:
            self.order = np.argsort(index, kind="stable")
            sorted_index = index[self.order]
        if sorted_index.size:
            self.starts = np.flatnonzero(np.r_[True, sorted_index[1:] != sorted_index[:-1]])
            self.targets = sorted_index[self.starts]
        else:
            self.starts = self.targets = sorted_index
        self.size = size
        self.identity = sorted_index.size == size and np.array_equal(self.targets, np.arange(size))
        self.sorted = bool(np.array_equal(self.order, np.arange(index.size)))

    def sum_only(self, values):
        """Sums over axis 0 per unique target, in the order of `self.targets`."""
        return np.add.reduceat(values[self.order], self.starts, axis=0)

    def __call__(self, values, axis):
        """Sum `values` (index along `axis`) into an array of length `size` along `axis`."""
        if axis == 0:
            if values.shape[0] == 0:
                return np.zeros((self.size,) + values.shape[1:], dtype=values.dtype)
            sums = np.add.reduceat(values if self.sorted else values[self.order], self.starts, axis=0)
            if self.identity:
                return sums
            out = np.zeros((self.size,) + values.shape[1:], dtype=values.dtype)
            out[self.targets] = sums
            return out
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
        if _kernel is not None and hasattr(_kernel, "analyze"):
            self._init_kernel(rows, columns, size)
            return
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

        # Elimination program: for pivot k, scale L column, then rank-1 update. Index arrays for
        # all pivots are built as flat Python lists and split into per-pivot views at the end.
        pivots, l_flat, l_bounds, t_flat, sl_flat, su_flat, t_bounds = [], [], [0], [], [], [], [0]
        for k in range(size):
            lower = col_sets[k]
            if not lower:
                continue
            lower = sorted(lower)
            upper = sorted(row_sets[k])
            l_slots = [slot[(i, k)] for i in lower]
            pivots.append(k)
            l_flat += l_slots
            l_bounds.append(len(l_flat))
            if upper:
                u_slots = [slot[(k, j)] for j in upper]
                for i, li in zip(lower, l_slots):
                    t_flat += [slot[(i, j)] for j in upper]
                    sl_flat += [li] * len(upper)
                    su_flat += u_slots
            t_bounds.append(len(t_flat))
        l_all = np.array(l_flat, dtype=np.int64)
        t_all = np.array(t_flat, dtype=np.int64)
        sl_all = np.array(sl_flat, dtype=np.int64)
        su_all = np.array(su_flat, dtype=np.int64)
        pivots_arr = np.array(pivots, dtype=np.int64)
        self.kernel_program = (pivots_arr, np.array(l_bounds, dtype=np.int64), l_all,
                               np.array(t_bounds, dtype=np.int64), t_all, sl_all, su_all)
        l_pivot = np.repeat(pivots_arr, np.diff(l_bounds))  # pivot of every L entry
        t_pivot = np.repeat(pivots_arr, np.diff(t_bounds))  # pivot of every update term

        # The batched NumPy program and level schedules are only needed without the C kernel;
        # they are built on first use (see _numpy_program / _numpy_schedules).
        self._numpy_inputs = (slot, t_all, t_pivot, l_all, l_pivot, sl_all, su_all, pivots,
                              l_bounds, t_bounds, t_flat)
        self._program = None
        self._sched = None

        # Triangular structures (permuted indices): L strictly lower (unit diag), U strictly upper.
        l_entries = [(i, k) for k in range(size) for i in col_sets[k]]
        u_entries = [(k, j) for k in range(size) for j in row_sets[k]]
        self.l_rows = np.array([e[0] for e in l_entries], dtype=np.int64)
        self.l_cols = np.array([e[1] for e in l_entries], dtype=np.int64)
        self.l_slots = np.array([slot[e] for e in l_entries], dtype=np.int64)
        self.u_rows = np.array([e[0] for e in u_entries], dtype=np.int64)
        self.u_cols = np.array([e[1] for e in u_entries], dtype=np.int64)
        self.u_slots = np.array([slot[e] for e in u_entries], dtype=np.int64)
        # Row-compressed dependencies for the C kernel: (order, ptr, cols, slots, diag).
        self.kernel_sched = {
            "L": _csr(self.l_rows, self.l_cols, self.l_slots, size, ascending=True, diag=False),
            "U": _csr(self.u_rows, self.u_cols, self.u_slots, size, ascending=False, diag=True),
            "Lt": _csr(self.l_cols, self.l_rows, self.l_slots, size, ascending=False, diag=False),
            "Ut": _csr(self.u_cols, self.u_rows, self.u_slots, size, ascending=True, diag=True),
        }

    def _init_kernel(self, rows, columns, size):
        """Symbolic analysis in C (same ordering rule, fill, slot layout and program as below)."""
        raw = _kernel.analyze(np.ascontiguousarray(rows, dtype=np.int64),
                              np.ascontiguousarray(columns, dtype=np.int64), size)
        arrays = [np.frombuffer(b, dtype=np.int64) for b in raw[:-1]]
        (self.new, self.input_slots, pivots, l_ptr, l_idx, t_ptr, t_idx, t_l, t_u,
         self.l_rows, self.l_cols, self.u_rows, self.u_cols) = arrays
        self.slots = int(raw[-1])
        self.old = np.argsort(self.new)
        self.kernel_program = (pivots, l_ptr, l_idx, t_ptr, t_idx, t_l, t_u)
        n_l = self.l_rows.size
        self.l_slots = np.arange(size, size + n_l, dtype=np.int64)
        self.u_slots = np.arange(size + n_l, size + n_l + self.u_rows.size, dtype=np.int64)
        self.kernel_sched = {
            "L": _csr(self.l_rows, self.l_cols, self.l_slots, size, ascending=True, diag=False),
            "U": _csr(self.u_rows, self.u_cols, self.u_slots, size, ascending=False, diag=True),
            "Lt": _csr(self.l_cols, self.l_rows, self.l_slots, size, ascending=False, diag=False),
            "Ut": _csr(self.u_cols, self.u_rows, self.u_slots, size, ascending=True, diag=True),
        }
        self._numpy_inputs = None  # the kernel is used for factor and solve
        self._program = None
        self._sched = None

    def _numpy_program(self):
        if self._program is not None:
            return self._program
        size = self.size
        (slot, t_all, t_pivot, l_all, l_pivot, sl_all, su_all, pivots,
         l_bounds, t_bounds, t_flat) = self._numpy_inputs
        # Level schedule for the elimination: pivot k must wait for every pivot that updates an
        # entry of row k or column k (min(i, j) == k). Pivots on one level are independent: they
        # scale disjoint L columns and only read rows/columns that are already final.
        slot_row = np.empty(self.slots, dtype=np.int64)
        slot_col = np.empty(self.slots, dtype=np.int64)
        slot_row[:size] = slot_col[:size] = np.arange(size)
        for (i, j), n in slot.items():
            slot_row[n], slot_col[n] = i, j
        owner = np.minimum(slot_row, slot_col)  # pivot whose row/column holds each slot
        level = [0] * size
        t_owner = owner[t_all].tolist()
        for k_src, k_dst in sorted(set(zip(t_pivot.tolist(), t_owner))):
            if level[k_dst] < level[k_src] + 1:
                level[k_dst] = level[k_src] + 1
        level = np.array(level, dtype=np.int64)
        # Within a level, greedily pack pivots whose update targets do not overlap, so each
        # batch is a plain gather / multiply / scatter with unique targets (no accumulation).
        l_ranges = {k: (l_bounds[n], l_bounds[n + 1]) for n, k in enumerate(pivots)}
        t_ranges = {k: (t_bounds[n], t_bounds[n + 1]) for n, k in enumerate(pivots)}
        by_level = {}
        for k in pivots:
            by_level.setdefault(int(level[k]), []).append(k)
        program = []
        for lv in sorted(by_level):
            batches = []  # [pivots, used target set]
            for k in by_level[lv]:
                a, b = t_ranges[k]
                targets = set(t_flat[a:b])
                for batch in batches:
                    if batch[1].isdisjoint(targets):
                        batch[0].append(k)
                        batch[1] |= targets
                        break
                else:
                    batches.append([[k], set(targets)])
            for members, _ in batches:
                l_index = np.concatenate([np.arange(*l_ranges[k]) for k in members])
                t_index = np.concatenate([np.arange(*t_ranges[k]) for k in members])
                diag = np.concatenate([np.full(l_ranges[k][1] - l_ranges[k][0], k) for k in members])
                update = (t_all[t_index], sl_all[t_index], su_all[t_index]) if t_index.size else (None, None, None)
                program.append((l_all[l_index], diag, *update))
        self.program = program
        self.program_steps = len(program)
        self._program = program
        return program

    def _numpy_schedules(self):
        if self._sched is None:
            size = self.size
            self._sched = {
                "L": _schedule(self.l_rows, self.l_cols, self.l_slots, size, ascending=True),
                "U": _schedule(self.u_rows, self.u_cols, self.u_slots, size, ascending=False),
                "Lt": _schedule(self.l_cols, self.l_rows, self.l_slots, size, ascending=False),
                "Ut": _schedule(self.u_cols, self.u_rows, self.u_slots, size, ascending=True),
            }
        return self._sched

    def factor(self, values):
        """values: (F, nnz) in the input (rows, columns) order. Returns packed factors (slots, F).

        Storage is slot-major, so every gather below reads contiguous rows of F numbers.
        """
        data = np.zeros((self.slots, values.shape[0]), dtype=np.complex128)
        data[self.input_slots] = values.T
        if _kernel is not None:
            _kernel.factor(data, values.shape[0], *self.kernel_program)
            return data
        for l_slots, diag, target, source_l, source_u in self._numpy_program():
            data[l_slots] /= data[diag]
            if target is not None:
                data[target] -= data[source_l] * data[source_u]
        return data

    def factor_buffer(self, data):
        """Factor in place a buffer whose first `slots` rows already hold the matrix values (C kernel)."""
        _kernel.factor(data, data.shape[1], *self.kernel_program)
        return data

    def factor_entries(self, values_ef):
        """Like `factor`, for values already stored entry-major: (nnz, F)."""
        data = np.zeros((self.slots, values_ef.shape[1]), dtype=np.complex128)
        data[self.input_slots] = values_ef
        if _kernel is not None:
            _kernel.factor(data, values_ef.shape[1], *self.kernel_program)
            return data
        return self.factor(values_ef.T)

    def solve_nf(self, data, rhs_nf, trans="N"):
        """Solve op(A) x = rhs for rhs stored node-major (N, F); returns (N, F)."""
        if _kernel is not None:
            b = np.ascontiguousarray(rhs_nf[self.old], dtype=np.complex128)
            return _kernel_solve_2d(self, data, b, trans)[self.new]
        return self.solve(data, rhs_nf.T, trans).T

    def solve_nf_many(self, data, sides, trans="N"):
        """
        Solve op(A) x = b for several right-hand sides b (each (N, F), node-major) with one pass
        over the factors. Returns the solutions in the same order.
        """
        multi = getattr(_kernel, "trisolve_multi", None) if _kernel is not None else None
        if multi is None or len(sides) == 1:
            return [self.solve_nf(data, b, trans) for b in sides]
        F, K = sides[0].shape[1], len(sides)
        b = np.empty((self.size, K * F), dtype=np.complex128)
        for k, side in enumerate(sides):
            b[:, k * F:(k + 1) * F] = side[self.old]
        conj = trans == "H"
        for name in (("L", "U") if trans == "N" else ("Ut", "Lt")):
            order, ptr, cols, slots, diag = self.kernel_sched[name]
            multi(b, F, K, data, order, ptr, cols, slots, diag, conj)
        return [np.ascontiguousarray(b[self.new, k * F:(k + 1) * F]) for k in range(K)]

    def _solve_kernel(self, data, rhs, trans):
        if rhs.ndim == 2:
            b = np.ascontiguousarray(rhs.T[self.old], dtype=np.complex128)  # (N, F)
            return _kernel_solve_2d(self, data, b, trans)[self.new].T
        out = np.empty(rhs.shape, dtype=np.complex128)
        for d in range(rhs.shape[2]):
            b = np.ascontiguousarray(rhs[:, :, d].T[self.old], dtype=np.complex128)
            out[:, :, d] = _kernel_solve_2d(self, data, b, trans)[self.new].T
        return out

    def solve(self, data, rhs, trans="N"):
        """Solve op(A) x = rhs for every frequency. rhs: (F, N) or (F, N, D) in original order."""
        if _kernel is not None:
            return self._solve_kernel(data, rhs, trans)
        b = np.moveaxis(rhs, 0, 1)[self.old]  # (N, F[, D]) in pivot order
        diag = data[:self.size]
        if trans == "N":
            y = _triangular(data, b, self._numpy_schedules()["L"], None)
            x = _triangular(data, y, self._numpy_schedules()["U"], diag)
        else:
            if trans == "H":
                data = np.conj(data)
                diag = data[:self.size]
            # (LU)^T = U^T L^T: lower solve with U^T, then upper solve with L^T.
            y = _triangular(data, b, self._numpy_schedules()["Ut"], diag)
            x = _triangular(data, y, self._numpy_schedules()["Lt"], None)
        return np.moveaxis(x[self.new], 0, 1)


def _csr(rows, cols, slots, size, ascending, diag):
    """Dependencies grouped by row, plus the row processing order, for the C kernel."""
    order = np.argsort(rows, kind="stable")
    ptr = np.zeros(size + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=size), out=ptr[1:])
    sequence = np.arange(size, dtype=np.int64) if ascending else np.arange(size - 1, -1, -1, dtype=np.int64)
    return (sequence, ptr, np.ascontiguousarray(cols[order], dtype=np.int64),
            np.ascontiguousarray(slots[order], dtype=np.int64), diag)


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


def _kernel_solve_2d(lu, data, b, trans):
    """b: (N, F) contiguous in pivot order; solved in place."""
    conj = trans == "H"
    steps = ("L", "U") if trans == "N" else ("Ut", "Lt")
    for name in steps:
        order, ptr, cols, slots, diag = lu.kernel_sched[name]
        _kernel.trisolve(b, b.shape[1], data, order, ptr, cols, slots, diag, conj)
    return b


def _schedule(rows, cols, slots, size, ascending):
    """Group rows into levels: a row's level is 1 + max level of the rows it depends on."""
    order = np.argsort(rows, kind="stable")
    rows, cols, slots = rows[order], cols[order], slots[order]
    pointers = np.zeros(size + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=size), out=pointers[1:])
    col_list, ptr = cols.tolist(), pointers.tolist()
    level = [0] * size
    for r in (range(size) if ascending else range(size - 1, -1, -1)):
        a, b = ptr[r], ptr[r + 1]
        if b > a:
            level[r] = 1 + max(level[c] for c in col_list[a:b])
    level = np.array(level, dtype=np.int64)
    members_order = np.argsort(level, kind="stable")  # rows grouped by level
    counts = np.bincount(level)
    position = np.empty(size, dtype=np.int64)  # index of each row within its level
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    position[members_order] = np.arange(size) - np.repeat(starts, counts)
    entry_level = level[rows]
    entry_order = np.lexsort((position[rows], entry_level))
    entry_counts = np.bincount(entry_level, minlength=counts.size)
    entry_starts = np.concatenate(([0], np.cumsum(entry_counts)))
    dep_rows, dep_cols, dep_slots = position[rows][entry_order], cols[entry_order], slots[entry_order]
    plan = []
    for lv in range(counts.size):
        members = members_order[starts[lv]:starts[lv] + counts[lv]]
        a, b = entry_starts[lv], entry_starts[lv + 1]
        plan.append((members, SegmentSum(dep_rows[a:b], members.size), dep_cols[a:b], dep_slots[a:b]))
    return plan


def _triangular(data, b, schedule, diag):
    """Level-scheduled triangular solve on (N, F[, D]) arrays, vectorised over F (and D)."""
    x = np.array(b, dtype=np.complex128)
    extra = x.ndim == 3
    for members, segments, dep_cols, dep_slots in schedule:
        if dep_cols.size:
            coeff = data[dep_slots]
            terms = coeff[..., None] * x[dep_cols] if extra else coeff * x[dep_cols]
            x[members] -= segments(terms, axis=0)
        if diag is not None:
            d = diag[members]
            x[members] /= d[..., None] if extra else d
    return x
