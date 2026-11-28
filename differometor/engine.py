"""
Host (NumPy/SciPy) engine for one complete Differometor evaluation and its exact reverse pass.

`simulate` hands the whole carrier / signal / noise calculation to this module through a single
JAX callback, so XLA has almost nothing to trace or compile. The reverse pass is written by hand
(adjoint method) and reuses the sparse LU factors of the same forward evaluation: every signal
matrix is factorised once per evaluation, never again in the backward pass.

Cotangent convention (JAX's): a cotangent `ct` of a complex quantity `z` pairs as Re(sum(ct * dz)).
Parameters are real, so a parameter's gradient is the real part of its cotangent.

Nothing is cached between evaluations: the forward pass stores its factors under a token that the
matching backward pass consumes and frees.
"""
from itertools import count

import numpy as np

from differometor import _np

from differometor.components import UNIT_VACUUM, H_PLANCK, F0
from differometor import host_components as _host

_NOISE_SCALE = 2 * UNIT_VACUUM * H_PLANCK * F0 * 0.25
_MAX_PENDING = 8  # forward passes whose backward pass never runs (e.g. loss-only validation)

FAST_PATH = True  # set False to force the general (frequency-major) implementation
GATHER = True  # set False to build every signal entry before picking the matrix slots
_tokens = count(1)
_pending = {}


class Plan:
    """Host copies of the built arrays, converted once per build."""

    def __init__(self, arrays):
        a = {key: value for key, value in arrays.items() if key != "optimized_parameters"}
        h = lambda x: np.asarray(x)
        ht = lambda xs: tuple(np.asarray(x) for x in xs)
        self.opt_parameter_indices = h(a["optimized_parameter_indices"])
        self.opt_value_indices = h(a["optimized_value_indices"])
        self.carrier_changing_indices = h(a["carrier_changing_parameter_indices"])
        self.carrier_changing_values = h(a["carrier_changing_values"])
        self.signal_changing_indices = h(a["signal_changing_parameter_indices"])
        self.signal_changing_values = h(a["signal_changing_values"])
        self.parameters = h(a["parameters"]).astype(np.complex128)
        self.carrier_matrix = h(a["carrier_matrix"]).astype(np.complex128)
        (self.signal_base, self.signal_conjugate, self.system_slots, self.system_rows,
         self.system_columns, self.rhs_slots, self.rhs_rows) = ht(a["signal_matrix"])
        self.noise_base, self.noise_rows, self.noise_columns = ht(a["noise_matrix"])
        self.selection = h(a["noise_selection_vectors"]).astype(np.complex128)
        self.qhd_parameter_indices = h(a["qhd_parameter_indices"])
        self.qhd_placing = h(a["qhd_placing_indices"]).reshape(-1, 3)
        self.linked_indices = h(a["linked_indices"])
        self.linking_function_indices = h(a["linking_function_indices"])
        self.indices_to_link = h(a["indices_to_link"])
        self.carrier_groups = ht(a["carrier_function_input_indices"])
        self.carrier_outputs = ht(a["carrier_output_indices"])
        self.carrier_matrix_indices = ht(a["carrier_matrix_indices"])
        self.signal_groups = ht(a["signal_function_input_indices"])
        self.signal_outputs = ht(a["signal_output_indices"])
        self.signal_matrix_indices = h(a["signal_matrix_indices"])
        self.signal_carrier_indices = h(a["signal_carrier_indices"]).reshape(-1)
        self.signal_carrier_placing = h(a["signal_carrier_placing_indices"]).reshape(-1)
        self.noise_groups = ht(a["noise_function_input_indices"])
        self.noise_outputs = ht(a["noise_output_indices"])
        self.noise_matrix_indices = h(a["noise_system_matrix_indices"])
        self.size = self.selection.shape[-1]
        self.carrier_size = self.carrier_matrix.shape[0]
        self.frequency_count = self.signal_changing_values.shape[1]
        from differometor.static_lu import SegmentSum
        self.sum_by_row = SegmentSum(self.system_rows, self.size)
        self.sum_by_column = SegmentSum(self.system_columns, self.size)
        self.noise_sum_rows = SegmentSum(self.noise_rows, self.size)
        self.noise_sum_columns = SegmentSum(self.noise_columns, self.size)
        # Parameter columns whose gradient is ever read: optimized values, plus linked outputs
        # whose input is needed (the builder's identity placeholder links 0 -> 0).
        needed = set(self.opt_parameter_indices.tolist())
        changed = True
        while changed:
            changed = False
            for source, target in zip(self.linked_indices.tolist(), self.indices_to_link.tolist()):
                if source in needed and target not in needed and target != source:
                    needed.add(target)
                    changed = True
        self.needed_columns = np.array(sorted(needed), dtype=np.int64)
        self.carrier_rows = self.carrier_changing_values.shape[1]
        detectors = self.selection.shape[0]
        self.noise_shape = (detectors, self.frequency_count)
        self.output_noise_shape = tuple(d for d in self.noise_shape if d != 1)
        from differometor.static_lu import StaticLU
        self.static_lu = StaticLU(self.system_rows, self.system_columns, self.size)
        # Sparse carrier LU (C kernel only): pattern of the square part plus the unit diagonal.
        from differometor import static_lu as _slu
        self.carrier_lu = None
        if _slu._kernel is not None:
            n_c = self.carrier_size
            pattern = self.carrier_matrix[:, :n_c] != 0
            rows_c, cols_c = self.carrier_matrix_indices
            cols_c = np.asarray(cols_c) % (n_c + 1)  # -1 addresses the right-hand side column
            square = cols_c < n_c
            pattern[rows_c[square], cols_c[square]] = True
            pattern[np.arange(n_c), np.arange(n_c)] = True
            self.carrier_rows_lu, self.carrier_cols_lu = np.nonzero(pattern)
            self.carrier_lu = StaticLU(self.carrier_rows_lu, self.carrier_cols_lu, n_c)
            self.carrier_square = square
        self.pair_products = getattr(_slu._kernel, "pair_products", None)
        # Entry-major fast path: one detector and one carrier row (the common case).
        self.fast_path = detectors == 1 and self.carrier_rows == 1 and FAST_PATH
        self.conjugate_entries = np.flatnonzero(self.signal_conjugate)
        self.gather = None
        if self.fast_path and GATHER:
            try:
                self.gather = _SignalGather(self)
            except ValueError:  # an entry feeds several slots: keep the entry-wise route
                self.gather = None


def _slot_kernel(name="slot_reverse"):
    """A slot function of the C kernel, or None (older build or no C compiler)."""
    from differometor import static_lu
    return getattr(static_lu._kernel, name, None) if static_lu._kernel is not None else None


class _SignalGather:
    """
    Direct map from component outputs to the matrix slots and right-hand side (fast path).

    The general path builds every signal entry (base values, component outputs, carrier
    scaling, conjugation) and then picks the entries the solver reads. When each entry feeds
    at most one slot, the same values come from one gather per target slot:
    value_t = conj?(scale_t * source_t), with source_t a component output or a base value and
    scale_t = -carrier[pick] for carrier-scaled entries. The reverse pass mirrors it.
    """

    def __init__(self, plan):
        entries = np.concatenate((plan.system_slots, plan.rhs_slots)).astype(np.int64)
        size = plan.signal_base.size
        outputs = plan.signal_matrix_indices.reshape(-1).astype(np.int64)
        placing = plan.signal_carrier_placing.astype(np.int64)
        for array in (entries, outputs, placing):
            if np.bincount(array, minlength=size).max(initial=0) > 1:
                raise ValueError("signal entries are not unique")
        output_of = np.full(size, -1, dtype=np.int64)
        output_of[outputs] = np.arange(outputs.size)
        place_of = np.full(size, -1, dtype=np.int64)
        place_of[placing] = np.arange(placing.size)
        source = output_of[entries]
        self.count = entries.size
        self.nnz = plan.system_slots.size
        self.from_output = np.flatnonzero(source >= 0)
        self.output_index = source[self.from_output]
        self.from_base = np.flatnonzero(source < 0)
        self.base = plan.signal_base[entries[self.from_base]][:, None]
        self.base_values = np.ascontiguousarray(self.base[:, 0], dtype=np.complex128)
        self.identity_rows = np.arange(self.count, dtype=np.int64)
        # Rows of a factor-storage buffer: matrix slots go straight to the LU's input slots, the
        # right-hand-side targets to extra rows after the LU storage (see forward_into).
        lu = plan.static_lu
        self.factor_rows = np.concatenate((np.asarray(lu.input_slots, dtype=np.int64),
                                           lu.slots + np.arange(self.count - self.nnz, dtype=np.int64)))
        self.factor_slots = lu.slots
        self.system_rows = np.asarray(plan.system_rows, dtype=np.int64)
        self.system_columns = np.asarray(plan.system_columns, dtype=np.int64)
        self._needed = None
        self.from_output = self.from_output.astype(np.int64)
        self.output_index = np.ascontiguousarray(self.output_index, dtype=np.int64)
        self.from_base = self.from_base.astype(np.int64)
        placed = place_of[entries]
        self.scaled = np.flatnonzero(placed >= 0)
        self.picks = plan.signal_carrier_indices[placed[self.scaled]]
        self.conjugate = np.flatnonzero(plan.signal_conjugate[entries]).astype(np.int64)
        self.scaled = self.scaled.astype(np.int64)
        self.picks = np.asarray(self.picks, dtype=np.int64)
        self.output_count = outputs.size
        # Row of the slot cotangents that holds each output's cotangent (count = an all-zero row).
        self.output_row = np.full(outputs.size, self.count, dtype=np.int64)
        self.output_row[self.output_index] = self.from_output

    def forward(self, coefficients, carrier):
        """Slot values (count, F) and the unscaled sources of the carrier-scaled slots."""
        frequency_count = coefficients.shape[1]
        values = np.empty((self.count, frequency_count), dtype=np.complex128)
        kernel = _slot_kernel("slot_forward")
        if kernel is not None and coefficients.flags.c_contiguous:
            sources = np.empty((self.scaled.size, frequency_count), dtype=np.complex128)
            kernel(values, frequency_count, self.from_output, self.output_index, coefficients,
                   self.from_base, self.base_values, self.scaled, self.picks,
                   np.ascontiguousarray(carrier, dtype=np.complex128), sources, self.conjugate,
                   self.identity_rows)
            return values, sources
        values[self.from_output] = coefficients[self.output_index]  # coefficients: (outputs, F)
        values[self.from_base] = self.base
        sources = values[self.scaled]
        values[self.scaled] = sources * (-carrier[self.picks])[:, None]
        values[self.conjugate] = np.conj(values[self.conjugate])
        return values, sources

    def needed_system_slots(self, tape):
        """
        Matrix slots (< nnz) whose cotangent the gradient reads: outputs on the derivative tape and
        the carrier-scaled slots. Returns (slots, rows, columns), cached (the tape layout is fixed).
        """
        if getattr(self, "_needed", None) is None:
            rows = [self.output_row[columns] for _, columns, _, _ in tape] + [self.scaled]
            needed = _np.unique(np.concatenate(rows)) if rows else np.zeros(0, dtype=np.int64)
            needed = needed[needed < self.nnz].astype(np.int64)
            self._needed = (needed, np.ascontiguousarray(self.system_rows[needed], dtype=np.int64),
                            np.ascontiguousarray(self.system_columns[needed], dtype=np.int64))
        return self._needed

    def forward_into(self, coefficients, carrier):
        """
        Write the matrix slot values straight into a zeroed LU storage buffer (slots + RHS rows, F),
        so no separate (nnz, F) array is built and copied. Returns (buffer, sources), or None
        without the C kernel.
        """
        kernel = _slot_kernel("slot_forward")
        if kernel is None or not coefficients.flags.c_contiguous:
            return None
        frequency_count = coefficients.shape[1]
        buffer = np.zeros((self.factor_slots + self.count - self.nnz, frequency_count), dtype=np.complex128)
        sources = np.empty((self.scaled.size, frequency_count), dtype=np.complex128)
        kernel(buffer, frequency_count, self.from_output, self.output_index, coefficients,
               self.from_base, self.base_values, self.scaled, self.picks,
               np.ascontiguousarray(carrier, dtype=np.complex128), sources, self.conjugate, self.factor_rows)
        return buffer, sources

    def backward(self, values_bar, sources, carrier, carrier_bar):
        """
        Turn slot cotangents (count + 1, F; the last row zero) in place into output cotangents
        stored by row: output k's cotangent is row `output_row[k]`. Adds the carrier part to
        carrier_bar. No (outputs, F) array is built; the tape reads the rows directly.
        """
        kernel = _slot_kernel()
        if kernel is not None and values_bar.flags.c_contiguous and carrier_bar.flags.c_contiguous:
            kernel(values_bar, values_bar.shape[1], self.conjugate, self.scaled, self.picks,
                   np.ascontiguousarray(sources), np.ascontiguousarray(carrier, dtype=np.complex128), carrier_bar)
            return values_bar
        values_bar[self.conjugate] = np.conj(values_bar[self.conjugate])
        scaled_bar = values_bar[self.scaled]
        np.add.at(carrier_bar, self.picks, -np.sum(scaled_bar * sources, axis=1))
        values_bar[self.scaled] = scaled_bar * (-carrier[self.picks])[:, None]
        return values_bar


def _expand(rows, indices, values):
    """`simulate.expand_parameters`: tile `rows` and overwrite the changing columns per row."""
    count_ = values.shape[1]
    expanded = np.tile(rows, (count_, 1))
    expanded[np.arange(count_)[:, None], indices[None, :]] = values.T
    return expanded


def _linking(plan):
    from differometor.build import LINKING_FUNCTIONS
    return [_host_function(LINKING_FUNCTIONS[int(i)]) for i in plan.linking_function_indices]


def _host_function(function):
    """Use NumPy's ufunc for a `jax.numpy` ufunc (e.g. jnp.sqrt) when evaluating on the host."""
    module = getattr(function, "__module__", "") or ""
    name = getattr(function, "__name__", "")
    if module.startswith("jax") and isinstance(getattr(np, name, None), np.ufunc):
        return getattr(np, name)
    return function


def forward(plan, optimized, keep=True):
    """Run one evaluation. Returns (carrier.T, signal.T, noise, token)."""
    if plan.fast_path:
        return _forward_fast(plan, optimized, keep)
    return _forward_general(plan, optimized, keep)


def _forward_general(plan, optimized, keep=True):
    """Any number of detectors and carrier sweep rows (frequency-major arrays)."""
    optimized = np.asarray(optimized, dtype=np.float64).reshape(-1)
    p = plan.parameters.copy()
    p[0, plan.opt_parameter_indices] = optimized[plan.opt_value_indices]
    pre_link = p[0, plan.linked_indices].copy()
    functions = _linking(plan)
    p[0, plan.indices_to_link] = [complex(f(x)) for f, x in zip(functions, pre_link)]
    phases = np.exp(1j * np.radians(np.real(p[0, plan.qhd_parameter_indices])))

    # Carrier: dense, solved once per carrier sweep row.
    pc = _expand(p, plan.carrier_changing_indices, plan.carrier_changing_values)
    if keep:
        carrier_coefficients, carrier_tape = _host.evaluate_with_tape(
            np.real(pc), plan.carrier_groups, plan.carrier_outputs, needed_columns=plan.needed_columns)
    else:
        carrier_coefficients = _host._evaluate(np.real(pc), plan.carrier_groups, plan.carrier_outputs)
    augmented = np.repeat(plan.carrier_matrix[None], pc.shape[0], axis=0)
    rows, cols = plan.carrier_matrix_indices
    augmented[:, rows, cols] = carrier_coefficients
    carrier_matrices = augmented[:, :, :-1]
    carrier = np.linalg.solve(carrier_matrices, augmented[:, :, -1:])[..., 0]

    # Signal matrix values for every frequency.
    ps = _expand(pc, plan.signal_changing_indices, plan.signal_changing_values)
    real_ps = np.real(ps)
    if keep:
        signal_coefficients, signal_tape = _host.evaluate_with_tape(
            real_ps, plan.signal_groups, plan.signal_outputs,
            varying_columns=plan.signal_changing_indices, needed_columns=plan.needed_columns)
    else:
        signal_coefficients = _host._evaluate(real_ps, plan.signal_groups, plan.signal_outputs,
                                              varying_columns=plan.signal_changing_indices)
    values0 = np.repeat(plan.signal_base[None], ps.shape[0], axis=0)
    values0[:, plan.signal_matrix_indices] = signal_coefficients
    values = values0.copy()
    values[:, plan.signal_carrier_placing] = (
        -values0[:, plan.signal_carrier_placing] * carrier[:, plan.signal_carrier_indices])
    values = np.where(plan.signal_conjugate, np.conj(values), values)
    system_values = values[:, plan.system_slots]
    frequency_count = values.shape[0]
    rhs = np.zeros((frequency_count, plan.size), dtype=np.complex128)
    rhs[:, plan.rhs_rows] = values[:, plan.rhs_slots]

    # Detector selection vectors (with homodyne phases) weighted by the carrier.
    selection = plan.selection.copy()
    if plan.qhd_placing.size:
        d, r, c = plan.qhd_placing.T
        selection[d, r, c] *= phases
    n = plan.carrier_size
    sel = np.broadcast_to(selection, (selection.shape[0], carrier.shape[0], plan.size))
    carrier_selection = np.concatenate(
        (sel[..., :n] * carrier, np.conj(sel[..., n:2 * n] * carrier), sel[..., 2 * n:]), axis=-1)
    carrier_selection = np.broadcast_to(
        carrier_selection, (carrier_selection.shape[0], frequency_count, plan.size))
    adjoint_rhs = np.moveaxis(carrier_selection, 0, -1)  # (F, N, D)
    single = adjoint_rhs.shape[-1] == 1

    # One static-pattern LU for all frequencies serves A x = b and A^H W = C (and the reverse pass).
    lu = _static_lu(plan, system_values)
    factors = lu.factor(system_values)
    solution = _refine(plan, lu, factors, system_values, rhs, lu.solve(factors, rhs, "N"), "N")
    if single:  # one detector: solve the 2-D system and restore the detector axis
        weights = _refine(plan, lu, factors, system_values, adjoint_rhs[..., 0],
                          lu.solve(factors, adjoint_rhs[..., 0], "H"), "H")[..., None]
    else:
        weights = _refine(plan, lu, factors, system_values, adjoint_rhs,
                          lu.solve(factors, adjoint_rhs, "H"), "H")

    # Quantum noise from the detector weights (A^H w = c  =>  c^H A^-1 Q w = w^H Q w).
    if keep:
        noise_coefficients, noise_tape = _host.evaluate_with_tape(
            real_ps, plan.noise_groups, plan.noise_outputs,
            varying_columns=plan.signal_changing_indices, needed_columns=plan.needed_columns)
    else:
        noise_coefficients = _host._evaluate(real_ps, plan.noise_groups, plan.noise_outputs,
                                             varying_columns=plan.signal_changing_indices)
    noise_values = np.repeat(plan.noise_base[None], frequency_count, axis=0)
    noise_values[:, plan.noise_matrix_indices] = noise_coefficients
    w = np.moveaxis(weights, -1, 0)  # (D, F, N)
    qw = _noise_product(noise_values, plan.noise_sum_rows, plan.noise_columns, w, plan.size)
    power = np.sum(np.real(np.conj(w) * qw), axis=2)
    noise = np.sqrt(power * _NOISE_SCALE)

    token = next(_tokens)
    if not keep:
        return carrier.T, solution.T, np.squeeze(noise), 0
    _pending[token] = dict(
        p=p, pre_link=pre_link, phases=phases, pc=pc, ps=ps, carrier_matrices=carrier_matrices,
        carrier=carrier, values0=values0, selection=selection, solution=solution, weights=weights,
        factors=factors, system_values=system_values, adjoint_rhs=adjoint_rhs,
        carrier_tape=carrier_tape, signal_tape=signal_tape, noise_tape=noise_tape, noise_values=noise_values, qw=qw, noise=noise, noise_shape=noise.shape, opt_count=optimized.size)
    while len(_pending) > _MAX_PENDING:
        _pending.pop(next(iter(_pending)))
    return carrier.T, solution.T, np.squeeze(noise), token


def _noise_product(noise_values, rows, columns, w, size):
    """Q_f w_{d,f} for every detector d and frequency f; noise_values (F, nnz), w (D, F, N)."""
    return rows(noise_values[None] * w[:, :, columns], axis=2)


REFINE = False  # one refinement step changes nothing measurable here (checked); kept as a switch


def _static_lu(plan, system_values):
    return plan.static_lu


def _matvec(plan, values, x, trans):
    """op(A_f) x_f for every frequency; values (F, nnz), x (F, N) or (F, N, D)."""
    c = plan.system_columns if trans == "N" else plan.system_rows
    if trans == "H":
        values = np.conj(values)
    terms = values[..., None] * x[:, c] if x.ndim == 3 else values * x[:, c]
    return (plan.sum_by_row if trans == "N" else plan.sum_by_column)(terms, axis=1)


def _refine(plan, lu, factors, values, rhs, solution, trans):
    """One step of iterative refinement with the exact sparse operator."""
    if not REFINE:
        return solution
    return solution + lu.solve(factors, rhs - _matvec(plan, values, solution, trans), trans)


def backward(plan, token, carrier_bar_t, signal_bar_t, noise_bar, optimized=None):
    """Reverse pass for the evaluation stored under `token`. Returns the gradient (OPV,)."""
    s = _pending.pop(int(token), None)
    if s is None:
        # The forward state is gone (e.g. the callback was re-executed): recompute it.
        if optimized is None:
            raise KeyError("forward state for this backward pass is not available")
        s = _pending.pop(forward(plan, optimized, keep=True)[3])
    if s.get("fast"):
        return _backward_fast(plan, s, carrier_bar_t, signal_bar_t, noise_bar)
    return _backward_general(plan, s, carrier_bar_t, signal_bar_t, noise_bar)


def _backward_general(plan, s, carrier_bar_t, signal_bar_t, noise_bar):
    carrier, solution, weights, noise = s["carrier"], s["solution"], s["weights"], s["noise"]
    frequency_count = solution.shape[0]
    n = plan.carrier_size

    # Noise: noise = sqrt(K * T), T = Re(w^H Q w).
    noise_bar = np.asarray(noise_bar, dtype=np.float64).reshape(s["noise_shape"])
    with np.errstate(divide="ignore", invalid="ignore"):
        power_bar = np.where(noise > 0, noise_bar * _NOISE_SCALE / (2 * noise), 0.0)  # (D, F)
    w = np.moveaxis(weights, -1, 0)
    noise_values_bar = np.sum(power_bar[..., None] * np.conj(w[:, :, plan.noise_rows])
                              * w[:, :, plan.noise_columns], axis=0)  # (F, nnz)
    qt_conj_w = plan.noise_sum_columns(s["noise_values"][None] * np.conj(w[:, :, plan.noise_rows]), axis=2)
    w_bar = power_bar[..., None] * (np.conj(s["qw"]) + qt_conj_w)  # (D, F, N)
    weights_bar = np.moveaxis(w_bar, 0, -1)  # (F, N, D)

    # Signal solves, reusing the forward factors.
    solution_bar = np.asarray(signal_bar_t).T
    r, c = plan.system_rows, plan.system_columns
    lu, factors, system_values = plan.static_lu, s["factors"], s["system_values"]
    lam = _adjoint_from_weights(solution_bar, s["adjoint_rhs"], weights)
    if lam is None:
        lam = _refine(plan, lu, factors, system_values, solution_bar,
                      lu.solve(factors, solution_bar, "T"), "T")
    if weights.shape[-1] == 1:
        q = _refine(plan, lu, factors, system_values, np.conj(weights_bar[..., 0]),
                    lu.solve(factors, np.conj(weights_bar[..., 0]), "N"), "N")
        system_bar = -lam[:, r] * solution[:, c] - np.conj(weights[:, r, 0]) * q[:, c]
        q = q[..., None]
    else:
        q = _refine(plan, lu, factors, system_values, np.conj(weights_bar),
                    lu.solve(factors, np.conj(weights_bar), "N"), "N")
        system_bar = -lam[:, r] * solution[:, c] - np.sum(np.conj(weights[:, r]) * q[:, c], axis=-1)
    rhs_bar = lam
    adjoint_rhs_bar = np.conj(q)
    s["factors"] = None

    values_bar = np.zeros((frequency_count, plan.signal_base.size), dtype=np.complex128)
    values_bar[:, plan.system_slots] += system_bar
    values_bar[:, plan.rhs_slots] += rhs_bar[:, plan.rhs_rows]
    values_bar = np.where(plan.signal_conjugate, np.conj(values_bar), values_bar)

    carrier_bar = np.array(carrier_bar_t, dtype=np.complex128).T.copy()  # (CV, CN)
    placing, picks = plan.signal_carrier_placing, plan.signal_carrier_indices
    values0_bar = values_bar.copy()
    values0_bar[:, placing] = -values_bar[:, placing] * carrier[:, picks]
    carrier_from_signal = -values_bar[:, placing] * s["values0"][:, placing]
    _add_rows(carrier_bar, picks, carrier_from_signal)

    # Detector selections: carrier_selection = [s1*C, conj(s2*C), s3].
    sel_bar = np.moveaxis(adjoint_rhs_bar, -1, 0)  # (D, F, N)
    sel_bar = _reduce_rows(sel_bar, carrier.shape[0])  # (D, CV, N)
    selection = np.broadcast_to(s["selection"], sel_bar.shape)
    carrier_bar += np.sum(sel_bar[..., :n] * selection[..., :n]
                          + np.conj(sel_bar[..., n:2 * n]) * selection[..., n:2 * n], axis=0)

    p_bar = np.zeros(s["p"].shape[1], dtype=np.float64)
    if plan.qhd_placing.size:
        selection_bar = np.concatenate((sel_bar[..., :n] * carrier,
                                        np.conj(sel_bar[..., n:2 * n]) * carrier,
                                        sel_bar[..., 2 * n:]), axis=-1).sum(axis=1, keepdims=True)
        d, rr, cc = plan.qhd_placing.T
        phase_bar = selection_bar[d, rr, cc] * (s["selection"][d, rr, cc] / s["phases"])
        angle_bar = np.real(phase_bar * 1j * s["phases"]) * (np.pi / 180)
        np.add.at(p_bar, plan.qhd_parameter_indices, angle_bar)

    # Signal and noise coefficients -> expanded signal parameter rows.
    ps_shape = s["ps"].shape
    ps_bar = _host.apply_tape(s["signal_tape"], values0_bar[:, plan.signal_matrix_indices], ps_shape)
    ps_bar += _host.apply_tape(s["noise_tape"], noise_values_bar[:, plan.noise_matrix_indices], ps_shape)
    ps_bar[:, plan.signal_changing_indices] = 0
    pc_bar = _reduce_rows(ps_bar, s["pc"].shape[0])

    # Carrier dense solve: M C = rhs.
    augmented_bar = np.zeros((carrier.shape[0], n, n + 1), dtype=np.complex128)
    lams = np.linalg.solve(np.swapaxes(s["carrier_matrices"], -1, -2), carrier_bar[..., None])[..., 0]
    for i, lam in enumerate(lams):
        augmented_bar[i, :, :-1] = -lam[:, None] * carrier[i][None, :]
        augmented_bar[i, :, -1] = lam
    rows, cols = plan.carrier_matrix_indices
    pc_bar += _host.apply_tape(s["carrier_tape"], augmented_bar[:, rows, cols], s["pc"].shape)
    pc_bar[:, plan.carrier_changing_indices] = 0
    p_bar += pc_bar.sum(axis=0)

    # Parameter linking (set after reading the pre-link values), then optimized parameters.
    for f, i_in, i_out, x in zip(_linking(plan), plan.linked_indices, plan.indices_to_link, s["pre_link"]):
        g = p_bar[i_out]
        p_bar[i_out] = 0.0
        h = 1e-6 * max(1.0, abs(x))
        p_bar[i_in] += g * np.real((complex(f(x + h)) - complex(f(x - h))) / (2 * h))
    gradient = np.zeros(s["opt_count"])
    np.add.at(gradient, plan.opt_value_indices, p_bar[plan.opt_parameter_indices])
    return gradient


def _adjoint_from_weights(solution_bar, adjoint_rhs, weights):
    """
    Reuse the detector weights for A^T lam = x_bar when x_bar_f = alpha_f * conj(c_f).

    The forward pass solved A^H w = c. Conjugating gives A^T conj(w) = conj(c), so whenever the
    signal cotangent is proportional to conj(c) at every frequency (a readout at the detector's
    own ports, as for the sensitivity), lam = alpha * conj(w) without another solve. The
    proportionality is checked; any other cotangent falls back to a normal solve (None).
    """
    if adjoint_rhs.shape[-1] != 1:
        return None
    c = adjoint_rhs[..., 0]
    norm = np.sum(np.abs(c) ** 2, axis=1)
    if np.any(norm == 0):
        return None
    alpha = np.sum(solution_bar * c, axis=1) / norm
    residual = solution_bar - alpha[:, None] * np.conj(c)
    scale = np.sqrt(np.sum(np.abs(solution_bar) ** 2, axis=1))
    if np.any(np.sqrt(np.sum(np.abs(residual) ** 2, axis=1)) > 1e-13 * np.maximum(scale, 1e-300)):
        return None
    return alpha[:, None] * np.conj(weights[..., 0])


def _reduce_rows(values, rows):
    """Undo the broadcast of `rows` sweep rows (1 or the same count) along axis -2."""
    if values.shape[-2] == rows:
        return values
    return values.sum(axis=-2, keepdims=True)


def _add_rows(target, picks, contributions):
    """target (CV, CN) += contributions (F, k) at columns `picks`, summing broadcast rows."""
    contributions = _reduce_rows(contributions, target.shape[0])
    for i in range(target.shape[0]):
        np.add.at(target[i], picks, contributions[i])


def release(token):
    _pending.pop(int(token), None)


# ---------------------------------------------------------------------------------------------
# Entry-major fast path (one detector, one carrier row). Signal-system arrays are stored as
# (entries, F) or (nodes, F), the layout of the LU kernel, so gathers read contiguous rows and
# no transposes are needed between the assembly, the solves and the reverse pass.
# ---------------------------------------------------------------------------------------------

def _prepare_parameters(plan, optimized):
    optimized = np.asarray(optimized, dtype=np.float64).reshape(-1)
    p = plan.parameters.copy()
    p[0, plan.opt_parameter_indices] = optimized[plan.opt_value_indices]
    pre_link = p[0, plan.linked_indices].copy()
    p[0, plan.indices_to_link] = [complex(f(x)) for f, x in zip(_linking(plan), pre_link)]
    phases = np.exp(1j * np.radians(np.real(p[0, plan.qhd_parameter_indices])))
    return optimized, p, pre_link, phases


def _forward_fast(plan, optimized, keep):
    optimized, p, pre_link, phases = _prepare_parameters(plan, optimized)
    evaluate = _host.evaluate_with_tape if keep else None

    def components(rows, groups, outputs, varying=None, by_output=False):
        if keep:
            return evaluate(rows, groups, outputs, varying_columns=varying, needed_columns=plan.needed_columns,
                            by_output=by_output)
        return _host._evaluate(rows, groups, outputs, varying_columns=varying, by_output=by_output), None

    # Carrier (one row): dense solve.
    pc = _expand(p, plan.carrier_changing_indices, plan.carrier_changing_values)
    carrier_coefficients, carrier_tape = components(np.real(pc), plan.carrier_groups, plan.carrier_outputs)
    augmented = plan.carrier_matrix.copy()
    rows, cols = plan.carrier_matrix_indices
    augmented[rows, cols] = carrier_coefficients[0]
    carrier_matrix = augmented[:, :-1]
    if plan.carrier_lu is not None:
        carrier_factors = plan.carrier_lu.factor_entries(
            carrier_matrix[plan.carrier_rows_lu, plan.carrier_cols_lu][:, None])
        carrier = plan.carrier_lu.solve_nf(carrier_factors, augmented[:, -1:], "N")[:, 0]
    else:
        carrier_factors = None
        carrier = np.linalg.solve(carrier_matrix, augmented[:, -1])  # (CN,)

    # Signal matrix values, entry-major (E, F).
    ps = _expand(pc, plan.signal_changing_indices, plan.signal_changing_values)
    real_ps = np.real(ps)
    frequency_count = ps.shape[0]
    # Output-major (outputs, F) when the gather reads whole rows; (F, outputs) otherwise.
    signal_coefficients, signal_tape = components(real_ps, plan.signal_groups, plan.signal_outputs,
                                                  plan.signal_changing_indices, by_output=plan.gather is not None)
    rhs = np.zeros((plan.size, frequency_count), dtype=np.complex128)
    factor_buffer = None
    if plan.gather is not None:
        values0 = None
        direct = plan.gather.forward_into(signal_coefficients, carrier)
        if direct is not None:  # slot values written straight into the LU storage
            factor_buffer, scaled_sources = direct
            system_values = None
            rhs[plan.rhs_rows] = factor_buffer[plan.gather.factor_slots:]
        else:
            slot_values, scaled_sources = plan.gather.forward(signal_coefficients, carrier)
            system_values = slot_values[:plan.gather.nnz]  # (nnz, F), contiguous
            rhs[plan.rhs_rows] = slot_values[plan.gather.nnz:]
    else:
        scaled_sources = None
        values0 = np.repeat(plan.signal_base[:, None], frequency_count, axis=1)
        values0[plan.signal_matrix_indices] = signal_coefficients.T
        placing, picks = plan.signal_carrier_placing, plan.signal_carrier_indices
        values = values0.copy()
        values[placing] = -values0[placing] * carrier[picks][:, None]
        conj_rows = plan.conjugate_entries
        values[conj_rows] = np.conj(values[conj_rows])
        system_values = values[plan.system_slots]  # (nnz, F)
        rhs[plan.rhs_rows] = values[plan.rhs_slots]

    # Detector selection (with homodyne phases) weighted by the carrier: c (N,).
    selection = plan.selection.copy()
    if plan.qhd_placing.size:
        d, r, c = plan.qhd_placing.T
        selection[d, r, c] *= phases
    s = selection[0, 0]
    n = plan.carrier_size
    c_vec = np.concatenate((s[:n] * carrier, np.conj(s[n:2 * n] * carrier), s[2 * n:]))
    c_mat = np.repeat(c_vec[:, None], frequency_count, axis=1)

    lu = plan.static_lu
    if factor_buffer is not None:
        factors = lu.factor_buffer(factor_buffer)
    else:
        factors = lu.factor_entries(system_values)
    weights = lu.solve_nf(factors, c_mat, "H")      # (N, F)

    # Quantum noise: w^H Q w.
    noise_coefficients, noise_tape = components(real_ps, plan.noise_groups, plan.noise_outputs,
                                                plan.signal_changing_indices)
    noise_values = np.repeat(plan.noise_base[:, None], frequency_count, axis=1)  # (En, F)
    noise_values[plan.noise_matrix_indices] = noise_coefficients.T
    qw = plan.noise_sum_rows(noise_values * weights[plan.noise_columns], axis=0)  # (N, F)
    power = np.sum(np.real(np.conj(weights) * qw), axis=0)  # (F,)
    noise = np.sqrt(power * _NOISE_SCALE)
    noise_solution = None
    if keep and plan.gather is not None:
        # The reverse pass needs S^-1 (Q w + Q^H w) (times d power / d noise, a real scale per
        # frequency). Its right-hand side is known now, so it shares one pass over the factors
        # with the signal solve.
        qhw = plan.noise_sum_columns(np.conj(noise_values) * weights[plan.noise_rows], axis=0)
        solution, noise_solution = lu.solve_nf_many(factors, [rhs, qw + qhw], "N")
    else:
        solution = lu.solve_nf(factors, rhs, "N")       # (N, F)

    carrier_out = carrier[:, None]
    if not keep:
        return carrier_out, solution, noise, 0
    token = next(_tokens)
    _pending[token] = dict(
        fast=True, p=p, pre_link=pre_link, phases=phases, pc=pc, ps=ps, carrier=carrier,
        carrier_factors=carrier_factors,
        carrier_matrix=carrier_matrix, values0=values0, scaled_sources=scaled_sources, selection=selection, c_vec=c_vec,
        solution=solution, weights=weights, factors=factors, system_values=system_values,
        noise_values=noise_values, qw=qw, noise=noise, opt_count=optimized.size,
        noise_solution=noise_solution,
        carrier_tape=carrier_tape, signal_tape=signal_tape, noise_tape=noise_tape)
    while len(_pending) > _MAX_PENDING:
        _pending.pop(next(iter(_pending)))
    return carrier_out, solution, noise, token


def _backward_fast(plan, s, carrier_bar_t, signal_bar_t, noise_bar):
    carrier, solution, weights, noise = s["carrier"], s["solution"], s["weights"], s["noise"]
    frequency_count = solution.shape[1]
    n = plan.carrier_size
    lu, factors = plan.static_lu, s["factors"]

    # Noise = sqrt(K * Re(w^H Q w)).
    noise_bar = np.asarray(noise_bar, dtype=np.float64).reshape(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        power_bar = np.where(noise > 0, noise_bar * _NOISE_SCALE / (2 * noise), 0.0)  # (F,)
    nr, nc = plan.noise_rows, plan.noise_columns
    noise_values_bar = power_bar * np.conj(weights[nr]) * weights[nc]  # (En, F)
    if s.get("noise_solution") is None:
        qt_conj_w = plan.noise_sum_columns(s["noise_values"] * np.conj(weights[nr]), axis=0)
        weights_bar = power_bar * (np.conj(s["qw"]) + qt_conj_w)  # (N, F)

    # Signal adjoints, reusing the forward factors (and the weights when possible).
    solution_bar = np.asarray(signal_bar_t, dtype=np.complex128)  # (N, F)
    c_vec = s["c_vec"]
    lam = None
    shortcut_alpha = None
    norm = np.sum(np.abs(c_vec) ** 2)
    if norm > 0:
        alpha = (c_vec @ solution_bar) / norm  # (F,)
        residual = solution_bar - np.conj(c_vec)[:, None] * alpha
        scale = np.sqrt(np.sum(np.abs(solution_bar) ** 2, axis=0))
        if np.all(np.sqrt(np.sum(np.abs(residual) ** 2, axis=0)) <= 1e-13 * np.maximum(scale, 1e-300)):
            lam = np.conj(weights) * alpha
            shortcut_alpha = alpha
    if lam is None:
        shortcut_alpha = None
        lam = lu.solve_nf(factors, solution_bar, "T")
    if s.get("noise_solution") is not None:
        q = s["noise_solution"] * power_bar  # S^-1 conj(weights_bar), solved in the forward pass
    else:
        q = lu.solve_nf(factors, np.conj(weights_bar), "N")
    r, c = plan.system_rows, plan.system_columns
    gather = plan.gather
    carrier_bar = np.asarray(carrier_bar_t, dtype=np.complex128).reshape(-1).copy()  # (CN,)
    if gather is not None:
        slot_bar = np.empty((gather.count + 1, frequency_count), dtype=np.complex128)
        slot_bar[gather.count] = 0.0
        system_bar = slot_bar[:gather.nnz]
    else:
        system_bar = np.empty((r.size, frequency_count), dtype=np.complex128)
    selected = gather.needed_system_slots(s["signal_tape"]) if gather is not None else None
    sel_kernel = _slot_kernel("pair_products_sel")
    if selected is not None and sel_kernel is not None and shortcut_alpha is not None:
        # lam = alpha conj(w): the cotangent is -conj(w[r]) (alpha x + q)[c], and only the slots the
        # gradient reads (component outputs on the tape, carrier-scaled slots) are formed.
        z = np.ascontiguousarray(shortcut_alpha * solution + q)
        sel, sel_rows, sel_cols = selected
        sel_kernel(slot_bar, frequency_count, sel, sel_rows, sel_cols, np.ascontiguousarray(weights), z)
    elif plan.pair_products is not None:
        plan.pair_products(system_bar, frequency_count, r, c, np.ascontiguousarray(lam),
                           solution, weights, np.ascontiguousarray(q))
    else:
        system_bar[...] = -lam[r] * solution[c] - np.conj(weights[r]) * q[c]  # (nnz, F)

    if gather is not None:
        slot_bar[gather.nnz:gather.count] = lam[plan.rhs_rows]
        output_rows = gather.backward(slot_bar, s["scaled_sources"], carrier, carrier_bar)
    else:
        values_bar = np.zeros((plan.signal_base.size, frequency_count), dtype=np.complex128)
        values_bar[plan.system_slots] = system_bar  # slots are unique
        values_bar[plan.rhs_slots] += lam[plan.rhs_rows]
        conj_rows = plan.conjugate_entries
        values_bar[conj_rows] = np.conj(values_bar[conj_rows])
        placing, picks = plan.signal_carrier_placing, plan.signal_carrier_indices
        values0_bar = values_bar
        from_signal = -np.sum(values_bar[placing] * s["values0"][placing], axis=1)
        values0_bar[placing] = -values_bar[placing] * carrier[picks][:, None]
        np.add.at(carrier_bar, picks, from_signal)
        output_bar = values0_bar[plan.signal_matrix_indices].T

    # Detector selection c = [s1*C, conj(s2*C), s3]; its cotangent is conj(q) summed over F.
    selection = s["selection"][0, 0]
    c_bar = np.sum(np.conj(q), axis=1)  # (N,)
    carrier_bar += c_bar[:n] * selection[:n] + np.conj(c_bar[n:2 * n]) * selection[n:2 * n]

    p_bar = np.zeros(s["p"].shape[1], dtype=np.float64)
    if plan.qhd_placing.size:
        selection_bar = np.concatenate((c_bar[:n] * carrier, np.conj(c_bar[n:2 * n]) * carrier, c_bar[2 * n:]))
        d, rr, cc = plan.qhd_placing.T
        phase_bar = selection_bar[cc] * (s["selection"][d, rr, cc] / s["phases"])
        angle_bar = np.real(phase_bar * 1j * s["phases"]) * (np.pi / 180)
        np.add.at(p_bar, plan.qhd_parameter_indices, angle_bar)

    ps_shape = s["ps"].shape
    if gather is not None:
        ps_bar = _host.apply_tape_rows(s["signal_tape"], output_rows, gather.output_row, ps_shape)
    else:
        ps_bar = _host.apply_tape(s["signal_tape"], output_bar, ps_shape)
    ps_bar += _host.apply_tape(s["noise_tape"], noise_values_bar[plan.noise_matrix_indices].T, ps_shape)
    ps_bar[:, plan.signal_changing_indices] = 0
    pc_bar = ps_bar.sum(axis=0, keepdims=True)

    # Carrier solve M C = rhs: M_bar = -lam_c C^T, rhs_bar = lam_c (needed at written slots only).
    if s["carrier_factors"] is not None:
        lam_c = plan.carrier_lu.solve_nf(s["carrier_factors"], carrier_bar[:, None], "T")[:, 0]
    else:
        lam_c = np.linalg.solve(s["carrier_matrix"].T, carrier_bar)
    rows, cols = plan.carrier_matrix_indices
    cols = np.asarray(cols) % (n + 1)  # negative indices (-1) address the right-hand side column
    written = np.where(cols < n, -lam_c[rows] * carrier[np.minimum(cols, n - 1)], lam_c[rows])
    pc_bar += _host.apply_tape(s["carrier_tape"], written[None, :], s["pc"].shape)
    pc_bar[:, plan.carrier_changing_indices] = 0
    p_bar += pc_bar.sum(axis=0)

    for f, i_in, i_out, x in zip(_linking(plan), plan.linked_indices, plan.indices_to_link, s["pre_link"]):
        g = p_bar[i_out]
        p_bar[i_out] = 0.0
        h = 1e-6 * max(1.0, abs(x))
        p_bar[i_in] += g * np.real((complex(f(x + h)) - complex(f(x - h))) / (2 * h))
    gradient = np.zeros(s["opt_count"])
    np.add.at(gradient, plan.opt_value_indices, p_bar[plan.opt_parameter_indices])
    return gradient
