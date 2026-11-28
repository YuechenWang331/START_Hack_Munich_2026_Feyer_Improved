"""Experimental batched NumPy kernels for real physical component inputs."""
from types import FunctionType

import numpy as np

from differometor import _np

from differometor import components


class _Dual:
    """A batched value and its derivative in each local input coordinate."""

    __array_priority__ = 1000

    def __init__(self, value, derivative):
        self.value = value
        self.derivative = derivative

    def __add__(self, other):
        if isinstance(other, _Dual):
            return _Dual(self.value + other.value, self.derivative + other.derivative)
        return _Dual(self.value + other, self.derivative)

    __radd__ = __add__

    def __neg__(self):
        return _Dual(-self.value, -self.derivative)

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        if isinstance(other, _Dual):
            return _Dual(self.value * other.value,
                         self.derivative * other.value + other.derivative * self.value)
        return _Dual(self.value * other, self.derivative * other)

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, _Dual):
            value = self.value / other.value
            return _Dual(value, (self.derivative - other.derivative * value) / other.value)
        return _Dual(self.value / other, self.derivative / other)

    def __rtruediv__(self, other):
        value = other / self.value
        return _Dual(value, -self.derivative * value / self.value)

    def __pow__(self, power):
        return _Dual(self.value**power, self.derivative * (power * self.value**(power - 1)))


def _unary(function, slope):
    def evaluate(x):
        if isinstance(x, _Dual):
            value = function(x.value)
            return _Dual(value, x.derivative * slope(x.value, value))
        return function(x)
    return staticmethod(evaluate)


def _conjugate(x):
    if isinstance(x, _Dual):
        return _Dual(np.conj(x.value), np.conj(x.derivative))
    return np.conj(x)


class _Coefficients(tuple):
    def __neg__(self):
        return _Coefficients(-value for value in self)


class _ComponentMath:
    """NumPy operations used by the existing scalar component formulas."""

    pi = np.pi
    e = np.e
    complex128 = np.complex128
    log10 = staticmethod(np.log10)  # Only applied to a constant by the component laws.
    sin = _unary(np.sin, lambda x, _: np.cos(x))
    cos = _unary(np.cos, lambda x, _: -np.sin(x))
    exp = _unary(np.exp, lambda _, y: y)
    sqrt = _unary(np.sqrt, lambda _, y: 0.5 / y)
    arcsin = _unary(np.arcsin, lambda x, _: 1 / np.sqrt(1 - x*x))
    sinh = _unary(np.sinh, lambda x, _: np.cosh(x))
    cosh = _unary(np.cosh, lambda x, _: np.sinh(x))
    conjugate = conj = staticmethod(_conjugate)

    @staticmethod
    def radians(x):
        return x * (np.pi / 180)

    @staticmethod
    def array(values, dtype=None):
        # The untyped arrays in the laws are vectors of parameters passed to
        # another law. The typed arrays are the standardized coefficient outputs.
        if dtype is None:
            return tuple(values)
        return _Coefficients(values)


def _cos_arcsin(z):
    """
    cos(arcsin(z)) for real z, as the JAX laws compute it on complex parameters.

    For |z| > 1 (total internal reflection, n1 / n2 * sin(alpha) > 1) the complex arcsin continues
    to -i * sign(z) * sqrt(z^2 - 1); a real np.arcsin would give NaN. The derivative is the one JAX
    uses for the complex expression, d/dz sqrt(1 - z^2 + 0j), on both sides of |z| = 1.
    """
    value = z.value if isinstance(z, _Dual) else z
    magnitude = np.sqrt(np.abs(1 - value * value))
    result = np.where(np.abs(value) <= 1, magnitude + 0j, -1j * np.sign(value) * magnitude)
    if not isinstance(z, _Dual):
        return result
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = (0.5 / np.sqrt((1 - value * value).astype(np.complex128))) * (-2 * value)
    return _Dual(result, z.derivative * slope)


def _incidence_angle_right(alpha, refractive_index_left, refractive_index_right):
    # Same law as components.incidence_angle_right, with cos(arcsin(.)) valid beyond |z| = 1.
    ratio = refractive_index_left / refractive_index_right * _ComponentMath.sin(_ComponentMath.radians(alpha))
    return _cos_arcsin(ratio)


def _numpy_component_functions():
    # Keep one source of truth for the equations and use an isolated namespace
    # for the NumPy backend, without modifying the imported JAX module.
    namespace = dict(vars(components), jnp=_ComponentMath)
    for name, function in vars(components).items():
        if isinstance(function, FunctionType) and function.__module__ == components.__name__:
            namespace[name] = FunctionType(function.__code__, namespace, name, function.__defaults__, function.__closure__)
    # The only law whose real-input NumPy version would differ from the complex JAX one.
    namespace["incidence_angle_right"] = _incidence_angle_right
    return tuple(namespace[function.__name__] for function in components.FUNCTIONS)


_FUNCTIONS = _numpy_component_functions()


def _evaluate(parameters, groups, output_indices, cotangent=None, varying_columns=None,
              needed_columns=None, by_output=False):
    """
    Evaluate every component group over all parameter rows (or its reverse pass).

    `varying_columns`: parameter columns that differ between rows (e.g. the frequency). A group
    whose inputs avoid them gives the same output on every row, so it is evaluated once and
    broadcast; in the reverse pass its cotangents are summed over the rows first and the
    gradient is added to row 0 (callers sum the rows).

    `needed_columns`: in the reverse pass, only derivatives with respect to these parameter
    columns are formed (others are never read by the caller); groups without any are skipped.
    """
    parameters = np.asarray(parameters)
    batch_size = parameters.shape[0]
    layout = _layout(groups, output_indices, varying_columns, needed_columns)
    if cotangent is None:
        n_out = np.asarray(output_indices[0]).size
        coefficients = np.empty((n_out, batch_size) if by_output else (batch_size, n_out), dtype=np.complex128)
    else:
        cotangent = np.asarray(cotangent)
        gradient = np.zeros_like(parameters)

    for function, indices, selected, local_rows, local_columns, varies, active, writes_by_column, _ in layout:
        count, width = indices.shape
        constant = batch_size > 1 and not varies
        rows_in = 1 if constant else batch_size
        inputs = parameters[:rows_in, indices]
        if cotangent is None:
            outputs = function(tuple(np.moveaxis(inputs, -1, 0)))
            values = np.stack([np.broadcast_to(x, (rows_in, count)) for x in outputs], axis=-1)
            if by_output:
                coefficients[selected] = values[:, local_rows, local_columns].T
            else:
                coefficients[:, selected] = values[:, local_rows, local_columns]
        else:
            if not active:
                continue
            group_cotangent = cotangent[:, selected]
            if constant:
                group_cotangent = group_cotangent.sum(axis=0, keepdims=True)
            n_active = len(active)
            basis = np.eye(n_active)[:, :, None, None]
            dual_inputs = [inputs[..., col] for col in range(width)]
            for slot, col in enumerate(active):
                dual_inputs[col] = _Dual(inputs[..., col], basis[:, slot])
            outputs = function(dual_inputs)
            columns_used = indices[:, active]  # (count, n_active) parameter columns
            for column, output in enumerate(outputs):
                if not isinstance(output, _Dual) or column not in writes_by_column:
                    continue
                writes, rows = writes_by_column[column]
                direction = np.broadcast_to(output.derivative, (n_active, rows_in, count))
                partial = np.moveaxis(direction[:, :, rows], 0, -1)
                # The input is real and JAX complex cotangents are bilinear. Outputs can be
                # written to several matrix slots and parameters are shared, so accumulate
                # straight into the parameter gradient with one bincount.
                contributions = np.real(group_cotangent[:, writes, None] * partial)
                flat = (np.arange(rows_in)[:, None, None] * gradient.shape[1] + columns_used[rows][None]).ravel()
                gradient[:rows_in] += np.bincount(flat, weights=contributions.ravel(),
                                                  minlength=rows_in * gradient.shape[1]
                                                  ).reshape(rows_in, gradient.shape[1])
    return coefficients if cotangent is None else gradient


def evaluate_with_tape(parameters, groups, output_indices, varying_columns=None, needed_columns=None,
                       by_output=False):
    """
    Forward evaluation that also records the local derivatives the reverse pass needs.

    Groups with inputs whose gradient is needed are evaluated once with dual numbers: the value
    part gives the coefficients and the derivative part is kept on a tape. `apply_tape` then
    turns output cotangents into parameter gradients with one multiply-add and one bincount,
    without evaluating the component laws again ("fused gradient recording"). Index arrays that
    depend only on the layout (dual basis, scatter targets) are computed once per layout.
    """
    parameters = np.asarray(parameters)
    batch_size, width_params = parameters.shape
    layout = _layout(groups, output_indices, varying_columns, needed_columns)
    n_out = np.asarray(output_indices[0]).size
    # by_output: coefficients stored (outputs, batch), so callers gather whole rows.
    coefficients = np.empty((n_out, batch_size) if by_output else (batch_size, n_out), dtype=np.complex128)
    tape = []
    for function, indices, selected, local_rows, local_columns, varies, active, writes_by_column, cache in layout:
        count, width = indices.shape
        constant = batch_size > 1 and not varies
        rows_in = 1 if constant else batch_size
        inputs = parameters[:rows_in, indices]
        if rows_in > 1 and varying_columns is not None:
            # Input columns that are the same at every frequency are passed with one row, so the
            # component law evaluates the frequency-independent part once (NumPy broadcasting).
            steady = cache.get("steady")
            if steady is None:
                varying = np.asarray(varying_columns)
                steady = cache["steady"] = [not bool(_np.isin(indices[:, col], varying).any())
                                            for col in range(width)]
            if any(steady):
                first = parameters[:1, indices]
                columns = [first[..., col] if steady[col] else inputs[..., col] for col in range(width)]
            else:
                columns = None
        else:
            columns = None
        if not active:
            outputs = function(tuple(columns) if columns is not None else tuple(np.moveaxis(inputs, -1, 0)))
            values = np.stack([np.broadcast_to(x, (rows_in, count)) for x in outputs], axis=-1)
            if by_output:
                coefficients[selected] = values[:, local_rows, local_columns].T
            else:
                coefficients[:, selected] = values[:, local_rows, local_columns]
            continue
        key = (rows_in, width_params)
        prepared = cache.get(key)
        if prepared is None:
            prepared = cache[key] = _prepare_tape(indices, active, writes_by_column, selected, rows_in, width_params)
        basis, scatter = prepared
        dual_inputs = list(columns) if columns is not None else [inputs[..., col] for col in range(width)]
        for slot, col in enumerate(active):
            dual_inputs[col] = _Dual(dual_inputs[col], basis[:, slot])
        outputs = function(dual_inputs)
        values = np.stack([np.broadcast_to(o.value if isinstance(o, _Dual) else o, (rows_in, count))
                           for o in outputs], axis=-1)
        if by_output:
            coefficients[selected] = values[:, local_rows, local_columns].T
        else:
            coefficients[:, selected] = values[:, local_rows, local_columns]
        n_active = len(active)
        for column, output in enumerate(outputs):
            if not isinstance(output, _Dual) or column not in scatter:
                continue
            rows, all_rows, targets, flat = scatter[column]
            direction = np.broadcast_to(output.derivative, (n_active, rows_in, count))
            partial = direction if all_rows else direction[:, :, rows]  # (n_active, rows_in, n_writes)
            tape.append((constant, targets, partial, flat))
    return coefficients, tape


def _prepare_tape(indices, active, writes_by_column, selected, rows_in, width_params):
    """Dual-number basis and, per output column, the gradient scatter indices (n_active, rows_in, n_writes)."""
    n_active = len(active)
    basis = np.eye(n_active)[:, :, None, None]
    columns_used = indices[:, active]  # (count, n_active) parameter columns
    scatter = {}
    for column, (writes, rows) in writes_by_column.items():
        flat = (np.arange(rows_in)[None, :, None] * width_params + columns_used[rows].T[:, None, :])
        all_rows = rows.size == indices.shape[0] and bool(np.all(rows == np.arange(rows.size)))
        scatter[column] = (rows, all_rows, selected[writes], np.ascontiguousarray(flat).ravel())
    return basis, scatter


def apply_tape_rows(tape, rows, row_of_output, shape):
    """
    `apply_tape` for cotangents stored by row: output k's cotangent over the batch is
    `rows[row_of_output[k]]` (rows: (R, F)). Same result, without an (F, outputs) array.
    """
    from differometor import static_lu
    add = getattr(static_lu._kernel, "tape_add", None) if static_lu._kernel is not None else None
    if add is not None and rows.flags.c_contiguous and rows.dtype == np.complex128:
        strided = getattr(static_lu._kernel, "tape_add_strided", None)
        out = np.zeros(shape[0] * shape[1])
        for constant, columns, partial, flat in tape:
            index = np.ascontiguousarray(row_of_output[columns], dtype=np.int64)
            if constant:
                source, width, index = (np.ascontiguousarray(rows[index].sum(axis=1)), 1,
                                        np.arange(index.size, dtype=np.int64))
            else:
                source, width = rows, rows.shape[1]
            if strided is not None and partial.dtype in (np.float64, np.complex128) and partial.ndim == 3:
                # Partial derivatives read in place (they are strided views of the dual numbers).
                strided(out, width, source, index, flat, partial.__array_interface__["data"][0],
                        partial.shape[0], partial.shape[1], partial.shape[2], *partial.strides,
                        int(partial.dtype == np.complex128))
            else:
                add(out, width, source, index, np.ascontiguousarray(partial, dtype=np.complex128), flat,
                    partial.shape[1])
        return out.reshape(shape)
    flats, weights = [], []
    for constant, columns, partial, flat in tape:
        g = rows[row_of_output[columns]]  # (n_writes, F)
        if constant:
            g = g.sum(axis=1, keepdims=True)
        weights.append(np.real(g.T[None] * partial).ravel())
        flats.append(flat)
    if not flats:
        return np.zeros(shape)
    return np.bincount(np.concatenate(flats), weights=np.concatenate(weights),
                       minlength=shape[0] * shape[1]).reshape(shape)


def apply_tape(tape, cotangent, shape):
    """Parameter-row gradients (shape) from output cotangents and a tape of evaluate_with_tape."""
    cotangent = np.asarray(cotangent)
    flats, weights = [], []
    for constant, columns, partial, flat in tape:
        g = cotangent[:, columns]
        if constant:
            g = g.sum(axis=0, keepdims=True)
        weights.append(np.real(g[None] * partial).ravel())
        flats.append(flat)
    if not flats:
        return np.zeros(shape)
    return np.bincount(np.concatenate(flats), weights=np.concatenate(weights),
                       minlength=shape[0] * shape[1]).reshape(shape)


_LAYOUTS = {}


def _layout(groups, output_indices, varying_columns, needed_columns):
    """Per-group output selection, frequency dependence and needed inputs, computed once."""
    key = (id(groups), id(output_indices), id(varying_columns), id(needed_columns))
    cached = _LAYOUTS.get(key)
    if cached is not None and cached[0] is groups:
        return cached[1]
    output_rows, output_columns = map(np.asarray, output_indices)
    varying = None if varying_columns is None else np.asarray(varying_columns)
    needed = None if needed_columns is None else np.asarray(needed_columns)
    layout = []
    start = 0
    for function, indices in zip(_FUNCTIONS, groups):
        indices = np.asarray(indices)
        count, width = indices.shape
        if not count:
            continue
        selected = np.flatnonzero((output_rows >= start) & (output_rows < start + count))
        local_rows = output_rows[selected] - start
        local_columns = output_columns[selected]
        varies = varying is None or bool(_np.isin(indices, varying).any())
        if needed is None:
            active = list(range(width))
        else:
            active = [col for col in range(width) if _np.isin(indices[:, col], needed).any()]
        writes_by_column = {}
        for column in _np.unique(local_columns).tolist():
            writes = np.flatnonzero(local_columns == column)
            writes_by_column[column] = (writes, local_rows[writes])
        layout.append((function, indices, selected, local_rows, local_columns, varies, active, writes_by_column, {}))
        start += count
    _LAYOUTS[key] = (groups, layout)
    return layout


def _forward_host(parameters, groups, output_indices):
    return _evaluate(parameters, groups, output_indices)


def _backward_host(parameters, groups, output_indices, cotangent):
    return _evaluate(parameters, groups, output_indices, cotangent)


def _make_component_outputs():
    """JAX wrapper (custom VJP around the NumPy kernels); used by `legacy_simulate`."""
    import jax

    @jax.custom_vjp
    def component_outputs(parameters, groups, output_indices):
        output = jax.ShapeDtypeStruct((parameters.shape[0], output_indices[0].shape[0]), np.complex128)
        return jax.pure_callback(_forward_host, output, parameters, groups, output_indices,
                                 vmap_method="sequential")


    def _forward(parameters, groups, output_indices):
        return component_outputs(parameters, groups, output_indices), (parameters, groups, output_indices)


    def _backward(residuals, cotangent):
        parameters, groups, output_indices = residuals
        output = jax.ShapeDtypeStruct(parameters.shape, parameters.dtype)
        gradient = jax.pure_callback(_backward_host, output, parameters, groups, output_indices, cotangent,
                                     vmap_method="sequential")
        return gradient, None, None


    component_outputs.defvjp(_forward, _backward)
    return component_outputs


def __getattr__(name):
    if name == "component_outputs":
        value = _make_component_outputs()
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
