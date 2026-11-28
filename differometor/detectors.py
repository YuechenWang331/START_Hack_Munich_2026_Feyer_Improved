"""
Detector readouts with as little for XLA to compile as possible.

`signal_detector` and `power_detector` compute the same quantities as the formulas in
`differometor.components`. For JAX inputs they are `jax.custom_vjp` functions whose forward and
reverse passes are single host callbacks, so a jitted readout (and its gradient) contains a few
custom calls instead of the elementwise complex arithmetic and its transposes. NumPy inputs are
evaluated directly with NumPy, without importing JAX.

Cotangents follow JAX's convention for complex values: a cotangent `ct` pairs as Re(ct * dz).
"""
import sys

import numpy as np

from differometor.components import EPSILON_0C

_POWER_SCALE = 0.5 * EPSILON_0C


def _is_jax(*values):
    jax = sys.modules.get("jax")
    if jax is None:
        return False
    # Tracers inside jit/vjp are instances of jax.Array as well.
    return any(isinstance(v, jax.Array) for v in values)


def _sum_to_shape(values, shape):
    """Undo NumPy broadcasting: sum `values` down to `shape`."""
    while values.ndim > len(shape):
        values = values.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and values.shape[axis] != 1:
            values = values.sum(axis=axis, keepdims=True)
    return values


# ----------------------------------------------------------------------------- host kernels

def _signal_host(carrier, signal):
    carrier, signal = np.asarray(carrier), np.asarray(signal)
    n = carrier.shape[0]
    return (np.conj(carrier) * signal[:n] + carrier * signal[n:2 * n]).astype(np.complex128)


def _signal_bwd_host(carrier, signal, bar):
    carrier, signal, bar = np.asarray(carrier), np.asarray(signal), np.asarray(bar)
    n = carrier.shape[0]
    upper, lower = signal[:n], signal[n:2 * n]
    signal_bar = np.zeros(signal.shape, dtype=np.complex128)
    signal_bar[:n] = _sum_to_shape(bar * np.conj(carrier), upper.shape)
    signal_bar[n:2 * n] = _sum_to_shape(bar * carrier, lower.shape)
    carrier_bar = _sum_to_shape(bar * lower + np.conj(bar * upper), carrier.shape).astype(np.complex128)
    return carrier_bar, signal_bar


def _power_host(solution):
    return (_POWER_SCALE * np.abs(np.asarray(solution)) ** 2).astype(np.float64)


def _power_bwd_host(solution, bar):
    # d(s |x|^2) = 2 s Re(conj(x) dx)  =>  cotangent 2 s bar conj(x)
    return (2 * _POWER_SCALE * np.asarray(bar) * np.conj(np.asarray(solution))).astype(np.complex128)


# ----------------------------------------------------------------------------- JAX wrappers

_jax_functions = {}


def _jax_detectors():
    if _jax_functions:
        return _jax_functions
    import jax
    import jax.numpy as jnp

    def shape_of(value, dtype):
        return jax.ShapeDtypeStruct(jnp.shape(value), dtype)

    @jax.custom_vjp
    def signal(carrier, signal_):
        n = carrier.shape[0]
        out = jax.ShapeDtypeStruct(jnp.broadcast_shapes(carrier.shape, signal_[:n].shape), np.complex128)
        return jax.pure_callback(_signal_host, out, carrier, signal_, vmap_method="sequential")

    def signal_fwd(carrier, signal_):
        return signal(carrier, signal_), (carrier, signal_)

    def signal_bwd(residuals, bar):
        carrier, signal_ = residuals
        return jax.pure_callback(
            _signal_bwd_host, (shape_of(carrier, np.complex128), shape_of(signal_, np.complex128)),
            carrier, signal_, bar, vmap_method="sequential")

    signal.defvjp(signal_fwd, signal_bwd)

    @jax.custom_vjp
    def power(solution):
        return jax.pure_callback(_power_host, shape_of(solution, np.float64), solution,
                                 vmap_method="sequential")

    def power_fwd(solution):
        return power(solution), solution

    def power_bwd(solution, bar):
        return (jax.pure_callback(_power_bwd_host, shape_of(solution, np.complex128), solution, bar,
                                  vmap_method="sequential"),)

    power.defvjp(power_fwd, power_bwd)
    _jax_functions.update(signal=signal, power=power)
    return _jax_functions


# ----------------------------------------------------------------------------- public API

def signal_detector(carrier, signal):
    """Demodulated signal conj(carrier) * upper + carrier * lower (see components.signal_detector)."""
    if _is_jax(carrier, signal):
        import jax.numpy as jnp
        return _jax_detectors()["signal"](jnp.asarray(carrier, dtype=jnp.complex128),
                                          jnp.asarray(signal, dtype=jnp.complex128))
    return _signal_host(carrier, signal)


def power_detector(solution):
    """Optical power 0.5 * EPSILON_0C * |field|^2 (see components.power_detector)."""
    if _is_jax(solution):
        import jax.numpy as jnp
        return _jax_detectors()["power"](jnp.asarray(solution, dtype=jnp.complex128))
    return _power_host(solution)
