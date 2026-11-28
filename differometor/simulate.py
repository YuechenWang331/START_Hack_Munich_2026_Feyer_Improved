"""
Simulation entry points: build once, then evaluate through a single host callback.

`run_build_step` builds the setup into NumPy arrays and prepares an execution plan
(`engine.Plan`) with the static sparse-LU analysis. It returns a dictionary that holds only a
`PlanHandle` (a pytree with no array leaves) and the optimized parameters, so `jax.jit` sees no
large index arrays and has almost nothing to trace or compile.

`simulate` is a `jax.custom_vjp` function. Its forward pass is one `jax.pure_callback` into the
NumPy engine; its backward pass is a second callback that runs the hand-written adjoint and
reuses the forward evaluation's LU factors. Every call recomputes all physics from the current
parameters.

The previous implementation is kept in `differometor.legacy_simulate` for comparison.
"""
from functools import partial
from itertools import count
from time import time

import jax
import numpy as np

from differometor import engine
from differometor.setups import Setup

jax.config.update("jax_enable_x64", True)

# Argument names of the legacy `simulate`, in the order the builder produces the arrays.
_ARRAY_NAMES = (
    "optimized_parameters", "optimized_parameter_indices", "optimized_value_indices",
    "carrier_changing_parameter_indices", "carrier_changing_values",
    "signal_changing_parameter_indices", "signal_changing_values",
    "parameters", "carrier_matrix", "signal_matrix", "noise_matrix", "noise_selection_vectors",
    "qhd_parameter_indices", "qhd_placing_indices", "linked_indices", "linking_function_indices",
    "indices_to_link",
    "carrier_function_input_indices", "carrier_function_indices", "carrier_output_indices",
    "carrier_matrix_indices",
    "signal_function_input_indices", "signal_function_indices", "signal_output_indices",
    "signal_matrix_indices", "signal_carrier_indices", "signal_carrier_placing_indices",
    "noise_function_input_indices", "noise_function_indices", "noise_output_indices",
    "noise_system_matrix_indices",
)

_plans = {}
_plan_ids = count(1)


@jax.tree_util.register_pytree_node_class
class PlanHandle:
    """A static reference to a built plan: no array leaves, hashed by its id."""

    def __init__(self, plan_id):
        self.plan_id = plan_id

    @property
    def plan(self):
        return _plans[self.plan_id]

    def tree_flatten(self):
        return (), self.plan_id

    @classmethod
    def tree_unflatten(cls, plan_id, children):
        return cls(plan_id)

    def __hash__(self):
        return hash(self.plan_id)

    def __eq__(self, other):
        return isinstance(other, PlanHandle) and other.plan_id == self.plan_id

    def __repr__(self):
        return f"PlanHandle({self.plan_id})"


def _shapes(plan, optimized_count):
    complex_type, real_type = np.complex128, np.float64
    carrier = jax.ShapeDtypeStruct((plan.carrier_size, plan.carrier_rows), complex_type)
    signal = jax.ShapeDtypeStruct((plan.size, plan.frequency_count), complex_type)
    noise = jax.ShapeDtypeStruct(plan.noise_shape, real_type)
    token = jax.ShapeDtypeStruct((), np.int64)
    return carrier, signal, noise, token


def _host_forward(plan_id, keep, optimized):
    carrier, signal, noise, token = engine.forward(_plans[plan_id], optimized, keep=keep)
    return carrier, signal, noise.reshape(_plans[plan_id].noise_shape), np.int64(token)


def _host_backward(plan_id, token, optimized, carrier_bar, signal_bar, noise_bar):
    return engine.backward(_plans[plan_id], int(token), carrier_bar, signal_bar, noise_bar, optimized)


@partial(jax.custom_vjp, nondiff_argnums=(0,))
def _simulate(handle, optimized_parameters):
    plan = handle.plan
    shapes = _shapes(plan, optimized_parameters.shape[0])
    carrier, signal, noise, _ = jax.pure_callback(
        partial(_host_forward, handle.plan_id, False), shapes, optimized_parameters,
        vmap_method="sequential")
    return carrier, signal, noise


def _simulate_fwd(handle, optimized_parameters):
    plan = handle.plan
    shapes = _shapes(plan, optimized_parameters.shape[0])
    carrier, signal, noise, token = jax.pure_callback(
        partial(_host_forward, handle.plan_id, True), shapes, optimized_parameters,
        vmap_method="sequential")
    return (carrier, signal, noise), (token, optimized_parameters)


def _simulate_bwd(handle, residuals, cotangents):
    token, optimized_parameters = residuals
    carrier_bar, signal_bar, noise_bar = cotangents
    gradient = jax.pure_callback(
        partial(_host_backward, handle.plan_id),
        jax.ShapeDtypeStruct(optimized_parameters.shape, np.float64),
        token, optimized_parameters, carrier_bar, signal_bar, noise_bar, vmap_method="sequential")
    return (gradient,)


_simulate.defvjp(_simulate_fwd, _simulate_bwd)


def simulate(plan, optimized_parameters=None):
    """
    Run one full simulation pass: carrier, signal and quantum noise.

    Parameters
    ----------
    plan : PlanHandle
        From `run_build_step` (the dictionary it returns can be splatted into this function).
    optimized_parameters : jnp.ndarray, shape (OPV,)
        Values of the optimized parameters.

    Returns
    -------
    carrier : (CN, CV) complex, signal : (SN, SV) complex, noise : (SV,) or (D, SV) float
    """
    if optimized_parameters is None:
        optimized_parameters = np.zeros(0)
    carrier, signal, noise = _simulate(plan, jax.numpy.asarray(optimized_parameters, dtype=np.float64))
    return carrier, signal, noise.reshape(plan.plan.output_noise_shape)


def run_build_step(
    setup: Setup,
    changing_pairs: list | None = None,
    changing_values=None,
    optimization_pairs: list | None = None,
    timeit: bool = False,
):
    """
    Build a `Setup` into an execution plan.

    Returns `({"plan": PlanHandle, "optimized_parameters": None}, *metadata)`; with `timeit=True`,
    `(seconds, (arrays, metadata))` as before.
    """
    import os
    from time import perf_counter

    report = os.environ.get("DIFFEROMETOR_TIMING") == "1"
    clock = [perf_counter()]

    def step(label):
        if report:
            now = perf_counter()
            print(f"  [build] {label}: {now - clock[0]:.4f} s", flush=True)
            clock[0] = now

    from differometor.build import build, pairs_to_arrays, prepare_arrays, to_value_systems
    step("import build module")

    start = time()
    instructions, matrices, metadata = build(setup)
    step("build")
    arrays_to_prepare, carrier_arrays, signal_arrays, noise_arrays = pairs_to_arrays(
        *instructions, optimization_pairs, changing_pairs
    )
    if changing_values is not None:
        changing_values = np.asarray(changing_values)
    step("pairs_to_arrays")
    prepared_arrays = prepare_arrays(*arrays_to_prepare, changing_values, parameters=matrices[0])
    step("prepare_arrays")
    all_arrays = (*prepared_arrays, *matrices, *carrier_arrays, *signal_arrays, *noise_arrays)
    if len(all_arrays) != len(_ARRAY_NAMES):
        raise ValueError(f"build produced {len(all_arrays)} arrays, expected {len(_ARRAY_NAMES)}")
    arrays = dict(zip(_ARRAY_NAMES, all_arrays))
    arrays = to_value_systems(arrays, carrier_size=matrices[1].shape[0])
    step("to_value_systems")
    plan_id = next(_plan_ids)
    _plans[plan_id] = engine.Plan(arrays)
    step("engine.Plan (static LU analysis)")
    simulation_arrays = {"plan": PlanHandle(plan_id), "optimized_parameters": None}
    if timeit:
        return time() - start, (simulation_arrays, metadata)
    return simulation_arrays, *metadata


def run_simulation_step(simulation_arrays: dict, jit_simulation: bool = False, timeit: bool = False):
    """Run `simulate` on the output of `run_build_step`."""
    simulation_function = jax.jit(simulate) if jit_simulation else simulate
    if jit_simulation:
        _ = simulation_function(**simulation_arrays)
    start = time()
    results = simulation_function(**simulation_arrays)
    if timeit:
        jax.block_until_ready(results)
        return time() - start, results
    return results


def run(setup: Setup, changing_pairs: list | None = None, changing_values=None,
        optimization_pairs: list | None = None):
    """Build a setup and immediately run the simulation."""
    simulation_arrays, *metadata = run_build_step(setup, changing_pairs, changing_values, optimization_pairs)
    carrier, signal, noise = run_simulation_step(simulation_arrays)
    return carrier, signal, noise, *metadata


def run_setups(setups: list[Setup], frequencies):
    """Run a list of setups over a shared frequency sweep."""
    return [run(setup, [("f", "frequency")], frequencies) for setup in setups]
