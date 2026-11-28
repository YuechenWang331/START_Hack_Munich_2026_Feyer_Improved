"""
Build a `Setup` into an `engine.Plan` using NumPy only (no JAX import).

`simulate.run_build_step` wraps this for JAX users; `benchmark_fast.py` calls it directly.
"""
import numpy as np

from differometor import engine
from differometor.setups import Setup

# Argument names of the legacy `simulate`, in the order the builder produces the arrays.
ARRAY_NAMES = (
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



def build_plan(setup: Setup, changing_pairs=None, changing_values=None, optimization_pairs=None):
    """Return `(plan, metadata)`; set DIFFEROMETOR_TIMING=1 to print the sub-steps."""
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
    if len(all_arrays) != len(ARRAY_NAMES):
        raise ValueError(f"build produced {len(all_arrays)} arrays, expected {len(ARRAY_NAMES)}")
    arrays = dict(zip(ARRAY_NAMES, all_arrays))
    arrays = to_value_systems(arrays, carrier_size=matrices[1].shape[0])
    step("to_value_systems")
    plan = engine.Plan(arrays)
    step("engine.Plan (static LU analysis)")
    return plan, metadata
