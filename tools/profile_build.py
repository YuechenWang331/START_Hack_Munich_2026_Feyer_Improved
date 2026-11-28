"""Break down the benchmark's setup phase (imports and build) with real JAX: python tools/profile_build.py"""
import os
import sys
import time

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "true"
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
marks = []
start = last = time.perf_counter()


def mark(label):
    global last
    now = time.perf_counter()
    marks.append((label, now - last))
    last = now


import numpy as np
mark("import numpy")
import jax
mark("import jax")
import jax.numpy as jnp
mark("import jax.numpy")
import differometor as df
mark("import differometor")
from differometor.setups import constrain_inter_grid_cell_spaces
jax.config.update("jax_enable_x64", True)
jax.devices("cpu")
mark("initialize backend")

import json
data = os.path.join(here, "examples", "data")
fixture = json.load(open(os.path.join(data, "uifo_800_3000.json")))
reference = json.load(open(os.path.join(data, "uifo_800_3000_test_data.json")))
mark("read inputs")
setup = df.Setup.from_data(fixture)
mark("Setup.from_data")
pairs = constrain_inter_grid_cell_spaces(setup.parameters, ["reflectivity", "tuning", "db", "angle", "power", "mass", "length"])
mark("constrain pairs")
parameters = jnp.asarray([0.0] * len(pairs), dtype=jnp.float64)
frequencies = jnp.asarray(reference["frequencies"], dtype=jnp.float64)
expected = jnp.asarray(reference["sensitivities"], dtype=jnp.float64)
mark("jnp.asarray of benchmark inputs")

from differometor.build import build, pairs_to_arrays, prepare_arrays, to_value_systems
from differometor import engine
sim = sys.modules["differometor.simulate"]
instructions, matrices, metadata = build(setup)
mark("build.build")
arrays_to_prepare, carrier_arrays, signal_arrays, noise_arrays = pairs_to_arrays(*instructions, pairs, [("f", "frequency")])
mark("build.pairs_to_arrays")
prepared = prepare_arrays(*arrays_to_prepare, np.asarray(frequencies), parameters=matrices[0])
mark("build.prepare_arrays")
arrays = dict(zip(sim._ARRAY_NAMES, (*prepared, *matrices, *carrier_arrays, *signal_arrays, *noise_arrays)))
arrays = to_value_systems(arrays, carrier_size=matrices[1].shape[0])
mark("build.to_value_systems")
plan = engine.Plan(arrays)
mark("engine.Plan (incl. static LU analysis)")

total = sum(seconds for _, seconds in marks)
width = max(len(label) for label, _ in marks)
for label, seconds in marks:
    print(f"{label:<{width}}  {seconds:8.4f} s")
print(f"{'total':<{width}}  {total:8.4f} s")

if "--profile" in sys.argv:
    import cProfile
    import pstats
    cProfile.run("df.run_build_step(setup, [('f', 'frequency')], frequencies, pairs)", "/tmp/build.prof")
    pstats.Stats("/tmp/build.prof").sort_stats("cumtime").print_stats(25)
