import os as _os

# The programs XLA compiles here are a few custom calls and small elementwise readouts (the
# physics runs in host code), so its most expensive backend optimisation passes cost more
# compile time than they can save. These flags only take effect if the JAX CPU backend has not
# been initialised yet; they do not change results. Set DIFFEROMETOR_KEEP_XLA_FLAGS=1 to opt out.
if _os.environ.get("DIFFEROMETOR_KEEP_XLA_FLAGS") != "1":
    _flags = _os.environ.get("XLA_FLAGS", "")
    for _flag in ("--xla_backend_optimization_level=0", "--xla_llvm_disable_expensive_passes=true",
                  "--xla_cpu_use_fusion_emitters=false"):
        if _flag.split("=")[0] not in _flags:
            _flags = (_flags + " " + _flag).strip()
    _os.environ["XLA_FLAGS"] = _flags

from differometor.setups import Setup
from differometor.detectors import power_detector, signal_detector


_SIMULATE_NAMES = ("run", "run_build_step", "run_simulation_step", "simulate", "run_setups")


def __getattr__(name):
    # The JAX entry points import JAX; load them only when used, so the NumPy engine
    # (differometor.plan / differometor.engine) runs without importing JAX at all.
    if name in _SIMULATE_NAMES:
        import importlib
        module = importlib.import_module("differometor.simulate")
        # Importing the submodule binds `differometor.simulate` to the module; rebind the
        # public names to the functions, as the eager import used to.
        for public in _SIMULATE_NAMES:
            globals()[public] = getattr(module, public)
        return globals()[name]
    # Plotting pulls in Plotly, which simulations never need. Import it only when
    # `differometor.visualize_setup` is first used (PEP 562 module __getattr__).
    if name == "visualize_setup":
        from differometor.plot import visualize_setup
        return visualize_setup
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
