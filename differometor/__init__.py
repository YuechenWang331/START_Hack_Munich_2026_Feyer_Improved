from differometor.setups import Setup
from differometor.components import power_detector, signal_detector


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
