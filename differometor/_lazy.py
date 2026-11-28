"""Import JAX only when a JAX feature is actually used, so the NumPy engine runs without it."""
import importlib
import sys


class LazyModule:
    """Stands in for a module and imports it on first attribute access."""

    def __init__(self, name):
        self._name = name

    def __getattr__(self, attribute):
        return getattr(importlib.import_module(self._name), attribute)

    def __repr__(self):
        return f"<lazy module {self._name!r}>"


def is_jax_array(value):
    """True for a JAX array, without importing JAX when it has not been imported."""
    jax = sys.modules.get("jax")
    return jax is not None and isinstance(value, jax.Array)
