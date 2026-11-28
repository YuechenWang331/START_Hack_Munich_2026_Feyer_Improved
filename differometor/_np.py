"""Small NumPy helpers that avoid np.unique / np.isin.

Since NumPy 2.3, np.unique imports numpy.ma on first use (several milliseconds of a cold first
run). The build only needs sorted unique integers and membership tests, done here directly.
"""
import numpy as np


def unique(values):
    """Sorted unique values of a flattened array (same result as np.unique for real numbers)."""
    values = np.sort(np.ravel(values))
    if values.size < 2:
        return values
    keep = np.empty(values.size, dtype=bool)
    keep[0] = True
    np.not_equal(values[1:], values[:-1], out=keep[1:])
    return values[keep]


def isin(values, test_values):
    """Boolean mask, same shape as `values`: element is in `test_values` (like np.isin)."""
    values = np.asarray(values)
    reference = unique(test_values)
    if reference.size == 0:
        return np.zeros(values.shape, dtype=bool)
    positions = np.minimum(np.searchsorted(reference, values), reference.size - 1)
    return reference[positions] == values
