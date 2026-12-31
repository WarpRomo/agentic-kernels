"""The exact answer, and the inputs that tests and benchmark share."""

import numpy as np


def reference(matrix, vector):
    return matrix.astype(np.float64) @ vector.astype(np.float64)


def make(rows, columns, seed=0):
    random = np.random.default_rng(seed)
    matrix = random.standard_normal((rows, columns), dtype=np.float32)
    return matrix, random.standard_normal(columns, dtype=np.float32)


def error(out, matrix, vector):
    """The largest error, next to the size of what was added up. 32-bit sums give about 1e-6."""
    size = np.abs(matrix.astype(np.float64)) @ np.abs(vector.astype(np.float64))
    return float((np.abs(out - reference(matrix, vector)) / np.maximum(size, 1e-30)).max())
