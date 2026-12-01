"""Label switching & Hungarian matching.

K-Means numbers its clusters 0, 1, 2 arbitrarily – depending on the
initialization, "cluster 0" may be the Gentoos in one run and the Adelies in
the next. The *partition* is the same, only the names are permuted
("label switching").

To compare clusters with the true species we look for the permutation
cluster -> species with the most matches. That is an assignment problem,
solved exactly by the Hungarian algorithm.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def confusion(y_true: np.ndarray, labels: np.ndarray, k: int = 3) -> np.ndarray:
    """Matrix M[species, cluster] = number of penguins of that species in that cluster."""
    M = np.zeros((k, k), dtype=int)
    np.add.at(M, (y_true, labels), 1)
    return M


def hungarian_mapping(y_true: np.ndarray, labels: np.ndarray, k: int = 3) -> np.ndarray:
    """Returns ``mapping`` with mapping[cluster] = species index (maximum agreement)."""
    M = confusion(y_true, labels, k)
    species_idx, cluster_idx = linear_sum_assignment(-M)   # maximize
    mapping = np.empty(k, dtype=int)
    mapping[cluster_idx] = species_idx
    return mapping


def accuracy_after_matching(y_true: np.ndarray, labels: np.ndarray, k: int = 3) -> float:
    mapping = hungarian_mapping(y_true, labels, k)
    return float(np.mean(mapping[labels] == y_true))


def adjusted_rand_index(a: np.ndarray, b: np.ndarray) -> float:
    """ARI – compares two partitions, independent of how clusters are numbered."""
    from math import comb
    k_a, k_b = a.max() + 1, b.max() + 1
    M = np.zeros((k_a, k_b), dtype=int)
    np.add.at(M, (a, b), 1)
    sum_ij = sum(comb(int(v), 2) for v in M.ravel())
    sum_a = sum(comb(int(v), 2) for v in M.sum(axis=1))
    sum_b = sum(comb(int(v), 2) for v in M.sum(axis=0))
    expected = sum_a * sum_b / comb(len(a), 2)
    max_index = (sum_a + sum_b) / 2
    return float((sum_ij - expected) / (max_index - expected))
