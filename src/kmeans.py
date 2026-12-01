"""K-Means from scratch with NumPy (Lloyd's algorithm).

Every iteration is stored in ``history`` so the animation can replay the
algorithm step by step. This keeps the algorithm and the visualization
cleanly separated.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def squared_distances(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances, shape (n_points, n_centroids)."""
    return ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)


def inertia(X: np.ndarray, C: np.ndarray, labels: np.ndarray) -> float:
    """Sum of squared distances of each point to its centroid (WCSS)."""
    return float(((X - C[labels]) ** 2).sum())


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------
@dataclass
class PlusPlusStep:
    """One step of the k-means++ initialization (used by the demo animation)."""
    chosen: list[int]                 # indices of the centers chosen so far
    probs: np.ndarray | None          # selection probability per point (None in step 1)
    next_idx: int                     # index of the point picked in this step


def kmeans_plusplus(X: np.ndarray, k: int, rng: np.random.Generator,
                    return_steps: bool = False):
    """k-means++ (Arthur & Vassilvitskii, 2007).

    1. First center: uniformly at random.
    2. Every further center with probability proportional to D(x)²,
       the squared distance to the nearest center chosen so far.
    """
    n = len(X)
    first = int(rng.integers(n))
    chosen = [first]
    steps = [PlusPlusStep(chosen=[], probs=None, next_idx=first)]
    for _ in range(1, k):
        d2 = squared_distances(X, X[chosen]).min(axis=1)
        probs = d2 / d2.sum()
        nxt = int(rng.choice(n, p=probs))
        steps.append(PlusPlusStep(chosen=list(chosen), probs=probs, next_idx=nxt))
        chosen.append(nxt)
    C = X[chosen].copy()
    return (C, steps) if return_steps else C


def random_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Classic: k random data points as starting centers."""
    return X[rng.choice(len(X), size=k, replace=False)].copy()


def corner_init(X: np.ndarray, k: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """Deliberately bad initialization: all centers packed into one corner.

    Picks the k points closest to the corner (min x, min y) – short, shallow
    bills, an almost empty region. The centers have to travel far and push
    each other through the point cloud, so on the penguin data the algorithm
    needs 14 iterations instead of the typical 4–10.
    """
    corner = np.array([X[:, 0].min(), X[:, 1].min()])
    idx = np.argsort(((X - corner) ** 2).sum(axis=1))[:k]
    return X[idx].copy()


INIT_METHODS = {"k-means++": kmeans_plusplus, "random": random_init, "corner": corner_init}


# ---------------------------------------------------------------------------
# K-Means
# ---------------------------------------------------------------------------
@dataclass
class Iteration:
    """State of one Lloyd iteration."""
    centroids_before: np.ndarray   # centers at the start of the iteration
    labels: np.ndarray             # assignment step result
    centroids_after: np.ndarray    # new centers (update step)
    inertia: float                 # WCSS after the assignment step
    shift: float                   # largest distance any center moved


@dataclass
class KMeans:
    n_clusters: int = 3
    init: str | np.ndarray = "k-means++"
    max_iter: int = 100
    tol: float = 1e-6
    random_state: int | None = None

    centroids_: np.ndarray | None = field(default=None, init=False)
    labels_: np.ndarray | None = field(default=None, init=False)
    inertia_: float | None = field(default=None, init=False)
    n_iter_: int = field(default=0, init=False)
    history: list[Iteration] = field(default_factory=list, init=False)

    def _initial_centroids(self, X: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.random_state)
        if isinstance(self.init, np.ndarray):
            C = np.asarray(self.init, dtype=float).copy()
            if C.shape != (self.n_clusters, X.shape[1]):
                raise ValueError(f"init must have shape {(self.n_clusters, X.shape[1])}, got {C.shape}")
            return C
        if self.init not in INIT_METHODS:
            raise ValueError(f"Unknown init method {self.init!r}; allowed: {list(INIT_METHODS)}")
        return INIT_METHODS[self.init](X, self.n_clusters, rng)

    def fit(self, X: np.ndarray) -> "KMeans":
        X = np.asarray(X, dtype=float)
        C = self._initial_centroids(X)
        self.history = []

        for it in range(1, self.max_iter + 1):
            # 1) Assignment: every point goes to its nearest center
            labels = squared_distances(X, C).argmin(axis=1)
            wcss = inertia(X, C, labels)

            # 2) Update: center = mean of its points
            C_new = C.copy()
            for j in range(self.n_clusters):
                members = X[labels == j]
                if len(members):            # empty cluster: center stays put
                    C_new[j] = members.mean(axis=0)

            shift = float(np.sqrt(((C_new - C) ** 2).sum(axis=1)).max())
            self.history.append(Iteration(C.copy(), labels.copy(), C_new.copy(), wcss, shift))
            C = C_new
            if shift <= self.tol:
                break

        self.centroids_ = C
        self.labels_ = squared_distances(X, C).argmin(axis=1)
        self.inertia_ = inertia(X, C, self.labels_)
        self.n_iter_ = it
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return squared_distances(np.asarray(X, dtype=float), self.centroids_).argmin(axis=1)


def best_of_n(X: np.ndarray, k: int, n_init: int = 10, seed: int = 0) -> KMeans:
    """Several k-means++ runs; the one with the lowest inertia wins."""
    runs = [KMeans(k, init="k-means++", random_state=seed + i).fit(X) for i in range(n_init)]
    return min(runs, key=lambda m: m.inertia_)
