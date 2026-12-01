"""Tests: own implementation vs. scikit-learn, plus sanity checks.

    pytest -q
"""
import numpy as np
import pytest

from src.data import load_penguins
from src.elbow import elbow_point, silhouette
from src.kmeans import KMeans, best_of_n, corner_init, kmeans_plusplus
from src.matching import accuracy_after_matching, adjusted_rand_index, hungarian_mapping


@pytest.fixture(scope="module")
def data():
    return load_penguins()


def test_data_loaded(data):
    assert data.X.shape == (342, 2)                    # 2 rows with NA dropped
    assert np.allclose(data.X.mean(axis=0), 0, atol=1e-12)
    assert np.allclose(data.X.std(axis=0), 1)
    assert np.allclose(data.to_mm(data.X), data.X_mm)


def test_matches_sklearn_with_same_init(data):
    sk = pytest.importorskip("sklearn.cluster")
    C0 = corner_init(data.X, 3)
    ours = KMeans(3, init=C0, tol=0).fit(data.X)
    ref = sk.KMeans(3, init=C0, n_init=1, algorithm="lloyd", tol=0).fit(data.X)
    assert np.allclose(np.sort(ours.centroids_, axis=0), np.sort(ref.cluster_centers_, axis=0), atol=1e-8)
    assert ours.inertia_ == pytest.approx(ref.inertia_, rel=1e-9)
    assert adjusted_rand_index(ours.labels_, ref.labels_) == pytest.approx(1.0)


def test_inertia_never_increases(data):
    m = KMeans(3, init="corner").fit(data.X)
    inert = [h.inertia for h in m.history]
    assert all(b <= a + 1e-9 for a, b in zip(inert, inert[1:]))


def test_corner_init_converges_slowly(data):
    """The deliberately bad initialization should take clearly longer."""
    slow = KMeans(3, init="corner").fit(data.X)
    fast = np.mean([KMeans(3, init="k-means++", random_state=s).fit(data.X).n_iter_ for s in range(10)])
    assert slow.n_iter_ >= 12
    assert slow.n_iter_ > fast


def test_kmeanspp_probabilities(data):
    rng = np.random.default_rng(0)
    C, steps = kmeans_plusplus(data.X, 3, rng, return_steps=True)
    assert C.shape == (3, 2)
    for st in steps[1:]:
        assert st.probs.sum() == pytest.approx(1.0)
        assert np.all(st.probs[st.chosen] == 0)        # already chosen points: p = 0


def test_hungarian_undoes_label_permutation(data):
    perm = np.array([2, 0, 1])
    labels = perm[data.y]                              # perfect clusters, wrongly numbered
    mapping = hungarian_mapping(data.y, labels)
    assert np.array_equal(mapping[labels], data.y)
    assert accuracy_after_matching(data.y, labels) == 1.0


def test_ari_matches_sklearn(data):
    metrics = pytest.importorskip("sklearn.metrics")
    m = best_of_n(data.X, 3)
    assert adjusted_rand_index(data.y, m.labels_) == pytest.approx(
        metrics.adjusted_rand_score(data.y, m.labels_))


def test_silhouette_matches_sklearn(data):
    metrics = pytest.importorskip("sklearn.metrics")
    m = best_of_n(data.X, 3)
    assert silhouette(data.X, m.labels_) == pytest.approx(metrics.silhouette_score(data.X, m.labels_))


def test_elbow_is_three(data):
    ks = np.arange(1, 11)
    inert = np.array([best_of_n(data.X, int(k)).inertia_ for k in ks])
    assert elbow_point(ks, inert) == 3


def test_known_result(data):
    m = best_of_n(data.X, 3)
    assert m.inertia_ == pytest.approx(186.92, abs=0.01)
    assert accuracy_after_matching(data.y, m.labels_) == pytest.approx(0.93, abs=0.005)
