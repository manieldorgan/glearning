import numpy as np
import pytest
from scipy import sparse as sp

from glearning import (
    build_graph,
    distances_from_neighbors,
    gaussian_weights,
    knn_distances,
    self_tuning_graph,
    symmetrize,
)


@pytest.fixture(scope="module")
def stages():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(250, 2))
    k = 3
    D = knn_distances(X, k)
    sigma = np.median(D.data)
    W_raw = gaussian_weights(D, sigma)
    W = symmetrize(W_raw)
    return {"X": X, "k": k, "D": D, "sigma": sigma, "W_raw": W_raw, "W": W}


def test_diag_sum(stages):
    assert np.all(stages["W"].diagonal() == pytest.approx(0.0))


def test_W_is_symmetric(stages):
    W = stages["W"]
    assert np.abs(W - W.T).max() == pytest.approx(0.0)


def test_exactly_knn_per_row(stages):
    assert np.all(np.diff(stages["D"].indptr) == stages["k"])


def test_min_neighbors(stages):
    W = stages["W"].copy()
    W.eliminate_zeros()
    assert bool(np.all(np.diff(W.indptr) >= stages["k"]))


def test_weights_make_sense(stages):
    W = stages["W"].copy()
    W.eliminate_zeros()
    assert np.all(W.data > 0) and np.all(W.data <= 1)


def test_per_row_sigma_matches_scalar(stages):
    D, sigma = stages["D"], stages["sigma"]
    per_row = np.full(D.shape[0], sigma)
    assert gaussian_weights(D, per_row).toarray() == pytest.approx(
        gaussian_weights(D, sigma).toarray()
    )


def test_symmetrize_mean_known_value():
    W = sp.csr_array(np.array([[0.0, 4.0], [2.0, 0.0]]))
    expected = np.array([[0.0, 3.0], [3.0, 0.0]])
    assert symmetrize(W, method="mean").toarray() == pytest.approx(expected)


# Rebuild the neighbor arrays in GraphLearning's layout, with each point as
# its own first neighbor, and check that the round trip gives D back
def test_distances_from_neighbors_round_trip(stages):
    D, k = stages["D"], stages["k"]
    n = D.shape[0]
    indices = np.hstack([np.arange(n)[:, None], D.indices.reshape(n, k)])
    distances = np.hstack([np.zeros((n, 1)), D.data.reshape(n, k)])
    rebuilt = distances_from_neighbors(indices, distances, k)
    assert rebuilt.toarray() == pytest.approx(D.toarray())


def test_distances_from_neighbors_keeps_nearest():
    indices = np.array([[0, 1, 2], [1, 0, 2], [2, 1, 0]])
    distances = np.array([[0.0, 1.0, 3.0], [0.0, 1.0, 2.0], [0.0, 2.0, 3.0]])
    D = distances_from_neighbors(indices, distances, 1)
    expected = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    assert D.toarray() == pytest.approx(expected)


def test_self_tuning_graph_is_symmetric_with_unit_scale(stages):
    W = self_tuning_graph(stages["D"])
    assert np.abs(W - W.T).max() == pytest.approx(0.0)
    assert np.all(W.diagonal() == 0)
    # The farthest kept neighbor has weight exp(-4) before symmetrizing, so
    # no symmetrized weight is below half of that
    assert W.data.min() >= np.exp(-4) / 2 - 1e-12


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda D: gaussian_weights(D, 0.0), "positive"),
        (lambda D: gaussian_weights(D, np.ones(3)), "one entry per row"),
        (lambda D: symmetrize(D, method="min"), "unknown method"),
    ],
    ids=["sigma_zero", "sigma_length", "method"],
)
def test_graph_invalid_input_raises(stages, call, message):
    with pytest.raises(ValueError, match=message):
        call(stages["D"])
