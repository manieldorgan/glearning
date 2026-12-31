import numpy as np
import pytest
from helpers import dirichlet_energy, randsym
from scipy import sparse as sp

from glearning import laplacian

###
### Direct Laplacian Checks
###


def test_laplacian_known_value(graph_case):
    if "L" not in graph_case:
        pytest.skip("no known Laplacian")
    assert laplacian(graph_case["W"]) == pytest.approx(graph_case["L"])


def test_laplacian_kills_constants(graph_case):
    W = graph_case["W"]
    assert laplacian(W) @ np.ones(len(W)) == pytest.approx(0)


def test_laplacian_sparse_matches_dense(graph_case):
    W = graph_case["W"]
    assert laplacian(W, sparse=True).toarray() == pytest.approx(laplacian(W))


def test_sparse_input_matches_dense_input(graph_case):
    W = graph_case["W"]
    assert laplacian(sp.csr_array(W)) == pytest.approx(laplacian(W))


def test_return_type_follows_sparse_flag(graph_case):
    W = graph_case["W"]
    for given in (W, sp.csr_array(W)):
        assert isinstance(laplacian(given), np.ndarray)
        assert isinstance(laplacian(given, sparse=True), sp.csr_array)


def test_input_not_modified(graph_case):
    W = graph_case["W"]
    W_original = W.copy()
    laplacian(W)
    laplacian(W, sparse=True)
    assert np.array_equal(W, W_original)


def test_not_square_raises():
    with pytest.raises(ValueError, match="square"):
        laplacian(np.ones((2, 3)))


###
### Dirichlet energy <--> (u^T)Lu comparison checks
###


def test_dirichlet_energy_known_value(graph_case):
    if "energy_check" not in graph_case:
        pytest.skip("no known energy")
    u, expected = graph_case["energy_check"]  # tuple unpacking
    assert dirichlet_energy(graph_case["W"], u) == pytest.approx(expected)


def test_dirichlet_energy_equals_quadratic_form(graph_case):
    rng = np.random.default_rng(0)
    W = graph_case["W"]
    u = rng.standard_normal((len(W),))
    assert dirichlet_energy(W, u) == pytest.approx(u @ laplacian(W) @ u)


def test_dirichlet_energy_random_symmetric():
    rng = np.random.default_rng(0)
    A = randsym(4, rng)
    u = rng.standard_normal(4)
    assert dirichlet_energy(A, u) == pytest.approx(u @ laplacian(A) @ u)
