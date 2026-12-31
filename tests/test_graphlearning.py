"""Validation of glearning against GraphLearning (github.com/jwcalder/GraphLearning).

Skipped when GraphLearning is not installed.
"""

import numpy as np
import pytest
from scipy import sparse as sp
from scipy.sparse import csgraph
from sklearn.datasets import load_digits, make_moons

from glearning import (
    build_graph,
    distances_from_neighbors,
    gaussian_weights,
    knn_distances,
    laplace_learning,
    laplacian,
    one_hot,
    poisson_learning,
    self_tuning_graph,
    symmetrize,
)

gl = pytest.importorskip("graphlearning")

seed = 0
k_search = 5  # neighbors in the graph-construction tests
k_graph = 10  # neighbors in the solver tests
rates = (1, 2, 5)  # labels per class
n_trials = 3
methods = ["direct", "cg"]

# GraphLearning solves Laplace learning by conjugate gradients on the
# Jacobi-preconditioned system, stopping at a residual of cg_tol. The error
# in u is at most cg_tol / lambda_min, so u_tol allows lambda_min >= 1e-4.
# If a comparison fails, check lambda_min before loosening u_tol.
cg_tol = 1e-10
u_tol = 1e-6
tie = 10 * u_tol  # scores closer than this are too close to compare


###
### Graph construction
###


# 2-D points, so that GraphLearning's k-d tree search is exact. Above 5
# dimensions its default search (Annoy) is approximate.
@pytest.fixture(scope="module")
def points():
    rng = np.random.default_rng(seed)
    return rng.normal(size=(250, 2))


def test_knn_distances_match(points):
    n = len(points)
    # GraphLearning counts the point itself as its first neighbor
    ind, dist = gl.weightmatrix.knnsearch(
        points, k_search + 1, method="kdtree"
    )
    rows = np.repeat(np.arange(n), k_search)
    D_gl = sp.csr_array(
        (dist[:, 1:].ravel(), (rows, ind[:, 1:].ravel())), shape=(n, n)
    )
    assert knn_distances(points, k_search).toarray() == pytest.approx(
        D_gl.toarray()
    )


def test_symmetrize_matches(points):
    # kernel="distance" stores distances and symmetrizes by the maximum
    D_gl = gl.weightmatrix.knn(points, k_search, kernel="distance")
    D = symmetrize(knn_distances(points, k_search))
    assert D.toarray() == pytest.approx(D_gl.toarray())


def test_gaussian_weights_match_self_tuning_kernel(points):
    # GraphLearning's kernel is exp(-4 d**2 / d_k**2), with d_k the distance
    # from the row's point to its k-th neighbor. Dividing each row by d_k
    # turns it into exp(-(d / sigma)**2) with sigma = 1/2.
    D = knn_distances(points, k_search)
    per_row = D.data.reshape(-1, k_search)  # exactly k entries in every row
    D_scaled = D.copy()
    D_scaled.data = (per_row / per_row.max(axis=1, keepdims=True)).ravel()
    W_gl = gl.weightmatrix.knn(points, k_search, symmetrize=False)
    assert gaussian_weights(D_scaled, 0.5).toarray() == pytest.approx(
        W_gl.toarray()
    )


def test_build_graph_matches(points):
    # GraphLearning has no global-sigma kernel, so build the expected matrix
    # from its neighbor search and its symmetrized distances
    _, dist = gl.weightmatrix.knnsearch(points, k_search + 1, method="kdtree")
    sigma = np.median(dist[:, 1:])
    D_gl = gl.weightmatrix.knn(points, k_search, kernel="distance").toarray()
    expected = np.where(D_gl > 0, np.exp(-((D_gl / sigma) ** 2)), 0.0)
    assert build_graph(points, k_search).toarray() == pytest.approx(expected)


###
### Laplacian
###


def _moons():
    return make_moons(n_samples=500, noise=0.1, random_state=seed)


# Real data that ships with scikit-learn: 8x8 digit images, 4 against 9
def _digits():
    X, digit = load_digits(return_X_y=True)
    keep = (digit == 4) | (digit == 9)
    return X[keep], (digit[keep] == 9).astype(int)


DATASETS = {"moons": _moons, "digits_4_vs_9": _digits}


# A test that takes knn_graph runs once per dataset. Classes are 0 and 1.
@pytest.fixture(scope="module", params=list(DATASETS))
def knn_graph(request):
    X, classes = DATASETS[request.param]()
    W = build_graph(X, k_graph)
    W.eliminate_zeros()
    return W, classes


# Digits 0, 1, and 2: three classes on real data
@pytest.fixture(scope="module")
def three_class_graph():
    X, classes = load_digits(n_class=3, return_X_y=True)
    W = build_graph(X, k_graph)
    W.eliminate_zeros()
    return W, classes


def test_laplacian_matches_small_cases(graph_case):
    W = graph_case["W"]
    L_gl = gl.graph(W).laplacian().toarray()
    assert laplacian(W) == pytest.approx(L_gl)
    assert laplacian(W, sparse=True).toarray() == pytest.approx(L_gl)


def test_laplacian_matches_knn_graphs(knn_graph):
    W, _ = knn_graph
    L_gl = gl.graph(W).laplacian().toarray()
    assert laplacian(W) == pytest.approx(L_gl)
    assert laplacian(W, sparse=True).toarray() == pytest.approx(L_gl)


###
### Laplace learning
###


# GraphLearning takes classes 0, ..., K-1 and returns one column per class,
# with rows summing to 1. For two classes, glearning's solution with
# y = -1 or +1 is u = U[:, 1] - U[:, 0], because the solution is linear in
# the labels.
def _gl_laplace(W, labeled, classes):
    model = gl.ssl.laplace(W, tol=cg_tol)
    U = model.fit(labeled, classes)
    return U, model.predict()


# n_per_class labels from each class, plus one in every connected component
# that would otherwise have none (the system is singular without it)
def _pick_labels(W, classes, n_per_class, rng):
    labeled = np.concatenate(
        [
            rng.choice(
                np.where(classes == c)[0], size=n_per_class, replace=False
            )
            for c in np.unique(classes)
        ]
    )
    _, comp = csgraph.connected_components(W, directed=False)
    missing = np.setdiff1d(np.unique(comp), comp[labeled])
    extra = [rng.choice(np.where(comp == c)[0]) for c in missing]
    return np.concatenate([labeled, np.array(extra, dtype=int)])


def _compare_laplace(W, classes, labeled):
    y = 2.0 * classes[labeled] - 1
    u = laplace_learning(W, labeled, y)
    U, pred_gl = _gl_laplace(W, labeled, classes[labeled])

    assert u == pytest.approx(U[:, 1] - U[:, 0], abs=u_tol)

    # Same predictions wherever u is clearly on one side of 0
    decided = np.abs(u) > tie
    assert np.array_equal(u[decided] > 0, pred_gl[decided] == 1)

    # Same accuracy on unlabeled nodes, up to the undecided ones
    unlabeled = np.ones(len(classes), dtype=bool)
    unlabeled[labeled] = False
    acc = 100 * np.mean((u[unlabeled] > 0) == (classes[unlabeled] == 1))
    acc_gl = gl.ssl.ssl_accuracy(pred_gl, classes, labeled)
    slack = 100 * np.sum(~decided & unlabeled) / unlabeled.sum()
    assert abs(acc - acc_gl) <= slack + 1e-9


def test_laplace_learning_matches_small_cases(graph_case):
    if "y" not in graph_case or len(np.unique(graph_case["y"])) < 2:
        pytest.skip("needs labels from two classes")
    W, labeled, y = graph_case["W"], graph_case["labeled"], graph_case["y"]
    U, _ = _gl_laplace(W, labeled, ((y + 1) / 2).astype(int))
    u = laplace_learning(W, labeled, y)
    assert u == pytest.approx(U[:, 1] - U[:, 0], abs=u_tol)


@pytest.mark.parametrize("trial", range(n_trials))
@pytest.mark.parametrize("n_per_class", rates)
def test_laplace_learning_matches_knn_graphs(knn_graph, n_per_class, trial):
    W, classes = knn_graph
    rng = np.random.default_rng(seed).spawn(n_trials)[trial]
    _compare_laplace(W, classes, _pick_labels(W, classes, n_per_class, rng))


# MNIST 4 against 9, 500 images of each. Downloads MNIST on first use.
@pytest.mark.slow
def test_laplace_learning_matches_mnist_subset():
    try:
        X, digit = gl.datasets.load("mnist")
    except (Exception, SystemExit) as error:  # GraphLearning exits on failure
        pytest.skip(f"could not load MNIST: {error}")
    rng = np.random.default_rng(seed)
    keep = np.concatenate(
        [
            rng.choice(np.where(digit == d)[0], size=500, replace=False)
            for d in (4, 9)
        ]
    )
    W = build_graph(X[keep].astype(np.float64), k_graph)
    W.eliminate_zeros()
    classes = (digit[keep] == 9).astype(int)
    _compare_laplace(W, classes, _pick_labels(W, classes, 5, rng))


###
### Sparse solver and multiclass
###


@pytest.mark.parametrize("method", methods)
def test_sparse_binary_laplace_matches(knn_graph, method):
    W, classes = knn_graph
    rng = np.random.default_rng(seed)
    labeled = _pick_labels(W, classes, 2, rng)
    u = laplace_learning(
        W, labeled, 2.0 * classes[labeled] - 1, sparse=True, method=method
    )
    U_gl, _ = _gl_laplace(W, labeled, classes[labeled])
    assert u == pytest.approx(U_gl[:, 1] - U_gl[:, 0], abs=u_tol)


@pytest.mark.parametrize("method", methods)
@pytest.mark.parametrize("n_per_class", rates)
def test_multiclass_laplace_matches(three_class_graph, n_per_class, method):
    W, classes = three_class_graph
    rng = np.random.default_rng(seed)
    labeled = _pick_labels(W, classes, n_per_class, rng)
    U = laplace_learning(
        W, labeled, one_hot(classes[labeled], 3), sparse=True, method=method
    )
    U_gl, pred_gl = _gl_laplace(W, labeled, classes[labeled])

    assert U == pytest.approx(U_gl, abs=u_tol)
    assert U.sum(axis=1) == pytest.approx(1.0, abs=u_tol)

    # Same predictions wherever the top two scores are clearly apart
    top_two = np.sort(U, axis=1)[:, -2:]
    decided = top_two[:, 1] - top_two[:, 0] > tie
    assert np.array_equal(np.argmax(U, axis=1)[decided], pred_gl[decided])


###
### Poisson learning
###


# Digits 3, 5, and 8: three classes that are hard to tell apart
def _digits_3_5_8():
    X, digit = load_digits(return_X_y=True)
    keep = np.isin(digit, (3, 5, 8))
    return X[keep], digit[keep]


POISSON_DATASETS = {**DATASETS, "digits_3_5_8": _digits_3_5_8}


# Largest connected component of each k-NN graph, with classes renumbered
# from 0
@pytest.fixture(scope="module", params=list(POISSON_DATASETS))
def connected_graph(request):
    X, classes = POISSON_DATASETS[request.param]()
    W = build_graph(X, k_graph)
    W.eliminate_zeros()
    _, comp = csgraph.connected_components(W, directed=False)
    keep = comp == np.argmax(np.bincount(comp))
    _, classes = np.unique(classes[keep], return_inverse=True)
    if classes.max() < 1:
        pytest.skip("largest component has one class")
    return W[keep][:, keep], classes


def _gl_poisson(W, labeled, classes, solver):
    model = gl.ssl.poisson(W, solver=solver, tol=cg_tol)
    U = model.fit(labeled, classes)
    return U, model.predict()


def _same_predictions(U, pred_gl):
    top_two = np.sort(U, axis=1)[:, -2:]
    decided = top_two[:, 1] - top_two[:, 0] > tie
    return np.array_equal(np.argmax(U, axis=1)[decided], pred_gl[decided])


# Both run the same iteration with the same stopping rule, so they take the
# same number of steps and differ only by rounding
@pytest.mark.parametrize("n_per_class", rates)
def test_poisson_iteration_matches(connected_graph, n_per_class):
    W, classes = connected_graph
    rng = np.random.default_rng(seed)
    labeled = _pick_labels(W, classes, n_per_class, rng)
    U = poisson_learning(W, labeled, one_hot(classes[labeled]))
    U_gl, pred_gl = _gl_poisson(
        W, labeled, classes[labeled], "gradient_descent"
    )
    assert U == pytest.approx(U_gl, abs=1e-10)
    assert _same_predictions(U, pred_gl)


# GraphLearning solves the normalized system from a zero start, which gives
# the same degree-weighted-mean-zero solution
@pytest.mark.parametrize("n_per_class", rates)
def test_poisson_cg_matches(connected_graph, n_per_class):
    W, classes = connected_graph
    rng = np.random.default_rng(seed)
    labeled = _pick_labels(W, classes, n_per_class, rng)
    U = poisson_learning(W, labeled, one_hot(classes[labeled]), method="cg")
    U_gl, pred_gl = _gl_poisson(
        W, labeled, classes[labeled], "conjugate_gradient"
    )
    assert U == pytest.approx(U_gl, abs=u_tol)
    assert _same_predictions(U, pred_gl)


# The default GraphLearning graph, built from our own neighbor search
def test_self_tuning_graph_matches(points):
    W = self_tuning_graph(knn_distances(points, k_search))
    W_gl = gl.weightmatrix.knn(points, k_search)
    assert W.toarray() == pytest.approx(W_gl.toarray())


# The path experiment 04 takes: GraphLearning's neighbor arrays, which hold
# more neighbors than are used, turned into its graph
def test_graph_from_neighbor_arrays_matches(points):
    indices, distances = gl.weightmatrix.knnsearch(points, 30, method="kdtree")
    W = self_tuning_graph(
        distances_from_neighbors(indices, distances, k_search)
    )
    W_gl = gl.weightmatrix.knn(None, k_search, knn_data=(indices, distances))
    assert W.toarray() == pytest.approx(W_gl.toarray())
