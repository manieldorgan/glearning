import numpy as np
import pytest

from glearning import laplace_learning, laplacian, one_hot, poisson_learning

# The conjugate-gradient solver stops at a relative residual of 1e-10, and
# the small cases have condition numbers below 1e3, so its error is below
# 1e-7. The two direct solvers are far more accurate.
solve_tol = 1e-7


# A test that takes solver runs once for each way of solving
@pytest.fixture(
    params=[
        {"sparse": False},
        {"sparse": True, "method": "direct"},
        {"sparse": True, "method": "cg"},
    ],
    ids=["dense", "sparse_direct", "sparse_cg"],
)
def solver(request):
    return request.param


def _labeled_case(graph_case):
    if "labeled" not in graph_case:
        pytest.skip("no labeled indices")
    elif "y" not in graph_case:
        pytest.skip("no labels y")
    return graph_case["W"], graph_case["labeled"], graph_case["y"]


def _two_class_case(graph_case):
    W, labeled, y = _labeled_case(graph_case)
    if len(np.unique(y)) < 2:
        pytest.skip("needs labels from two classes")
    return W, labeled, y, one_hot(((y + 1) / 2).astype(int))


###
### One column of labels
###


def test_matches_u_expected(graph_case, solver):
    W, labeled, y = _labeled_case(graph_case)
    if "u_expected" not in graph_case:
        pytest.skip("no u_expected")
    u = laplace_learning(W, labeled, y, **solver)
    assert u == pytest.approx(graph_case["u_expected"], abs=solve_tol)


def test_labels_kept(graph_case, solver):
    W, labeled, y = _labeled_case(graph_case)
    assert np.array_equal(
        laplace_learning(W, labeled, y, **solver)[labeled], y
    )


def test_harmonic_at_unlabeled_nodes(graph_case, solver):
    W, labeled, y = _labeled_case(graph_case)
    unlabeled = np.setdiff1d(np.arange(len(W)), labeled)
    u = laplace_learning(W, labeled, y, **solver)
    assert (laplacian(W) @ u)[unlabeled] == pytest.approx(0, abs=solve_tol)


def test_confidence_makes_sense(graph_case, solver):
    W, labeled, y = _labeled_case(graph_case)
    u = laplace_learning(W, labeled, y, **solver)
    assert np.all(
        (u >= np.amin(y) - solve_tol) & (u <= np.amax(y) + solve_tol)
    )


# Renumbering the nodes must renumber the solution in the same way
def test_permutation_equivariance(graph_case, solver):
    W, labeled, y = _labeled_case(graph_case)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(W))  # new node i is old node perm[i]
    new_index = np.argsort(perm)
    u = laplace_learning(W, labeled, y, **solver)
    u_perm = laplace_learning(
        W[np.ix_(perm, perm)], new_index[labeled], y, **solver
    )
    assert u_perm == pytest.approx(u[perm], abs=solve_tol)


def test_sparse_matches_dense(graph_case, solver):
    W, labeled, y = _labeled_case(graph_case)
    u = laplace_learning(W, labeled, y, **solver)
    assert u == pytest.approx(laplace_learning(W, labeled, y), abs=solve_tol)


###
### One column per class
###


def test_two_classes_match_binary(graph_case, solver):
    W, labeled, y, Y = _two_class_case(graph_case)
    U = laplace_learning(W, labeled, Y, **solver)
    u = laplace_learning(W, labeled, y)
    assert U[:, 1] - U[:, 0] == pytest.approx(u, abs=solve_tol)


def test_class_scores_sum_to_one(graph_case, solver):
    W, labeled, _, Y = _two_class_case(graph_case)
    U = laplace_learning(W, labeled, Y, **solver)
    assert U.sum(axis=1) == pytest.approx(1.0, abs=solve_tol)
    assert np.all((U >= -solve_tol) & (U <= 1 + solve_tol))


def test_multiclass_labels_kept(graph_case, solver):
    W, labeled, _, Y = _two_class_case(graph_case)
    assert np.array_equal(
        laplace_learning(W, labeled, Y, **solver)[labeled], Y
    )


def test_multiclass_harmonic_at_unlabeled_nodes(graph_case, solver):
    W, labeled, _, Y = _two_class_case(graph_case)
    U = laplace_learning(W, labeled, Y, **solver)
    unlabeled = np.setdiff1d(np.arange(len(W)), labeled)
    assert (laplacian(W) @ U)[unlabeled] == pytest.approx(0, abs=solve_tol)


# Star graph: node 0 joined to leaves 1, 2, 3 by weights 1, 2, 3, and each
# leaf has its own class. The center is the weighted average of the leaves.
def test_three_classes_known_value(solver):
    W = np.zeros((4, 4))
    W[0, 1:] = W[1:, 0] = [1.0, 2.0, 3.0]
    U = laplace_learning(W, np.array([1, 2, 3]), one_hot([0, 1, 2]), **solver)
    assert U[0] == pytest.approx([1 / 6, 2 / 6, 3 / 6])
    assert np.argmax(U[0]) == 2


###
### Inputs
###


def test_inputs_not_modified(cases, solver):
    case = cases["triangles_0.1"]
    W, labeled, y = case["W"].copy(), case["labeled"].copy(), case["y"].copy()
    laplace_learning(W, labeled, y, **solver)
    assert np.array_equal(W, case["W"])
    assert np.array_equal(labeled, case["labeled"])
    assert np.array_equal(y, case["y"])


def test_unlabeled_component_raises(solver):
    W = np.zeros((4, 4))
    W[0, 1] = W[1, 0] = W[2, 3] = W[3, 2] = 1.0  # two separate edges
    with pytest.raises(ValueError, match="no labeled node"):
        laplace_learning(W, np.array([0]), np.array([1.0]), **solver)


@pytest.mark.parametrize(
    "labeled, y, kwargs, message",
    [
        ([0, 0], [1.0, -1.0], {}, "repeated"),
        ([0, 9], [1.0, -1.0], {}, "outside the graph"),
        ([0, 5], [1.0], {}, "one row per labeled node"),
        ([0, 5], [1.0, -1.0], {"method": "qr"}, "unknown method"),
    ],
    ids=["repeated", "out_of_range", "length", "method"],
)
def test_invalid_input_raises(cases, labeled, y, kwargs, message):
    W = cases["triangles_1"]["W"]
    with pytest.raises(ValueError, match=message):
        laplace_learning(W, np.array(labeled), np.array(y), **kwargs)


def test_one_hot():
    assert np.array_equal(one_hot([0, 2], 3), [[1, 0, 0], [0, 0, 1]])
    with pytest.raises(ValueError, match="n_classes"):
        one_hot([0, 3], 3)


###
### Poisson learning
###

poisson_methods = ["iteration", "cg"]


# The theory's normalization: the degree-weighted mean of every column is 0
@pytest.mark.parametrize("method", poisson_methods)
def test_poisson_degree_weighted_mean_zero(graph_case, method):
    W, labeled, _, Y = _two_class_case(graph_case)
    U = poisson_learning(W, labeled, Y, method=method)
    assert W.sum(axis=1) @ U == pytest.approx(0, abs=1e-10)


# The sources sum to 0 across classes at every node, so the scores do too
@pytest.mark.parametrize("method", poisson_methods)
def test_poisson_class_scores_sum_to_zero(graph_case, method):
    W, labeled, _, Y = _two_class_case(graph_case)
    U = poisson_learning(W, labeled, Y, method=method)
    assert U.sum(axis=1) == pytest.approx(0, abs=1e-10)


def test_poisson_cg_solves_the_equation(graph_case):
    W, labeled, _, Y = _two_class_case(graph_case)
    B = np.zeros((len(W), 2))
    B[labeled] = Y - Y.mean(axis=0)
    U = poisson_learning(W, labeled, Y, method="cg")
    assert laplacian(W) @ U == pytest.approx(B, abs=solve_tol)


# Run long enough, the iteration reaches the exact solution
def test_poisson_iteration_converges_to_cg(graph_case):
    W, labeled, _, Y = _two_class_case(graph_case)
    U = poisson_learning(W, labeled, Y, n_iter=5000)
    assert U == pytest.approx(
        poisson_learning(W, labeled, Y, method="cg"), abs=solve_tol
    )


def test_poisson_first_step_known_value(graph_case):
    W, labeled, _, Y = _two_class_case(graph_case)
    B = np.zeros((len(W), 2))
    B[labeled] = Y - Y.mean(axis=0)
    U = poisson_learning(W, labeled, Y, n_iter=1)
    assert U == pytest.approx(B / W.sum(axis=1)[:, None])


# Two nodes joined by weight 2, one label each. Worked out by hand:
# 2 * (u_0 - u_1) = 1/2 with u_0 = -u_1 gives u_0 = 1/8.
def test_poisson_two_nodes_known_value():
    W = np.array([[0.0, 2.0], [2.0, 0.0]])
    U = poisson_learning(W, np.array([0, 1]), one_hot([0, 1]), method="cg")
    assert U == pytest.approx(np.array([[1, -1], [-1, 1]]) / 8)


# Path 0 - 1 - 2 - 3 with labels at the ends. A flow of 1/2 crosses every
# edge, so u drops by 1/2 per step, and degrees (1, 2, 2, 1) fix the shift.
def test_poisson_path_known_value(cases):
    W = cases["path4"]["W"]
    U = poisson_learning(W, np.array([0, 3]), one_hot([0, 1]), method="cg")
    assert U[:, 0] == pytest.approx([0.75, 0.25, -0.25, -0.75])
    assert U[:, 1] == pytest.approx(-U[:, 0])


@pytest.mark.parametrize("method", poisson_methods)
def test_poisson_predicts_the_triangles(graph_case, method):
    W, labeled, _, Y = _two_class_case(graph_case)
    U = poisson_learning(W, labeled, Y, method=method)
    # node 0 is labeled +1 (class 1) and node 5 is labeled -1 (class 0)
    assert np.array_equal(np.argmax(U, axis=1), [1, 1, 1, 0, 0, 0])


def test_poisson_class_priors_rescale_columns(cases):
    W = cases["triangles_1"]["W"]
    labeled, Y = np.array([0, 1, 5]), one_hot([0, 0, 1])
    priors = np.array([0.5, 0.5])
    U = poisson_learning(W, labeled, Y)
    U_priors = poisson_learning(W, labeled, Y, class_priors=priors)
    assert U_priors == pytest.approx(U * (priors / np.array([2 / 3, 1 / 3])))


def test_poisson_inputs_not_modified(cases):
    case = cases["triangles_0.1"]
    W, labeled = case["W"].copy(), case["labeled"].copy()
    Y = one_hot([0, 1])
    Y_original = Y.copy()
    poisson_learning(W, labeled, Y)
    assert np.array_equal(W, case["W"])
    assert np.array_equal(labeled, case["labeled"])
    assert np.array_equal(Y, Y_original)


def test_poisson_disconnected_graph_raises():
    W = np.zeros((4, 4))
    W[0, 1] = W[1, 0] = W[2, 3] = W[3, 2] = 1.0  # two separate edges
    with pytest.raises(ValueError, match="connected graph"):
        poisson_learning(W, np.array([0, 2]), one_hot([0, 1]))


@pytest.mark.parametrize(
    "y, kwargs, message",
    [
        ([1.0, -1.0], {}, "one-hot"),
        ([[1.0, 0.0], [0.0, 1.0]], {"method": "qr"}, "unknown method"),
        ([[1.0, 0.0], [0.0, 1.0]], {"n_iter": -1}, "negative"),
        ([[1.0, 0.0], [0.0, 1.0]], {"class_priors": [1.0]}, "K positive"),
        (
            [[1.0, 0.0], [1.0, 0.0]],
            {"class_priors": [0.5, 0.5]},
            "every class",
        ),
    ],
    ids=["not_one_hot", "method", "n_iter", "priors_shape", "empty_class"],
)
def test_poisson_invalid_input_raises(cases, y, kwargs, message):
    W = cases["triangles_1"]["W"]
    with pytest.raises(ValueError, match=message):
        poisson_learning(W, np.array([0, 5]), np.array(y), **kwargs)
