"""Solve graph-based semi-supervised learning problems."""

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse as sp
from scipy.sparse import csgraph
from scipy.sparse.linalg import splu

from glearning.laplacians import laplacian


def one_hot(
    classes: ArrayLike, n_classes: int | None = None
) -> NDArray[np.floating]:
    """One-hot encode integer class labels.

    Parameters
    ----------
    classes : array_like of int, shape (m,)
        Class of each labeled node, from 0 to ``n_classes - 1``.
    n_classes : int, optional
        Number of classes K. If None, uses ``classes.max() + 1``.

    Returns
    -------
    Y : ndarray, shape (m, K)
        ``Y[i, c]`` is 1 if node ``i`` has class ``c``, and 0 otherwise.

    Raises
    ------
    ValueError
        If `classes` is not a 1-D integer array, or has a value outside
        ``0, ..., n_classes - 1``.
    """
    classes = np.array(classes)
    if classes.ndim != 1 or not np.issubdtype(classes.dtype, np.integer):
        raise ValueError("classes must be a 1-D integer array")
    if n_classes is None:
        n_classes = int(classes.max()) + 1
    if classes.min() < 0 or classes.max() >= n_classes:
        raise ValueError("classes must lie in 0, ..., n_classes - 1")
    Y = np.zeros((classes.size, n_classes))
    Y[np.arange(classes.size), classes] = 1.0
    return Y


def check_labeled_components(
    W: ArrayLike | sp.sparray, labeled: ArrayLike
) -> None:
    """Check that every connected component of the graph has a labeled node.

    Laplace learning has no unique solution otherwise.

    Parameters
    ----------
    W : array_like or sparse array, shape (n, n)
        Symmetric weight matrix. Stored zeros are not counted as edges.
        `W` is not modified.
    labeled : array_like of int, shape (m,)
        Indices of the labeled nodes.

    Raises
    ------
    ValueError
        If some connected component has no labeled node.
    """
    W = sp.csr_array(W, copy=True)
    W.eliminate_zeros()  # csgraph treats stored zeros as edges
    n_comp, comp = csgraph.connected_components(W, directed=False)
    covered = np.zeros(n_comp, dtype=bool)
    covered[comp[np.array(labeled)]] = True
    if not covered.all():
        raise ValueError(
            f"{np.sum(~covered)} of {n_comp} connected components have "
            "no labeled node"
        )


def _check_labels(n, labeled, y):
    """Validate labeled indices and label values, and return them as arrays.

    Parameters
    ----------
    n : int
        Number of nodes in the graph.
    labeled : array_like of int, shape (m,)
        Indices of the labeled nodes.
    y : array_like, shape (m,) or (m, K)
        Label values for ``labeled``.

    Returns
    -------
    labeled : ndarray of int, shape (m,)
    y : ndarray of float64, shape (m,) or (m, K)

    Raises
    ------
    ValueError
        If `labeled` is not a 1-D integer array of distinct indices in
        ``0, ..., n - 1``, or `y` is not 1-D or 2-D with one row per index.
    """
    labeled = np.array(labeled)
    y = np.array(y, dtype=np.float64)
    if labeled.ndim != 1 or not np.issubdtype(labeled.dtype, np.integer):
        raise ValueError("labeled must be a 1-D integer array")
    if labeled.size and (labeled.min() < 0 or labeled.max() >= n):
        raise ValueError("labeled has an index outside the graph")
    if np.unique(labeled).size != labeled.size:
        raise ValueError("labeled has repeated indices")
    if y.ndim not in (1, 2) or y.shape[0] != labeled.size:
        raise ValueError("y must have one row per labeled node")
    return labeled, y


def laplace_learning(
    W: ArrayLike | sp.sparray,
    labeled: NDArray[np.integer],
    y: NDArray[np.floating],
    *,
    sparse: bool = False,
    method: Literal["direct", "cg"] = "direct",
    tol: float = 1e-10,
    max_iter: int | None = None,
) -> NDArray[np.floating]:
    """Laplace learning: harmonic extension of labels over a graph.

    Finds the ``u`` that minimizes the Dirichlet energy ``u @ L @ u`` subject
    to ``u[labeled] = y``, where ``L = D - W``, by solving
    ``L_UU u_U = -L_Ul y`` on the unlabeled nodes ``U``. All K columns of
    `y` are solved together.

    Parameters
    ----------
    W : array_like or sparse array, shape (n, n)
        Symmetric nonnegative weight matrix, dense or sparse. `W` is not
        modified.
    labeled : ndarray of int, shape (m,)
        Indices of the labeled nodes, without repeats.
    y : ndarray, shape (m,) or (m, K)
        Label values for ``labeled``, in the same order. For two classes use
        -1 and +1 and predict with ``np.sign(u)``. For K classes pass
        ``one_hot(classes)`` and predict with ``np.argmax(u, axis=1)``.
    sparse : bool, default False
        If False, build a dense Laplacian and solve with
        ``numpy.linalg.solve``, so memory and time scale as ``n**2`` and
        ``n**3``. If True, keep everything sparse and solve with `method`.
    method : {"direct", "cg"}, default "direct"
        Used only when `sparse` is True. "direct" factors ``L_UU`` once with
        ``scipy.sparse.linalg.splu``. "cg" runs conjugate gradients with a
        diagonal preconditioner, which needs far less memory on large graphs.
    tol : float, default 1e-10
        For "cg", stop when every column's residual norm is at most `tol`
        times the norm of its right-hand side.
    max_iter : int, optional
        For "cg", the largest number of iterations. Defaults to the number
        of unlabeled nodes.

    Returns
    -------
    u : ndarray, shape (n,) or (n, K)
        Solution on all nodes, with ``u[labeled] == y``. At each unlabeled
        node, ``u`` is the weighted average of its neighbors' values. With
        one-hot `y`, every row sums to 1.

    Raises
    ------
    ValueError
        If `labeled` or `y` is malformed, `method` is unknown, or some
        connected component of the graph has no labeled node.
    RuntimeError
        If "cg" does not reach `tol` within `max_iter` iterations.

    Notes
    -----
    When the weights span many orders of magnitude, ``L_UU`` can be too
    ill-conditioned for float64 to give a meaningful answer.
    """
    if method not in ("direct", "cg"):
        raise ValueError(f"unknown method {method!r}")
    if not sp.issparse(W):
        W = np.array(W, dtype=np.float64)
    n = W.shape[0]
    labeled, y = _check_labels(n, labeled, y)
    check_labeled_components(W, labeled)

    unlabeled = np.setdiff1d(np.arange(n), labeled)
    L = laplacian(W, sparse=sparse)
    if sparse:
        Luu = L[unlabeled][:, unlabeled]
        Lul = L[unlabeled][:, labeled]
    else:
        Luu = L[np.ix_(unlabeled, unlabeled)]
        Lul = L[np.ix_(unlabeled, labeled)]
    Y = y.reshape(labeled.size, -1)
    B = -(Lul @ Y)

    if not sparse:
        Uu = np.linalg.solve(Luu, B)
    elif method == "direct":
        Uu = splu(Luu.tocsc()).solve(B)
    else:
        Uu, _ = conjugate_gradient(Luu, B, Luu.diagonal(), tol, max_iter)

    U = np.empty((n, Y.shape[1]))
    U[labeled] = Y
    U[unlabeled] = Uu
    return U.reshape((n,) + y.shape[1:])


def conjugate_gradient(
    A: sp.sparray,
    B: NDArray[np.floating],
    diagonal: NDArray[np.floating],
    tol: float = 1e-10,
    max_iter: int | None = None,
) -> tuple[NDArray[np.floating], int]:
    """Solve ``A X = B`` by preconditioned conjugate gradients.

    Every column of `B` is a separate system. The columns are advanced
    together, so each iteration costs one product with `A`.

    Parameters
    ----------
    A : sparse array, shape (p, p)
        Symmetric positive definite matrix.
    B : ndarray, shape (p, K)
        Right-hand sides.
    diagonal : ndarray, shape (p,)
        Diagonal of `A`, used as the preconditioner.
    tol : float, default 1e-10
        Stop when every column's residual norm is at most `tol` times the
        norm of its right-hand side.
    max_iter : int, optional
        Largest number of iterations. Defaults to ``10 * p``.

    Returns
    -------
    X : ndarray, shape (p, K)
        Approximate solution.
    iterations : int
        Number of iterations taken, which is the count needed by the
        slowest column.

    Raises
    ------
    RuntimeError
        If some column has not converged after `max_iter` iterations.
    """
    if max_iter is None:
        max_iter = 10 * A.shape[0]
    inverse = 1.0 / diagonal[:, None]
    target = tol * np.linalg.norm(B, axis=0)
    X = np.zeros_like(B)
    R = B.copy()
    Z = inverse * R
    P = Z.copy()
    rz = np.sum(R * Z, axis=0)
    for iteration in range(max_iter + 1):
        if np.all(np.linalg.norm(R, axis=0) <= target):
            return X, iteration
        AP = A @ P
        curvature = np.sum(P * AP, axis=0)
        # A column that has converged exactly has rz = curvature = 0
        alpha = np.divide(
            rz, curvature, out=np.zeros_like(rz), where=curvature > 0
        )
        X += alpha * P
        R -= alpha * AP
        Z = inverse * R
        rz_new = np.sum(R * Z, axis=0)
        beta = np.divide(rz_new, rz, out=np.zeros_like(rz), where=rz > 0)
        P = Z + beta * P
        rz = rz_new
    raise RuntimeError(
        f"conjugate gradients did not converge in {max_iter} iterations"
    )


def poisson_learning(
    W: ArrayLike | sp.sparray,
    labeled: NDArray[np.integer],
    y: NDArray[np.floating],
    *,
    class_priors: ArrayLike | None = None,
    method: Literal["iteration", "cg"] = "iteration",
    n_iter: int | None = None,
    min_iter: int = 50,
    max_iter: int = 1000,
    tol: float = 1e-10,
) -> NDArray[np.floating]:
    """Poisson learning: labels act as sources in a graph Poisson equation.

    Solves ``L U = B`` with ``L = D - W``, where ``B`` is zero except at the
    labeled nodes and ``B[labeled] = y - y.mean(axis=0)``. Unlike Laplace
    learning, the values at the labeled nodes are not fixed. The solution is
    normalized so that ``degrees @ U == 0``.

    Parameters
    ----------
    W : array_like or sparse array, shape (n, n)
        Symmetric nonnegative weight matrix of a connected graph. Self-loops
        are ignored. `W` is not modified.
    labeled : ndarray of int, shape (m,)
        Indices of the labeled nodes, without repeats.
    y : ndarray, shape (m, K)
        One-hot labels for ``labeled``, for example ``one_hot(classes)``.
    class_priors : array_like, shape (K,), optional
        Fraction of all nodes in each class. If given, column ``c`` of the
        result is multiplied by ``class_priors[c] / y.mean(axis=0)[c]``.
    method : {"iteration", "cg"}, default "iteration"
        "iteration" runs ``U <- U + D^-1 (B - L U)`` from ``U = 0``, which
        is the algorithm of Calder et al. (2020), and stops early (see
        `n_iter`). "cg" solves the equation to tolerance `tol` by conjugate
        gradients.
    n_iter : int, optional
        For "iteration", the exact number of steps. If None, stop when a
        random walk started from the labeled nodes is within ``1 / n`` of
        its stationary distribution in the maximum norm, with at least
        `min_iter` and at most `max_iter` steps.
    min_iter, max_iter : int, default 50 and 1000
        Bounds on the number of steps when `n_iter` is None. These are the
        values GraphLearning uses.
    tol : float, default 1e-10
        For "cg", the relative residual at which each column has converged.

    Returns
    -------
    U : ndarray, shape (n, K)
        Class scores on all nodes. Predict with ``np.argmax(U, axis=1)``.
        Scores can be negative, and every row sums to 0 when `class_priors`
        is None.

    Raises
    ------
    ValueError
        If `labeled` or `y` is malformed, `method` is unknown, `n_iter` is
        negative, the graph is not connected, or `class_priors` is given
        and is malformed or some class has no labeled node.
    RuntimeError
        If "cg" does not reach `tol` within ``n`` iterations.

    Notes
    -----
    The iteration does not converge on a bipartite graph, such as a path.
    Use "cg" there.
    """
    if method not in ("iteration", "cg"):
        raise ValueError(f"unknown method {method!r}")
    if n_iter is not None and n_iter < 0:
        raise ValueError("n_iter must not be negative")
    W = sp.csr_array(W, dtype=np.float64)
    W = (W - sp.diags_array(W.diagonal())).tocsr()  # drop self-loops
    W.eliminate_zeros()
    n = W.shape[0]
    labeled, y = _check_labels(n, labeled, y)
    if y.ndim != 2:
        raise ValueError("y must be one-hot, with one column per class")
    n_comp, _ = csgraph.connected_components(W, directed=False)
    if n_comp != 1:
        raise ValueError(
            f"Poisson learning needs a connected graph, but this one has "
            f"{n_comp} components"
        )

    degrees = W.sum(axis=1)
    y_mean = y.mean(axis=0)
    B = np.zeros((n, y.shape[1]))
    B[labeled] = y - y_mean

    if method == "iteration":
        U = _poisson_iteration(
            W, degrees, B, labeled, n_iter, min_iter, max_iter
        )
    else:
        L = laplacian(W, sparse=True)
        U, _ = conjugate_gradient(L, B, degrees, tol, n)
        # L determines U only up to a constant per column
        U -= (degrees @ U) / degrees.sum()

    if class_priors is not None:
        priors = np.array(class_priors, dtype=np.float64)
        if priors.shape != y_mean.shape or np.any(priors <= 0):
            raise ValueError("class_priors must be K positive numbers")
        if np.any(y_mean == 0):
            raise ValueError("class_priors needs a label from every class")
        U = U * (priors / y_mean)
    return U


def _poisson_iteration(W, degrees, B, labeled, n_iter, min_iter, max_iter):
    """Run the Poisson learning iteration ``U <- U + D^-1 (B - L U)``.

    Parameters
    ----------
    W : csr_array, shape (n, n)
        Symmetric weight matrix with zero diagonal.
    degrees : ndarray, shape (n,)
        Row sums of `W`.
    B : ndarray, shape (n, K)
        Source term.
    labeled : ndarray of int, shape (m,)
        Indices of the labeled nodes, where the random walk starts.
    n_iter : int or None
        Exact number of steps, or None to use the mixing rule.
    min_iter, max_iter : int
        Bounds on the number of steps under the mixing rule.

    Returns
    -------
    U : ndarray, shape (n, K)
        The iterate after the last step.
    """
    n = W.shape[0]
    inverse = 1.0 / degrees
    # U + D^-1 (B - (D - W) U) simplifies to D^-1 B + D^-1 W U
    step = (sp.diags_array(inverse) @ W).tocsr()
    scaled_source = inverse[:, None] * B
    U = np.zeros_like(B)
    if n_iter is not None:
        for _ in range(n_iter):
            U = scaled_source + step @ U
        return U

    walk = (W @ sp.diags_array(inverse)).tocsr()
    v = np.zeros(n)
    v[labeled] = 1.0 / labeled.size
    stationary = degrees / degrees.sum()
    t = 0
    while (
        t < min_iter or np.max(np.abs(v - stationary)) > 1.0 / n
    ) and t < max_iter:
        U = scaled_source + step @ U
        v = walk @ v
        t += 1
    return U
