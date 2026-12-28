"""Graph-based semi-supervised learning solvers."""

from typing import NoReturn

import numpy as np
from numpy.typing import NDArray


def laplace_learning(
    L: NDArray[np.floating],
    labeled: NDArray[np.integer],
    y: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Laplace learning: harmonic extension of labels over a graph.

    Finds the ``u`` that minimizes the Dirichlet energy ``u @ L @ u`` subject
    to ``u[labeled] = y``, by solving ``L_UU u_U = -L_Ul y`` on the unlabeled
    nodes ``U``.

    Parameters
    ----------
    L : ndarray, shape (n, n)
        Dense graph Laplacian, for example ``laplacian_sparse(W).toarray()``.
    labeled : ndarray of int, shape (m,)
        Indices of the labeled nodes, without repeats.
    y : ndarray, shape (m,)
        Label values for ``labeled``, in the same order. For binary
        classification use -1 and +1 and predict with ``np.sign(u)``.

    Returns
    -------
    u : ndarray, shape (n,)
        Solution on all nodes, with ``u[labeled] == y``. At each unlabeled
        node, ``u`` is the weighted average of its neighbors' values.

    Raises
    ------
    numpy.linalg.LinAlgError
        If ``L_UU`` is singular, which happens when some connected component
        of the graph has no labeled node.

    Notes
    -----
    Uses a dense solve (``numpy.linalg.solve``), so memory and time scale as
    ``n**2`` and ``n**3``. When the weights span many orders of magnitude,
    ``L_UU`` can be too ill-conditioned for float64 to give a meaningful
    answer.
    """
    n = L.shape[0]
    unlabeled = np.setdiff1d(
        np.arange(n), labeled
    )  # creates unlabeled indices
    Luu = L[np.ix_(unlabeled, unlabeled)]
    Lul = L[np.ix_(unlabeled, labeled)]
    b = -Lul @ y
    uu = np.linalg.solve(Luu, b)
    u = np.zeros(n)
    u[labeled] = y
    u[unlabeled] = uu
    return u


def slaplace_learning() -> NoReturn:
    """Sparse version of `laplace_learning`. Not implemented yet.

    Raises
    ------
    NotImplementedError
        Always.
    """
    raise NotImplementedError
