"""Build sparse similarity graphs from point clouds.

The pipeline has three stages: k-nearest-neighbor distances, Gaussian
weights on the kept edges, and symmetrization. `build_graph` runs all three.
"""

from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import sparse as sp
from sklearn.neighbors import kneighbors_graph


def knn_distances(X: NDArray[np.floating], k: int) -> sp.csr_array:
    """Euclidean distances from each point to its k nearest neighbors.

    Parameters
    ----------
    X : ndarray, shape (n, d)
        Data points, one per row.
    k : int
        Number of nearest neighbors per point, not counting the point itself.

    Returns
    -------
    D : csr_array, shape (n, n)
        Row ``i`` stores the distances from ``X[i]`` to its `k` nearest
        neighbors, and every other entry is absent. ``D`` is not symmetric:
        ``j`` can be among the neighbors of ``i`` without the reverse.

    Notes
    -----
    Uses ``sklearn.neighbors.kneighbors_graph`` with ``mode="distance"``.
    Duplicate points give stored distances of exactly 0.
    """
    return sp.csr_array(kneighbors_graph(X, k, mode="distance"))


def symmetrize(
    W: sp.sparray, method: Literal["max", "mean"] = "max"
) -> sp.sparray:
    """Symmetrize a k-NN weight matrix.

    An edge is kept if either endpoint has the other in its k-NN list.

    Parameters
    ----------
    W : sparse array, shape (n, n)
        Nonnegative weight matrix, generally not symmetric.
    method : {"max", "mean"}, default "max"
        "max" gives ``max(W[i, j], W[j, i])``. "mean" gives
        ``(W[i, j] + W[j, i]) / 2``, which halves the weight of an edge
        stored in one direction only.

    Returns
    -------
    W_sym : sparse array, shape (n, n)
        Symmetric weight matrix. `W` is not modified.

    Raises
    ------
    ValueError
        If `method` is not "max" or "mean".
    """
    if method == "max":
        return W.maximum(W.T)
    if method == "mean":
        return ((W + W.T) / 2).tocsr()
    raise ValueError(f"unknown method {method!r}")


def gaussian_weights(
    D: sp.sparray, sigma: float | NDArray[np.floating]
) -> sp.csr_array:
    """Convert stored distances into Gaussian similarity weights.

    Each stored entry becomes ``exp(-(D[i, j] / sigma)**2)``. Absent entries
    stay absent (no edge), so the cost is proportional to the number of
    stored entries, not ``n**2``.

    Parameters
    ----------
    D : sparse array, shape (n, n)
        Sparse distance matrix, for example from `knn_distances`.
    sigma : float or ndarray of shape (n,)
        Length scale, > 0. An array gives row ``i`` its own length scale
        ``sigma[i]``.

    Returns
    -------
    W : csr_array, shape (n, n)
        Weights in (0, 1] on the same sparsity pattern as `D`. `D` is not
        modified.

    Raises
    ------
    ValueError
        If `sigma` is not positive, or is an array whose length is not n.

    Notes
    -----
    A stored distance of 0 gives weight 1. Very large ``D[i, j] / sigma``
    underflows to a stored 0; call ``W.eliminate_zeros()`` before checking
    connectivity.
    """
    W = sp.csr_array(D, dtype=np.float64, copy=True)
    sigma = np.array(sigma, dtype=np.float64)
    if sigma.ndim not in (0, 1) or np.any(sigma <= 0):
        raise ValueError("sigma must be positive, a number or one per row")
    if sigma.ndim == 1:
        if sigma.size != W.shape[0]:
            raise ValueError("sigma must have one entry per row of D")
        sigma = np.repeat(sigma, np.diff(W.indptr))
    W.data = np.exp(-((W.data / sigma) ** 2))
    return W


def distances_from_neighbors(
    indices: NDArray[np.integer], distances: NDArray[np.floating], k: int
) -> sp.csr_array:
    """Build a k-NN distance matrix from the arrays of a neighbor search.

    Use this when the search was done elsewhere, for example by
    GraphLearning, which stores each point as its own first neighbor.

    Parameters
    ----------
    indices : ndarray of int, shape (n, j)
        ``indices[i]`` lists neighbors of point ``i``, nearest first. The
        point itself may be included, and is dropped.
    distances : ndarray, shape (n, j)
        Distances to those neighbors.
    k : int
        Number of neighbors to keep per point, not counting the point
        itself.

    Returns
    -------
    D : csr_array, shape (n, n)
        The same form as the output of `knn_distances`: row ``i`` stores
        the distances to the `k` nearest listed neighbors of point ``i``.

    Raises
    ------
    ValueError
        If the two arrays differ in shape or are not 2-D, or if some row
        lists fewer than `k` neighbors other than the point itself.
    """
    indices = np.array(indices)
    distances = np.array(distances, dtype=np.float64)
    if indices.ndim != 2 or indices.shape != distances.shape:
        raise ValueError("indices and distances must be 2-D, of one shape")
    n = indices.shape[0]
    is_self = indices == np.arange(n)[:, None]
    if k < 1 or np.any(np.sum(~is_self, axis=1) < k):
        raise ValueError("every row needs at least k neighbors besides itself")
    # A stable sort moves each point's own entry to the end of its row and
    # keeps the others in order, nearest first
    order = np.argsort(is_self, axis=1, kind="stable")[:, :k]
    rows = np.repeat(np.arange(n), k)
    columns = np.take_along_axis(indices, order, axis=1).ravel()
    values = np.take_along_axis(distances, order, axis=1).ravel()
    return sp.csr_array((values, (rows, columns)), shape=(n, n))


def build_graph(
    X: NDArray[np.floating],
    k: int,
    sigma: float | None = None,
    metric: Literal["euclidean"] = "euclidean",
) -> sp.csr_array:
    """Build a symmetric, Gaussian-weighted k-NN graph.

    Runs `knn_distances`, `gaussian_weights` and `symmetrize` in order.

    Parameters
    ----------
    X : ndarray, shape (n, d)
        Data points, one per row.
    k : int
        Number of nearest neighbors per point.
    sigma : float, optional
        Gaussian length scale. If None, uses the median of the stored k-NN
        distances.
    metric : {"euclidean"}, default "euclidean"
        Distance used for the neighbor search. Only "euclidean" is
        implemented.

    Returns
    -------
    W : csr_array, shape (n, n)
        Symmetric weight matrix with zero diagonal.

    Raises
    ------
    ValueError
        If `metric` is not "euclidean".

    Examples
    --------
    >>> import numpy as np
    >>> import glearning as glr
    >>> X = np.random.default_rng(0).random((100, 2))
    >>> W = glr.build_graph(X, k=10)
    >>> W.shape
    (100, 100)
    """

    if metric == "euclidean":
        D = knn_distances(X, k)
    else:
        raise ValueError(
            f"unknown metric {metric!r}"
        )  # only euclidean for now

    if sigma is None:
        sigma = np.median(D.data)

    return symmetrize(gaussian_weights(D, sigma))


def self_tuning_graph(D: sp.sparray) -> sp.csr_array:
    """Build a weighted graph with one length scale per point.

    Row ``i`` of `D` gets the weights ``exp(-4 d**2 / d_k(i)**2)``, where
    ``d_k(i)`` is the largest stored distance in that row, and the result
    is symmetrized by the mean. This is the default graph of GraphLearning
    and of Calder et al. (2020).

    Parameters
    ----------
    D : sparse array, shape (n, n)
        k-NN distance matrix, from `knn_distances` or
        `distances_from_neighbors`. `D` is not modified.

    Returns
    -------
    W : csr_array, shape (n, n)
        Symmetric weight matrix with zero diagonal and no stored zeros.

    Raises
    ------
    ValueError
        If some row of `D` has no positive distance.
    """
    D = sp.csr_array(D, dtype=np.float64)
    farthest = D.max(axis=1).toarray().ravel()
    if np.any(farthest <= 0):
        raise ValueError("every row of D needs a positive distance")
    # exp(-4 d**2 / d_k**2) is exp(-(d / sigma)**2) with sigma = d_k / 2
    W = symmetrize(gaussian_weights(D, farthest / 2), method="mean")
    W.eliminate_zeros()
    return W
