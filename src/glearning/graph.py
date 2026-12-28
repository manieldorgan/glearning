"""Build sparse similarity graphs from point clouds.

The pipeline has three stages: k-nearest-neighbor distances, Gaussian
weights on the kept edges, and symmetrization. `build_graph` runs all three.
"""

from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import sparse as sp
from sklearn.neighbors import kneighbors_graph


### Helper
def symmetrize(W: sp.sparray) -> sp.sparray:
    """Symmetrize a k-NN weight matrix by taking the elementwise maximum.

    An edge is kept if either endpoint has the other in its k-NN list, so
    ``W_sym[i, j] = max(W[i, j], W[j, i])``.

    Parameters
    ----------
    W : sparse array, shape (n, n)
        Nonnegative weight matrix, generally not symmetric.

    Returns
    -------
    W_sym : sparse array, shape (n, n)
        Symmetric weight matrix. `W` is not modified.
    """

    return W.maximum(W.T)


### Stage 1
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


### Stage 2
def gaussian_weights(D: sp.sparray, sigma: float) -> sp.sparray:
    """Convert stored distances into Gaussian similarity weights.

    Each stored entry becomes ``exp(-(D[i, j] / sigma)**2)``. Absent entries
    stay absent (no edge), so the cost is proportional to the number of
    stored entries, not ``n**2``.

    Parameters
    ----------
    D : sparse array, shape (n, n)
        Sparse distance matrix, for example from `knn_distances`.
    sigma : float
        Length scale, > 0. Smaller values make weights decay faster.

    Returns
    -------
    W : sparse array, shape (n, n)
        Weights in (0, 1] on the same sparsity pattern as `D`. `D` is not
        modified.

    Notes
    -----
    A stored distance of 0 gives weight 1. Very large ``D[i, j] / sigma``
    underflows to a stored 0; call ``W.eliminate_zeros()`` before checking
    connectivity.
    """

    W = D.copy()
    W.data = np.exp(-((D.data / sigma) ** 2))

    return W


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
