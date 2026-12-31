"""Graph Laplacians."""

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse as sp


def laplacian(
    W: ArrayLike | sp.sparray, *, sparse: bool = False
) -> NDArray[np.floating] | sp.csr_array:
    """Combinatorial graph Laplacian ``L = D - W``.

    ``D`` is the diagonal matrix of the row sums of `W`.

    Parameters
    ----------
    W : array_like or sparse array, shape (n, n)
        Weight matrix, dense or sparse. `W` is not modified.
    sparse : bool, default False
        If True, build and return the Laplacian as a sparse array, which
        costs memory proportional to the number of stored weights instead
        of ``n**2``.

    Returns
    -------
    L : ndarray or csr_array, shape (n, n)
        ``D - W``, as a csr_array if `sparse` is True and as an ndarray
        otherwise. The form of `W` does not affect the return type.

    Raises
    ------
    ValueError
        If `W` is not a square matrix.
    """
    if sparse:
        W = sp.csr_array(W, dtype=np.float64)
    elif sp.issparse(W):
        W = W.toarray().astype(np.float64)
    else:
        W = np.array(W, dtype=np.float64)
    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError("W must be a square matrix")

    degrees = W.sum(axis=1)
    if sparse:
        return (sp.diags_array(degrees) - W).tocsr()
    return np.diag(degrees) - W
