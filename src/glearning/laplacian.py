"""Unnormalized graph Laplacians, L = D - W."""

import numpy as np
from numpy.typing import NDArray
from scipy import sparse as sp


def laplacian(W: NDArray[np.floating]) -> NDArray[np.floating]:
    """Dense unnormalized graph Laplacian.

    Parameters
    ----------
    W : ndarray, shape (n, n)
        Dense symmetric nonnegative weight matrix.

    Returns
    -------
    L : ndarray, shape (n, n)
        ``L = D - W``, where ``D`` is the diagonal matrix of degrees
        ``d_i = sum_j W[i, j]``.

    See Also
    --------
    laplacian_sparse : Sparse version.

    Notes
    -----
    For symmetric `W`, ``L`` is symmetric positive semidefinite, its rows sum
    to zero, and ``u @ L @ u = 0.5 * sum_ij W[i, j] * (u[i] - u[j])**2``.
    """
    return np.diag(W.sum(axis=1)) - W


def laplacian_sparse(
    W: sp.sparray | sp.spmatrix | NDArray[np.floating],
) -> sp.csr_array:
    """Sparse unnormalized graph Laplacian.

    Parameters
    ----------
    W : sparse array or ndarray, shape (n, n)
        Symmetric nonnegative weight matrix. It is converted to ``csr_array``.

    Returns
    -------
    L : csr_array, shape (n, n)
        ``L = D - W``, where ``D`` is the diagonal matrix of degrees
        ``d_i = sum_j W[i, j]``.

    See Also
    --------
    laplacian : Dense version.
    """
    W_array = sp.csr_array(W)
    return sp.diags_array(W_array.sum(axis=1)) - W_array
