"""Helpers used only by the Laplace solvers experiment."""

import numpy as np
from scipy import sparse as sp
from scipy.sparse import csgraph
from sklearn.datasets import make_blobs, make_moons

import glearning as glr

# Corners of a triangle with sides of about 6
blob_centers = [[0.0, 0.0], [6.0, 0.0], [3.0, 5.2]]


def make_dataset(
    name: str, n: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the points and classes of one of the three datasets.

    Parameters
    ----------
    name : {"blobs", "noisy_blobs", "moons"}
        Which dataset to draw.
    n : int
        Number of points.
    seed : int
        Seed passed to scikit-learn.

    Returns
    -------
    X : ndarray of shape (n, 2)
    classes : ndarray of int, shape (n,)

    Raises
    ------
    ValueError
        If `name` is not one of the three datasets.
    """
    if name == "blobs":
        return make_blobs(
            n_samples=n,
            centers=blob_centers,
            cluster_std=1.0,
            random_state=seed,
        )
    if name == "noisy_blobs":
        return make_blobs(
            n_samples=n,
            centers=blob_centers,
            cluster_std=2.0,
            random_state=seed,
        )
    if name == "moons":
        return make_moons(n_samples=n, noise=0.1, random_state=seed)
    raise ValueError(f"unknown dataset {name!r}")


def pick_labels(
    W: sp.csr_array,
    classes: np.ndarray,
    n_per_class: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """Draw labeled nodes, with at least one in every connected component.

    Parameters
    ----------
    W : csr_array of shape (n, n)
        Weight matrix without stored zeros.
    classes : ndarray of int, shape (n,)
        True class of every node.
    n_per_class : int
        Number of labeled nodes drawn from each class.
    rng : numpy.random.Generator
        Source of randomness.

    Returns
    -------
    labeled : ndarray of int
        Indices of the labeled nodes.
    n_extra : int
        Number of nodes added to cover components that had no label.
    """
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
    extra = np.array(
        [rng.choice(np.where(comp == c)[0]) for c in missing], dtype=int
    )
    return np.concatenate([labeled, extra]), extra.size


def unlabeled_system(
    W: sp.csr_array, labeled: np.ndarray, Y: np.ndarray
) -> tuple[np.ndarray, sp.csr_array, np.ndarray]:
    """Return the system that Laplace learning solves on the unlabeled nodes.

    Parameters
    ----------
    W : csr_array of shape (n, n)
        Weight matrix.
    labeled : ndarray of int, shape (m,)
        Indices of the labeled nodes.
    Y : ndarray of shape (m, K)
        One-hot labels.

    Returns
    -------
    unlabeled : ndarray of int, shape (n - m,)
        Indices of the unlabeled nodes.
    Luu : csr_array of shape (n - m, n - m)
        The Laplacian restricted to the unlabeled nodes.
    B : ndarray of shape (n - m, K)
        The right-hand side.
    """
    unlabeled = np.setdiff1d(np.arange(W.shape[0]), labeled)
    L = glr.laplacian(W, sparse=True)
    Luu = L[unlabeled][:, unlabeled]
    return unlabeled, Luu, -(L[unlabeled][:, labeled] @ Y)


def condition_number(Luu: sp.csr_array) -> float:
    """Return the condition number of Luu after diagonal preconditioning.

    This is the ratio of the largest to the smallest eigenvalue of
    ``S @ Luu @ S``, where ``S`` is diagonal with ``1 / sqrt(diag(Luu))``.
    Computed densely with ``numpy.linalg.eigvalsh``.
    """
    scale = 1.0 / np.sqrt(Luu.diagonal())
    eigenvalues = np.linalg.eigvalsh(scale[:, None] * Luu.toarray() * scale)
    return float(eigenvalues[-1] / eigenvalues[0])
