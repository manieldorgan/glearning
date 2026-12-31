"""Helpers used only by the Poisson learning on MNIST experiment."""

from pathlib import Path

import numpy as np
from scipy import sparse as sp
from scipy.sparse import csgraph

import glearning as glr

DATA = Path(__file__).parents[2] / "data"


def load_mnist_vae(k: int) -> tuple[sp.csr_array, np.ndarray, str]:
    """Load the k-NN distances and labels of GraphLearning's MNIST VAE data.

    Reads GraphLearning's neighbor search from ``knn_data/mnist_vae.npz`` in
    the main folder if it is there, which gives the graph of Calder et al.
    (2020). Otherwise reads the embedding from ``data/mnist_vae.npz`` and
    runs an exact neighbor search on it.

    Parameters
    ----------
    k : int
        Number of nearest neighbors per point.

    Returns
    -------
    D : csr_array of shape (n, n)
        k-NN distance matrix.
    labels : ndarray of int, shape (n,)
        Digit of every image.
    source : str
        "graphlearning_neighbors" if a neighbor search was read, or
        "exact_search_on_embedding" if the embedding was read.

    Raises
    ------
    FileNotFoundError
        If neither data file exists, or no labels can be found.
    ValueError
        If the file holds neither a neighbor search nor an embedding.
    """
    # Prefer GraphLearning's neighbor search, which gives the paper's graph.
    # Fall back to the embedding, which needs our own search.
    neighbors = DATA.parent / "knn_data" / "mnist_vae.npz"
    path = neighbors if neighbors.exists() else DATA / "mnist_vae.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    with np.load(path, allow_pickle=True) as f:
        arrays = {key: f[key] for key in f.files}

    if "J" in arrays and "D" in arrays:
        D = glr.distances_from_neighbors(arrays["J"], arrays["D"], k)
        source = "graphlearning_neighbors"
    elif "data" in arrays:
        D = glr.knn_distances(arrays["data"].astype(np.float64), k)
        source = "exact_search_on_embedding"
    else:
        raise ValueError(
            f"{path} has keys {list(arrays)}, expected J, D or data"
        )

    if "labels" in arrays:
        labels = arrays["labels"]
    elif (DATA / "mnist_labels.npz").exists():
        with np.load(DATA / "mnist_labels.npz", allow_pickle=True) as f:
            labels = f["labels"]
    else:
        try:
            import graphlearning as gl
        except ImportError as error:
            raise FileNotFoundError(
                "No labels in data/, and GraphLearning is not installed"
            ) from error
        labels = gl.datasets.load("mnist", labels_only=True)
    return D, np.array(labels).astype(int).ravel(), source


def largest_component(
    W: sp.csr_array, labels: np.ndarray
) -> tuple[sp.csr_array, np.ndarray]:
    """Return the graph and labels restricted to the largest component."""
    _, comp = csgraph.connected_components(W, directed=False)
    keep = comp == np.argmax(np.bincount(comp))
    return W[keep][:, keep], labels[keep]


def pick_labels(
    classes: np.ndarray, n_per_class: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw `n_per_class` labeled nodes uniformly from every class."""
    return np.concatenate(
        [
            rng.choice(
                np.where(classes == c)[0], size=n_per_class, replace=False
            )
            for c in np.unique(classes)
        ]
    )


def score_stats(
    U: np.ndarray, classes: np.ndarray, unlabeled: np.ndarray
) -> tuple[float, float, float, float]:
    """Summarize the class scores of one run on the unlabeled nodes.

    Parameters
    ----------
    U : ndarray of shape (n, K)
        Class scores.
    classes : ndarray of int, shape (n,)
        True classes.
    unlabeled : ndarray of bool, shape (n,)
        True for the unlabeled nodes.

    Returns
    -------
    accuracy : float
        Share of unlabeled nodes whose largest score is their true class.
    spread : float
        Median, over the classes, of the standard deviation of that class's
        score over the unlabeled nodes.
    largest_share : float
        Share of predictions taken by the most-predicted class.
    close_share : float
        Share of unlabeled nodes whose top two scores are within 1e-6.
    """
    scores = U[unlabeled]
    prediction = np.argmax(scores, axis=1)
    top_two = np.partition(scores, -2, axis=1)[:, -2:]
    return (
        float(np.mean(prediction == classes[unlabeled])),
        float(np.median(scores.std(axis=0))),
        float(
            np.bincount(prediction, minlength=U.shape[1]).max() / len(scores)
        ),
        float(np.mean(top_two[:, 1] - top_two[:, 0] < 1e-6)),
    )
