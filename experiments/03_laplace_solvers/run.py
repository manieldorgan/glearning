"""Run the Laplace solvers experiment and save its raw results."""

import time
from pathlib import Path

import numpy as np
from helpers import (
    condition_number,
    make_dataset,
    pick_labels,
    unlabeled_system,
)
from scipy.sparse import csgraph

import glearning as glr

RESULTS = Path(__file__).parent / "results"

# Experiment variables
seed = 0
n = 1000
k = 10
datasets = ["blobs", "noisy_blobs", "moons"]
rates = [1, 5, 25, 125]  # labels per class
tols = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10]
n_trials = 10
n_repeats = 3  # timings per solve

# The three ways to solve. The timed CG solve uses the tightest tolerance.
solvers = {
    "dense": {"sparse": False},
    "sparse_direct": {"sparse": True, "method": "direct"},
    "cg": {"sparse": True, "method": "cg", "tol": tols[-1]},
}


def main() -> None:
    shape = (len(datasets), len(rates), n_trials)
    results = {
        "seed": seed,
        "n": n,
        "k": k,
        "datasets": np.array(datasets),
        "rates": np.array(rates),
        "tols": np.array(tols),
        "solvers": np.array(list(solvers)),
        "n_components": np.empty(len(datasets), dtype=int),
        "n_extra": np.empty(shape, dtype=int),
        "accuracy": np.empty(shape),
        "sparse_gap": np.empty(shape),
        "kappa": np.empty(shape),
        "iterations": np.empty((*shape, len(tols)), dtype=int),
        "cg_error": np.empty((*shape, len(tols))),
        "cg_flips": np.empty((*shape, len(tols)), dtype=int),
        "n_unlabeled": np.empty(shape, dtype=int),
        "times": np.empty((*shape, len(solvers), n_repeats)),
    }

    # ---------- Check with a known answer ----------

    # Two triangles joined by a bridge of weight 0.1, one label in each.
    # Node 1 has the value 16/17.
    W_check = np.zeros((6, 6))
    for i, j, w in [
        (0, 1, 1),
        (0, 2, 1),
        (1, 2, 1),
        (2, 3, 0.1),
        (3, 4, 1),
        (3, 5, 1),
        (4, 5, 1),
    ]:
        W_check[i, j] = W_check[j, i] = w
    results["check_errors"] = np.array(
        [
            glr.laplace_learning(
                W_check, np.array([0, 5]), np.array([1.0, -1.0]), **kwargs
            )[1]
            - 16 / 17
            for kwargs in solvers.values()
        ]
    )

    # ---------- Sweep ----------

    t0 = time.perf_counter()
    rngs = np.random.default_rng(seed).spawn(len(datasets))
    for d, (name, rng) in enumerate(zip(datasets, rngs)):
        X, classes = make_dataset(name, n, seed)
        n_classes = int(classes.max()) + 1
        W = glr.build_graph(X, k)
        W.eliminate_zeros()

        for r, rate in enumerate(rates):
            for t in range(n_trials):
                labeled, n_extra = pick_labels(W, classes, rate, rng)
                Y = glr.one_hot(classes[labeled], n_classes)

                # The three solves, timed
                solutions = {}
                for s, (solver, kwargs) in enumerate(solvers.items()):
                    for repeat in range(n_repeats):
                        start = time.perf_counter()
                        solutions[solver] = glr.laplace_learning(
                            W, labeled, Y, **kwargs
                        )
                        results["times"][d, r, t, s, repeat] = (
                            time.perf_counter() - start
                        )

                unlabeled, Luu, B = unlabeled_system(W, labeled, Y)
                reference = solutions["dense"][unlabeled]
                prediction = np.argmax(reference, axis=1)

                results["n_extra"][d, r, t] = n_extra
                results["n_unlabeled"][d, r, t] = unlabeled.size
                results["accuracy"][d, r, t] = np.mean(
                    prediction == classes[unlabeled]
                )
                results["sparse_gap"][d, r, t] = np.max(
                    np.abs(solutions["sparse_direct"] - solutions["dense"])
                )
                results["kappa"][d, r, t] = condition_number(Luu)

                # Conjugate gradients at every tolerance
                for j, tol in enumerate(tols):
                    Uu, iterations = glr.conjugate_gradient(
                        Luu, B, Luu.diagonal(), tol
                    )
                    results["iterations"][d, r, t, j] = iterations
                    results["cg_error"][d, r, t, j] = np.max(
                        np.abs(Uu - reference)
                    )
                    results["cg_flips"][d, r, t, j] = np.sum(
                        np.argmax(Uu, axis=1) != prediction
                    )

            print(f"Finished {name}, {rate} labels per class")

        # Stored once per dataset: the graph does not depend on the labels
        results["n_components"][d] = csgraph.connected_components(
            W, directed=False
        )[0]

    print(f"Sweep took {time.perf_counter() - t0:.3f} s")
    RESULTS.mkdir(exist_ok=True)
    np.savez(RESULTS / "results.npz", **results)
    print(f"Saved {RESULTS / 'results.npz'}")


if __name__ == "__main__":
    main()
