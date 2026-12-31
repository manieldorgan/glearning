"""Run the Poisson learning on MNIST experiment and save its raw results."""

import time
from pathlib import Path

import numpy as np
from helpers import largest_component, load_mnist_vae, pick_labels, score_stats

import glearning as glr

RESULTS = Path(__file__).parent / "results"

# Experiment variables
seed = 0
k = 10
rates = [1, 2, 3, 4, 5, 10, 20, 40, 80, 160]  # labels per class
n_trials = 20
laplace_tol = 1e-10
methods = ["laplace", "poisson", "poisson_priors"]

# The draw whose class scores are saved for the histogram
hist_rate, hist_trial, hist_class = 0, 0, 0


def main() -> None:
    results = {
        "seed": seed,
        "k": k,
        "rates": np.array(rates),
        "n_trials": n_trials,
        "laplace_tol": laplace_tol,
        "methods": np.array(methods),
    }

    # ---------- Checks with known answers ----------

    W_triangles = np.zeros((6, 6))
    for i, j, w in [
        (0, 1, 1),
        (0, 2, 1),
        (1, 2, 1),
        (2, 3, 0.1),
        (3, 4, 1),
        (3, 5, 1),
        (4, 5, 1),
    ]:
        W_triangles[i, j] = W_triangles[j, i] = w
    u = glr.laplace_learning(
        W_triangles,
        np.array([0, 5]),
        np.array([1.0, -1.0]),
        sparse=True,
        method="cg",
        tol=laplace_tol,
    )
    results["check_laplace"] = u[1] - 16 / 17

    W_path = np.zeros((4, 4))
    for i in range(3):
        W_path[i, i + 1] = W_path[i + 1, i] = 1.0
    U = glr.poisson_learning(
        W_path, np.array([0, 3]), glr.one_hot([0, 1]), method="cg"
    )
    results["check_poisson"] = np.max(
        np.abs(U[:, 0] - np.array([0.75, 0.25, -0.25, -0.75]))
    )

    # ---------- Graph ----------

    D, labels, source = load_mnist_vae(k)
    n_all = D.shape[0]
    W, classes = largest_component(glr.self_tuning_graph(D), labels)
    n = W.shape[0]
    n_classes = int(classes.max()) + 1
    priors = np.bincount(classes, minlength=n_classes) / n
    results["source"] = source
    results["n_all"] = n_all
    results["n"] = n
    results["priors"] = priors
    print(
        f"Graph from {source}: {n} of {n_all} nodes in the largest component"
    )

    # ---------- Sweep ----------

    shape = (len(methods), len(rates), n_trials)
    for name in ["accuracy", "spread", "largest_share", "close_share"]:
        results[name] = np.empty(shape)
    results["times"] = np.empty((2, len(rates), n_trials))

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    for r, rate in enumerate(rates):
        for t in range(n_trials):
            labeled = pick_labels(classes, rate, rng)
            Y = glr.one_hot(classes[labeled], n_classes)
            unlabeled = np.ones(n, dtype=bool)
            unlabeled[labeled] = False

            start = time.perf_counter()
            U_laplace = glr.laplace_learning(
                W, labeled, Y, sparse=True, method="cg", tol=laplace_tol
            )
            results["times"][0, r, t] = time.perf_counter() - start

            start = time.perf_counter()
            U_poisson = glr.poisson_learning(W, labeled, Y)
            results["times"][1, r, t] = time.perf_counter() - start

            # The paper's class-prior step rescales the columns, so it
            # needs no second solve
            scores = [
                U_laplace,
                U_poisson,
                U_poisson * (priors / Y.mean(axis=0)),
            ]
            for m, U in enumerate(scores):
                (
                    results["accuracy"][m, r, t],
                    results["spread"][m, r, t],
                    results["largest_share"][m, r, t],
                    results["close_share"][m, r, t],
                ) = score_stats(U, classes, unlabeled)

            if (r, t) == (hist_rate, hist_trial):
                # One column of scores, not all ten, to keep the file small
                results["hist_laplace"] = U_laplace[unlabeled, hist_class]
                results["hist_poisson"] = U_poisson[unlabeled, hist_class]
                results["hist_is_class"] = classes[unlabeled] == hist_class
                results["gl_accuracy"] = graphlearning_accuracy(
                    W, labeled, classes
                )
                results["gl_ours"] = results["accuracy"][:2, r, t].copy()

        print(
            f"Finished {rate} labels per class "
            f"({time.perf_counter() - t0:.0f} s so far)"
        )

    print(f"Sweep took {time.perf_counter() - t0:.3f} s")
    RESULTS.mkdir(exist_ok=True)
    np.savez(RESULTS / "results.npz", **results)
    print(f"Saved {RESULTS / 'results.npz'}")


def graphlearning_accuracy(W, labeled, classes) -> np.ndarray:
    """Return GraphLearning's Laplace and Poisson accuracies for one draw.

    Returns NaN for both if GraphLearning is not installed.
    """
    try:
        import graphlearning as gl
    except ImportError:
        return np.full(2, np.nan)
    models = [
        gl.ssl.laplace(W, tol=laplace_tol),
        gl.ssl.poisson(W, solver="gradient_descent"),
    ]
    return np.array(
        [
            gl.ssl.ssl_accuracy(
                model.fit_predict(labeled, classes[labeled]), classes, labeled
            )
            / 100
            for model in models
        ]
    )


if __name__ == "__main__":
    main()
