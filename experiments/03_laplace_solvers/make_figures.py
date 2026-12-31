"""Draw the figures of the Laplace solvers experiment from its saved results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numerics.tools.plot import outside_legend
from numerics.tools.reporting import load_results

RESULTS = Path(__file__).parent / "results"

# Display names, and one color per dataset in every panel
labels = {"blobs": "Blobs", "noisy_blobs": "Noisy blobs", "moons": "Two moons"}
colors = {"blobs": "C0", "noisy_blobs": "C1", "moons": "C2"}


def main() -> None:
    results = load_results(RESULTS / "results.npz")
    datasets = [str(name) for name in results["datasets"]]
    rates = results["rates"]
    tols = results["tols"]
    kappa = results["kappa"]
    iterations = results["iterations"]

    # Figure 1: iterations against conditioning, and against label count
    fig1, axes1 = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for d, name in enumerate(datasets):
        axes1[0].loglog(
            kappa[d].ravel(),
            iterations[d, ..., -1].ravel(),
            marker="o",
            linestyle="none",
            alpha=0.6,
            color=colors[name],
            label=labels[name],
        )
        axes1[1].loglog(
            rates,
            np.median(iterations[d, ..., -1], axis=1),
            marker="o",
            color=colors[name],
        )
    grid = np.geomspace(kappa.min(), kappa.max(), 50)
    axes1[0].loglog(
        grid,
        0.5 * np.sqrt(grid) * np.log(2 / tols[-1]),
        color="black",
        linestyle="--",
        label="Bound",
    )
    axes1[0].set_xlabel("Condition number of the preconditioned system")
    axes1[0].set_ylabel(f"Iterations to tol = {tols[-1]:.0e}")
    axes1[1].set_xlabel("Labels per class")
    axes1[1].set_ylabel("Median iterations")
    for ax in axes1:
        ax.grid(True, which="major", alpha=0.5)
    outside_legend(fig1)
    fig1.suptitle("Conjugate-gradient iterations for Laplace learning")
    fig1.savefig(RESULTS / "iterations_plot.png", dpi=200)

    # Figure 2: how far CG is from the dense solve at each tolerance
    fig2, axes2 = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for d, name in enumerate(datasets):
        errors = results["cg_error"][d].reshape(-1, len(tols))
        flips = results["cg_flips"][d].reshape(-1, len(tols))
        unlabeled = results["n_unlabeled"][d].reshape(-1, 1)
        axes2[0].loglog(
            tols,
            errors.max(axis=0),
            marker="o",
            color=colors[name],
            label=labels[name],
        )
        axes2[1].semilogx(
            tols,
            100 * (flips / unlabeled).max(axis=0),
            marker="o",
            color=colors[name],
        )
    axes2[0].loglog(
        tols, tols, color="black", linestyle="--", label="Error = tol"
    )
    axes2[0].set_ylabel("Largest difference from the dense solve")
    axes2[1].set_ylabel("Most predictions changed (%)")
    for ax in axes2:
        ax.set_xlabel("CG tolerance")
        ax.grid(True, which="major", alpha=0.5)
    outside_legend(fig2)
    fig2.suptitle("Conjugate gradients against the dense solve")
    fig2.savefig(RESULTS / "tolerance_plot.png", dpi=200)

    plt.show()


if __name__ == "__main__":
    main()
