"""Compute the statistics of the Laplace solvers experiment from its saved results."""

from pathlib import Path

import numpy as np
from numerics.tools.reporting import Report, load_results
from numerics.tools.stats import fitted_slope, summarize

RESULTS = Path(__file__).parent / "results"


def bound(kappa: np.ndarray, tol: float) -> np.ndarray:
    """Return the iteration bound sqrt(kappa) / 2 * ln(2 / tol)."""
    return 0.5 * np.sqrt(kappa) * np.log(2 / tol)


def main() -> None:
    results = load_results(RESULTS / "results.npz")
    datasets = [str(name) for name in results["datasets"]]
    solvers = [str(name) for name in results["solvers"]]
    rates = results["rates"]
    tols = results["tols"]
    kappa = results["kappa"]
    iterations = results["iterations"]
    accuracy_means, accuracy_ses = summarize(results["accuracy"])

    with Report(RESULTS / "analysis.txt") as report:
        # ---------- Check with a known answer ----------

        report("Error at node 1 of the two triangles (should be 0):")
        for solver, error in zip(solvers, results["check_errors"]):
            report(f"  {solver:>13}: {error:.2e}")

        report(
            "\nLargest difference, sparse direct against dense: "
            f"{results['sparse_gap'].max():.2e}"
        )

        # ---------- Conditioning and iterations ----------

        for d, name in enumerate(datasets):
            report(
                f"\n----- {name} "
                f"({results['n_components'][d]} connected components) -----"
            )
            report(
                f"{'labels':>6} {'extra':>5} {'accuracy':>8} {'se':>6} "
                f"{'kappa':>9} "
                + " ".join(f"{f'it {tol:.0e}':>9}" for tol in tols)
            )
            for r, rate in enumerate(rates):
                report(
                    f"{rate:>6} {results['n_extra'][d, r].max():>5} "
                    f"{accuracy_means[d, r]:>8.4f} "
                    f"{accuracy_ses[d, r]:>6.4f} "
                    f"{np.median(kappa[d, r]):>9.2e} "
                    + " ".join(
                        f"{np.median(iterations[d, r, :, j]):>9.0f}"
                        for j in range(len(tols))
                    )
                )

        # ---------- Iterations against the bound ----------

        tight = iterations[..., -1]
        report(f"\n----- Iterations at tol = {tols[-1]:.0e} -----")
        report(
            "Slope of iterations against kappa, all runs: "
            f"{fitted_slope(kappa.ravel(), tight.ravel()):.3f} measured, "
            "at most 0.500 predicted"
        )
        for d, name in enumerate(datasets):
            ratio = tight[d] / bound(kappa[d], tols[-1])
            report(
                f"{name:>12}: slope "
                f"{fitted_slope(kappa[d].ravel(), tight[d].ravel()):.3f}, "
                f"iterations / bound from {ratio.min():.2f} to {ratio.max():.2f}"
            )

        report("\n----- Largest condition numbers -----")
        for d, name in enumerate(datasets):
            report(
                f"{name:>12}: largest {kappa[d].max():.2e}, "
                f"runs above 1e4: {np.sum(kappa[d] > 1e4)}"
            )

        # ---------- Accuracy of CG against tolerance ----------

        report("\n----- CG against the dense solve, all runs -----")
        report(
            f"{'tol':>7} {'median error':>12} {'largest error':>13} "
            f"{'runs with flips':>15} {'most flips':>10}"
        )
        errors = results["cg_error"].reshape(-1, len(tols))
        flips = results["cg_flips"].reshape(-1, len(tols))
        for j, tol in enumerate(tols):
            report(
                f"{tol:>7.0e} {np.median(errors[:, j]):>12.2e} "
                f"{errors[:, j].max():>13.2e} "
                f"{np.sum(flips[:, j] > 0):>15} {flips[:, j].max():>10}"
            )
        report(f"Runs in total: {len(errors)}")

        # ---------- Timing ----------

        report("\n----- Median solve time in milliseconds -----")
        report(
            f"{'dataset':>12} {'labels':>6} "
            + " ".join(f"{solver:>13}" for solver in solvers)
        )
        times = np.median(results["times"], axis=(2, 4)) * 1e3
        for d, name in enumerate(datasets):
            for r, rate in enumerate(rates):
                report(
                    f"{name:>12} {rate:>6} "
                    + " ".join(
                        f"{times[d, r, s]:>13.2f}" for s in range(len(solvers))
                    )
                )


if __name__ == "__main__":
    main()
