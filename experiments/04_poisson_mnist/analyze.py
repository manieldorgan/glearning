"""Compute the statistics of the Poisson learning on MNIST experiment from its saved results."""

from pathlib import Path

import numpy as np
from numerics.tools.reporting import Report, load_results
from numerics.tools.stats import summarize
from scipy.stats import t as student_t

RESULTS = Path(__file__).parent / "results"

# Confidence level of every interval
confidence = 0.95


def main() -> None:
    results = load_results(RESULTS / "results.npz")
    methods = [str(name) for name in results["methods"]]
    rates = results["rates"]
    accuracy = results["accuracy"]
    n_trials = accuracy.shape[2]
    # Half-width of an interval is this many standard errors
    width = student_t.ppf(0.5 + confidence / 2, n_trials - 1)

    with Report(RESULTS / "analysis.txt") as report:
        # ---------- Checks ----------

        report(
            "Laplace error at node 1 of the two triangles (should be 0): "
            f"{float(results['check_laplace']):.2e}"
        )
        report(
            "Poisson error on the path of 4 nodes (should be 0): "
            f"{float(results['check_poisson']):.2e}"
        )
        report(
            f"\nGraph source: {results['source']}. Largest component: "
            f"{results['n']} of {results['n_all']} nodes"
        )
        report(
            "Class priors: " + " ".join(f"{p:.4f}" for p in results["priors"])
        )
        report("\nOne draw at 1 label per class, ours against GraphLearning:")
        for m in range(2):
            report(
                f"  {methods[m]:>8}: {results['gl_ours'][m]:.4f} ours, "
                f"{results['gl_accuracy'][m]:.4f} GraphLearning"
            )

        # ---------- Accuracy ----------

        means, ses = summarize(accuracy)
        report(
            f"\n----- Accuracy in percent: mean and {confidence:.0%} "
            f"half-width over {n_trials} draws -----"
        )
        report(
            f"{'labels':>6} "
            + " ".join(f"{name:>14} {'+/-':>5}" for name in methods)
        )
        for r, rate in enumerate(rates):
            report(
                f"{rate:>6} "
                + " ".join(
                    f"{100 * means[m, r]:>14.2f} {100 * width * ses[m, r]:>5.2f}"
                    for m in range(len(methods))
                )
            )

        # ---------- Paired difference ----------

        diff_means, diff_ses = summarize(accuracy[1] - accuracy[0])
        report(
            "\n----- Poisson minus Laplace, paired by draw, in percent -----"
        )
        report(
            f"{'labels':>6} {'mean':>7} {'low':>7} {'high':>7} "
            f"{'draws Poisson wins':>18}"
        )
        for r, rate in enumerate(rates):
            report(
                f"{rate:>6} {100 * diff_means[r]:>7.2f} "
                f"{100 * (diff_means[r] - width * diff_ses[r]):>7.2f} "
                f"{100 * (diff_means[r] + width * diff_ses[r]):>7.2f} "
                f"{np.sum(accuracy[1, r] > accuracy[0, r]):>18}"
            )

        # ---------- Degeneracy ----------

        report("\n----- Degeneracy: medians over the draws -----")
        report(
            f"{'labels':>6} {'spread L':>10} {'spread P':>10} "
            f"{'top class L':>11} {'top class P':>11} {'close L':>8}"
        )
        for r, rate in enumerate(rates):
            report(
                f"{rate:>6} "
                f"{np.median(results['spread'][0, r]):>10.2e} "
                f"{np.median(results['spread'][1, r]):>10.2e} "
                f"{np.median(results['largest_share'][0, r]):>11.3f} "
                f"{np.median(results['largest_share'][1, r]):>11.3f} "
                f"{np.max(results['close_share'][0, r]):>8.4f}"
            )
        report(
            "spread: standard deviation of a class score over unlabeled "
            "nodes. top class: share of predictions for the most-predicted "
            "class (0.1 if balanced). close: largest share of nodes whose "
            "top two Laplace scores are within 1e-6."
        )

        # ---------- Timing ----------

        report("\n----- Median solve time in seconds -----")
        report(f"{'labels':>6} {'laplace':>8} {'poisson':>8}")
        for r, rate in enumerate(rates):
            report(
                f"{rate:>6} {np.median(results['times'][0, r]):>8.2f} "
                f"{np.median(results['times'][1, r]):>8.2f}"
            )


if __name__ == "__main__":
    main()
