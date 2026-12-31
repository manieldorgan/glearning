"""Draw the figures of the Poisson learning on MNIST experiment from its saved results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numerics.tools.plot import outside_legend
from numerics.tools.reporting import load_results
from numerics.tools.stats import summarize
from scipy.stats import t as student_t

RESULTS = Path(__file__).parent / "results"

# Display names, and one color per method in every figure
labels = {
    "laplace": "Laplace learning",
    "poisson": "Poisson learning",
    "poisson_priors": "Poisson learning, class priors",
}
colors = {"laplace": "C0", "poisson": "C1", "poisson_priors": "C2"}
confidence = 0.95
n_bins = 80


def main() -> None:
    results = load_results(RESULTS / "results.npz")
    methods = [str(name) for name in results["methods"]]
    rates = results["rates"]
    accuracy = 100 * results["accuracy"]
    width = student_t.ppf(0.5 + confidence / 2, accuracy.shape[2] - 1)

    # Figure 1: accuracy against labels per class, with confidence bands
    means, ses = summarize(accuracy)
    fig1, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    markers = {"laplace": "o", "poisson": "s", "poisson_priors": "^"}
    for m, name in enumerate(methods):
        ax.semilogx(
            rates,
            means[m],
            marker=markers[name],
            color=colors[name],
            label=labels[name],
        )
        ax.fill_between(
            rates,
            means[m] - width * ses[m],
            means[m] + width * ses[m],
            color=colors[name],
            alpha=0.25,
        )
    ax.set_xlabel("Labels per class")
    ax.set_ylabel("Accuracy on unlabeled nodes (%)")
    ax.grid(True, which="major", alpha=0.5)
    outside_legend(fig1)
    fig1.suptitle("Laplace and Poisson learning on MNIST")
    fig1.savefig(RESULTS / "accuracy_plot.png", dpi=200)

    # Figure 2: one class score over the unlabeled nodes, at 1 label per class
    is_class = results["hist_is_class"]
    fig2, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    panels = [("laplace", "hist_laplace"), ("poisson", "hist_poisson")]
    for ax, (name, key) in zip(axes, panels):
        scores = results[key]
        bins = np.linspace(scores.min(), scores.max(), n_bins + 1)
        ax.hist(
            scores[~is_class],
            bins=bins,
            color="C7",
            alpha=0.7,
            label="Other digits",
        )
        ax.hist(
            scores[is_class],
            bins=bins,
            color="C3",
            alpha=0.7,
            label="Digit 0",
        )
        ax.set_yscale("log")
        ax.set_xlabel("Score for class 0")
        ax.set_title(labels[name])
        ax.grid(True, which="major", alpha=0.5)
    axes[0].set_ylabel("Unlabeled nodes")
    # Both panels share one legend, so label only the first panel's bars
    for patch_container in axes[1].containers:
        patch_container.set_label("_nolegend_")
    outside_legend(fig2)
    fig2.suptitle("Class-0 scores at 1 label per class")
    fig2.savefig(RESULTS / "scores_plot.png", dpi=200)

    plt.show()


if __name__ == "__main__":
    main()
