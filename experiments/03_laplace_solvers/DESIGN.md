# Design: direct and conjugate-gradient solves for Laplace learning

**Question.** Laplace learning solves $`L_{UU} u_U = -L_{Ul} y`$. When is
conjugate gradients (CG) a safe replacement for a direct solve, and what
does it cost? Specifically: how many iterations does CG need, how does that
depend on the data and the number of labels, and how loose can its
tolerance be before predictions change?

**Prediction.** Let $\kappa$ be the condition number of the
diagonally preconditioned $`L_{UU}`$. The standard bound says the error in
the energy norm falls by $`2((\sqrt{\kappa}-1)/(\sqrt{\kappa}+1))^k`$ after
$k$ iterations, so reaching tolerance $\varepsilon$ takes at most about
$\tfrac{1}{2}\sqrt{\kappa}\,\ln(2/\varepsilon)$ iterations. We predict:

1. Iterations grow like $\sqrt{\kappa}$ or slower. On logarithmic axes the
   slope of iterations against $\kappa$ is at most $0.5$.
2. $\kappa$, and so the iteration count, grows as labels get fewer.
3. Measured iterations sit below the bound, since the bound ignores
   clustered eigenvalues.
4. Predictions stop changing at a tolerance far looser than $10^{-10}$.
   We do not predict where.

**Data.** Three 2-D datasets of $n = 1000$ points: well-separated blobs
(3 classes, standard deviation 1.0), noisy blobs (same centers, standard
deviation 2.0), and two moons (2 classes, noise 0.1). Graph: 10 nearest
neighbors, Gaussian weights, median length scale.

**Settings.** Labels per class: 1, 5, 25, 125. Ten random label draws per
setting. CG tolerances: $10^{-2}, 10^{-4}, 10^{-6}, 10^{-8}, 10^{-10}$.
If a draw leaves a connected component without a label, one label is added
there and the count is recorded.

**Measurements.** For every dataset, label count, and draw:

- $\kappa$, from the eigenvalues of the preconditioned $`L_{UU}`$.
- CG iterations at each tolerance.
- The largest difference between the CG and dense solutions, and the number
  of unlabeled nodes whose predicted class differs, at each tolerance.
- The largest difference between the sparse direct and dense solutions.
- Accuracy on unlabeled nodes, from the dense solve.
- Wall time of the dense, sparse direct, and CG solves, three repeats each.

**Comparison.** The dense solve is the reference. Iteration counts are
compared with the bound above, not only with each other.

**Check with a known answer.** On two triangles joined by a bridge of
weight 0.1, with one label in each, node 1 has the value $16/17$. All
three solvers must reproduce it.

**What else could explain the results.**

- CG stops on the residual, and the bound is for the energy-norm error.
  The two differ by up to a factor of $\sqrt{\kappa}$, so the bound is a
  guide to the slope and not a strict limit on the count.
- All classes are advanced together, so the count is that of the slowest
  class.
- Timings are at one small size, on graphs from 2-D data, where a sparse
  factorization has little fill. They say nothing about large or
  high-dimensional graphs, and they include building the Laplacian and
  checking connectivity.
- Well-separated blobs give a disconnected graph. Each component is then
  its own small system, which lowers $\kappa$ for a reason unrelated to
  label count.
- Ten draws per setting is few. Report medians and the spread.