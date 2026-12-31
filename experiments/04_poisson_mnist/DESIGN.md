# Design: Laplace and Poisson learning on MNIST at low label rates

**Question.** With between 1 and 160 labels per class on MNIST, how much
more accurate is Poisson learning than Laplace learning, and does Laplace
learning degenerate in the way the theory describes?

**What is reproduced.** This reproduces the setup of Calder et al. (2020):
the graph is built from their variational autoencoder embedding of MNIST,
with 10 nearest neighbors and their self-tuning Gaussian weights. It does
not test raw pixels. Differences from the paper are listed under confounds.

**Prediction.**

1. At 1 label per class, Laplace learning is far less accurate than
   Poisson learning. The paper reports the size of the gap, and its Table 1
   values will be quoted in the write-up beside ours.
2. The gap shrinks as labels are added, and the two methods are close by
   160 labels per class.
3. At 1 label per class, each Laplace class score is nearly constant over
   the unlabeled nodes, and one class takes far more than its 10% share of
   the predictions. Poisson scores are spread out and its predictions are
   balanced.

**Settings.** Labels per class: 1, 2, 3, 4, 5, 10, 20, 40, 80, 160, drawn
uniformly at random within each class. 20 draws per setting, seed 0.
Laplace learning is solved by conjugate gradients to a tolerance of
$10^{-10}$. Poisson learning uses the paper's iteration and stopping rule.
The graph is cut down to its largest connected component, which Poisson
learning requires.

**Metric.** Accuracy on the unlabeled nodes.

**Paired comparison.** Both methods see the same 20 label draws at every
setting. We report each method's mean accuracy with a 95% confidence
interval, and the mean of the per-draw difference (Poisson minus Laplace)
with its own 95% interval, from the t distribution with 19 degrees of
freedom.

**Degeneracy measurements.** For both methods, at every setting: the
standard deviation of each class score over the unlabeled nodes (median
over classes), and the share of predictions taken by the most-predicted
class. For one draw at 1 label per class, the class-0 score of every
unlabeled node is saved for a histogram.

**Also recorded.** Poisson learning with the paper's class-prior rescaling,
which costs no extra solve. The share of nodes whose top two Laplace scores
are within $10^{-6}$, as a check that the solver tolerance is not deciding
predictions.

**Checks with a known answer.** Laplace learning on two triangles gives
$16/17$ at node 1. Poisson learning on a path of 4 nodes with labels at the
ends gives $(0.75, 0.25, -0.25, -0.75)$. For one draw at 1 label per class,
both methods are also run in GraphLearning and the accuracies compared.

**What else could explain the results.**

- Labels are balanced across classes by construction. Uniform sampling over
  all nodes would not be, and would hurt both methods at 1 to 5 labels.
- Poisson learning is stopped early and Laplace learning is solved to
  tolerance. Early stopping is part of the Poisson method as published, so
  the comparison is between methods as used, not between two equations.
- At 1 label per class, Laplace scores differ by tiny amounts, so solver
  error could decide predictions. Experiment 03 found errors up to about
  500 times the tolerance, which is why the tolerance here is $10^{-10}$.
- The embedding was trained on all 70,000 images without labels. Both
  methods benefit equally.
- One graph, one dataset, 20 draws where the paper used 100.
- If the embeddings file is used in place of GraphLearning's neighbor file,
  the neighbor search is exact where theirs is approximate.