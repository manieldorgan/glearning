# Laplace and Poisson Learning on MNIST at Low Label Rates
**Author:** Daniel Morgan<br>
**Code:** [`solve.py`](../../src/glearning/solve.py), [`graph.py`](../../src/glearning/graph.py), [`run.py`](run.py), [`analyze.py`](analyze.py), [`make_figures.py`](make_figures.py), [`helpers.py`](helpers.py)

---
## 1. Summary
*Laplace learning* and *Poisson learning* both spread a few labels over a graph. They differ in how the labels enter the equation. The experiment asks how much more accurate Poisson learning is on MNIST with 1 to 160 labels per class, and whether Laplace learning degenerates as the theory of Calder et al. \[1\] describes. It reproduces that paper's setup.

With 1 label per class, Laplace learning classified $14.44\%$ of the unlabeled images correctly and Poisson learning $91.37\%$, a paired difference of $76.93$ points (95% interval $73.85$ to $80.01$, 20 label draws). Laplace learning assigned $97.8\%$ of the images to a single class. The gap closed as labels were added: Poisson learning was ahead through 40 labels per class, and Laplace learning was ahead at 80 and 160, by $0.05$ and $0.11$ points. Our implementations matched GraphLearning's accuracy to four digits on the draw we compared.

## 2. Background
Let $W$ be the weight matrix of a graph on $n$ nodes, $D$ the diagonal matrix of its degrees $`d_i`$, and $L=D-W$. The first $m$ nodes have one-hot labels $`y_j`$, with mean $\bar{y}$.

**Laplace learning** \[2\] fixes the labels and solves $Lu=0$ at the unlabeled nodes. **Poisson learning** \[1\] fixes nothing. Each labeled node becomes a source, and one solves

```math
L\,u(x_i)=\sum_{j=1}^{m}(y_j-\bar{y})\,\delta_{ij}\quad\text{for every node } i,\qquad \sum_{i=1}^{n}d_i\,u(x_i)=0.
```

Both predict the class with the largest score. The paper's algorithm for Poisson learning iterates $`U\leftarrow U+D^{-1}(B-LU)`$ from $U=0$, where $B$ holds the sources, and stops when a random walk started at the labeled nodes is within $1/n$ of its stationary distribution. An optional last step multiplies the score of class $c$ by $`b_c/\bar{y}_c`$, where $`b_c`$ is the share of all nodes in class $c$.

**What the code uses.** Both solvers and the graph weights are ours. Laplace learning is solved by our conjugate gradients to a relative residual of $10^{-10}$. The graph starts from the neighbor search that GraphLearning \[3\] publishes for its variational autoencoder embedding of MNIST. From it we keep 10 neighbors per image and apply the weights $`\exp(-4d^2/d_{10}(x_i)^2)`$, where $`d_{10}(x_i)`$ is the distance from image $i$ to its 10th neighbor, and average the result with its transpose. Connectivity is checked with `scipy.sparse.csgraph.connected_components`, and the intervals use `scipy.stats.t`.

## 3. Correctness and convergence
We quote two results from \[1\] without proof. First, the Poisson iteration converges to the solution of the equation above, and every iterate keeps the degree-weighted mean at zero. Second, at very low label rates the Laplace solution is close to a constant away from the labeled nodes, and nearly all of its poor accuracy comes from that constant, which differs from class to class. Comparing scores across classes then mostly compares the constants.

Before the run we predicted that:

1. At 1 label per class, Laplace learning is far less accurate than Poisson learning.
2. The gap shrinks as labels are added, and the methods are close by 160 labels per class.
3. At 1 label per class, each Laplace class score is nearly constant over the unlabeled nodes, and one class takes far more than its share of the predictions.

The package tests check the degree-weighted mean, the Poisson equation, and hand-worked answers on small graphs, and compare both methods with GraphLearning.

## 4. Evaluation
**Setup.** The graph has $n=70{,}000$ nodes and is connected. We used 1, 2, 3, 4, 5, 10, 20, 40, 80, and 160 labels per class, drawn uniformly within each class, with 20 draws per setting and seed 0. Both methods saw the same draws. Accuracy is measured on the unlabeled nodes. Intervals are 95%, from the t distribution with 19 degrees of freedom, and the difference between methods is taken draw by draw.

**Checks with a known answer.** Laplace learning gave $16/17$ at node 1 of two triangles joined by a bridge of weight $0.1$, and Poisson learning gave $(0.75, 0.25, -0.25, -0.75)$ on a path of 4 nodes with labels at the ends, both with an error of $0$. On one draw at 1 label per class, our accuracies were $0.1545$ and $0.9078$, and GraphLearning's were the same to four digits.

**Accuracy.**

![Accuracy of Laplace and Poisson learning on MNIST against labels per class](results/accuracy_plot.png)

**Figure 1.** Mean accuracy on unlabeled nodes against labels per class, with 95% bands over 20 draws. The two Poisson curves coincide and are told apart by their markers.

**Table 1.** Accuracy in percent, as mean ± half-width of the 95% interval, and the paired difference.

| Labels per class | Laplace          | Poisson          | Poisson − Laplace | 95% interval       |
| ---------------: | ---------------: | ---------------: | ----------------: | :----------------- |
| 1                | 14.44 ± 2.19     | 91.37 ± 1.98     | 76.93             | 73.85 to 80.01     |
| 2                | 29.53 ± 4.78     | 94.01 ± 0.41     | 64.47             | 59.73 to 69.22     |
| 3                | 40.11 ± 6.49     | 94.57 ± 0.44     | 54.46             | 47.92 to 60.99     |
| 4                | 57.22 ± 5.89     | 94.87 ± 0.38     | 37.65             | 31.78 to 43.52     |
| 5                | 68.17 ± 6.36     | 95.40 ± 0.30     | 27.23             | 20.96 to 33.49     |
| 10               | 90.57 ± 1.57     | 95.88 ± 0.16     | 5.30              | 3.73 to 6.88       |
| 20               | 95.86 ± 0.24     | 96.33 ± 0.11     | 0.47              | 0.27 to 0.66       |
| 40               | 96.49 ± 0.08     | 96.55 ± 0.09     | 0.06              | 0.02 to 0.10       |
| 80               | 96.78 ± 0.05     | 96.73 ± 0.05     | −0.05             | −0.08 to −0.01     |
| 160              | 96.98 ± 0.03     | 96.87 ± 0.03     | −0.11             | −0.13 to −0.08     |

Predictions 1 and 2 held. Poisson learning won all 20 draws at every setting up to 10 labels per class. The difference then shrank below a tenth of a point and changed sign: at 160 labels per class Laplace learning won all 20 draws. We did not predict the reversal. Its size is small, but its interval excludes zero.

For Laplace learning, the reported means for this setup over 100 draws are $16.1$, $28.2$, $42.0$, and $57.8$ at 1 to 4 labels per class, and $97.0$ at 160 \[1\]. Ours are within $2$ points of each.

The class-prior step changed little. Its mean accuracy was lower than plain Poisson learning at every setting, by between $0.02$ and $0.11$ points. The labels here are balanced across classes, so the step only rescales by the true class sizes, which lie between $0.090$ and $0.113$. We did not compute an interval for this difference.

**Degeneracy.**

![Histograms of the class-0 score over unlabeled nodes for both methods, at 1 label per class](results/scores_plot.png)

**Figure 2.** The score for class 0 at every unlabeled node, for one draw at 1 label per class, on a logarithmic count axis. Red bars are images of the digit 0, and gray bars are all other digits.

**Table 2.** Medians over the 20 draws. The spread is the standard deviation of a class score over the unlabeled nodes. The largest class share is the share of predictions given to the most-predicted class, which is about $0.11$ when predictions are balanced.

| Labels per class | Spread, Laplace         | Spread, Poisson         | Largest class share, Laplace | Largest class share, Poisson |
| ---------------: | ----------------------: | ----------------------: | ---------------------------: | ---------------------------: |
| 1                | $`3.64\times 10^{-3}`$  | $`1.02\times 10^{-2}`$  | 0.978                        | 0.116                        |
| 2                | $`6.45\times 10^{-3}`$  | $`1.70\times 10^{-2}`$  | 0.818                        | 0.111                        |
| 5                | $`1.34\times 10^{-2}`$  | $`3.46\times 10^{-2}`$  | 0.296                        | 0.110                        |
| 10               | $`2.47\times 10^{-2}`$  | $`6.39\times 10^{-2}`$  | 0.141                        | 0.110                        |
| 20               | $`4.40\times 10^{-2}`$  | $`1.18\times 10^{-1}`$  | 0.112                        | 0.110                        |

The second half of prediction 3 held strongly: with 1 label per class, Laplace learning gave one class $97.8\%$ of the predictions. The first half held only weakly. Laplace scores were about 3 times less spread out than Poisson scores, not orders of magnitude less, so the spread alone does not separate the methods.

Figure 2 shows where the difference lies. The Laplace scores for class 0 lie between about $0.02$ and $0.12$, far from the label values $0$ and $1$, and bunch near $0.04$. Images of the digit 0 do score higher than the others, so the solution carries the right information. The Poisson scores have the same shape but are centered at zero. This is consistent with the constant offset described in section 3: if each class has its own offset, the class with the largest one wins almost everywhere. We did not test this directly, for example by removing the offset, so it is not confirmed here.

**Solver tolerance and time.** At most $0.03\%$ of the nodes had their top two Laplace scores within $10^{-6}$ of each other, so solver error did not decide predictions. A median Laplace solve took $0.93$ to $1.70$ seconds and a median Poisson solve $0.57$ to $1.09$ seconds.

**Assessment.** Poisson learning is far more accurate than Laplace learning below about 10 labels per class on this graph, and the two are within a tenth of a point of each other from 40 labels per class up. Laplace learning's failure at low label rates is a collapse onto one class.

## 5. Limitations
- One dataset and one graph. The embedding and neighbor search come from GraphLearning and were not rebuilt, and the search is approximate.
- Twenty draws per setting, where the paper used 100. The comparison with the paper covers Laplace learning only.
- Labels are balanced across classes by construction. With labels drawn uniformly over all images, some classes would have none at the lowest rates, and the class-prior step could matter more.
- Poisson learning is stopped early, as published, and Laplace learning is solved to tolerance. We did not run Poisson learning to convergence, so the effect of early stopping is not measured.
- The explanation of the collapse by per-class offsets was not tested.
- The reversal at 80 and 160 labels per class is small and was not predicted. We did not look for its cause.
- Poisson MBO and the Poisson reweighted Laplacian, which are reported to improve on both methods, are not implemented.
- Timings are from one computer, without repeats.

## References
\[1\] J. Calder, B. Cook, M. Thorpe, and D. Slepčev, _Poisson learning: Graph based semi-supervised learning at very low label rates_, Proceedings of the 37th International Conference on Machine Learning, PMLR 119, 2020, pp. 1306–1316.

\[2\] X. Zhu, Z. Ghahramani, and J. Lafferty, _Semi-supervised learning using Gaussian fields and harmonic functions_, Proceedings of the 20th International Conference on Machine Learning, 2003, pp. 912–919.

\[3\] J. Calder, _GraphLearning Python package_, [https://github.com/jwcalder/GraphLearning](https://github.com/jwcalder/GraphLearning) (accessed December 30, 2026).