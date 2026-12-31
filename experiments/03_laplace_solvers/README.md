# Direct and Conjugate-Gradient Solves for Laplace Learning
**Author:** Daniel Morgan<br>
**Code:** [`solve.py`](../../src/glearning/solve.py), [`run.py`](run.py), [`analyze.py`](analyze.py), [`make_figures.py`](make_figures.py), [`helpers.py`](helpers.py)

---
## 1. Summary
Laplace learning needs one linear solve. We compare three ways to do it: a dense solve, a sparse factorization, and *conjugate gradients* (CG). The experiment asks when CG is a safe replacement for a direct solve, and what it costs.

We ran all three on blobs, noisy blobs, and two moons ($n=1000$), with 1 to 125 labels per class and 10 label draws each, for 120 runs. At a tolerance of $10^{-4}$ or tighter, CG predicted the same class as the dense solve at every node in every run. At $10^{-2}$ it did not: 26 runs changed predictions, by up to 332 nodes. The error in the solution was typically 9 to 16 times the tolerance, and up to 470 times. CG needed between 43 and 237 iterations at tolerance $10^{-10}$, about 4 to 5 times more with 1 label per class than with 125. The standard bound based on the condition number held but was loose, and the condition number predicted the iteration count poorly. At this size the sparse factorization was the fastest method in every setting.

## 2. Background
Let $W$ be the weight matrix of a graph, $L=D-W$ its Laplacian, and $y$ the labels on the labeled nodes. Laplace learning \[1\] finds the values $`u_U`$ on the unlabeled nodes $U$ from

```math
L_{UU}\,u_U=-L_{Ul}\,y.
```

With $K$ classes, $y$ has one column per class and all columns share the matrix. The three solvers are:

- **Dense:** `numpy.linalg.solve` on the dense matrix.
- **Sparse direct:** one factorization with `scipy.sparse.linalg.splu`, reused for every column.
- **CG:** our implementation, preconditioned by the diagonal of $`L_{UU}`$. All columns advance together, and it stops when every column's residual norm is at most the tolerance times the norm of its right-hand side.

The graph uses `sklearn.neighbors.kneighbors_graph` for the neighbor search, and `scipy.sparse.csgraph.connected_components` checks that every component has a label. The data come from scikit-learn's `make_blobs` and `make_moons`.

## 3. Correctness and convergence
$`L_{UU}`$ is symmetric positive definite when every connected component contains a labeled node, so CG applies. Let $\kappa$ be the condition number of the diagonally preconditioned matrix. We quote the standard bound \[2, 3\] without proof: after $k$ iterations, the error in the energy norm has fallen by at least the factor

```math
2\left(\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}\right)^{k},
```

so reaching a tolerance $\varepsilon$ takes at most about $\tfrac{1}{2}\sqrt{\kappa}\,\ln(2/\varepsilon)$ iterations. Before the run we predicted that:

1. Iterations grow like $\sqrt{\kappa}$ or slower, so the slope of iterations against $\kappa$ on logarithmic axes is at most $0.5$.
2. $\kappa$ and the iteration count grow as labels get fewer.
3. Measured counts sit below the bound.
4. Predictions stop changing at a tolerance much looser than $10^{-10}$.

The bound is for the energy-norm error, and our CG stops on the residual. The two can differ by a factor of