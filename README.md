# glearning

Graph-based semi-supervised learning implemented from scratch in Python. Each method gets tests, an experiment, and a write-up that covers the math, the experiment, and the results.

"From scratch" means that each addition is being implemented directly from the theory. The code still may rely on package functions, but their use in each addition does not diminish/reduce the novel portions of the addition. Each write-up says which library routines it relies on. For example: nearest-neighbor search uses `sklearn.neighbors.kneighbors_graph`, the dense solve uses `numpy.linalg.solve`, and the sparse factorization uses `scipy.sparse.linalg.splu`.

## Experiments

|    | Experiment | Finding |
| --- | --- | --- |
| 01 | [Agreement bowl](experiments/01_agreement_bowl) | Two nearby points share a label with probability $\sum_i p_i^2$, between $1/k$ and $1$: the smoothness assumption is only informative where one class dominates. |
| 02 | [Two moons](experiments/02_two_moons) | 100% accuracy from 4 labels, robust over a wide $(k, \sigma)$ range. It fails by disconnection (small $k$) and by label leakage (large $\sigma$). The small-$\sigma$ "failure" is float64 rounding: exact arithmetic gives 100%. |
| 03 | [Laplace solvers](experiments/03_laplace_solvers) | Conjugate gradients at tolerance $10^{-4}$ or tighter gives the same predictions as a direct solve in all 120 runs, and needs 4 to 5 times more iterations at 1 label per class than at 125. The condition number predicts its cost poorly, and at $n=1000$ a sparse factorization is fastest. |
| 04 | [Poisson learning on MNIST](experiments/04_poisson_mnist) | With 1 label per class, Poisson learning reaches 91.4% and Laplace learning 14.4%, assigning 97.8% of images to one class. The gap closes by 40 labels per class, and Laplace learning is ahead by 0.1 points at 160. |

## Install

```bash
git clone https://github.com/manieldorgan/glearning.git
cd glearning
conda env create -f environment.yml
conda activate glearning
pip install -e .
pytest
```

The package is imported as `glearning`.

The environment also installs two packages that only the tests and experiments use:

- [GraphLearning](https://github.com/jwcalder/GraphLearning), which the tests validate against and which supplies the MNIST data for experiment 04.
- [math-from-scratch](https://github.com/manieldorgan/math-from-scratch), imported as `numerics`, whose `numerics.tools` helpers the analysis and figure scripts of experiments 03 and 04 use.

## Quick example

```python
import numpy as np
from sklearn.datasets import make_moons
import glearning as glr

X, t = make_moons(n_samples=500, noise=0.1, random_state=0)
t = 2 * t - 1  # labels in {-1, +1}

W = glr.build_graph(X, k=10)  # sigma defaults to the median k-NN distance

rng = np.random.default_rng(0)
labeled = np.concatenate(
    [rng.choice(np.where(t == s)[0], 2, replace=False) for s in (1, -1)]
)

# sparse=True never forms a dense matrix. It raises ValueError if some
# connected component of the graph has no labeled node.
u = glr.laplace_learning(W, labeled, t[labeled], sparse=True)
pred = np.sign(u)
print(np.mean(pred == t))  # 1.0
```

For more than two classes, pass one column of labels per class and take the largest score. Poisson learning takes the same arguments:

```python
classes = np.array([0, 0, 1, 1])  # classes of the four labeled nodes
Y = glr.one_hot(classes)
U = glr.laplace_learning(W, labeled, Y, sparse=True, method="cg")
V = glr.poisson_learning(W, labeled, Y)
pred = np.argmax(U, axis=1)
```

## Reproducing an experiment

Run everything from the root of the repo. Experiments 01 and 02 are one script each:

```bash
python experiments/02_two_moons/experiment.py
```

Experiments 03 onward are three scripts, so that the statistics and figures can be redone without repeating the run:

```bash
python experiments/03_laplace_solvers/run.py           # saves results/results.npz
python experiments/03_laplace_solvers/analyze.py       # saves results/analysis.txt
python experiments/03_laplace_solvers/make_figures.py  # saves the figures
```

Random seeds are fixed in the scripts, and `environment.yml` pins the package versions. Each of these experiments also has a `design.md`, written before the run, with the question, the predictions, and the confounds.

Experiment 04 needs GraphLearning's neighbor search for its MNIST embedding, and the labels. Download both once:

```bash
python -c "import graphlearning as gl; gl.weightmatrix.load_knn_data('mnist', metric='vae'); gl.datasets.load('mnist', labels_only=True)"
```

## Layout

```
src/glearning/
    __init__.py     # public API: everything users import comes from here
    graph.py        # knn_distances or distances_from_neighbors -> gaussian_weights
                    # -> symmetrize; build_graph and self_tuning_graph run the pipeline
    laplacians.py   # laplacian (dense or sparse)
    solve.py        # laplace_learning, poisson_learning, conjugate_gradient,
                    # one_hot, check_labeled_components
tests/
    conftest.py     # shared graph cases (CASES) and fixtures
    helpers.py      # test-only utilities
    test_graph.py, test_laplacians.py, test_solve.py   # one per module
    test_graphlearning.py                              # validation against GraphLearning
experiments/
    01_agreement_bowl/, 02_two_moons/
        experiment.py
        README.md   # the write-up
        results/    # figures
    03_laplace_solvers/, 04_poisson_mnist/
        design.md   # the plan, written before the run
        run.py, analyze.py, make_figures.py
        helpers.py  # used only by this experiment
        README.md   # the write-up
        results/    # results.npz, analysis.txt, and figures
data/, knn_data/    # downloaded data, not committed
```

## Testing

Run `pytest` from the repo root. There is one test file per module in `tests/`, plus one for validation.

- **Property tests** run on every small graph in `CASES` (`tests/conftest.py`). They check facts that must hold for any graph: $L\mathbf{1} = 0$, $u^\top L u = \frac{1}{2}\sum_{i,j} W_{ij}(u_i - u_j)^2$, labels are kept, $u$ is harmonic at unlabeled nodes, $\min y \le u_i \le \max y$, and class scores sum to 1 for Laplace learning and to 0 for Poisson learning. Adding a graph to `CASES` puts it through every property test.
- **Solver tests** run each Laplace learning property three times, once for the dense solve, the sparse factorization, and conjugate gradients, so every way of solving passes the same checks.
- **Known-value tests** compare against answers worked out by hand, such as $16/17$ and $15/17$ on two triangles joined by a weak bridge. Cases without a stored answer are skipped, which accounts for the skipped tests in a normal run.
- **Validation against GraphLearning** (`tests/test_graphlearning.py`) gives the same data or weight matrix to glearning and to [GraphLearning](https://github.com/jwcalder/GraphLearning) and checks that they agree: the neighbor search, both graph constructions, the Laplacian, Laplace learning with two and three classes, and Poisson learning with both of its solvers. It uses two moons, scikit-learn's digits, and a subset of MNIST. These tests skip when GraphLearning is not installed.

## Conventions

- **Sparse arrays:** SciPy's `csr_array`, not the older `csr_matrix`.
- **No hidden mutation:** functions never modify their inputs, unless that is their sole purpose.
- **Bad input:** functions raise `ValueError` with a clear message. An iteration that does not converge raises `RuntimeError`.
- **Randomness:** package functions take `rng=None` and start with `rng = np.random.default_rng(rng)`. Seeds are chosen only in scripts and tests, one per run. A run with several random processes splits its seed with `np.random.default_rng(seed).spawn(n)`.
- **Imports:** each module imports what it uses. Tests and experiments import only from `glearning`, never from submodules.

## Planned

1. An active-learning loop: cold start, then uncertainty sampling
2. Reproducing a published graph active-learning result

## References

- J. Calder, *GraphLearning* Python package: [Github](https://github.com/jwcalder/GraphLearning)
- X. Zhu, Z. Ghahramani, J. Lafferty, *Semi-Supervised Learning Using Gaussian Fields and Harmonic Functions*, ICML 2003, pp. 912–919. [PDF](https://www.aaai.org/Papers/ICML/2003/ICML03-118.pdf)
- J. Calder, B. Cook, M. Thorpe, D. Slepčev, *Poisson Learning: Graph-Based Semi-Supervised Learning at Very Low Label Rates*, ICML 2020. [arXiv:2006.11184](https://arxiv.org/abs/2006.11184)