# glearning

Graph-based semi-supervised learning implemented from scratch in Python. Each method gets tests, an experiment, and a write-up that covers the math, the experiment, and the results.

"From scratch" means that each addition is being implemented directly from the theory. The code still may rely on package functions, but their use in each addition does not diminish/reduce the novel portions of the addition. Each write-up says which library routines it relies on. For example: nearest-neighbor search uses `sklearn.neighbors.kneighbors_graph`, and the linear solve uses `numpy.linalg.solve`.

## Experiments

| | Experiment | Finding |
|:--|:--|:--|
| 01 | [Agreement bowl](experiments/01_agreement_bowl/) | Two nearby points share a label with probability $\sum_i p_i^2$, between $1/k$ and $1$: the smoothness assumption is only informative where one class dominates. |
| 02 | [Two moons](experiments/02_two_moons/) | 100% accuracy from 4 labels, robust over a wide $(k, \sigma)$ range. It fails by disconnection (small $k$) and by label leakage (large $\sigma$). The small-$\sigma$ "failure" is float64 rounding: exact arithmetic gives 100%. |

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

## Quick example

```python
import numpy as np
from scipy.sparse import csgraph
from sklearn.datasets import make_moons
import glearning as glr

X, t = make_moons(n_samples=500, noise=0.1, random_state=0)
t = 2 * t - 1  # labels in {-1, +1}

W = glr.build_graph(X, k=10)  # sigma defaults to the median k-NN distance
W.eliminate_zeros()
n_comp, comp = csgraph.connected_components(W, directed=False)

rng = np.random.default_rng(0)
labeled = np.concatenate(
    [rng.choice(np.where(t == s)[0], 2, replace=False) for s in (1, -1)]
)
assert set(comp[labeled]) == set(range(n_comp)), (
    "every component needs a label"
)

L = glr.laplacian_sparse(W).toarray()  # dense solve for now
u = glr.laplace_learning(L, labeled, t[labeled])
pred = np.sign(u)
print(np.mean(pred == t))  # 1.0
```

## Reproducing an experiment

Every experiment runs the same way, from the root of the repo:

```bash
python experiments/02_two_moons/experiment.py
```

The script saves its figures to the experiment's `results/` folder. Random seeds are fixed in the script, and `environment.yml` pins the package versions.

## Layout

```
src/glearning/
    __init__.py     # public API: everything users import comes from here
    graph.py        # knn_distances -> gaussian_weights -> symmetrize; build_graph
    laplacian.py    # laplacian, laplacian_sparse
    solvers.py      # laplace_learning
tests/
    conftest.py     # shared graph cases (CASES) and fixtures
    helpers.py      # test-only utilities
    test_graph.py, test_laplacian.py, test_solvers.py   # one per module
experiments/
    NN_name/
        experiment.py
        README.md   # the write-up
        results/    # figures
```
## Testing

Run `pytest` from the repo root. There is one test file per module in `tests/`.

- **Property tests** run on every small graph in `CASES` (`tests/conftest.py`). They check facts that must hold for any graph: $L\mathbf{1} = 0$, $u^\top L u = \frac{1}{2}\sum_{i,j} W_{ij}(u_i - u_j)^2$, labels are kept, $u$ is harmonic at unlabeled nodes, and $\min y \le u_i \le \max y$. Adding a graph to `CASES` puts it through every property test.
- **Known-value tests** compare against answers worked out by hand and stored in the case, such as $16/17$ and $15/17$ on two triangles joined by a weak bridge. Cases without a stored answer are skipped, which accounts for the skipped tests in a normal run.
- **Validation against GraphLearning (planned):** `tests/test_graphlearning.py` will give the same weight matrix to glearning and to [GraphLearning](https://github.com/jwcalder/GraphLearning) and check that the solutions agree. These tests skip when GraphLearning is not installed.

## Conventions

- **Sparse arrays:** SciPy's `csr_array`, not the older `csr_matrix`.
- **No hidden mutation:** functions never modify their inputs, unless that is their sole purpose.
- **Randomness:** package functions take `rng=None` and start with `rng = np.random.default_rng(rng)`. Seeds are chosen only in scripts and tests, one per run. A run with several random processes splits its seed with `np.random.default_rng(seed).spawn(n)`.
- **Imports:** each module imports what it uses. Tests and experiments import only from `glearning`, never from submodules.

## Planned

1. Comparison tests against [GraphLearning](https://github.com/jwcalder/GraphLearning), on real data (MNIST subsets)
2. Sparse direct and conjugate-gradient solvers
3. Multiclass Laplace learning
4. Poisson learning
5. An active-learning loop: cold start, then uncertainty sampling
6. Low-label-rate behavior as dimension grows (Laplace vs. Poisson)
7. Reproducing a published graph active-learning result

## References
- J. Calder, *GraphLearning* Python package: [Github](https://github.com/jwcalder/GraphLearning)
- X. Zhu, Z. Ghahramani, J. Lafferty, *Semi-Supervised Learning Using Gaussian Fields and Harmonic Functions*, ICML 2003, pp. 912–919. [PDF](https://www.aaai.org/Papers/ICML/2003/ICML03-118.pdf)
- J. Calder, B. Cook, M. Thorpe, D. Slepčev, *Poisson Learning: Graph-Based Semi-Supervised Learning at Very Low Label Rates*, ICML 2020. [arXiv:2006.11184](https://arxiv.org/abs/2006.11184)
