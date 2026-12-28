# glearning

Graph-based semi-supervised learning implemented from scratch in Python, for learning and for reuse in my research. Each method gets tests, an experiment, and a write-up that covers the math, the experiment, and the results.

"From scratch" means that I write the method being studied myself. Supporting steps use NumPy, SciPy and scikit-learn: nearest-neighbor search uses `sklearn.neighbors.kneighbors_graph`, and the linear solve uses `numpy.linalg.solve`.

**Status (Dec 2026):** binary Laplace learning on Euclidean $k$-NN graphs, with a test suite and two experiments.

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

## The math

**Graph.** Each point $x_i$ is joined to its $k$ nearest neighbors, with Gaussian weights

$$W_{ij} = \exp\left(-\frac{\lVert x_i - x_j \rVert^2}{\sigma^2}\right),$$

and the graph is symmetrized by keeping an edge if either endpoint chose it: $W_{ij} = \max(W_{ij}, W_{ji})$.

**Laplacian.** $L = D - W$, where $D = \text{diag}(d_1, \dots, d_n)$ and $d_i = \sum_j W_{ij}$. For any $u \in \mathbb{R}^n$,

$$u^\top L u = \frac{1}{2} \sum_{i,j} W_{ij} (u_i - u_j)^2,$$

which is small exactly when $u$ varies little across strong edges.

**Laplace learning.** Given labels $y_\ell$ on a labeled set $\ell$, find $u$ minimizing $u^\top L u$ subject to $u_\ell = y_\ell$. Splitting $L$ into labeled and unlabeled blocks, the minimizer solves

$$L_{UU}\, u_U = -L_{U\ell}\, y_\ell,$$

and predictions are $\text{sign}(u)$. The system has a unique solution when every connected component of the graph contains a label.

**Numerical caveat.** When weights span many orders of magnitude (very small $\sigma$), $L_{UU}$ can be so ill-conditioned that float64 results are meaningless. As a rule of thumb, a solve keeps about $16 - \log_{10} \kappa(L_{UU})$ trustworthy digits. The two-moons write-up has a case with $\kappa \approx 2 \times 10^{50}$.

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

## Extending the package

Each addition follows the same workflow, on its own branch:

1. **Understand first.** Derive the method on paper before coding it.
2. **Implement** it in the module it belongs to, or a new one, and export it from `__init__.py`.
3. **Test** it in the matching `tests/test_<module>.py`:
   - *Property tests* take the `graph_case` fixture and run on every case in `CASES`. Examples: $L\mathbf{1} = 0$, labels are kept, $u$ is harmonic at unlabeled nodes, and $\min y \le u_i \le \max y$.
   - *Known-value tests* compare against an answer worked out by hand and stored in the case (for example `"u_expected"`), and skip cases without one.
   - To add a test graph, add an entry to `CASES` in `tests/conftest.py`. Every property test then covers it automatically.
4. **Check** that `pytest` passes, including the comparison tests against GraphLearning (planned).
5. **Run an experiment** that shows the weakness being addressed, the fix, and the improvement, with seeds and settings recorded. Check $\kappa(L_{UU})$ before trusting results in extreme regimes.
6. **Write it up** in `experiments/NN_name/README.md`.
7. **Commit** code, figures and write-up together.

### Conventions

- **Sparse arrays:** SciPy's `csr_array`, not the older `csr_matrix`.
- **No hidden mutation:** functions never modify their inputs, unless that is their sole purpose.
- **Randomness:** package functions take `rng=None` and start with `rng = np.random.default_rng(rng)`. Seeds are chosen only in scripts and tests, one per run; a run with several random processes splits its seed with `np.random.default_rng(seed).spawn(n)`.
- **Imports:** each module imports what it uses; tests and experiments import only from `glearning`, never from submodules.

## Planned

1. Comparison tests against [GraphLearning](https://github.com/jwcalder/GraphLearning), on real data (MNIST subsets)
2. Sparse direct and conjugate-gradient solvers
3. Multiclass Laplace learning
4. Poisson learning
5. An active-learning loop: cold start, then uncertainty sampling
6. Low-label-rate behavior as dimension grows (Laplace vs. Poisson)
7. Reproducing a published graph active-learning result

## References

- J. Calder, *GraphLearning* Python package: <https://github.com/jwcalder/GraphLearning>
- J. Calder, B. Cook, M. Thorpe, D. Slepčev, *Poisson Learning: Graph-Based Semi-Supervised Learning at Very Low Label Rates*, ICML 2020. [arXiv:2006.11184](https://arxiv.org/abs/2006.11184)
