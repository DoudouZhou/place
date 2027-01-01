<div align="center">

# PLACE

**A foundation model for dimension reduction**

<a href="https://doudouzhou.github.io/place"><img src="docs/figures/demo.gif" width="880" alt="Animation: 1,000 points spell a word and turn into the rows of a table. From the table, PCA, t-SNE, and UMAP show clouds of points, and PLACE shows the word."></a>

[**Play the demo**](https://doudouzhou.github.io/place) &nbsp;|&nbsp; [**Run it on your own data**](https://doudouzhou.github.io/place/try.html) &nbsp;|&nbsp; [**Paper**](https://arxiv.org/abs/2612.48748) &nbsp;|&nbsp; [**Hugging Face**](https://huggingface.co/ddzhou/PLACE) &nbsp;|&nbsp; [**How to use it**](USAGE.md)

</div>

The positions of 1,000 observations spell a word. Each observation becomes a row of 1,000 numbers, and only 100 of them depend on its position. From these numbers alone, PLACE recovers 99.7% of the positions. UMAP recovers 13%, and PCA and t-SNE less than 1%.

PLACE takes a data set and returns coordinates for further analysis and a visualization. It decides from the data how many dimensions are needed and how the observations are compared. You do not choose a distance, a number of neighbors, or any other parameter.

## How it works

![Overview: the network is trained on simulated data sets and is then applied to a new data set](docs/figures/overview.png)

The network has been trained once, on 2.6 million simulated data sets whose true positions are known. It is applied to your data as it is and returns

* the coordinates of the observations and the number of dimensions,
* a visualization in two or three dimensions,
* the proportion of the positions that is recovered, which tells you whether you can trust the result,
* the expected error of each observation.

## How accurate it is

![Accuracy of PLACE and of 20 other methods for 21 kinds of data](docs/figures/methods.png)

We simulated 21 kinds of data with known positions. Each row is one kind of data with 200 observations and 100 variables, and each point is the result of one method. Accuracy is the proportion of the 20 true nearest neighbors of an observation that are also among the 20 nearest in the output. PLACE is the best method or within 0.02 of the best one for every kind, and every other method fails for some of them. On average, PLACE has an accuracy of 71%, PCA 62%, t-SNE 52%, and UMAP 51%.

| Real data | PLACE | PCA | MDS | t-SNE | UMAP |
|---|---|---|---|---|---|
| Neighbors that are kept when computed variables are added, 46 public data sets | **72%** | 40% | 22% | 40% | 39% |
| Neighbors from the same group in the visualization, 7 public data sets | **79%** | – | 50% | 74% | 71% |
| Agreement of clusters with the known groups (adjusted Rand index), 7 public data sets, visualization of PLACE | **0.55** | 0.36 | 0.30 | 0.50 | 0.50 |
| Nearest angles of rotated objects that are recovered, visualization of PLACE | **77%** | 73% | 57% | 70% | 68% |
| Power of two-sample tests, 127 pairs of groups of recordings | **66%** | 55% | 43% | 20% | 12% |
| Accuracy of the prediction, 21 categorical outcomes | **61%** | 59% | 59% | 52% | 58% |
| Variance that the coordinates explain, 26 continuous outcomes | **39%** | **39%** | **39%** | 22% | 29% |

The page [Complete results](https://doudouzhou.github.io/place/results.html) contains all tables.

## Use it in Python

```bash
pip install git+https://github.com/DoudouZhou/place
```

```python
from place_dr import fit

r = fit(X)               # observations in rows, variables in columns
Y = r.coordinates()      # for regression, clustering, and distances
V = r.visualization()    # for a plot
```

[How to use it](USAGE.md) describes the outputs, graphics cards, examples, and the computing time.

## Files

| Folder | Content |
|---|---|
| `src/place_dr` | The model in NumPy (`place.py`), the same formulas in PyTorch (`place_torch.py`), and the parameters (`place.npz`) |
| `examples`, `tests` | Examples, and tests of the invariances and of the output |
| `paper` | Programs and results of the paper. `python paper/rebuild.py` rebuilds the tables and the figures from the stored results |
| `docs` | The project page with the demo, and a page with the complete results |

## Reference

```bibtex
@article{zhou2026place,
  title   = {Dimension Reduction When the Type of Signal Is Unknown},
  author  = {Zhou, Doudou},
  journal = {arXiv preprint arXiv:2612.48748},
  year    = {2026}
}
```

The code and the model are available under the MIT license. The pages in `docs` also contain a polynomial approximation of the Turbo color map (Copyright 2019 Google LLC, Apache License 2.0, see `docs/LICENSE-Apache-2.0.txt`), coefficients from the Cephes library of S. L. Moshier, translations of two routines of EISPACK, and the font Atkinson Hyperlegible Next (SIL Open Font License).
