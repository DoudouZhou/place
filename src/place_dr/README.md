# PLACE: a foundation model for dimension reduction

[![A word is hidden in this data set. PLACE recovers 99.7% of the positions.](https://doudouzhou.github.io/place/figures/preview.png)](https://doudouzhou.github.io/place)

[Play the demo](https://doudouzhou.github.io/place) | [Run it on your own data](https://doudouzhou.github.io/place/try.html) | [Paper](https://arxiv.org/abs/2612.48748) | [Code](https://github.com/DoudouZhou/place) | [Hugging Face](https://huggingface.co/ddzhou/PLACE)

PLACE takes a data set and returns coordinates for further analysis and a visualization. It decides from the data how many dimensions are needed and how the observations are compared. You do not choose a distance, a number of neighbors, or any other parameter.

## Install

```bash
pip install place-dr            # needs numpy
pip install "place-dr[fast]"    # with numba, for a faster visualization
pip install "place-dr[gpu]"     # with PyTorch, for a graphics card
```

The trained model is part of the package (1.5 MB), so nothing else has to be downloaded.

## Use

This example uses images of digits from scikit-learn (`pip install scikit-learn`).

```python
from sklearn.datasets import load_digits
from place_dr import fit

X, digit = load_digits(return_X_y=True)
r = fit(X[:500])         # observations in rows, variables in columns

Y = r.coordinates()      # for regression, clustering, and distances
V = r.visualization()    # for a plot
```

| Output | Meaning |
|---|---|
| `r.d` | Number of dimensions, chosen by PLACE |
| `r.coordinates()`, `r.coordinates(5)` | Coordinates with this number of dimensions, or with five dimensions |
| `r.visualization()`, `r.visualization(3)` | Visualization in two or three dimensions |
| `r.recovered` | Estimated proportion of the positions that is recovered |
| `r.error` | Expected squared error of the position of each observation |

With a graphics card, use `fit(X, device="cuda")`. PLACE is intended for data sets with at least 40 observations and 15 variables. [How to use it](https://github.com/DoudouZhou/place/blob/main/USAGE.md) contains the computing time and more examples.

## Reference

```bibtex
@article{zhou2026place,
  title   = {Dimension Reduction When the Type of Signal Is Unknown},
  author  = {Zhou, Doudou},
  journal = {arXiv preprint arXiv:2612.48748},
  year    = {2026}
}
```
