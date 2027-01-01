# How to use PLACE

[Play the demo](https://doudouzhou.github.io/place) shows what PLACE does, and the [browser version](https://doudouzhou.github.io/place/try.html) applies it to your own data without an installation. This page describes the use in Python.

## Install

```bash
pip install git+https://github.com/DoudouZhou/place                          # needs numpy
pip install "place-dr[fast] @ git+https://github.com/DoudouZhou/place"       # with numba, for a faster visualization
pip install "place-dr[gpu] @ git+https://github.com/DoudouZhou/place"        # with PyTorch, for a graphics card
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
| `r.curve` | `r.curve[d-1]` is the estimated proportion that `d` coordinates recover |
| `r.error` | Expected squared error of the position of each observation |

With a graphics card, use `fit(X, device="cuda")`.

[`examples/scikit_learn.py`](examples/scikit_learn.py) applies PLACE to four well-known data sets. PLACE chooses 14, 7, 7, and 2 dimensions for them. The colors show the known classes, which the model has not seen.

![Visualizations of the data sets digits, breast cancer, wine, and iris](docs/figures/examples.png)

## Coordinates or visualization?

* Use the coordinates for regression, clustering, and the comparison of distances.
* Use the visualization to see which observations are close. It is computed from the same estimated positions but distorts large distances, as every method for visualization does. As for t-SNE, the plot can look different on another computer, because the iterations amplify rounding errors. The coordinates do not have this property.
* `r.recovered` tells you whether you can trust the result. For 46 public data sets, PLACE kept 88% of the neighbors after variables were added if this proportion was at least 80%, and 53% if it was below 50%. If it is close to zero, the data contain little structure that can be recovered. Do not interpret apparent groups then.
* If `r.error[i]` is large, the data do not determine the position of observation `i` precisely.

## What the result does not depend on

The coordinates do not change when you reorder, rescale, or shift the variables or reverse their signs. A nonlinear transformation, such as the logarithm, changes the result.

Variables that are computed from the others, such as ratios and weighted sums, have little influence. When such variables were added to 46 public data sets, the coordinates kept 72% of the 10 nearest neighbors on average, compared with 40% for PCA.

## Data and computing time

* PLACE is intended for data sets with at least 40 observations and 15 variables. Data sets with more than 1000 observations are divided into parts that share reference observations.
* Missing values are imputed by the median of the variable. Represent categorical variables by indicator variables.
* Seconds for the coordinates plus seconds for the visualization:

| Observations | Variables | Graphics card (NVIDIA RTX PRO 6000) | One CPU core |
|---|---|---|---|
| 300 | 100 | 0.04 + 0.2 | 6.7 + 0.1 |
| 1000 | 1000 | 0.8 + 0.2 | 169 + 0.6 |
| 2000 | 100 | 1.3 + 0.2 | 210 + 3 |
| 5000 | 100 | 4.0 + 0.5 | 616 + 18 |
| 10,000 | 100 | 8.4 + 2.0 | 1376 + 73 |

  The CPU times are for the installation with numba. The coordinates were timed on an Intel Xeon core with 2.3 GHz and the visualization on one with 2.6 GHz. By default, the visualization uses all cores. Its first call takes about five seconds longer, because the program is compiled.
