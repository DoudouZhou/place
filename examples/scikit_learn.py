"""PLACE for four well-known data sets.   pip install scikit-learn matplotlib   python scikit_learn.py   (less than a minute)"""

import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine
from place_dr import fit

figure, panels = plt.subplots(1, 4, figsize=(13, 3.6), layout="constrained")
for panel, (name, load, n) in zip(
    panels,
    (
        ("Digits", load_digits, 500),
        ("Breast cancer", load_breast_cancer, 569),
        ("Wine", load_wine, 178),
        ("Iris", load_iris, 150),
    ),
):
    X, group = load(return_X_y=True)
    X, group = X[:n], group[:n]  # the first 500 images of digits, and all observations of the other data sets
    r = fit(X)
    panel.scatter(*r.visualization().T, c=group, cmap="tab10", vmin=-0.5, vmax=9.5, s=9)
    panel.set(title=f"{name}, {n} × {X.shape[1]}", xticks=[], yticks=[])
    print(f"{name}: {100 * r.recovered:.0f}% of the positions can be recovered, suggested number of dimensions {r.d}")
figure.savefig("scikit_learn.png", dpi=200)
