"""Two groups that differ only in the variances of the variables, so their means carry no information."""

import numpy as np
from place_dr import fit

r = np.random.default_rng(1)
group = np.repeat([0, 1], 100)
sign = np.where(group == 0, 1, -1)[:, None] * r.permutation(np.repeat([1, -1], 50))
X = r.normal(size=(200, 100)) * np.sqrt(np.where(sign > 0, 4 / 3, 2 / 3))

result = fit(X)
print("suggested number of dimensions:", result.d)
print("estimated proportion of the latent position that is recovered: %.2f" % result.recovered)

Y = result.coordinates(2)
near = np.argsort(((Y[:, None] - Y[None]) ** 2).sum(2) + np.diag([np.inf] * 200), 1)[:, :10]
print("proportion of the ten nearest neighbors from the same group: %.2f" % (group[near] == group[:, None]).mean())
