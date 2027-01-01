import numpy as np
from place_dr import fit


def data(seed=0, n=80, p=60):
    r = np.random.default_rng(seed)
    g = r.integers(0, 3, n)
    return r.normal(size=(3, 5))[g] @ r.normal(size=(5, p)) + r.normal(size=(n, p)), g


def test_units_signs_and_order():
    X, _ = data()
    r = np.random.default_rng(1)
    o, j = r.permutation(len(X)), r.permutation(X.shape[1])
    Z = (X * np.exp(r.normal(size=X.shape[1])) * r.choice([-1, 1], X.shape[1]) + r.normal(size=X.shape[1]))[o][:, j]
    a, b = fit(X), fit(Z)
    assert np.allclose(a.coordinates(3)[o], b.coordinates(3), atol=1e-4)
    assert np.allclose(a.curve, b.curve, atol=1e-5)


def test_order_of_the_variables_in_symmetric_data():
    for X, tolerance in (
        (np.eye(40), 1e-4),
        (np.repeat(np.eye(15), 4, axis=0), 1e-4),
        (np.array(np.meshgrid(*[[-1.0, 1.0]] * 4)).reshape(4, -1).T, 0.02),  # rounding errors are amplified for this design
    ):  # several axes have the same eigenvalue
        a, b = (fit(Z).coordinates(len(X)) for Z in (X, X[:, ::-1]))
        assert np.allclose(
            np.linalg.norm(a[:, None] - a[None], axis=2), np.linalg.norm(b[:, None] - b[None], axis=2), atol=tolerance
        )


def test_output():
    X, g = data()
    r = fit(X)
    assert (
        r.coordinates(4).shape == (80, 4) and r.visualization().shape == (80, 2) and r.visualization(3).shape == (80, 3)
    )
    assert 1 <= r.d <= 80 and 0 <= r.recovered <= 1 and (np.diff(r.curve) >= -1e-9).all()
    Y = r.coordinates(2)
    near = np.argsort(((Y[:, None] - Y[None]) ** 2).sum(2) + np.diag([np.inf] * 80), 1)[:, :10]
    assert (g[near] == g[:, None]).mean() > 0.8


def test_missing_values_and_constant_variables():
    X, _ = data()
    X[0, 0] = np.nan
    X = np.c_[X, np.ones(len(X))]
    assert np.isfinite(fit(X).coordinates(2)).all()


def test_torch_visualization_is_finite():
    import pytest

    torch = pytest.importorskip("torch")
    x = np.random.default_rng(0).normal(size=(100, 30))
    for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        result = fit(x, device=device)
        assert np.isfinite(result.coordinates()).all()
        for d in (2, 3):
            y = result.visualization(d)
            assert y.shape == (len(x), d)
            assert np.isfinite(y).all()
            assert np.linalg.norm(y - y.mean(axis=0)) > 0
