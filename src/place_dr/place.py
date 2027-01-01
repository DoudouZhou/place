"""PLACE: Pretrained LAtent Coordinate Estimation, a foundation model for dimension reduction.

    from place_dr import fit
    r = fit(X)              # X: data set with n observations in rows and p numeric variables in columns.  Missing values are imputed by the median of the variable
    r.coordinates(d)        # n x d estimated coordinates, for further analysis (regression, clustering, distances between groups).  Without d: the number of dimensions that PLACE chooses
    r.visualization()       # n x 2 visualization that aims to preserve the neighborhoods, visualization(3) for three dimensions
    r.curve                 # r.curve[d-1]: proportion of the latent position that the first d coordinates recover, computed without knowing the position
    r.recovered             # the last value of the curve.  A small value means that most of the position cannot be recovered from the data, or that there is no structure
    r.error                 # expected squared error of every observation, on a scale on which the mean squared distance from the center is one
    r.d                     # number of dimensions, chosen from the data: every dimension recovers at least 1 % of the position.  fit(X, gain=.02) requires 2 %

There is nothing to tune: no number of dimensions, no distance, and no number of neighbors. The model is not trained on X.
The result does not change when the variables are reordered, rescaled, shifted, or reversed in sign, and it follows a reordering of the observations.
Data sets with more observations than `rows` are divided into parts that share `anchors` randomly selected observations.
Needs numpy.  numba makes the visualization many times faster.  The parameters are in place.npz beside this file."""

import os, warnings, numpy as np

try:
    import numba as _nb
except Exception:
    _nb = None
_W = {}


def weights(path=None):
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "place.npz")
    if path not in _W:
        z = np.load(path, allow_pickle=False)
        P = {}
        for k in z.files:
            if k == "options":  # center, scale
                P[k] = tuple(int(t) for t in z[k])
                continue
            q = P
            *a, b = k.split("/")
            for s in a:
                q = q.setdefault(s, {})
            q[b] = z[k].astype(np.float32)
        _W[path] = P
    return _W[path]


# ---------------------------------------------------------------- the network: L layers with the same functions
_ap = lambda q, x: (x.reshape(-1, x.shape[-1]) @ q["w"]).reshape(x.shape[:-1] + (-1,)) + (
    q["b"] if "b" in q else np.float32(0)
)
_act = lambda x: x / (1 + np.exp(-np.clip(x, -60, 60)))
_two = lambda a, b, x: _ap(b, _act(_ap(a, x)))
_ash = np.arcsinh


def _soft(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


_rms = lambda x, g: x / np.sqrt((x**2).mean(-1, keepdims=True) + np.float32(1e-5)) * g


def _center(M):  # the averages over the rows and over the columns subtracted
    return M - M.mean(0, keepdims=True) - M.mean(1, keepdims=True) + M.mean((0, 1), keepdims=True)


def _scaled(M):  # divided by the root mean square over the pairs of different observations; the elements on the diagonal by their own root mean square
    n = len(M)
    d = M[np.arange(n), np.arange(n)]
    t = (M**2).sum((0, 1)) - (d**2).sum(0)
    e = np.sqrt((d**2).mean(0) + np.float32(1e-2))
    M = M / np.sqrt(t / (n * (n - 1)) + np.float32(1e-2))
    M[np.arange(n), np.arange(n)] = d / e
    return M


def _layer(q, x, o, v, H, A, block, center=0, scale=0):
    """One layer.  The variables are processed in blocks, so that the memory does not grow with the square of anything but n."""
    n, p = x.shape
    c = q["Vo"]["w"].shape[0]
    h = H.shape[2]
    f = h // 2
    a_ = len(A)
    b_ = q["Vo"]["w"].shape[1] // a_
    k = q["Qo"]["w"].shape[1] // f
    B = [slice(i, i + block) for i in range(0, p, block)]
    F32 = np.float32
    avg = (
        lambda V, u: (A @ _ap(V, u).reshape(n, -1, a_, b_).transpose(2, 0, 1, 3).reshape(a_, n, -1))
        .reshape(a_, n, -1, b_)
        .transpose(1, 2, 0, 3)
        .reshape(n, u.shape[1], -1)
    )
    R = x - A.mean(0) @ x
    ex = 1 - (R**2).mean(0)
    R = R / np.sqrt((R**2).mean(0) + F32(1e-6))
    same = (R * ((R @ R.T) @ R)).sum(0) / n**2 - (p - 1) / (
        n - 1
    )  # proportion explained by similar observations, number of nearly identical variables
    K = np.zeros((h, n, n), F32)
    w2 = np.zeros(h, F32)
    for s in B:
        a, b = _rms(o[:, s], q["go"]), _rms(v[:, s], q["ge"])
        y = lambda t: _two(q["e1"], q["e2"], np.concatenate([t * x[:, s, None], t * a, b], 2))
        e, m = y(F32(1)), y(F32(-1))
        do, dv = (
            _ap(q["Oo"], avg(q["Vo"], a)) + ((e - m) / 2)[:, :, :c],
            _ap(q["Oe"], avg(q["Ve"], b)) + ((e + m) / 2)[:, :, c:],
        )
        o[:, s] += do
        v[:, s] += dv
        a, b = _rms(o[:, s], q["go"]), _rms(v[:, s], q["ge"])
        r = a.shape[1]
        t = np.concatenate(
            [
                b.mean(0),
                (a**2).mean(0),
                np.stack(
                    [
                        ex[s],
                        np.log(np.maximum(same[s], 1.0)),
                        np.full(r, np.log(n / 100.0)),
                        np.full(r, np.log(p / 100.0)),
                    ],
                    1,
                ),
            ],
            1,
        ).astype(F32)
        w = np.logaddexp(_two(q["w1"], q["w2"], t), F32(0))
        w2 += (w**2).sum(0)
        for u, Q, Kk, i in ((a, q["Qo"], q["Ko"], slice(0, f)), (b, q["Qe"], q["Ke"], slice(f, h))):
            G = lambda S: _ap(S, u).reshape(n, r, f, k).transpose(2, 0, 1, 3)
            K[i] += (G(Q) * w[:, i].T[:, None, :, None]).reshape(f, n, -1) @ G(Kk).reshape(f, n, -1).transpose(0, 2, 1)
    K = (K / np.sqrt(w2 + F32(1e-9))[:, None, None]).transpose(1, 2, 0)
    K = (K + K.transpose(1, 0, 2)) / 2
    if center:
        K = _center(K)
    u = _ash(H)
    s = np.ascontiguousarray(u.transpose(2, 0, 1))
    hh = (s @ s.transpose(0, 2, 1)).transpose(1, 2, 0) / F32(np.sqrt(n))
    if center == 2:
        hh = _center(hh)
    I = [u, _ash(K), _ash(hh), np.eye(n, dtype=F32)[:, :, None]]
    if scale:
        I += [_scaled(K), _scaled(hh)]
    H = H + _two(q["m1"], q["m2"], np.concatenate(I, 2).astype(F32, copy=False))
    H = (H + H.transpose(1, 0, 2)) / 2
    return (
        o,
        v,
        H,
        _soft(np.ascontiguousarray(_ap(q["a"], H).transpose(2, 0, 1)) - F32(1e9) * np.eye(n, dtype=F32)),
    )  # contiguous arrays, because older versions of numpy multiply others very slowly


def network(P, X, L=6, block=512):
    """X standardized -> eigenvectors and lengths of the axes, S = V diag(length) V', and the expected squared error of every observation"""
    with np.errstate(all="ignore"):
        x = np.asarray(X, np.float32)
        n, p = x.shape
        q = P["R"]
        c = q["Vo"]["w"].shape[0]
        h = P["S"]["w"].shape[0]
        a = q["a"]["w"].shape[1]
        o = np.zeros((n, p, c), np.float32)
        v = o.copy()
        H = np.zeros((n, n, h), np.float32)
        A = np.tile((1 - np.eye(n, dtype=np.float32)) / (n - 1), (a, 1, 1))
        for _ in range(L):
            o, v, H, A = _layer(q, x, o, v, H, A, block, *P.get("options", (0, 0)))
        S = _ap(P["S"], H)[:, :, 0].astype(float)
        S = (S - S.mean(0) - S.mean(1)[:, None] + S.mean()) / np.sqrt(n)
        l, V = np.linalg.eigh((S + S.T) / 2)
        u = _ash(H)
        return last(
            P,
            l[::-1],
            V[:, ::-1],
            np.concatenate([u.mean((0, 1)), u.std((0, 1))]),
            u[np.arange(n), np.arange(n)],
            u.mean(1),
        )


def _ties(l, v):
    """root mean square of v over the axes with the same eigenvalue l up to rounding errors, because the eigenvectors of these axes are not unique"""
    g = np.cumsum(np.r_[True, l[:-1] - l[1:] > 1e-4 * l[0]]) - 1
    return np.sqrt(np.bincount(g, v**2)[g] / np.bincount(g)[g])


def last(P, l, V, g, own_, mean_):
    """lengths of the axes and expected errors, from the eigenvalues l, the eigenvectors V, and averages of the pair vectors"""
    with np.errstate(all="ignore"):
        n = len(l)
        l = np.maximum(l, 0)
        s = l**2 / n
        k = np.arange(1, n + 1.0)
        ln = np.log(n / 100.0)
        t = np.concatenate(
            [
                np.stack([np.log(s + 1e-4), np.cumsum(s), np.log(k)], 1),
                np.full((n, 1), ln),
                np.tile(g, (n, 1)),
                np.full((n, 1), s.sum()),
            ],
            1,
        ).astype(np.float32)
        y = _two(P["s1"], P["s2"], t).astype(float)
        length = _ties(l, l * np.exp(np.clip(y[:, 1], -3, 3)))
        R2 = min((length**2).sum() / n, 1.0)
        own = ((V * length) ** 2).sum(1)
        t = np.concatenate(
            [own_, mean_, np.stack([np.log(own + 1e-3), np.full(n, np.log(1.01 - R2)), np.full(n, ln)], 1)], 1
        ).astype(np.float32)
        return V, length, (1.01 - R2) * np.exp(np.clip(_two(P["r1"], P["r2"], t)[:, 0].astype(float), -6, 6))


# ---------------------------------------------------------------- the map: neighbor probabilities as in t-SNE, averaged over the perplexities 2, 4, 8, ..., n/2
def _cond_np(D, H):
    n = len(D)
    D = D + np.diag([np.inf] * n)
    D = D - D.min(1, keepdims=True)
    s = np.sort(D, 1)[:, min(n - 2, 30)] + 1e-300
    lo, hi = np.full(n, -20.0), np.full(n, 20.0)
    E = np.where(np.isinf(D), 0, D)
    for _ in range(60):
        b = np.exp((lo + hi) / 2) / s
        e = np.exp(-b[:, None] * D)
        Z = e.sum(1)
        up = np.log(Z) + (e * E).sum(1) * b / Z > H
        m = (lo + hi) / 2
        lo = np.where(up, m, lo)
        hi = np.where(up, hi, m)
    e = np.exp(-(np.exp((lo + hi) / 2) / s)[:, None] * D)
    return e / e.sum(1, keepdims=True)


def _run_np(P, y, steps, early, lr, a):
    v = np.zeros_like(y)
    g = np.ones_like(y)
    e = (a + 1) / 2
    c = 2 * (a + 1) / a
    for t in range(steps):
        s = (y**2).sum(1)
        w = 1 / (1 + np.maximum(s[:, None] + s[None] - 2 * y @ y.T, 0) / a)
        np.fill_diagonal(w, 0)
        k = w if a == 1 else w**e
        M = c * ((12.0 if t < early else 1.0) * P - k / k.sum()) * w
        G = M.sum(1)[:, None] * y - M @ y
        g = np.where(G * v < 0, g + 0.2, np.maximum(g * 0.8, 0.01))
        v = (0.5 if t < early else 0.8) * v - lr * g * G
        y = y + v
    return y


if _nb:
    _keep = __name__.endswith("place")  # compiled code is kept on disk only under the file's own name

    @_nb.njit(cache=_keep)
    def _cond(D, H):
        n = len(D)
        P = np.zeros((n, n))
        for i in range(n):
            m = np.inf
            for j in range(n):
                if j != i and D[i, j] < m:
                    m = D[i, j]
            s = np.sort(D[i])[min(n - 1, 31)] - m + 1e-300
            lo, hi = -20.0, 20.0
            for _ in range(60):
                b = np.exp((lo + hi) / 2) / s
                Z = 0.0
                a = 0.0
                for j in range(n):
                    if j != i:
                        e = np.exp(-b * (D[i, j] - m))
                        Z += e
                        a += e * b * (D[i, j] - m)
                if np.log(Z) + a / Z > H:
                    lo = (lo + hi) / 2
                else:
                    hi = (lo + hi) / 2
            for j in range(n):
                if j != i:
                    P[i, j] = np.exp(-b * (D[i, j] - m)) / Z
        return P

    @_nb.njit(fastmath=True, cache=_keep)
    def _run(P, y, steps, early, lr, a):
        n, d = y.shape
        v = np.zeros_like(y)
        gain = np.ones_like(y)
        G = np.zeros_like(y)
        q = np.zeros((n, n))
        e = -(a + 1) / 2
        c = 2 * (a + 1) / a
        for t in range(steps):
            ee = 12.0 if t < early else 1.0
            mom = 0.5 if t < early else 0.8
            Z = 0.0
            for i in range(n):
                for j in range(i):
                    s = 0.0
                    for k in range(d):
                        s += (y[i, k] - y[j, k]) ** 2
                    w = 1 / (1 + s / a)
                    q[i, j] = w
                    Z += 2 * (w if a == 1.0 else w ** (-e))
            G[:] = 0.0
            for i in range(n):
                for j in range(i):
                    w = q[i, j]
                    m = c * (ee * P[i, j] - (w if a == 1.0 else w ** (-e)) / Z) * w
                    for k in range(d):
                        g = m * (y[i, k] - y[j, k])
                        G[i, k] += g
                        G[j, k] -= g
            for i in range(n):
                for k in range(d):
                    gain[i, k] = gain[i, k] + 0.2 if G[i, k] * v[i, k] < 0 else max(gain[i, k] * 0.8, 0.01)
                    v[i, k] = mom * v[i, k] - lr * gain[i, k] * G[i, k]
                    y[i, k] += v[i, k]
        return y

else:
    _cond, _run = _cond_np, _run_np


def _sq(C):
    s = (C**2).sum(1)
    D = np.maximum(s[:, None] + s[None] - 2 * C @ C.T, 0)
    np.fill_diagonal(D, 0)
    return D


def _axes(V, l):
    o = np.argsort(-l, kind="stable")
    V, l = V[:, o], l[o]
    s = np.sign(V[np.abs(V).argmax(0), np.arange(V.shape[1])])
    return V * s * l, l


class Result:
    def __init__(self, Y, sizes, error, gain, back, device=None):
        self._Y = Y
        self._back = back
        self._device = device
        self.n = len(Y)
        self.curve = np.minimum(np.cumsum(sizes**2) / self.n, 1.0)
        self.recovered = float(self.curve[-1])
        self.error = error[back]
        self.d = max(1, int((np.diff(np.r_[0.0, self.curve]) >= gain).sum()))  # every dimension recovers at least the proportion gain

    def coordinates(self, d=None):
        """The first d coordinates of the observations, for further analysis.  d: number of dimensions, by default the suggested number self.d"""
        return self._Y[self._back][:, : self.d if d is None else int(d)].copy()

    def visualization(self, d=2, perplexity=None):
        """A visualization in d = 2 or 3 dimensions that aims to preserve the neighborhoods.  perplexity: effective number of neighbors, if a single one is wanted.  Otherwise all of them have the same weight."""
        n = self.n
        Y = self._Y[:, (self._Y**2).sum(0) > 1e-10 * (self._Y**2).sum()]
        D = _sq(Y)
        target = [
            np.log(k)
            for k in ([float(perplexity)] if perplexity else [2.0**j for j in range(1, 40) if 2.0**j <= n / 2])
        ]
        y = self._Y[:, : int(d)].copy()
        y = y - y.mean(0)
        y = y / (y[:, 0].std() + 1e-12) * 1e-4
        step = (750, 250, max(n / 48.0, min(n / 6.0, 50.0)), float(max(d - 1, 1)))
        if self._device is not None:
            from . import place_torch as T_

            return T_.picture(D, target, y, *step, self._device)[self._back]
        P = np.zeros((n, n))
        for t in target:  # one matrix at a time, because each needs 8 n^2 bytes
            P += _cond(D, t)
        P /= len(target)
        P = np.maximum((P + P.T) / (2 * n), 1e-12)
        return _run(P.copy(), y.copy(), *step)[self._back]

    position, map = coordinates, visualization  # the names in the programs of the paper


def _clean(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or len(X) < 10 or X.shape[1] < 2:
        raise ValueError("X must have at least 10 observations and 2 variables")
    if np.isinf(X).any():
        raise ValueError("X contains infinite values")
    bad = np.isnan(X)
    if bad.any():
        X = X[:, ~bad.all(0)]
        bad = np.isnan(X)
        warnings.warn(f"{bad.sum()} of {bad.size} values are missing and were imputed by the median of the variable")
        X = np.where(bad, np.nanmedian(X, 0), X)
    m = np.abs(X).max(0)
    X = X[:, m > 0] / m[m > 0]
    X = np.ascontiguousarray(X[:, X.std(0) > 1e-12])  # constant variables are removed, whatever their unit
    if X.shape[1] < 2:
        raise ValueError("fewer than 2 variables vary")
    return X


def _z(X):
    s = X.std(0)
    return (X - X.mean(0)) / np.where(s > 1e-12, s, np.inf)


def _canon(X):
    """An order of the observations and an order and a sign of the variables that depend on the data alone, so that the result does not depend on how the data set was written down."""
    Z = _z(X)
    n, p = Z.shape
    k = np.concatenate([((Z[i : i + 2000] @ Z.T / p) ** 3).sum(1) for i in range(0, n, 2000)])
    k = np.round(k / (np.abs(k).max() or 1.0), 12)
    o = np.argsort(k, kind="stable") if len(np.unique(k)) == n else np.lexsort(np.vstack([X.T[::-1], k]))
    X = X[o]
    c = np.sin(np.arange(1.0, n + 1) ** 2) @ _z(X)
    j = np.argsort(np.abs(c), kind="stable")
    return o, np.ascontiguousarray(X[:, j] * np.where(c[j] < 0, -1.0, 1.0))


def fit(X, path=None, gain=0.01, rows=None, anchors=None, seed=0, device=None):
    """device: None for the processor with numpy, or a device of PyTorch, such as "cuda" for a graphics card"""
    network = globals()["network"]
    if device is not None:
        from . import place_torch as T_

        network = lambda P, X: T_.network(P, X, device)
    X = _clean(X)
    P = weights(path)
    n, p = X.shape
    rows = rows or int(np.clip(5e6 // p, 300, 1000))
    anchors = anchors or rows // 2
    o, X = _canon(X)
    back = np.argsort(o)  # smaller parts when there are many variables, to limit the memory
    if n <= rows:
        V, l, e = network(P, _z(X))
        Y, l = _axes(V, l)
        return Result(Y, l, e, gain, back, device)
    K = min(100, anchors)
    o = np.random.default_rng(seed).permutation(n)
    A, rest = o[:anchors], o[anchors:]
    parts = np.array_split(rest, int(np.ceil(len(rest) / (rows - anchors))))
    Ys, E = [], np.zeros(n)  # parts with common observations, rotated onto each other
    for r in parts:
        V, l, e = network(P, _z(X[np.r_[A, r]]))
        Y, l = _axes(V, l)
        Ys.append(Y[:, :K])
        E[r] = e[anchors:]
        E[A] += e[:anchors] / len(parts)

    def turn(Y, G):
        m, g = Y.mean(0), G.mean(0)
        U, _, Vt = np.linalg.svd((Y - m).T @ (G - g))
        return lambda Q: (Q - m) @ (U @ Vt) + g

    G = Ys[0][:anchors]
    for _ in range(3):
        F = [turn(Y[:anchors], G) for Y in Ys]
        G = np.mean([f(Y[:anchors]) for f, Y in zip(F, Ys)], 0)
    F = [turn(Y[:anchors], G) for Y in Ys]
    Y = np.zeros((n, K))
    Y[A] = G
    for f, r, y in zip(F, parts, Ys):
        Y[r] = f(y[anchors:])
    U, s, _ = np.linalg.svd(Y - Y.mean(0), full_matrices=False)
    return Result(U * s, s, E, gain, back, device)


def reduce(X, d=None, path=None):
    return fit(X, path).coordinates(d)
