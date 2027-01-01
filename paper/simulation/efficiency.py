"""Efficiencies in Theorem 4 and Remark D.3 for normal data, computed exactly.

For each variable, v is the vector of the N = n(n-1)/2 distances and w the vector of the products psi(x_i)psi(x_i').
Both covariance matrices commute with the permutations of the observations, so they have three common eigenspaces
(dimensions 1, n-1, n(n-3)/2), and the efficiency is the largest value of c^2/s, where c and s are the eigenvalues of
Cov(v,w) and Cov(v). For standardized variables z = (x - mean)/sd, z is independent of the mean and of sd, which
reduces every expectation to moments of normal variables. A simulation for n = 6 checks the formulas.
Run: python3 efficiency.py
"""

import numpy as np
from itertools import product
from math import exp, gamma, lgamma, log, pi, sqrt


def abs_moment(k):
    return 2 ** (k / 2) * gamma((k + 1) / 2) / sqrt(pi)


def wick(idx, S):
    if len(idx) == 0:
        return 1.0
    if len(idx) % 2:
        return 0.0
    a, r = idx[0], idx[1:]
    return sum(S[a][r[i]] * wick(r[:i] + r[i + 1 :], S) for i in range(len(r)))


def mul(A, B):
    C = {}
    for (a, x), (b, y) in product(A.items(), B.items()):
        k = tuple(i + j for i, j in zip(a, b))
        C[k] = C.get(k, 0) + x * y
    return C


def efficiency(n, h, standardized):
    """h = 2: squared Euclidean distance, h = 1: Manhattan distance; returns the three values for mean and variance"""
    r2 = sqrt(2)
    S = [[0] * 4 for _ in range(4)]  # U = (x1-x2)/sqrt2, V = (x1+x2)/2 - mean, y3, y4 with y = x - mean
    S[1][1] = 0.5 - 1 / n
    S[2][2] = S[3][3] = 1 - 1 / n
    S[2][3] = S[3][2] = S[1][2] = S[2][1] = S[1][3] = S[3][1] = -1 / n
    Y = {
        1: {(1, 0, 0, 0): 1 / r2, (0, 1, 0, 0): 1.0},
        2: {(1, 0, 0, 0): -1 / r2, (0, 1, 0, 0): 1.0},
        3: {(0, 0, 1, 0): 1.0},
        4: {(0, 0, 0, 1): 1.0},
    }
    E = lambda P: sum(
        co * r2**h * abs_moment(h + a) * wick((1,) * b + (2,) * c + (3,) * d, S)
        for (a, b, c, d), co in P.items()
        if a % 2 == 0
    )
    mom = (
        (lambda k: exp((k / 2) * log(2 / n) + lgamma((n - 1 + k) / 2) - lgamma((n - 1) / 2))) if standardized else None
    )
    Ez = (lambda P, deg: E(P) / mom(h + deg)) if standardized else (lambda P, deg: E(P))
    s2 = mom(2) if standardized else 1.0
    s4 = mom(4) if standardized else 1.0
    den = mom(2 * h) if standardized else 1.0
    phi0 = Ez({(0, 0, 0, 0): 1.0}, 0)
    sq = lambda k: mul(Y[k], Y[k])
    mean = lambda k, l: phi0 / n + s2 * Ez(mul(Y[k], Y[l]), 2)

    def var(k, l):
        a = (
            3 / n**2 * phi0
            + s2 / n * (Ez(sq(k), 2) + Ez(sq(l), 2) + 4 * Ez(mul(Y[k], Y[l]), 2))
            + s4 * Ez(mul(sq(k), sq(l)), 4)
        )
        b = 2 * phi0 / n + s2 * (Ez(sq(k), 2) + Ez(sq(l), 2))
        return (a - b + phi0) / 2

    q = (2.0, 1 / 3 + 2 * sqrt(3) / pi, 4 / pi) if h == 1 else (12.0, 6.0, 4.0)
    eig = lambda a2, a1, a0: np.array(
        [a2 + 2 * (n - 2) * a1 + (n - 2) * (n - 3) / 2 * a0, a2 + (n - 4) * a1 - (n - 3) * a0, a2 - 2 * a1 + a0]
    )
    s = eig(*[v / den - phi0**2 for v in q])
    out = []
    for f in (mean, var):
        c = eig(f(1, 2), f(1, 3), f(3, 4))
        out.append(np.where(s > 1e-8, c**2 / np.maximum(s, 1e-30), 0))
    return out


def simulate(n, h, standardized, B=400000, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((B, n))
    z = x
    if standardized:
        z = x - x.mean(1, keepdims=True)
        z = z / np.sqrt((z**2).mean(1, keepdims=True))
    iu = np.triu_indices(n, 1)
    v = np.abs(z[:, iu[0]] - z[:, iu[1]]) ** h
    S = np.cov(v.T)
    out = []
    for psi in (x, (x**2 - 1) / sqrt(2)):
        w = psi[:, iu[0]] * psi[:, iu[1]]
        C = (v - v.mean(0)).T @ w / B
        out.append(np.linalg.eigvalsh(C.T @ np.linalg.pinv(S, rcond=1e-6) @ C).max())
    return out


if __name__ == "__main__":
    for std in (False, True):
        for h, name in ((2, "Euclidean"), (1, "Manhattan")):
            for n in (4, 6, 10, 20, 50, 200, 1000):
                m, v = efficiency(n, h, std)
                chk = "  simulation %.3f %.3f" % tuple(simulate(n, h, std)) if n == 6 else ""
                print(
                    "%-12s %-9s n=%4d  mean %.4f  variance %.4f%s"
                    % ("standardized" if std else "raw", name, n, m.max(), v.max(), chk)
                )
