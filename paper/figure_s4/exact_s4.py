"""Exact balanced posterior for Figure S4, concentrated skewness cases.

Enumerate feasible column sign vectors up to global sign. Conditional on each,
sum over all balanced row labels by dynamic programming. No labels are inputs.
"""
from itertools import product
import numpy as np
from scipy.special import softmax


def _column_groups(lp, lm):
    """Each support constraint fixes z_i*c_j, hence relative signs in its row."""
    n, p = lp.shape
    graph = [[] for _ in range(p)]
    for i in range(n):
        js = np.flatnonzero(np.isneginf(lp[i]) | np.isneginf(lm[i]))
        if not len(js):
            continue
        j = js[0]
        for k in js[1:]:
            s = 1 if np.isfinite(lp[i, j]) == np.isfinite(lp[i, k]) else -1
            graph[j].append((k, s))
            graph[k].append((j, s))
    group = np.full(p, -1, int)
    sign = np.ones(p, int)
    count = 0
    for root in range(p):
        if group[root] != -1:
            continue
        group[root] = count
        stack = [root]
        while stack:
            j = stack.pop()
            for k, s in graph[j]:
                if group[k] == -1:
                    group[k] = count
                    sign[k] = s*sign[j]
                    stack.append(k)
                elif sign[k] != s*sign[j]:
                    raise ValueError("Inconsistent support constraints")
        count += 1
    return group, sign, count


def _row_moments(plus, minus, target):
    """Log mass and signed moments of free rows with exactly target pluses."""
    r = len(plus)
    logmass = np.full(target+1, -np.inf)
    logmass[0] = 0.
    mean = np.zeros((target+1, r))
    second = np.zeros((target+1, r, r))
    for i, (a, b) in enumerate(zip(plus, minus)):
        # Descending counts leave both predecessor states unmodified.
        for h in range(min(i+1, target), -1, -1):
            pos = logmass[h-1]+a if h else -np.inf
            neg = logmass[h]+b
            logmass[h] = np.logaddexp(pos, neg)
            wp, wm = softmax([pos, neg])
            cross = wp*mean[h-1, :i] - wm*mean[h, :i]
            second[h, :i, :i] = wp*second[h-1, :i, :i] + wm*second[h, :i, :i]
            second[h, i, :i] = second[h, :i, i] = cross
            second[h, i, i] = 1.
            mean[h, :i] = wp*mean[h-1, :i] + wm*mean[h, :i]
            mean[h, i] = wp-wm
    return logmass[target], mean[target], second[target]


def exact(lp, lm):
    """Return (E[z z.T | X], feasible balanced column contexts modulo sign)."""
    lp, lm = np.asarray(lp, float), np.asarray(lm, float)
    n, p = lp.shape
    if lm.shape != lp.shape or n % 2 or p % 2 or p == 0 or n == 0:
        raise ValueError("Expected matching nonempty arrays of even dimensions")
    if not (np.isfinite(lp) | np.isfinite(lm)).all() or np.isnan(lp+lm).any():
        raise ValueError("Invalid or impossible cell likelihood")
    group, sign, count = _column_groups(lp, lm)
    if count > 18:
        raise ValueError("Too many column groups for enumeration; use the sampler")
    logweights, matrices = [], []
    # (z,c) and (-z,-c) have equal weight and the same zz.T. Fix c[0]=+1.
    for tail in product((-1, 1), repeat=count-1):
        c = sign*np.array((1,)+tail)[group]
        if c.sum():
            continue
        plus = np.where(c > 0, lp, lm).sum(axis=1)
        minus = np.where(c > 0, lm, lp).sum(axis=1)
        if not (np.isfinite(plus) | np.isfinite(minus)).all():
            continue
        free = np.isfinite(plus) & np.isfinite(minus)
        m = np.isneginf(minus).astype(float) - np.isneginf(plus)
        k = n//2 - np.count_nonzero(m > 0)
        if not 0 <= k <= free.sum():
            continue
        logz, m[free], sub = _row_moments(plus[free], minus[free], k)
        base = np.maximum(plus[~free], minus[~free]).sum()
        mat = np.outer(m, m)
        mat[np.ix_(free, free)] = sub
        matrices.append(mat)
        logweights.append(base+logz)
    if not matrices:
        raise ValueError("No feasible balanced sign configurations")
    result = np.tensordot(softmax(logweights), np.asarray(matrices), axes=(0, 0))
    np.fill_diagonal(result, 1.)
    return result, len(matrices)
