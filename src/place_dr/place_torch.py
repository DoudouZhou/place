"""The network and the visualization of PLACE in PyTorch, for a graphics card.

    from place_dr import fit
    r = fit(X, device="cuda")          # the same parameters and the same formulas as in place.py; the coordinates agree up to rounding errors

place.py loads this file only if a device is given, so PyTorch is not needed otherwise."""

import math, numpy as np, torch


def _tree(P, dev):
    return {
        k: _tree(v, dev) if isinstance(v, dict) else torch.as_tensor(v, dtype=torch.float32, device=dev)
        for k, v in P.items()
    }


_ap = lambda q, x: x @ q["w"] + q["b"] if "b" in q else x @ q["w"]
_two = lambda a, b, x: _ap(b, torch.nn.functional.silu(_ap(a, x)))
_rms = lambda x, g: x / torch.sqrt((x**2).mean(-1, keepdim=True) + 1e-5) * g


def _center(M):  # the averages over the rows and over the columns subtracted
    return M - M.mean(0, keepdim=True) - M.mean(1, keepdim=True) + M.mean((0, 1), keepdim=True)


def _scaled(M, I):  # divided by the root mean square over the pairs of different observations; the elements on the diagonal by their own root mean square
    n = len(M)
    d = (M**2 * I).sum((0, 1))
    t = (M**2 * (1 - I)).sum((0, 1))
    return M * ((1 - I) / torch.sqrt(t / (n * (n - 1)) + 1e-2) + I / torch.sqrt(d / n + 1e-2))


def _layer(q, x, o, v, H, A, block, center=0, scale=0):
    n, p = x.shape
    c = q["Vo"]["w"].shape[0]
    h = H.shape[2]
    f = h // 2
    a_ = len(A)
    b_ = q["Vo"]["w"].shape[1] // a_
    k = q["Qo"]["w"].shape[1] // f
    avg = (
        lambda V, u: (A @ _ap(V, u).reshape(n, -1, a_, b_).permute(2, 0, 1, 3).reshape(a_, n, -1))
        .reshape(a_, n, -1, b_)
        .permute(1, 2, 0, 3)
        .reshape(n, u.shape[1], -1)
    )
    R = x - A.mean(0) @ x
    ex = 1 - (R**2).mean(0)
    R = R / torch.sqrt((R**2).mean(0) + 1e-6)
    same = (R * ((R @ R.T) @ R)).sum(0) / n**2 - (p - 1) / (n - 1)
    K = torch.zeros((h, n, n), device=x.device)
    w2 = torch.zeros(h, device=x.device)
    for i in range(0, p, block):
        s = slice(i, min(i + block, p))
        a, b = _rms(o[:, s], q["go"]), _rms(v[:, s], q["ge"])
        y = lambda t: _two(q["e1"], q["e2"], torch.cat([t * x[:, s, None], t * a, b], 2))
        e, m = y(1.0), y(-1.0)
        do, dv = (
            _ap(q["Oo"], avg(q["Vo"], a)) + ((e - m) / 2)[:, :, :c],
            _ap(q["Oe"], avg(q["Ve"], b)) + ((e + m) / 2)[:, :, c:],
        )
        o[:, s] += do
        v[:, s] += dv
        a, b = _rms(o[:, s], q["go"]), _rms(v[:, s], q["ge"])
        r = a.shape[1]
        one = torch.ones(r, device=x.device)
        t = torch.cat(
            [
                b.mean(0),
                (a**2).mean(0),
                torch.stack(
                    [
                        ex[s],
                        torch.log(torch.clamp(same[s], min=1.0)),
                        one * math.log(n / 100.0),
                        one * math.log(p / 100.0),
                    ],
                    1,
                ),
            ],
            1,
        )
        w = torch.nn.functional.softplus(_two(q["w1"], q["w2"], t))
        w2 += (w**2).sum(0)
        for u, Q, Kk, j in ((a, q["Qo"], q["Ko"], slice(0, f)), (b, q["Qe"], q["Ke"], slice(f, h))):
            G = lambda S: _ap(S, u).reshape(n, r, f, k).permute(2, 0, 1, 3)
            K[j] += (G(Q) * w[:, j].T[:, None, :, None]).reshape(f, n, -1) @ G(Kk).reshape(f, n, -1).transpose(1, 2)
    K = (K / torch.sqrt(w2 + 1e-9)[:, None, None]).permute(1, 2, 0)
    K = (K + K.transpose(0, 1)) / 2
    if center:
        K = _center(K)
    u = torch.asinh(H)
    s = u.permute(2, 0, 1)
    hh = (s @ s.transpose(1, 2)).permute(1, 2, 0) / math.sqrt(n)
    if center == 2:
        hh = _center(hh)
    I = torch.eye(n, device=x.device)
    J = [u, torch.asinh(K), torch.asinh(hh), I[:, :, None]]
    if scale:
        J += [_scaled(K, I[:, :, None]), _scaled(hh, I[:, :, None])]
    H = H + _two(q["m1"], q["m2"], torch.cat(J, 2))
    H = (H + H.transpose(0, 1)) / 2
    return o, v, H, torch.softmax(_ap(q["a"], H).permute(2, 0, 1) - 1e9 * I, -1)


@torch.no_grad()
def network(P, X, device="cuda", L=6, block=512):
    """the same output as network() in place.py"""
    from . import place as N

    key = str(device)
    W = P.setdefault("_torch", {})
    W[key] = W.get(key) or _tree({k: v for k, v in P.items() if k not in ("_torch", "options")}, device)
    T = W[key]
    x = torch.as_tensor(np.asarray(X, np.float32), device=device)
    n, p = x.shape
    q = T["R"]
    c = q["Vo"]["w"].shape[0]
    h = T["S"]["w"].shape[0]
    a = q["a"]["w"].shape[1]
    o = torch.zeros((n, p, c), device=device)
    v = o.clone()
    H = torch.zeros((n, n, h), device=device)
    A = ((1 - torch.eye(n, device=device)) / (n - 1)).expand(a, n, n)
    for _ in range(L):
        o, v, H, A = _layer(q, x, o, v, H, A, block, *P.get("options", (0, 0)))
    S = _ap(T["S"], H)[:, :, 0].double()
    S = (S - S.mean(0) - S.mean(1)[:, None] + S.mean()) / math.sqrt(n)
    l, V = torch.linalg.eigh((S + S.T) / 2)
    u = torch.asinh(H)
    m = u.mean((0, 1))
    g = torch.cat([m, torch.sqrt(((u - m) ** 2).mean((0, 1)))])
    f = lambda t: t.cpu().numpy()
    return N.last(P, f(l.flip(0)), f(V.flip(1)).copy(), f(g), f(u.diagonal(0, 0, 1).T), f(u.mean(1)))


@torch.no_grad()
def cubes(Z, device):
    """for every observation, the sum of the cubes of its inner products with all observations, with 64 bits"""
    Z = torch.as_tensor(Z, device=device, dtype=torch.float64)
    n, p = Z.shape
    return torch.cat([((Z[i : i + 2000] @ Z.T / p) ** 3).sum(1) for i in range(0, n, 2000)]).cpu().numpy()


def _neighbors(Y, targets, device, block):
    """n x n matrix of the neighbor probabilities, averaged over the entropies in targets; the same formulas as _neighbors in place.py.  Distances with 64 bits, the rest with 32 bits"""
    Y = torch.as_tensor(Y, device=device, dtype=torch.float64)
    n = len(Y)
    k = min(n - 2, 30)
    q = (Y**2).sum(1)
    P = torch.empty((n, n), device=device)
    for i in range(0, n, block):
        r = torch.arange(i, min(i + block, n), device=device)
        D = torch.addmm(q[r, None] + q, Y[r], Y.T, alpha=-2).clamp_(min=0)
        D[r - i, r] = torch.inf
        x = D.topk(k + 1, 1, largest=False)[0]
        m = x[:, :1]
        s = x[:, k:] - m
        D -= m
        D[r - i, r] = 0
        far = D.max(1, keepdim=True)[0]
        if bool((s <= 1e-12 * far).any()):  # many repeated observations: the first later distance that is not zero
            s = torch.where(s <= 1e-12 * far, torch.where(D > 1e-12 * far, D, torch.inf).min(1, keepdim=True)[0], s)
            s = torch.where(torch.isinf(s), 1.0, s)
        D = (D / s).float()
        t = torch.zeros((len(r), 1), device=device)
        p = torch.zeros_like(D)
        u, e = torch.empty_like(D), torch.empty_like(D)
        for h in targets:
            lo, hi = torch.full_like(t, -40.0), torch.full_like(t, 20.0)
            for _ in range(60):
                torch.mul(D, torch.exp(t), out=u)
                torch.neg(u, out=e).exp_()
                e[r - i, r] = 0
                Z = e.sum(1, keepdim=True)
                e.mul_(u)
                m1 = e.sum(1, keepdim=True) / Z
                v = e.mul_(u).nan_to_num_(0.0).sum(1, keepdim=True) / Z - m1**2
                x = torch.log(Z) + m1 - h
                lo, hi = torch.where(x > 0, t, lo), torch.where(x > 0, hi, t)
                new = t + x / v
                new = torch.where((new > lo) & (new < hi), new, (lo + hi) / 2)
                done = (x.abs() < 1e-5) | (hi - lo < 1e-5)
                t = torch.where(done, t, new)
                if bool(done.all()):
                    break
            torch.mul(D, -torch.exp(t), out=e).exp_()
            e[r - i, r] = 0
            p += e.div_(e.sum(1, keepdim=True))
        P[i : i + block] = p
    for i in range(0, n, block):  # symmetric, with sum one
        for j in range(i, n, block):
            A = (P[i : i + block, j : j + block] + P[j : j + block, i : i + block].T) / (2 * n * len(targets))
            P[i : i + block, j : j + block] = A.clamp_(min=1e-12)
            P[j : j + block, i : i + block] = A.T
    return P


def _forces(P, y, a, block, W, B):
    """the same sums as _forces in place.py.  The matrices are symmetric, so every pair of blocks is computed once; W and B are working memory"""
    n, d = y.shape
    A, R, Z = torch.zeros_like(y), torch.zeros_like(y), 0.0
    one = torch.cat([y, torch.ones_like(y[:, :1])], 1)
    for i in range(0, n, block):
        I = slice(i, min(i + block, n))
        for j in range(i, n, block):
            J = slice(j, min(j + block, n))
            size = (I.stop - i) * (J.stop - j)
            w, b = (M[:size].view(I.stop - i, J.stop - j) for M in (W, B))
            torch.sub(y[I, 0, None], y[None, J, 0], out=w).square_()
            for l in range(1, d):
                torch.sub(y[I, l, None], y[None, J, l], out=b)
                w.addcmul_(b, b)
            if a != 1:
                w /= a
            w.add_(1).reciprocal_()
            if a == 1:
                k = w
            else:
                k = w ** ((a + 1) / 2)
            Z = Z + k.sum() * (1 if i == j else 2)
            torch.mul(P[I, J], w, out=b)
            k = k.mul_(w) if a != 1 else w.square_()
            for S, M in ((A, b), (R, k)):
                s = M @ one[J]
                S[I] += s[:, d:] * y[I] - s[:, :d]
                if i != j:
                    s = M.T @ one[I]
                    S[J] += s[:, d:] * y[J] - s[:, :d]
    return A, R, Z - n


@torch.no_grad()
def picture(Y, targets, y, steps, early, lr, a, device="cuda", block=3000):
    """the visualization; the same formulas as _neighbors and _run in place.py"""
    P = _neighbors(Y, targets, device, block)
    y = torch.as_tensor(y, device=device, dtype=torch.float32)
    v, g = torch.zeros_like(y), torch.ones_like(y)
    c = 2 * (a + 1) / a
    W, B = (torch.empty(min(block, len(y)) ** 2, device=device) for _ in range(2))
    for t in range(steps):
        A, R, Z = _forces(P, y, a, block, W, B)
        G = c * ((12.0 if t < early else 1.0) * A - R / Z)
        g = torch.where(G * v < 0, g + 0.2, torch.clamp(g * 0.8, min=0.01))
        v = (0.5 if t < early else 0.8) * v - lr * g * G
        y = y + v
    return y.cpu().numpy().astype(float)
