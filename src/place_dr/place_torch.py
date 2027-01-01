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
def picture(D, targets, y, steps, early, lr, a, device="cuda"):
    """neighbor probabilities, averaged over the entropies in targets, and the gradient steps of the visualization; the same formulas as _cond and _run in place.py"""
    D = torch.as_tensor(D, device=device, dtype=torch.float64)
    n = len(D)
    off = ~torch.eye(n, dtype=torch.bool, device=device)
    D = D - torch.where(off, D, torch.inf).min(1, keepdim=True)[0]
    s = torch.sort(torch.where(off, D, torch.inf), 1)[0][:, min(n - 2, 30)] + 1e-300
    P = torch.zeros_like(D)
    # After row shifting the diagonal can be negative. Avoid overflow before applying the mask.
    D = D.masked_fill(~off, 0.0)
    for Hh in targets:
        lo, hi = torch.full((n,), -20.0, device=device, dtype=torch.float64), torch.full(
            (n,), 20.0, device=device, dtype=torch.float64
        )
        for _ in range(60):
            b = (torch.exp((lo + hi) / 2) / s)[:, None]
            e = torch.exp(-b * D) * off
            Z = e.sum(1)
            up = torch.log(Z) + (e * D * b).sum(1) / Z > Hh
            m = (lo + hi) / 2
            lo = torch.where(up, m, lo)
            hi = torch.where(up, hi, m)
        e = torch.exp(-(torch.exp((lo + hi) / 2) / s)[:, None] * D) * off
        P += e / e.sum(1, keepdim=True) / len(targets)
    P = torch.clamp((P + P.T) / (2 * n), min=1e-12)
    y = torch.as_tensor(y, device=device, dtype=torch.float64)
    v = torch.zeros_like(y)
    g = torch.ones_like(y)
    ex, c = (a + 1) / 2, 2 * (a + 1) / a
    for t in range(steps):
        s = (y**2).sum(1)
        w = 1 / (1 + torch.clamp(s[:, None] + s[None] - 2 * y @ y.T, min=0) / a)
        w.fill_diagonal_(0)
        k = w if a == 1 else w**ex
        M = c * ((12.0 if t < early else 1.0) * P - k / k.sum()) * w
        G = M.sum(1)[:, None] * y - M @ y
        g = torch.where(G * v < 0, g + 0.2, torch.clamp(g * 0.8, min=0.01))
        v = (0.5 if t < early else 0.8) * v - lr * g * G
        y = y + v
    return y.cpu().numpy()
