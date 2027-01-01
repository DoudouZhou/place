"""Computing times of the coordinates and the visualization on a graphics card.   python times_gpu_visualization.py
The time does not depend on the values of the parameters, so random parameters are used."""

import math, time, json, os, numpy as np, torch

D = os.environ.get("DEV", "cuda")
F = torch.nn.functional
sh = dict(
    Ke=(32, 64, 1),
    Ko=(32, 64, 0),
    Oe=(32, 32, 1),
    Oo=(32, 32, 0),
    Qe=(32, 64, 1),
    Qo=(32, 64, 0),
    Ve=(32, 32, 1),
    Vo=(32, 32, 0),
    a=(64, 4, 1),
    e1=(65, 128, 1),
    e2=(128, 64, 1),
    m1=(193, 128, 1),
    m2=(128, 64, 1),
    w1=(68, 128, 1),
    w2=(128, 64, 1),
    S=(64, 1, 0),
)
g0 = torch.Generator().manual_seed(0)
q = {
    k: ((torch.randn(i, o, generator=g0) * 0.05).to(D), (torch.randn(o, generator=g0) * 0.05).to(D) if b else 0.0)
    for k, (i, o, b) in sh.items()
}
one32 = torch.ones(32, device=D)
ap = lambda s, x: x @ q[s][0] + q[s][1]
two = lambda a, b, x: ap(b, F.silu(ap(a, x)))
rms = lambda x: x / torch.sqrt((x**2).mean(-1, keepdim=True) + 1e-5) * one32


def layer(x, o, v, H, A, block):
    n, p = x.shape
    c = 32
    h = 64
    f = 32
    a_ = 4
    b_ = 8
    k = 2
    avg = (
        lambda V, u: (A @ ap(V, u).reshape(n, -1, a_, b_).permute(2, 0, 1, 3).reshape(a_, n, -1))
        .reshape(a_, n, -1, b_)
        .permute(1, 2, 0, 3)
        .reshape(n, u.shape[1], -1)
    )
    R = x - A.mean(0) @ x
    ex = 1 - (R**2).mean(0)
    R = R / torch.sqrt((R**2).mean(0) + 1e-6)
    same = (R * ((R @ R.T) @ R)).sum(0) / n**2 - (p - 1) / (n - 1)
    K = torch.zeros((h, n, n), device=D)
    w2 = torch.zeros(h, device=D)
    for i in range(0, p, block):
        s = slice(i, min(i + block, p))
        a, b = rms(o[:, s]), rms(v[:, s])
        y = lambda t: two("e1", "e2", torch.cat([t * x[:, s, None], t * a, b], 2))
        e, m = y(1.0), y(-1.0)
        do, dv = ap("Oo", avg("Vo", a)) + ((e - m) / 2)[:, :, :c], ap("Oe", avg("Ve", b)) + ((e + m) / 2)[:, :, c:]
        o[:, s] += do
        v[:, s] += dv
        a, b = rms(o[:, s]), rms(v[:, s])
        r = a.shape[1]
        u1 = torch.ones(r, device=D)
        t = torch.cat(
            [
                b.mean(0),
                (a**2).mean(0),
                torch.stack(
                    [
                        ex[s],
                        torch.log(torch.clamp(same[s], min=1.0)),
                        u1 * math.log(n / 100.0),
                        u1 * math.log(p / 100.0),
                    ],
                    1,
                ),
            ],
            1,
        )
        w = F.softplus(two("w1", "w2", t))
        w2 += (w**2).sum(0)
        for u, Q, Kk, j in ((a, "Qo", "Ko", slice(0, f)), (b, "Qe", "Ke", slice(f, h))):
            G = lambda S: ap(S, u).reshape(n, r, f, k).permute(2, 0, 1, 3)
            K[j] += (G(Q) * w[:, j].T[:, None, :, None]).reshape(f, n, -1) @ G(Kk).reshape(f, n, -1).transpose(1, 2)
    K = (K / torch.sqrt(w2 + 1e-9)[:, None, None]).permute(1, 2, 0)
    K = (K + K.transpose(0, 1)) / 2
    u = torch.asinh(H)
    s = u.permute(2, 0, 1)
    hh = (s @ s.transpose(1, 2)).permute(1, 2, 0) / math.sqrt(n)
    I = torch.eye(n, device=D)
    H = H + two("m1", "m2", torch.cat([u, torch.asinh(K), torch.asinh(hh), I[:, :, None]], 2))
    H = (H + H.transpose(0, 1)) / 2
    return o, v, H, torch.softmax(ap("a", H).permute(2, 0, 1) - 1e9 * I, -1)


def network(X, L=6, block=512):
    x = torch.as_tensor(np.asarray(X, np.float32), device=D)
    n, p = x.shape
    o = torch.zeros((n, p, 32), device=D)
    v = o.clone()
    H = torch.zeros((n, n, 64), device=D)
    A = ((1 - torch.eye(n, device=D)) / (n - 1)).expand(4, n, n)
    for _ in range(L):
        o, v, H, A = layer(x, o, v, H, A, block)
    S = ap("S", H)[:, :, 0].double()
    S = (S - S.mean(0) - S.mean(1)[:, None] + S.mean()) / math.sqrt(n)
    l, V = torch.linalg.eigh((S + S.T) / 2)
    u = torch.asinh(H)
    return l.cpu().numpy(), V.cpu().numpy(), u.mean((0, 1)).cpu().numpy(), u.mean(1).cpu().numpy()


def picture(C, steps=750, early=250):
    y = torch.as_tensor(C, device=D, dtype=torch.float64)
    n = len(y)
    d = torch.cdist(y, y) ** 2
    off = ~torch.eye(n, dtype=torch.bool, device=D)
    d = d - torch.where(off, d, torch.inf).min(1, keepdim=True)[0]
    s = torch.sort(torch.where(off, d, torch.inf), 1)[0][:, min(n - 2, 30)] + 1e-300
    P = torch.zeros_like(d)
    T = [math.log(2.0**j) for j in range(1, 40) if 2.0**j <= n / 2]
    for h in T:
        lo = torch.full((n,), -20.0, device=D, dtype=torch.float64)
        hi = -lo
        for _ in range(60):
            b = (torch.exp((lo + hi) / 2) / s)[:, None]
            e = torch.exp(-b * d) * off
            Z = e.sum(1)
            up = torch.log(Z) + (e * d * b).sum(1) / Z > h
            m = (lo + hi) / 2
            lo = torch.where(up, m, lo)
            hi = torch.where(up, hi, m)
        e = torch.exp(-(torch.exp((lo + hi) / 2) / s)[:, None] * d) * off
        P += e / e.sum(1, keepdim=True) / len(T)
    P = torch.clamp((P + P.T) / (2 * n), min=1e-12)
    y = y[:, :2] / y[:, 0].std() * 1e-4
    v = torch.zeros_like(y)
    g = torch.ones_like(y)
    lr = max(n / 48.0, min(n / 6.0, 50.0))
    for t in range(steps):
        s = (y**2).sum(1)
        w = 1 / (1 + torch.clamp(s[:, None] + s[None] - 2 * y @ y.T, min=0))
        w.fill_diagonal_(0)
        M = 4 * ((12.0 if t < early else 1.0) * P - w / w.sum()) * w
        G = M.sum(1)[:, None] * y - M @ y
        g = torch.where(G * v < 0, g + 0.2, torch.clamp(g * 0.8, min=0.01))
        v = (0.5 if t < early else 0.8) * v - lr * g * G
        y = y + v
    return y.cpu().numpy()


def fit(X):
    n, p = X.shape
    X = (X - X.mean(0)) / X.std(0)
    rows = int(np.clip(5e6 // p, 300, 1000))
    if n <= rows:
        return network(X)
    m = rows // 2
    o = np.random.default_rng(0).permutation(n)
    for r in np.array_split(o[m:], int(np.ceil((n - m) / (rows - m)))):
        Z = X[np.r_[o[:m], r]]
        network((Z - Z.mean(0)) / Z.std(0))


@torch.no_grad()
def main(S):
    r = np.random.default_rng(5)
    R = []
    ck = lambda: (torch.cuda.synchronize() if D == "cuda" else None, time.perf_counter())[1]
    network(r.normal(size=(300, 100)))
    picture(r.normal(size=(300, 5)))
    for n, p, k in S:
        A = []
        B = []
        for _ in range(k):
            Z = r.normal(size=(n, 3)) * [3, 2, 1]
            X = Z @ r.normal(size=(3, p)) + r.normal(size=(n, p))
            c = ck()
            fit(X)
            A.append(ck() - c)
            c = ck()
            picture(Z)
            B.append(ck() - c)
        R.append(
            [
                n,
                p,
                round(float(np.mean(A)), 3),
                round(float(np.mean(B)), 3),
                round(torch.cuda.max_memory_allocated() / 2**30, 2) if D == "cuda" else 0,
            ]
        )
        print(R[-1], flush=True)
        json.dump(R, open("t.json", "w"))


if __name__ == "__main__":
    print(torch.__version__, torch.cuda.get_device_name(0) if D == "cuda" else "cpu")
    main(
        eval(
            os.environ.get(
                "SZ",
                "[(300,100,5),(900,100,5),(1000,1000,3),(1000,10000,1),(2000,100,1),(5000,100,1),(10000,100,1),(10000,1000,1)]",
            )
        )
    )
    print("DONE")
