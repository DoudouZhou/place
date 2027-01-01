"""Recordings (Section 5.2).  Every variable is one time point, or one channel at one time point, of a raw signal, so its mean is close to zero.  The groups are known from the recording.
All comparisons in a collection are used, with at most 100 observations in each group.
  engine   FordA (hfawaz/cd-diagram): 500 time points of engine noise, with against without a fault, 5 disjoint random samples of 100 + 100 observations
  sounds   ESC-10 (karolpiczak/ESC-50): 10 kinds of sound, 40 recordings each, 256 time points at 8.82 kHz around the loudest point of the recording, all 45 pairs
  speakers AudioMNIST: 6 of the 60 speakers drawn at random, the middle 256 time points at 8 kHz of 100 random recordings, all 15 pairs
  machine  MathWorks bearing data (MFPT): 256 time points at 48.8 kHz, 100 stretches spread over each recording, every faulty recording against baseline_1, 17 pairs
  brain    BCI competition IV 2a (bregydoc/bcidatasetIV2a): 9 persons, 22 channels at 32 time points (62.5 Hz, 0.5 to 1.0 s after the cue), every two persons with 100 random trials each (36 pairs), and left against right hand within a person (9 pairs)
"""

import os, glob, numpy as np, csv

F = os.environ["PLACE_DIR"] + "/.cache/recordings/"
from scipy.io import wavfile, loadmat
from scipy.signal import decimate


def pairs(kind, G):
    K = sorted(G)
    return [(kind, f"{a} vs {b}", G[a], G[b]) for i, a in enumerate(K) for b in K[i + 1 :]]


def engine():
    D = np.vstack([np.loadtxt(F + f"cd-diagram/FordA/FordA_{t}.tsv") for t in ("TRAIN", "TEST")])
    y = D[:, 0]
    X = D[:, 1:]
    r = np.random.default_rng(1)
    u = np.unique(y)
    I = [r.permutation(np.flatnonzero(y == v)) for v in u]
    return [
        ("engine", f"draw {k+1}", X[I[0][100 * k : 100 * k + 100]], X[I[1][100 * k : 100 * k + 100]]) for k in range(5)
    ]


def sounds(L=256):
    G = {}
    for d in csv.DictReader(open(F + "ESC-50/meta/esc50.csv")):
        if d["esc10"] != "True":
            continue
        fs, x = wavfile.read(F + "ESC-50/audio/" + d["filename"])
        x = decimate(x.astype(float), 5)
        c = int(np.argmax(np.abs(x)))
        s = min(max(c - L // 2, 0), len(x) - L)
        G.setdefault(d["category"], []).append(x[s : s + L])
    return pairs("sounds", {k: np.array(v) for k, v in G.items()})


def speakers(L=256):
    G = {}
    r = np.random.default_rng(2)
    for p in [
        F + "AudioMNIST/data/" + k for k in ("12", "31", "32", "47", "48", "57")
    ]:  # six of the 60 speakers, drawn at random
        f = sorted(glob.glob(p + "/*.wav"))
        R = []
        for i in r.permutation(len(f)):
            fs, x = wavfile.read(f[i])
            x = decimate(x.astype(float), fs // 8000)
            if len(x) >= L:
                s = (len(x) - L) // 2
                R.append(x[s : s + L])
            if len(R) == 100:
                break
        G["speaker " + os.path.basename(p)] = np.array(R)
    return pairs("speakers", G)


def machine(L=256):
    def rec(f):
        b = loadmat(f)["bearing"][0, 0]
        sr = float(np.ravel(b["sr"])[0])
        x = np.ravel(b["gs"]).astype(float)
        x = decimate(x, 2) if sr > 90000 else x
        s = np.linspace(0, len(x) - L, 100).astype(int)
        return x[s[:, None] + np.arange(L)]

    fs = sorted(glob.glob(F + "RollingElementBearingFaultDiagnosis-Data/*_data/*.mat"))
    N = {os.path.basename(f)[:-4]: f for f in fs}
    A = rec(N["baseline_1"])
    return [("machine", k + " vs baseline", A, rec(f)) for k, f in sorted(N.items()) if not k.startswith("baseline")]


def brain():
    G = {}
    H = []
    r = np.random.default_rng(3)
    for k in range(1, 10):
        z = np.load(F + f"bcidatasetIV2a/A0{k}T.npz", allow_pickle=False)
        s = z["s"][:, :22].astype(float)
        t = np.ravel(z["etyp"]).astype(int)
        o = np.ravel(z["epos"]).astype(int)
        s = np.nan_to_num(s)
        cut = lambda c: np.array(
            [decimate(s[q + 125 : q + 253], 4, axis=0).ravel() for q in o[t == c] if q + 253 <= len(s)]
        )
        T = {c: cut(c) for c in (769, 770, 771, 772)}
        A = np.vstack(list(T.values()))
        G[f"person {k}"] = A[r.permutation(len(A))[:100]]
        H.append(("brain, hand", f"person {k}: left vs right hand", T[769], T[770]))
    return pairs("brain, person", G) + H


def load():
    return engine() + sounds() + speakers() + machine() + brain()


if __name__ == "__main__":
    import collections

    for f in (engine, sounds, speakers, machine, brain):
        try:
            J = f()
        except Exception as e:
            print(f.__name__, "failed", repr(e)[:300])
            continue
        A = np.vstack([j[2] for j in J[:12]] + [j[3] for j in J[:12]])
        print(
            f.__name__,
            len(J),
            collections.Counter(j[0] for j in J),
            "first",
            J[0][1],
            J[0][2].shape,
            J[0][3].shape,
            "finite",
            np.isfinite(A).all(),
            "typical |column mean| / sd",
            round(float(np.median(np.abs(A.mean(0)) / (A.std(0) + 1e-12))), 3),
            "smallest group",
            min(min(len(j[2]), len(j[3])) for j in J),
        )
