// PLACE in the browser.  The steps are those of src/place_dr/place.py, and place.wasm (source: place.c) contains the network, the eigenvalues, and the gradient descent.
const SIZE = { Kew: 6272, Keb: 112, Kow: 6272, Oew: 1792, Oeb: 56, Oow: 1792, Qew: 6272, Qeb: 112, Qow: 6272, Vew: 1792, Veb: 32, Vow: 1792, aw: 448, ab: 4, e1w: 25312, e1b: 224, e2w: 25088, e2b: 112, ge: 56, go: 56, m1w: 125664, m1b: 224, m2w: 25088, m2b: 112, w1w: 25984, w1b: 224, w2w: 25088, w2b: 112, Sw: 112, r1w: 50848, r1b: 224, r2w: 224, r2b: 1, s1w: 51296, s1b: 224, s2w: 448, s2b: 2 };
const PAIR = 112, HIDDEN = 224;                                          // length of the vector of a pair of observations, hidden units of a learned function
const LAYERS = 6;

export async function load(wasm, parameters) {
  const C = (await WebAssembly.instantiate(wasm, {})).instance.exports, all = new Float32Array(parameters), W = {};
  let at = 0;
  for (const k in SIZE) { W[k] = all.subarray(at, at + SIZE[k]); at += SIZE[k]; }
  return { C, W };
}

// ---------------------------------------------------------------- memory of the WebAssembly program
const f32 = (C, count) => { const p = C.alloc(4 * count) >>> 0; if (!p) throw new Error("memory"); return p; };
const f64 = (C, count) => { const p = C.alloc(8 * count) >>> 0; if (!p) throw new Error("memory"); return p; };
const view32 = (C, p, count) => new Float32Array(C.memory.buffer, p, count), view64 = (C, p, count) => new Float64Array(C.memory.buffer, p, count);

// ---------------------------------------------------------------- the data.  X: array of columns, NaN for missing values
const sum = a => { let s = 0; for (const v of a) s += v; return s; }, sd = a => { const m = sum(a) / a.length; let s = 0; for (const v of a) s += (v - m) ** 2; return Math.sqrt(s / a.length); };
const median = a => { const b = Float64Array.from(a).sort(), k = b.length >> 1; return b.length % 2 ? b[k] : (b[k - 1] + b[k]) / 2; };
export function clean(X) {
  const Q = [];
  for (const x of X) {
    const seen = x.filter(v => !Number.isNaN(v)); if (!seen.length) continue;
    const m = seen.length < x.length ? median(seen) : 0, y = Float64Array.from(x, v => Number.isNaN(v) ? m : v), top = y.reduce((a, v) => Math.max(a, Math.abs(v)), 0);
    if (top > 0) { for (let i = 0; i < y.length; i++) y[i] /= top; if (sd(y) > 1e-12) Q.push(y); }
  }
  return Q;
}
const standardize = X => X.map(x => { const m = sum(x) / x.length, s = sd(x); return Float64Array.from(x, v => s > 1e-12 ? (v - m) / s : 0); });
const sorted = (count, less) => Array.from({ length: count }, (_, i) => i).sort((a, b) => less(a, b) || a - b);

// an order of the observations and an order and a sign of the variables that depend on the data alone
function canonical(X) {
  const Z = standardize(X), n = X[0].length, p = X.length, k = new Float64Array(n), row = new Float64Array(n);
  for (let i = 0; i < n; i++) { row.fill(0); for (const z of Z) { const a = z[i]; for (let j = 0; j < n; j++) row[j] += a * z[j]; } for (let j = 0; j < n; j++) k[i] += (row[j] / p) ** 3; }
  const top = k.reduce((a, v) => Math.max(a, Math.abs(v)), 0) || 1; for (let i = 0; i < n; i++) k[i] = Math.round(k[i] / top * 1e12) / 1e12;
  const o = sorted(n, (a, b) => { if (k[a] !== k[b]) return k[a] - k[b]; for (const x of X) if (x[a] !== x[b]) return x[a] - x[b]; return 0; });
  const Y = X.map(x => Float64Array.from(o, i => x[i])), c = standardize(Y).map(z => z.reduce((a, v, i) => a + v * Math.sin((i + 1) ** 2), 0)), j = sorted(p, (a, b) => Math.abs(c[a]) - Math.abs(c[b]));
  return { o, X: j.map(q => c[q] < 0 ? Y[q].map(v => -v) : Y[q]) };
}

// ---------------------------------------------------------------- the last step of the network
const silu = x => x / (1 + Math.exp(-Math.min(60, Math.max(-60, x))));
function two(W, a, b, t, outputs) {                                       // a network with one hidden layer, for one vector t
  const h = new Float64Array(HIDDEN), y = new Float64Array(outputs), A = W[a + "w"], B = W[b + "w"];
  t.forEach((v, i) => { for (let j = 0; j < HIDDEN; j++) h[j] += v * A[i * HIDDEN + j]; });
  for (let j = 0; j < HIDDEN; j++) { const v = silu(h[j] + W[a + "b"][j]); for (let q = 0; q < outputs; q++) y[q] += v * B[j * outputs + q]; }
  return y.map((v, q) => v + W[b + "b"][q]);
}
function ties(l, v, power) {                                              // average over the axes with the same eigenvalue up to rounding errors
  const out = new Float64Array(l.length);
  for (let a = 0, b; a < l.length; a = b) { b = a + 1; while (b < l.length && !(l[b - 1] - l[b] > 1e-4 * l[0])) b++; let s = 0; for (let i = a; i < b; i++) s += v[i] ** power; out.fill((s / (b - a)) ** (1 / power), a, b); }
  return out;
}

export function fit(model, X, progress = () => {}) {
  const { C, W } = model, D = clean(X), n = D[0]?.length ?? 0, p = D.length;
  if (n < 10 || p < 2) throw new Error("small");
  const { o, X: Y } = canonical(D), Z = standardize(Y); C.reset();
  const x = f32(C, n * p), xs = view32(C, x, n * p); for (let j = 0; j < p; j++) for (let i = 0; i < n; i++) xs[i * p + j] = Z[j][i];
  Object.keys(SIZE).slice(0, 29).forEach((k, i) => { const q = f32(C, SIZE[k]); view32(C, q, SIZE[k]).set(W[k]); C.weight(i, q); });
  if (!C.start(x, n, p)) throw new Error("memory");
  for (let l = 0; l < LAYERS; l++) { C.layer(); progress((l + 1) / LAYERS); }
  const S = f64(C, n * n), g_ = f64(C, 2 * PAIR), own_ = f64(C, n * (PAIR + 1)), mean_ = f64(C, n * PAIR), d_ = f64(C, n), e_ = f64(C, n);
  C.finish(S, g_, own_, mean_); C.eigen(S, d_, e_, n);
  const V = view64(C, S, n * n).slice(), l = view64(C, d_, n).slice().reverse().map(v => Math.max(v, 0)), g = view64(C, g_, 2 * PAIR).slice(), own = view64(C, own_, n * (PAIR + 1)).slice(n), mean = view64(C, mean_, n * PAIR).slice();      // V[n * (n - 1 - k) + i]: element i of eigenvector k
  const s = l.map(v => v * v / n), total = sum(s), ln = Math.log(n / 100), b = new Float64Array(n); let c = 0;
  for (let k = 0; k < n; k++) { c += s[k]; const y = two(W, "s1", "s2", [Math.log(s[k] + 1e-4), c, Math.log(k + 1), ln, ...g, total], 2); b[k] = l[k] * Math.exp(Math.min(3, Math.max(-3, y[1]))); }
  const length = ties(l, b, 2), recovered = Math.min(sum(length.map(v => v * v)) / n, 1), order = sorted(n, (i, j) => length[j] - length[i]), error = new Float64Array(n), Q = [];
  for (let i = 0; i < n; i++) {
    let q = 0; for (let k = 0; k < n; k++) q += (V[n * (n - 1 - k) + i] * length[k]) ** 2;
    error[o[i]] = (1.01 - recovered) * Math.exp(Math.min(6, Math.max(-6, two(W, "r1", "r2", [...own.subarray(i * PAIR, i * PAIR + PAIR), ...mean.subarray(i * PAIR, i * PAIR + PAIR), Math.log(q + 1e-3), Math.log(1.01 - recovered), ln], 1)[0])));
  }
  const curve = new Float64Array(n); c = 0;
  order.forEach((k, r) => { c += length[k] ** 2 / n; curve[r] = Math.min(c, 1); if (length[k] > 1e-9) { const v = V.subarray(n * (n - 1 - k), n * (n - k)); let top = 0; for (const u of v) if (Math.abs(u) > Math.abs(top)) top = u; const y = new Float64Array(n); for (let i = 0; i < n; i++) y[o[i]] = v[i] * Math.sign(top) * length[k]; Q.push(y); } });
  let d = 1; while (d < n && curve[d] - curve[d - 1] >= .01) d++;                                       // every dimension recovers at least 1% of the position
  return { n, p, d, curve, recovered: curve[n - 1], error, coordinates: Q };                       // coordinates: one array for each axis
}

// ---------------------------------------------------------------- visualization
function squares(C, D, Y, n) { const q = view64(C, D, n * n); q.fill(0); for (const y of Y) for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) q[i * n + j] += (y[i] - y[j]) ** 2; for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) q[j * n + i] = q[i * n + j]; }
function picture(C, Y, start, n, neighbors, progress = () => {}) {
  C.reset(); const D = f64(C, n * n), P = f64(C, n * n), t = f64(C, n), y = f64(C, 2 * n); squares(C, D, Y, n); view64(C, P, n * n).fill(0);
  for (const k of neighbors) C.neighbors(D, n, Math.log(k), P, t);
  const q = view64(C, P, n * n); for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) q[i * n + j] = q[j * n + i] = Math.max((q[i * n + j] + q[j * n + i]) / neighbors.length / (2 * n), 1e-12);
  const u = view64(C, y, 2 * n), m = start.map(s => sum(s) / n), s = sd(start[0]) + 1e-12; for (let i = 0; i < n; i++) for (const r of [0, 1]) u[2 * i + r] = (start[r][i] - m[r]) / s * 1e-4;
  if (!C.descent(y, n)) throw new Error("memory");
  for (let k = 0; k < 750; k += 50) { C.steps(P, n, k, k + 50, 250, Math.max(n / 48, Math.min(n / 6, 50)), y); progress((k + 50) / 750); }
  const r = view64(C, y, 2 * n); return [Float64Array.from({ length: n }, (_, i) => r[2 * i]), Float64Array.from({ length: n }, (_, i) => r[2 * i + 1])];
}
export function visualization(model, r, progress) {
  const all = sum(r.coordinates.map(y => sum(y.map(v => v * v)))), Y = r.coordinates.filter(y => sum(y.map(v => v * v)) > 1e-10 * all), K = []; for (let k = 2; k <= r.n / 2; k *= 2) K.push(k);
  return picture(model.C, Y, [r.coordinates[0], r.coordinates[1] ?? new Float64Array(r.n)], r.n, K, progress);
}

// ---------------------------------------------------------------- principal components and t-SNE, for comparison
export function pca(model, X, count = 50) {
  const { C } = model, Z = standardize(clean(X)), n = Z[0].length; C.reset(); const S = f64(C, n * n), d = f64(C, n), e = f64(C, n), q = view64(C, S, n * n); q.fill(0);
  for (const z of Z) for (let i = 0; i < n; i++) { const a = z[i]; for (let j = 0; j <= i; j++) q[i * n + j] += a * z[j]; } for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) q[j * n + i] = q[i * n + j];
  C.eigen(S, d, e, n); const V = view64(C, S, n * n), l = view64(C, d, n), Q = [];
  for (let k = n - 1; k >= 0 && Q.length < count; k--) if (l[k] > 1e-9 * l[n - 1]) Q.push(Float64Array.from(V.subarray(k * n, k * n + n), v => v * Math.sqrt(l[k])));
  return Q;
}
export const tsne = (model, Q, progress) => { const n = Q[0].length; return picture(model.C, Q, [Q[0], Q[1] ?? new Float64Array(n)], n, [Math.min(30, (n - 1) / 3)], progress); };
