/* PLACE in WebAssembly, for the page docs/try.html.  The formulas are those of src/place_dr/place.py, and place.js calls these functions.
   clang --target=wasm32 -O3 -msimd128 -fno-math-errno -fno-trapping-math -fno-signed-zeros -nostdlib -Wl,--no-entry -Wl,--export-dynamic -o place.wasm place.c */
#include <wasm_simd128.h>
#define EXPORT __attribute__((visibility("default")))
#define HEADS 4
#define NB 8              /* dimension of a head */
#define NV (HEADS * NB)
#define NC 56             /* length of o and v */
#define NH 112            /* length of the vector of a pair of observations */
#define NF (NH / 2)
#define NM 224            /* hidden units of a learned function */
#define NP (5 * NH + 1)   /* length of the input of the function for the pairs */
typedef unsigned int u32;
typedef v128_t v4;
typedef double dbl;
extern unsigned char __heap_base;

/* ------------------------------------------------------------------ memory */
static u32 top_ = 0;
EXPORT void reset(void) { top_ = (u32)&__heap_base; }
EXPORT void *alloc(u32 bytes) {
  if (!top_) reset();
  u32 p = (top_ + 63) & ~63u;
  unsigned long long end = (unsigned long long)p + bytes;
  unsigned long long have = (unsigned long long)__builtin_wasm_memory_size(0) * 65536u;
  if (end > have && __builtin_wasm_memory_grow(0, (u32)((end - have + 65535) / 65536)) == (__SIZE_TYPE__)-1) return 0;
  top_ = (u32)end;
  return (void *)p;
}
void *memset(void *d, int c, __SIZE_TYPE__ n) { unsigned char *volatile q = d; unsigned char *p = q; for (__SIZE_TYPE__ i = 0; i < n; i++) p[i] = (unsigned char)c; return d; }
void *memcpy(void *d, const void *s, __SIZE_TYPE__ n) { unsigned char *volatile q = d; unsigned char *p = q; const unsigned char *r = s; for (__SIZE_TYPE__ i = 0; i < n; i++) p[i] = r[i]; return d; }

void *memmove(void *d, const void *s, __SIZE_TYPE__ n) { unsigned char *volatile q = d; unsigned char *p = q; const unsigned char *r = s; if (p < r) for (__SIZE_TYPE__ i = 0; i < n; i++) p[i] = r[i]; else for (__SIZE_TYPE__ i = n; i-- > 0;) p[i] = r[i]; return d; }

/* ------------------------------------------------------------------ elementary functions, four values at a time
   exp4 and log4 use the polynomials of expf and logf in the Cephes library of S. L. Moshier (https://www.netlib.org/cephes) */
#define F(x) wasm_f32x4_splat(x)
#define ADD wasm_f32x4_add
#define SUB wasm_f32x4_sub
#define MUL wasm_f32x4_mul
#define DIV wasm_f32x4_div
static inline v4 mad(v4 a, v4 b, v4 c) { return ADD(MUL(a, b), c); }
static inline v4 exp4(v4 x) {
  x = wasm_f32x4_pmin(wasm_f32x4_pmax(x, F(-87.3f)), F(88.3f));
  v4 k = wasm_f32x4_nearest(MUL(x, F(1.44269504088896341f)));
  v4 r = SUB(SUB(x, MUL(k, F(0.693359375f))), MUL(k, F(-2.12194440e-4f)));
  v4 y = mad(mad(mad(mad(mad(F(1.9875691500E-4f), r, F(1.3981999507E-3f)), r, F(8.3334519073E-3f)), r, F(4.1665795894E-2f)), r, F(1.6666665459E-1f)), r, F(5.0000001201E-1f));
  y = ADD(ADD(MUL(MUL(y, r), r), r), F(1.f));
  return MUL(y, wasm_i32x4_shl(wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(k), wasm_i32x4_splat(127)), 23));
}
static inline v4 log4(v4 x) {
  v4 e = wasm_f32x4_convert_i32x4(wasm_i32x4_sub(wasm_u32x4_shr(x, 23), wasm_i32x4_splat(126)));
  v4 m = wasm_v128_or(wasm_v128_and(x, wasm_i32x4_splat(0x007fffff)), wasm_i32x4_splat(0x3f000000));
  v4 s = wasm_f32x4_lt(m, F(0.707106781186547524f));
  v4 t = wasm_v128_and(m, s);
  m = ADD(SUB(m, F(1.f)), t);
  e = SUB(e, wasm_v128_and(F(1.f), s));
  v4 z = MUL(m, m);
  v4 y = mad(mad(mad(mad(mad(mad(mad(mad(F(7.0376836292E-2f), m, F(-1.1514610310E-1f)), m, F(1.1676998740E-1f)), m, F(-1.2420140846E-1f)), m, F(1.4249322787E-1f)), m, F(-1.6668057665E-1f)), m, F(2.0000714765E-1f)), m, F(-2.4999993993E-1f)), m, F(3.3333331174E-1f));
  y = MUL(MUL(y, m), z);
  y = SUB(mad(e, F(-2.12194440e-4f), y), MUL(F(.5f), z));
  return mad(e, F(0.693359375f), ADD(m, y));
}
static inline v4 log1p4(v4 z) {                                                 /* z >= 0 */
  v4 y = DIV(z, ADD(z, F(2.f))), w = MUL(y, y), a = MUL(MUL(F(2.f), y), mad(mad(mad(mad(F(1 / 9.f), w, F(1 / 7.f)), w, F(1 / 5.f)), w, F(1 / 3.f)), w, F(1.f)));
  return wasm_v128_bitselect(a, log4(ADD(z, F(1.f))), wasm_f32x4_lt(z, F(.4f)));
}
static inline v4 asinh4(v4 x) {
  v4 a = wasm_f32x4_abs(x), q = MUL(a, a), y = log1p4(ADD(a, DIV(q, ADD(F(1.f), wasm_f32x4_sqrt(ADD(q, F(1.f)))))));
  return wasm_v128_bitselect(x, y, wasm_i32x4_splat(0x80000000));
}
static inline v4 silu4(v4 x) { return DIV(x, ADD(F(1.f), exp4(wasm_f32x4_neg(x)))); }
#define EACH(name, fun) static void name(float *x, int n) { int i = 0; for (; i + 4 <= n; i += 4) wasm_v128_store(x + i, fun(wasm_v128_load(x + i))); \
  if (i < n) { float t[4] = {0, 0, 0, 0}; for (int j = i; j < n; j++) t[j - i] = x[j]; wasm_v128_store(t, fun(wasm_v128_load(t))); for (int j = i; j < n; j++) x[j] = t[j - i]; } }
EACH(asinh_, asinh4)
EACH(silu_, silu4)
static inline v4 softplus4(v4 x) { return ADD(wasm_f32x4_pmax(x, F(0.f)), log1p4(exp4(wasm_f32x4_neg(wasm_f32x4_abs(x))))); }
EACH(softplus_, softplus4)
static inline float sqrtf_(float x) { return __builtin_sqrtf(x); }
static float log_(float x) { float t[4]; wasm_v128_store(t, log4(F(x))); return t[0]; }

/* ------------------------------------------------------------------ products of matrices:  C = A B or C += A B,  A: N x L, B: L x M (or its transpose) */
static float *pack_ = 0;
static u32 packed_ = 0;
static void kernel4(int L, const float *a, int lda, const float *b, float *c, int ldc, int add) {
  const float *a0 = a, *a1 = a + lda, *a2 = a1 + lda, *a3 = a2 + lda;
  v4 x0 = F(0), y0 = x0, x1 = x0, y1 = x0, x2 = x0, y2 = x0, x3 = x0, y3 = x0;
  for (int l = 0; l < L; l++, b += 8) {
    v4 p = wasm_v128_load(b), q = wasm_v128_load(b + 4), s;
    s = wasm_v128_load32_splat(a0 + l); x0 = mad(s, p, x0); y0 = mad(s, q, y0);
    s = wasm_v128_load32_splat(a1 + l); x1 = mad(s, p, x1); y1 = mad(s, q, y1);
    s = wasm_v128_load32_splat(a2 + l); x2 = mad(s, p, x2); y2 = mad(s, q, y2);
    s = wasm_v128_load32_splat(a3 + l); x3 = mad(s, p, x3); y3 = mad(s, q, y3);
  }
#define PUT(r, x, y) { float *t = c + (r) * ldc; if (add) { x = ADD(x, wasm_v128_load(t)); y = ADD(y, wasm_v128_load(t + 4)); } wasm_v128_store(t, x); wasm_v128_store(t + 4, y); }
  PUT(0, x0, y0) PUT(1, x1, y1) PUT(2, x2, y2) PUT(3, x3, y3)
}
static void kernel1(int L, const float *a, const float *b, float *c, int add) {
  v4 x = F(0), y = x;
  for (int l = 0; l < L; l++, b += 8) { v4 s = wasm_v128_load32_splat(a + l); x = mad(s, wasm_v128_load(b), x); y = mad(s, wasm_v128_load(b + 4), y); }
  int ldc = 0; PUT(0, x, y)
}
static void product(float *C, int ldc, const float *A, int lda, const float *B, int ldb, int N, int L, int M, int transposed, int upper, int add) {
  for (int c0 = 0; c0 < M; c0 += 8) {
    int w = M - c0 < 8 ? M - c0 : 8;
    float *q = pack_;
    if (transposed) for (int l = 0; l < L; l++, q += 8) for (int j = 0; j < 8; j++) q[j] = j < w ? B[(c0 + j) * ldb + l] : 0;
    else if (w == 8) for (int l = 0; l < L; l++, q += 8) { const float *b = B + l * ldb + c0; wasm_v128_store(q, wasm_v128_load(b)); wasm_v128_store(q + 4, wasm_v128_load(b + 4)); }
    else for (int l = 0; l < L; l++, q += 8) for (int j = 0; j < 8; j++) q[j] = j < w ? B[l * ldb + c0 + j] : 0;
    int R = upper && c0 + 8 < N ? c0 + 8 : N, i = 0;
    if (w == 8) {
      for (; i + 4 <= R; i += 4) kernel4(L, A + i * lda, lda, pack_, C + i * ldc + c0, ldc, add);
      for (; i < R; i++) kernel1(L, A + i * lda, pack_, C + i * ldc + c0, add);
    } else {
      float t[32];
      for (; i + 4 <= R; i += 4) { kernel4(L, A + i * lda, lda, pack_, t, 8, 0); for (int r = 0; r < 4; r++) for (int j = 0; j < w; j++) { float *c = C + (i + r) * ldc + c0 + j; *c = t[r * 8 + j] + (add ? *c : 0); } }
      for (; i < R; i++) { kernel1(L, A + i * lda, pack_, t, 0); for (int j = 0; j < w; j++) { float *c = C + i * ldc + c0 + j; *c = t[j] + (add ? *c : 0); } }
    }
  }
}
static void affine(float *out, const float *X, int N, int L, const float *W, const float *b, int M, int ldw) {
  product(out, M, X, L, W, ldw, N, L, M, 0, 0, 0);
  if (b) for (int i = 0; i < N; i++) for (int j = 0; j < M; j++) out[i * M + j] += b[j];
}

/* ------------------------------------------------------------------ the network */
enum { KeW, KeB, KoW, OeW, OeB, OoW, QeW, QeB, QoW, VeW, VeB, VoW, aW, aB, e1W, e1B, e2W, e2B, ge, go, m1W, m1B, m2W, m2B, w1W, w1B, w2W, w2B, SW, WEIGHTS };
static const float *P[WEIGHTS];
static int n, p, BL;
static float *x, *o, *v, *H, *A, *K, *U, *HH, *Mean, *R, *T, *G, *ex, *same;
static dbl *row_;
static float *a_, *b_, *in_, *h1, *h2, *q1, *q2, *z1, *z2, *head, *avg_, *t_, *w_, *pair, *pairh, *pairo;
#define NEW(name, count) if (!(name = alloc((u32)(count) * 4u))) return 0
EXPORT void weight(int i, const float *q) { P[i] = q; }
EXPORT int start(float *X, int n__, int p__) {                             /* X: n x p, standardized.  Returns 0 if there is not enough memory */
  x = X; n = n__; p = p__; BL = p < 64 ? p : 64; int N = n * n, r = n * BL;
  u32 longest = 600; if ((u32)n > longest) longest = n; if ((u32)p > longest) longest = p; if ((u32)(2 * BL) > longest) longest = 2 * BL;
  NEW(pack_, longest * 8);
  NEW(o, n * p * NC); NEW(v, n * p * NC); NEW(H, N * NH); NEW(A, HEADS * N); NEW(K, NH * N); NEW(U, NH * N); NEW(HH, NH * N); NEW(Mean, N); NEW(R, n * p); NEW(T, n * p); NEW(G, N); NEW(ex, p); NEW(same, p); if (!(row_ = alloc((u32)n * 8u))) return 0;
  NEW(a_, r * NC); NEW(b_, r * NC); NEW(in_, r * (NC + 1)); NEW(h1, r * NM); NEW(h2, r * NM); NEW(q1, r * NH); NEW(q2, r * NH); NEW(z1, r * NV); NEW(z2, r * NV); NEW(head, n * BL * NB); NEW(avg_, n * BL * NB); NEW(t_, BL * NM); NEW(w_, BL * NH);
  NEW(pair, 256 * NP); NEW(pairh, 256 * NM); NEW(pairo, 256 * NH);
  for (int i = 0; i < n * p * NC; i++) o[i] = v[i] = 0;
  for (int i = 0; i < N * NH; i++) H[i] = 0;
  for (int h = 0; h < HEADS; h++) for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) A[(h * n + i) * n + j] = i == j ? 0.f : 1.f / (n - 1);
  return 1;
}
static void unit(float *to, const float *from, const float *g, int r, int s0) {                       /* a block of variables, every vector divided by its root mean square */
#pragma clang fp reassociate(on)

  for (int i = 0; i < n; i++) for (int j = 0; j < r; j++) {
    const float *q = from + (i * p + s0 + j) * NC; float *t = to + (i * r + j) * NC, s = 0;
    for (int c = 0; c < NC; c++) s += q[c] * q[c];
    s = 1.f / sqrtf_(s / NC + 1e-5f);
    for (int c = 0; c < NC; c++) t[c] = q[c] * s * g[c];
  }
}
static void average(float *out, const float *u, const float *W, const float *b, int r) {              /* weighted averages over the observations with the weights A */
  affine(z1, u, n * r, NC, W, b, NV, NV);
  for (int h = 0; h < HEADS; h++) {
    for (int i = 0; i < n * r; i++) for (int k = 0; k < NB; k++) head[i * NB + k] = z1[i * NV + h * NB + k];
    product(avg_, r * NB, A + h * n * n, n, head, r * NB, n, n, r * NB, 0, 0, 0);
    for (int i = 0; i < n * r; i++) for (int k = 0; k < NB; k++) out[i * NV + h * NB + k] = avg_[i * NB + k];
  }
}
static void evidence(float *Kf, const float *u, const float *QW, const float *QB, const float *KW, const float *KB, int f0, int r) {      /* sums of products over the variables */
  affine(q1, u, n * r, NC, QW, QB, NH, NH); affine(q2, u, n * r, NC, KW, KB, NH, NH);
  for (int f = 0; f < NF; f++) {
    for (int i = 0; i < n; i++) for (int j = 0; j < r; j++) {
      float w = w_[j * NH + f0 + f]; const float *a = q1 + (i * r + j) * NH + 2 * f, *b = q2 + (i * r + j) * NH + 2 * f; float *s = z1 + i * 2 * r + 2 * j, *t = z2 + i * 2 * r + 2 * j;
      s[0] = a[0] * w; s[1] = a[1] * w; t[0] = b[0]; t[1] = b[1];
    }
    product(Kf + f * n * n, n, z1, 2 * r, z2, 2 * r, n, 2 * r, n, 1, 0, 1);
  }
}
static void center(float *M) {                                                  /* the averages over the rows and over the columns subtracted from a symmetric matrix.  Elements M[i][j] with j >= i */
  dbl all = 0; for (int i = 0; i < n; i++) row_[i] = 0;
  for (int i = 0; i < n; i++) { const float *q = M + i * n; dbl s = q[i]; for (int j = i + 1; j < n; j++) { s += q[j]; row_[j] += q[j]; } row_[i] += s; }
  for (int i = 0; i < n; i++) { row_[i] /= n; all += row_[i]; } all /= n;
  for (int i = 0; i < n; i++) { float *q = M + i * n; const dbl a = row_[i] - all; for (int j = i; j < n; j++) q[j] = (float)(q[j] - a - row_[j]); }
}
static void sizes(const float *M, float *off, float *own) {                      /* one divided by the root mean square over the pairs of different observations and over the diagonal */
  dbl s = 0, d = 0; for (int i = 0; i < n; i++) { const float *q = M + i * n; d += (dbl)q[i] * q[i]; for (int j = i + 1; j < n; j++) s += (dbl)q[j] * q[j]; }
  *off = (float)(1. / __builtin_sqrt(2 * s / ((dbl)n * (n - 1)) + 1e-2)); *own = (float)(1. / __builtin_sqrt(d / n + 1e-2));
}
EXPORT void layer(void) {
#pragma clang fp reassociate(on)

  int N = n * n; float w2[NH]; for (int h = 0; h < NH; h++) w2[h] = 0;
  /* proportion explained by similar observations, number of nearly identical variables */
  for (int i = 0; i < N; i++) { float s = 0; for (int h = 0; h < HEADS; h++) s += A[h * N + i]; Mean[i] = s / HEADS; }
  product(R, p, Mean, n, x, p, n, n, p, 0, 0, 0);
  for (int j = 0; j < p; j++) ex[j] = 0;
  for (int i = 0; i < n; i++) for (int j = 0; j < p; j++) { float q = x[i * p + j] - R[i * p + j]; R[i * p + j] = q; ex[j] += q * q; }
  for (int j = 0; j < p; j++) { ex[j] /= n; T[j] = 1.f / sqrtf_(ex[j] + 1e-6f); ex[j] = 1.f - ex[j]; same[j] = 0; }
  for (int i = n - 1; i >= 0; i--) for (int j = 0; j < p; j++) R[i * p + j] *= T[j];
  product(G, n, R, p, R, p, n, p, n, 1, 0, 0); product(T, p, G, n, R, p, n, n, p, 0, 0, 0);
  for (int i = 0; i < n; i++) for (int j = 0; j < p; j++) same[j] += R[i * p + j] * T[i * p + j];
  for (int j = 0; j < p; j++) same[j] = same[j] / ((float)n * n) - (float)(p - 1) / (n - 1);
  for (int i = 0; i < NH * N; i++) K[i] = 0;
  const float ln = log_(n / 100.f), lp = log_(p / 100.f);
  for (int s0 = 0; s0 < p; s0 += BL) {
    int r = p - s0 < BL ? p - s0 : BL, nr = n * r;
    unit(a_, o, P[go], r, s0); unit(b_, v, P[ge], r, s0);
    /* the first of the two functions is odd and the second is even in the variable */
    for (int i = 0; i < n; i++) for (int j = 0; j < r; j++) { float *q = in_ + (i * r + j) * (NC + 1); const float *u = a_ + (i * r + j) * NC; q[0] = x[i * p + s0 + j]; for (int c = 0; c < NC; c++) q[c + 1] = u[c]; }
    affine(h1, in_, nr, NC + 1, P[e1W], 0, NM, NM); affine(h2, b_, nr, NC, P[e1W] + (NC + 1) * NM, P[e1B], NM, NM);
    for (int i = 0; i < nr * NM; i += 4) { v4 s = wasm_v128_load(h1 + i), t = wasm_v128_load(h2 + i), e = silu4(ADD(t, s)), m = silu4(SUB(t, s)); wasm_v128_store(h1 + i, MUL(F(.5f), SUB(e, m))); wasm_v128_store(h2 + i, MUL(F(.5f), ADD(e, m))); }
    average(z2, a_, P[VoW], 0, r); affine(q1, z2, nr, NV, P[OoW], 0, NC, NC); affine(q2, h1, nr, NM, P[e2W], 0, NC, NH);
    for (int i = 0; i < n; i++) for (int j = 0; j < r; j++) { float *t = o + (i * p + s0 + j) * NC; const float *a = q1 + (i * r + j) * NC, *b = q2 + (i * r + j) * NC; for (int c = 0; c < NC; c++) t[c] += a[c] + b[c]; }
    average(z2, b_, P[VeW], P[VeB], r); affine(q1, z2, nr, NV, P[OeW], P[OeB], NC, NC); affine(q2, h2, nr, NM, P[e2W] + NC, P[e2B] + NC, NC, NH);
    for (int i = 0; i < n; i++) for (int j = 0; j < r; j++) { float *t = v + (i * p + s0 + j) * NC; const float *a = q1 + (i * r + j) * NC, *b = q2 + (i * r + j) * NC; for (int c = 0; c < NC; c++) t[c] += a[c] + b[c]; }
    unit(a_, o, P[go], r, s0); unit(b_, v, P[ge], r, s0);
    /* weights of the variables */
    static float in[64 * (2 * NC + 4)];
    for (int j = 0; j < r; j++) {
      float *t = in + j * (2 * NC + 4); for (int c = 0; c < 2 * NC; c++) t[c] = 0;
      for (int i = 0; i < n; i++) { const float *a = a_ + (i * r + j) * NC, *b = b_ + (i * r + j) * NC; for (int c = 0; c < NC; c++) { t[c] += b[c]; t[NC + c] += a[c] * a[c]; } }
      for (int c = 0; c < 2 * NC; c++) t[c] /= n;
      t[2 * NC] = ex[s0 + j]; t[2 * NC + 1] = same[s0 + j] > 1.f ? log_(same[s0 + j]) : 0.f; t[2 * NC + 2] = ln; t[2 * NC + 3] = lp;
    }
    affine(t_, in, r, 2 * NC + 4, P[w1W], P[w1B], NM, NM); silu_(t_, r * NM); affine(w_, t_, r, NM, P[w2W], P[w2B], NH, NH); softplus_(w_, r * NH);
    for (int j = 0; j < r; j++) for (int h = 0; h < NH; h++) w2[h] += w_[j * NH + h] * w_[j * NH + h];
    evidence(K, a_, P[QoW], 0, P[KoW], 0, 0, r); evidence(K + NF * N, b_, P[QeW], P[QeB], P[KeW], P[KeB], NF, r);
  }
  float s1[NH], s2[NH], t1[NH], t2[NH]; const float root = 1.f / sqrtf_((float)n);
  for (int h = 0; h < NH; h++) {
    float *k = K + h * N, c = .5f / sqrtf_(w2[h] + 1e-9f), *u = U + h * N, *y = HH + h * N;
    for (int i = 0; i < n; i++) for (int j = i; j < n; j++) k[i * n + j] = (k[i * n + j] + k[j * n + i]) * c;
    for (int i = 0; i < N; i++) u[i] = H[i * NH + h];
    asinh_(u, N); product(y, n, u, n, u, n, n, n, n, 0, 1, 0);
    for (int i = 0; i < n; i++) for (int j = i; j < n; j++) y[i * n + j] *= root;
    center(k); center(y); sizes(k, s1 + h, s2 + h); sizes(y, t1 + h, t2 + h);
  }
  /* the vectors of the pairs of observations */
  int m = 0, I[256], J[256];
  for (int i = 0; i < n; i++) for (int j = i; j < n; j++) {
    float *q = pair + m * NP; const float *a = i == j ? s2 : s1, *b = i == j ? t2 : t1; int s = i * n + j; I[m] = i; J[m] = j; m++;
    for (int h = 0; h < NH; h++) { const float k = K[h * N + s], y = HH[h * N + s]; q[h] = U[h * N + s]; q[NH + h] = k; q[2 * NH + h] = y; q[3 * NH + 1 + h] = k * a[h]; q[4 * NH + 1 + h] = y * b[h]; }
    asinh_(q + NH, 2 * NH); q[3 * NH] = i == j;
    if (m == 256 || (i == n - 1 && j == n - 1)) {
      affine(pairh, pair, m, NP, P[m1W], P[m1B], NM, NM); silu_(pairh, m * NM); affine(pairo, pairh, m, NM, P[m2W], P[m2B], NH, NH);
      for (int k = 0; k < m; k++) { float *a = H + (I[k] * n + J[k]) * NH, *b = H + (J[k] * n + I[k]) * NH; for (int h = 0; h < NH; h++) { float z = a[h] + pairo[k * NH + h]; a[h] = z; b[h] = z; } }
      m = 0;
    }
  }
  /* weights of the observations */
  for (int i = 0; i < n; i++) {
    affine(pairo, H + i * n * NH, n > 256 ? 256 : n, NH, P[aW], P[aB], HEADS, HEADS);
    for (int h = 0; h < HEADS; h++) {
      float *q = A + (h * n + i) * n, top = -1e30f, s = 0;
      for (int j = 0; j < n; j++) { float z = 0; const float *u = H + (i * n + j) * NH; if (j < 256) z = pairo[j * HEADS + h]; else { for (int k = 0; k < NH; k++) z += u[k] * P[aW][k * HEADS + h]; z += P[aB][h]; } q[j] = j == i ? -1e9f : z; if (q[j] > top) top = q[j]; }
      int j = 0; for (; j + 4 <= n; j += 4) wasm_v128_store(q + j, exp4(SUB(wasm_v128_load(q + j), F(top))));
      if (j < n) { float t[4] = {0, 0, 0, 0}; for (int k = j; k < n; k++) t[k - j] = q[k] - top; wasm_v128_store(t, exp4(wasm_v128_load(t))); for (int k = j; k < n; k++) q[k] = t[k - j]; }
      q[i] = 0; for (int k = 0; k < n; k++) s += q[k]; for (int k = 0; k < n; k++) q[k] /= s;
    }
  }
}
EXPORT void finish(dbl *S, dbl *g, dbl *own, dbl *mean) {                       /* S: centered matrix, g: averages and standard deviations of the pair vectors, own and mean: values for each observation */
  int N = n * n;
  for (int i = 0; i < N; i++) { dbl z = 0; for (int h = 0; h < NH; h++) z += (dbl)H[i * NH + h] * P[SW][h]; S[i] = z; }
  dbl all = 0; for (int i = 0; i < n; i++) { dbl z = 0; for (int j = 0; j < n; j++) z += S[i * n + j]; own[i] = z / n; all += z / n; } all /= n;
  dbl c = 1. / __builtin_sqrt((dbl)n);
  for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) S[i * n + j] = (S[i * n + j] - own[i] - own[j] + all) * c;
  asinh_(H, N * NH);
  for (int h = 0; h < 2 * NH; h++) g[h] = 0;
  for (int i = 0; i < n; i++) { for (int h = 0; h < NH; h++) mean[i * NH + h] = 0; for (int j = 0; j < n; j++) for (int h = 0; h < NH; h++) mean[i * NH + h] += H[(i * n + j) * NH + h]; for (int h = 0; h < NH; h++) { mean[i * NH + h] /= n; g[h] += mean[i * NH + h] / n; own[n + i * NH + h] = H[(i * n + i) * NH + h]; } }
  for (int i = 0; i < N; i++) for (int h = 0; h < NH; h++) { dbl z = H[i * NH + h] - g[h]; g[NH + h] += z * z; }
  for (int h = 0; h < NH; h++) g[NH + h] = __builtin_sqrt(g[NH + h] / N);
}

/* ------------------------------------------------------------------ eigenvalues and eigenvectors of a symmetric matrix (tred2 and tql2 of EISPACK).  V[k] on return: eigenvector k, eigenvalues in increasing order */
static dbl hypot_(dbl a, dbl b) { return __builtin_sqrt(a * a + b * b); }
static dbl abs_(dbl a) { return a < 0 ? -a : a; }
EXPORT void eigen(dbl *V, dbl *d, dbl *e, int n) {
#pragma clang fp reassociate(on)

#define V_(row, col) V[(col) * n + (row)]
  for (int j = 0; j < n; j++) d[j] = V_(n - 1, j);
  for (int i = n - 1; i > 0; i--) {
    dbl scale = 0, h = 0; for (int k = 0; k < i; k++) scale += abs_(d[k]);
    if (scale == 0) { e[i] = d[i - 1]; for (int j = 0; j < i; j++) { d[j] = V_(i - 1, j); V_(i, j) = 0; V_(j, i) = 0; } }
    else {
      for (int k = 0; k < i; k++) { d[k] /= scale; h += d[k] * d[k]; }
      dbl f = d[i - 1], g = __builtin_sqrt(h); if (f > 0) g = -g; e[i] = scale * g; h -= f * g; d[i - 1] = f - g; for (int j = 0; j < i; j++) e[j] = 0;
      for (int j = 0; j < i; j++) { f = d[j]; V_(j, i) = f; dbl *q = V + j * n; g = e[j] + q[j] * f; for (int k = j + 1; k < i; k++) { g += q[k] * d[k]; e[k] += q[k] * f; } e[j] = g; }
      f = 0; for (int j = 0; j < i; j++) { e[j] /= h; f += e[j] * d[j]; }
      dbl hh = f / (h + h); for (int j = 0; j < i; j++) e[j] -= hh * d[j];
      for (int j = 0; j < i; j++) { f = d[j]; g = e[j]; dbl *q = V + j * n; for (int k = j; k < i; k++) q[k] -= f * e[k] + g * d[k]; d[j] = V_(i - 1, j); V_(i, j) = 0; }
    }
    d[i] = h;
  }
  for (int i = 0; i < n - 1; i++) {
    V_(n - 1, i) = V_(i, i); V_(i, i) = 1; dbl h = d[i + 1], *u = V + (i + 1) * n;
    if (h != 0) { for (int k = 0; k <= i; k++) d[k] = u[k] / h; for (int j = 0; j <= i; j++) { dbl g = 0, *q = V + j * n; for (int k = 0; k <= i; k++) g += u[k] * q[k]; for (int k = 0; k <= i; k++) q[k] -= g * d[k]; } }
    for (int k = 0; k <= i; k++) u[k] = 0;
  }
  for (int j = 0; j < n; j++) { d[j] = V_(n - 1, j); V_(n - 1, j) = 0; }
  V_(n - 1, n - 1) = 1; e[0] = 0;
  for (int i = 1; i < n; i++) e[i - 1] = e[i]; e[n - 1] = 0;
  dbl f = 0, tst = 0; const dbl eps = 2.220446049250313e-16;
  for (int l = 0; l < n; l++) {
    dbl t = abs_(d[l]) + abs_(e[l]); if (t > tst) tst = t;
    int m = l; while (m < n - 1 && abs_(e[m]) > eps * tst) m++;
    if (m > l) do {
      dbl g = d[l], q = (d[l + 1] - g) / (2 * e[l]), r = hypot_(q, 1); if (q < 0) r = -r;
      d[l] = e[l] / (q + r); d[l + 1] = e[l] * (q + r); dbl dl1 = d[l + 1], h = g - d[l]; for (int i = l + 2; i < n; i++) d[i] -= h; f += h;
      q = d[m]; dbl c = 1, c2 = 1, c3 = 1, el1 = e[l + 1], s = 0, s2 = 0;
      for (int i = m - 1; i >= l; i--) {
        c3 = c2; c2 = c; s2 = s; g = c * e[i]; h = c * q; r = hypot_(q, e[i]); e[i + 1] = s * r; s = e[i] / r; c = q / r; q = c * d[i] - s * g; d[i + 1] = h + s * (c * g + s * d[i]);
        dbl *a = V + i * n, *b = a + n; for (int k = 0; k < n; k++) { dbl z = b[k], y = a[k]; b[k] = s * y + c * z; a[k] = c * y - s * z; }
      }
      q = -s * s2 * c3 * el1 * e[l] / dl1; e[l] = s * q; d[l] = c * q;
    } while (abs_(e[l]) > eps * tst);
    d[l] += f; e[l] = 0;
  }
  for (int i = 0; i < n - 1; i++) { int k = i; dbl q = d[i]; for (int j = i + 1; j < n; j++) if (d[j] < q) { k = j; q = d[j]; } if (k != i) { d[k] = d[i]; d[i] = q; for (int j = 0; j < n; j++) { q = V[i * n + j]; V[i * n + j] = V[k * n + j]; V[k * n + j] = q; } } }
}

/* ------------------------------------------------------------------ the visualization: neighbor probabilities as in t-SNE */
static inline v128_t exp2(v128_t x) {                                             /* exponential function of two values, x <= 0 */
#define D(x) wasm_f64x2_splat(x)
#define M2(a, b, c) wasm_f64x2_add(wasm_f64x2_mul(a, b), D(c))
  x = wasm_f64x2_pmax(x, D(-700.));
  v128_t k = wasm_f64x2_nearest(wasm_f64x2_mul(x, D(1.4426950408889634))), r = wasm_f64x2_sub(wasm_f64x2_sub(x, wasm_f64x2_mul(k, D(6.93147180369123816490e-01))), wasm_f64x2_mul(k, D(1.90821492927058770002e-10)));
  v128_t y = M2(M2(M2(M2(M2(M2(M2(M2(M2(M2(M2(D(2.505210838544172e-8), r, 2.755731922398589e-7), r, 2.7557319223985893e-6), r, 2.48015873015873e-5), r, 1.984126984126984e-4), r, 1.3888888888888889e-3), r, 8.333333333333333e-3), r, 4.1666666666666664e-2), r, .16666666666666666), r, .5), r, 1.), r, 1.);
  return wasm_f64x2_mul(y, wasm_i64x2_shl(wasm_i64x2_add(wasm_f64x2_add(k, D(6755399441055744.)), wasm_i64x2_splat(1023)), 52));      /* the last bits of k + 1.5 * 2^52 are the integer k */
}

static dbl log_d(dbl x) {                                                        /* natural logarithm of x > 0 */
  union { dbl d; unsigned long long u; } b = {x}; int e = (int)(b.u >> 52) - 1022; b.u = (b.u & 0xfffffffffffffULL) | 0x3fe0000000000000ULL; dbl m = b.d; if (m < .7071067811865476) { m *= 2; e--; }
  dbl z = (m - 1) / (m + 1), w = z * z, s = 0; for (int k = 21; k >= 1; k -= 2) s = s * w + 1. / k; return 2 * z * s + e * .6931471805599453;
}
static dbl part(const dbl *D_, int n, int i, dbl b, dbl m, dbl *P, dbl *a) {         /* sum of exp(-b (D - m)) over the other observations, and of these values times b (D - m) */
  v128_t s = D(0), t = D(0), B = D(-b), M = D(m); int j = 0; dbl S = 0, T_ = 0;
  for (; j + 2 <= n; j += 2) { v128_t y = wasm_f64x2_mul(B, wasm_f64x2_sub(wasm_v128_load(D_ + j), M)), e = exp2(y); if (j <= i && i < j + 2) e = i == j ? wasm_f64x2_replace_lane(e, 0, 0.) : wasm_f64x2_replace_lane(e, 1, 0.); if (P) wasm_v128_store(P + j, e); s = wasm_f64x2_add(s, e); t = wasm_f64x2_sub(t, wasm_f64x2_mul(e, y)); }
  if (j < n) { v128_t y = D(-b * (D_[j] - m)), e = exp2(y); dbl z = i == j ? 0 : wasm_f64x2_extract_lane(e, 0); if (P) P[j] = z; S += z; T_ += z * b * (D_[j] - m); }
  S += wasm_f64x2_extract_lane(s, 0) + wasm_f64x2_extract_lane(s, 1); T_ += wasm_f64x2_extract_lane(t, 0) + wasm_f64x2_extract_lane(t, 1); *a = T_; return S;
}
static dbl expd(dbl x) { if (x > 0) return 1 / wasm_f64x2_extract_lane(exp2(D(-x)), 0); return wasm_f64x2_extract_lane(exp2(D(x)), 0); }
EXPORT void neighbors(const dbl *D_, int n, dbl entropy, dbl *P, dbl *tmp) {     /* conditional neighbor probabilities with the given entropy, added to P */
  int q = n - 1 < 31 ? n - 1 : 31;
  for (int i = 0; i < n; i++) {
    const dbl *d = D_ + i * n; dbl m = 1e300; for (int j = 0; j < n; j++) if (j != i && d[j] < m) m = d[j];
    for (int j = 0; j < n; j++) tmp[j] = d[j];                                   /* the value at place q of the ordered distances */
    int lo = 0, hi = n - 1; while (lo < hi) { dbl z = tmp[(lo + hi) / 2]; int a = lo, b = hi; while (a <= b) { while (tmp[a] < z) a++; while (tmp[b] > z) b--; if (a <= b) { dbl y = tmp[a]; tmp[a] = tmp[b]; tmp[b] = y; a++; b--; } } if (q <= b) hi = b; else if (q >= a) lo = a; else break; }
    dbl s = tmp[q] - m + 1e-300, l = -20, h = 20, b = 0, a, Z = 1;
    for (int k = 0; k < 60; k++) { b = expd((l + h) / 2) / s; Z = part(d, n, i, b, m, 0, &a); if (log_d(Z) + a / Z > entropy) l = (l + h) / 2; else h = (l + h) / 2; }
    Z = part(d, n, i, b, m, tmp, &a); for (int j = 0; j < n; j++) P[i * n + j] += tmp[j] / Z;
  }
}
static dbl *Q_, *X_, *Y_, *GX, *GY, *VX, *VY, *AX, *AY;
EXPORT int descent(dbl *y, int n) {                                              /* prepares the gradient descent for two dimensions, y: n x 2 */
  if (!(Q_ = alloc((u32)n * n * 8)) || !(X_ = alloc(n * 8 * 8))) return 0; Y_ = X_ + n; GX = Y_ + n; GY = GX + n; VX = GY + n; VY = VX + n; AX = VY + n; AY = AX + n;
  for (int i = 0; i < n; i++) { X_[i] = y[2 * i]; Y_[i] = y[2 * i + 1]; VX[i] = VY[i] = 0; AX[i] = AY[i] = 1; } return 1;
}
EXPORT void steps(const dbl *P, int n, int from, int to, int early, dbl lr, dbl *y) {
#pragma clang fp reassociate(on)

  for (int t = from; t < to; t++) {
    dbl ee = t < early ? 12 : 1, mom = t < early ? .5 : .8, Z = 0;
    for (int i = 0; i < n; i++) { dbl a = X_[i], b = Y_[i], s = 0, *q = Q_ + i * n; for (int j = 0; j < i; j++) { dbl u = a - X_[j], w = b - Y_[j], z = 1 / (1 + u * u + w * w); q[j] = z; s += z; } Z += 2 * s; GX[i] = GY[i] = 0; }
    dbl c = 1 / Z;
    for (int i = 0; i < n; i++) { dbl a = X_[i], b = Y_[i], s = 0, r = 0, *q = Q_ + i * n; const dbl *pp = P + i * n; for (int j = 0; j < i; j++) { dbl w = q[j], m = 4 * (ee * pp[j] - w * c) * w, u = m * (a - X_[j]), z = m * (b - Y_[j]); s += u; r += z; GX[j] -= u; GY[j] -= z; } GX[i] += s; GY[i] += r; }
    for (int i = 0; i < n; i++) {
      AX[i] = GX[i] * VX[i] < 0 ? AX[i] + .2 : (AX[i] * .8 > .01 ? AX[i] * .8 : .01); VX[i] = mom * VX[i] - lr * AX[i] * GX[i]; X_[i] += VX[i];
      AY[i] = GY[i] * VY[i] < 0 ? AY[i] + .2 : (AY[i] * .8 > .01 ? AY[i] * .8 : .01); VY[i] = mom * VY[i] - lr * AY[i] * GY[i]; Y_[i] += VY[i];
    }
  }
  for (int i = 0; i < n; i++) { y[2 * i] = X_[i]; y[2 * i + 1] = Y_[i]; }
}
