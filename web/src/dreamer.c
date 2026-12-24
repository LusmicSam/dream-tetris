// The dreamer's maths for the browser, the same as dream/model.py. Built to web/dreamer.wasm by web/src/build.sh.
// One network at a time: JavaScript copies its weights in, sets where each tensor starts, then calls step().
#include <stdint.h>
#define OUT __attribute__((visibility("default")))
enum { W = 10, H = 20, N = 200, STATES = 15, MAXD = 64, MAXBLOCKS = 8 };
enum { CELL, ACTION, NEXT, ROWPOS, COLPOS, NORM, HEAD, HEADB, GLOBALS };
enum { N1, N2, N3, ROWQKV, ROWOUT, ROWBIAS, COLQKV, COLOUT, COLBIAS, UP, UPB, DOWN, DOWNB, PERBLOCK };

static float weights[1 << 18], e[N * MAXD], h[N * MAXD], x[N * MAXD], y[N * MAXD], qkv[N * 3 * MAXD], up[N * 4 * MAXD], logits[N * STATES];
static int32_t at[GLOBALS + MAXBLOCKS * PERBLOCK];
static uint8_t cells[N];
OUT float *weights_ptr(void) { return weights; }
OUT int32_t *at_ptr(void) { return at; }
OUT float *logits_ptr(void) { return logits; }
OUT uint8_t *cells_ptr(void) { return cells; }
OUT int capacity(void) { return sizeof weights / sizeof *weights; }

static float exp_(float v) { // v <= 0
    if (v < -80) return 0;
    float n = __builtin_floorf(v * 1.44269504f + 0.5f), r = v - n * 0.693145752f - n * 1.42860677e-6f;
    float p = 1 + r * (1 + r * (0.5f + r * (0.166666667f + r * (0.0416666667f + r * (0.00833333333f + r * 0.00138888889f)))));
    union { int32_t i; float f; } s = {((int32_t)n + 127) << 23};
    return p * s.f;
}
// out[n][b] = in[n][a] @ M[b][a]^T + bias
static void mul(const float *restrict M, const float *restrict in, float *restrict out, int n, int a, int b, const float *bias) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < b; j++) {
            const float *m = M + j * a, *v = in + i * a;
            float s = 0;
            for (int k = 0; k < a; k++) s += m[k] * v[k];
            out[i * b + j] = s + (bias ? bias[j] : 0);
        }
}
static void rms_norm(const float *w, int d) { // h -> x
    for (int i = 0; i < N; i++) {
        float s = 0;
        for (int k = 0; k < d; k++) s += h[i * d + k] * h[i * d + k];
        s = 1 / __builtin_sqrtf(s / d + 1e-5f);
        for (int k = 0; k < d; k++) x[i * d + k] = h[i * d + k] * s * w[k];
    }
}
// attention inside each line of n cells (x -> h +=); cells of a line are `stride` apart, lines `next` apart
static void attend(const float *Q, const float *O, const float *bias, int d, int heads, int n, int stride, int lines, int next) {
    int hd = d / heads;
    float scale = 1 / __builtin_sqrtf(hd), p[H];
    mul(Q, x, qkv, N, d, 3 * d, 0);
    for (int i = 0; i < N * d; i++) y[i] = 0;
    for (int l = 0; l < lines; l++)
        for (int g = 0; g < heads; g++)
            for (int i = 0; i < n; i++) {
                int c = l * next + i * stride;
                const float *q = qkv + c * 3 * d + g * hd;
                float max = -1e30f, sum = 0, *o = y + c * d + g * hd;
                for (int j = 0; j < n; j++) {
                    const float *k = qkv + (l * next + j * stride) * 3 * d + d + g * hd;
                    float s = 0;
                    for (int t = 0; t < hd; t++) s += q[t] * k[t];
                    p[j] = s * scale + bias[g * (2 * n - 1) + j - i + n - 1];
                    if (p[j] > max) max = p[j];
                }
                for (int j = 0; j < n; j++) sum += p[j] = exp_(p[j] - max);
                for (int j = 0; j < n; j++) {
                    const float *v = qkv + (l * next + j * stride) * 3 * d + 2 * d + g * hd;
                    float w = p[j] / sum;
                    for (int t = 0; t < hd; t++) o[t] += w * v[t];
                }
            }
    mul(O, y, x, N, d, d, 0);
    for (int i = 0; i < N * d; i++) h[i] += x[i];
}
// cells (in place): the board now -> the board the network imagines next
OUT void step(int d, int heads, int hidden, int loops, int layers, int action, int next) {
    const float *w = weights;
    for (int i = 0; i < N; i++)
        for (int k = 0; k < d; k++)
            e[i * d + k] = w[at[CELL] + cells[i] * d + k] + w[at[ROWPOS] + i / W * d + k] + w[at[COLPOS] + i % W * d + k] +
                           w[at[ACTION] + action * d + k] + w[at[NEXT] + next * d + k];
    for (int i = 0; i < N * d; i++) h[i] = 0;
    for (int run = 0; run < (loops ? loops : layers); run++) {
        const int32_t *b = at + GLOBALS + (loops ? 0 : run) * PERBLOCK;
        for (int i = 0; i < N * d; i++) h[i] += e[i];
        rms_norm(w + b[N1], d);
        attend(w + b[ROWQKV], w + b[ROWOUT], w + b[ROWBIAS], d, heads, W, 1, H, W);
        rms_norm(w + b[N2], d);
        attend(w + b[COLQKV], w + b[COLOUT], w + b[COLBIAS], d, heads, H, W, W, 1);
        rms_norm(w + b[N3], d);
        mul(w + b[UP], x, up, N, d, hidden, w + b[UPB]);
        for (int i = 0; i < N * hidden; i++) up[i] = up[i] > 0 ? up[i] : 0;
        mul(w + b[DOWN], up, x, N, hidden, d, w + b[DOWNB]);
        for (int i = 0; i < N * d; i++) h[i] += x[i];
    }
    rms_norm(w + at[NORM], d);
    mul(w + at[HEAD], x, logits, N, d, STATES, w + at[HEADB]);
    for (int i = 0; i < N; i++) {
        int best = 0;
        for (int s = 1; s < STATES; s++) if (logits[i * STATES + s] > logits[i * STATES + best]) best = s;
        cells[i] = best;
    }
}
