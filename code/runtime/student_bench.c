// Batch-1 inference of the students in plain C (float32 and int8), to measure latency without framework
// overhead. Built and driven by code/runtime/bench.py, which writes the weight blob and input rows.
//
//   student_bench <blob> <inputs> <n_rows> <outputs> <n_timed>
//
// Blob: int32 header[12] = {arch (0 mlp, 1 raw_conv), quant (0 float, 1 int8), n_feat, emb, n_sym, K, C,
//       ch1, ch2, h1, h2, n_out}, then float emb[n_sym*emb], then layers in order (conv1, conv2 if raw_conv;
//       lin1, lin2, lin3). Float layer: w[out*in] (conv: [out][in_ch][3]), b[out].
//       Int8 layer: float s_in (mode 1) or float s[in] (mode 2, first layers), int8 w[out*in], float s_w[out],
//       float b[out]; inputs are quantised with s_in
//       (symmetric, clamp to [-127, 127]), int32 accumulation, y = acc * s_in * s_w[o] + b[o].
// Inputs: float rows of {feat[n_feat], raw[K*C] (raw_conv only, [t][c]), sym}. Outputs: float P(up) per row.
// Prints p50 / p99 / mean per-call latency in ns over n_timed blocks of 64 consecutive single-row calls.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mach/mach_time.h>
#include <arm_neon.h>

// n = in * k logical inputs per output; np = n rounded up to 16 (int8 rows are zero-padded for sdot).
// Conv weights are reordered at load time to [out][k][in] so each output position is ONE contiguous dot
// product over the time-major input window x[t..t+2][*].
// pc = per-input-channel activation scales (quant mode 2, first layers only): x_q[j] = round(x[j] / s_j), the
// scales folded into the int8 weights at export, so y = acc * s_w[o] + b (SmoothQuant-style, no runtime cost).
typedef struct { int in, out, k, n, np, pc; float s_in; float *inv; float *w; int8_t *qw; float *sw; float *b; } Layer;
static int H[12];
static float *EMB;
static Layer L[5];
static int nl;

static void *rd(FILE *f, size_t n) { void *p = malloc(n); if (fread(p, 1, n, f) != n) { fprintf(stderr, "short blob\n"); exit(1); } return p; }

static void load_layer(FILE *f, Layer *l, int in, int out, int k, int quant, int pc) {
    l->in = in; l->out = out; l->k = k; l->n = in * k; l->np = (in * k + 15) / 16 * 16; l->pc = pc;
    size_t nw = (size_t)out * in * k;
    if (quant) {
        if (pc) {
            float *s = rd(f, 4 * in);
            l->inv = malloc(4 * in);
            for (int i = 0; i < in; i++) l->inv[i] = 1.0f / s[i];
            free(s);
            l->s_in = 1.0f;
        } else fread(&l->s_in, 4, 1, f);
        int8_t *raw = rd(f, nw);
        l->qw = calloc((size_t)out * l->np, 1);
        for (int o = 0; o < out; o++)
            for (int c = 0; c < in; c++)
                for (int j = 0; j < k; j++) l->qw[(size_t)o * l->np + j * in + c] = raw[((size_t)o * in + c) * k + j];
        free(raw);
        l->sw = rd(f, 4 * out);
    } else {
        float *raw = rd(f, 4 * nw);
        l->w = malloc(4 * nw);
        for (int o = 0; o < out; o++)
            for (int c = 0; c < in; c++)
                for (int j = 0; j < k; j++) l->w[(size_t)o * l->n + j * in + c] = raw[((size_t)o * in + c) * k + j];
        free(raw);
    }
    l->b = rd(f, 4 * out);
}

static inline int32_t dot_s8(const int8_t *a, const int8_t *b, int np) {   // np multiple of 16
    int32x4_t acc = vdupq_n_s32(0);
    for (int i = 0; i < np; i += 16) acc = vdotq_s32(acc, vld1q_s8(a + i), vld1q_s8(b + i));
    return vaddvq_s32(acc);
}

static inline float dot_f32(const float *a, const float *b, int n) {
    float acc = 0;
    for (int i = 0; i < n; i++) acc += a[i] * b[i];
    return acc;
}

static inline int8_t q8(float x, float s) { float v = roundf(x / s); v = v > 127 ? 127 : (v < -127 ? -127 : v); return (int8_t)v; }

// dense layer on a float vector (quantised on the fly if int8)
static void dense(const Layer *l, const float *x, float *y, int relu, int quant) {
    if (quant) {
        int8_t xq[512 + 16] = {0};
        if (l->pc) for (int i = 0; i < l->in; i++) xq[i] = q8(x[i] * l->inv[i], 1.0f);
        else for (int i = 0; i < l->in; i++) xq[i] = q8(x[i], l->s_in);
        float s = l->s_in;
        for (int o = 0; o < l->out; o++) {
            float v = dot_s8(l->qw + (size_t)o * l->np, xq, l->np) * s * l->sw[o] + l->b[o];
            y[o] = relu && v < 0 ? 0 : v;
        }
    } else {
        for (int o = 0; o < l->out; o++) {
            float v = dot_f32(l->w + (size_t)o * l->n, x, l->n) + l->b[o];
            y[o] = relu && v < 0 ? 0 : v;
        }
    }
}

// Conv1d, kernel 3, no padding, over time. x: [T][in] (time-major), y: [T-2][out]
static void conv(const Layer *l, const float *x, int T, float *y, int quant) {
    int To = T - 2;
    if (quant) {
        int8_t xq[16 * 64 + 64] = {0};          // slack: padded weights read past the window (times zero)
        if (l->pc) for (int i = 0; i < T * l->in; i++) xq[i] = q8(x[i] * l->inv[i % l->in], 1.0f);
        else for (int i = 0; i < T * l->in; i++) xq[i] = q8(x[i], l->s_in);
        for (int t = 0; t < To; t++)
            for (int o = 0; o < l->out; o++) {
                float v = dot_s8(l->qw + (size_t)o * l->np, xq + t * l->in, l->np) * l->s_in * l->sw[o] + l->b[o];
                y[t * l->out + o] = v < 0 ? 0 : v;
            }
    } else {
        for (int t = 0; t < To; t++)
            for (int o = 0; o < l->out; o++) {
                float v = dot_f32(l->w + (size_t)o * l->n, x + t * l->in, l->n) + l->b[o];
                y[t * l->out + o] = v < 0 ? 0 : v;
            }
    }
}

static float forward(const float *row) {
    int arch = H[0], quant = H[1], nf = H[2], ne = H[3], K = H[5], C = H[6], c2 = H[8];
    float in1[512], h1[256], h2[256], out[4], z1[16 * 64], z2[16 * 64];
    int p = 0;
    for (int i = 0; i < nf; i++) in1[p++] = row[i];
    int sym = (int)row[nf + (arch == 1 ? K * C : 0)];
    int li = 0;
    if (arch == 1) {
        conv(&L[0], row + nf, K, z1, quant);
        conv(&L[1], z1, K - 2, z2, quant);
        int To = K - 4;
        for (int o = 0; o < c2; o++)              // PyTorch flatten order: channel-major (o * To + t)
            for (int t = 0; t < To; t++) in1[p++] = z2[t * c2 + o];
        li = 2;
    }
    for (int j = 0; j < ne; j++) in1[p++] = EMB[sym * ne + j];
    dense(&L[li], in1, h1, 1, quant);
    dense(&L[li + 1], h1, h2, 1, quant);
    dense(&L[li + 2], h2, out, 0, quant);
    return 1.0f / (1.0f + expf(out[0] - out[1]));  // softmax over 2 classes -> P(up)
}

static int cmp(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "usage\n"); return 1; }
    FILE *f = fopen(argv[1], "rb");
    fread(H, 4, 12, f);
    int arch = H[0], quant = H[1], nf = H[2], ne = H[3], ns = H[4], K = H[5], C = H[6], c1 = H[7], c2 = H[8],
        h1 = H[9], h2 = H[10], no = H[11];
    int pc = quant == 2;                         // mode 2: per-input-channel scales on the first layers
    H[1] = quant ? 1 : 0;                        // forward() only needs int8 vs float
    EMB = rd(f, 4 * ns * ne);
    int in1 = nf + ne;
    if (arch == 1) {
        load_layer(f, &L[nl++], C, c1, 3, quant, pc);
        load_layer(f, &L[nl++], c1, c2, 3, quant, 0);
        in1 += c2 * (K - 4);
    }
    load_layer(f, &L[nl++], in1, h1, 1, quant, pc);
    load_layer(f, &L[nl++], h1, h2, 1, quant, 0);
    load_layer(f, &L[nl++], h2, no, 1, quant, 0);
    fclose(f);

    int n = atoi(argv[3]), stride = nf + (arch == 1 ? K * C : 0) + 1;
    float *rows = malloc(sizeof(float) * (size_t)n * stride);
    f = fopen(argv[2], "rb"); fread(rows, sizeof(float), (size_t)n * stride, f); fclose(f);
    float *outp = malloc(sizeof(float) * n);
    for (int i = 0; i < n; i++) outp[i] = forward(rows + (size_t)i * stride);
    f = fopen(argv[4], "wb"); fwrite(outp, sizeof(float), n, f); fclose(f);

    int nt = atoi(argv[5]);
    mach_timebase_info_data_t tb; mach_timebase_info(&tb);
    double *t = malloc(sizeof(double) * nt);
    volatile float sink = 0;
    for (int i = 0; i < 2000; i++) sink += forward(rows + (size_t)(i % n) * stride);   // warm-up
    // the timer ticks every ~42 ns on Apple silicon: time blocks of 64 single-row calls and divide
    const int B = 64;
    for (int i = 0; i < nt; i++) {
        uint64_t a = mach_absolute_time();
        for (int j = 0; j < B; j++) sink += forward(rows + (size_t)((i * B + j) % n) * stride);
        uint64_t b = mach_absolute_time();
        t[i] = (double)(b - a) * tb.numer / tb.denom / B;
    }
    double sum = 0; for (int i = 0; i < nt; i++) sum += t[i];
    qsort(t, nt, sizeof(double), cmp);
    printf("{\"p50_ns\": %.1f, \"p99_ns\": %.1f, \"mean_ns\": %.1f, \"n\": %d}\n", t[nt / 2], t[(int)(nt * 0.99)], sum / nt, nt);
    return 0;
}
