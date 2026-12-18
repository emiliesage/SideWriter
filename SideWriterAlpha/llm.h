/* llm.h - the tiny char-level transformer from main.c, as a header.
 *
 * Same architecture and same weights.bin layout (big-endian floats).
 * API:
 *   llm_load(&m, "weights.bin")   -> 0 on success
 *   llm_next(&m, tokens, n_tok)   -> next token id (0..94 = ASCII 32..126, 95 = newline)
 */
#ifndef LLM_H
#define LLM_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define VOCAB_SIZE 96
#define SEQ_LEN    96
#define D_MODEL    96
#define N_HEADS    4
#define HEAD_DIM   (D_MODEL / N_HEADS)
#define D_FF       256
#define N_LAYERS   3
#define TOP_K      12

typedef struct {
    float tok_emb[VOCAB_SIZE * D_MODEL];
    float pos_emb[SEQ_LEN * D_MODEL];
    float ln1_g[N_LAYERS * D_MODEL];
    float wq[N_LAYERS * D_MODEL * D_MODEL];
    float wk[N_LAYERS * D_MODEL * D_MODEL];
    float wv[N_LAYERS * D_MODEL * D_MODEL];
    float wo[N_LAYERS * D_MODEL * D_MODEL];
    float ln2_g[N_LAYERS * D_MODEL];
    float w1[N_LAYERS * D_MODEL * D_FF];
    float w2[N_LAYERS * D_FF * D_MODEL];
    float lnf_g[D_MODEL];
    float lm_head[D_MODEL * VOCAB_SIZE];
} Weights;

typedef struct {
    float x[SEQ_LEN * D_MODEL];
    float xb[SEQ_LEN * D_MODEL];
    float q[SEQ_LEN * D_MODEL];
    float k[SEQ_LEN * D_MODEL];
    float v[SEQ_LEN * D_MODEL];
    float att[SEQ_LEN * SEQ_LEN];
    float hb[SEQ_LEN * D_FF];
    float logits[VOCAB_SIZE];
} RunState;

typedef struct {
    Weights  *w;
    RunState *s;
} LLM;

static void swap_weights_if_little_endian(Weights *w) {
    unsigned long test = 1;
    if (*((unsigned char *)&test) == 1) {
        unsigned char *p = (unsigned char *)w;
        size_t count = sizeof(Weights) / 4;
        size_t i;
        for (i = 0; i < count; i++) {
            unsigned char t;
            t = p[0]; p[0] = p[3]; p[3] = t;
            t = p[1]; p[1] = p[2]; p[2] = t;
            p += 4;
        }
    }
}

static void rmsnorm(float *out, const float *x, const float *g, int rows, int cols) {
    int r, c;
    for (r = 0; r < rows; r++) {
        const float *xr = x + r * cols;
        float *orow = out + r * cols;
        float ss = 0.0f;
        float inv;
        for (c = 0; c < cols; c++) {
            ss += xr[c] * xr[c];
        }
        inv = 1.0f / (float)sqrt((double)(ss / (float)cols + 1e-5f));
        for (c = 0; c < cols; c++) {
            orow[c] = xr[c] * inv * g[c];
        }
    }
}

static void matmul(float *C, const float *A, const float *B, int m, int k, int n) {
    int i, j, p;
    for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
            float acc = 0.0f;
            for (p = 0; p < k; p++) {
                acc += A[i * k + p] * B[p * n + j];
            }
            C[i * n + j] = acc;
        }
    }
}

static void softmax(float *x, int len) {
    int i;
    float max_v = x[0];
    float sum = 0.0f;
    for (i = 1; i < len; i++) {
        if (x[i] > max_v) max_v = x[i];
    }
    for (i = 0; i < len; i++) {
        x[i] = (float)exp((double)(x[i] - max_v));
        sum += x[i];
    }
    for (i = 0; i < len; i++) {
        x[i] /= sum;
    }
}

static void forward(const Weights *w, RunState *s, const int *tokens, int n_tok) {
    int l, t, h, i, j, d;
    float scale = 1.0f / (float)sqrt((double)HEAD_DIM);

    for (t = 0; t < n_tok; t++) {
        int tok = tokens[t];
        for (d = 0; d < D_MODEL; d++) {
            s->x[t * D_MODEL + d] = w->tok_emb[tok * D_MODEL + d] + w->pos_emb[t * D_MODEL + d];
        }
    }

    for (l = 0; l < N_LAYERS; l++) {
        const float *wq = w->wq + l * D_MODEL * D_MODEL;
        const float *wk = w->wk + l * D_MODEL * D_MODEL;
        const float *wv = w->wv + l * D_MODEL * D_MODEL;
        const float *wo = w->wo + l * D_MODEL * D_MODEL;
        const float *w1 = w->w1 + l * D_MODEL * D_FF;
        const float *w2 = w->w2 + l * D_FF * D_MODEL;

        rmsnorm(s->xb, s->x, w->ln1_g + l * D_MODEL, n_tok, D_MODEL);
        matmul(s->q, s->xb, wq, n_tok, D_MODEL, D_MODEL);
        matmul(s->k, s->xb, wk, n_tok, D_MODEL, D_MODEL);
        matmul(s->v, s->xb, wv, n_tok, D_MODEL, D_MODEL);

        memset(s->xb, 0, (size_t)(n_tok * D_MODEL) * sizeof(float));

        for (h = 0; h < N_HEADS; h++) {
            int hoff = h * HEAD_DIM;
            for (i = 0; i < n_tok; i++) {
                float *row = s->att + i * n_tok;
                for (j = 0; j <= i; j++) {
                    float dot = 0.0f;
                    for (d = 0; d < HEAD_DIM; d++) {
                        dot += s->q[i * D_MODEL + hoff + d] * s->k[j * D_MODEL + hoff + d];
                    }
                    row[j] = dot * scale;
                }
                softmax(row, i + 1);
                for (j = 0; j <= i; j++) {
                    float a = row[j];
                    for (d = 0; d < HEAD_DIM; d++) {
                        s->xb[i * D_MODEL + hoff + d] += a * s->v[j * D_MODEL + hoff + d];
                    }
                }
            }
        }

        matmul(s->q, s->xb, wo, n_tok, D_MODEL, D_MODEL);
        for (i = 0; i < n_tok * D_MODEL; i++) {
            s->x[i] += s->q[i];
        }

        rmsnorm(s->xb, s->x, w->ln2_g + l * D_MODEL, n_tok, D_MODEL);
        matmul(s->hb, s->xb, w1, n_tok, D_MODEL, D_FF);
        for (i = 0; i < n_tok * D_FF; i++) {
            if (s->hb[i] < 0.0f) s->hb[i] = 0.0f;
        }
        matmul(s->xb, s->hb, w2, n_tok, D_FF, D_MODEL);
        for (i = 0; i < n_tok * D_MODEL; i++) {
            s->x[i] += s->xb[i];
        }
    }

    rmsnorm(s->xb, s->x, w->lnf_g, n_tok, D_MODEL);
    matmul(s->logits, s->xb + (n_tok - 1) * D_MODEL, w->lm_head, 1, D_MODEL, VOCAB_SIZE);
}

static int sample_top_k(const float *logits, int n, int k, float temp) {
    int top_idx[TOP_K];
    float top_val[TOP_K];
    int i, j;
    float max_v, sum = 0.0f, r, cdf = 0.0f;

    if (k > TOP_K) k = TOP_K;
    for (i = 0; i < k; i++) {
        top_idx[i] = 0;
        top_val[i] = -1e30f;
    }

    for (i = 0; i < n; i++) {
        float v = logits[i];
        if (v > top_val[k - 1]) {
            j = k - 1;
            while (j > 0 && v > top_val[j - 1]) {
                top_val[j] = top_val[j - 1];
                top_idx[j] = top_idx[j - 1];
                j--;
            }
            top_val[j] = v;
            top_idx[j] = i;
        }
    }

    max_v = top_val[0] / temp;
    for (i = 0; i < k; i++) {
        top_val[i] = (float)exp((double)(top_val[i] / temp - max_v));
        sum += top_val[i];
    }

    r = ((float)rand() / (float)RAND_MAX) * sum;
    for (i = 0; i < k; i++) {
        cdf += top_val[i];
        if (r <= cdf) return top_idx[i];
    }
    return top_idx[0];
}

/* ---- public API ---- */

static int llm_load(LLM *m, const char *path) {
    FILE *fp;
    m->w = (Weights *)calloc(1, sizeof(Weights));
    m->s = (RunState *)calloc(1, sizeof(RunState));
    if (!m->w || !m->s) return -1;
    fp = fopen(path, "rb");
    if (!fp) return -2;
    if (fread(m->w, sizeof(Weights), 1, fp) != 1) {
        fclose(fp);
        return -3;
    }
    fclose(fp);
    swap_weights_if_little_endian(m->w);
    return 0;
}

static int llm_next(LLM *m, const int *tokens, int n_tok) {
    if (n_tok > SEQ_LEN) {               /* keep only the newest SEQ_LEN tokens */
        tokens += n_tok - SEQ_LEN;
        n_tok = SEQ_LEN;
    }
    forward(m->w, m->s, tokens, n_tok);
    return sample_top_k(m->s->logits, VOCAB_SIZE, TOP_K, 0.7f);
}

#endif /* LLM_H */
