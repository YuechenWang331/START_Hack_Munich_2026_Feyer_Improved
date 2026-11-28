/*
 * Static-pattern sparse LU kernels for differometor.static_lu (optional C extension).
 *
 * All F frequencies share one sparsity pattern and one pivot sequence. Factors are stored
 * slot-major: data[slot * F + f], complex128. The frequency loop is innermost and contiguous,
 * so every pivot step is a handful of streaming loops the compiler can vectorise.
 *
 * Arrays are passed through the buffer protocol (no NumPy C API).
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>

/* Complex numbers are interleaved doubles (re, im); arithmetic is written out so the compiler
 * vectorises it (C99 complex operators call __muldc3 for Annex G inf/NaN handling). */

static int get_buffer(PyObject *obj, Py_buffer *view, int writable, Py_ssize_t itemsize, const char *name) {
    int flags = PyBUF_C_CONTIGUOUS | (writable ? PyBUF_WRITABLE : 0);
    if (PyObject_GetBuffer(obj, view, flags) != 0) {
        return -1;
    }
    if (view->itemsize != itemsize) {
        PyErr_Format(PyExc_TypeError, "%s: unexpected item size %zd (expected %zd)", name, view->itemsize, itemsize);
        PyBuffer_Release(view);
        return -1;
    }
    return 0;
}

/*
 * factor(data, F, pivots, l_ptr, l_idx, t_ptr, t_idx, t_l, t_u)
 *   for pivot n with diagonal slot k = pivots[n]:
 *     data[l] /= data[k]                    for l in l_idx[l_ptr[n]:l_ptr[n+1]]
 *     data[t] -= data[t_l] * data[t_u]      for the update terms t_ptr[n]:t_ptr[n+1]
 */
static PyObject *factor(PyObject *self, PyObject *args) {
    PyObject *o_data, *o_piv, *o_lptr, *o_lidx, *o_tptr, *o_tidx, *o_tl, *o_tu;
    Py_ssize_t F;
    if (!PyArg_ParseTuple(args, "OnOOOOOOO", &o_data, &F, &o_piv, &o_lptr, &o_lidx, &o_tptr, &o_tidx, &o_tl, &o_tu)) {
        return NULL;
    }
    Py_buffer b_data, b_piv, b_lptr, b_lidx, b_tptr, b_tidx, b_tl, b_tu;
    if (get_buffer(o_data, &b_data, 1, 16, "data")) return NULL;
    if (get_buffer(o_piv, &b_piv, 0, 8, "pivots")) goto fail0;
    if (get_buffer(o_lptr, &b_lptr, 0, 8, "l_ptr")) goto fail1;
    if (get_buffer(o_lidx, &b_lidx, 0, 8, "l_idx")) goto fail2;
    if (get_buffer(o_tptr, &b_tptr, 0, 8, "t_ptr")) goto fail3;
    if (get_buffer(o_tidx, &b_tidx, 0, 8, "t_idx")) goto fail4;
    if (get_buffer(o_tl, &b_tl, 0, 8, "t_l")) goto fail5;
    if (get_buffer(o_tu, &b_tu, 0, 8, "t_u")) goto fail6;
    {
        double *data = (double *)b_data.buf;
        const int64_t *piv = b_piv.buf, *lptr = b_lptr.buf, *lidx = b_lidx.buf;
        const int64_t *tptr = b_tptr.buf, *tidx = b_tidx.buf, *tl = b_tl.buf, *tu = b_tu.buf;
        Py_ssize_t npiv = b_piv.len / 8;
        double *inv = (double *)PyMem_RawMalloc(sizeof(double) * 2 * (F > 0 ? F : 1));
        if (!inv) { PyErr_NoMemory(); goto done; }
        Py_BEGIN_ALLOW_THREADS
        for (Py_ssize_t n = 0; n < npiv; n++) {
            const double *d = data + 2 * piv[n] * F;
            for (Py_ssize_t f = 0; f < F; f++) {
                double re = d[2 * f], im = d[2 * f + 1], s = 1.0 / (re * re + im * im);
                inv[2 * f] = re * s;
                inv[2 * f + 1] = -im * s;
            }
            for (int64_t j = lptr[n]; j < lptr[n + 1]; j++) {
                double *l = data + 2 * lidx[j] * F;
                for (Py_ssize_t f = 0; f < F; f++) {
                    double re = l[2 * f], im = l[2 * f + 1];
                    l[2 * f] = re * inv[2 * f] - im * inv[2 * f + 1];
                    l[2 * f + 1] = re * inv[2 * f + 1] + im * inv[2 * f];
                }
            }
            for (int64_t j = tptr[n]; j < tptr[n + 1]; j++) {
                double *t = data + 2 * tidx[j] * F;
                const double *a = data + 2 * tl[j] * F, *b = data + 2 * tu[j] * F;
                for (Py_ssize_t f = 0; f < F; f++) {
                    double ar = a[2 * f], ai = a[2 * f + 1], br = b[2 * f], bi = b[2 * f + 1];
                    t[2 * f] -= ar * br - ai * bi;
                    t[2 * f + 1] -= ar * bi + ai * br;
                }
            }
        }
        Py_END_ALLOW_THREADS
        PyMem_RawFree(inv);
    }
done:
    PyBuffer_Release(&b_tu);
fail6: PyBuffer_Release(&b_tl);
fail5: PyBuffer_Release(&b_tidx);
fail4: PyBuffer_Release(&b_tptr);
fail3: PyBuffer_Release(&b_lidx);
fail2: PyBuffer_Release(&b_lptr);
fail1: PyBuffer_Release(&b_piv);
fail0: PyBuffer_Release(&b_data);
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}

/*
 * trisolve(x, F, data, order, ptr, cols, slots, diag, conj)
 *   for r in order:  x[r] = (x[r] - sum_j coef(slots[j]) * x[cols[j]]) / (diag ? coef(r) : 1)
 *   with coef(s) = data[s] or conj(data[s]); dependencies of row r are ptr[r]:ptr[r+1].
 *   x is (N, F) complex, modified in place.
 */
static PyObject *trisolve(PyObject *self, PyObject *args) {
    PyObject *o_x, *o_data, *o_order, *o_ptr, *o_cols, *o_slots;
    Py_ssize_t F;
    int use_diag, use_conj;
    if (!PyArg_ParseTuple(args, "OnOOOOOpp", &o_x, &F, &o_data, &o_order, &o_ptr, &o_cols, &o_slots, &use_diag, &use_conj)) {
        return NULL;
    }
    Py_buffer b_x, b_data, b_order, b_ptr, b_cols, b_slots;
    if (get_buffer(o_x, &b_x, 1, 16, "x")) return NULL;
    if (get_buffer(o_data, &b_data, 0, 16, "data")) goto g0;
    if (get_buffer(o_order, &b_order, 0, 8, "order")) goto g1;
    if (get_buffer(o_ptr, &b_ptr, 0, 8, "ptr")) goto g2;
    if (get_buffer(o_cols, &b_cols, 0, 8, "cols")) goto g3;
    if (get_buffer(o_slots, &b_slots, 0, 8, "slots")) goto g4;
    {
        double *x = (double *)b_x.buf;
        const double *data = (const double *)b_data.buf;
        const int64_t *order = b_order.buf, *ptr = b_ptr.buf, *cols = b_cols.buf, *slots = b_slots.buf;
        Py_ssize_t n = b_order.len / 8;
        double sign = use_conj ? -1.0 : 1.0;  /* conj flips the imaginary part of the coefficient */
        Py_BEGIN_ALLOW_THREADS
        for (Py_ssize_t i = 0; i < n; i++) {
            int64_t r = order[i];
            double *xr = x + 2 * r * F;
            for (int64_t j = ptr[r]; j < ptr[r + 1]; j++) {
                const double *c = data + 2 * slots[j] * F;
                const double *xc = x + 2 * cols[j] * F;
                for (Py_ssize_t f = 0; f < F; f++) {
                    double cr = c[2 * f], ci = sign * c[2 * f + 1], vr = xc[2 * f], vi = xc[2 * f + 1];
                    xr[2 * f] -= cr * vr - ci * vi;
                    xr[2 * f + 1] -= cr * vi + ci * vr;
                }
            }
            if (use_diag) {
                const double *d = data + 2 * r * F;
                for (Py_ssize_t f = 0; f < F; f++) {
                    double dr = d[2 * f], di = sign * d[2 * f + 1], s = 1.0 / (dr * dr + di * di);
                    double vr = xr[2 * f], vi = xr[2 * f + 1];
                    xr[2 * f] = (vr * dr + vi * di) * s;
                    xr[2 * f + 1] = (vi * dr - vr * di) * s;
                }
            }
        }
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&b_slots);
g4: PyBuffer_Release(&b_cols);
g3: PyBuffer_Release(&b_ptr);
g2: PyBuffer_Release(&b_order);
g1: PyBuffer_Release(&b_data);
g0: PyBuffer_Release(&b_x);
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}

/*
 * pair_products(out, F, rows, cols, lam, x, w, q)
 *   out[k] = -lam[rows[k]] * x[cols[k]] - conj(w[rows[k]]) * q[cols[k]]   (rows of F values)
 * The reverse-pass cotangent of the signal matrix entries.
 */
static PyObject *pair_products(PyObject *self, PyObject *args) {
    PyObject *o_out, *o_r, *o_c, *o_lam, *o_x, *o_w, *o_q;
    Py_ssize_t F;
    if (!PyArg_ParseTuple(args, "OnOOOOOO", &o_out, &F, &o_r, &o_c, &o_lam, &o_x, &o_w, &o_q)) return NULL;
    Py_buffer b_out, b_r, b_c, b_lam, b_x, b_w, b_q;
    if (get_buffer(o_out, &b_out, 1, 16, "out")) return NULL;
    if (get_buffer(o_r, &b_r, 0, 8, "rows")) goto p0;
    if (get_buffer(o_c, &b_c, 0, 8, "cols")) goto p1;
    if (get_buffer(o_lam, &b_lam, 0, 16, "lam")) goto p2;
    if (get_buffer(o_x, &b_x, 0, 16, "x")) goto p3;
    if (get_buffer(o_w, &b_w, 0, 16, "w")) goto p4;
    if (get_buffer(o_q, &b_q, 0, 16, "q")) goto p5;
    {
        double *out = (double *)b_out.buf;
        const int64_t *rows = b_r.buf, *cols = b_c.buf;
        const double *lam = b_lam.buf, *x = b_x.buf, *w = b_w.buf, *q = b_q.buf;
        Py_ssize_t nnz = b_r.len / 8;
        Py_BEGIN_ALLOW_THREADS
        for (Py_ssize_t k = 0; k < nnz; k++) {
            const double *l = lam + 2 * rows[k] * F, *xv = x + 2 * cols[k] * F;
            const double *wv = w + 2 * rows[k] * F, *qv = q + 2 * cols[k] * F;
            double *o = out + 2 * k * F;
            for (Py_ssize_t f = 0; f < F; f++) {
                double lr = l[2 * f], li = l[2 * f + 1], xr = xv[2 * f], xi = xv[2 * f + 1];
                double wr = wv[2 * f], wi = -wv[2 * f + 1], qr = qv[2 * f], qi = qv[2 * f + 1];
                o[2 * f] = -(lr * xr - li * xi) - (wr * qr - wi * qi);
                o[2 * f + 1] = -(lr * xi + li * xr) - (wr * qi + wi * qr);
            }
        }
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&b_q);
p5: PyBuffer_Release(&b_w);
p4: PyBuffer_Release(&b_x);
p3: PyBuffer_Release(&b_lam);
p2: PyBuffer_Release(&b_c);
p1: PyBuffer_Release(&b_r);
p0: PyBuffer_Release(&b_out);
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}

/* ------------------------------------------------------------------------------------------
 * analyze(rows, cols, n): symbolic analysis for the static-pattern LU.
 *   Minimum-degree ordering of the symmetrised pattern (diagonal pivots), fill pattern of L and U,
 *   slot numbering (diagonal 0..n-1, L by column then row, U by row then column) and the
 *   elimination program for factor(). Bitsets of n bits per row; ties go to the lowest index.
 * Returns bytes: (new, input_slots, pivots, l_ptr, l_idx, t_ptr, t_idx, t_l, t_u,
 *                 l_rows, l_cols, u_rows, u_cols) as int64 arrays.
 * ------------------------------------------------------------------------------------------ */
#include <string.h>
#include <stdlib.h>

static inline __attribute__((always_inline)) int popcount64(uint64_t x) { return __builtin_popcountll(x); }

static inline __attribute__((always_inline)) int64_t rank_below(const uint64_t *bits, int64_t pos) {
    /* number of set bits strictly below position pos */
    int64_t w = pos >> 6, count = 0;
    for (int64_t i = 0; i < w; i++) count += popcount64(bits[i]);
    uint64_t mask = (pos & 63) ? ((1ULL << (pos & 63)) - 1) : 0;
    return count + popcount64(bits[w] & mask);
}

static PyObject *make_bytes(const int64_t *data, Py_ssize_t count) {
    return PyBytes_FromStringAndSize((const char *)data, count * (Py_ssize_t)sizeof(int64_t));
}

/* x86-64: also build a version with the popcnt instruction (every x86-64 server CPU since about
 * 2008 has it); the loader picks it at start-up when the CPU supports it. Without the flag the
 * compiler calls a slow library routine for every popcount. Other platforms are unaffected. */
#if defined(__x86_64__) && defined(__GNUC__) && defined(__linux__)
#define ANALYZE_CLONES __attribute__((target_clones("popcnt", "default")))
#else
#define ANALYZE_CLONES
#endif

ANALYZE_CLONES
static PyObject *analyze(PyObject *self, PyObject *args) {
    PyObject *o_r, *o_c;
    Py_ssize_t n;
    if (!PyArg_ParseTuple(args, "OOn", &o_r, &o_c, &n)) return NULL;
    Py_buffer b_r, b_c;
    if (get_buffer(o_r, &b_r, 0, 8, "rows")) return NULL;
    if (get_buffer(o_c, &b_c, 0, 8, "cols")) { PyBuffer_Release(&b_r); return NULL; }
    const int64_t *rows = b_r.buf, *cols = b_c.buf;
    Py_ssize_t nnz = b_r.len / 8;
    Py_ssize_t W = (n + 63) / 64;
    PyObject *result = NULL;

    uint64_t *adj = calloc((size_t)(n * W), 8), *U = calloc((size_t)(n * W), 8), *Lc = calloc((size_t)(n * W), 8);
    uint64_t *nb = calloc((size_t)W, 8);
    int64_t *deg = calloc((size_t)n, 8), *newpos = calloc((size_t)n, 8), *lptrk = calloc((size_t)n + 1, 8), *uptrk = calloc((size_t)n + 1, 8);
    char *done = calloc((size_t)n, 1);
    int64_t *input_slots = malloc((size_t)(nnz > 0 ? nnz : 1) * 8);
    int64_t *pivots = NULL, *l_ptr = NULL, *l_idx = NULL, *t_ptr = NULL, *t_idx = NULL, *t_l = NULL, *t_u = NULL;
    int64_t *l_rows = NULL, *l_cols = NULL, *u_rows = NULL, *u_cols = NULL, *preL = NULL, *preU = NULL;
    if (!adj || !U || !Lc || !nb || !deg || !newpos || !lptrk || !uptrk || !done || !input_slots) { PyErr_NoMemory(); goto cleanup; }

    /* 1. minimum degree on the symmetrised pattern */
    for (Py_ssize_t e = 0; e < nnz; e++) {
        int64_t r = rows[e], c = cols[e];
        if (r < 0 || c < 0 || r >= n || c >= n) { PyErr_SetString(PyExc_IndexError, "index out of range"); goto cleanup; }
        if (r != c) { adj[r * W + (c >> 6)] |= 1ULL << (c & 63); adj[c * W + (r >> 6)] |= 1ULL << (r & 63); }
    }
    for (Py_ssize_t i = 0; i < n; i++) { int64_t d = 0; for (Py_ssize_t w = 0; w < W; w++) d += popcount64(adj[i * W + w]); deg[i] = d; }
    /* Pivot choice: lowest degree, ties to the lowest index. A binary min-heap of keys
     * deg * (n + 1) + index with lazy deletion (stale keys are skipped when popped) makes the same
     * choices as a full scan, without visiting all n unknowns at every step. */
    Py_ssize_t heap_cap = n + 1, heap_n = 0;
    for (Py_ssize_t i = 0; i < n; i++) heap_cap += deg[i];
    int64_t *heap = malloc((size_t)(heap_cap > 0 ? heap_cap : 1) * 8);
    if (!heap) { PyErr_NoMemory(); goto cleanup; }
#define HEAP_PUSH(key) do { int64_t _k = (key); Py_ssize_t _p = heap_n++; \
        while (_p > 0 && heap[(_p - 1) / 2] > _k) { heap[_p] = heap[(_p - 1) / 2]; _p = (_p - 1) / 2; } \
        heap[_p] = _k; } while (0)
    for (Py_ssize_t i = 0; i < n; i++) HEAP_PUSH(deg[i] * (n + 1) + i);
    for (Py_ssize_t step = 0; step < n; step++) {
        int64_t node = -1;
        while (heap_n > 0) {
            int64_t top = heap[0], last = heap[--heap_n];
            Py_ssize_t p = 0;
            for (;;) {  /* sift `last` down from the root */
                Py_ssize_t ch = 2 * p + 1;
                if (ch >= heap_n) break;
                if (ch + 1 < heap_n && heap[ch + 1] < heap[ch]) ch++;
                if (heap[ch] >= last) break;
                heap[p] = heap[ch]; p = ch;
            }
            if (heap_n > 0) heap[p] = last;
            int64_t i = top % (n + 1);
            if (!done[i] && top / (n + 1) == deg[i]) { node = i; break; }
        }
        done[node] = 1;
        newpos[node] = step;
        memcpy(nb, adj + node * W, (size_t)W * 8);
        for (Py_ssize_t w = 0; w < W; w++) {
            uint64_t bits = nb[w];
            while (bits) {
                int b = __builtin_ctzll(bits); bits &= bits - 1;
                int64_t j = w * 64 + b;
                uint64_t *aj = adj + j * W;
                int64_t d = 0;
                for (Py_ssize_t v = 0; v < W; v++) { aj[v] |= nb[v]; }
                aj[j >> 6] &= ~(1ULL << (j & 63));
                aj[node >> 6] &= ~(1ULL << (node & 63));
                for (Py_ssize_t v = 0; v < W; v++) d += popcount64(aj[v]);
                if (d != deg[j]) {
                    deg[j] = d;
                    if (heap_n >= heap_cap) {  /* grow (rare: degrees rise with fill) */
                        heap_cap *= 2;
                        int64_t *grown = realloc(heap, (size_t)heap_cap * 8);
                        if (!grown) { free(heap); PyErr_NoMemory(); goto cleanup; }
                        heap = grown;
                    }
                    HEAP_PUSH(d * (n + 1) + j);
                }
            }
        }
        memset(adj + node * W, 0, (size_t)W * 8);
    }
#undef HEAP_PUSH
    free(heap);

    /* 2. fill pattern of the permuted matrix */
    for (Py_ssize_t e = 0; e < nnz; e++) {
        int64_t i = newpos[rows[e]], j = newpos[cols[e]];
        if (j > i) U[i * W + (j >> 6)] |= 1ULL << (j & 63);
        else if (i > j) Lc[j * W + (i >> 6)] |= 1ULL << (i & 63);
    }
    for (Py_ssize_t k = 0; k < n; k++) {
        uint64_t *lower = Lc + k * W, *upper = U + k * W;
        int any_l = 0, any_u = 0;
        for (Py_ssize_t w = 0; w < W; w++) { any_l |= lower[w] != 0; any_u |= upper[w] != 0; }
        if (!any_l || !any_u) continue;
        for (Py_ssize_t w = 0; w < W; w++) {
            uint64_t bits = lower[w];
            while (bits) {  /* row i of U gains upper bits j > i */
                int b = __builtin_ctzll(bits); bits &= bits - 1;
                int64_t i = w * 64 + b;
                uint64_t *ui = U + i * W;
                for (Py_ssize_t v = (i + 1) >> 6; v < W; v++) {
                    uint64_t m = upper[v];
                    if (v == ((i + 1) >> 6) && ((i + 1) & 63)) m &= ~((1ULL << ((i + 1) & 63)) - 1);
                    ui[v] |= m;
                }
            }
        }
        for (Py_ssize_t w = 0; w < W; w++) {
            uint64_t bits = upper[w];
            while (bits) {  /* column j of L gains lower bits i > j */
                int b = __builtin_ctzll(bits); bits &= bits - 1;
                int64_t j = w * 64 + b;
                uint64_t *lj = Lc + j * W;
                for (Py_ssize_t v = (j + 1) >> 6; v < W; v++) {
                    uint64_t m = lower[v];
                    if (v == ((j + 1) >> 6) && ((j + 1) & 63)) m &= ~((1ULL << ((j + 1) & 63)) - 1);
                    lj[v] |= m;
                }
            }
        }
    }

    /* 3. slot numbering */
    for (Py_ssize_t k = 0; k < n; k++) {
        int64_t cl = 0, cu = 0;
        for (Py_ssize_t w = 0; w < W; w++) { cl += popcount64(Lc[k * W + w]); cu += popcount64(U[k * W + w]); }
        lptrk[k + 1] = lptrk[k] + cl;
        uptrk[k + 1] = uptrk[k] + cu;
    }
    int64_t nL = lptrk[n], nU = uptrk[n];
    /* Prefix bit counts per word, so the rank of a bit within its row is one popcount. */
    preL = malloc((size_t)(n * W + 1) * 8);
    preU = malloc((size_t)(n * W + 1) * 8);
    if (!preL || !preU) { PyErr_NoMemory(); goto cleanup; }
    for (Py_ssize_t k = 0; k < n; k++) {
        int64_t sl = lptrk[k], su = uptrk[k];
        for (Py_ssize_t w = 0; w < W; w++) {
            preL[k * W + w] = sl; sl += popcount64(Lc[k * W + w]);
            preU[k * W + w] = su; su += popcount64(U[k * W + w]);
        }
    }
#define RANK(bits, pre, pos) ((pre)[(pos) >> 6] + popcount64((bits)[(pos) >> 6] & (((pos) & 63) ? ((1ULL << ((pos) & 63)) - 1) : 0)))
#define SLOT(i, j) ((i) == (j) ? (int64_t)(i) : ((i) > (j) ? n + RANK(Lc + (j) * W, preL + (j) * W, (i)) \
                                                            : n + nL + RANK(U + (i) * W, preU + (i) * W, (j))))
    for (Py_ssize_t e = 0; e < nnz; e++) input_slots[e] = SLOT(newpos[rows[e]], newpos[cols[e]]);

    /* 4. elimination program */
    int64_t npiv = 0, nl = 0, nt = 0;
    for (Py_ssize_t k = 0; k < n; k++) {
        int64_t cl = lptrk[k + 1] - lptrk[k], cu = uptrk[k + 1] - uptrk[k];
        if (cl) { npiv++; nl += cl; nt += cl * cu; }
    }
    pivots = malloc((size_t)(npiv + 1) * 8); l_ptr = malloc((size_t)(npiv + 1) * 8); t_ptr = malloc((size_t)(npiv + 1) * 8);
    l_idx = malloc((size_t)(nl + 1) * 8); t_idx = malloc((size_t)(nt + 1) * 8); t_l = malloc((size_t)(nt + 1) * 8); t_u = malloc((size_t)(nt + 1) * 8);
    l_rows = malloc((size_t)(nL + 1) * 8); l_cols = malloc((size_t)(nL + 1) * 8); u_rows = malloc((size_t)(nU + 1) * 8); u_cols = malloc((size_t)(nU + 1) * 8);
    if (!pivots || !l_ptr || !t_ptr || !l_idx || !t_idx || !t_l || !t_u || !l_rows || !l_cols || !u_rows || !u_cols) { PyErr_NoMemory(); goto cleanup; }
    {
        int64_t p = 0, li = 0, ti = 0, a = 0, bidx = 0;
        l_ptr[0] = 0; t_ptr[0] = 0;
        int64_t *ups = malloc((size_t)(n + 1) * 8), *upslot = malloc((size_t)(n + 1) * 8);
        if (!ups || !upslot) { free(ups); free(upslot); PyErr_NoMemory(); goto cleanup; }
        for (Py_ssize_t k = 0; k < n; k++) {
            /* L and U entry lists in slot order */
            for (Py_ssize_t w = 0; w < W; w++) {
                uint64_t bits = Lc[k * W + w];
                while (bits) { int b = __builtin_ctzll(bits); bits &= bits - 1; l_rows[a] = w * 64 + b; l_cols[a] = k; a++; }
                bits = U[k * W + w];
                while (bits) { int b = __builtin_ctzll(bits); bits &= bits - 1; u_rows[bidx] = k; u_cols[bidx] = w * 64 + b; bidx++; }
            }
            int64_t cl = lptrk[k + 1] - lptrk[k];
            if (!cl) continue;
            int64_t cu = 0;
            for (Py_ssize_t w = 0; w < W; w++) {
                uint64_t bits = U[k * W + w];
                while (bits) { int b = __builtin_ctzll(bits); bits &= bits - 1; int64_t j = w * 64 + b; ups[cu] = j; upslot[cu] = n + nL + uptrk[k] + cu; cu++; }
            }
            int64_t r = 0;
            for (Py_ssize_t w = 0; w < W; w++) {
                uint64_t bits = Lc[k * W + w];
                while (bits) {
                    int b = __builtin_ctzll(bits); bits &= bits - 1;
                    int64_t i = w * 64 + b, sik = n + lptrk[k] + r; r++;
                    l_idx[li++] = sik;
                    for (int64_t q = 0; q < cu; q++) {
                        int64_t j = ups[q];
                        t_idx[ti] = SLOT(i, j); t_l[ti] = sik; t_u[ti] = upslot[q]; ti++;
                    }
                }
            }
            pivots[p] = k; p++;
            l_ptr[p] = li; t_ptr[p] = ti;
        }
        free(ups); free(upslot);
    }
#undef SLOT
#undef RANK
    result = Py_BuildValue("(NNNNNNNNNNNNNn)",
        make_bytes(newpos, n), make_bytes(input_slots, nnz), make_bytes(pivots, npiv), make_bytes(l_ptr, npiv + 1),
        make_bytes(l_idx, nl), make_bytes(t_ptr, npiv + 1), make_bytes(t_idx, nt), make_bytes(t_l, nt), make_bytes(t_u, nt),
        make_bytes(l_rows, nL), make_bytes(l_cols, nL), make_bytes(u_rows, nU), make_bytes(u_cols, nU), (Py_ssize_t)(n + nL + nU));

cleanup:
    free(adj); free(U); free(Lc); free(nb); free(deg); free(newpos); free(lptrk); free(uptrk); free(done); free(input_slots);
    free(pivots); free(l_ptr); free(l_idx); free(t_ptr); free(t_idx); free(t_l); free(t_u);
    free(l_rows); free(l_cols); free(u_rows); free(u_cols); free(preL); free(preU);
    PyBuffer_Release(&b_r); PyBuffer_Release(&b_c);
    return result;
}


/* ------------------------------------------------------------------------------------------
 * slot_reverse(bar, F, conj_rows, scaled_rows, picks, sources, carrier, carrier_bar)
 *   Reverse of the slot gather, in place on bar (rows of F complex values):
 *   1. bar[r] = conj(bar[r]) for r in conj_rows;
 *   2. for j: s = sum_f bar[scaled_rows[j], f] * sources[j, f];
 *            carrier_bar[picks[j]] -= s;  bar[scaled_rows[j]] *= -carrier[picks[j]].
 * ------------------------------------------------------------------------------------------ */
static PyObject *slot_reverse(PyObject *self, PyObject *args) {
    PyObject *o_bar, *o_cr, *o_sr, *o_pk, *o_src, *o_car, *o_cb;
    Py_ssize_t F;
    if (!PyArg_ParseTuple(args, "OnOOOOOO", &o_bar, &F, &o_cr, &o_sr, &o_pk, &o_src, &o_car, &o_cb)) return NULL;
    Py_buffer b_bar, b_cr, b_sr, b_pk, b_src, b_car, b_cb;
    if (get_buffer(o_bar, &b_bar, 1, 16, "bar")) return NULL;
    if (get_buffer(o_cr, &b_cr, 0, 8, "conj_rows")) goto s0;
    if (get_buffer(o_sr, &b_sr, 0, 8, "scaled_rows")) goto s1;
    if (get_buffer(o_pk, &b_pk, 0, 8, "picks")) goto s2;
    if (get_buffer(o_src, &b_src, 0, 16, "sources")) goto s3;
    if (get_buffer(o_car, &b_car, 0, 16, "carrier")) goto s4;
    if (get_buffer(o_cb, &b_cb, 1, 16, "carrier_bar")) goto s5;
    {
        double *bar = (double *)b_bar.buf, *cb = (double *)b_cb.buf;
        const int64_t *cr = b_cr.buf, *sr = b_sr.buf, *pk = b_pk.buf;
        const double *src = b_src.buf, *car = b_car.buf;
        Py_ssize_t nc = b_cr.len / 8, ns = b_sr.len / 8;
        Py_BEGIN_ALLOW_THREADS
        for (Py_ssize_t k = 0; k < nc; k++) {
            double *row = bar + 2 * cr[k] * F;
            for (Py_ssize_t f = 0; f < F; f++) row[2 * f + 1] = -row[2 * f + 1];
        }
        for (Py_ssize_t j = 0; j < ns; j++) {
            double *row = bar + 2 * sr[j] * F;
            const double *sv = src + 2 * j * F;
            double sum_r = 0.0, sum_i = 0.0;
            for (Py_ssize_t f = 0; f < F; f++) {
                double br = row[2 * f], bi = row[2 * f + 1], xr = sv[2 * f], xi = sv[2 * f + 1];
                sum_r += br * xr - bi * xi;
                sum_i += br * xi + bi * xr;
            }
            cb[2 * pk[j]] -= sum_r;
            cb[2 * pk[j] + 1] -= sum_i;
            double mr = -car[2 * pk[j]], mi = -car[2 * pk[j] + 1];
            for (Py_ssize_t f = 0; f < F; f++) {
                double br = row[2 * f], bi = row[2 * f + 1];
                row[2 * f] = br * mr - bi * mi;
                row[2 * f + 1] = br * mi + bi * mr;
            }
        }
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&b_cb);
s5: PyBuffer_Release(&b_car);
s4: PyBuffer_Release(&b_src);
s3: PyBuffer_Release(&b_pk);
s2: PyBuffer_Release(&b_sr);
s1: PyBuffer_Release(&b_cr);
s0: PyBuffer_Release(&b_bar);
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}

/* ------------------------------------------------------------------------------------------
 * tape_add(out, Fr, rows, row_idx, partial, flat, rows_in)
 *   out[flat[k]] += Re(g * partial[k]) over k = (a * rows_in + i) * W + w (C order),
 *   with g = rows[row_idx[w] * Fr + i]: one derivative-tape entry, accumulated in the same
 *   order as np.bincount over the concatenated weights.
 * ------------------------------------------------------------------------------------------ */
static PyObject *tape_add(PyObject *self, PyObject *args) {
    PyObject *o_out, *o_rows, *o_idx, *o_par, *o_flat;
    Py_ssize_t Fr, rows_in;
    if (!PyArg_ParseTuple(args, "OnOOOOn", &o_out, &Fr, &o_rows, &o_idx, &o_par, &o_flat, &rows_in)) return NULL;
    Py_buffer b_out, b_rows, b_idx, b_par, b_flat;
    if (get_buffer(o_out, &b_out, 1, 8, "out")) return NULL;
    if (get_buffer(o_rows, &b_rows, 0, 16, "rows")) goto t0;
    if (get_buffer(o_idx, &b_idx, 0, 8, "row_idx")) goto t1;
    if (get_buffer(o_par, &b_par, 0, 16, "partial")) goto t2;
    if (get_buffer(o_flat, &b_flat, 0, 8, "flat")) goto t3;
    {
        double *out = (double *)b_out.buf;
        const double *rows = b_rows.buf, *par = b_par.buf;
        const int64_t *idx = b_idx.buf, *flat = b_flat.buf;
        Py_ssize_t W = b_idx.len / 8, total = b_flat.len / 8;
        Py_ssize_t per_a = rows_in * W;
        Py_BEGIN_ALLOW_THREADS
        for (Py_ssize_t k = 0; k < total; k++) {
            Py_ssize_t rem = k % per_a, i = rem / W, w = rem % W;
            const double *g = rows + 2 * (idx[w] * Fr + i);
            out[flat[k]] += g[0] * par[2 * k] - g[1] * par[2 * k + 1];
        }
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&b_flat);
t3: PyBuffer_Release(&b_par);
t2: PyBuffer_Release(&b_idx);
t1: PyBuffer_Release(&b_rows);
t0: PyBuffer_Release(&b_out);
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}

/* ------------------------------------------------------------------------------------------
 * slot_forward(values, F, from_output, output_index, coef, from_base, base, scaled, picks,
 *              carrier, sources, conj_rows)
 *   values[from_output[k]] = coef[output_index[k]]  (rows of F complex values)
 *   values[from_base[k]]   = base[k]
 *   sources[j] = values[scaled[j]];  values[scaled[j]] *= -carrier[picks[j]]
 *   values[r] = conj(values[r]) for r in conj_rows
 *   (every target t is stored in row row_map[t] of values)
 * ------------------------------------------------------------------------------------------ */
static PyObject *slot_forward(PyObject *self, PyObject *args) {
    PyObject *o[12];
    Py_ssize_t F;
    if (!PyArg_ParseTuple(args, "OnOOOOOOOOOOO", &o[0], &F, &o[1], &o[2], &o[3], &o[4], &o[5], &o[6], &o[7],
                          &o[8], &o[9], &o[10], &o[11])) return NULL;
    Py_buffer b[12];
    const int writable[12] = {1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0};
    const int item[12] = {16, 8, 8, 16, 8, 16, 8, 8, 16, 16, 8, 8};
    const char *names[12] = {"values", "from_output", "output_index", "coef", "from_base", "base", "scaled",
                             "picks", "carrier", "sources", "conj_rows", "row_map"};
    int got = 0;
    for (; got < 12; got++)
        if (get_buffer(o[got], &b[got], writable[got], item[got], names[got])) break;
    if (got == 12) {
        double *values = b[0].buf, *sources = b[9].buf;
        const int64_t *fo = b[1].buf, *oi = b[2].buf, *fb = b[4].buf, *sc = b[6].buf, *pk = b[7].buf, *cr = b[10].buf;
        const int64_t *rm = b[11].buf; /* target -> row of values */
        const double *coef = b[3].buf, *base = b[5].buf, *car = b[8].buf;
        Py_ssize_t no = b[1].len / 8, nb = b[4].len / 8, ns = b[6].len / 8, nc = b[10].len / 8;
        Py_BEGIN_ALLOW_THREADS
        for (Py_ssize_t k = 0; k < no; k++)
            memcpy(values + 2 * rm[fo[k]] * F, coef + 2 * oi[k] * F, (size_t)(2 * F) * sizeof(double));
        for (Py_ssize_t k = 0; k < nb; k++) {
            double *row = values + 2 * rm[fb[k]] * F;
            for (Py_ssize_t f = 0; f < F; f++) { row[2 * f] = base[2 * k]; row[2 * f + 1] = base[2 * k + 1]; }
        }
        for (Py_ssize_t j = 0; j < ns; j++) {
            double *row = values + 2 * rm[sc[j]] * F, *src = sources + 2 * j * F;
            memcpy(src, row, (size_t)(2 * F) * sizeof(double));
            double mr = -car[2 * pk[j]], mi = -car[2 * pk[j] + 1];
            for (Py_ssize_t f = 0; f < F; f++) {
                double xr = row[2 * f], xi = row[2 * f + 1];
                row[2 * f] = xr * mr - xi * mi;
                row[2 * f + 1] = xr * mi + xi * mr;
            }
        }
        for (Py_ssize_t k = 0; k < nc; k++) {
            double *row = values + 2 * rm[cr[k]] * F;
            for (Py_ssize_t f = 0; f < F; f++) row[2 * f + 1] = -row[2 * f + 1];
        }
        Py_END_ALLOW_THREADS
    }
    for (int i = 0; i < got; i++) PyBuffer_Release(&b[i]);
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}

/* ------------------------------------------------------------------------------------------
 * tape_add_strided(out, Fr, rows, row_idx, flat, address, n_active, rows_in, W, sa, si, sw, is_complex)
 *   As tape_add, reading the partial derivatives in place from a strided array at `address`
 *   (strides sa, si, sw in bytes; real float64 or complex128), so no contiguous copy is made.
 *   The caller keeps that array alive during the call.
 * ------------------------------------------------------------------------------------------ */
static PyObject *tape_add_strided(PyObject *self, PyObject *args) {
    PyObject *o_out, *o_rows, *o_idx, *o_flat;
    Py_ssize_t Fr, address, n_active, rows_in, W, sa, si, sw;
    int is_complex;
    if (!PyArg_ParseTuple(args, "OnOOOnnnnnnni", &o_out, &Fr, &o_rows, &o_idx, &o_flat, &address,
                          &n_active, &rows_in, &W, &sa, &si, &sw, &is_complex)) return NULL;
    Py_buffer b_out, b_rows, b_idx, b_flat;
    if (get_buffer(o_out, &b_out, 1, 8, "out")) return NULL;
    if (get_buffer(o_rows, &b_rows, 0, 16, "rows")) goto u0;
    if (get_buffer(o_idx, &b_idx, 0, 8, "row_idx")) goto u1;
    if (get_buffer(o_flat, &b_flat, 0, 8, "flat")) goto u2;
    {
        double *out = (double *)b_out.buf;
        const double *rows = b_rows.buf;
        const int64_t *idx = b_idx.buf, *flat = b_flat.buf;
        const char *base = (const char *)address;
        Py_BEGIN_ALLOW_THREADS
        Py_ssize_t k = 0;
        for (Py_ssize_t a = 0; a < n_active; a++)
            for (Py_ssize_t i = 0; i < rows_in; i++)
                for (Py_ssize_t w = 0; w < W; w++, k++) {
                    const double *g = rows + 2 * (idx[w] * Fr + i);
                    const double *p = (const double *)(base + a * sa + i * si + w * sw);
                    out[flat[k]] += is_complex ? g[0] * p[0] - g[1] * p[1] : g[0] * p[0];
                }
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&b_flat);
u2: PyBuffer_Release(&b_idx);
u1: PyBuffer_Release(&b_rows);
u0: PyBuffer_Release(&b_out);
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}

/* ------------------------------------------------------------------------------------------
 * pair_products_sel(out, F, sel, rows, cols, w, z)
 *   out[sel[k]] = -conj(w[rows[k]]) * z[cols[k]]  (rows of F values): the signal-matrix
 *   cotangent when lam = alpha * conj(w), with z = alpha * x + q, for the selected slots only.
 * ------------------------------------------------------------------------------------------ */
static PyObject *pair_products_sel(PyObject *self, PyObject *args) {
    PyObject *o_out, *o_sel, *o_r, *o_c, *o_w, *o_z;
    Py_ssize_t F;
    if (!PyArg_ParseTuple(args, "OnOOOOO", &o_out, &F, &o_sel, &o_r, &o_c, &o_w, &o_z)) return NULL;
    Py_buffer b_out, b_sel, b_r, b_c, b_w, b_z;
    if (get_buffer(o_out, &b_out, 1, 16, "out")) return NULL;
    if (get_buffer(o_sel, &b_sel, 0, 8, "sel")) goto v0;
    if (get_buffer(o_r, &b_r, 0, 8, "rows")) goto v1;
    if (get_buffer(o_c, &b_c, 0, 8, "cols")) goto v2;
    if (get_buffer(o_w, &b_w, 0, 16, "w")) goto v3;
    if (get_buffer(o_z, &b_z, 0, 16, "z")) goto v4;
    {
        double *out = (double *)b_out.buf;
        const int64_t *sel = b_sel.buf, *rows = b_r.buf, *cols = b_c.buf;
        const double *w = b_w.buf, *z = b_z.buf;
        Py_ssize_t n = b_sel.len / 8;
        Py_BEGIN_ALLOW_THREADS
        for (Py_ssize_t k = 0; k < n; k++) {
            const double *wv = w + 2 * rows[k] * F, *zv = z + 2 * cols[k] * F;
            double *o = out + 2 * sel[k] * F;
            for (Py_ssize_t f = 0; f < F; f++) {
                double wr = wv[2 * f], wi = -wv[2 * f + 1], zr = zv[2 * f], zi = zv[2 * f + 1];
                o[2 * f] = -(wr * zr - wi * zi);
                o[2 * f + 1] = -(wr * zi + wi * zr);
            }
        }
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&b_z);
v4: PyBuffer_Release(&b_w);
v3: PyBuffer_Release(&b_c);
v2: PyBuffer_Release(&b_r);
v1: PyBuffer_Release(&b_sel);
v0: PyBuffer_Release(&b_out);
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}

/* ------------------------------------------------------------------------------------------
 * trisolve_multi(x, F, K, data, order, ptr, cols, slots, use_diag, use_conj)
 *   Like trisolve, for K right-hand sides per frequency: x has rows of K*F values (block k holds
 *   right-hand side k for every frequency). Each coefficient is loaded once for all K.
 * ------------------------------------------------------------------------------------------ */
static PyObject *trisolve_multi(PyObject *self, PyObject *args) {
    PyObject *o_x, *o_data, *o_order, *o_ptr, *o_cols, *o_slots;
    Py_ssize_t F, K;
    int use_diag, use_conj;
    if (!PyArg_ParseTuple(args, "OnnOOOOOpp", &o_x, &F, &K, &o_data, &o_order, &o_ptr, &o_cols, &o_slots,
                          &use_diag, &use_conj)) return NULL;
    Py_buffer b_x, b_data, b_order, b_ptr, b_cols, b_slots;
    if (get_buffer(o_x, &b_x, 1, 16, "x")) return NULL;
    if (get_buffer(o_data, &b_data, 0, 16, "data")) goto m0;
    if (get_buffer(o_order, &b_order, 0, 8, "order")) goto m1;
    if (get_buffer(o_ptr, &b_ptr, 0, 8, "ptr")) goto m2;
    if (get_buffer(o_cols, &b_cols, 0, 8, "cols")) goto m3;
    if (get_buffer(o_slots, &b_slots, 0, 8, "slots")) goto m4;
    {
        double *x = (double *)b_x.buf;
        const double *data = (const double *)b_data.buf;
        const int64_t *order = b_order.buf, *ptr = b_ptr.buf, *cols = b_cols.buf, *slots = b_slots.buf;
        Py_ssize_t n = b_order.len / 8, W = K * F;
        double sign = use_conj ? -1.0 : 1.0;
        Py_BEGIN_ALLOW_THREADS
        for (Py_ssize_t i = 0; i < n; i++) {
            int64_t r = order[i];
            double *xr = x + 2 * r * W;
            for (int64_t j = ptr[r]; j < ptr[r + 1]; j++) {
                const double *c = data + 2 * slots[j] * F;
                const double *xc = x + 2 * cols[j] * W;
                for (Py_ssize_t f = 0; f < F; f++) {
                    double cr = c[2 * f], ci = sign * c[2 * f + 1];
                    for (Py_ssize_t k = 0; k < K; k++) {
                        Py_ssize_t o = 2 * (k * F + f);
                        double vr = xc[o], vi = xc[o + 1];
                        xr[o] -= cr * vr - ci * vi;
                        xr[o + 1] -= cr * vi + ci * vr;
                    }
                }
            }
            if (use_diag) {
                const double *d = data + 2 * r * F;
                for (Py_ssize_t f = 0; f < F; f++) {
                    double dr = d[2 * f], di = sign * d[2 * f + 1], s = 1.0 / (dr * dr + di * di);
                    for (Py_ssize_t k = 0; k < K; k++) {
                        Py_ssize_t o = 2 * (k * F + f);
                        double vr = xr[o], vi = xr[o + 1];
                        xr[o] = (vr * dr + vi * di) * s;
                        xr[o + 1] = (vi * dr - vr * di) * s;
                    }
                }
            }
        }
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&b_slots);
m4: PyBuffer_Release(&b_cols);
m3: PyBuffer_Release(&b_ptr);
m2: PyBuffer_Release(&b_order);
m1: PyBuffer_Release(&b_data);
m0: PyBuffer_Release(&b_x);
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"trisolve_multi", trisolve_multi, METH_VARARGS, "Triangular solve with several right-hand sides per frequency."},
    {"pair_products_sel", pair_products_sel, METH_VARARGS, "Signal-matrix cotangent for selected slots when lam = alpha conj(w)."},
    {"tape_add_strided", tape_add_strided, METH_VARARGS, "tape_add reading strided partial derivatives in place."},
    {"slot_forward", slot_forward, METH_VARARGS, "Matrix slot values from component outputs (gather, carrier scaling, conjugates)."},
    {"tape_add", tape_add, METH_VARARGS, "Accumulate one derivative-tape entry into a gradient."},
    {"slot_reverse", slot_reverse, METH_VARARGS, "Reverse of the slot gather (conjugates, carrier scaling)."},
    {"analyze", analyze, METH_VARARGS, "Symbolic analysis (ordering, fill, slots, elimination program)."},
    {"pair_products", pair_products, METH_VARARGS, "Signal-matrix cotangent -lam[r]*x[c] - conj(w[r])*q[c]."},
    {"factor", factor, METH_VARARGS, "In-place static-pattern LU over all frequencies."},
    {"trisolve", trisolve, METH_VARARGS, "In-place sparse triangular solve over all frequencies."},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_lu_kernel", NULL, -1, methods};

PyMODINIT_FUNC PyInit__lu_kernel(void) { return PyModule_Create(&module); }
