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

static PyMethodDef methods[] = {
    {"pair_products", pair_products, METH_VARARGS, "Signal-matrix cotangent -lam[r]*x[c] - conj(w[r])*q[c]."},
    {"factor", factor, METH_VARARGS, "In-place static-pattern LU over all frequencies."},
    {"trisolve", trisolve, METH_VARARGS, "In-place sparse triangular solve over all frequencies."},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_lu_kernel", NULL, -1, methods};

PyMODINIT_FUNC PyInit__lu_kernel(void) { return PyModule_Create(&module); }
