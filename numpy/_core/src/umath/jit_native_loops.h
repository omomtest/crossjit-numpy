/* Provider-private adapters for the initialized builtin NumPy loop table. */
typedef struct {
    PyUFuncObject *ufunc;
    int count;
    int f64_idx;
    int f32_idx;
    int i32_idx;
    int i64_idx;
    PyUFuncGenericFunction functions[64];
    void *data[64];
} NumpyCrossJitBuiltin;
static NumpyCrossJitBuiltin numpy_crossjit_builtins[11];

static int
cj_find_homogeneous_ufunc_idx(PyUFuncObject *ufunc, int dtype)
{
    for (int j = 0; j < ufunc->ntypes; j++) {
        int same = 1;
        for (int a = 0; a < ufunc->nargs; a++) {
            if (ufunc->types[j * ufunc->nargs + a] != dtype) {
                same = 0;
                break;
            }
        }
        if (same) {
            return j;
        }
    }
    return -1;
}

static void
numpy_crossjit_capture_builtins(void)
{
    PyObject *objects[] = {
        crossjit_state.add, crossjit_state.subtract, crossjit_state.multiply,
        crossjit_state.true_divide, crossjit_state.negative,
        crossjit_state.minimum, crossjit_state.maximum,
        crossjit_state.sqrt, crossjit_state.exp, crossjit_state.tanh,
        crossjit_state.matmul,
    };
    for (int i = 0; i < 11; i++) {
        PyUFuncObject *ufunc = (PyUFuncObject *)objects[i];
        NumpyCrossJitBuiltin *trusted = &numpy_crossjit_builtins[i];
        trusted->ufunc = ufunc;
        trusted->f64_idx = trusted->f32_idx = trusted->i32_idx = trusted->i64_idx = -1;
        if (!ufunc || ufunc->ntypes > 64) {
            continue;
        }
        trusted->count = ufunc->ntypes;
        memcpy(trusted->functions, ufunc->functions,
               (size_t)ufunc->ntypes * sizeof(trusted->functions[0]));
        memcpy(trusted->data, ufunc->data,
               (size_t)ufunc->ntypes * sizeof(trusted->data[0]));
        trusted->f64_idx = cj_find_homogeneous_ufunc_idx(ufunc, NPY_DOUBLE);
        trusted->f32_idx = cj_find_homogeneous_ufunc_idx(ufunc, NPY_FLOAT);
        trusted->i32_idx = cj_find_homogeneous_ufunc_idx(ufunc, NPY_INT);
        trusted->i64_idx = cj_find_homogeneous_ufunc_idx(
            ufunc, sizeof(npy_long) == 8 ? NPY_LONG : NPY_LONGLONG);
    }
}

static int
numpy_crossjit_builtin_unchanged(int i)
{
    NumpyCrossJitBuiltin *trusted = &numpy_crossjit_builtins[i];
    PyUFuncObject *ufunc = trusted->ufunc;
    return ufunc && trusted->count > 0 && ufunc->ntypes == trusted->count &&
           ufunc->userloops == NULL &&
           memcmp(ufunc->functions, trusted->functions,
                  (size_t)trusted->count * sizeof(trusted->functions[0])) == 0 &&
           memcmp(ufunc->data, trusted->data,
                  (size_t)trusted->count * sizeof(trusted->data[0])) == 0;
}

/* O(1) hot-path ufunc check for a specific guarded dtype (P1.1). */
static inline int
numpy_crossjit_builtin_dtype_unchanged(int i, int typenum)
{
    const NumpyCrossJitBuiltin *trusted = &numpy_crossjit_builtins[i];
    PyUFuncObject *ufunc = trusted->ufunc;
    if (!ufunc || trusted->count <= 0 || ufunc->ntypes != trusted->count ||
        ufunc->userloops != NULL) {
        return 0;
    }
    int idx = -1;
    if (typenum == NPY_DOUBLE) idx = trusted->f64_idx;
    else if (typenum == NPY_FLOAT) idx = trusted->f32_idx;
    else if (typenum == NPY_INT) idx = trusted->i32_idx;
    else if (typenum == NPY_LONG || typenum == NPY_LONGLONG) idx = trusted->i64_idx;
    if (idx >= 0) {
        return ufunc->functions[idx] == trusted->functions[idx] &&
               ufunc->data[idx] == trusted->data[idx];
    }
    return numpy_crossjit_builtin_unchanged(i);
}

static void
numpy_crossjit_select_native_loop(uint8_t op, int dtype,
                                  NumpyCrossJitNativeLoop *loop)
{
    PyObject *objects[] = {
        crossjit_state.add, crossjit_state.subtract, crossjit_state.multiply,
        crossjit_state.true_divide, crossjit_state.negative,
        crossjit_state.minimum, crossjit_state.maximum,
    };
    if (op >= sizeof(objects) / sizeof(objects[0]) ||
        !numpy_crossjit_builtin_unchanged(op)) {
        return;
    }
    PyUFuncObject *ufunc = (PyUFuncObject *)objects[op];
    if (!ufunc || ufunc->nout != 1 ||
        ufunc->nin != (op == NUMPY_CROSSJIT_KERNEL_NEGATIVE ? 1 : 2)) {
        return;
    }
    for (int i = 0; i < ufunc->ntypes; i++) {
        int same = 1;
        for (int j = 0; j < ufunc->nargs; j++) {
            same &= ufunc->types[i * ufunc->nargs + j] == dtype;
        }
        if (same && ufunc->functions[i] && ufunc->data[i] == NULL) {
            loop->ufunc = ufunc;
            loop->entry = ufunc->functions[i];
            loop->index = i;
            return;
        }
    }
}

typedef struct {
    PyUFuncGenericFunction entry;
    int nin;
} CjNativeLoopRowCtx;

static int
cj_native_loop_row_cb(
    const void *const *row_inputs, const npy_intp *inner_strides,
    char *dst_row, npy_intp out_inner_stride, npy_intp inner_size, void *vctx)
{
    const CjNativeLoopRowCtx *c = (const CjNativeLoopRowCtx *)vctx;
    char *args[3];
    npy_intp steps[3];
    for (int k = 0; k < c->nin; k++) {
        args[k] = (char *)row_inputs[k];
        steps[k] = inner_strides[k];
    }
    args[c->nin] = dst_row;
    steps[c->nin] = out_inner_stride;
    npy_intp dims[1] = { inner_size };
    c->entry(args, dims, steps, NULL);
    return 1;
}

static int
numpy_crossjit_native_loop(
    const NumpyCrossJitNativeLoop *loop, const NumpyCrossJitKernelNode *node,
    const void *const *inputs, const npy_intp strides[][NPY_MAXDIMS],
    int rank, const npy_intp *shape, char *output, npy_intp size, npy_intp width)
{
    (void)node;
    PyUFuncObject *ufunc = loop->ufunc;
    if (ufunc->functions[loop->index] != loop->entry ||
        ufunc->data[loop->index] != NULL) {
        return 0;
    }
    npy_intp out_strides[NPY_MAXDIMS] = {0};
    npy_intp st = width;
    for (int ax = rank - 1; ax >= 0; ax--) {
        out_strides[ax] = st;
        st *= shape[ax];
    }
    CjNativeLoopRowCtx ctx = { loop->entry, ufunc->nin };
    return cj_nd_iterate_rows(
        (uint8_t)ufunc->nin, inputs, strides, (uint8_t)rank, shape,
        output, out_strides, size, cj_native_loop_row_cb, &ctx);
}
