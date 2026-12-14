/* Provider-private adapters and full identity/dispatch-hook verification for
 * the initialized builtin NumPy ufunc loop table (14 builtin ufuncs). */
#define NUMPY_CJ_BUILTIN_COUNT 14

typedef struct {
    PyUFuncObject *ufunc;
    int count;
    const char *types;
    PyUFunc_TypeResolutionFunc *type_resolver;
    PyObject *loops_obj;
    Py_ssize_t loops_len;
    uint8_t loops_captured;
    int f64_idx;
    int f32_idx;
    int i32_idx;
    int i64_idx;
    PyUFuncGenericFunction functions[64];
    void *data[64];
} NumpyCrossJitBuiltin;
static NumpyCrossJitBuiltin numpy_crossjit_builtins[NUMPY_CJ_BUILTIN_COUNT];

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
    PyObject *objects[NUMPY_CJ_BUILTIN_COUNT] = {
        crossjit_state.add,         /*  0 */
        crossjit_state.subtract,    /*  1 */
        crossjit_state.multiply,    /*  2 */
        crossjit_state.true_divide, /*  3 */
        crossjit_state.negative,    /*  4 */
        crossjit_state.minimum,     /*  5 */
        crossjit_state.maximum,     /*  6 */
        crossjit_state.sqrt,        /*  7 */
        crossjit_state.exp,         /*  8 */
        crossjit_state.tanh,        /*  9 */
        crossjit_state.matmul,      /* 10 */
        crossjit_state.absolute,    /* 11 */
        crossjit_state.fabs,        /* 12 */
        crossjit_state.power,       /* 13 */
    };
    for (int i = 0; i < NUMPY_CJ_BUILTIN_COUNT; i++) {
        PyUFuncObject *ufunc = (PyUFuncObject *)objects[i];
        NumpyCrossJitBuiltin *trusted = &numpy_crossjit_builtins[i];
        memset(trusted, 0, sizeof(*trusted));
        trusted->ufunc = ufunc;
        trusted->f64_idx = trusted->f32_idx = trusted->i32_idx = trusted->i64_idx = -1;
        trusted->loops_len = -1;
        if (!ufunc || ufunc->ntypes > 64) {
            continue;
        }
        trusted->count = ufunc->ntypes;
        trusted->types = ufunc->types;
        trusted->type_resolver = ufunc->type_resolver;
        trusted->loops_obj = NULL;
        trusted->loops_len = -1;
        trusted->loops_captured = 0;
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

static inline int
numpy_crossjit_builtin_hooks_unchanged(NumpyCrossJitBuiltin *trusted)
{
    PyUFuncObject *ufunc = trusted->ufunc;
    if (!ufunc || trusted->count <= 0 ||
        ufunc->ntypes != trusted->count ||
        ufunc->types != trusted->types ||
        ufunc->userloops != NULL ||
        ufunc->type_resolver != trusted->type_resolver) {
        return 0;
    }
    /* Lazily snapshot ufunc->_loops after NumPy's Python-level import finishes
     * registering built-in DType loops (e.g. StringDType), then guard O(1)
     * against any subsequent PyUFunc_AddLoopFromSpec / promoter mutation. */
    if (!trusted->loops_captured) {
        trusted->loops_obj = ufunc->_loops;
        trusted->loops_len = (ufunc->_loops != NULL && PyList_CheckExact(ufunc->_loops)) ?
            PyList_GET_SIZE(ufunc->_loops) : -1;
        trusted->loops_captured = 1;
    }
    if (ufunc->_loops != trusted->loops_obj) {
        return 0;
    }
    if (trusted->loops_obj != NULL && PyList_CheckExact(ufunc->_loops) &&
        PyList_GET_SIZE(ufunc->_loops) != trusted->loops_len) {
        return 0;
    }
    return 1;
}

static int
numpy_crossjit_builtin_unchanged(int i)
{
    if (i < 0 || i >= NUMPY_CJ_BUILTIN_COUNT) {
        return 0;
    }
    NumpyCrossJitBuiltin *trusted = &numpy_crossjit_builtins[i];
    PyUFuncObject *ufunc = trusted->ufunc;
    return numpy_crossjit_builtin_hooks_unchanged(trusted) &&
           memcmp(ufunc->functions, trusted->functions,
                  (size_t)trusted->count * sizeof(trusted->functions[0])) == 0 &&
           memcmp(ufunc->data, trusted->data,
                  (size_t)trusted->count * sizeof(trusted->data[0])) == 0;
}

/* O(1) hot-path ufunc identity & implementation check for a guarded dtype. */
static inline int
numpy_crossjit_builtin_dtype_unchanged(int i, int typenum)
{
    if (i < 0 || i >= NUMPY_CJ_BUILTIN_COUNT) {
        return 0;
    }
    NumpyCrossJitBuiltin *trusted = &numpy_crossjit_builtins[i];
    PyUFuncObject *ufunc = trusted->ufunc;
    if (!numpy_crossjit_builtin_hooks_unchanged(trusted)) {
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

static inline uint32_t
numpy_crossjit_cj_op_builtin_mask(uint8_t cj_op)
{
    switch (cj_op) {
    case CJ_OP_ADD:         return 1u << 0;
    case CJ_OP_SUBTRACT:    return 1u << 1;
    case CJ_OP_MULTIPLY:    return 1u << 2;
    case CJ_OP_TRUE_DIVIDE: return 1u << 3;
    case CJ_OP_NEGATIVE:    return 1u << 4;
    case CJ_OP_MINIMUM:     return 1u << 5;
    case CJ_OP_MAXIMUM:     return 1u << 6;
    case CJ_OP_SQRT:        return (1u << 7) | (1u << 13); /* sqrt or x**0.5 */
    case CJ_OP_SQUARE:      return 1u << 13;               /* x**2 */
    case CJ_OP_ABS:         return (1u << 11) | (1u << 12);/* absolute/fabs */
    case CJ_OP_EXP:         return 1u << 8;
    case CJ_OP_TANH:        return 1u << 9;
    default:                return 0;
    }
}

static inline int
numpy_crossjit_verify_builtin_mask(uint32_t mask, int typenum)
{
    while (mask) {
        int b = __builtin_ctz(mask);
        mask &= mask - 1;
        if (!numpy_crossjit_builtin_dtype_unchanged(b, typenum)) {
            return 0;
        }
    }
    return 1;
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
        ufunc->nin != (op == CJ_OP_NEGATIVE ? 1 : 2)) {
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
    const void *const *row_inputs, const intptr_t *inner_strides,
    char *dst_row, intptr_t out_inner_stride, intptr_t inner_size, void *vctx)
{
    const CjNativeLoopRowCtx *c = (const CjNativeLoopRowCtx *)vctx;
    char *args[3];
    npy_intp steps[3];
    for (int k = 0; k < c->nin; k++) {
        args[k] = (char *)row_inputs[k];
        steps[k] = (npy_intp)inner_strides[k];
    }
    args[c->nin] = dst_row;
    steps[c->nin] = (npy_intp)out_inner_stride;
    npy_intp dims[1] = { (npy_intp)inner_size };
    c->entry(args, dims, steps, NULL);
    return 1;
}

static int
numpy_crossjit_native_loop(
    const NumpyCrossJitNativeLoop *loop, const CjKernelNode *node,
    const void *const *inputs, const npy_intp strides[][NPY_MAXDIMS],
    int rank, const npy_intp *shape, char *output, npy_intp size, npy_intp width)
{
    (void)node;
    PyUFuncObject *ufunc = loop->ufunc;
    if (ufunc->functions[loop->index] != loop->entry ||
        ufunc->data[loop->index] != NULL) {
        return 0;
    }
    intptr_t out_strides[NPY_MAXDIMS] = {0};
    intptr_t st = (intptr_t)width;
    for (int ax = rank - 1; ax >= 0; ax--) {
        out_strides[ax] = st;
        st *= (intptr_t)shape[ax];
    }
    CjNativeLoopRowCtx ctx = { loop->entry, ufunc->nin };
    return cj_dispatch_nd_iterate_rows(
        (uint8_t)ufunc->nin, inputs, (const intptr_t *)&strides[0][0], NPY_MAXDIMS,
        (uint8_t)rank, (const intptr_t *)shape,
        output, out_strides, (intptr_t)size, cj_native_loop_row_cb, &ctx);
}
