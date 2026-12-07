/* NumPy's CrossJIT v4 semantic provider.
 * Two-layer execution architecture:
 *  1. Elementwise DAG layer: Shape-Polymorphic Guard -> Tier-A explicit SIMD
 *     (jit_simd.h) -> Tier-B LLVM 21 ORC runtime SIMD JIT (jit_llvm_orc.c),
 *     plus zero-copy STORE_SUBSCR write-back fusion.
 *  2. Macro-op Stage layer: multi-stage scheduler (jit_native_stages.h) for
 *     matmul, dot, reductions, add.outer, sqrt, exp, tanh.
 * Plus domain-specific counted-loop lowering (prepare_counted_loop /
 * run_counted_loop) over Host's domain-agnostic loop skeleton. */
#define NPY_NO_DEPRECATED_API NPY_API_VERSION
#define _MULTIARRAYMODULE
#define _UMATHMODULE

#include <Python.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <opcode.h>
#include <stdlib.h>
#include <string.h>
#if defined(__APPLE__) || defined(__linux__)
#include <dlfcn.h>
#endif

#include "numpy/arrayobject.h"
#include "numpy/arrayscalars.h"
#include "numpy/npy_math.h"
#include "numpy/ufuncobject.h"
#include "jit_kernel.h"
#include "cj_dispatch.h"
#include "jit_provider.h"
#include "jit_telemetry.h"
#include "matmul.h"
#include "ufunc_object.h"
#include "npy_static_data.h"
#include "arrayfunction_override.h"
#include "extobj.h"

#ifdef PYJIT_PROVIDER_ABI_VERSION

/* Stable semantic operation identities. */
typedef enum {
    NUMPY_CROSSJIT_ADD,
    NUMPY_CROSSJIT_SUBTRACT,
    NUMPY_CROSSJIT_MULTIPLY,
    NUMPY_CROSSJIT_TRUE_DIVIDE,
    NUMPY_CROSSJIT_POWER,
    NUMPY_CROSSJIT_NEGATIVE,
    NUMPY_CROSSJIT_MINIMUM,
    NUMPY_CROSSJIT_MAXIMUM,
    NUMPY_CROSSJIT_LESS,
    NUMPY_CROSSJIT_LESS_EQUAL,
    NUMPY_CROSSJIT_LOGICAL_AND,
    NUMPY_CROSSJIT_MATMUL,
    NUMPY_CROSSJIT_ADD_OUTER,
    NUMPY_CROSSJIT_MEAN,
    NUMPY_CROSSJIT_MAXIMUM_REDUCE,
    NUMPY_CROSSJIT_BOOLEAN_SUBSCRIPT, /* reserved */
    NUMPY_CROSSJIT_ADD_REDUCE,
    NUMPY_CROSSJIT_SQRT,
    NUMPY_CROSSJIT_EXP,
    NUMPY_CROSSJIT_TANH,
    NUMPY_CROSSJIT_DOT,
    NUMPY_CROSSJIT_SUM,
    NUMPY_CROSSJIT_MAX,
    NUMPY_CROSSJIT_DOT_PUBLIC,
    NUMPY_CROSSJIT_AMAX,
    NUMPY_CROSSJIT_ABS,
} NumpyCrossJitOp;

#define NUMPY_CROSSJIT_INPLACE_FLAG (UINT64_C(1) << 63)

typedef struct {
    PyObject *add;
    PyObject *subtract;
    PyObject *multiply;
    PyObject *true_divide;
    PyObject *power;
    PyObject *negative;
    PyObject *minimum;
    PyObject *maximum;
    PyObject *less;
    PyObject *less_equal;
    PyObject *logical_and;
    PyObject *matmul;
    PyObject *mean;
    PyObject *add_outer;
    PyObject *maximum_reduce;
    PyObject *add_reduce;
    PyObject *sqrt;
    PyObject *exp;
    PyObject *tanh;
    PyObject *dot;
    PyObject *absolute;
    PyObject *fabs;
} NumpyCrossJitState;

typedef struct {
    int typenum;
    uint8_t ndim;
    uint8_t c_contiguous;
    uint8_t native_byteorder;
    uint8_t aligned;
    npy_intp dimensions[NPY_MAXDIMS];
    npy_intp strides[NPY_MAXDIMS];
} NumpyCrossJitArrayFact;

enum {
    NUMPY_CROSSJIT_ASSUME_ARRAY = 1,
    NUMPY_CROSSJIT_ASSUME_SCALAR = 2,
};

/* Shared refcounted guard plan: allocated once in prepare_region and shared
 * without copying between PyJitGuardPlan and PyJitExecPlan (S4). */
struct PyJitGuardPlan {
    uint32_t refcnt;
    uint8_t input_count;
    uint8_t staged;
    uint8_t shape_polymorphic;
    uint8_t alias_mask;
    uint32_t scalar_mask;
    uint32_t int_scalar_mask;
    uint32_t double_scalar_mask;
    uint32_t float_scalar_mask;
    uint32_t numpy_int_scalar_mask;
    uint32_t numpy_longlong_scalar_mask;
    uint32_t constant_mask;
    uint32_t builtin_ufunc_mask;
    uint32_t const_scalar_mask; /* Opt 2: pinned scalar value (e.g. pow 2.0 / 0.5) */
    double const_scalar_val[NUMPY_CROSSJIT_MAX_INPUTS];
    uint8_t constant_kinds[NUMPY_CROSSJIT_MAX_INPUTS];
    NumpyCrossJitArrayFact domain;
    NumpyCrossJitArrayFact inputs[NUMPY_CROSSJIT_MAX_INPUTS];
};

typedef struct {
    PyUFuncObject *ufunc;
    PyUFuncGenericFunction entry;
    int index;
} NumpyCrossJitNativeLoop;

typedef struct {
    uint8_t semantic_op;
    uint8_t left, right, output;
    uint8_t scalar_result;
    uint8_t axis_count, keepdims;
    int axes[NPY_MAXDIMS];
    NumpyCrossJitArrayFact domain;
    NumpyCrossJitNativeLoop loop;
    PyUFuncGenericFunction unary_entry;
    int unary_index;
} NumpyCrossJitStage;

/* Lightweight execution plan (< 360 bytes for elementwise DAGs). */
struct PyJitExecPlan {
    struct PyJitGuardPlan *guards; /* refcounted shared guard metadata */
    uint8_t node_count;
    uint8_t output_slot;
    uint8_t stage_count;
    uint8_t reuse_final_loop;
    uint8_t inplace_root;     /* Opt 1: final node writes directly into inputs[inplace_dst_slot] */
    uint8_t inplace_dst_slot;
    NumpyCrossJitKernelNode nodes[NUMPY_CROSSJIT_MAX_NODES];
    /* Shared Generator unified kernel dispatch table (Tier-A <-> Tier-B 1D/2D). */
    CjDispatchTable dispatch;
    /* Macro-op stage schedule (allocated only when stage_count > 0). */
    uint64_t stage_release_mask[NUMPY_CROSSJIT_MAX_NODES];
    NumpyCrossJitStage *stages;
};

/* C_NumPy prepare contract transferred to Host until lowering finishes. */
typedef struct {
    struct PyJitExecPlan execution;
    PyJitAssumption assumptions[NUMPY_CROSSJIT_MAX_INPUTS];
    const PyJitValueRef *dependencies[NUMPY_CROSSJIT_MAX_INPUTS][1];
    uint8_t scalar_keys[NUMPY_CROSSJIT_MAX_INPUTS];
} NumpyCrossJitContract;

/* Provider-private lowered counted-loop plan (S2). */
typedef enum {
    NUMPY_LOOP_PLAN_REDUCE_UNARY = 1,
    NUMPY_LOOP_PLAN_AFFINE_RECURRENCE = 2,
    NUMPY_LOOP_PLAN_SUBSCR_SINGLE_CONST = 3,
    NUMPY_LOOP_PLAN_SUBSCR_SINGLE_SRC = 4,
    NUMPY_LOOP_PLAN_SLICE_AXPY = 5,
} NumpyLoopPlanKind;

typedef struct {
    int8_t scale_extra_slot;
    int8_t scalar_extra_slot;
    uint8_t scalar_ndim;
    PyJitAffineIndex scalar_idx[PYJIT_LOOP_MAX_DIMS];
    int8_t scalar_inv_slot[PYJIT_LOOP_MAX_DIMS];
    int8_t vec_extra_slot;
    uint8_t vec_ndim;
    PyJitLoopSliceDim vec_dims[PYJIT_LOOP_MAX_DIMS];
    int8_t vec_idx_inv[PYJIT_LOOP_MAX_DIMS];
    int8_t vec_start_inv[PYJIT_LOOP_MAX_DIMS];
    int8_t vec_stop_inv[PYJIT_LOOP_MAX_DIMS];
    int8_t vec_step_inv[PYJIT_LOOP_MAX_DIMS];
} NumpyLoopAxpyTermPlan;

struct PyJitLoopPlan {
    NumpyLoopPlanKind kind;
    uint8_t ndim;
    uint8_t op;
    PyJitAffineIndex idx[PYJIT_LOOP_MAX_DIMS];
    PyJitAffineIndex src_idx[PYJIT_LOOP_MAX_DIMS];
    int8_t idx_inv_slot[PYJIT_LOOP_MAX_DIMS];
    int8_t src_inv_slot[PYJIT_LOOP_MAX_DIMS];
    int fn_kind;       /* 0=identity, 1=tanh, 2=sqrt, 3=exp */
    double const_val;
    CjTierBLoopRecFn orc_fn;
    uint8_t orc_dtype_kind;
    uint8_t orc_unit_contig;
    /* NUMPY_LOOP_PLAN_SLICE_AXPY */
    uint8_t dst_ndim;
    PyJitLoopSliceDim dst_dims[PYJIT_LOOP_MAX_DIMS];
    int8_t dst_idx_inv[PYJIT_LOOP_MAX_DIMS];
    int8_t dst_start_inv[PYJIT_LOOP_MAX_DIMS];
    int8_t dst_stop_inv[PYJIT_LOOP_MAX_DIMS];
    int8_t dst_step_inv[PYJIT_LOOP_MAX_DIMS];
    uint8_t axpy_term_count;
    NumpyLoopAxpyTermPlan axpy_terms[PYJIT_LOOP_MAX_AXPY_TERMS];
};

static NumpyCrossJitState crossjit_state;
static PyJitProviderKey crossjit_keys[208];
static PyJitProviderSpec crossjit_provider;
static _Thread_local int native_packing_active;
static int g_test_exec_error = 0; /* P1.3: cached NPY_CROSSJIT_TEST_EXEC_ERROR */

static void
numpy_crossjit_refresh_env_flags(void)
{
    const char *te = Py_GETENV("NPY_CROSSJIT_TEST_EXEC_ERROR");
    g_test_exec_error = (te != NULL && strcmp(te, "1") == 0) ? 1 : 0;
}

void
numpy_crossjit_native_record_packing(size_t bytes)
{
    if (native_packing_active) {
        crossjit_stats.packing_allocations++;
        crossjit_stats.packing_bytes += bytes;
    }
}

static inline void
guard_plan_incref(struct PyJitGuardPlan *g)
{
    if (g != NULL) {
        g->refcnt++;
    }
}

static inline void
guard_plan_decref(struct PyJitGuardPlan *g)
{
    if (g != NULL && --g->refcnt == 0) {
        PyMem_Free(g);
    }
}

static uint64_t
numpy_crossjit_min_work(void)
{
    const char *text = Py_GETENV("NPY_CROSSJIT_MIN_WORK");
    if (text == NULL || *text < '0' || *text > '9') {
        return 0;
    }
    errno = 0;
    char *end = NULL;
    unsigned long long value = strtoull(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0') {
        return 0;
    }
    return (uint64_t)value;
}

static uint64_t
numpy_crossjit_domain_elements(const NumpyCrossJitArrayFact *domain)
{
    uint64_t elements = 1;
    for (uint8_t axis = 0; axis < domain->ndim; axis++) {
        uint64_t dimension = (uint64_t)domain->dimensions[axis];
        if (dimension == 0) {
            return 0;
        }
        if (elements > UINT64_MAX / dimension) {
            return UINT64_MAX;
        }
        elements *= dimension;
    }
    return elements;
}

static int
numpy_crossjit_safe_array_owner(PyArrayObject *array)
{
    if (!PyArray_CheckExact((PyObject *)array)) {
        return 0;
    }
    /* Fast path for the common case: owned array with no base, no weakrefs,
     * and default data allocator. */
    if (PyArray_BASE(array) == NULL &&
        ((PyArrayObject_fields *)array)->weakreflist == NULL &&
        PyArray_HANDLER(array) == NULL) {
        return 1;
    }
    PyObject *owner = (PyObject *)array;
    for (int depth = 0; owner != NULL; depth++) {
        if (depth > NPY_MAXDIMS) {
            return 0;
        }
        if (!PyArray_CheckExact(owner)) {
            if (!PyBytes_CheckExact(owner) && !PyByteArray_CheckExact(owner)) {
                return 0;
            }
            break;
        }
        PyObject *handler = PyArray_HANDLER((PyArrayObject *)owner);
        if (handler && handler != PyDataMem_DefaultHandler) {
            return 0;
        }
        for (PyWeakReference *ref = (PyWeakReference *)
                ((PyArrayObject_fields *)owner)->weakreflist;
             ref; ref = ref->wr_next) {
            if (ref->wr_callback && ref->wr_callback != Py_None) {
                return 0;
            }
        }
        owner = PyArray_BASE((PyArrayObject *)owner);
    }
    return 1;
}

static int
numpy_crossjit_array_fact(PyArrayObject *array, NumpyCrossJitArrayFact *fact)
{
    if (!numpy_crossjit_safe_array_owner(array)) {
        return 0;
    }
    memset(fact, 0, sizeof(*fact));
    fact->typenum = PyArray_TYPE(array);
    fact->ndim = (uint8_t)PyArray_NDIM(array);
    fact->c_contiguous = PyArray_IS_C_CONTIGUOUS(array);
    fact->native_byteorder = PyArray_ISNOTSWAPPED(array);
    fact->aligned = PyArray_ISALIGNED(array);
    memcpy(fact->dimensions, PyArray_DIMS(array),
           (size_t)fact->ndim * sizeof(npy_intp));
    memcpy(fact->strides, PyArray_STRIDES(array),
           (size_t)fact->ndim * sizeof(npy_intp));
    return 1;
}

#include "jit_native_aliases.h"
static int numpy_crossjit_stage_c_order(const NumpyCrossJitArrayFact *);

static int
numpy_crossjit_same_callable(PyObject *left, PyObject *right)
{
    if (left == right) {
        return 1;
    }
    return left && right && PyCFunction_CheckExact(left) && PyCFunction_CheckExact(right) &&
           PyCFunction_GET_SELF(left) == PyCFunction_GET_SELF(right) &&
           PyCFunction_GET_FUNCTION(left) == PyCFunction_GET_FUNCTION(right) &&
           PyCFunction_GET_FLAGS(left) == PyCFunction_GET_FLAGS(right);
}

static PyJitResult
numpy_crossjit_recognize(const PyJitRecognizeRequest *request,
                         PyJitRecognition *recognition)
{
    NumpyCrossJitOp op;
    int inplace = 0;

    if (request->kind == PYJIT_OPERATION_BINARY) {
        switch (request->operation) {
            case NB_ADD: op = NUMPY_CROSSJIT_ADD; break;
            case NB_INPLACE_ADD: op = NUMPY_CROSSJIT_ADD; inplace = 1; break;
            case NB_SUBTRACT: op = NUMPY_CROSSJIT_SUBTRACT; break;
            case NB_INPLACE_SUBTRACT: op = NUMPY_CROSSJIT_SUBTRACT; inplace = 1; break;
            case NB_MULTIPLY: op = NUMPY_CROSSJIT_MULTIPLY; break;
            case NB_INPLACE_MULTIPLY: op = NUMPY_CROSSJIT_MULTIPLY; inplace = 1; break;
            case NB_TRUE_DIVIDE: op = NUMPY_CROSSJIT_TRUE_DIVIDE; break;
            case NB_INPLACE_TRUE_DIVIDE: op = NUMPY_CROSSJIT_TRUE_DIVIDE; inplace = 1; break;
            case NB_POWER: op = NUMPY_CROSSJIT_POWER; break;
            case NB_INPLACE_POWER: op = NUMPY_CROSSJIT_POWER; inplace = 1; break;
            case NB_MATRIX_MULTIPLY: op = NUMPY_CROSSJIT_MATMUL; break;
            case NB_INPLACE_MATRIX_MULTIPLY: op = NUMPY_CROSSJIT_MATMUL; inplace = 1; break;
            default: return PYJIT_RESULT_MISS;
        }
    }
    else if (request->kind == PYJIT_OPERATION_UNARY &&
             request->operation == PYJIT_UNARY_NEGATIVE) {
        op = NUMPY_CROSSJIT_NEGATIVE;
    }
    else if (request->kind == PYJIT_OPERATION_COMPARE) {
        if (request->operation == Py_LT) {
            op = NUMPY_CROSSJIT_LESS;
        }
        else if (request->operation == Py_LE) {
            op = NUMPY_CROSSJIT_LESS_EQUAL;
        }
        else {
            return PYJIT_RESULT_MISS;
        }
    }
    else if (request->kind == PYJIT_OPERATION_CALL && request->callable != NULL) {
        PyObject *callable = request->callable;
        int alias = numpy_crossjit_alias_index(callable);
        if (alias >= 0) op = NUMPY_CROSSJIT_SUM + alias;
        else if (callable == crossjit_state.add) op = NUMPY_CROSSJIT_ADD;
        else if (callable == crossjit_state.subtract) op = NUMPY_CROSSJIT_SUBTRACT;
        else if (callable == crossjit_state.multiply) op = NUMPY_CROSSJIT_MULTIPLY;
        else if (callable == crossjit_state.true_divide) op = NUMPY_CROSSJIT_TRUE_DIVIDE;
        else if (callable == crossjit_state.power) op = NUMPY_CROSSJIT_POWER;
        else if (callable == crossjit_state.negative) op = NUMPY_CROSSJIT_NEGATIVE;
        else if (callable == crossjit_state.minimum) op = NUMPY_CROSSJIT_MINIMUM;
        else if (callable == crossjit_state.maximum) op = NUMPY_CROSSJIT_MAXIMUM;
        else if (callable == crossjit_state.less) op = NUMPY_CROSSJIT_LESS;
        else if (callable == crossjit_state.less_equal) op = NUMPY_CROSSJIT_LESS_EQUAL;
        else if (callable == crossjit_state.logical_and) op = NUMPY_CROSSJIT_LOGICAL_AND;
        else if (callable == crossjit_state.matmul) op = NUMPY_CROSSJIT_MATMUL;
        else if (callable == crossjit_state.sqrt) op = NUMPY_CROSSJIT_SQRT;
        else if (callable == crossjit_state.exp) op = NUMPY_CROSSJIT_EXP;
        else if (callable == crossjit_state.tanh) op = NUMPY_CROSSJIT_TANH;
        else if (callable == crossjit_state.absolute || callable == crossjit_state.fabs) op = NUMPY_CROSSJIT_ABS;
        else if (callable == crossjit_state.dot) {
            if (request->operand_count != 2) return PYJIT_RESULT_MISS;
            for (uint8_t i = 0; i < 2; i++) {
                PyObject *value = PyJit_ValueGetObservedObject(request->operands[i]);
                if (!value || !PyArray_CheckExact(value) ||
                    PyArray_NDIM((PyArrayObject *)value) != 1) {
                    return PYJIT_RESULT_MISS;
                }
            }
            op = NUMPY_CROSSJIT_DOT;
        }
        else if (callable == crossjit_state.add_outer ||
                 (PyCFunction_CheckExact(callable) &&
                  PyCFunction_CheckExact(crossjit_state.add_outer) &&
                  PyCFunction_GET_FUNCTION(callable) == PyCFunction_GET_FUNCTION(crossjit_state.add_outer) &&
                  PyCFunction_GET_SELF(callable) == crossjit_state.add)) {
            op = NUMPY_CROSSJIT_ADD_OUTER;
        }
        else if (callable == crossjit_state.mean) op = NUMPY_CROSSJIT_MEAN;
        else if (numpy_crossjit_same_callable(callable, crossjit_state.maximum_reduce)) op = NUMPY_CROSSJIT_MAXIMUM_REDUCE;
        else if (numpy_crossjit_same_callable(callable, crossjit_state.add_reduce)) op = NUMPY_CROSSJIT_ADD_REDUCE;
        else return PYJIT_RESULT_MISS;
    }
    else {
        return PYJIT_RESULT_MISS;
    }
    if (request->kind == PYJIT_OPERATION_CALL &&
        request->call_descriptor_version != PYJIT_CALL_DESCRIPTOR_VERSION) {
        return PYJIT_RESULT_MISS;
    }
    if (op >= NUMPY_CROSSJIT_SUM && op != NUMPY_CROSSJIT_ABS &&
        !numpy_crossjit_alias_valid(op - NUMPY_CROSSJIT_SUM)) {
        return PYJIT_RESULT_MISS;
    }
    if (numpy_crossjit_is_reduction(op) && request->positional_count < 1) {
        return PYJIT_RESULT_MISS;
    }
    if (op == NUMPY_CROSSJIT_DOT_PUBLIC) {
        if (request->operand_count != 2) return PYJIT_RESULT_MISS;
        for (int i = 0; i < 2; i++) {
            PyObject *object = PyJit_ValueGetObservedObject(request->operands[i]);
            if (!object || !PyArray_CheckExact(object) ||
                PyArray_NDIM((PyArrayObject *)object) != 1) {
                return PYJIT_RESULT_MISS;
            }
        }
    }
    if (request->has_keywords && op != NUMPY_CROSSJIT_MAXIMUM_REDUCE &&
        op != NUMPY_CROSSJIT_ADD_REDUCE && op != NUMPY_CROSSJIT_SUM &&
        op != NUMPY_CROSSJIT_MAX && op != NUMPY_CROSSJIT_AMAX) {
        return PYJIT_RESULT_MISS;
    }
    if (request->kind == PYJIT_OPERATION_CALL &&
        op != NUMPY_CROSSJIT_ADD_REDUCE && op != NUMPY_CROSSJIT_MAXIMUM_REDUCE &&
        op != NUMPY_CROSSJIT_SUM && op != NUMPY_CROSSJIT_MAX && op != NUMPY_CROSSJIT_AMAX) {
        int arity = (op == NUMPY_CROSSJIT_NEGATIVE || op == NUMPY_CROSSJIT_SQRT ||
                     op == NUMPY_CROSSJIT_EXP || op == NUMPY_CROSSJIT_TANH ||
                     op == NUMPY_CROSSJIT_MEAN || op == NUMPY_CROSSJIT_ABS) ? 1 : 2;
        if (request->operand_count != arity) {
            return PYJIT_RESULT_MISS;
        }
    }
    recognition->semantic_id = ((uint64_t)op + 1) |
        (inplace ? NUMPY_CROSSJIT_INPLACE_FLAG : 0);
    crossjit_stats.nodes_recognized++;
    return PYJIT_RESULT_HIT;
}

static PyJitResult
numpy_crossjit_project_semantics(const PyJitRecognizeRequest *request,
                                 const PyJitRecognition *recognition,
                                 PyJitSemanticSummary *summary)
{
    int inplace = (recognition->semantic_id & NUMPY_CROSSJIT_INPLACE_FLAG) != 0;
    NumpyCrossJitOp op = (NumpyCrossJitOp)(
        (recognition->semantic_id & ~NUMPY_CROSSJIT_INPLACE_FLAG) - 1);
    int has_array = 0;
    int may_call_host = 0;
    for (uint8_t i = 0; i < request->operand_count; i++) {
        PyObject *object = PyJit_ValueGetObservedObject(request->operands[i]);
        if (object != NULL && PyArray_CheckExact(object)) {
            if (PyArray_NDIM((PyArrayObject *)object) != 0) {
                has_array = 1;
            }
            if (PyArray_TYPE((PyArrayObject *)object) == NPY_OBJECT) {
                may_call_host = 1;
            }
        }
    }
    int elementwise =
        op == NUMPY_CROSSJIT_ADD || op == NUMPY_CROSSJIT_SUBTRACT ||
        op == NUMPY_CROSSJIT_MULTIPLY || op == NUMPY_CROSSJIT_TRUE_DIVIDE ||
        op == NUMPY_CROSSJIT_NEGATIVE || op == NUMPY_CROSSJIT_MINIMUM ||
        op == NUMPY_CROSSJIT_MAXIMUM || op == NUMPY_CROSSJIT_SQRT ||
        op == NUMPY_CROSSJIT_ABS || op == NUMPY_CROSSJIT_POWER;
    int native_stage =
        op == NUMPY_CROSSJIT_MATMUL || op == NUMPY_CROSSJIT_ADD_OUTER ||
        op == NUMPY_CROSSJIT_ADD_REDUCE || op == NUMPY_CROSSJIT_MAXIMUM_REDUCE ||
        op == NUMPY_CROSSJIT_EXP || op == NUMPY_CROSSJIT_TANH ||
        op == NUMPY_CROSSJIT_DOT || (op >= NUMPY_CROSSJIT_SUM && op != NUMPY_CROSSJIT_ABS);
    PyTypeObject *native_result_type = NULL;
    if (op == NUMPY_CROSSJIT_ADD_OUTER) {
        native_result_type = &PyArray_Type;
    }
    if ((op == NUMPY_CROSSJIT_SQRT || op == NUMPY_CROSSJIT_EXP ||
         op == NUMPY_CROSSJIT_TANH) && has_array) {
        native_result_type = &PyArray_Type;
    }
    if ((op == NUMPY_CROSSJIT_MATMUL || op == NUMPY_CROSSJIT_DOT ||
         op == NUMPY_CROSSJIT_DOT_PUBLIC) && request->operand_count == 2) {
        PyObject *left = PyJit_ValueGetObservedObject(request->operands[0]);
        PyObject *right = PyJit_ValueGetObservedObject(request->operands[1]);
        if (left && right && PyArray_CheckExact(left) && PyArray_CheckExact(right)) {
            PyArrayObject *a = (PyArrayObject *)left, *b = (PyArrayObject *)right;
            if (PyArray_NDIM(a) == 1 && PyArray_NDIM(b) == 1 &&
                PyArray_TYPE(a) == PyArray_TYPE(b)) {
                if (PyArray_TYPE(a) == NPY_DOUBLE) native_result_type = &PyDoubleArrType_Type;
                if (PyArray_TYPE(a) == NPY_FLOAT) native_result_type = &PyFloatArrType_Type;
            }
            else if (PyArray_NDIM(a) > 0 && PyArray_NDIM(b) > 0) {
                native_result_type = &PyArray_Type;
            }
        }
    }
    if (numpy_crossjit_is_reduction(op)) {
        PyObject *axis = NULL, *keep = NULL;
        for (uint8_t i = 1; i < request->operand_count; i++) {
            PyObject *value = PyJit_ValueGetObservedObject(request->operands[i]);
            const char *name = NULL;
            if (i < request->positional_count) {
                name = i == 1 ? "axis" :
                       i == ((op == NUMPY_CROSSJIT_MAX || op == NUMPY_CROSSJIT_AMAX) ? 3 : 4) ?
                       "keepdims" : NULL;
            }
            else if (request->keyword_names) {
                PyObject *key = PyTuple_GET_ITEM(request->keyword_names, i - request->positional_count);
                if (PyUnicode_CheckExact(key)) name = PyUnicode_AsUTF8(key);
                if (PyErr_Occurred()) return PYJIT_RESULT_ERROR;
            }
            if (name && strcmp(name, "axis") == 0) axis = value;
            if (name && strcmp(name, "keepdims") == 0) keep = value;
        }
        PyObject *input = PyJit_ValueGetObservedObject(request->operands[0]);
        if (keep == Py_True && input && PyArray_CheckExact(input) &&
            PyArray_NDIM((PyArrayObject *)input) > 0) {
            native_result_type = &PyArray_Type;
        }
        else if (input && PyArray_CheckExact(input)) {
            PyArrayObject *a = (PyArrayObject *)input;
            int removed = (axis == Py_None || (!axis && op >= NUMPY_CROSSJIT_SUM)) ?
                PyArray_NDIM(a) :
                (axis && PyTuple_CheckExact(axis) ? (int)PyTuple_GET_SIZE(axis) : 1);
            if (PyArray_NDIM(a) > removed) {
                native_result_type = &PyArray_Type;
            }
            else if (PyArray_NDIM(a) == removed) {
                if (PyArray_TYPE(a) == NPY_DOUBLE) native_result_type = &PyDoubleArrType_Type;
                if (PyArray_TYPE(a) == NPY_FLOAT) native_result_type = &PyFloatArrType_Type;
            }
        }
    }
    *summary = (PyJitSemanticSummary){
        .struct_size = sizeof(PyJitSemanticSummary),
        .mutation = inplace ? PYJIT_MUTATION_ARGUMENT : PYJIT_MUTATION_NONE,
        .result_alias = inplace ? PYJIT_ALIAS_MAY_ALIAS_ARGUMENT : PYJIT_ALIAS_FRESH,
        .materialization = !inplace && (elementwise || native_stage) && !may_call_host ?
            PYJIT_MATERIALIZATION_VIRTUALIZABLE : PYJIT_MATERIALIZATION_REQUIRED,
        .replayability = !inplace && !may_call_host ?
            PYJIT_REPLAYABLE : PYJIT_NOT_REPLAYABLE,
        .may_raise = 1,
        .may_call_host = (uint8_t)may_call_host,
        .exact_result_type = elementwise && has_array ? &PyArray_Type : native_result_type,
    };
    return PYJIT_RESULT_HIT;
}

static int
numpy_crossjit_supported_dtype(int typenum)
{
    return typenum == NPY_FLOAT || typenum == NPY_DOUBLE ||
           (typenum == NPY_INT && sizeof(npy_int) == 4) ||
           (typenum == NPY_LONG && sizeof(npy_long) == 8) ||
           (typenum == NPY_LONGLONG && sizeof(npy_longlong) == 8);
}

static int
numpy_crossjit_safe_int_scalar(PyObject *object, int typenum)
{
    if (!PyLong_CheckExact(object)) {
        return 0;
    }
    long long value = PyLong_AsLongLong(object);
    if (value == -1 && PyErr_Occurred()) {
        PyErr_Clear();
        return 0;
    }
    if (typenum == NPY_INT && sizeof(npy_int) == 4) {
        return value >= INT32_MIN && value <= INT32_MAX;
    }
    if ((typenum == NPY_LONG && sizeof(npy_long) == 8) ||
        (typenum == NPY_LONGLONG && sizeof(npy_longlong) == 8)) {
        return 1;
    }
    long long limit = typenum == NPY_FLOAT ? INT64_C(16777216) : INT64_C(9007199254740992);
    return (typenum == NPY_FLOAT || typenum == NPY_DOUBLE) &&
           value >= -limit && value <= limit;
}

static int
numpy_crossjit_kernel_op(uint64_t semantic_id, int typenum, uint8_t *kernel_op)
{
    if (semantic_id & NUMPY_CROSSJIT_INPLACE_FLAG) {
        return 0;
    }
    NumpyCrossJitOp op = (NumpyCrossJitOp)(semantic_id - 1);
    switch (op) {
        case NUMPY_CROSSJIT_ADD: *kernel_op = NUMPY_CROSSJIT_KERNEL_ADD; return 1;
        case NUMPY_CROSSJIT_SUBTRACT: *kernel_op = NUMPY_CROSSJIT_KERNEL_SUBTRACT; return 1;
        case NUMPY_CROSSJIT_MULTIPLY: *kernel_op = NUMPY_CROSSJIT_KERNEL_MULTIPLY; return 1;
        case NUMPY_CROSSJIT_TRUE_DIVIDE:
            if (typenum == NPY_FLOAT || typenum == NPY_DOUBLE) {
                *kernel_op = NUMPY_CROSSJIT_KERNEL_TRUE_DIVIDE;
                return 1;
            }
            return 0;
        case NUMPY_CROSSJIT_NEGATIVE: *kernel_op = NUMPY_CROSSJIT_KERNEL_NEGATIVE; return 1;
        case NUMPY_CROSSJIT_MINIMUM:
            if (typenum == NPY_FLOAT || typenum == NPY_DOUBLE) {
                *kernel_op = NUMPY_CROSSJIT_KERNEL_MINIMUM;
                return 1;
            }
            return 0;
        case NUMPY_CROSSJIT_MAXIMUM:
            if (typenum == NPY_FLOAT || typenum == NPY_DOUBLE) {
                *kernel_op = NUMPY_CROSSJIT_KERNEL_MAXIMUM;
                return 1;
            }
            return 0;
        case NUMPY_CROSSJIT_SQRT:
            if (typenum == NPY_FLOAT || typenum == NPY_DOUBLE) {
                *kernel_op = NUMPY_CROSSJIT_KERNEL_SQRT;
                return 1;
            }
            return 0;
        case NUMPY_CROSSJIT_ABS:
            *kernel_op = NUMPY_CROSSJIT_KERNEL_ABS;
            return 1;
        case NUMPY_CROSSJIT_EXP:
            if (typenum == NPY_FLOAT || typenum == NPY_DOUBLE) {
                *kernel_op = NUMPY_CROSSJIT_KERNEL_EXP;
                return 1;
            }
            return 0;
        case NUMPY_CROSSJIT_TANH:
            if (typenum == NPY_FLOAT || typenum == NPY_DOUBLE) {
                *kernel_op = NUMPY_CROSSJIT_KERNEL_TANH;
                return 1;
            }
            return 0;
        default:
            return 0;
    }
}

/* Returns 1 for PyLongArrType_Type (64-bit), 2 for PyLongLongArrType_Type (64-bit), 0 otherwise. */
static int
numpy_crossjit_int64_class(PyObject *object)
{
    if (sizeof(npy_long) == 8 && Py_TYPE(object) == &PyLongArrType_Type) return 1;
    if (sizeof(npy_longlong) == 8 && Py_TYPE(object) == &PyLongLongArrType_Type) return 2;
    return 0;
}

static npy_int64
numpy_crossjit_int64_value(PyObject *object)
{
    return Py_TYPE(object) == &PyLongArrType_Type ?
        (npy_int64)PyArrayScalar_VAL(object, Long) :
        (npy_int64)PyArrayScalar_VAL(object, LongLong);
}

static int
numpy_crossjit_build_guards(const PyJitRegionView *region,
                            struct PyJitGuardPlan *guards)
{
    guards->input_count = PyJit_RegionGetInputCount(region);
    if (guards->input_count == 0 ||
        guards->input_count > NUMPY_CROSSJIT_MAX_INPUTS) {
        return 0;
    }
    int have_domain = 0;
    uint8_t domain_ndim = 0;
    for (uint8_t i = 0; i < guards->input_count; i++) {
        const PyJitRegionValue *input = PyJit_RegionGetInput(region, i);
        PyObject *object = input == NULL ? NULL :
            PyJit_ValueGetObservedObject(input->value);
        if (object != NULL && PyFloat_CheckExact(object)) {
            guards->scalar_mask |= (1u << i);
            continue;
        }
        if (object != NULL && Py_TYPE(object) == &PyDoubleArrType_Type) {
            guards->scalar_mask |= (1u << i);
            guards->double_scalar_mask |= (1u << i);
            continue;
        }
        if (object != NULL && Py_TYPE(object) == &PyFloatArrType_Type) {
            guards->scalar_mask |= (1u << i);
            guards->float_scalar_mask |= (1u << i);
            continue;
        }
        int i64_cls = object != NULL ? numpy_crossjit_int64_class(object) : 0;
        if (i64_cls != 0) {
            guards->scalar_mask |= (1u << i);
            guards->numpy_int_scalar_mask |= (1u << i);
            if (i64_cls == 2) {
                guards->numpy_longlong_scalar_mask |= (1u << i);
            }
            continue;
        }
        if (object != NULL && PyLong_CheckExact(object)) {
            guards->scalar_mask |= (1u << i);
            guards->int_scalar_mask |= (1u << i);
            (void)PyLong_AsLongLong(object);
            if (PyErr_Occurred()) {
                PyErr_Clear();
                return 0;
            }
            continue;
        }
        if (object == NULL || !PyArray_CheckExact(object) ||
            !numpy_crossjit_array_fact((PyArrayObject *)object, &guards->inputs[i]) ||
            !numpy_crossjit_stage_c_order(&guards->inputs[i])) {
            return 0;
        }
        NumpyCrossJitArrayFact *fact = &guards->inputs[i];
        if (!fact->native_byteorder || !fact->aligned ||
            !numpy_crossjit_supported_dtype(fact->typenum)) {
            return 0;
        }
        if (!have_domain) {
            guards->domain = *fact;
            have_domain = 1;
        }
        else if (fact->typenum != guards->domain.typenum) {
            return 0;
        }
        if (fact->ndim > domain_ndim) {
            domain_ndim = fact->ndim;
        }
    }
    if (!have_domain || domain_ndim == 0) {
        return 0;
    }
    guards->domain.ndim = domain_ndim;
    guards->domain.c_contiguous = 1;
    memset(guards->domain.dimensions, 0, sizeof(guards->domain.dimensions));
    memset(guards->domain.strides, 0, sizeof(guards->domain.strides));
    for (uint8_t axis = 0; axis < domain_ndim; axis++) {
        npy_intp dimension = 1;
        for (uint8_t i = 0; i < guards->input_count; i++) {
            if (guards->scalar_mask & (1u << i)) {
                continue;
            }
            NumpyCrossJitArrayFact *input = &guards->inputs[i];
            int input_axis = (int)axis - ((int)domain_ndim - input->ndim);
            npy_intp candidate = input_axis < 0 ? 1 : input->dimensions[input_axis];
            if (candidate != 1 && dimension != 1 && candidate != dimension) {
                return 0;
            }
            if (candidate != 1) {
                dimension = candidate;
            }
        }
        guards->domain.dimensions[axis] = dimension;
    }
    if ((guards->scalar_mask & ~(guards->int_scalar_mask | guards->numpy_int_scalar_mask)) != 0 &&
        guards->domain.typenum != NPY_FLOAT && guards->domain.typenum != NPY_DOUBLE) {
        return 0;
    }
    if (guards->double_scalar_mask != 0 && guards->domain.typenum != NPY_DOUBLE) {
        return 0;
    }
    if (guards->float_scalar_mask != 0 &&
        guards->domain.typenum != NPY_FLOAT && guards->domain.typenum != NPY_DOUBLE) {
        return 0;
    }
    if (guards->numpy_int_scalar_mask && guards->domain.typenum != NPY_DOUBLE &&
        guards->domain.typenum != NPY_LONG && guards->domain.typenum != NPY_LONGLONG) {
        return 0;
    }
    for (uint8_t i = 0; i < guards->input_count; i++) {
        if (guards->numpy_int_scalar_mask & (1u << i)) {
            int exp_type = (guards->numpy_longlong_scalar_mask & (1u << i)) ? NPY_LONGLONG : NPY_LONG;
            if (guards->domain.typenum != NPY_DOUBLE && guards->domain.typenum != exp_type) {
                return 0;
            }
        }
        if (guards->int_scalar_mask & (1u << i)) {
            const PyJitRegionValue *input = PyJit_RegionGetInput(region, i);
            PyObject *object = input == NULL ? NULL : PyJit_ValueGetObservedObject(input->value);
            if (object == NULL || !numpy_crossjit_safe_int_scalar(object, guards->domain.typenum)) {
                return 0;
            }
        }
    }
    return 1;
}

static int
numpy_crossjit_value_slot(const PyJitRegionView *region, uint8_t node_index,
                          const PyJitValueRef *value)
{
    uint8_t input_count = PyJit_RegionGetInputCount(region);
    for (uint8_t i = 0; i < input_count; i++) {
        const PyJitRegionValue *input = PyJit_RegionGetInput(region, i);
        if (input != NULL && input->value == value) {
            return i;
        }
    }
    for (uint8_t i = 0; i < node_index; i++) {
        const PyJitNodeRef *producer = PyJit_RegionGetNode(region, i);
        if (PyJit_NodeGetResult(producer, 0) == value) {
            return input_count + i;
        }
    }
    return -1;
}

static size_t
numpy_crossjit_dtype_width(int dtype)
{
    return (dtype == NPY_FLOAT || dtype == NPY_INT) ? 4 : 8;
}

static PyJitResult numpy_crossjit_record_exec(PyJitResult, uint64_t, uint64_t, uint64_t);
#include "jit_native_loops.h"

/* Pluggable Tier-B LLVM ORC JIT loader (zero link dependency on libLLVM). */
static int g_tierb_loaded = 0;
static CjTierBCompileFn g_tierb_compile = NULL;
static CjTierBCompile2DFn g_tierb_compile_2d = NULL;
static CjTierBCompileLoopFn g_tierb_compile_loop = NULL;
static CjTierBGetStatsFn g_tierb_get_stats = NULL;

static int
numpy_crossjit_tierb_ensure_loaded(void)
{
    if (g_tierb_loaded) {
        return g_tierb_compile != NULL;
    }
    g_tierb_loaded = 1;
    const char *env = Py_GETENV("NPY_CROSSJIT_TIERB");
    if (env != NULL && strcmp(env, "0") == 0) {
        return 0;
    }
#if defined(__APPLE__) || defined(__linux__)
    void *handle = NULL;
    const char *lib_env = Py_GETENV("NPY_CROSSJIT_TIERB_LIB");
    if (lib_env != NULL && lib_env[0] != '\0') {
        handle = dlopen(lib_env, RTLD_NOW | RTLD_LOCAL);
    }
    if (handle == NULL) {
        Dl_info dl_info;
        if (dladdr((void *)numpy_crossjit_tierb_ensure_loaded, &dl_info) &&
            dl_info.dli_fname != NULL) {
            const char *slash = strrchr(dl_info.dli_fname, '/');
            if (slash != NULL) {
                size_t dir_len = (size_t)(slash - dl_info.dli_fname);
                char path[1024];
#if defined(__APPLE__)
                const char *libname = "/libcrossjit_llvm.dylib";
#else
                const char *libname = "/libcrossjit_llvm.so";
#endif
                if (dir_len + strlen(libname) + 1 < sizeof(path)) {
                    memcpy(path, dl_info.dli_fname, dir_len);
                    strcpy(path + dir_len, libname);
                    handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
                }
            }
        }
    }
    if (handle != NULL) {
        g_tierb_compile = (CjTierBCompileFn)dlsym(handle, "cj_tierb_get_or_compile");
        g_tierb_compile_2d = (CjTierBCompile2DFn)dlsym(handle, "cj_tierb_get_or_compile_2d");
        g_tierb_compile_loop = (CjTierBCompileLoopFn)dlsym(handle, "cj_tierb_get_or_compile_loop");
        g_tierb_get_stats = (CjTierBGetStatsFn)dlsym(handle, "cj_tierb_get_stats");
    }
#endif
    return g_tierb_compile != NULL;
}

static int
cj_typenum_to_dtype_kind(int typenum, npy_intp *elem_bytes_out)
{
    if (typenum == NPY_DOUBLE) { *elem_bytes_out = (npy_intp)sizeof(double); return CJ_DTYPE_F64; }
    if (typenum == NPY_FLOAT)  { *elem_bytes_out = (npy_intp)sizeof(float);  return CJ_DTYPE_F32; }
    if (typenum == NPY_INT && sizeof(npy_int) == 4) {
        *elem_bytes_out = 4; return CJ_DTYPE_I32;
    }
    if ((typenum == NPY_LONG && sizeof(npy_long) == 8) ||
        (typenum == NPY_LONGLONG && sizeof(npy_longlong) == 8)) {
        *elem_bytes_out = 8; return CJ_DTYPE_I64;
    }
    return -1;
}

/* Tier-A explicit SIMD baseline adapters conforming to CjKernelFn. */
static int
numpy_tiera_simd_strided_kernel(const CjKernelExecCtx *ctx)
{
    int typenum = (int)(intptr_t)ctx->user_data;
    return numpy_crossjit_kernel_simd_strided_out(
        ctx->nodes, ctx->node_count, ctx->input_count,
        ctx->scalar_mask, ctx->output_slot, typenum,
        ctx->inputs, (const npy_intp (*)[NPY_MAXDIMS])ctx->input_strides,
        ctx->ndim, (const npy_intp *)ctx->dimensions,
        (char *)ctx->out, (const npy_intp *)ctx->out_strides,
        (npy_intp)ctx->size);
}

static int
numpy_tiera_simd_contig_kernel(const CjKernelExecCtx *ctx)
{
    int typenum = (int)(intptr_t)ctx->user_data;
    return numpy_crossjit_kernel_simd(
        ctx->nodes, ctx->node_count, ctx->input_count,
        ctx->scalar_mask, ctx->output_slot, typenum,
        ctx->inputs, (const npy_intp (*)[NPY_MAXDIMS])ctx->input_strides,
        ctx->ndim, (const npy_intp *)ctx->dimensions,
        ctx->out, (npy_intp)ctx->size);
}

static int
numpy_crossjit_dispatch_kernel(
    struct PyJitExecPlan *plan, int typenum,
    const void *const *inputs,
    const npy_intp input_strides[][NPY_MAXDIMS], uint8_t ndim,
    const npy_intp *dimensions, char *out,
    const npy_intp *out_strides, npy_intp size,
    int out_is_contig_fast)
{
    npy_intp elem_bytes = 0;
    int dtype_kind = cj_typenum_to_dtype_kind(typenum, &elem_bytes);
    const struct PyJitGuardPlan *guards = plan->guards;
    CjKernelFn baseline_fn = out_is_contig_fast ?
        numpy_tiera_simd_contig_kernel : numpy_tiera_simd_strided_kernel;
    CjKernelExecCtx ctx = {
        .nodes = plan->nodes,
        .node_count = plan->node_count,
        .input_count = guards->input_count,
        .scalar_mask = guards->scalar_mask,
        .output_slot = plan->output_slot,
        .dtype_kind = dtype_kind >= 0 ? (uint8_t)dtype_kind : 0,
        .elem_bytes = (intptr_t)elem_bytes,
        .inputs = inputs,
        .input_strides = (const intptr_t *)&input_strides[0][0],
        .stride_row_len = NPY_MAXDIMS,
        .ndim = ndim,
        .dimensions = (const intptr_t *)dimensions,
        .out = out,
        .out_strides = (const intptr_t *)out_strides,
        .size = (intptr_t)size,
        .backend_fn = NULL,
        .user_data = (void *)(intptr_t)typenum,
    };
    if (dtype_kind < 0) {
        return baseline_fn(&ctx);
    }
    return cj_dispatch_execute(
        &plan->dispatch, &ctx, baseline_fn,
        numpy_crossjit_tierb_ensure_loaded,
        g_tierb_compile, g_tierb_compile_2d,
        &crossjit_stats.v4_tierb_exec_hit);
}

#include "jit_native_stages.h"

static int
numpy_crossjit_compute_runtime_domain(
    const struct PyJitGuardPlan *plan, PyObject *const *inputs,
    npy_intp *dims_out, npy_intp *size_out)
{
    uint8_t domain_ndim = plan->domain.ndim;
    for (uint8_t ax = 0; ax < domain_ndim; ax++) {
        dims_out[ax] = 1;
    }
    for (uint8_t i = 0; i < plan->input_count; i++) {
        if ((plan->scalar_mask & (1u << i)) || (plan->constant_mask & (1u << i))) {
            continue;
        }
        PyArrayObject *arr = (PyArrayObject *)inputs[i];
        int arr_ndim = PyArray_NDIM(arr);
        int leading = (int)domain_ndim - arr_ndim;
        if (leading < 0) {
            return 0;
        }
        const npy_intp *arr_dims = PyArray_DIMS(arr);
        for (int a = 0; a < arr_ndim; a++) {
            npy_intp d = arr_dims[a];
            npy_intp cur = dims_out[leading + a];
            if (d != 1) {
                if (cur == 1) {
                    dims_out[leading + a] = d;
                }
                else if (cur != d) {
                    return 0;
                }
            }
        }
    }
    if (size_out != NULL) {
        npy_intp total = 1;
        for (uint8_t ax = 0; ax < domain_ndim; ax++) {
            if (dims_out[ax] == 0) {
                total = 0;
                break;
            }
            if (total > NPY_MAX_INTP / dims_out[ax]) {
                return 0;
            }
            total *= dims_out[ax];
        }
        *size_out = total;
    }
    return 1;
}

static PyJitPrepareDecision
numpy_crossjit_build_exec(const PyJitRegionView *region,
                          struct PyJitExecPlan *plan)
{
    struct PyJitGuardPlan *guards = plan->guards;
    for (uint8_t i = 0; i < PyJit_RegionGetNodeCount(region); i++) {
        uint64_t semantic = PyJit_NodeGetSemanticId(PyJit_RegionGetNode(region, i));
        uint64_t base_sem = semantic & ~NUMPY_CROSSJIT_INPLACE_FLAG;
        /* P3.1 + Opt 2: sqrt, abs, and constant-power (2/0.5) fuse into elementwise DAGs. */
        if (base_sem == NUMPY_CROSSJIT_MATMUL + 1 ||
            base_sem == NUMPY_CROSSJIT_ADD_OUTER + 1 ||
            base_sem == NUMPY_CROSSJIT_ADD_REDUCE + 1 ||
            base_sem == NUMPY_CROSSJIT_MAXIMUM_REDUCE + 1 ||
            base_sem == NUMPY_CROSSJIT_EXP + 1 ||
            base_sem == NUMPY_CROSSJIT_TANH + 1 ||
            base_sem == NUMPY_CROSSJIT_DOT + 1 ||
            (base_sem >= NUMPY_CROSSJIT_SUM + 1 && base_sem != NUMPY_CROSSJIT_ABS + 1)) {
            return numpy_crossjit_build_stages(region, plan);
        }
    }
    if (!numpy_crossjit_build_guards(region, guards)) {
        return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
    }
    plan->node_count = PyJit_RegionGetNodeCount(region);
    if (plan->node_count == 0 || plan->node_count > NUMPY_CROSSJIT_MAX_NODES) {
        return PYJIT_PREPARE_UNSUPPORTED_NODE;
    }
    uint64_t elements = numpy_crossjit_domain_elements(&guards->domain);
    uint64_t eliminated = (uint64_t)(plan->node_count - 1);
    uint64_t work_factor = eliminated ? eliminated : 1;
    uint64_t work = elements > UINT64_MAX / work_factor ? UINT64_MAX : elements * work_factor;
    if (work < numpy_crossjit_min_work()) {
        return PYJIT_PREPARE_UNPROFITABLE;
    }
    int typenum = guards->domain.typenum;
    for (uint8_t i = 0; i < plan->node_count; i++) {
        const PyJitNodeRef *node = PyJit_RegionGetNode(region, i);
        NumpyCrossJitKernelNode *lowered = &plan->nodes[i];
        if (node == NULL) {
            return PYJIT_PREPARE_UNSUPPORTED_NODE;
        }
        uint64_t sem = PyJit_NodeGetSemanticId(node);
        int is_inplace = (sem & NUMPY_CROSSJIT_INPLACE_FLAG) != 0;
        uint64_t base_sem = sem & ~NUMPY_CROSSJIT_INPLACE_FLAG;
        /* Opt 1: allow in-place elementwise op at the root (final) node only. */
        if (is_inplace && i + 1 != plan->node_count) {
            return PYJIT_PREPARE_UNSUPPORTED_NODE;
        }
        int left = numpy_crossjit_value_slot(region, i, PyJit_NodeGetOperand(node, 0));
        const PyJitValueRef *right_value = PyJit_NodeGetOperand(node, 1);
        int right = right_value == NULL ? left :
            numpy_crossjit_value_slot(region, i, right_value);
        if (left < 0 || right < 0 ||
            left >= NUMPY_CROSSJIT_MAX_SLOTS || right >= NUMPY_CROSSJIT_MAX_SLOTS) {
            return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
        }
        /* Opt 2: specialize x ** 2 -> CJ_OP_SQUARE and x ** 0.5 -> CJ_OP_SQRT. */
        if (!is_inplace && base_sem == NUMPY_CROSSJIT_POWER + 1) {
            if (right >= guards->input_count || !(guards->scalar_mask & (1u << right))) {
                return PYJIT_PREPARE_UNSUPPORTED_NODE;
            }
            PyObject *robj = PyJit_ValueGetObservedObject(right_value);
            double pval = 0.0;
            if (robj != NULL && PyFloat_CheckExact(robj)) pval = PyFloat_AS_DOUBLE(robj);
            else if (robj != NULL && PyLong_CheckExact(robj)) {
                pval = PyLong_AsDouble(robj);
                if (pval == -1.0 && PyErr_Occurred()) { PyErr_Clear(); return PYJIT_PREPARE_UNSUPPORTED_NODE; }
            }
            else {
                return PYJIT_PREPARE_UNSUPPORTED_NODE;
            }
            if (pval == 2.0) {
                lowered->op = NUMPY_CROSSJIT_KERNEL_SQUARE;
                guards->const_scalar_mask |= (1u << right);
                guards->const_scalar_val[right] = 2.0;
                right = left;
            }
            else if (pval == 0.5 && (typenum == NPY_FLOAT || typenum == NPY_DOUBLE)) {
                lowered->op = NUMPY_CROSSJIT_KERNEL_SQRT;
                guards->const_scalar_mask |= (1u << right);
                guards->const_scalar_val[right] = 0.5;
                right = left;
            }
            else {
                return PYJIT_PREPARE_UNSUPPORTED_NODE;
            }
        }
        else if (!numpy_crossjit_kernel_op(base_sem, typenum, &lowered->op)) {
            return PYJIT_PREPARE_UNSUPPORTED_NODE;
        }
        if (is_inplace) {
            if (left >= guards->input_count || (guards->scalar_mask & (1u << left)) ||
                (typenum != NPY_DOUBLE && typenum != NPY_FLOAT)) {
                return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
            }
            plan->inplace_root = 1;
            plan->inplace_dst_slot = (uint8_t)left;
        }
        lowered->left = (uint8_t)left;
        lowered->right = (uint8_t)right;
        lowered->output = guards->input_count + i;
        if (lowered->op <= NUMPY_CROSSJIT_KERNEL_SQRT) {
            guards->builtin_ufunc_mask |= (uint16_t)(1u << lowered->op);
        }
    }
    plan->output_slot = guards->input_count + plan->node_count - 1;

    PyJitRegionContext rctx = { .struct_size = sizeof(PyJitRegionContext) };
    int has_rctx = (PyJit_RegionGetContext(region, &rctx) == 0);
    int min_nodes = (has_rctx && (rctx.store_subscr_follows || (plan->inplace_root && rctx.in_counted_loop))) ? 1 : 2;
    if (plan->node_count < min_nodes) {
        return PYJIT_PREPARE_UNPROFITABLE;
    }
    guards->shape_polymorphic = 1;
    crossjit_stats.v4_simd_plans_built++;
    return PYJIT_PREPARE_ACCEPT;
}

static void
numpy_crossjit_destroy_contract(void *opaque)
{
    if (opaque == NULL) {
        return;
    }
    NumpyCrossJitContract *contract = (NumpyCrossJitContract *)opaque;
    guard_plan_decref(contract->execution.guards);
    PyMem_Free(contract->execution.stages);
    PyMem_Free(contract);
}

static PyJitResult
numpy_crossjit_prepare_region(const PyJitRegionView *region,
                              PyJitPrepareResult *result)
{
    uint64_t started = numpy_crossjit_clock_ns();
    crossjit_stats.regions_prepare_called++;
    if (result == NULL || result->struct_size != sizeof(*result)) {
        crossjit_stats.regions_rejected_other++;
        PyErr_SetString(PyExc_ValueError, "invalid NumPy CrossJIT prepare result");
        numpy_crossjit_record_elapsed(&crossjit_stats.prepare_time_ns, started);
        return PYJIT_RESULT_ERROR;
    }
    NumpyCrossJitContract *contract = PyMem_Calloc(1, sizeof(*contract));
    struct PyJitGuardPlan *guards = PyMem_Calloc(1, sizeof(*guards));
    if (contract == NULL || guards == NULL) {
        PyMem_Free(contract);
        PyMem_Free(guards);
        crossjit_stats.regions_rejected_other++;
        PyErr_NoMemory();
        numpy_crossjit_record_elapsed(&crossjit_stats.prepare_time_ns, started);
        return PYJIT_RESULT_ERROR;
    }
    guards->refcnt = 1;
    contract->execution.guards = guards;

    PyJitPrepareDecision decision = numpy_crossjit_build_exec(region, &contract->execution);
    if (PyErr_Occurred()) {
        numpy_crossjit_destroy_contract(contract);
        return PYJIT_RESULT_ERROR;
    }
    result->decision = decision;
    if (decision != PYJIT_PREPARE_ACCEPT) {
        if (decision == PYJIT_PREPARE_UNPROFITABLE) crossjit_stats.regions_rejected_unprofitable++;
        else if (decision == PYJIT_PREPARE_UNSUPPORTED_NODE) crossjit_stats.regions_rejected_unsupported_node++;
        else if (decision == PYJIT_PREPARE_UNSUPPORTED_CONTRACT) crossjit_stats.regions_rejected_unsupported_contract++;
        else crossjit_stats.regions_rejected_other++;
        numpy_crossjit_destroy_contract(contract);
        numpy_crossjit_record_elapsed(&crossjit_stats.prepare_time_ns, started);
        return PYJIT_RESULT_HIT;
    }
    crossjit_stats.regions_provider_accepted++;

    uint8_t input_count = PyJit_RegionGetInputCount(region);
    for (uint8_t i = 0; i < input_count; i++) {
        const PyJitRegionValue *input = PyJit_RegionGetInput(region, i);
        contract->dependencies[i][0] = input->value;
        contract->scalar_keys[i] = (guards->scalar_mask & (1u << i)) ?
            ((guards->double_scalar_mask & (1u << i)) ? 3 :
             (guards->int_scalar_mask & (1u << i)) ? 2 : 1) : 0;
        if (contract->scalar_keys[i] != 0) {
            contract->assumptions[i] = (PyJitAssumption){
                .kind = NUMPY_CROSSJIT_ASSUME_SCALAR,
                .dependencies = contract->dependencies[i],
                .dependency_count = 1,
                .canonical_key = &contract->scalar_keys[i],
                .canonical_key_size = sizeof(contract->scalar_keys[i]),
                .invalidation_mask = PYJIT_INV_OBJECT_IDENTITY,
            };
        }
        else {
            contract->assumptions[i] = (PyJitAssumption){
                .kind = NUMPY_CROSSJIT_ASSUME_ARRAY,
                .dependencies = contract->dependencies[i],
                .dependency_count = 1,
                .semantic_property_mask =
                    PYJIT_SEMANTIC_PROPERTY_MATERIALIZATION |
                    PYJIT_SEMANTIC_PROPERTY_REPLAYABILITY |
                    PYJIT_SEMANTIC_PROPERTY_MAY_CALL_HOST |
                    PYJIT_SEMANTIC_PROPERTY_EXACT_RESULT_TYPE,
                .canonical_key = &guards->inputs[i],
                .canonical_key_size = sizeof(guards->inputs[i]),
                .invalidation_mask =
                    PYJIT_INV_OBJECT_IDENTITY |
                    PYJIT_INV_ARG_METADATA |
                    PYJIT_INV_GLOBAL_STATE,
            };
        }
    }
    result->contract = contract;
    result->contract_size = sizeof(*contract);
    result->assumptions = contract->assumptions;
    result->assumption_count = input_count;
    numpy_crossjit_record_elapsed(&crossjit_stats.prepare_time_ns, started);
    return PYJIT_RESULT_HIT;
}

/* Zero-copy guard lowering: shares the refcounted PyJitGuardPlan (S4). */
static PyJitResult
numpy_crossjit_lower_guards(
    const PyJitSpecializationView *specialization,
    PyJitGuardPlan **result)
{
    uint64_t started = numpy_crossjit_clock_ns();
    *result = NULL;
    if (specialization == NULL ||
        specialization->contract_size != sizeof(NumpyCrossJitContract) ||
        specialization->assumption_count == 0) {
        numpy_crossjit_record_elapsed(&crossjit_stats.guard_lower_time_ns, started);
        return PYJIT_RESULT_MISS;
    }
    const NumpyCrossJitContract *contract =
        (const NumpyCrossJitContract *)specialization->contract;
    struct PyJitGuardPlan *guards = contract->execution.guards;
    guard_plan_incref(guards);
    crossjit_stats.guard_plans_lowered++;
    *result = guards;
    numpy_crossjit_record_elapsed(&crossjit_stats.guard_lower_time_ns, started);
    return PYJIT_RESULT_HIT;
}

/* Lightweight execution lowering: shares PyJitGuardPlan by pointer (S4). */
static PyJitResult
numpy_crossjit_lower_region(
    const PyJitSpecializationView *specialization,
    PyJitExecPlan **result)
{
    uint64_t started = numpy_crossjit_clock_ns();
    *result = NULL;
    if (specialization == NULL ||
        specialization->contract_size != sizeof(NumpyCrossJitContract)) {
        numpy_crossjit_record_elapsed(&crossjit_stats.execution_lower_time_ns, started);
        return PYJIT_RESULT_MISS;
    }
    const NumpyCrossJitContract *contract =
        (const NumpyCrossJitContract *)specialization->contract;
    struct PyJitExecPlan *plan = PyMem_Malloc(sizeof(*plan));
    if (plan == NULL) {
        PyErr_NoMemory();
        numpy_crossjit_record_elapsed(&crossjit_stats.execution_lower_time_ns, started);
        return PYJIT_RESULT_ERROR;
    }
    *plan = contract->execution;
    plan->stages = NULL;
    if (plan->stage_count > 0 && contract->execution.stages != NULL) {
        size_t bytes = (size_t)plan->stage_count * sizeof(NumpyCrossJitStage);
        plan->stages = PyMem_Malloc(bytes);
        if (plan->stages == NULL) {
            PyMem_Free(plan);
            PyErr_NoMemory();
            numpy_crossjit_record_elapsed(&crossjit_stats.execution_lower_time_ns, started);
            return PYJIT_RESULT_ERROR;
        }
        memcpy(plan->stages, contract->execution.stages, bytes);
    }
    guard_plan_incref(plan->guards);
    crossjit_stats.execution_plans_lowered++;
    *result = plan;
    numpy_crossjit_record_elapsed(&crossjit_stats.execution_lower_time_ns, started);
    return PYJIT_RESULT_HIT;
}

static PyJitResult
numpy_crossjit_record_guard(PyJitResult status, uint64_t started)
{
    if (status == PYJIT_RESULT_HIT) crossjit_stats.guard_hit++;
    else if (status == PYJIT_RESULT_MISS) crossjit_stats.guard_miss++;
    else crossjit_stats.guard_error++;
    numpy_crossjit_record_elapsed(&crossjit_stats.guard_time_ns, started);
    return status;
}

static PyJitResult
numpy_crossjit_run_guards_ex(PyJitGuardPlan *opaque, PyObject *const *inputs,
                             Py_ssize_t input_count,
                             npy_intp *runtime_dims_out,
                             npy_intp *runtime_size_out)
{
    uint64_t started = numpy_crossjit_clock_ns();
    struct PyJitGuardPlan *plan = (struct PyJitGuardPlan *)opaque;
    if (plan == NULL || input_count != plan->input_count) {
        return numpy_crossjit_record_guard(PYJIT_RESULT_MISS, started);
    }
    for (uint8_t i = 0; i < plan->input_count; i++) {
        if (plan->constant_mask & (1u << i)) {
            NumpyCrossJitArrayFact current = {0};
            int kind = numpy_crossjit_constant_fact(inputs[i], &current);
            const NumpyCrossJitArrayFact *expected = &plan->inputs[i];
            if (!kind || kind != plan->constant_kinds[i] ||
                current.ndim != expected->ndim ||
                memcmp(current.dimensions, expected->dimensions,
                       (size_t)current.ndim * sizeof(npy_intp)) != 0) {
                return numpy_crossjit_record_guard(PYJIT_RESULT_MISS, started);
            }
            continue;
        }
        if (plan->scalar_mask & (1u << i)) {
            if (plan->numpy_int_scalar_mask & (1u << i)) {
                int want = (plan->numpy_longlong_scalar_mask & (1u << i)) ? 2 : 1;
                if (numpy_crossjit_int64_class(inputs[i]) != want) {
                    return numpy_crossjit_record_guard(PYJIT_RESULT_MISS, started);
                }
            }
            else if (plan->int_scalar_mask & (1u << i)) {
                if (!numpy_crossjit_safe_int_scalar(inputs[i], plan->domain.typenum)) {
                    return numpy_crossjit_record_guard(PYJIT_RESULT_MISS, started);
                }
            }
            else if (plan->double_scalar_mask & (1u << i)) {
                if (Py_TYPE(inputs[i]) != &PyDoubleArrType_Type) {
                    return numpy_crossjit_record_guard(PYJIT_RESULT_MISS, started);
                }
            }
            else if (plan->float_scalar_mask & (1u << i)) {
                if (Py_TYPE(inputs[i]) != &PyFloatArrType_Type) {
                    return numpy_crossjit_record_guard(PYJIT_RESULT_MISS, started);
                }
            }
            else if (!PyFloat_CheckExact(inputs[i])) {
                return numpy_crossjit_record_guard(PYJIT_RESULT_MISS, started);
            }
            if (plan->const_scalar_mask & (1u << i)) {
                double cv;
                if (plan->int_scalar_mask & (1u << i)) {
                    cv = PyLong_AsDouble(inputs[i]);
                    if (cv == -1.0 && PyErr_Occurred()) {
                        PyErr_Clear();
                        return numpy_crossjit_record_guard(PYJIT_RESULT_MISS, started);
                    }
                }
                else {
                    cv = PyFloat_AS_DOUBLE(inputs[i]);
                }
                if (cv != plan->const_scalar_val[i]) {
                    return numpy_crossjit_record_guard(PYJIT_RESULT_MISS, started);
                }
            }
            continue;
        }
        if (!PyArray_CheckExact(inputs[i])) {
            return numpy_crossjit_record_guard(PYJIT_RESULT_MISS, started);
        }
        PyArrayObject *array = (PyArrayObject *)inputs[i];
        const NumpyCrossJitArrayFact *expected = &plan->inputs[i];
        int ndim = PyArray_NDIM(array);
        if (plan->shape_polymorphic) {
            if (PyArray_TYPE(array) != expected->typenum ||
                ndim != expected->ndim ||
                PyArray_ISNOTSWAPPED(array) != expected->native_byteorder ||
                PyArray_ISALIGNED(array) != expected->aligned ||
                !numpy_crossjit_safe_array_owner(array)) {
                return numpy_crossjit_record_guard(PYJIT_RESULT_MISS, started);
            }
            continue;
        }
        if (PyArray_TYPE(array) != expected->typenum || ndim != expected->ndim ||
            PyArray_IS_C_CONTIGUOUS(array) != expected->c_contiguous ||
            PyArray_ISNOTSWAPPED(array) != expected->native_byteorder ||
            PyArray_ISALIGNED(array) != expected->aligned ||
            memcmp(PyArray_DIMS(array), expected->dimensions, (size_t)ndim * sizeof(npy_intp)) != 0 ||
            !numpy_crossjit_safe_array_owner(array) ||
            memcmp(PyArray_STRIDES(array), expected->strides, (size_t)ndim * sizeof(npy_intp)) != 0) {
            return numpy_crossjit_record_guard(PYJIT_RESULT_MISS, started);
        }
    }
    if (plan->shape_polymorphic && !plan->staged) {
        npy_intp local_dims[NPY_MAXDIMS];
        npy_intp *dims_dst = runtime_dims_out != NULL ? runtime_dims_out : local_dims;
        if (!numpy_crossjit_compute_runtime_domain(plan, inputs, dims_dst, runtime_size_out)) {
            return numpy_crossjit_record_guard(PYJIT_RESULT_MISS, started);
        }
    }
    PyObject *allocation_handler = PyDataMem_GetHandler();
    if (!allocation_handler) {
        return numpy_crossjit_record_guard(PYJIT_RESULT_ERROR, started);
    }
    int default_allocation = allocation_handler == PyDataMem_DefaultHandler;
    Py_DECREF(allocation_handler);
    if (!default_allocation) {
        return numpy_crossjit_record_guard(PYJIT_RESULT_MISS, started);
    }
    /* P1.1: O(1) per-dtype ufunc pointer check instead of full table memcmp. */
    uint16_t ufunc_mask = plan->builtin_ufunc_mask;
    int domain_typenum = plan->domain.typenum;
    while (ufunc_mask != 0) {
        int loop = __builtin_ctz(ufunc_mask);
        ufunc_mask &= (uint16_t)(ufunc_mask - 1);
        if (!numpy_crossjit_builtin_dtype_unchanged(loop, domain_typenum)) {
            return numpy_crossjit_record_guard(PYJIT_RESULT_MISS, started);
        }
    }
    for (uint8_t alias = 0; alias < 4; alias++) {
        if ((plan->alias_mask & (1u << alias)) &&
            !numpy_crossjit_alias_valid(alias)) {
            return numpy_crossjit_record_guard(PYJIT_RESULT_MISS, started);
        }
    }
    if (plan->shape_polymorphic) {
        crossjit_stats.v4_shape_poly_guard_hit++;
    }
    return numpy_crossjit_record_guard(PYJIT_RESULT_HIT, started);
}

static PyJitResult
numpy_crossjit_run_guards(PyJitGuardPlan *opaque, PyObject *const *inputs,
                          Py_ssize_t input_count)
{
    return numpy_crossjit_run_guards_ex(opaque, inputs, input_count, NULL, NULL);
}

static PyJitResult
numpy_crossjit_record_exec(PyJitResult status, uint64_t started,
                           uint64_t allocation_ns, uint64_t kernel_ns)
{
    if (status == PYJIT_RESULT_HIT) crossjit_stats.exec_hit++;
    else if (status == PYJIT_RESULT_MISS) crossjit_stats.exec_miss++;
    else crossjit_stats.exec_error++;
    crossjit_stats.allocation_time_ns += allocation_ns;
    crossjit_stats.kernel_time_ns += kernel_ns;
    numpy_crossjit_record_elapsed(&crossjit_stats.region_time_ns, started);
    return status;
}

static void
numpy_crossjit_copy_contiguous_to_strided(
    char *dst_ptr, int dst_ndim, const npy_intp *dst_dims,
    const npy_intp *dst_strides, const char *src_ptr,
    npy_intp itemsize, npy_intp total_size)
{
    if (total_size <= 0) {
        return;
    }
    if (dst_ndim <= 1) {
        npy_intp st = dst_ndim == 1 ? dst_strides[0] : itemsize;
        if (st == itemsize) {
            memcpy(dst_ptr, src_ptr, (size_t)total_size * (size_t)itemsize);
        }
        else {
            for (npy_intp k = 0; k < total_size; k++) {
                memcpy(dst_ptr + k * st, src_ptr + k * itemsize, (size_t)itemsize);
            }
        }
        return;
    }
    int inner = dst_ndim - 1;
    npy_intp inner_len = dst_dims[inner];
    npy_intp inner_st = dst_strides[inner];
    npy_intp coords[NPY_MAXDIMS] = {0};
    const char *sp = src_ptr;
    for (;;) {
        char *dp = dst_ptr;
        for (int d = 0; d < inner; d++) {
            dp += coords[d] * dst_strides[d];
        }
        if (inner_st == itemsize) {
            memcpy(dp, sp, (size_t)inner_len * (size_t)itemsize);
        }
        else {
            for (npy_intp k = 0; k < inner_len; k++) {
                memcpy(dp + k * inner_st, sp + k * itemsize, (size_t)itemsize);
            }
        }
        sp += inner_len * itemsize;
        int axis = inner - 1;
        while (axis >= 0) {
            coords[axis]++;
            if (coords[axis] < dst_dims[axis]) {
                break;
            }
            coords[axis] = 0;
            axis--;
        }
        if (axis < 0) {
            break;
        }
    }
}

static int
numpy_crossjit_store_alias_check(
    const char *dst_ptr, int dst_ndim, const npy_intp *dst_dims,
    const npy_intp *dst_strides, npy_intp itemsize, PyArrayObject *src);

static PyJitResult
numpy_crossjit_execute_validated_ex(PyJitExecPlan *opaque, PyObject *const *inputs,
                                    Py_ssize_t input_count,
                                    const npy_intp *precomputed_dims,
                                    PyObject **result)
{
    (void)input_count;
    uint64_t started = numpy_crossjit_clock_ns();
    uint64_t allocation_ns = 0;
    uint64_t kernel_ns = 0;
    crossjit_stats.regions_executed++;
    struct PyJitExecPlan *plan = (struct PyJitExecPlan *)opaque;
    const struct PyJitGuardPlan *guards = plan->guards;
    *result = NULL;
    if (g_test_exec_error) {
        PyErr_SetString(PyExc_RuntimeError, "injected NumPy CrossJIT execution error");
        return numpy_crossjit_record_exec(PYJIT_RESULT_ERROR, started, allocation_ns, kernel_ns);
    }
    if (plan->stage_count) {
        return numpy_crossjit_execute_stages(plan, inputs, result, started);
    }
    const NumpyCrossJitArrayFact *fact = &guards->domain;
    npy_intp runtime_dims[NPY_MAXDIMS];
    const npy_intp *exec_dims = fact->dimensions;
    if (guards->shape_polymorphic) {
        if (precomputed_dims != NULL) {
            exec_dims = precomputed_dims;
        }
        else {
            if (!numpy_crossjit_compute_runtime_domain(guards, inputs, runtime_dims, NULL)) {
                return numpy_crossjit_record_exec(PYJIT_RESULT_MISS, started, allocation_ns, kernel_ns);
            }
            exec_dims = runtime_dims;
        }
    }

    /* Opt 1: Zero-allocation in-place root execution (e.g. y += a * b). */
    if (plan->inplace_root) {
        if (plan->inplace_dst_slot >= guards->input_count ||
            (guards->scalar_mask & (1u << plan->inplace_dst_slot))) {
            return numpy_crossjit_record_exec(PYJIT_RESULT_MISS, started, 0, 0);
        }
        PyArrayObject *dst_arr = (PyArrayObject *)inputs[plan->inplace_dst_slot];
        if (!PyArray_ISWRITEABLE(dst_arr) ||
            PyArray_NDIM(dst_arr) != fact->ndim ||
            memcmp(PyArray_DIMS(dst_arr), exec_dims,
                   (size_t)fact->ndim * sizeof(npy_intp)) != 0) {
            return numpy_crossjit_record_exec(PYJIT_RESULT_MISS, started, 0, 0);
        }
        int floating = (fact->typenum == NPY_FLOAT || fact->typenum == NPY_DOUBLE);
        int errmask = 0;
        if (floating) {
            if (_get_bufsize_errmask(NULL, &errmask) < 0) {
                PyErr_Clear();
                return numpy_crossjit_record_exec(PYJIT_RESULT_MISS, started, 0, 0);
            }
            if ((errmask & ~0x249) != 0) {
                return numpy_crossjit_record_exec(PYJIT_RESULT_MISS, started, 0, 0);
            }
        }
        npy_intp total_size = PyArray_SIZE(dst_arr);
        if (total_size == 0) {
            *result = Py_NewRef((PyObject *)dst_arr);
            return numpy_crossjit_record_exec(PYJIT_RESULT_HIT, started, 0, 0);
        }
        npy_intp itemsize = PyArray_ITEMSIZE(dst_arr);
        const char *dst_bytes = PyArray_BYTES(dst_arr);
        const npy_intp *dst_strides = PyArray_STRIDES(dst_arr);
        const void *data[NUMPY_CROSSJIT_MAX_INPUTS];
        npy_intp input_strides[NUMPY_CROSSJIT_MAX_INPUTS][NPY_MAXDIMS] = {{0}};
        double scalar_double[NUMPY_CROSSJIT_MAX_INPUTS];
        float scalar_float[NUMPY_CROSSJIT_MAX_INPUTS];
        npy_int64 scalar_int[NUMPY_CROSSJIT_MAX_INPUTS];
        npy_int32 scalar_int32[NUMPY_CROSSJIT_MAX_INPUTS];
        int linear_domain = (PyArray_IS_C_CONTIGUOUS(dst_arr) || fact->ndim == 1) ? 1 : 0;
        int alias_overlap = 0;
        for (uint8_t i = 0; i < guards->input_count; i++) {
            if (guards->scalar_mask & (1u << i)) {
                if (!floating) {
                    npy_int64 value = (guards->numpy_int_scalar_mask & (1u << i)) ?
                        numpy_crossjit_int64_value(inputs[i]) : PyLong_AsLongLong(inputs[i]);
                    if (PyErr_Occurred()) {
                        PyErr_Clear();
                        return numpy_crossjit_record_exec(PYJIT_RESULT_MISS, started, 0, 0);
                    }
                    if (fact->typenum == NPY_INT) {
                        scalar_int32[i] = (npy_int32)value;
                        data[i] = &scalar_int32[i];
                    }
                    else {
                        scalar_int[i] = value;
                        data[i] = &scalar_int[i];
                    }
                    continue;
                }
                double value = (guards->numpy_int_scalar_mask & (1u << i)) ?
                    (double)numpy_crossjit_int64_value(inputs[i]) :
                    (guards->int_scalar_mask & (1u << i)) ?
                    PyLong_AsDouble(inputs[i]) :
                    ((guards->float_scalar_mask & (1u << i)) ?
                     (double)PyArrayScalar_VAL(inputs[i], Float) :
                     PyFloat_AS_DOUBLE(inputs[i]));
                if (value == -1.0 && PyErr_Occurred()) {
                    PyErr_Clear();
                    return numpy_crossjit_record_exec(PYJIT_RESULT_MISS, started, 0, 0);
                }
                if (fact->typenum == NPY_FLOAT) {
                    scalar_float[i] = (float)value;
                    data[i] = &scalar_float[i];
                }
                else {
                    scalar_double[i] = value;
                    data[i] = &scalar_double[i];
                }
            }
            else {
                PyArrayObject *array = (PyArrayObject *)inputs[i];
                if (i != plan->inplace_dst_slot &&
                    !numpy_crossjit_store_alias_check(
                        dst_bytes, fact->ndim, exec_dims, dst_strides, itemsize, array)) {
                    alias_overlap = 1;
                }
                data[i] = PyArray_DATA(array);
                int same_domain = PyArray_NDIM(array) == fact->ndim &&
                    memcmp(PyArray_DIMS(array), exec_dims,
                           (size_t)fact->ndim * sizeof(npy_intp)) == 0;
                if (!same_domain || (!PyArray_IS_C_CONTIGUOUS(array) && fact->ndim != 1)) {
                    linear_domain = 0;
                }
                int leading = (int)fact->ndim - PyArray_NDIM(array);
                for (uint8_t axis = 0; axis < fact->ndim; axis++) {
                    int input_axis = (int)axis - leading;
                    if (input_axis < 0 || PyArray_DIM(array, input_axis) == 1) {
                        input_strides[i][axis] = 0;
                    }
                    else {
                        input_strides[i][axis] = PyArray_STRIDE(array, input_axis);
                    }
                }
            }
        }
        uint8_t eff_ndim = fact->ndim;
        const npy_intp *eff_dims = exec_dims;
        const npy_intp *eff_out_strides = dst_strides;
        npy_intp linear_out_stride = itemsize;
        if (linear_domain && fact->ndim > 1) {
            for (uint8_t i = 0; i < guards->input_count; i++) {
                if (guards->scalar_mask & (1u << i)) {
                    input_strides[i][0] = 0;
                }
                else {
                    PyArrayObject *array = (PyArrayObject *)inputs[i];
                    input_strides[i][0] = PyArray_IS_C_CONTIGUOUS(array) ?
                        PyArray_ITEMSIZE(array) : PyArray_STRIDE(array, 0);
                }
            }
            eff_ndim = 1;
            eff_dims = &total_size;
            eff_out_strides = &linear_out_stride;
        }
        char stack_scratch[4096];
        char *heap_scratch = NULL;
        char *write_ptr = PyArray_BYTES(dst_arr);
        npy_intp scratch_strides[NPY_MAXDIMS];
        if (alias_overlap && total_size > 0) {
            size_t total_bytes = (size_t)total_size * (size_t)itemsize;
            if (total_bytes <= sizeof(stack_scratch)) {
                write_ptr = stack_scratch;
            }
            else {
                heap_scratch = (char *)PyMem_Malloc(total_bytes);
                if (heap_scratch == NULL) {
                    return numpy_crossjit_record_exec(PYJIT_RESULT_MISS, started, 0, 0);
                }
                write_ptr = heap_scratch;
            }
            npy_intp st = itemsize;
            for (int d = (int)eff_ndim - 1; d >= 0; d--) {
                scratch_strides[d] = st;
                st *= eff_dims[d];
            }
            eff_out_strides = scratch_strides;
        }
        char fp_barrier;
        if (floating) {
            npy_clear_floatstatus_barrier(&fp_barrier);
        }
        uint64_t kernel_started = numpy_crossjit_clock_ns();
        int ok = numpy_crossjit_dispatch_kernel(
            plan, fact->typenum, data, input_strides,
            eff_ndim, eff_dims, write_ptr,
            eff_out_strides, total_size, 0);
        if (kernel_started != 0) {
            uint64_t kernel_ended = numpy_crossjit_clock_ns();
            if (kernel_ended >= kernel_started) {
                kernel_ns = kernel_ended - kernel_started;
            }
        }
        if (!ok) {
            PyMem_Free(heap_scratch);
            return numpy_crossjit_record_exec(PYJIT_RESULT_MISS, started, 0, kernel_ns);
        }
        int fpe = floating ? npy_get_floatstatus_barrier(&fp_barrier) : 0;
        if (alias_overlap && total_size > 0) {
            if (PyArray_IS_C_CONTIGUOUS(dst_arr)) {
                memcpy(PyArray_BYTES(dst_arr), write_ptr,
                       (size_t)total_size * (size_t)itemsize);
            }
            else {
                numpy_crossjit_copy_contiguous_to_strided(
                    PyArray_BYTES(dst_arr), fact->ndim, exec_dims, dst_strides,
                    write_ptr, itemsize, total_size);
            }
            PyMem_Free(heap_scratch);
        }
        if (fpe != 0 && (errmask & 0x249) != 0) {
            if (PyErr_WarnEx(PyExc_RuntimeWarning,
                             "floating point exception encountered in in-place operation",
                             1) < 0) {
                return numpy_crossjit_record_exec(PYJIT_RESULT_ERROR, started, 0, kernel_ns);
            }
        }
        crossjit_stats.v4_store_fused_exec_hit++;
        crossjit_stats.v4_simd_exec_hit++;
        *result = Py_NewRef((PyObject *)dst_arr);
        return numpy_crossjit_record_exec(PYJIT_RESULT_HIT, started, 0, kernel_ns);
    }
    uint64_t allocation_started = numpy_crossjit_clock_ns();
    PyArrayObject *output = (PyArrayObject *)PyArray_SimpleNew(fact->ndim, exec_dims, fact->typenum);
    if (allocation_started != 0) {
        uint64_t allocation_ended = numpy_crossjit_clock_ns();
        if (allocation_ended >= allocation_started) {
            allocation_ns = allocation_ended - allocation_started;
        }
    }
    if (output == NULL) {
        PyErr_Clear();
        return numpy_crossjit_record_exec(PYJIT_RESULT_MISS, started, allocation_ns, kernel_ns);
    }
    crossjit_stats.output_allocations++;

    const void *data[NUMPY_CROSSJIT_MAX_INPUTS];
    npy_intp input_strides[NUMPY_CROSSJIT_MAX_INPUTS][NPY_MAXDIMS] = {{0}};
    double scalar_double[NUMPY_CROSSJIT_MAX_INPUTS];
    float scalar_float[NUMPY_CROSSJIT_MAX_INPUTS];
    npy_int64 scalar_int[NUMPY_CROSSJIT_MAX_INPUTS];
    npy_int32 scalar_int32[NUMPY_CROSSJIT_MAX_INPUTS];
    int linear_domain = 1;
    for (uint8_t i = 0; i < guards->input_count; i++) {
        if (guards->scalar_mask & (1u << i)) {
            if (fact->typenum != NPY_FLOAT && fact->typenum != NPY_DOUBLE) {
                npy_int64 value = (guards->numpy_int_scalar_mask & (1u << i)) ?
                    numpy_crossjit_int64_value(inputs[i]) : PyLong_AsLongLong(inputs[i]);
                if (PyErr_Occurred()) {
                    PyErr_Clear();
                    Py_DECREF(output);
                    return numpy_crossjit_record_exec(PYJIT_RESULT_MISS, started, allocation_ns, kernel_ns);
                }
                if (fact->typenum == NPY_INT) {
                    scalar_int32[i] = (npy_int32)value;
                    data[i] = &scalar_int32[i];
                }
                else {
                    scalar_int[i] = value;
                    data[i] = &scalar_int[i];
                }
                continue;
            }
            double value = (guards->numpy_int_scalar_mask & (1u << i)) ?
                (double)numpy_crossjit_int64_value(inputs[i]) :
                (guards->int_scalar_mask & (1u << i)) ?
                PyLong_AsDouble(inputs[i]) :
                ((guards->float_scalar_mask & (1u << i)) ?
                 (double)PyArrayScalar_VAL(inputs[i], Float) :
                 PyFloat_AS_DOUBLE(inputs[i]));
            if (value == -1.0 && PyErr_Occurred()) {
                PyErr_Clear();
                Py_DECREF(output);
                return numpy_crossjit_record_exec(PYJIT_RESULT_MISS, started, allocation_ns, kernel_ns);
            }
            if (fact->typenum == NPY_FLOAT) {
                scalar_float[i] = (float)value;
                data[i] = &scalar_float[i];
            }
            else {
                scalar_double[i] = value;
                data[i] = &scalar_double[i];
            }
        }
        else {
            PyArrayObject *array = (PyArrayObject *)inputs[i];
            data[i] = PyArray_DATA(array);
            int same_domain = PyArray_NDIM(array) == fact->ndim &&
                memcmp(PyArray_DIMS(array), exec_dims,
                       (size_t)fact->ndim * sizeof(npy_intp)) == 0;
            if (!same_domain || (!PyArray_IS_C_CONTIGUOUS(array) && fact->ndim != 1)) {
                linear_domain = 0;
            }
            int leading = (int)fact->ndim - PyArray_NDIM(array);
            for (uint8_t axis = 0; axis < fact->ndim; axis++) {
                int input_axis = (int)axis - leading;
                if (input_axis < 0 || PyArray_DIM(array, input_axis) == 1) {
                    input_strides[i][axis] = 0;
                }
                else {
                    input_strides[i][axis] = PyArray_STRIDE(array, input_axis);
                }
            }
        }
    }
    npy_intp linear_dimension = PyArray_SIZE(output);
    if (linear_domain) {
        for (uint8_t i = 0; i < guards->input_count; i++) {
            if (guards->scalar_mask & (1u << i)) {
                input_strides[i][0] = 0;
            }
            else {
                PyArrayObject *array = (PyArrayObject *)inputs[i];
                input_strides[i][0] = PyArray_IS_C_CONTIGUOUS(array) ?
                    PyArray_ITEMSIZE(array) : PyArray_STRIDE(array, 0);
            }
        }
    }
    char fp_barrier;
    int floating = (fact->typenum == NPY_FLOAT || fact->typenum == NPY_DOUBLE);
    if (floating) {
        npy_clear_floatstatus_barrier(&fp_barrier);
    }
    uint64_t kernel_started = numpy_crossjit_clock_ns();
    uint8_t eff_ndim = linear_domain ? 1 : fact->ndim;
    const npy_intp *eff_dims = linear_domain ? &linear_dimension : exec_dims;
    npy_intp out_strides_contig[NPY_MAXDIMS];
    if (linear_domain) {
        out_strides_contig[0] = PyArray_ITEMSIZE(output);
    }
    else {
        for (uint8_t axis = 0; axis < fact->ndim; axis++) {
            out_strides_contig[axis] = PyArray_STRIDE(output, axis);
        }
    }
    int ok = numpy_crossjit_dispatch_kernel(
        plan, fact->typenum, data, input_strides,
        eff_ndim, eff_dims, PyArray_BYTES(output),
        out_strides_contig, PyArray_SIZE(output), 1);
    if (ok) {
        crossjit_stats.v4_simd_exec_hit++;
    }
    if (kernel_started != 0) {
        uint64_t kernel_ended = numpy_crossjit_clock_ns();
        if (kernel_ended >= kernel_started) {
            kernel_ns = kernel_ended - kernel_started;
        }
    }
    int fpe = floating ? npy_get_floatstatus_barrier(&fp_barrier) : 0;
    if (!ok || fpe != 0) {
        Py_DECREF(output);
        return numpy_crossjit_record_exec(PYJIT_RESULT_MISS, started, allocation_ns, kernel_ns);
    }
    *result = (PyObject *)output;
    return numpy_crossjit_record_exec(PYJIT_RESULT_HIT, started, allocation_ns, kernel_ns);
}

static PyJitResult
numpy_crossjit_run_region(PyJitExecPlan *opaque, PyObject *const *inputs,
                          Py_ssize_t input_count, PyObject **result)
{
    struct PyJitExecPlan *plan = (struct PyJitExecPlan *)opaque;
    *result = NULL;
    npy_intp runtime_dims[NPY_MAXDIMS];
    PyJitResult guard_status = plan == NULL ? PYJIT_RESULT_MISS :
        numpy_crossjit_run_guards_ex(plan->guards, inputs, input_count, runtime_dims, NULL);
    if (guard_status != PYJIT_RESULT_HIT) {
        crossjit_stats.regions_executed++;
        return numpy_crossjit_record_exec(guard_status, 0, 0, 0);
    }
    return numpy_crossjit_execute_validated_ex(
        opaque, inputs, input_count,
        plan->guards->shape_polymorphic ? runtime_dims : NULL, result);
}

static PyJitResult
numpy_crossjit_run_guarded_region(PyJitGuardPlan *guards, PyJitExecPlan *plan,
                                  PyObject *const *inputs, Py_ssize_t input_count,
                                  PyJitResult *guard_status, PyObject **result)
{
    *result = NULL;
    npy_intp runtime_dims[NPY_MAXDIMS];
    *guard_status = numpy_crossjit_run_guards_ex(
        guards, inputs, input_count, runtime_dims, NULL);
    if (*guard_status != PYJIT_RESULT_HIT) {
        return *guard_status;
    }
    return numpy_crossjit_execute_validated_ex(
        plan, inputs, input_count,
        guards != NULL && guards->shape_polymorphic ? runtime_dims : NULL, result);
}

static void
numpy_crossjit_view_span(const char *ptr, int ndim, const npy_intp *dims,
                         const npy_intp *strides, npy_intp itemsize,
                         uintptr_t *out_lo, uintptr_t *out_hi)
{
    intptr_t lo = (intptr_t)ptr;
    intptr_t hi = (intptr_t)ptr + itemsize;
    for (int d = 0; d < ndim; d++) {
        if (dims[d] <= 1) continue;
        intptr_t delta = (dims[d] - 1) * strides[d];
        if (delta > 0) hi += delta;
        else lo += delta;
    }
    *out_lo = (uintptr_t)lo;
    *out_hi = (uintptr_t)hi;
}

static int
numpy_crossjit_store_alias_check(
    const char *dst_ptr, int dst_ndim, const npy_intp *dst_dims,
    const npy_intp *dst_strides, npy_intp itemsize, PyArrayObject *src)
{
    if (PyArray_SIZE(src) == 0) return 1;
    uintptr_t dlo, dhi, slo, shi;
    numpy_crossjit_view_span(dst_ptr, dst_ndim, dst_dims, dst_strides, itemsize, &dlo, &dhi);
    numpy_crossjit_view_span(PyArray_BYTES(src), PyArray_NDIM(src),
                             PyArray_DIMS(src), PyArray_STRIDES(src),
                             PyArray_ITEMSIZE(src), &slo, &shi);
    if (dhi <= slo || shi <= dlo) return 1;
    if (dst_ptr == PyArray_BYTES(src) && dst_ndim == PyArray_NDIM(src) &&
        itemsize == PyArray_ITEMSIZE(src)) {
        int same = 1;
        for (int d = 0; d < dst_ndim; d++) {
            if (dst_dims[d] != PyArray_DIM(src, d) ||
                (dst_dims[d] > 1 && dst_strides[d] != PyArray_STRIDE(src, d))) {
                same = 0;
                break;
            }
        }
        if (same) return 2;
    }
    if (dst_ndim == 1 && PyArray_NDIM(src) == 1 &&
        itemsize == PyArray_ITEMSIZE(src) &&
        dst_strides[0] == PyArray_STRIDE(src, 0)) {
        npy_intp s = dst_strides[0] < 0 ? -dst_strides[0] : dst_strides[0];
        if (s >= itemsize * 2) {
            uintptr_t a = (uintptr_t)dst_ptr;
            uintptr_t b = (uintptr_t)PyArray_BYTES(src);
            uintptr_t diff = (a >= b ? (a - b) : (b - a)) % (uintptr_t)s;
            if (diff >= (uintptr_t)itemsize &&
                (uintptr_t)s - diff >= (uintptr_t)itemsize) {
                return 1;
            }
        }
    }
    return 0;
}

static int
cj_strided_copy_row_cb(
    const void *const *row_inputs, const npy_intp *inner_strides,
    char *dst_row, npy_intp out_inner_stride, npy_intp inner_size, void *vctx)
{
    (void)inner_strides;
    npy_intp itemsize = *(const npy_intp *)vctx;
    const char *src = (const char *)row_inputs[0];
    if (out_inner_stride == itemsize) {
        memcpy(dst_row, src, (size_t)inner_size * (size_t)itemsize);
    }
    else {
        for (npy_intp k = 0; k < inner_size; k++) {
            memcpy(dst_row + k * out_inner_stride, src + k * itemsize, (size_t)itemsize);
        }
    }
    return 1;
}

static PyObject *
numpy_crossjit_resolve_subscript(const PyJitStoreTarget *target)
{
    if (target == NULL || target->struct_size < sizeof(*target) ||
        target->container == NULL ||
        !PyArray_CheckExact(target->container)) {
        return NULL;
    }
    PyArrayObject *src_arr = (PyArrayObject *)target->container;
    if (target->ndim == 0 || target->ndim > PyArray_NDIM(src_arr)) {
        return NULL;
    }
    char *ptr = PyArray_BYTES(src_arr);
    int out_ndim = 0;
    npy_intp out_dims[NPY_MAXDIMS];
    npy_intp out_strides[NPY_MAXDIMS];
    for (uint8_t d = 0; d < target->ndim; d++) {
        npy_intp dim_len = PyArray_DIM(src_arr, d);
        npy_intp dim_stride = PyArray_STRIDE(src_arr, d);
        const PyJitSubscriptDim *sd = &target->dims[d];
        if (sd->kind == PYJIT_SUBSCR_INDEX) {
            Py_ssize_t idx = sd->index;
            if (idx < 0) {
                idx += dim_len;
            }
            if (idx < 0 || idx >= dim_len) {
                return NULL;
            }
            ptr += idx * dim_stride;
        }
        else {
            Py_ssize_t step = sd->has_step ? sd->step : 1;
            if (step == 0) {
                return NULL;
            }
            Py_ssize_t start, stop;
            if (step > 0) {
                start = sd->has_start ? sd->start : 0;
                stop = sd->has_stop ? sd->stop : dim_len;
            }
            else {
                start = sd->has_start ? sd->start : dim_len - 1;
                stop = sd->has_stop ? sd->stop : -dim_len - 1;
            }
            Py_ssize_t slen = PySlice_AdjustIndices(dim_len, &start, &stop, step);
            if (slen > 0) {
                ptr += start * dim_stride;
            }
            out_dims[out_ndim] = slen;
            out_strides[out_ndim] = dim_stride * step;
            out_ndim++;
        }
    }
    for (int d = target->ndim; d < PyArray_NDIM(src_arr); d++) {
        out_dims[out_ndim] = PyArray_DIM(src_arr, d);
        out_strides[out_ndim] = PyArray_STRIDE(src_arr, d);
        out_ndim++;
    }
    if (out_ndim == 0) {
        return PyArray_ToScalar(ptr, src_arr);
    }
    PyArray_Descr *descr = PyArray_DESCR(src_arr);
    Py_INCREF(descr);
    PyObject *view = PyArray_NewFromDescr(
        &PyArray_Type, descr, out_ndim, out_dims, out_strides,
        ptr, PyArray_FLAGS(src_arr) & NPY_ARRAY_WRITEABLE, NULL);
    if (view == NULL) {
        PyErr_Clear();
        return NULL;
    }
    Py_INCREF(src_arr);
    if (PyArray_SetBaseObject((PyArrayObject *)view, (PyObject *)src_arr) < 0) {
        PyErr_Clear();
        Py_DECREF(view);
        return NULL;
    }
    return view;
}

static PyJitResult
numpy_crossjit_run_store_region(
    PyJitGuardPlan *guards_opaque, PyJitExecPlan *opaque,
    PyObject *const *inputs, Py_ssize_t input_count,
    const PyJitStoreTarget *target, PyJitResult *guard_status)
{
    npy_intp runtime_dims[NPY_MAXDIMS];
    npy_intp runtime_size = 0;
    *guard_status = numpy_crossjit_run_guards_ex(
        guards_opaque, inputs, input_count, runtime_dims, &runtime_size);
    if (*guard_status != PYJIT_RESULT_HIT) {
        return *guard_status;
    }
    uint64_t started = numpy_crossjit_clock_ns();
    uint64_t kernel_ns = 0;
    struct PyJitExecPlan *plan = (struct PyJitExecPlan *)opaque;
    if (plan == NULL || target == NULL ||
        target->struct_size < sizeof(*target) ||
        target->container == NULL ||
        !PyArray_CheckExact(target->container)) {
        return numpy_crossjit_record_exec(PYJIT_RESULT_MISS, started, 0, 0);
    }
    const struct PyJitGuardPlan *guards = plan->guards;
    const NumpyCrossJitArrayFact *fact = &guards->domain;
    PyArrayObject *dst_arr = (PyArrayObject *)target->container;
    if (!PyArray_ISWRITEABLE(dst_arr) ||
        target->ndim == 0 || target->ndim > PyArray_NDIM(dst_arr)) {
        return numpy_crossjit_record_exec(PYJIT_RESULT_MISS, started, 0, 0);
    }
    char *dst_ptr = PyArray_BYTES(dst_arr);
    int dst_ndim = 0;
    npy_intp dst_dims[NPY_MAXDIMS];
    npy_intp dst_strides[NPY_MAXDIMS];
    for (uint8_t d = 0; d < target->ndim; d++) {
        npy_intp dim_len = PyArray_DIM(dst_arr, d);
        npy_intp dim_stride = PyArray_STRIDE(dst_arr, d);
        const PyJitSubscriptDim *sd = &target->dims[d];
        if (sd->kind == PYJIT_SUBSCR_INDEX) {
            Py_ssize_t idx = sd->index;
            if (idx < 0) idx += dim_len;
            if (idx < 0 || idx >= dim_len) {
                return numpy_crossjit_record_exec(PYJIT_RESULT_MISS, started, 0, 0);
            }
            dst_ptr += idx * dim_stride;
        }
        else {
            Py_ssize_t step = sd->has_step ? sd->step : 1;
            if (step == 0) {
                return numpy_crossjit_record_exec(PYJIT_RESULT_MISS, started, 0, 0);
            }
            Py_ssize_t start, stop;
            if (step > 0) {
                start = sd->has_start ? sd->start : 0;
                stop = sd->has_stop ? sd->stop : dim_len;
            }
            else {
                start = sd->has_start ? sd->start : dim_len - 1;
                stop = sd->has_stop ? sd->stop : -dim_len - 1;
            }
            Py_ssize_t slen = PySlice_AdjustIndices(dim_len, &start, &stop, step);
            if (slen > 0) {
                dst_ptr += start * dim_stride;
            }
            dst_dims[dst_ndim] = slen;
            dst_strides[dst_ndim] = dim_stride * step;
            dst_ndim++;
        }
    }
    for (int d = target->ndim; d < PyArray_NDIM(dst_arr); d++) {
        dst_dims[dst_ndim] = PyArray_DIM(dst_arr, d);
        dst_strides[dst_ndim] = PyArray_STRIDE(dst_arr, d);
        dst_ndim++;
    }
    if (plan->stage_count != 0 ||
        (fact->typenum != NPY_DOUBLE && fact->typenum != NPY_FLOAT)) {
        PyObject *tmp_obj = NULL;
        PyJitResult st = numpy_crossjit_execute_validated_ex(
            opaque, inputs, input_count,
            guards->shape_polymorphic ? runtime_dims : NULL, &tmp_obj);
        if (st != PYJIT_RESULT_HIT) {
            Py_XDECREF(tmp_obj);
            return st;
        }
        if (tmp_obj == NULL || !PyArray_CheckExact(tmp_obj)) {
            Py_XDECREF(tmp_obj);
            return PYJIT_RESULT_MISS;
        }
        PyArrayObject *tmp_arr = (PyArrayObject *)tmp_obj;
        if (PyArray_TYPE(tmp_arr) != PyArray_TYPE(dst_arr) ||
            PyArray_NDIM(tmp_arr) != dst_ndim ||
            !PyArray_IS_C_CONTIGUOUS(tmp_arr)) {
            Py_DECREF(tmp_arr);
            return PYJIT_RESULT_MISS;
        }
        npy_intp total = 1;
        npy_intp itemsize = PyArray_ITEMSIZE(dst_arr);
        int dst_c_contig = 1;
        npy_intp expect_stride = itemsize;
        for (int d = dst_ndim - 1; d >= 0; d--) {
            if (PyArray_DIM(tmp_arr, d) != dst_dims[d]) {
                Py_DECREF(tmp_arr);
                return PYJIT_RESULT_MISS;
            }
            total *= dst_dims[d];
            if (dst_dims[d] > 1 && dst_strides[d] != expect_stride) {
                dst_c_contig = 0;
            }
            expect_stride *= dst_dims[d];
        }
        if (total > 0) {
            if (dst_c_contig) {
                memcpy(dst_ptr, PyArray_BYTES(tmp_arr), (size_t)total * (size_t)itemsize);
            }
            else {
                const void *src_inputs[1] = { PyArray_BYTES(tmp_arr) };
                npy_intp src_strides[1][NPY_MAXDIMS] = {{0}};
                for (int d = 0; d < dst_ndim; d++) {
                    src_strides[0][d] = PyArray_STRIDE(tmp_arr, d);
                }
                cj_nd_iterate_rows(1, src_inputs, src_strides, (uint8_t)dst_ndim,
                                   dst_dims, dst_ptr, dst_strides, total,
                                   cj_strided_copy_row_cb, &itemsize);
            }
        }
        Py_DECREF(tmp_arr);
        crossjit_stats.v4_store_fused_exec_hit++;
        return PYJIT_RESULT_HIT;
    }
    if (PyArray_TYPE(dst_arr) != fact->typenum) {
        return numpy_crossjit_record_exec(PYJIT_RESULT_MISS, started, 0, 0);
    }
    const npy_intp *exec_dims = fact->dimensions;
    npy_intp total_size = 1;
    if (guards->shape_polymorphic) {
        exec_dims = runtime_dims;
        total_size = runtime_size;
    }
    else {
        for (uint8_t d = 0; d < fact->ndim; d++) total_size *= fact->dimensions[d];
    }
    if (dst_ndim != fact->ndim) {
        return numpy_crossjit_record_exec(PYJIT_RESULT_MISS, started, 0, 0);
    }
    for (int d = 0; d < dst_ndim; d++) {
        if (dst_dims[d] != exec_dims[d]) {
            return numpy_crossjit_record_exec(PYJIT_RESULT_MISS, started, 0, 0);
        }
    }
    if (total_size == 0) {
        crossjit_stats.v4_store_fused_exec_hit++;
        crossjit_stats.v4_simd_exec_hit++;
        return numpy_crossjit_record_exec(PYJIT_RESULT_HIT, started, 0, 0);
    }
    int errmask = 0;
    if (_get_bufsize_errmask(NULL, &errmask) < 0) {
        PyErr_Clear();
        return numpy_crossjit_record_exec(PYJIT_RESULT_MISS, started, 0, 0);
    }
    if ((errmask & ~0x249) != 0) {
        return numpy_crossjit_record_exec(PYJIT_RESULT_MISS, started, 0, 0);
    }
    npy_intp itemsize = PyArray_ITEMSIZE(dst_arr);
    int alias_overlap = 0;
    for (uint8_t i = 0; i < guards->input_count; i++) {
        if (guards->scalar_mask & (1u << i)) continue;
        int rel = numpy_crossjit_store_alias_check(
            dst_ptr, dst_ndim, dst_dims, dst_strides, itemsize, (PyArrayObject *)inputs[i]);
        if (rel == 0 || (rel == 2 && errmask != 0)) {
            alias_overlap = 1;
        }
    }
    const void *data[NUMPY_CROSSJIT_MAX_INPUTS];
    npy_intp input_strides[NUMPY_CROSSJIT_MAX_INPUTS][NPY_MAXDIMS] = {{0}};
    double scalar_double[NUMPY_CROSSJIT_MAX_INPUTS];
    float scalar_float[NUMPY_CROSSJIT_MAX_INPUTS];
    /* P2.3: detect C-contiguous destination + inputs to flatten N-D to 1D. */
    int linear_domain = 1;
    {
        npy_intp expect_st = itemsize;
        for (int d = dst_ndim - 1; d >= 0; d--) {
            if (dst_dims[d] > 1 && dst_strides[d] != expect_st) {
                linear_domain = 0;
                break;
            }
            expect_st *= dst_dims[d];
        }
    }
    for (uint8_t i = 0; i < guards->input_count; i++) {
        if (guards->scalar_mask & (1u << i)) {
            double value = (guards->numpy_int_scalar_mask & (1u << i)) ?
                (double)numpy_crossjit_int64_value(inputs[i]) :
                (guards->int_scalar_mask & (1u << i)) ?
                PyLong_AsDouble(inputs[i]) :
                ((guards->float_scalar_mask & (1u << i)) ?
                 (double)PyArrayScalar_VAL(inputs[i], Float) :
                 PyFloat_AS_DOUBLE(inputs[i]));
            if (value == -1.0 && PyErr_Occurred()) {
                PyErr_Clear();
                return numpy_crossjit_record_exec(PYJIT_RESULT_MISS, started, 0, 0);
            }
            if (fact->typenum == NPY_FLOAT) {
                scalar_float[i] = (float)value;
                data[i] = &scalar_float[i];
            }
            else {
                scalar_double[i] = value;
                data[i] = &scalar_double[i];
            }
        }
        else {
            PyArrayObject *array = (PyArrayObject *)inputs[i];
            data[i] = PyArray_DATA(array);
            if (linear_domain) {
                int same_domain = PyArray_NDIM(array) == fact->ndim &&
                    memcmp(PyArray_DIMS(array), exec_dims,
                           (size_t)fact->ndim * sizeof(npy_intp)) == 0;
                if (!same_domain || (!PyArray_IS_C_CONTIGUOUS(array) && fact->ndim != 1)) {
                    linear_domain = 0;
                }
            }
            int leading = (int)fact->ndim - PyArray_NDIM(array);
            for (uint8_t axis = 0; axis < fact->ndim; axis++) {
                int input_axis = (int)axis - leading;
                if (input_axis < 0 || PyArray_DIM(array, input_axis) == 1) {
                    input_strides[i][axis] = 0;
                }
                else {
                    input_strides[i][axis] = PyArray_STRIDE(array, input_axis);
                }
            }
        }
    }
    uint8_t eff_ndim = (uint8_t)dst_ndim;
    const npy_intp *eff_dims = dst_dims;
    const npy_intp *eff_out_strides = dst_strides;
    npy_intp linear_out_stride = itemsize;
    if (linear_domain && dst_ndim > 1) {
        for (uint8_t i = 0; i < guards->input_count; i++) {
            if (guards->scalar_mask & (1u << i)) {
                input_strides[i][0] = 0;
            }
            else {
                PyArrayObject *array = (PyArrayObject *)inputs[i];
                input_strides[i][0] = PyArray_IS_C_CONTIGUOUS(array) ?
                    PyArray_ITEMSIZE(array) : PyArray_STRIDE(array, 0);
            }
        }
        eff_ndim = 1;
        eff_dims = &total_size;
        eff_out_strides = &linear_out_stride;
    }
    char stack_scratch[4096];
    char *heap_scratch = NULL;
    char *write_ptr = dst_ptr;
    npy_intp scratch_strides[NPY_MAXDIMS];
    if (alias_overlap && total_size > 0) {
        size_t total_bytes = (size_t)total_size * (size_t)itemsize;
        if (total_bytes <= sizeof(stack_scratch)) {
            write_ptr = stack_scratch;
        }
        else {
            heap_scratch = (char *)PyMem_Malloc(total_bytes);
            if (heap_scratch == NULL) {
                return numpy_crossjit_record_exec(PYJIT_RESULT_MISS, started, 0, 0);
            }
            write_ptr = heap_scratch;
        }
        npy_intp st = itemsize;
        for (int d = (int)eff_ndim - 1; d >= 0; d--) {
            scratch_strides[d] = st;
            st *= eff_dims[d];
        }
        eff_out_strides = scratch_strides;
    }
    char fp_barrier;
    npy_clear_floatstatus_barrier(&fp_barrier);
    uint64_t kernel_started = numpy_crossjit_clock_ns();
    int ok = numpy_crossjit_dispatch_kernel(
        plan, fact->typenum, data, input_strides,
        eff_ndim, eff_dims, write_ptr, eff_out_strides, total_size, 0);
    if (kernel_started != 0) {
        uint64_t kernel_ended = numpy_crossjit_clock_ns();
        if (kernel_ended >= kernel_started) {
            kernel_ns = kernel_ended - kernel_started;
        }
    }
    int fpe = npy_get_floatstatus_barrier(&fp_barrier);
    if (!ok || fpe != 0) {
        PyMem_Free(heap_scratch);
        return numpy_crossjit_record_exec(PYJIT_RESULT_MISS, started, 0, kernel_ns);
    }
    if (alias_overlap && total_size > 0) {
        int dst_c = 1;
        npy_intp expect_st = itemsize;
        for (int d = dst_ndim - 1; d >= 0; d--) {
            if (dst_dims[d] > 1 && dst_strides[d] != expect_st) {
                dst_c = 0;
                break;
            }
            expect_st *= dst_dims[d];
        }
        if (dst_c) {
            memcpy(dst_ptr, write_ptr, (size_t)total_size * (size_t)itemsize);
        }
        else {
            numpy_crossjit_copy_contiguous_to_strided(
                dst_ptr, dst_ndim, dst_dims, dst_strides,
                write_ptr, itemsize, total_size);
        }
        PyMem_Free(heap_scratch);
    }
    crossjit_stats.v4_store_fused_exec_hit++;
    crossjit_stats.v4_simd_exec_hit++;
    return numpy_crossjit_record_exec(PYJIT_RESULT_HIT, started, 0, kernel_ns);
}

/* Unified ABI v6 region execution entry point.
 * Routes unguarded, guarded, and store-fused region execution through one
 * Provider callback while delegating kernel selection to cj_dispatch_execute. */
static PyJitResult
numpy_crossjit_execute_region(PyJitExecPlan *plan, const PyJitExecArgs *args)
{
    if (args == NULL || args->struct_size < sizeof(*args)) {
        return PYJIT_RESULT_MISS;
    }
    if (args->store_target != NULL) {
        if (args->guard_status == NULL) {
            return PYJIT_RESULT_MISS;
        }
        return numpy_crossjit_run_store_region(
            args->guards, plan, args->inputs, args->input_count,
            args->store_target, args->guard_status);
    }
    if (args->result == NULL) {
        return PYJIT_RESULT_MISS;
    }
    if (args->guards != NULL) {
        if (args->guard_status == NULL) {
            *args->result = NULL;
            return PYJIT_RESULT_MISS;
        }
        return numpy_crossjit_run_guarded_region(
            args->guards, plan, args->inputs, args->input_count,
            args->guard_status, args->result);
    }
    return numpy_crossjit_run_region(
        plan, args->inputs, args->input_count, args->result);
}

/* =========================================================================
 * Counted-Loop Lowering & Execution (S2: Provider-side pattern matching
 * over Host's domain-agnostic PyJitLoopDesc)
 * ========================================================================= */
static int8_t
numpy_loop_find_inv_slot(const PyJitLoopDesc *desc, int16_t local)
{
    if (local < 0) return -1;
    for (uint8_t k = 0; k < desc->inv_local_count; k++) {
        if (desc->inv_locals[k] == local) {
            return (int8_t)k;
        }
    }
    return -1;
}

static int8_t
numpy_loop_find_extra_slot(const PyJitLoopDesc *desc, int16_t local)
{
    if (local < 0) return -1;
    for (uint8_t k = 0; k < desc->extra_local_count; k++) {
        if (desc->extra_locals[k] == local) {
            return (int8_t)k;
        }
    }
    return -1;
}

static PyJitResult
numpy_crossjit_prepare_counted_loop(const PyJitLoopDesc *desc,
                                    PyObject *container,
                                    PyJitLoopPlan **out_plan)
{
    *out_plan = NULL;
    if (desc == NULL || desc->struct_size < sizeof(*desc) ||
        container == NULL || !PyArray_CheckExact(container)) {
        return PYJIT_RESULT_MISS;
    }
    /* Pattern 0: dst[slice] += sum_t (scale * S[idx(iv)] * V[slice, iv]) */
    if (desc->stmt_count == 1 &&
        desc->stmts[0].kind == PYJIT_LOOP_STMT_SLICE_AXPY &&
        desc->stmts[0].binary_op == NB_INPLACE_ADD &&
        desc->slice_axpy.term_count >= 1 &&
        desc->slice_axpy.term_count <= PYJIT_LOOP_MAX_AXPY_TERMS) {
        const PyJitLoopSliceAxpy *sa = &desc->slice_axpy;
        struct PyJitLoopPlan *lp = PyMem_Calloc(1, sizeof(*lp));
        if (lp == NULL) {
            PyErr_NoMemory();
            return PYJIT_RESULT_ERROR;
        }
        lp->kind = NUMPY_LOOP_PLAN_SLICE_AXPY;
        lp->dst_ndim = sa->dst_ndim;
        for (uint8_t d = 0; d < sa->dst_ndim; d++) {
            lp->dst_dims[d] = sa->dst_dims[d];
            lp->dst_idx_inv[d] = numpy_loop_find_inv_slot(desc, sa->dst_dims[d].index.local);
            lp->dst_start_inv[d] = numpy_loop_find_inv_slot(desc, sa->dst_dims[d].start.local);
            lp->dst_stop_inv[d] = numpy_loop_find_inv_slot(desc, sa->dst_dims[d].stop.local);
            lp->dst_step_inv[d] = numpy_loop_find_inv_slot(desc, sa->dst_dims[d].step.local);
        }
        lp->axpy_term_count = sa->term_count;
        for (uint8_t t = 0; t < sa->term_count; t++) {
            const PyJitLoopAxpyTerm *st = &sa->terms[t];
            NumpyLoopAxpyTermPlan *lt = &lp->axpy_terms[t];
            lt->scale_extra_slot = numpy_loop_find_extra_slot(desc, st->scale_local);
            lt->scalar_extra_slot = numpy_loop_find_extra_slot(desc, st->scalar_arr_local);
            lt->scalar_ndim = st->scalar_ndim;
            for (uint8_t d = 0; d < st->scalar_ndim; d++) {
                lt->scalar_idx[d] = st->scalar_idx[d];
                lt->scalar_inv_slot[d] = numpy_loop_find_inv_slot(desc, st->scalar_idx[d].local);
            }
            lt->vec_extra_slot = numpy_loop_find_extra_slot(desc, st->vec_arr_local);
            if (lt->vec_extra_slot < 0) {
                PyMem_Free(lp);
                return PYJIT_RESULT_MISS;
            }
            lt->vec_ndim = st->vec_ndim;
            for (uint8_t d = 0; d < st->vec_ndim; d++) {
                lt->vec_dims[d] = st->vec_dims[d];
                lt->vec_idx_inv[d] = numpy_loop_find_inv_slot(desc, st->vec_dims[d].index.local);
                lt->vec_start_inv[d] = numpy_loop_find_inv_slot(desc, st->vec_dims[d].start.local);
                lt->vec_stop_inv[d] = numpy_loop_find_inv_slot(desc, st->vec_dims[d].stop.local);
                lt->vec_step_inv[d] = numpy_loop_find_inv_slot(desc, st->vec_dims[d].step.local);
            }
        }
        *out_plan = (PyJitLoopPlan *)lp;
        return PYJIT_RESULT_HIT;
    }
    /* Pattern 1: acc += fn(arr[idx...]) or acc += arr[idx...] */
    if (desc->stmt_count == 1 &&
        desc->stmts[0].kind == PYJIT_LOOP_STMT_LOCAL_UPDATE &&
        (desc->stmts[0].binary_op == NB_INPLACE_ADD ||
         desc->stmts[0].binary_op == NB_ADD) &&
        (desc->stmts[0].rhs.kind == PYJIT_LOOP_EXPR_SUBSCR ||
         desc->stmts[0].rhs.kind == PYJIT_LOOP_EXPR_CALL1)) {
        const PyJitLoopExpr *rhs = &desc->stmts[0].rhs;
        int fn_kind = 0;
        if (rhs->kind == PYJIT_LOOP_EXPR_CALL1) {
            if (rhs->callable == NULL || !PyObject_TypeCheck(rhs->callable, &PyUFunc_Type)) {
                return PYJIT_RESULT_MISS;
            }
            const char *uname = ((PyUFuncObject *)rhs->callable)->name;
            if (uname == NULL) return PYJIT_RESULT_MISS;
            if (strcmp(uname, "tanh") == 0) fn_kind = 1;
            else if (strcmp(uname, "sqrt") == 0) fn_kind = 2;
            else if (strcmp(uname, "exp") == 0) fn_kind = 3;
            else return PYJIT_RESULT_MISS;
        }
        struct PyJitLoopPlan *lp = PyMem_Calloc(1, sizeof(*lp));
        if (lp == NULL) {
            PyErr_NoMemory();
            return PYJIT_RESULT_ERROR;
        }
        lp->kind = NUMPY_LOOP_PLAN_REDUCE_UNARY;
        lp->ndim = rhs->ndim;
        lp->fn_kind = fn_kind;
        for (uint8_t d = 0; d < rhs->ndim; d++) {
            lp->idx[d] = rhs->idx[d];
            lp->idx_inv_slot[d] = numpy_loop_find_inv_slot(desc, rhs->idx[d].local);
        }
        *out_plan = lp;
        return PYJIT_RESULT_HIT;
    }
    /* Pattern 2: arr[i,j] += arr[i,j+d]; arr[i,j] /= c */
    if (desc->stmt_count == 2 &&
        desc->stmts[0].kind == PYJIT_LOOP_STMT_SUBSCR_UPDATE &&
        desc->stmts[1].kind == PYJIT_LOOP_STMT_SUBSCR_UPDATE &&
        desc->stmts[0].binary_op == NB_INPLACE_ADD &&
        desc->stmts[1].binary_op == NB_INPLACE_TRUE_DIVIDE &&
        desc->stmts[0].rhs.kind == PYJIT_LOOP_EXPR_SUBSCR &&
        desc->stmts[1].rhs.kind == PYJIT_LOOP_EXPR_CONST &&
        desc->stmts[0].target_ndim == desc->stmts[1].target_ndim &&
        desc->stmts[0].target_ndim == desc->stmts[0].rhs.ndim &&
        desc->stmts[0].target_local == desc->stmts[0].rhs.container_local &&
        memcmp(desc->stmts[0].target_idx, desc->stmts[1].target_idx,
               (size_t)desc->stmts[0].target_ndim * sizeof(PyJitAffineIndex)) == 0) {
        PyObject *cobj = desc->stmts[1].rhs.const_obj;
        double cval = 0.0;
        if (cobj != NULL && PyFloat_CheckExact(cobj)) {
            cval = PyFloat_AS_DOUBLE(cobj);
        }
        else if (cobj != NULL && PyLong_CheckExact(cobj)) {
            cval = PyLong_AsDouble(cobj);
            if (cval == -1.0 && PyErr_Occurred()) {
                PyErr_Clear();
                return PYJIT_RESULT_MISS;
            }
        }
        else {
            return PYJIT_RESULT_MISS;
        }
        if (cval == 0.0) {
            return PYJIT_RESULT_MISS;
        }
        struct PyJitLoopPlan *lp = PyMem_Calloc(1, sizeof(*lp));
        if (lp == NULL) {
            PyErr_NoMemory();
            return PYJIT_RESULT_ERROR;
        }
        lp->kind = NUMPY_LOOP_PLAN_AFFINE_RECURRENCE;
        lp->ndim = desc->stmts[0].target_ndim;
        lp->const_val = cval;
        for (uint8_t d = 0; d < lp->ndim; d++) {
            lp->idx[d] = desc->stmts[0].target_idx[d];
            lp->idx_inv_slot[d] = numpy_loop_find_inv_slot(desc, lp->idx[d].local);
            lp->src_idx[d] = desc->stmts[0].rhs.idx[d];
            lp->src_inv_slot[d] = numpy_loop_find_inv_slot(desc, lp->src_idx[d].local);
        }
        *out_plan = lp;
        return PYJIT_RESULT_HIT;
    }
    /* Pattern 3 & 4 (Opt 3): 1-stmt subscript update arr[idx] op= const / arr[src_idx] */
    if (desc->stmt_count == 1 &&
        desc->stmts[0].kind == PYJIT_LOOP_STMT_SUBSCR_UPDATE) {
        uint8_t cj_op = 0xFF;
        switch (desc->stmts[0].binary_op) {
            case NB_INPLACE_ADD:
            case NB_ADD: cj_op = CJ_OP_ADD; break;
            case NB_INPLACE_SUBTRACT:
            case NB_SUBTRACT: cj_op = CJ_OP_SUBTRACT; break;
            case NB_INPLACE_MULTIPLY:
            case NB_MULTIPLY: cj_op = CJ_OP_MULTIPLY; break;
            case NB_INPLACE_TRUE_DIVIDE:
            case NB_TRUE_DIVIDE: cj_op = CJ_OP_TRUE_DIVIDE; break;
            default: break;
        }
        if (cj_op != 0xFF) {
            if (desc->stmts[0].rhs.kind == PYJIT_LOOP_EXPR_CONST) {
                PyObject *cobj = desc->stmts[0].rhs.const_obj;
                double cval = 0.0;
                if (cobj != NULL && PyFloat_CheckExact(cobj)) {
                    cval = PyFloat_AS_DOUBLE(cobj);
                }
                else if (cobj != NULL && PyLong_CheckExact(cobj)) {
                    cval = PyLong_AsDouble(cobj);
                    if (cval == -1.0 && PyErr_Occurred()) {
                        PyErr_Clear();
                        return PYJIT_RESULT_MISS;
                    }
                }
                else {
                    return PYJIT_RESULT_MISS;
                }
                if (cj_op == CJ_OP_TRUE_DIVIDE && cval == 0.0) {
                    return PYJIT_RESULT_MISS;
                }
                struct PyJitLoopPlan *lp = PyMem_Calloc(1, sizeof(*lp));
                if (lp == NULL) {
                    PyErr_NoMemory();
                    return PYJIT_RESULT_ERROR;
                }
                lp->kind = NUMPY_LOOP_PLAN_SUBSCR_SINGLE_CONST;
                lp->ndim = desc->stmts[0].target_ndim;
                lp->op = cj_op;
                lp->const_val = cval;
                for (uint8_t d = 0; d < lp->ndim; d++) {
                    lp->idx[d] = desc->stmts[0].target_idx[d];
                    lp->idx_inv_slot[d] = numpy_loop_find_inv_slot(desc, lp->idx[d].local);
                }
                *out_plan = lp;
                return PYJIT_RESULT_HIT;
            }
            if (desc->stmts[0].rhs.kind == PYJIT_LOOP_EXPR_SUBSCR &&
                desc->stmts[0].target_ndim == desc->stmts[0].rhs.ndim &&
                desc->stmts[0].target_local == desc->stmts[0].rhs.container_local) {
                struct PyJitLoopPlan *lp = PyMem_Calloc(1, sizeof(*lp));
                if (lp == NULL) {
                    PyErr_NoMemory();
                    return PYJIT_RESULT_ERROR;
                }
                lp->kind = NUMPY_LOOP_PLAN_SUBSCR_SINGLE_SRC;
                lp->ndim = desc->stmts[0].target_ndim;
                lp->op = cj_op;
                for (uint8_t d = 0; d < lp->ndim; d++) {
                    lp->idx[d] = desc->stmts[0].target_idx[d];
                    lp->idx_inv_slot[d] = numpy_loop_find_inv_slot(desc, lp->idx[d].local);
                    lp->src_idx[d] = desc->stmts[0].rhs.idx[d];
                    lp->src_inv_slot[d] = numpy_loop_find_inv_slot(desc, lp->src_idx[d].local);
                }
                *out_plan = lp;
                return PYJIT_RESULT_HIT;
            }
        }
    }
    return PYJIT_RESULT_MISS;
}

static void
numpy_loop_exec_inplace_chunk(
    const struct PyJitLoopPlan *lp, int typenum, uint8_t dk, uint8_t unit_contig,
    char *base_ptr, const char *src_base_ptr,
    npy_intp step_off, npy_intp src_step_off, Py_ssize_t len)
{
    if (lp->orc_fn != NULL && lp->orc_dtype_kind == dk && lp->orc_unit_contig == unit_contig) {
        lp->orc_fn(base_ptr, src_base_ptr, (intptr_t)step_off,
                   (intptr_t)src_step_off, (intptr_t)len, lp->const_val);
        crossjit_stats.v4_tierb_exec_hit++;
        return;
    }
    if (lp->kind == NUMPY_LOOP_PLAN_AFFINE_RECURRENCE) {
        double c = lp->const_val;
        if (typenum == NPY_DOUBLE) {
            if (unit_contig) {
                double *p = (double *)base_ptr;
                double prev = p[-1];
                for (Py_ssize_t k = 0; k < len; k++) {
                    prev = (p[k] + prev) / c;
                    p[k] = prev;
                }
            }
            else {
                for (Py_ssize_t k = 0; k < len; k++) {
                    double *dst = (double *)(base_ptr + k * step_off);
                    const double *src = (const double *)(src_base_ptr + k * src_step_off);
                    *dst = (*dst + *src) / c;
                }
            }
        }
        else {
            float cf = (float)c;
            for (Py_ssize_t k = 0; k < len; k++) {
                float *dst = (float *)(base_ptr + k * step_off);
                const float *src = (const float *)(src_base_ptr + k * src_step_off);
                *dst = (*dst + *src) / cf;
            }
        }
        return;
    }
    double c = lp->const_val;
    int is_const = (lp->kind == NUMPY_LOOP_PLAN_SUBSCR_SINGLE_CONST);
    if (typenum == NPY_DOUBLE) {
        for (Py_ssize_t k = 0; k < len; k++) {
            double *dst = (double *)(base_ptr + k * step_off);
            double rhs = is_const ? c : *(const double *)(src_base_ptr + k * src_step_off);
            if (lp->op == CJ_OP_ADD) *dst += rhs;
            else if (lp->op == CJ_OP_SUBTRACT) *dst -= rhs;
            else if (lp->op == CJ_OP_MULTIPLY) *dst *= rhs;
            else *dst /= rhs;
        }
    }
    else {
        float cf = (float)c;
        for (Py_ssize_t k = 0; k < len; k++) {
            float *dst = (float *)(base_ptr + k * step_off);
            float rhs = is_const ? cf : *(const float *)(src_base_ptr + k * src_step_off);
            if (lp->op == CJ_OP_ADD) *dst += rhs;
            else if (lp->op == CJ_OP_SUBTRACT) *dst -= rhs;
            else if (lp->op == CJ_OP_MULTIPLY) *dst *= rhs;
            else *dst /= rhs;
        }
    }
}

static PyJitResult
numpy_crossjit_run_counted_loop(PyJitLoopPlan *opaque,
                                const PyJitLoopExecArgs *args)
{
    struct PyJitLoopPlan *lp = (struct PyJitLoopPlan *)opaque;
    if (lp == NULL || args == NULL || args->struct_size < sizeof(*args) ||
        args->container == NULL ||
        args->completed == NULL || !PyArray_CheckExact(args->container)) {
        return PYJIT_RESULT_MISS;
    }
    *args->completed = 0;
    if (args->len <= 0) {
        return PYJIT_RESULT_HIT;
    }
    PyArrayObject *arr = (PyArrayObject *)args->container;
    int typenum = PyArray_TYPE(arr);
    if (lp->kind == NUMPY_LOOP_PLAN_SLICE_AXPY) {
        if (!PyArray_ISWRITEABLE(arr) || !PyArray_ISNOTSWAPPED(arr) ||
            !PyArray_ISALIGNED(arr) ||
            (typenum != NPY_DOUBLE && typenum != NPY_FLOAT)) {
            return PYJIT_RESULT_MISS;
        }
        int errmask = 0;
        if (_get_bufsize_errmask(NULL, &errmask) < 0) {
            PyErr_Clear();
            return PYJIT_RESULT_MISS;
        }
        if ((errmask & ~0x249) != 0) {
            return PYJIT_RESULT_MISS;
        }
        if (lp->dst_ndim != (uint8_t)PyArray_NDIM(arr)) {
            return PYJIT_RESULT_MISS;
        }
        char *dst_ptr = PyArray_BYTES(arr);
        npy_intp m_len = -1;
        npy_intp dst_mstride = 0;
        for (uint8_t d = 0; d < lp->dst_ndim; d++) {
            const PyJitLoopSliceDim *sd = &lp->dst_dims[d];
            npy_intp dim_len = PyArray_DIM(arr, d);
            npy_intp dim_st = PyArray_STRIDE(arr, d);
            if (sd->kind == PYJIT_SUBSCR_INDEX) {
                if (sd->index.iv_coeff != 0) return PYJIT_RESULT_MISS;
                Py_ssize_t idx = sd->index.offset +
                    (lp->dst_idx_inv[d] >= 0 ? args->inv_values[lp->dst_idx_inv[d]] : 0);
                if (idx < 0) idx += dim_len;
                if (idx < 0 || idx >= dim_len) return PYJIT_RESULT_MISS;
                dst_ptr += idx * dim_st;
            }
            else {
                if (m_len >= 0) return PYJIT_RESULT_MISS;
                if ((sd->has_start && sd->start.iv_coeff != 0) ||
                    (sd->has_stop && sd->stop.iv_coeff != 0) ||
                    (sd->has_step && sd->step.iv_coeff != 0)) {
                    return PYJIT_RESULT_MISS;
                }
                Py_ssize_t step = sd->has_step ?
                    (sd->step.offset + (lp->dst_step_inv[d] >= 0 ? args->inv_values[lp->dst_step_inv[d]] : 0)) : 1;
                if (step == 0) return PYJIT_RESULT_MISS;
                Py_ssize_t s0 = sd->has_start ?
                    (sd->start.offset + (lp->dst_start_inv[d] >= 0 ? args->inv_values[lp->dst_start_inv[d]] : 0)) :
                    (step > 0 ? 0 : dim_len - 1);
                Py_ssize_t s1 = sd->has_stop ?
                    (sd->stop.offset + (lp->dst_stop_inv[d] >= 0 ? args->inv_values[lp->dst_stop_inv[d]] : 0)) :
                    (step > 0 ? dim_len : -dim_len - 1);
                Py_ssize_t slen = PySlice_AdjustIndices(dim_len, &s0, &s1, step);
                if (slen > 0) dst_ptr += s0 * dim_st;
                m_len = slen;
                dst_mstride = dim_st * step;
            }
        }
        if (m_len < 0) return PYJIT_RESULT_MISS;
        if (m_len == 0) {
            *args->completed = args->len;
            crossjit_stats.v4_loop_lifted_exec_hit++;
            return PYJIT_RESULT_HIT;
        }
        double t_scale[PYJIT_LOOP_MAX_AXPY_TERMS];
        const char *t_sptr[PYJIT_LOOP_MAX_AXPY_TERMS] = {0};
        npy_intp t_skstride[PYJIT_LOOP_MAX_AXPY_TERMS] = {0};
        const char *t_vptr[PYJIT_LOOP_MAX_AXPY_TERMS] = {0};
        npy_intp t_vkstride[PYJIT_LOOP_MAX_AXPY_TERMS] = {0};
        npy_intp t_vmstride[PYJIT_LOOP_MAX_AXPY_TERMS] = {0};
        Py_ssize_t last_iv = args->start + (args->len - 1) * args->step;
        npy_intp itemsize = PyArray_ITEMSIZE(arr);
        for (uint8_t t = 0; t < lp->axpy_term_count; t++) {
            const NumpyLoopAxpyTermPlan *lt = &lp->axpy_terms[t];
            t_scale[t] = 1.0;
            if (lt->scale_extra_slot >= 0) {
                PyObject *sobj = args->extra_objs[lt->scale_extra_slot];
                if (sobj == NULL) return PYJIT_RESULT_MISS;
                if (PyFloat_CheckExact(sobj)) {
                    t_scale[t] = PyFloat_AS_DOUBLE(sobj);
                }
                else if (Py_TYPE(sobj) == &PyDoubleArrType_Type) {
                    t_scale[t] = PyArrayScalar_VAL(sobj, Double);
                }
                else if (Py_TYPE(sobj) == &PyFloatArrType_Type) {
                    t_scale[t] = (double)PyArrayScalar_VAL(sobj, Float);
                }
                else if (PyLong_CheckExact(sobj)) {
                    t_scale[t] = PyLong_AsDouble(sobj);
                    if (PyErr_Occurred()) { PyErr_Clear(); return PYJIT_RESULT_MISS; }
                }
                else {
                    return PYJIT_RESULT_MISS;
                }
            }
            if (lt->scalar_extra_slot >= 0) {
                PyObject *sa_obj = args->extra_objs[lt->scalar_extra_slot];
                if (sa_obj == NULL || !PyArray_CheckExact(sa_obj)) return PYJIT_RESULT_MISS;
                PyArrayObject *sarr = (PyArrayObject *)sa_obj;
                if (PyArray_TYPE(sarr) != typenum || !PyArray_ISNOTSWAPPED(sarr) ||
                    !PyArray_ISALIGNED(sarr) || PyArray_NDIM(sarr) != lt->scalar_ndim) {
                    return PYJIT_RESULT_MISS;
                }
                if (!numpy_crossjit_store_alias_check(
                        dst_ptr, 1, &m_len, &dst_mstride, itemsize, sarr)) {
                    return PYJIT_RESULT_MISS;
                }
                const char *sp = PyArray_BYTES(sarr);
                npy_intp sks = 0;
                for (uint8_t d = 0; d < lt->scalar_ndim; d++) {
                    npy_intp dlen = PyArray_DIM(sarr, d);
                    npy_intp dst_s = PyArray_STRIDE(sarr, d);
                    Py_ssize_t inv = lt->scalar_inv_slot[d] >= 0 ?
                        args->inv_values[lt->scalar_inv_slot[d]] : 0;
                    Py_ssize_t i0 = lt->scalar_idx[d].iv_coeff * args->start + inv + lt->scalar_idx[d].offset;
                    Py_ssize_t i1 = lt->scalar_idx[d].iv_coeff * last_iv + inv + lt->scalar_idx[d].offset;
                    if (i0 < 0 || i0 >= dlen || i1 < 0 || i1 >= dlen) return PYJIT_RESULT_MISS;
                    sp += i0 * dst_s;
                    sks += lt->scalar_idx[d].iv_coeff * args->step * dst_s;
                }
                t_sptr[t] = sp;
                t_skstride[t] = sks;
            }
            PyObject *va_obj = args->extra_objs[lt->vec_extra_slot];
            if (va_obj == NULL || !PyArray_CheckExact(va_obj)) return PYJIT_RESULT_MISS;
            PyArrayObject *varr = (PyArrayObject *)va_obj;
            if (PyArray_TYPE(varr) != typenum || !PyArray_ISNOTSWAPPED(varr) ||
                !PyArray_ISALIGNED(varr) || PyArray_NDIM(varr) != lt->vec_ndim) {
                return PYJIT_RESULT_MISS;
            }
            if (!numpy_crossjit_store_alias_check(
                    dst_ptr, 1, &m_len, &dst_mstride, itemsize, varr)) {
                return PYJIT_RESULT_MISS;
            }
            const char *vp = PyArray_BYTES(varr);
            npy_intp vks = 0, vms = 0;
            npy_intp vlen = -1;
            for (uint8_t d = 0; d < lt->vec_ndim; d++) {
                const PyJitLoopSliceDim *sd = &lt->vec_dims[d];
                npy_intp dlen = PyArray_DIM(varr, d);
                npy_intp dstr = PyArray_STRIDE(varr, d);
                if (sd->kind == PYJIT_SUBSCR_INDEX) {
                    Py_ssize_t inv = lt->vec_idx_inv[d] >= 0 ? args->inv_values[lt->vec_idx_inv[d]] : 0;
                    Py_ssize_t i0 = sd->index.iv_coeff * args->start + inv + sd->index.offset;
                    Py_ssize_t i1 = sd->index.iv_coeff * last_iv + inv + sd->index.offset;
                    if (i0 < 0 || i0 >= dlen || i1 < 0 || i1 >= dlen) return PYJIT_RESULT_MISS;
                    vp += i0 * dstr;
                    vks += sd->index.iv_coeff * args->step * dstr;
                }
                else {
                    if (vlen >= 0) return PYJIT_RESULT_MISS;
                    if ((sd->has_start && sd->start.iv_coeff != 0) ||
                        (sd->has_stop && sd->stop.iv_coeff != 0) ||
                        (sd->has_step && sd->step.iv_coeff != 0)) {
                        return PYJIT_RESULT_MISS;
                    }
                    Py_ssize_t step = sd->has_step ?
                        (sd->step.offset + (lt->vec_step_inv[d] >= 0 ? args->inv_values[lt->vec_step_inv[d]] : 0)) : 1;
                    if (step == 0) return PYJIT_RESULT_MISS;
                    Py_ssize_t s0 = sd->has_start ?
                        (sd->start.offset + (lt->vec_start_inv[d] >= 0 ? args->inv_values[lt->vec_start_inv[d]] : 0)) :
                        (step > 0 ? 0 : dlen - 1);
                    Py_ssize_t s1 = sd->has_stop ?
                        (sd->stop.offset + (lt->vec_stop_inv[d] >= 0 ? args->inv_values[lt->vec_stop_inv[d]] : 0)) :
                        (step > 0 ? dlen : -dlen - 1);
                    Py_ssize_t slen = PySlice_AdjustIndices(dlen, &s0, &s1, step);
                    if (slen != m_len) return PYJIT_RESULT_MISS;
                    vp += s0 * dstr;
                    vlen = slen;
                    vms = dstr * step;
                }
            }
            if (vlen != m_len) return PYJIT_RESULT_MISS;
            t_vptr[t] = vp;
            t_vkstride[t] = vks;
            t_vmstride[t] = vms;
        }
        /* Snapshot destination slice when FPE reporting is enabled so we can
         * roll back cleanly and let Host replay exact Python warnings/errors. */
        double axpy_stack_backup[256];
        char *axpy_heap_backup = NULL;
        char *axpy_backup = NULL;
        npy_intp axpy_elem_sz = (typenum == NPY_DOUBLE) ? (npy_intp)sizeof(double) : (npy_intp)sizeof(float);
        if (errmask != 0 && m_len > 0) {
            size_t backup_bytes = (size_t)m_len * (size_t)axpy_elem_sz;
            if (backup_bytes <= sizeof(axpy_stack_backup)) {
                axpy_backup = (char *)axpy_stack_backup;
            }
            else {
                axpy_heap_backup = (char *)PyMem_Malloc(backup_bytes);
                if (axpy_heap_backup == NULL) {
                    return PYJIT_RESULT_MISS;
                }
                axpy_backup = axpy_heap_backup;
            }
            if (dst_mstride == axpy_elem_sz) {
                memcpy(axpy_backup, dst_ptr, backup_bytes);
            }
            else {
                for (npy_intp m = 0; m < m_len; m++) {
                    memcpy(axpy_backup + m * axpy_elem_sz,
                           dst_ptr + m * dst_mstride, (size_t)axpy_elem_sz);
                }
            }
        }
        char fp_barrier;
        npy_clear_floatstatus_barrier(&fp_barrier);
        if (typenum == NPY_DOUBLE) {
            if (lp->axpy_term_count == 1) {
                double sc0 = t_scale[0];
                const char *sp0 = t_sptr[0];
                npy_intp sk0 = t_skstride[0];
                const char *vp0 = t_vptr[0];
                npy_intp vk0 = t_vkstride[0], vm0 = t_vmstride[0];
                for (Py_ssize_t k = 0; k < args->len; k++) {
                    double a0 = sp0 ? (sc0 * *(const double *)(sp0 + k * sk0)) : sc0;
                    const char *vr0 = vp0 + k * vk0;
                    if (dst_mstride == 8) {
                        double *dp = (double *)dst_ptr;
                        for (npy_intp m = 0; m < m_len; m++) {
                            dp[m] += a0 * *(const double *)(vr0 + m * vm0);
                        }
                    }
                    else {
                        for (npy_intp m = 0; m < m_len; m++) {
                            *(double *)(dst_ptr + m * dst_mstride) +=
                                a0 * *(const double *)(vr0 + m * vm0);
                        }
                    }
                }
            }
            else {
                double sc0 = t_scale[0], sc1 = t_scale[1];
                const char *sp0 = t_sptr[0], *sp1 = t_sptr[1];
                npy_intp sk0 = t_skstride[0], sk1 = t_skstride[1];
                const char *vp0 = t_vptr[0], *vp1 = t_vptr[1];
                npy_intp vk0 = t_vkstride[0], vm0 = t_vmstride[0];
                npy_intp vk1 = t_vkstride[1], vm1 = t_vmstride[1];
                for (Py_ssize_t k = 0; k < args->len; k++) {
                    double a0 = sp0 ? (sc0 * *(const double *)(sp0 + k * sk0)) : sc0;
                    double a1 = sp1 ? (sc1 * *(const double *)(sp1 + k * sk1)) : sc1;
                    const char *vr0 = vp0 + k * vk0;
                    const char *vr1 = vp1 + k * vk1;
                    if (dst_mstride == 8) {
                        double *dp = (double *)dst_ptr;
                        for (npy_intp m = 0; m < m_len; m++) {
                            dp[m] += (*(const double *)(vr0 + m * vm0) * a0 +
                                      *(const double *)(vr1 + m * vm1) * a1);
                        }
                    }
                    else {
                        for (npy_intp m = 0; m < m_len; m++) {
                            *(double *)(dst_ptr + m * dst_mstride) +=
                                (*(const double *)(vr0 + m * vm0) * a0 +
                                 *(const double *)(vr1 + m * vm1) * a1);
                        }
                    }
                }
            }
        }
        else {
            if (lp->axpy_term_count == 1) {
                float sc0 = (float)t_scale[0];
                const char *sp0 = t_sptr[0];
                npy_intp sk0 = t_skstride[0];
                const char *vp0 = t_vptr[0];
                npy_intp vk0 = t_vkstride[0], vm0 = t_vmstride[0];
                for (Py_ssize_t k = 0; k < args->len; k++) {
                    float a0 = sp0 ? (sc0 * *(const float *)(sp0 + k * sk0)) : sc0;
                    const char *vr0 = vp0 + k * vk0;
                    for (npy_intp m = 0; m < m_len; m++) {
                        *(float *)(dst_ptr + m * dst_mstride) +=
                            a0 * *(const float *)(vr0 + m * vm0);
                    }
                }
            }
            else {
                float sc0 = (float)t_scale[0], sc1 = (float)t_scale[1];
                const char *sp0 = t_sptr[0], *sp1 = t_sptr[1];
                npy_intp sk0 = t_skstride[0], sk1 = t_skstride[1];
                const char *vp0 = t_vptr[0], *vp1 = t_vptr[1];
                npy_intp vk0 = t_vkstride[0], vm0 = t_vmstride[0];
                npy_intp vk1 = t_vkstride[1], vm1 = t_vmstride[1];
                for (Py_ssize_t k = 0; k < args->len; k++) {
                    float a0 = sp0 ? (sc0 * *(const float *)(sp0 + k * sk0)) : sc0;
                    float a1 = sp1 ? (sc1 * *(const float *)(sp1 + k * sk1)) : sc1;
                    const char *vr0 = vp0 + k * vk0;
                    const char *vr1 = vp1 + k * vk1;
                    for (npy_intp m = 0; m < m_len; m++) {
                        *(float *)(dst_ptr + m * dst_mstride) +=
                            (*(const float *)(vr0 + m * vm0) * a0 +
                             *(const float *)(vr1 + m * vm1) * a1);
                    }
                }
            }
        }
        if (npy_get_floatstatus_barrier(&fp_barrier) != 0 && errmask != 0) {
            if (axpy_backup != NULL) {
                if (dst_mstride == axpy_elem_sz) {
                    memcpy(dst_ptr, axpy_backup, (size_t)m_len * (size_t)axpy_elem_sz);
                }
                else {
                    for (npy_intp m = 0; m < m_len; m++) {
                        memcpy(dst_ptr + m * dst_mstride,
                               axpy_backup + m * axpy_elem_sz, (size_t)axpy_elem_sz);
                    }
                }
            }
            PyMem_Free(axpy_heap_backup);
            *args->completed = 0;
            return PYJIT_RESULT_MISS;
        }
        PyMem_Free(axpy_heap_backup);
        *args->completed = args->len;
        crossjit_stats.v4_loop_lifted_exec_hit++;
        return PYJIT_RESULT_HIT;
    }
    if ((typenum != NPY_DOUBLE && typenum != NPY_FLOAT) ||
        lp->ndim == 0 || lp->ndim != (uint8_t)PyArray_NDIM(arr)) {
        return PYJIT_RESULT_MISS;
    }
    /* O(1) Bounds-Check Hoisting for primary subscript idx[]. */
    npy_intp base_off = 0, step_off = 0;
    for (uint8_t d = 0; d < lp->ndim; d++) {
        npy_intp dim_len = PyArray_DIM(arr, d);
        npy_intp inv = lp->idx_inv_slot[d] >= 0 ? args->inv_values[lp->idx_inv_slot[d]] : 0;
        Py_ssize_t first = (Py_ssize_t)lp->idx[d].iv_coeff * args->start + inv + lp->idx[d].offset;
        Py_ssize_t last = (Py_ssize_t)lp->idx[d].iv_coeff * (args->start + (args->len - 1) * args->step) + inv + lp->idx[d].offset;
        if (first < 0 || first >= dim_len || last < 0 || last >= dim_len) {
            return PYJIT_RESULT_MISS;
        }
        base_off += first * PyArray_STRIDE(arr, d);
        step_off += (npy_intp)lp->idx[d].iv_coeff * args->step * PyArray_STRIDE(arr, d);
    }
    char *base_ptr = PyArray_BYTES(arr) + base_off;

    if (lp->kind == NUMPY_LOOP_PLAN_REDUCE_UNARY) {
        if (args->acc_in == NULL || args->acc_out == NULL) {
            return PYJIT_RESULT_MISS;
        }
        double acc = 0.0;
        if (PyFloat_CheckExact(args->acc_in)) acc = PyFloat_AS_DOUBLE(args->acc_in);
        else if (PyLong_CheckExact(args->acc_in)) {
            acc = PyLong_AsDouble(args->acc_in);
            if (acc == -1.0 && PyErr_Occurred()) { PyErr_Clear(); return PYJIT_RESULT_MISS; }
        }
        else if (PyArray_IsScalar(args->acc_in, Double)) acc = PyArrayScalar_VAL(args->acc_in, Double);
        else return PYJIT_RESULT_MISS;

        char fp_barrier;
        double tile[16];
        Py_ssize_t k = 0;
        while (k < args->len) {
            Py_ssize_t cnt = (args->len - k) < 16 ? (args->len - k) : 16;
            npy_clear_floatstatus_barrier(&fp_barrier);
            for (Py_ssize_t t = 0; t < cnt; t++) {
                const char *p = base_ptr + (k + t) * step_off;
                double x = (typenum == NPY_DOUBLE) ? *(const double *)p : (double)(*(const float *)p);
                if (lp->fn_kind == 1) tile[t] = npy_tanh(x);
                else if (lp->fn_kind == 2) tile[t] = npy_sqrt(x);
                else if (lp->fn_kind == 3) tile[t] = npy_exp(x);
                else tile[t] = x;
            }
            double next_acc = acc;
            for (Py_ssize_t t = 0; t < cnt; t++) {
                next_acc += tile[t];
            }
            if (npy_get_floatstatus_barrier(&fp_barrier) != 0) {
                if (k > 0) {
                    *args->acc_out = PyFloat_FromDouble(acc);
                    if (*args->acc_out == NULL) return PYJIT_RESULT_ERROR;
                    *args->completed = k;
                }
                return PYJIT_RESULT_MISS;
            }
            acc = next_acc;
            k += cnt;
        }
        PyObject *out_obj = PyFloat_FromDouble(acc);
        if (out_obj == NULL) return PYJIT_RESULT_ERROR;
        *args->acc_out = out_obj;
        *args->completed = args->len;
        crossjit_stats.v4_loop_lifted_exec_hit++;
        return PYJIT_RESULT_HIT;
    }

    if (lp->kind == NUMPY_LOOP_PLAN_AFFINE_RECURRENCE ||
        lp->kind == NUMPY_LOOP_PLAN_SUBSCR_SINGLE_CONST ||
        lp->kind == NUMPY_LOOP_PLAN_SUBSCR_SINGLE_SRC) {
        if (!PyArray_ISWRITEABLE(arr)) return PYJIT_RESULT_MISS;
        int errmask = 0;
        if (_get_bufsize_errmask(NULL, &errmask) < 0) {
            PyErr_Clear();
            return PYJIT_RESULT_MISS;
        }
        if ((errmask & ~0x249) != 0) return PYJIT_RESULT_MISS;

        char *src_base_ptr = base_ptr;
        npy_intp src_step_off = 0;
        if (lp->kind == NUMPY_LOOP_PLAN_AFFINE_RECURRENCE ||
            lp->kind == NUMPY_LOOP_PLAN_SUBSCR_SINGLE_SRC) {
            npy_intp src_base_off = 0;
            for (uint8_t d = 0; d < lp->ndim; d++) {
                npy_intp dim_len = PyArray_DIM(arr, d);
                npy_intp inv = lp->src_inv_slot[d] >= 0 ? args->inv_values[lp->src_inv_slot[d]] : 0;
                Py_ssize_t first = (Py_ssize_t)lp->src_idx[d].iv_coeff * args->start + inv + lp->src_idx[d].offset;
                Py_ssize_t last = (Py_ssize_t)lp->src_idx[d].iv_coeff * (args->start + (args->len - 1) * args->step) + inv + lp->src_idx[d].offset;
                if (first < 0 || first >= dim_len || last < 0 || last >= dim_len) {
                    return PYJIT_RESULT_MISS;
                }
                src_base_off += first * PyArray_STRIDE(arr, d);
                src_step_off += (npy_intp)lp->src_idx[d].iv_coeff * args->step * PyArray_STRIDE(arr, d);
            }
            src_base_ptr = PyArray_BYTES(arr) + src_base_off;
        }
        uint8_t dk = (typenum == NPY_DOUBLE) ? CJ_DTYPE_F64 : CJ_DTYPE_F32;
        npy_intp elem_sz = (typenum == NPY_DOUBLE) ? (npy_intp)sizeof(double) : (npy_intp)sizeof(float);
        uint8_t unit_contig = (lp->kind == NUMPY_LOOP_PLAN_AFFINE_RECURRENCE &&
                               step_off == elem_sz &&
                               src_step_off == elem_sz &&
                               src_base_ptr == base_ptr - elem_sz) ? 1 : 0;
        /* Opt 3: lazily compile native loop kernel via Tier-B LLVM ORC. */
        if ((lp->orc_fn == NULL || lp->orc_dtype_kind != dk || lp->orc_unit_contig != unit_contig) &&
            numpy_crossjit_tierb_ensure_loaded() && g_tierb_compile_loop != NULL) {
            CjTierBLoopKey lkey;
            lkey.kind = (lp->kind == NUMPY_LOOP_PLAN_AFFINE_RECURRENCE) ? 0 :
                        (lp->kind == NUMPY_LOOP_PLAN_SUBSCR_SINGLE_CONST) ? 1 : 2;
            lkey.dtype_kind = dk;
            lkey.op = lp->op;
            lkey.unit_contig_prev = unit_contig;
            CjTierBLoopRecFn fn = g_tierb_compile_loop(&lkey);
            if (fn != NULL) {
                lp->orc_fn = fn;
                lp->orc_dtype_kind = dk;
                lp->orc_unit_contig = unit_contig;
            }
        }
        char fp_barrier;
        if (errmask == 0) {
            numpy_loop_exec_inplace_chunk(
                lp, typenum, dk, unit_contig,
                base_ptr, src_base_ptr, step_off, src_step_off, args->len);
            *args->completed = args->len;
            crossjit_stats.v4_loop_lifted_exec_hit++;
            return PYJIT_RESULT_HIT;
        }
        /* When FPE reporting is enabled (default warn/raise/call), execute in
         * small stack-backed chunks so any FPE rolls back the faulting chunk
         * and returns completed = k, letting Host replay from iteration k with
         * exact warning/exception semantics and untouched trailing elements. */
        enum { CJ_LOOP_FPE_CHUNK = 64 };
        double backup_f64[CJ_LOOP_FPE_CHUNK];
        float backup_f32[CJ_LOOP_FPE_CHUNK];
        Py_ssize_t k = 0;
        while (k < args->len) {
            Py_ssize_t cnt = (args->len - k) < CJ_LOOP_FPE_CHUNK ?
                             (args->len - k) : CJ_LOOP_FPE_CHUNK;
            char *chunk_base = base_ptr + k * step_off;
            const char *chunk_src = src_base_ptr + k * src_step_off;
            if (typenum == NPY_DOUBLE) {
                for (Py_ssize_t t = 0; t < cnt; t++) {
                    backup_f64[t] = *(const double *)(chunk_base + t * step_off);
                }
            }
            else {
                for (Py_ssize_t t = 0; t < cnt; t++) {
                    backup_f32[t] = *(const float *)(chunk_base + t * step_off);
                }
            }
            npy_clear_floatstatus_barrier(&fp_barrier);
            numpy_loop_exec_inplace_chunk(
                lp, typenum, dk, unit_contig,
                chunk_base, chunk_src, step_off, src_step_off, cnt);
            if (npy_get_floatstatus_barrier(&fp_barrier) != 0) {
                if (typenum == NPY_DOUBLE) {
                    for (Py_ssize_t t = cnt - 1; t >= 0; t--) {
                        *(double *)(chunk_base + t * step_off) = backup_f64[t];
                    }
                }
                else {
                    for (Py_ssize_t t = cnt - 1; t >= 0; t--) {
                        *(float *)(chunk_base + t * step_off) = backup_f32[t];
                    }
                }
                *args->completed = k;
                return PYJIT_RESULT_MISS;
            }
            k += cnt;
        }
        *args->completed = args->len;
        crossjit_stats.v4_loop_lifted_exec_hit++;
        return PYJIT_RESULT_HIT;
    }
    return PYJIT_RESULT_MISS;
}

static void
numpy_crossjit_destroy_loop_plan(PyJitLoopPlan *plan)
{
    PyMem_Free(plan);
}

static void
numpy_crossjit_destroy_guard(PyJitGuardPlan *plan)
{
    crossjit_stats.guard_plans_destroyed++;
    guard_plan_decref((struct PyJitGuardPlan *)plan);
}

static void
numpy_crossjit_destroy_exec(PyJitExecPlan *opaque)
{
    crossjit_stats.execution_plans_destroyed++;
    if (opaque == NULL) {
        return;
    }
    struct PyJitExecPlan *plan = (struct PyJitExecPlan *)opaque;
    guard_plan_decref(plan->guards);
    PyMem_Free(plan->stages);
    PyMem_Free(plan);
}

static PyObject *
numpy_crossjit_get_stats(PyObject *NPY_UNUSED(module),
                         PyObject *NPY_UNUSED(ignored))
{
    return numpy_crossjit_build_stats_dict(g_tierb_get_stats);
}

static PyObject *
numpy_crossjit_reset_stats(PyObject *NPY_UNUSED(module),
                           PyObject *NPY_UNUSED(ignored))
{
    numpy_crossjit_refresh_env_flags();
    numpy_crossjit_reset_stats_data();
    Py_RETURN_NONE;
}

static PyMethodDef numpy_crossjit_methods[] = {
    {"_crossjit_register_intrinsic", numpy_crossjit_register_intrinsic, METH_VARARGS, NULL},
    {"_crossjit_stats", numpy_crossjit_get_stats, METH_NOARGS, NULL},
    {"_crossjit_reset_stats", numpy_crossjit_reset_stats, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL},
};

static int
add_ufunc_key(PyObject *module, const char *name, PyObject **slot, size_t *count)
{
    PyObject *ufunc = PyObject_GetAttrString(module, name);
    if (ufunc == NULL) {
        return -1;
    }
    *slot = ufunc;
    crossjit_keys[(*count)++] = (PyJitProviderKey){
        PYJIT_KEY_CALLABLE, 0, NULL, NULL, ufunc};
    return 0;
}

int
numpy_crossjit_init(PyObject *module)
{
#ifdef Py_GIL_DISABLED
    return 0;
#else
    numpy_crossjit_refresh_env_flags();
    numpy_crossjit_reset_stats_data();
    if (PyModule_AddFunctions(module, numpy_crossjit_methods) < 0) {
        return -1;
    }
    size_t count = 0;
    const int binary_ops[] = {
        NB_ADD, NB_INPLACE_ADD, NB_SUBTRACT, NB_INPLACE_SUBTRACT,
        NB_MULTIPLY, NB_INPLACE_MULTIPLY, NB_TRUE_DIVIDE,
        NB_INPLACE_TRUE_DIVIDE, NB_POWER, NB_INPLACE_POWER,
        NB_MATRIX_MULTIPLY, NB_INPLACE_MATRIX_MULTIPLY,
    };
    for (size_t i = 0; i < sizeof(binary_ops) / sizeof(binary_ops[0]); i++) {
        crossjit_keys[count++] = (PyJitProviderKey){
            PYJIT_KEY_BINARY, binary_ops[i], &PyArray_Type, &PyArray_Type, NULL};
    }
    const int scalar_ops[] = {
        NB_ADD, NB_SUBTRACT, NB_MULTIPLY, NB_TRUE_DIVIDE, NB_POWER,
    };
    PyTypeObject *scalar_types[] = {
        &PyFloat_Type, &PyLong_Type, &PyDoubleArrType_Type,
        &PyFloatArrType_Type, &PyLongArrType_Type, &PyLongLongArrType_Type,
    };
    for (size_t t = 0; t < sizeof(scalar_types) / sizeof(scalar_types[0]); t++) {
        for (size_t i = 0; i < sizeof(scalar_ops) / sizeof(scalar_ops[0]); i++) {
            crossjit_keys[count++] = (PyJitProviderKey){
                PYJIT_KEY_BINARY, scalar_ops[i], &PyArray_Type, scalar_types[t], NULL};
            crossjit_keys[count++] = (PyJitProviderKey){
                PYJIT_KEY_BINARY, scalar_ops[i], scalar_types[t], &PyArray_Type, NULL};
        }
    }
    crossjit_keys[count++] = (PyJitProviderKey){
        PYJIT_KEY_UNARY, PYJIT_UNARY_NEGATIVE, &PyArray_Type, NULL, NULL};
    crossjit_keys[count++] = (PyJitProviderKey){
        PYJIT_KEY_COMPARE, Py_LT, &PyArray_Type, &PyArray_Type, NULL};
    crossjit_keys[count++] = (PyJitProviderKey){
        PYJIT_KEY_COMPARE, Py_LE, &PyArray_Type, &PyArray_Type, NULL};
    if (add_ufunc_key(module, "add", &crossjit_state.add, &count) < 0 ||
        add_ufunc_key(module, "subtract", &crossjit_state.subtract, &count) < 0 ||
        add_ufunc_key(module, "multiply", &crossjit_state.multiply, &count) < 0 ||
        add_ufunc_key(module, "true_divide", &crossjit_state.true_divide, &count) < 0 ||
        add_ufunc_key(module, "power", &crossjit_state.power, &count) < 0 ||
        add_ufunc_key(module, "negative", &crossjit_state.negative, &count) < 0 ||
        add_ufunc_key(module, "minimum", &crossjit_state.minimum, &count) < 0 ||
        add_ufunc_key(module, "maximum", &crossjit_state.maximum, &count) < 0 ||
        add_ufunc_key(module, "less", &crossjit_state.less, &count) < 0 ||
        add_ufunc_key(module, "less_equal", &crossjit_state.less_equal, &count) < 0 ||
        add_ufunc_key(module, "logical_and", &crossjit_state.logical_and, &count) < 0 ||
        add_ufunc_key(module, "matmul", &crossjit_state.matmul, &count) < 0 ||
        add_ufunc_key(module, "sqrt", &crossjit_state.sqrt, &count) < 0 ||
        add_ufunc_key(module, "exp", &crossjit_state.exp, &count) < 0 ||
        add_ufunc_key(module, "tanh", &crossjit_state.tanh, &count) < 0 ||
        add_ufunc_key(module, "absolute", &crossjit_state.absolute, &count) < 0 ||
        add_ufunc_key(module, "fabs", &crossjit_state.fabs, &count) < 0) {
        return -1;
    }
    crossjit_state.dot = PyObject_GetAttrString(module, "dot");
    if (!crossjit_state.dot) return -1;
    crossjit_keys[count++] = (PyJitProviderKey){PYJIT_KEY_CALLABLE, 0, NULL, NULL, crossjit_state.dot};
    crossjit_state.mean = PyObject_GetAttrString(module, "mean");
    if (crossjit_state.mean != NULL) {
        crossjit_keys[count++] = (PyJitProviderKey){PYJIT_KEY_CALLABLE, 0, NULL, NULL, crossjit_state.mean};
    }
    else {
        PyErr_Clear();
    }
    crossjit_state.add_outer = PyObject_GetAttrString(crossjit_state.add, "outer");
    crossjit_state.maximum_reduce = PyObject_GetAttrString(crossjit_state.maximum, "reduce");
    crossjit_state.add_reduce = PyObject_GetAttrString(crossjit_state.add, "reduce");
    if (crossjit_state.add_outer == NULL || crossjit_state.maximum_reduce == NULL ||
        crossjit_state.add_reduce == NULL) {
        return -1;
    }
    crossjit_keys[count++] = (PyJitProviderKey){PYJIT_KEY_CALLABLE, 0, NULL, NULL, crossjit_state.add_outer};
    crossjit_keys[count++] = (PyJitProviderKey){PYJIT_KEY_CALLABLE, 0, NULL, NULL, crossjit_state.maximum_reduce};
    crossjit_keys[count++] = (PyJitProviderKey){PYJIT_KEY_CALLABLE, 0, NULL, NULL, crossjit_state.add_reduce};
    assert(count <= sizeof(crossjit_keys) / sizeof(crossjit_keys[0]));
    numpy_crossjit_capture_builtins();
    crossjit_provider = (PyJitProviderSpec){
        .abi_version = PYJIT_PROVIDER_ABI_VERSION,
        .struct_size = sizeof(PyJitProviderSpec),
        .name = "numpy-semantic",
        .keys = crossjit_keys,
        .key_count = count,
        .recognize = numpy_crossjit_recognize,
        .project_semantics = numpy_crossjit_project_semantics,
        .prepare_region = numpy_crossjit_prepare_region,
        .lower_guards = numpy_crossjit_lower_guards,
        .lower_region = numpy_crossjit_lower_region,
        .run_guards = numpy_crossjit_run_guards,
        .run_region = numpy_crossjit_run_region,
        .run_guarded_region = numpy_crossjit_run_guarded_region,
        .run_store_region = numpy_crossjit_run_store_region,
        .prepare_counted_loop = numpy_crossjit_prepare_counted_loop,
        .run_counted_loop = numpy_crossjit_run_counted_loop,
        .destroy_loop_plan = numpy_crossjit_destroy_loop_plan,
        .resolve_subscript = numpy_crossjit_resolve_subscript,
        .execute_region = numpy_crossjit_execute_region,
        .supports_store_fusion = 1,
#ifdef PYJIT_SINGLE_NODE_REGION_CAPABILITY
        .supports_single_node_regions = 1,
#endif
        .destroy_contract = numpy_crossjit_destroy_contract,
        .destroy_guard_plan = numpy_crossjit_destroy_guard,
        .destroy_exec_plan = numpy_crossjit_destroy_exec,
    };
    const char *separate_guards = Py_GETENV("NPY_CROSSJIT_DIAGNOSTIC_SEPARATE_GUARDS");
    if (separate_guards != NULL && strcmp(separate_guards, "1") == 0) {
        crossjit_provider.run_guarded_region = NULL;
        crossjit_provider.execute_region = NULL;
    }
    return PyJit_RegisterProvider(&crossjit_provider);
#endif
}

#else

void numpy_crossjit_native_record_packing(size_t bytes) { (void)bytes; }

int
numpy_crossjit_init(PyObject *NPY_UNUSED(module))
{
    return 0;
}

#endif /* PYJIT_PROVIDER_ABI_VERSION */
