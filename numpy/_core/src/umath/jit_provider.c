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

#include "numpy/arrayobject.h"
#include "numpy/arrayscalars.h"
#include "numpy/npy_math.h"
#include "numpy/ufuncobject.h"
#include "cj_dispatch.h"
#include "cj_graph.h"
#include "cj_simd.h"
#include "cj_loader.h"
#include "jit_provider.h"
#include "jit_telemetry.h"
#include "matmul.h"
#include "blas_utils.h"
#include "npy_cblas.h"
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
    double const_scalar_val[CJ_MAX_INPUTS];
    uint8_t constant_kinds[CJ_MAX_INPUTS];
    NumpyCrossJitArrayFact domain;
    NumpyCrossJitArrayFact inputs[CJ_MAX_INPUTS];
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

typedef struct NumpyCrossJitLoopState NumpyCrossJitLoopState;

/* Lightweight execution plan (unified for straight-line DAG, store-fused DAG,
 * macro-op stages, and counted loops / Loop-over-DAG in ABI v8). */
struct PyJitExecPlan {
    struct PyJitGuardPlan *guards; /* refcounted shared guard metadata */
    uint8_t node_count;
    uint8_t output_slot;
    uint8_t stage_count;
    uint8_t reuse_final_loop;
    uint8_t inplace_root;     /* Opt 1: final node writes directly into inputs[inplace_dst_slot] */
    uint8_t inplace_dst_slot;
    CjKernelNode nodes[CJ_MAX_NODES];
    /* Shared Generator unified kernel dispatch table (Tier-A <-> Tier-B 1D/2D). */
    CjDispatchTable dispatch;
    /* Macro-op stage schedule (allocated only when stage_count > 0). */
    uint64_t stage_release_mask[CJ_MAX_NODES];
    NumpyCrossJitStage *stages;
    /* Unified Generator Hybrid Graph Plan (cj_graph.h): fuses EW sub-DAGs
     * around contractions/reductions and absorbs BLAS alpha/beta/accum. */
    CjHybridPlan *hybrid;
    /* Counted-loop / Loop-over-DAG lowered state (allocated only for loops). */
    NumpyCrossJitLoopState *loop;
};

/* C_NumPy prepare contract transferred to Host until lowering finishes. */
typedef struct {
    struct PyJitExecPlan execution;
    PyJitAssumption assumptions[CJ_MAX_INPUTS];
    const PyJitValueRef *dependencies[CJ_MAX_INPUTS][1];
    uint8_t scalar_keys[CJ_MAX_INPUTS];
} NumpyCrossJitContract;

/* Provider-private lowered counted-loop plan (S2). */
typedef enum {
    NUMPY_LOOP_PLAN_REDUCE_UNARY = 1,
    NUMPY_LOOP_PLAN_AFFINE_RECURRENCE = 2,
    NUMPY_LOOP_PLAN_SUBSCR_SINGLE_CONST = 3,
    NUMPY_LOOP_PLAN_SUBSCR_SINGLE_SRC = 4,
    NUMPY_LOOP_PLAN_SLICE_DAG = 5,
    NUMPY_LOOP_PLAN_SCALAR_BLAS_DAG = 6,
    NUMPY_LOOP_PLAN_MULTI_STMT = 7,
} NumpyLoopPlanKind;

#define NUMPY_CJ_LOOP_OP_MATMUL_DOT 0xFEu

typedef struct {
    PyJitLoopOperandKind kind;
    int8_t extra_slot;
    uint8_t is_dst_alias;
    uint8_t ndim;
    PyJitAffineIndex idx[PYJIT_LOOP_MAX_DIMS];
    int8_t idx_inv[PYJIT_LOOP_MAX_DIMS];
    PyJitLoopSliceDim sdims[PYJIT_LOOP_MAX_DIMS];
    int8_t start_inv[PYJIT_LOOP_MAX_DIMS];
    int8_t stop_inv[PYJIT_LOOP_MAX_DIMS];
    int8_t step_inv[PYJIT_LOOP_MAX_DIMS];
    double const_val;
    int8_t ind_extra_slot;
    int8_t bound_extra_slot;
    PyJitAffineIndex bound_start;
    PyJitAffineIndex bound_stop;
    int8_t bound_start_inv;
    int8_t bound_stop_inv;
} NumpyLoopDagInputPlan;

struct NumpyCrossJitLoopState {
    NumpyLoopPlanKind kind;
    uint8_t ndim;
    uint8_t op;
    PyJitAffineIndex idx[PYJIT_LOOP_MAX_DIMS];
    PyJitAffineIndex src_idx[PYJIT_LOOP_MAX_DIMS];
    int8_t idx_inv_slot[PYJIT_LOOP_MAX_DIMS];
    int8_t src_inv_slot[PYJIT_LOOP_MAX_DIMS];
    int fn_kind;       /* 0=identity, 1=tanh, 2=sqrt, 3=exp */
    double const_val;
    /* Unified Loop-over-DAG & scalar loop dispatch via CjDispatchTable */
    int8_t dst_extra_slot;
    uint8_t dst_ndim;
    PyJitLoopSliceDim dst_dims[PYJIT_LOOP_MAX_DIMS];
    int8_t dst_idx_inv[PYJIT_LOOP_MAX_DIMS];
    int8_t dst_start_inv[PYJIT_LOOP_MAX_DIMS];
    int8_t dst_stop_inv[PYJIT_LOOP_MAX_DIMS];
    int8_t dst_step_inv[PYJIT_LOOP_MAX_DIMS];
    uint8_t dag_input_count;
    uint8_t dag_node_count;
    uint8_t dag_output_slot;
    uint8_t dag_is_inplace;
    uint32_t builtin_ufunc_mask;
    NumpyLoopDagInputPlan dag_inputs[PYJIT_LOOP_MAX_DAG_INPUTS];
    CjKernelNode dag_nodes[PYJIT_LOOP_MAX_DAG_NODES];
    CjDispatchTable dag_dispatch;
    /* Optional post-statement scalar update on same target (e.g. A[i,j] /= A[j,j]) */
    uint8_t has_post_subscr_op;
    uint8_t post_op;
    uint8_t post_rhs_is_const;
    double post_rhs_const;
    uint8_t post_rhs_ndim;
    PyJitAffineIndex post_rhs_idx[PYJIT_LOOP_MAX_DIMS];
    int8_t post_rhs_inv[PYJIT_LOOP_MAX_DIMS];
    /* Multi-statement sub-plans (NUMPY_LOOP_PLAN_MULTI_STMT) */
    uint8_t sub_count;
    struct NumpyCrossJitLoopState *sub_plans[PYJIT_LOOP_MAX_STMTS];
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
        case NUMPY_CROSSJIT_ADD: *kernel_op = CJ_OP_ADD; return 1;
        case NUMPY_CROSSJIT_SUBTRACT: *kernel_op = CJ_OP_SUBTRACT; return 1;
        case NUMPY_CROSSJIT_MULTIPLY: *kernel_op = CJ_OP_MULTIPLY; return 1;
        case NUMPY_CROSSJIT_TRUE_DIVIDE:
            if (typenum == NPY_FLOAT || typenum == NPY_DOUBLE) {
                *kernel_op = CJ_OP_TRUE_DIVIDE;
                return 1;
            }
            return 0;
        case NUMPY_CROSSJIT_NEGATIVE: *kernel_op = CJ_OP_NEGATIVE; return 1;
        case NUMPY_CROSSJIT_MINIMUM:
            if (typenum == NPY_FLOAT || typenum == NPY_DOUBLE) {
                *kernel_op = CJ_OP_MINIMUM;
                return 1;
            }
            return 0;
        case NUMPY_CROSSJIT_MAXIMUM:
            if (typenum == NPY_FLOAT || typenum == NPY_DOUBLE) {
                *kernel_op = CJ_OP_MAXIMUM;
                return 1;
            }
            return 0;
        case NUMPY_CROSSJIT_SQRT:
            if (typenum == NPY_FLOAT || typenum == NPY_DOUBLE) {
                *kernel_op = CJ_OP_SQRT;
                return 1;
            }
            return 0;
        case NUMPY_CROSSJIT_ABS:
            *kernel_op = CJ_OP_ABS;
            return 1;
        case NUMPY_CROSSJIT_EXP:
            if (typenum == NPY_FLOAT || typenum == NPY_DOUBLE) {
                *kernel_op = CJ_OP_EXP;
                return 1;
            }
            return 0;
        case NUMPY_CROSSJIT_TANH:
            if (typenum == NPY_FLOAT || typenum == NPY_DOUBLE) {
                *kernel_op = CJ_OP_TANH;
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
        guards->input_count > CJ_MAX_INPUTS) {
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

/* Shared Tier-B LLVM ORC dynamic loader (from crossjit-generator). */
static CjTierBLoader g_tierb_loader;

static int
numpy_crossjit_tierb_ensure_loaded(void)
{
    return cj_tierb_loader_ensure(
        &g_tierb_loader,
        "NPY_CROSSJIT_TIERB",
        "NPY_CROSSJIT_TIERB_LIB",
        (const void *)&numpy_crossjit_tierb_ensure_loaded);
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

static int
numpy_crossjit_dispatch_kernel(
    struct PyJitExecPlan *plan, int typenum,
    const void *const *inputs,
    const npy_intp input_strides[][NPY_MAXDIMS], uint8_t ndim,
    const npy_intp *dimensions, char *out,
    const npy_intp *out_strides, npy_intp size,
    int out_is_contig_fast)
{
    (void)out_is_contig_fast;
    npy_intp elem_bytes = 0;
    int dtype_kind = cj_typenum_to_dtype_kind(typenum, &elem_bytes);
    if (dtype_kind < 0) {
        return 0;
    }
    const struct PyJitGuardPlan *guards = plan->guards;
    CjKernelExecCtx ctx = {
        .nodes = plan->nodes,
        .node_count = plan->node_count,
        .input_count = guards->input_count,
        .scalar_mask = guards->scalar_mask,
        .output_slot = plan->output_slot,
        .dtype_kind = (uint8_t)dtype_kind,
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
        .user_data = NULL,
    };
    return cj_dispatch_execute(
        &plan->dispatch, &ctx, cj_kernel_exec_tiera_simd,
        numpy_crossjit_tierb_ensure_loaded,
        g_tierb_loader.compile_1d, g_tierb_loader.compile_2d,
        &crossjit_stats.v4_tierb_exec_hit);
}

static int
numpy_crossjit_store_alias_check(
    const char *dst_ptr, int dst_ndim, const npy_intp *dst_dims,
    const npy_intp *dst_strides, npy_intp itemsize, PyArrayObject *src);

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
        /* Phase 4.2: sqrt, abs, exp, tanh, and constant-power (2/0.5) all fuse
         * directly into CjKernelNode DAGs compiled via Tier-A/Tier-B LLVM. */
        if (base_sem == NUMPY_CROSSJIT_MATMUL + 1 ||
            base_sem == NUMPY_CROSSJIT_ADD_OUTER + 1 ||
            base_sem == NUMPY_CROSSJIT_ADD_REDUCE + 1 ||
            base_sem == NUMPY_CROSSJIT_MAXIMUM_REDUCE + 1 ||
            base_sem == NUMPY_CROSSJIT_DOT + 1 ||
            (base_sem >= NUMPY_CROSSJIT_SUM + 1 && base_sem != NUMPY_CROSSJIT_ABS + 1)) {
            return numpy_crossjit_build_stages(region, plan);
        }
    }
    if (!numpy_crossjit_build_guards(region, guards)) {
        return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
    }
    plan->node_count = PyJit_RegionGetNodeCount(region);
    if (plan->node_count == 0 || plan->node_count > CJ_MAX_NODES) {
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
        CjKernelNode *lowered = &plan->nodes[i];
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
            left >= CJ_MAX_SLOTS || right >= CJ_MAX_SLOTS) {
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
                lowered->op = CJ_OP_SQUARE;
                guards->const_scalar_mask |= (1u << right);
                guards->const_scalar_val[right] = 2.0;
                right = left;
            }
            else if (pval == 0.5 && (typenum == NPY_FLOAT || typenum == NPY_DOUBLE)) {
                lowered->op = CJ_OP_SQRT;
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
        guards->builtin_ufunc_mask |= numpy_crossjit_cj_op_builtin_mask(lowered->op);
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
    PyMem_Free(contract->execution.hybrid);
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
    plan->hybrid = NULL;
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
    if (contract->execution.hybrid != NULL) {
        plan->hybrid = PyMem_Malloc(sizeof(CjHybridPlan));
        if (plan->hybrid == NULL) {
            PyMem_Free(plan->stages);
            PyMem_Free(plan);
            PyErr_NoMemory();
            numpy_crossjit_record_elapsed(&crossjit_stats.execution_lower_time_ns, started);
            return PYJIT_RESULT_ERROR;
        }
        memcpy(plan->hybrid, contract->execution.hybrid, sizeof(CjHybridPlan));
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
        const void *data[CJ_MAX_INPUTS];
        npy_intp input_strides[CJ_MAX_INPUTS][NPY_MAXDIMS] = {{0}};
        double scalar_double[CJ_MAX_INPUTS];
        float scalar_float[CJ_MAX_INPUTS];
        npy_int64 scalar_int[CJ_MAX_INPUTS];
        npy_int32 scalar_int32[CJ_MAX_INPUTS];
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

    const void *data[CJ_MAX_INPUTS];
    npy_intp input_strides[CJ_MAX_INPUTS][NPY_MAXDIMS] = {{0}};
    double scalar_double[CJ_MAX_INPUTS];
    float scalar_float[CJ_MAX_INPUTS];
    npy_int64 scalar_int[CJ_MAX_INPUTS];
    npy_int32 scalar_int32[CJ_MAX_INPUTS];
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
    const void *const *row_inputs, const intptr_t *inner_strides,
    char *dst_row, intptr_t out_inner_stride, intptr_t inner_size, void *vctx)
{
    (void)inner_strides;
    intptr_t itemsize = *(const intptr_t *)vctx;
    const char *src = (const char *)row_inputs[0];
    if (out_inner_stride == itemsize) {
        memcpy(dst_row, src, (size_t)inner_size * (size_t)itemsize);
    }
    else {
        for (intptr_t k = 0; k < inner_size; k++) {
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
        /* Zero-copy Store-Fusion for Hybrid Graph plans (e.g. gemm:
         * C[:] = alpha * A @ B + beta * C, k2mm, epilogue-fused matmul). */
        if (plan->hybrid != NULL &&
            (fact->typenum == NPY_DOUBLE || fact->typenum == NPY_FLOAT) &&
            PyArray_TYPE(dst_arr) == fact->typenum) {
            PyJitResult hst = numpy_crossjit_execute_hybrid_store(
                plan, inputs, dst_arr, dst_ptr, dst_ndim, dst_dims, dst_strides, started);
            if (hst == PYJIT_RESULT_HIT) {
                crossjit_stats.v4_store_fused_exec_hit++;
                return PYJIT_RESULT_HIT;
            }
            if (hst == PYJIT_RESULT_ERROR) {
                return PYJIT_RESULT_ERROR;
            }
            /* Fall through to temp-array + copy on aliasing/non-direct-store cases. */
        }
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
                cj_dispatch_nd_iterate_rows(
                    1, src_inputs, (const intptr_t *)&src_strides[0][0], NPY_MAXDIMS,
                    (uint8_t)dst_ndim, (const intptr_t *)dst_dims,
                    dst_ptr, (const intptr_t *)dst_strides, (intptr_t)total,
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
    const void *data[CJ_MAX_INPUTS];
    npy_intp input_strides[CJ_MAX_INPUTS][NPY_MAXDIMS] = {{0}};
    double scalar_double[CJ_MAX_INPUTS];
    float scalar_float[CJ_MAX_INPUTS];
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

static PyJitResult
numpy_crossjit_run_counted_loop(NumpyCrossJitLoopState *lp,
                                const PyJitLoopExecCtx *args);

/* Single unified ABI v8 execution entry point.
 * Routes GUARDS_ONLY, STRAIGHT_LINE (guarded/unguarded), STORE_FUSED, and
 * COUNTED_LOOP (Loop-over-DAG) through one Provider callback. */
static PyJitResult
numpy_crossjit_execute(PyJitExecPlan *plan, const PyJitExecRequest *req)
{
    if (req == NULL || req->struct_size < sizeof(*req)) {
        return PYJIT_RESULT_MISS;
    }
    switch (req->mode) {
    case PYJIT_EXEC_GUARDS_ONLY:
        return numpy_crossjit_run_guards(req->guards, req->inputs, req->input_count);
    case PYJIT_EXEC_STORE_FUSED:
        if (req->store_target == NULL || req->guard_status == NULL) {
            return PYJIT_RESULT_MISS;
        }
        return numpy_crossjit_run_store_region(
            req->guards, plan, req->inputs, req->input_count,
            req->store_target, req->guard_status);
    case PYJIT_EXEC_STRAIGHT_LINE:
        if (req->result == NULL) {
            return PYJIT_RESULT_MISS;
        }
        if (req->guards != NULL) {
            if (req->guard_status == NULL) {
                *req->result = NULL;
                return PYJIT_RESULT_MISS;
            }
            return numpy_crossjit_run_guarded_region(
                req->guards, plan, req->inputs, req->input_count,
                req->guard_status, req->result);
        }
        return numpy_crossjit_run_region(
            plan, req->inputs, req->input_count, req->result);
    case PYJIT_EXEC_COUNTED_LOOP:
        if (plan == NULL || plan->loop == NULL || req->loop_ctx == NULL) {
            return PYJIT_RESULT_MISS;
        }
        return numpy_crossjit_run_counted_loop(plan->loop, req->loop_ctx);
    default:
        return PYJIT_RESULT_MISS;
    }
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

static int
numpy_loop_map_nb_op(int bop, uint8_t *out_op)
{
    if (bop == NB_ADD || bop == NB_INPLACE_ADD) { *out_op = CJ_OP_ADD; return 1; }
    if (bop == NB_SUBTRACT || bop == NB_INPLACE_SUBTRACT) { *out_op = CJ_OP_SUBTRACT; return 1; }
    if (bop == NB_MULTIPLY || bop == NB_INPLACE_MULTIPLY) { *out_op = CJ_OP_MULTIPLY; return 1; }
    if (bop == NB_TRUE_DIVIDE || bop == NB_INPLACE_TRUE_DIVIDE) { *out_op = CJ_OP_TRUE_DIVIDE; return 1; }
    if (bop == PYJIT_LOOP_OP_UNARY_NEGATIVE) { *out_op = CJ_OP_NEGATIVE; return 1; }
    return 0;
}

static void
numpy_crossjit_free_loop_state(NumpyCrossJitLoopState *lp)
{
    if (lp == NULL) return;
    for (uint8_t i = 0; i < lp->sub_count; i++) {
        numpy_crossjit_free_loop_state(lp->sub_plans[i]);
    }
    PyMem_Free(lp);
}

static int
numpy_crossjit_is_dot_callable(PyObject *callable)
{
    if (callable == NULL || crossjit_state.dot == NULL) {
        return 0;
    }
    if (callable == crossjit_state.dot) {
        return 1;
    }
    PyObject *impl = PyObject_GetAttrString(callable, "_implementation");
    if (impl == NULL) {
        PyErr_Clear();
        return 0;
    }
    int match = (impl == crossjit_state.dot);
    Py_DECREF(impl);
    return match;
}

static PyJitResult
numpy_crossjit_prepare_slice_dag(const PyJitLoopDesc *desc,
                                 const PyJitLoopSliceDag *sd,
                                 NumpyCrossJitLoopState **out_lp)
{
    *out_lp = NULL;
    if (sd->node_count < 1 || sd->node_count > PYJIT_LOOP_MAX_DAG_NODES ||
        sd->input_count < 1 || sd->input_count > PYJIT_LOOP_MAX_DAG_INPUTS) {
        return PYJIT_RESULT_MISS;
    }
    NumpyCrossJitLoopState *lp = PyMem_Calloc(1, sizeof(*lp));
    if (lp == NULL) {
        PyErr_NoMemory();
        return PYJIT_RESULT_ERROR;
    }
    lp->kind = NUMPY_LOOP_PLAN_SLICE_DAG;
    lp->dst_extra_slot = numpy_loop_find_extra_slot(desc, sd->dst_local);
    lp->dst_ndim = sd->dst_ndim;
    for (uint8_t d = 0; d < sd->dst_ndim; d++) {
        lp->dst_dims[d] = sd->dst_dims[d];
        lp->dst_idx_inv[d] = numpy_loop_find_inv_slot(desc, sd->dst_dims[d].index.local);
        lp->dst_start_inv[d] = numpy_loop_find_inv_slot(desc, sd->dst_dims[d].start.local);
        lp->dst_stop_inv[d] = numpy_loop_find_inv_slot(desc, sd->dst_dims[d].stop.local);
        lp->dst_step_inv[d] = numpy_loop_find_inv_slot(desc, sd->dst_dims[d].step.local);
    }
    lp->dag_input_count = sd->input_count;
    lp->dag_node_count = sd->node_count;
    lp->dag_output_slot = sd->output_slot;
    lp->dag_is_inplace = sd->is_inplace;
    for (uint8_t i = 0; i < sd->input_count; i++) {
        const PyJitLoopOperand *op = &sd->inputs[i];
        NumpyLoopDagInputPlan *ip = &lp->dag_inputs[i];
        ip->kind = op->kind;
        ip->extra_slot = -1;
        ip->ndim = op->ndim;
        if (op->kind == PYJIT_LOOP_OPERAND_CONST) {
            PyObject *cobj = op->const_obj;
            if (cobj != NULL && PyFloat_CheckExact(cobj)) {
                ip->const_val = PyFloat_AS_DOUBLE(cobj);
            }
            else if (cobj != NULL && PyLong_CheckExact(cobj)) {
                ip->const_val = PyLong_AsDouble(cobj);
                if (PyErr_Occurred()) { PyErr_Clear(); PyMem_Free(lp); return PYJIT_RESULT_MISS; }
            }
            else {
                PyMem_Free(lp);
                return PYJIT_RESULT_MISS;
            }
        }
        else {
            ip->extra_slot = numpy_loop_find_extra_slot(desc, op->local);
            if (ip->extra_slot < 0) {
                PyMem_Free(lp);
                return PYJIT_RESULT_MISS;
            }
        }
        if (op->kind == PYJIT_LOOP_OPERAND_SUBSCR) {
            for (uint8_t d = 0; d < op->ndim; d++) {
                ip->idx[d] = op->idx[d];
                ip->idx_inv[d] = numpy_loop_find_inv_slot(desc, op->idx[d].local);
            }
        }
        else if (op->kind == PYJIT_LOOP_OPERAND_SLICE) {
            if (op->local == sd->dst_local && op->ndim == sd->dst_ndim &&
                memcmp(op->sdims, sd->dst_dims, op->ndim * sizeof(op->sdims[0])) == 0) {
                ip->is_dst_alias = 1;
            }
            for (uint8_t d = 0; d < op->ndim; d++) {
                ip->sdims[d] = op->sdims[d];
                ip->idx_inv[d] = numpy_loop_find_inv_slot(desc, op->sdims[d].index.local);
                ip->start_inv[d] = numpy_loop_find_inv_slot(desc, op->sdims[d].start.local);
                ip->stop_inv[d] = numpy_loop_find_inv_slot(desc, op->sdims[d].stop.local);
                ip->step_inv[d] = numpy_loop_find_inv_slot(desc, op->sdims[d].step.local);
            }
        }
        else if (op->kind == PYJIT_LOOP_OPERAND_INDIRECT_SLICE ||
                 op->kind == PYJIT_LOOP_OPERAND_GATHER) {
            ip->ndim = 1;
            ip->bound_extra_slot = numpy_loop_find_extra_slot(desc, op->bound_local);
            if (ip->bound_extra_slot < 0) {
                PyMem_Free(lp);
                return PYJIT_RESULT_MISS;
            }
            ip->bound_start = op->bound_start;
            ip->bound_stop = op->bound_stop;
            ip->bound_start_inv = numpy_loop_find_inv_slot(desc, op->bound_start.local);
            ip->bound_stop_inv = numpy_loop_find_inv_slot(desc, op->bound_stop.local);
            ip->ind_extra_slot = -1;
            if (op->kind == PYJIT_LOOP_OPERAND_GATHER) {
                ip->ind_extra_slot = numpy_loop_find_extra_slot(desc, op->ind_local);
                if (ip->ind_extra_slot < 0) {
                    PyMem_Free(lp);
                    return PYJIT_RESULT_MISS;
                }
            }
        }
    }
    int has_matmul = 0;
    uint8_t dst_slices = 0;
    for (uint8_t d = 0; d < sd->dst_ndim; d++) {
        if (sd->dst_dims[d].kind == PYJIT_SUBSCR_SLICE) dst_slices++;
    }
    for (uint8_t n = 0; n < sd->node_count; n++) {
        uint8_t cj_op = 0;
        if (sd->nodes[n].binary_op == NB_MATRIX_MULTIPLY ||
            (sd->nodes[n].binary_op == 0 &&
             numpy_crossjit_is_dot_callable(sd->nodes[n].callable))) {
            cj_op = NUMPY_CJ_LOOP_OP_MATMUL_DOT;
            has_matmul = 1;
            lp->builtin_ufunc_mask |= (1u << 10); /* matmul */
        }
        else if (!numpy_loop_map_nb_op(sd->nodes[n].binary_op, &cj_op)) {
            PyMem_Free(lp);
            return PYJIT_RESULT_MISS;
        }
        else {
            lp->builtin_ufunc_mask |= numpy_crossjit_cj_op_builtin_mask(cj_op);
        }
        lp->dag_nodes[n] = (CjKernelNode){
            .op = cj_op,
            .left = sd->nodes[n].left,
            .right = sd->nodes[n].right,
            .output = sd->nodes[n].output,
        };
    }
    if (has_matmul) {
        if (dst_slices != 0) {
            PyMem_Free(lp);
            return PYJIT_RESULT_MISS;
        }
        lp->kind = NUMPY_LOOP_PLAN_SCALAR_BLAS_DAG;
    }
    else if (dst_slices != 1) {
        PyMem_Free(lp);
        return PYJIT_RESULT_MISS;
    }
    *out_lp = lp;
    return PYJIT_RESULT_HIT;
}

static PyJitResult
numpy_crossjit_wrap_loop_plan(NumpyCrossJitLoopState *lp, PyJitExecPlan **out_plan)
{
    struct PyJitExecPlan *plan = PyMem_Calloc(1, sizeof(*plan));
    if (plan == NULL) {
        PyMem_Free(lp);
        PyErr_NoMemory();
        return PYJIT_RESULT_ERROR;
    }
    plan->loop = lp;
    *out_plan = plan;
    return PYJIT_RESULT_HIT;
}

static PyJitResult
numpy_crossjit_prepare_loop(const PyJitLoopDesc *desc,
                            PyObject *container,
                            PyJitExecPlan **out_plan)
{
    *out_plan = NULL;
    if (desc == NULL || desc->struct_size < sizeof(*desc) ||
        container == NULL || !PyArray_CheckExact(container)) {
        return PYJIT_RESULT_MISS;
    }
    /* Pattern 0a: Single-statement Generic Loop-over-DAG */
    if (desc->stmt_count == 1 &&
        desc->stmts[0].kind == PYJIT_LOOP_STMT_SLICE_DAG) {
        NumpyCrossJitLoopState *lp = NULL;
        PyJitResult r = numpy_crossjit_prepare_slice_dag(desc, &desc->slice_dags[0], &lp);
        if (r != PYJIT_RESULT_HIT) {
            return r;
        }
        return numpy_crossjit_wrap_loop_plan(lp, out_plan);
    }
    /* Pattern 0b: 2-stmt SCALAR_BLAS_DAG + SUBSCR_UPDATE on same target
     * (e.g. lu / ludcmp / cholesky: A[i,j] -= dot(...); A[i,j] /= A[j,j]) */
    if (desc->stmt_count == 2 &&
        desc->stmts[0].kind == PYJIT_LOOP_STMT_SLICE_DAG &&
        desc->stmts[1].kind == PYJIT_LOOP_STMT_SUBSCR_UPDATE &&
        desc->stmts[1].target_local == desc->slice_dags[0].dst_local &&
        desc->stmts[1].target_ndim == desc->slice_dags[0].dst_ndim) {
        int same_target = 1;
        for (uint8_t d = 0; d < desc->stmts[1].target_ndim; d++) {
            if (desc->slice_dags[0].dst_dims[d].kind != PYJIT_SUBSCR_INDEX ||
                memcmp(&desc->slice_dags[0].dst_dims[d].index,
                       &desc->stmts[1].target_idx[d], sizeof(PyJitAffineIndex)) != 0) {
                same_target = 0;
                break;
            }
        }
        uint8_t post_op = 0;
        if (same_target && numpy_loop_map_nb_op(desc->stmts[1].binary_op, &post_op) &&
            post_op != CJ_OP_NEGATIVE &&
            ((desc->stmts[1].rhs.kind == PYJIT_LOOP_EXPR_SUBSCR &&
              desc->stmts[1].rhs.container_local == desc->slice_dags[0].dst_local) ||
             desc->stmts[1].rhs.kind == PYJIT_LOOP_EXPR_CONST)) {
            NumpyCrossJitLoopState *lp = NULL;
            PyJitResult r = numpy_crossjit_prepare_slice_dag(desc, &desc->slice_dags[0], &lp);
            if (r == PYJIT_RESULT_HIT && lp->kind == NUMPY_LOOP_PLAN_SCALAR_BLAS_DAG) {
                lp->has_post_subscr_op = 1;
                lp->post_op = post_op;
                lp->builtin_ufunc_mask |= numpy_crossjit_cj_op_builtin_mask(post_op);
                if (desc->stmts[1].rhs.kind == PYJIT_LOOP_EXPR_CONST) {
                    PyObject *cobj = desc->stmts[1].rhs.const_obj;
                    if (cobj != NULL && PyFloat_CheckExact(cobj)) {
                        lp->post_rhs_const = PyFloat_AS_DOUBLE(cobj);
                    }
                    else if (cobj != NULL && PyLong_CheckExact(cobj)) {
                        lp->post_rhs_const = PyLong_AsDouble(cobj);
                        if (PyErr_Occurred()) {
                            PyErr_Clear();
                            numpy_crossjit_free_loop_state(lp);
                            return PYJIT_RESULT_MISS;
                        }
                    }
                    else {
                        numpy_crossjit_free_loop_state(lp);
                        return PYJIT_RESULT_MISS;
                    }
                    lp->post_rhs_is_const = 1;
                }
                else {
                    lp->post_rhs_is_const = 0;
                    lp->post_rhs_ndim = desc->stmts[1].rhs.ndim;
                    for (uint8_t d = 0; d < lp->post_rhs_ndim; d++) {
                        lp->post_rhs_idx[d] = desc->stmts[1].rhs.idx[d];
                        lp->post_rhs_inv[d] = numpy_loop_find_inv_slot(desc, desc->stmts[1].rhs.idx[d].local);
                    }
                }
                return numpy_crossjit_wrap_loop_plan(lp, out_plan);
            }
            numpy_crossjit_free_loop_state(lp);
            if (r == PYJIT_RESULT_ERROR) return PYJIT_RESULT_ERROR;
        }
    }
    /* Pattern 0c: Multi-statement SLICE_DAG loop (e.g. adi forward sweeps, symm) */
    if (desc->stmt_count >= 2 && desc->stmt_count <= PYJIT_LOOP_MAX_STMTS) {
        int all_slice_dag = 1;
        for (uint8_t s = 0; s < desc->stmt_count; s++) {
            if (desc->stmts[s].kind != PYJIT_LOOP_STMT_SLICE_DAG) {
                all_slice_dag = 0;
                break;
            }
        }
        if (all_slice_dag) {
            NumpyCrossJitLoopState *lp = PyMem_Calloc(1, sizeof(*lp));
            if (lp == NULL) {
                PyErr_NoMemory();
                return PYJIT_RESULT_ERROR;
            }
            lp->kind = NUMPY_LOOP_PLAN_MULTI_STMT;
            lp->sub_count = desc->stmt_count;
            lp->dst_extra_slot = -1;
            int ok = 1;
            for (uint8_t s = 0; s < desc->stmt_count; s++) {
                PyJitResult r = numpy_crossjit_prepare_slice_dag(
                    desc, &desc->slice_dags[s], &lp->sub_plans[s]);
                if (r != PYJIT_RESULT_HIT) {
                    ok = 0;
                    numpy_crossjit_free_loop_state(lp);
                    if (r == PYJIT_RESULT_ERROR) return PYJIT_RESULT_ERROR;
                    break;
                }
                lp->builtin_ufunc_mask |= lp->sub_plans[s]->builtin_ufunc_mask;
            }
            if (ok) {
                return numpy_crossjit_wrap_loop_plan(lp, out_plan);
            }
        }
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
        uint32_t ufunc_mask = (1u << 0); /* add */
        if (rhs->kind == PYJIT_LOOP_EXPR_CALL1) {
            /* Strict object-identity check against captured NumPy builtin ufuncs
             * (never match by ufunc->name string). */
            if (rhs->callable == NULL) {
                return PYJIT_RESULT_MISS;
            }
            if (rhs->callable == crossjit_state.tanh) {
                fn_kind = 1;
                ufunc_mask |= (1u << 9); /* tanh */
            }
            else if (rhs->callable == crossjit_state.sqrt) {
                fn_kind = 2;
                ufunc_mask |= (1u << 7); /* sqrt */
            }
            else if (rhs->callable == crossjit_state.exp) {
                fn_kind = 3;
                ufunc_mask |= (1u << 8); /* exp */
            }
            else {
                return PYJIT_RESULT_MISS;
            }
        }
        NumpyCrossJitLoopState *lp = PyMem_Calloc(1, sizeof(*lp));
        if (lp == NULL) {
            PyErr_NoMemory();
            return PYJIT_RESULT_ERROR;
        }
        lp->kind = NUMPY_LOOP_PLAN_REDUCE_UNARY;
        lp->ndim = rhs->ndim;
        lp->fn_kind = fn_kind;
        lp->builtin_ufunc_mask = ufunc_mask;
        for (uint8_t d = 0; d < rhs->ndim; d++) {
            lp->idx[d] = rhs->idx[d];
            lp->idx_inv_slot[d] = numpy_loop_find_inv_slot(desc, rhs->idx[d].local);
        }
        return numpy_crossjit_wrap_loop_plan(lp, out_plan);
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
        NumpyCrossJitLoopState *lp = PyMem_Calloc(1, sizeof(*lp));
        if (lp == NULL) {
            PyErr_NoMemory();
            return PYJIT_RESULT_ERROR;
        }
        lp->kind = NUMPY_LOOP_PLAN_AFFINE_RECURRENCE;
        lp->builtin_ufunc_mask = (1u << 0) | (1u << 3); /* add + true_divide */
        lp->ndim = desc->stmts[0].target_ndim;
        lp->const_val = cval;
        for (uint8_t d = 0; d < lp->ndim; d++) {
            lp->idx[d] = desc->stmts[0].target_idx[d];
            lp->idx_inv_slot[d] = numpy_loop_find_inv_slot(desc, lp->idx[d].local);
            lp->src_idx[d] = desc->stmts[0].rhs.idx[d];
            lp->src_inv_slot[d] = numpy_loop_find_inv_slot(desc, lp->src_idx[d].local);
        }
        return numpy_crossjit_wrap_loop_plan(lp, out_plan);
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
                NumpyCrossJitLoopState *lp = PyMem_Calloc(1, sizeof(*lp));
                if (lp == NULL) {
                    PyErr_NoMemory();
                    return PYJIT_RESULT_ERROR;
                }
                lp->kind = NUMPY_LOOP_PLAN_SUBSCR_SINGLE_CONST;
                lp->ndim = desc->stmts[0].target_ndim;
                lp->op = cj_op;
                lp->const_val = cval;
                lp->builtin_ufunc_mask = numpy_crossjit_cj_op_builtin_mask(cj_op);
                for (uint8_t d = 0; d < lp->ndim; d++) {
                    lp->idx[d] = desc->stmts[0].target_idx[d];
                    lp->idx_inv_slot[d] = numpy_loop_find_inv_slot(desc, lp->idx[d].local);
                }
                return numpy_crossjit_wrap_loop_plan(lp, out_plan);
            }
            if (desc->stmts[0].rhs.kind == PYJIT_LOOP_EXPR_SUBSCR &&
                desc->stmts[0].target_ndim == desc->stmts[0].rhs.ndim &&
                desc->stmts[0].target_local == desc->stmts[0].rhs.container_local) {
                NumpyCrossJitLoopState *lp = PyMem_Calloc(1, sizeof(*lp));
                if (lp == NULL) {
                    PyErr_NoMemory();
                    return PYJIT_RESULT_ERROR;
                }
                lp->kind = NUMPY_LOOP_PLAN_SUBSCR_SINGLE_SRC;
                lp->ndim = desc->stmts[0].target_ndim;
                lp->op = cj_op;
                lp->builtin_ufunc_mask = numpy_crossjit_cj_op_builtin_mask(cj_op);
                for (uint8_t d = 0; d < lp->ndim; d++) {
                    lp->idx[d] = desc->stmts[0].target_idx[d];
                    lp->idx_inv_slot[d] = numpy_loop_find_inv_slot(desc, lp->idx[d].local);
                    lp->src_idx[d] = desc->stmts[0].rhs.idx[d];
                    lp->src_inv_slot[d] = numpy_loop_find_inv_slot(desc, lp->src_idx[d].local);
                }
                return numpy_crossjit_wrap_loop_plan(lp, out_plan);
            }
        }
    }
    return PYJIT_RESULT_MISS;
}

static void
numpy_loop_exec_inplace_chunk(
    NumpyCrossJitLoopState *lp, int typenum, uint8_t dk, uint8_t unit_contig,
    char *base_ptr, const char *src_base_ptr,
    npy_intp step_off, npy_intp src_step_off, Py_ssize_t len)
{
    CjKernelNode nodes[2];
    uint8_t node_count = 0;
    uint8_t input_count = 0;
    uint8_t output_slot = 0;
    uint8_t lc_input = 0;
    uint8_t scalar_ordered = 0;
    const void *inputs[3];
    npy_intp in_strides[3][NPY_MAXDIMS] = {{0}};
    double c_f64 = lp->const_val;
    float c_f32 = (float)lp->const_val;
    const void *c_ptr = (typenum == NPY_FLOAT) ? (const void *)&c_f32 : (const void *)&c_f64;
    npy_intp elem_sz = (typenum == NPY_DOUBLE) ? (npy_intp)sizeof(double) : (npy_intp)sizeof(float);

    if (lp->kind == NUMPY_LOOP_PLAN_AFFINE_RECURRENCE) {
        /* dst[k] = (dst[k] + prev_or_src) / c */
        input_count = 3;
        inputs[0] = base_ptr;
        in_strides[0][0] = step_off;
        if (unit_contig) {
            inputs[1] = base_ptr - elem_sz;
            in_strides[1][0] = 0;
            lc_input = 2; /* slot 1 is register-carried PHI */
        }
        else {
            inputs[1] = src_base_ptr;
            in_strides[1][0] = src_step_off;
            scalar_ordered = 1;
        }
        inputs[2] = c_ptr;
        in_strides[2][0] = 0;
        nodes[0] = (CjKernelNode){ CJ_OP_ADD, 0, 1, 3 };
        nodes[1] = (CjKernelNode){ CJ_OP_TRUE_DIVIDE, 3, 2, 4 };
        node_count = 2;
        output_slot = 4;
    }
    else if (lp->kind == NUMPY_LOOP_PLAN_SUBSCR_SINGLE_CONST) {
        input_count = 2;
        inputs[0] = base_ptr;
        in_strides[0][0] = step_off;
        inputs[1] = c_ptr;
        in_strides[1][0] = 0;
        nodes[0] = (CjKernelNode){ lp->op, 0, 1, 2 };
        node_count = 1;
        output_slot = 2;
        scalar_ordered = (step_off == 0) ? 1 : 0;
    }
    else {
        input_count = 2;
        inputs[0] = base_ptr;
        in_strides[0][0] = step_off;
        inputs[1] = src_base_ptr;
        in_strides[1][0] = src_step_off;
        nodes[0] = (CjKernelNode){ lp->op, 0, 1, 2 };
        node_count = 1;
        output_slot = 2;
        scalar_ordered = 1;
    }
    intptr_t dim1 = (intptr_t)len;
    intptr_t out_st = (intptr_t)step_off;
    CjKernelExecCtx ctx = {
        .nodes = nodes,
        .node_count = node_count,
        .input_count = input_count,
        .scalar_mask = (lp->kind == NUMPY_LOOP_PLAN_AFFINE_RECURRENCE) ? (unit_contig ? 6u : 4u) :
                       (lp->kind == NUMPY_LOOP_PLAN_SUBSCR_SINGLE_CONST ? 2u : 0u),
        .output_slot = output_slot,
        .dtype_kind = dk,
        .elem_bytes = (intptr_t)elem_sz,
        .inputs = inputs,
        .input_strides = (const intptr_t *)&in_strides[0][0],
        .stride_row_len = NPY_MAXDIMS,
        .ndim = 1,
        .dimensions = &dim1,
        .out = base_ptr,
        .out_strides = &out_st,
        .size = dim1,
        .backend_fn = NULL,
        .user_data = (void *)(intptr_t)typenum,
        .allow_out_alias = 1,
        .loop_carried_input = lc_input,
        .is_reduction = 0,
        .is_scalar_ordered = scalar_ordered,
    };
    CjKernelFn baseline_fn = (lc_input != 0 || scalar_ordered) ?
        cj_kernel_exec_tiera_scalar_loop : cj_kernel_exec_tiera_simd;
    /* Promote counted loops immediately to LLVM on first invocation. */
    if (lp->dag_dispatch.exec_count < CJ_DISPATCH_PROMOTE_THRESHOLD) {
        lp->dag_dispatch.exec_count = CJ_DISPATCH_PROMOTE_THRESHOLD;
    }
    (void)cj_dispatch_execute(
        &lp->dag_dispatch, &ctx, baseline_fn,
        numpy_crossjit_tierb_ensure_loaded,
        g_tierb_loader.compile_1d, NULL,
        &crossjit_stats.v4_tierb_exec_hit);
}

static inline int
numpy_loop_slice_per_iter_disjoint(
    const char *dst_ptr, npy_intp dst_kstride, npy_intp dst_mstride,
    const char *src_ptr, npy_intp src_kstride, npy_intp src_mstride,
    npy_intp m_len, npy_intp itemsize)
{
    if (dst_kstride != src_kstride || dst_mstride != src_mstride || m_len <= 0) {
        return 0;
    }
    /* Case 1: Non-overlapping byte bounding boxes at iteration 0 (e.g. row slices). */
    npy_intp span = (m_len - 1) * (dst_mstride >= 0 ? dst_mstride : -dst_mstride);
    const char *d_lo = dst_mstride >= 0 ? dst_ptr : dst_ptr - span;
    const char *d_hi = d_lo + span + itemsize;
    const char *s_lo = src_mstride >= 0 ? src_ptr : src_ptr - span;
    const char *s_hi = s_lo + span + itemsize;
    if (d_hi <= s_lo || s_hi <= d_lo) {
        return 1;
    }
    /* Case 2: Interleaved column slices (e.g. y[:, j] vs y[:, j-1]):
     * distinct residue classes mod |mstride| separated by at least itemsize. */
    npy_intp abs_ms = dst_mstride >= 0 ? dst_mstride : -dst_mstride;
    if (abs_ms >= 2 * itemsize) {
        intptr_t diff = (intptr_t)(src_ptr - dst_ptr);
        if (diff < 0) diff = -diff;
        npy_intp rem = (npy_intp)(diff % abs_ms);
        if (rem >= itemsize && (abs_ms - rem) >= itemsize) {
            return 1;
        }
    }
    return 0;
}

static inline void
numpy_crossjit_copy_strided_to_packed(
    char *dst_packed, const char *src_strided,
    npy_intp len, npy_intp src_stride, npy_intp elem_bytes)
{
    if (src_stride == elem_bytes) {
        memcpy(dst_packed, src_strided, (size_t)len * (size_t)elem_bytes);
    }
    else if (elem_bytes == (npy_intp)sizeof(double)) {
        double *dp = (double *)dst_packed;
        for (npy_intp m = 0; m < len; m++) {
            dp[m] = *(const double *)(src_strided + m * src_stride);
        }
    }
    else if (elem_bytes == (npy_intp)sizeof(float)) {
        float *dp = (float *)dst_packed;
        for (npy_intp m = 0; m < len; m++) {
            dp[m] = *(const float *)(src_strided + m * src_stride);
        }
    }
    else {
        for (npy_intp m = 0; m < len; m++) {
            memcpy(dst_packed + m * elem_bytes,
                   src_strided + m * src_stride, (size_t)elem_bytes);
        }
    }
}

static inline void
numpy_crossjit_copy_packed_to_strided(
    char *dst_strided, const char *src_packed,
    npy_intp len, npy_intp dst_stride, npy_intp elem_bytes)
{
    if (dst_stride == elem_bytes) {
        memcpy(dst_strided, src_packed, (size_t)len * (size_t)elem_bytes);
    }
    else if (elem_bytes == (npy_intp)sizeof(double)) {
        const double *sp = (const double *)src_packed;
        for (npy_intp m = 0; m < len; m++) {
            *(double *)(dst_strided + m * dst_stride) = sp[m];
        }
    }
    else if (elem_bytes == (npy_intp)sizeof(float)) {
        const float *sp = (const float *)src_packed;
        for (npy_intp m = 0; m < len; m++) {
            *(float *)(dst_strided + m * dst_stride) = sp[m];
        }
    }
    else {
        for (npy_intp m = 0; m < len; m++) {
            memcpy(dst_strided + m * dst_stride,
                   src_packed + m * elem_bytes, (size_t)elem_bytes);
        }
    }
}

/* Hoisted fast path for MULTI_STMT counted loops (e.g. adi, symm).
 * Validates all sub-plans, resolves Tier-B 1D row functions, and computes
 * base pointers/strides ONCE outside the loop, then executes in FPE-chunked
 * blocks with zero per-iteration errmask/slice/IC overhead.
 * Returns: 1 on HIT, -1 on FPE MISS (*args->completed set), 0 to fallback. */
static int
numpy_crossjit_run_multi_stmt_hoisted(
    NumpyCrossJitLoopState *lp,
    const PyJitLoopExecCtx *args)
{
    if (lp->sub_count < 2 || lp->sub_count > PYJIT_LOOP_MAX_STMTS || args->len < 2) {
        return 0;
    }
    int errmask = 0;
    if (_get_bufsize_errmask(NULL, &errmask) < 0) {
        PyErr_Clear();
        return 0;
    }
    if ((errmask & ~0x249) != 0) {
        return 0;
    }

    typedef struct {
        int kind; /* NUMPY_LOOP_PLAN_SLICE_DAG or NUMPY_LOOP_PLAN_SCALAR_BLAS_DAG */
        int typenum;
        npy_intp elem_bytes;
        char *dst_ptr;
        npy_intp dst_kstride;
        npy_intp dst_mstride;
        npy_intp m_len;
        /* For SLICE_DAG */
        CjTierBRowFn row_fn;
        uint8_t input_count;
        const void *dag_data[PYJIT_LOOP_MAX_DAG_INPUTS];
        npy_intp dag_kstrides[PYJIT_LOOP_MAX_DAG_INPUTS];
        intptr_t dag_mstrides[PYJIT_LOOP_MAX_DAG_INPUTS];
        double scalar_f64[PYJIT_LOOP_MAX_DAG_INPUTS];
        float scalar_f32[PYJIT_LOOP_MAX_DAG_INPUTS];
        /* For SCALAR_BLAS_DAG */
        npy_intp blas_vlens[PYJIT_LOOP_MAX_DAG_INPUTS];
        npy_intp blas_vstrides[PYJIT_LOOP_MAX_DAG_INPUTS];
        npy_intp blas_vkstrides[PYJIT_LOOP_MAX_DAG_INPUTS];
        const char *blas_vptrs[PYJIT_LOOP_MAX_DAG_INPUTS];
        double blas_svals[PYJIT_LOOP_MAX_DAG_INPUTS];
        /* Backup offset within chunk buffer */
        size_t slice_bytes;
    } HoistedSub;

    HoistedSub subs[PYJIT_LOOP_MAX_STMTS];
    memset(subs, 0, sizeof(subs));
    Py_ssize_t last_iv = args->start + (args->len - 1) * args->step;
    size_t per_iter_backup_bytes = 0;

    for (uint8_t s = 0; s < lp->sub_count; s++) {
        NumpyCrossJitLoopState *sp = lp->sub_plans[s];
        HoistedSub *hs = &subs[s];
        PyObject *dst_obj = (sp->dst_extra_slot >= 0 && args->extra_objs[sp->dst_extra_slot] != NULL) ?
            args->extra_objs[sp->dst_extra_slot] : args->container;
        if (!PyArray_CheckExact(dst_obj)) return 0;
        PyArrayObject *arr = (PyArrayObject *)dst_obj;
        int typenum = PyArray_TYPE(arr);
        if (!PyArray_ISWRITEABLE(arr) || !PyArray_ISNOTSWAPPED(arr) ||
            !PyArray_ISALIGNED(arr) || (typenum != NPY_DOUBLE && typenum != NPY_FLOAT)) {
            return 0;
        }
        if (sp->builtin_ufunc_mask != 0 &&
            !numpy_crossjit_verify_builtin_mask(sp->builtin_ufunc_mask, typenum)) {
            return 0;
        }
        if (sp->dst_ndim != (uint8_t)PyArray_NDIM(arr)) return 0;
        npy_intp elem_bytes = (typenum == NPY_DOUBLE) ? (npy_intp)sizeof(double) : (npy_intp)sizeof(float);
        hs->kind = sp->kind;
        hs->typenum = typenum;
        hs->elem_bytes = elem_bytes;
        hs->input_count = sp->dag_input_count;

        if (sp->kind == NUMPY_LOOP_PLAN_SLICE_DAG) {
            int dtype_kind = (typenum == NPY_DOUBLE) ? CJ_DTYPE_F64 : CJ_DTYPE_F32;
            char *dst_ptr = PyArray_BYTES(arr);
            npy_intp m_len = -1, dst_kstride = 0, dst_mstride = 0;
            for (uint8_t d = 0; d < sp->dst_ndim; d++) {
                const PyJitLoopSliceDim *sd = &sp->dst_dims[d];
                npy_intp dim_len = PyArray_DIM(arr, d);
                npy_intp dim_st = PyArray_STRIDE(arr, d);
                if (sd->kind == PYJIT_SUBSCR_INDEX) {
                    Py_ssize_t inv = sp->dst_idx_inv[d] >= 0 ? args->inv_values[sp->dst_idx_inv[d]] : 0;
                    if (sd->index.iv_coeff != 0) {
                        Py_ssize_t i0 = sd->index.iv_coeff * args->start + inv + sd->index.offset;
                        Py_ssize_t i1 = sd->index.iv_coeff * last_iv + inv + sd->index.offset;
                        if (i0 < 0 || i0 >= dim_len || i1 < 0 || i1 >= dim_len) return 0;
                        dst_ptr += i0 * dim_st;
                        dst_kstride += sd->index.iv_coeff * args->step * dim_st;
                    }
                    else {
                        Py_ssize_t idx = sd->index.offset + inv;
                        if (idx < 0) idx += dim_len;
                        if (idx < 0 || idx >= dim_len) return 0;
                        dst_ptr += idx * dim_st;
                    }
                }
                else {
                    if (m_len >= 0) return 0;
                    if ((sd->has_start && sd->start.iv_coeff != 0) ||
                        (sd->has_stop && sd->stop.iv_coeff != 0) ||
                        (sd->has_step && sd->step.iv_coeff != 0)) {
                        return 0;
                    }
                    Py_ssize_t step = sd->has_step ?
                        (sd->step.offset + (sp->dst_step_inv[d] >= 0 ? args->inv_values[sp->dst_step_inv[d]] : 0)) : 1;
                    if (step == 0) return 0;
                    Py_ssize_t s0 = sd->has_start ?
                        (sd->start.offset + (sp->dst_start_inv[d] >= 0 ? args->inv_values[sp->dst_start_inv[d]] : 0)) :
                        (step > 0 ? 0 : dim_len - 1);
                    Py_ssize_t s1 = sd->has_stop ?
                        (sd->stop.offset + (sp->dst_stop_inv[d] >= 0 ? args->inv_values[sp->dst_stop_inv[d]] : 0)) :
                        (step > 0 ? dim_len : -dim_len - 1);
                    Py_ssize_t slen = PySlice_AdjustIndices(dim_len, &s0, &s1, step);
                    if (slen > 0) dst_ptr += s0 * dim_st;
                    m_len = slen;
                    dst_mstride = dim_st * step;
                }
            }
            if (m_len < 0) return 0;
            if (dst_kstride == 0 && errmask != 0 && m_len > 0) return 0;
            hs->dst_ptr = dst_ptr;
            hs->dst_kstride = dst_kstride;
            hs->dst_mstride = dst_mstride;
            hs->m_len = m_len;
            hs->slice_bytes = (size_t)m_len * (size_t)elem_bytes;
            if (m_len == 0) {
                continue;
            }
            uint32_t scalar_mask = 0;
            uint8_t allow_alias = sp->dag_is_inplace;
            for (uint8_t i = 0; i < sp->dag_input_count; i++) {
                const NumpyLoopDagInputPlan *ip = &sp->dag_inputs[i];
                if (ip->kind == PYJIT_LOOP_OPERAND_CONST ||
                    ip->kind == PYJIT_LOOP_OPERAND_SCALAR_LOCAL) {
                    double val = ip->const_val;
                    if (ip->kind == PYJIT_LOOP_OPERAND_SCALAR_LOCAL) {
                        PyObject *sobj = args->extra_objs[ip->extra_slot];
                        if (sobj == NULL) return 0;
                        if (PyFloat_CheckExact(sobj)) val = PyFloat_AS_DOUBLE(sobj);
                        else if (Py_TYPE(sobj) == &PyDoubleArrType_Type) val = PyArrayScalar_VAL(sobj, Double);
                        else if (Py_TYPE(sobj) == &PyFloatArrType_Type) val = (double)PyArrayScalar_VAL(sobj, Float);
                        else if (PyLong_CheckExact(sobj)) {
                            val = PyLong_AsDouble(sobj);
                            if (PyErr_Occurred()) { PyErr_Clear(); return 0; }
                        }
                        else return 0;
                    }
                    if (typenum == NPY_FLOAT) {
                        hs->scalar_f32[i] = (float)val;
                        hs->dag_data[i] = &hs->scalar_f32[i];
                    }
                    else {
                        hs->scalar_f64[i] = val;
                        hs->dag_data[i] = &hs->scalar_f64[i];
                    }
                    hs->dag_kstrides[i] = 0;
                    hs->dag_mstrides[i] = 0;
                    scalar_mask |= (1u << i);
                }
                else if (ip->kind == PYJIT_LOOP_OPERAND_SUBSCR) {
                    PyObject *sa_obj = args->extra_objs[ip->extra_slot];
                    if (sa_obj == NULL || !PyArray_CheckExact(sa_obj)) return 0;
                    PyArrayObject *sarr = (PyArrayObject *)sa_obj;
                    if (PyArray_TYPE(sarr) != typenum || !PyArray_ISNOTSWAPPED(sarr) ||
                        !PyArray_ISALIGNED(sarr) || PyArray_NDIM(sarr) != ip->ndim) {
                        return 0;
                    }
                    if (numpy_crossjit_store_alias_check(
                            dst_ptr, 1, &m_len, &dst_mstride, elem_bytes, sarr) != 1) {
                        return 0;
                    }
                    const char *p = PyArray_BYTES(sarr);
                    npy_intp sks = 0;
                    for (uint8_t d = 0; d < ip->ndim; d++) {
                        npy_intp dlen = PyArray_DIM(sarr, d);
                        npy_intp dstr = PyArray_STRIDE(sarr, d);
                        Py_ssize_t inv = ip->idx_inv[d] >= 0 ? args->inv_values[ip->idx_inv[d]] : 0;
                        Py_ssize_t i0 = ip->idx[d].iv_coeff * args->start + inv + ip->idx[d].offset;
                        Py_ssize_t i1 = ip->idx[d].iv_coeff * last_iv + inv + ip->idx[d].offset;
                        if (i0 < 0 || i0 >= dlen || i1 < 0 || i1 >= dlen) return 0;
                        p += i0 * dstr;
                        sks += ip->idx[d].iv_coeff * args->step * dstr;
                    }
                    hs->dag_data[i] = p;
                    hs->dag_kstrides[i] = sks;
                    hs->dag_mstrides[i] = 0;
                    scalar_mask |= (1u << i);
                }
                else if (ip->is_dst_alias) {
                    hs->dag_data[i] = dst_ptr;
                    hs->dag_kstrides[i] = dst_kstride;
                    hs->dag_mstrides[i] = (intptr_t)dst_mstride;
                }
                else {
                    PyObject *va_obj = args->extra_objs[ip->extra_slot];
                    if (va_obj == NULL || !PyArray_CheckExact(va_obj)) return 0;
                    PyArrayObject *varr = (PyArrayObject *)va_obj;
                    if (PyArray_TYPE(varr) != typenum || !PyArray_ISNOTSWAPPED(varr) ||
                        !PyArray_ISALIGNED(varr) || PyArray_NDIM(varr) != ip->ndim) {
                        return 0;
                    }
                    const char *vp = PyArray_BYTES(varr);
                    npy_intp vks = 0, vms = 0, vlen = -1;
                    for (uint8_t d = 0; d < ip->ndim; d++) {
                        const PyJitLoopSliceDim *sd = &ip->sdims[d];
                        npy_intp dlen = PyArray_DIM(varr, d);
                        npy_intp dstr = PyArray_STRIDE(varr, d);
                        if (sd->kind == PYJIT_SUBSCR_INDEX) {
                            Py_ssize_t inv = ip->idx_inv[d] >= 0 ? args->inv_values[ip->idx_inv[d]] : 0;
                            Py_ssize_t i0 = sd->index.iv_coeff * args->start + inv + sd->index.offset;
                            Py_ssize_t i1 = sd->index.iv_coeff * last_iv + inv + sd->index.offset;
                            if (i0 < 0 || i0 >= dlen || i1 < 0 || i1 >= dlen) return 0;
                            vp += i0 * dstr;
                            vks += sd->index.iv_coeff * args->step * dstr;
                        }
                        else {
                            if (vlen >= 0) return 0;
                            if ((sd->has_start && sd->start.iv_coeff != 0) ||
                                (sd->has_stop && sd->stop.iv_coeff != 0) ||
                                (sd->has_step && sd->step.iv_coeff != 0)) {
                                return 0;
                            }
                            Py_ssize_t step = sd->has_step ?
                                (sd->step.offset + (ip->step_inv[d] >= 0 ? args->inv_values[ip->step_inv[d]] : 0)) : 1;
                            if (step == 0) return 0;
                            Py_ssize_t s0 = sd->has_start ?
                                (sd->start.offset + (ip->start_inv[d] >= 0 ? args->inv_values[ip->start_inv[d]] : 0)) :
                                (step > 0 ? 0 : dlen - 1);
                            Py_ssize_t s1 = sd->has_stop ?
                                (sd->stop.offset + (ip->stop_inv[d] >= 0 ? args->inv_values[ip->stop_inv[d]] : 0)) :
                                (step > 0 ? dlen : -dlen - 1);
                            Py_ssize_t slen = PySlice_AdjustIndices(dlen, &s0, &s1, step);
                            if (slen != m_len) return 0;
                            vp += s0 * dstr;
                            vlen = slen;
                            vms = dstr * step;
                        }
                    }
                    if (vlen != m_len) return 0;
                    int alias_rel = numpy_crossjit_store_alias_check(
                        dst_ptr, 1, &m_len, &dst_mstride, elem_bytes, varr);
                    if (alias_rel != 1) {
                        if (numpy_loop_slice_per_iter_disjoint(
                                dst_ptr, dst_kstride, dst_mstride,
                                vp, vks, vms, m_len, elem_bytes)) {
                            allow_alias = 1;
                        }
                        else {
                            return 0;
                        }
                    }
                    hs->dag_data[i] = vp;
                    hs->dag_kstrides[i] = vks;
                    hs->dag_mstrides[i] = (intptr_t)vms;
                }
            }
            intptr_t strides_1d[PYJIT_LOOP_MAX_DAG_INPUTS][NPY_MAXDIMS] = {{0}};
            for (uint8_t i = 0; i < sp->dag_input_count; i++) {
                strides_1d[i][0] = hs->dag_mstrides[i];
            }
            intptr_t dim_1d = (intptr_t)m_len;
            intptr_t out_st_1d = (intptr_t)dst_mstride;
            CjKernelExecCtx ctx = {
                .nodes = sp->dag_nodes,
                .node_count = sp->dag_node_count,
                .input_count = sp->dag_input_count,
                .scalar_mask = scalar_mask,
                .output_slot = sp->dag_output_slot,
                .dtype_kind = (uint8_t)dtype_kind,
                .elem_bytes = (intptr_t)elem_bytes,
                .inputs = hs->dag_data,
                .input_strides = &strides_1d[0][0],
                .stride_row_len = NPY_MAXDIMS,
                .ndim = 1,
                .dimensions = &dim_1d,
                .out = dst_ptr,
                .out_strides = &out_st_1d,
                .size = (intptr_t)args->len * dim_1d,
                .backend_fn = NULL,
                .user_data = (void *)(intptr_t)typenum,
                .allow_out_alias = allow_alias,
            };
            hs->row_fn = cj_dispatch_resolve_tierb_1d(
                &sp->dag_dispatch, &ctx,
                numpy_crossjit_tierb_ensure_loaded,
                g_tierb_loader.compile_1d);
            if (hs->row_fn == NULL) {
                return 0;
            }
            per_iter_backup_bytes += hs->slice_bytes;
        }
        else if (sp->kind == NUMPY_LOOP_PLAN_SCALAR_BLAS_DAG && !sp->has_post_subscr_op) {
            char *dst_ptr = PyArray_BYTES(arr);
            npy_intp dst_kstride = 0;
            for (uint8_t d = 0; d < sp->dst_ndim; d++) {
                npy_intp dlen = PyArray_DIM(arr, d);
                npy_intp dstr = PyArray_STRIDE(arr, d);
                Py_ssize_t inv = sp->dst_idx_inv[d] >= 0 ? args->inv_values[sp->dst_idx_inv[d]] : 0;
                Py_ssize_t i0 = sp->dst_dims[d].index.iv_coeff * args->start + inv + sp->dst_dims[d].index.offset;
                Py_ssize_t i1 = sp->dst_dims[d].index.iv_coeff * last_iv + inv + sp->dst_dims[d].index.offset;
                if (sp->dst_dims[d].index.iv_coeff == 0) {
                    if (i0 < 0) i0 += dlen;
                    i1 = i0;
                }
                if (i0 < 0 || i0 >= dlen || i1 < 0 || i1 >= dlen) return 0;
                dst_ptr += i0 * dstr;
                dst_kstride += sp->dst_dims[d].index.iv_coeff * args->step * dstr;
            }
            if (dst_kstride == 0 && errmask != 0) return 0;
            hs->dst_ptr = dst_ptr;
            hs->dst_kstride = dst_kstride;
            hs->m_len = 1;
            hs->slice_bytes = (size_t)elem_bytes;
            for (uint8_t i = 0; i < sp->dag_input_count; i++) {
                const NumpyLoopDagInputPlan *ip = &sp->dag_inputs[i];
                if (ip->kind == PYJIT_LOOP_OPERAND_CONST) {
                    hs->blas_svals[i] = ip->const_val;
                }
                else if (ip->kind == PYJIT_LOOP_OPERAND_SCALAR_LOCAL) {
                    PyObject *sobj = args->extra_objs[ip->extra_slot];
                    if (sobj == NULL) return 0;
                    if (PyFloat_CheckExact(sobj)) hs->blas_svals[i] = PyFloat_AS_DOUBLE(sobj);
                    else if (Py_TYPE(sobj) == &PyDoubleArrType_Type) hs->blas_svals[i] = PyArrayScalar_VAL(sobj, Double);
                    else if (Py_TYPE(sobj) == &PyFloatArrType_Type) hs->blas_svals[i] = (double)PyArrayScalar_VAL(sobj, Float);
                    else if (PyLong_CheckExact(sobj)) {
                        hs->blas_svals[i] = PyLong_AsDouble(sobj);
                        if (PyErr_Occurred()) { PyErr_Clear(); return 0; }
                    }
                    else return 0;
                }
                else if (ip->kind == PYJIT_LOOP_OPERAND_SLICE) {
                    PyObject *aobj = args->extra_objs[ip->extra_slot];
                    if (aobj == NULL || !PyArray_CheckExact(aobj)) return 0;
                    PyArrayObject *a = (PyArrayObject *)aobj;
                    if (PyArray_TYPE(a) != typenum || !PyArray_ISNOTSWAPPED(a) ||
                        !PyArray_ISALIGNED(a) || PyArray_NDIM(a) != ip->ndim) {
                        return 0;
                    }
                    const char *vp = PyArray_BYTES(a);
                    npy_intp vlen = -1, vstr = 0, vks = 0;
                    for (uint8_t d = 0; d < ip->ndim; d++) {
                        const PyJitLoopSliceDim *sd = &ip->sdims[d];
                        npy_intp dlen = PyArray_DIM(a, d);
                        npy_intp dstr = PyArray_STRIDE(a, d);
                        if (sd->kind == PYJIT_SUBSCR_INDEX) {
                            Py_ssize_t inv = ip->idx_inv[d] >= 0 ? args->inv_values[ip->idx_inv[d]] : 0;
                            Py_ssize_t i0 = sd->index.iv_coeff * args->start + inv + sd->index.offset;
                            Py_ssize_t i1 = sd->index.iv_coeff * last_iv + inv + sd->index.offset;
                            if (sd->index.iv_coeff == 0) {
                                if (i0 < 0) i0 += dlen;
                                i1 = i0;
                            }
                            if (i0 < 0 || i0 >= dlen || i1 < 0 || i1 >= dlen) return 0;
                            vp += i0 * dstr;
                            vks += sd->index.iv_coeff * args->step * dstr;
                        }
                        else {
                            if (vlen >= 0) return 0;
                            if ((sd->has_start && sd->start.iv_coeff != 0) ||
                                (sd->has_stop && sd->stop.iv_coeff != 0) ||
                                (sd->has_step && sd->step.iv_coeff != 0)) {
                                return 0;
                            }
                            Py_ssize_t step = sd->has_step ?
                                (sd->step.offset + (ip->step_inv[d] >= 0 ? args->inv_values[ip->step_inv[d]] : 0)) : 1;
                            if (step == 0) return 0;
                            Py_ssize_t s0 = sd->has_start ?
                                (sd->start.offset + (ip->start_inv[d] >= 0 ? args->inv_values[ip->start_inv[d]] : 0)) :
                                (step > 0 ? 0 : dlen - 1);
                            Py_ssize_t s1 = sd->has_stop ?
                                (sd->stop.offset + (ip->stop_inv[d] >= 0 ? args->inv_values[ip->stop_inv[d]] : 0)) :
                                (step > 0 ? dlen : -dlen - 1);
                            Py_ssize_t slen = PySlice_AdjustIndices(dlen, &s0, &s1, step);
                            if (slen > 0) vp += s0 * dstr;
                            vlen = slen;
                            vstr = dstr * step;
                        }
                    }
                    if (vlen < 0) return 0;
                    hs->blas_vptrs[i] = vp;
                    hs->blas_vlens[i] = vlen;
                    hs->blas_vstrides[i] = vstr;
                    hs->blas_vkstrides[i] = vks;
                }
                else {
                    return 0;
                }
            }
            /* Validate dot node input lengths match once. */
            for (uint8_t n = 0; n < sp->dag_node_count; n++) {
                const CjKernelNode *kn = &sp->dag_nodes[n];
                if (kn->op == NUMPY_CJ_LOOP_OP_MATMUL_DOT) {
                    if (kn->left >= sp->dag_input_count || kn->right >= sp->dag_input_count ||
                        sp->dag_inputs[kn->left].kind != PYJIT_LOOP_OPERAND_SLICE ||
                        sp->dag_inputs[kn->right].kind != PYJIT_LOOP_OPERAND_SLICE ||
                        hs->blas_vlens[kn->left] != hs->blas_vlens[kn->right]) {
                        return 0;
                    }
                }
            }
            per_iter_backup_bytes += hs->slice_bytes;
        }
        else {
            return 0;
        }
    }

    Py_ssize_t block_iters = args->len;
    if (errmask != 0 && per_iter_backup_bytes > 0) {
        Py_ssize_t max_b = (Py_ssize_t)(65536 / per_iter_backup_bytes);
        if (max_b < 1) max_b = 1;
        if (max_b > 64) max_b = 64;
        if (block_iters > max_b) block_iters = max_b;
    }
    double stack_backup[512]; /* 4 KB */
    char *heap_backup = NULL;
    char *backup_buf = NULL;
    if (errmask != 0 && per_iter_backup_bytes > 0) {
        size_t total_backup = (size_t)block_iters * per_iter_backup_bytes;
        if (total_backup <= sizeof(stack_backup)) {
            backup_buf = (char *)stack_backup;
        }
        else {
            heap_backup = (char *)PyMem_Malloc(total_backup);
            if (heap_backup == NULL) return 0;
            backup_buf = heap_backup;
        }
    }

    char fp_barrier;
    Py_ssize_t k_done = 0;
    const void *cur_in[PYJIT_LOOP_MAX_DAG_INPUTS];
    while (k_done < args->len) {
        Py_ssize_t cur_k = args->len - k_done;
        if (cur_k > block_iters) cur_k = block_iters;

        if (backup_buf != NULL) {
            char *bp = backup_buf;
            for (uint8_t s = 0; s < lp->sub_count; s++) {
                HoistedSub *hs = &subs[s];
                if (hs->slice_bytes == 0) continue;
                for (Py_ssize_t bk = 0; bk < cur_k; bk++) {
                    const char *sp_ptr = hs->dst_ptr + (k_done + bk) * hs->dst_kstride;
                    if (hs->kind == NUMPY_LOOP_PLAN_SLICE_DAG) {
                        numpy_crossjit_copy_strided_to_packed(
                            bp, sp_ptr, hs->m_len, hs->dst_mstride, hs->elem_bytes);
                    }
                    else if (hs->typenum == NPY_DOUBLE) {
                        *(double *)bp = *(const double *)sp_ptr;
                    }
                    else {
                        *(float *)bp = *(const float *)sp_ptr;
                    }
                    bp += hs->slice_bytes;
                }
            }
        }

        if (errmask != 0) {
            npy_clear_floatstatus_barrier(&fp_barrier);
        }

        for (Py_ssize_t bk = 0; bk < cur_k; bk++) {
            Py_ssize_t k = k_done + bk;
            for (uint8_t s = 0; s < lp->sub_count; s++) {
                HoistedSub *hs = &subs[s];
                if (hs->kind == NUMPY_LOOP_PLAN_SLICE_DAG) {
                    if (hs->m_len == 0) continue;
                    for (uint8_t i = 0; i < hs->input_count; i++) {
                        cur_in[i] = (const char *)hs->dag_data[i] + k * hs->dag_kstrides[i];
                    }
                    hs->row_fn(
                        cur_in, hs->dag_mstrides,
                        hs->dst_ptr + k * hs->dst_kstride,
                        (intptr_t)hs->dst_mstride, (intptr_t)hs->m_len);
                    crossjit_stats.v4_tierb_exec_hit++;
                }
                else {
                    NumpyCrossJitLoopState *sp = lp->sub_plans[s];
                    double svals[PYJIT_LOOP_MAX_DAG_INPUTS + PYJIT_LOOP_MAX_DAG_NODES];
                    for (uint8_t i = 0; i < hs->input_count; i++) {
                        svals[i] = hs->blas_svals[i];
                    }
                    for (uint8_t n = 0; n < sp->dag_node_count; n++) {
                        const CjKernelNode *kn = &sp->dag_nodes[n];
                        if (kn->op == NUMPY_CJ_LOOP_OP_MATMUL_DOT) {
                            npy_intp klen = hs->blas_vlens[kn->left];
                            const char *pa = hs->blas_vptrs[kn->left] + k * hs->blas_vkstrides[kn->left];
                            const char *pb = hs->blas_vptrs[kn->right] + k * hs->blas_vkstrides[kn->right];
                            npy_intp sa = hs->blas_vstrides[kn->left];
                            npy_intp sb = hs->blas_vstrides[kn->right];
                            double acc = 0.0;
                            if (klen > 0) {
#if defined(HAVE_CBLAS)
                                if (klen >= 64 && sa > 0 && sb > 0 &&
                                    (sa % hs->elem_bytes) == 0 && (sb % hs->elem_bytes) == 0) {
                                    CBLAS_INT inca = (CBLAS_INT)(sa / hs->elem_bytes);
                                    CBLAS_INT incb = (CBLAS_INT)(sb / hs->elem_bytes);
                                    if (hs->typenum == NPY_DOUBLE) {
                                        acc = CBLAS_FUNC(cblas_ddot)(
                                            (CBLAS_INT)klen, (const double *)pa, inca,
                                            (const double *)pb, incb);
                                    }
                                    else {
                                        acc = (double)CBLAS_FUNC(cblas_sdot)(
                                            (CBLAS_INT)klen, (const float *)pa, inca,
                                            (const float *)pb, incb);
                                    }
#if NPY_BLAS_CHECK_FPE_SUPPORT
                                    if (!npy_blas_supports_fpe()) {
                                        npy_clear_floatstatus_barrier(&fp_barrier);
                                    }
#endif
                                }
                                else
#endif
                                if (hs->typenum == NPY_DOUBLE) {
                                    if (sa == (npy_intp)sizeof(double) && sb == (npy_intp)sizeof(double)) {
                                        const double *da = (const double *)pa;
                                        const double *db = (const double *)pb;
                                        for (npy_intp t = 0; t < klen; t++) acc += da[t] * db[t];
                                    }
                                    else {
                                        for (npy_intp t = 0; t < klen; t++) {
                                            acc += (*(const double *)(pa + t * sa)) *
                                                   (*(const double *)(pb + t * sb));
                                        }
                                    }
                                }
                                else {
                                    float accf = 0.0f;
                                    if (sa == (npy_intp)sizeof(float) && sb == (npy_intp)sizeof(float)) {
                                        const float *fa = (const float *)pa;
                                        const float *fb = (const float *)pb;
                                        for (npy_intp t = 0; t < klen; t++) accf += fa[t] * fb[t];
                                    }
                                    else {
                                        for (npy_intp t = 0; t < klen; t++) {
                                            accf += (*(const float *)(pa + t * sa)) *
                                                    (*(const float *)(pb + t * sb));
                                        }
                                    }
                                    acc = (double)accf;
                                }
                            }
                            svals[kn->output] = acc;
                        }
                        else {
                            double lv = svals[kn->left], rv = svals[kn->right];
                            if (hs->typenum == NPY_FLOAT) {
                                float lf = (float)lv, rf = (float)rv, of = 0.0f;
                                if (kn->op == CJ_OP_ADD) of = lf + rf;
                                else if (kn->op == CJ_OP_SUBTRACT) of = lf - rf;
                                else if (kn->op == CJ_OP_MULTIPLY) of = lf * rf;
                                else if (kn->op == CJ_OP_TRUE_DIVIDE) of = lf / rf;
                                else if (kn->op == CJ_OP_NEGATIVE) of = -lf;
                                svals[kn->output] = (double)of;
                            }
                            else {
                                double ov = 0.0;
                                if (kn->op == CJ_OP_ADD) ov = lv + rv;
                                else if (kn->op == CJ_OP_SUBTRACT) ov = lv - rv;
                                else if (kn->op == CJ_OP_MULTIPLY) ov = lv * rv;
                                else if (kn->op == CJ_OP_TRUE_DIVIDE) ov = lv / rv;
                                else if (kn->op == CJ_OP_NEGATIVE) ov = -lv;
                                svals[kn->output] = ov;
                            }
                        }
                    }
                    double final_val = svals[sp->dag_output_slot];
                    char *dst_elem = hs->dst_ptr + k * hs->dst_kstride;
                    if (hs->typenum == NPY_DOUBLE) *(double *)dst_elem = final_val;
                    else *(float *)dst_elem = (float)final_val;
                }
            }
        }

        if (errmask != 0 && npy_get_floatstatus_barrier(&fp_barrier) != 0) {
            if (backup_buf != NULL) {
                const char *bp = backup_buf;
                for (uint8_t s = 0; s < lp->sub_count; s++) {
                    HoistedSub *hs = &subs[s];
                    if (hs->slice_bytes == 0) continue;
                    for (Py_ssize_t bk = 0; bk < cur_k; bk++) {
                        char *sp_ptr = hs->dst_ptr + (k_done + bk) * hs->dst_kstride;
                        if (hs->kind == NUMPY_LOOP_PLAN_SLICE_DAG) {
                            numpy_crossjit_copy_packed_to_strided(
                                sp_ptr, bp, hs->m_len, hs->dst_mstride, hs->elem_bytes);
                        }
                        else if (hs->typenum == NPY_DOUBLE) {
                            *(double *)sp_ptr = *(const double *)bp;
                        }
                        else {
                            *(float *)sp_ptr = *(const float *)bp;
                        }
                        bp += hs->slice_bytes;
                    }
                }
            }
            PyMem_Free(heap_backup);
            *args->completed = k_done;
            return -1;
        }
        k_done += cur_k;
    }

    PyMem_Free(heap_backup);
    *args->completed = args->len;
    crossjit_stats.v4_loop_lifted_exec_hit++;
    return 1;
}

static PyJitResult
numpy_crossjit_run_counted_loop(NumpyCrossJitLoopState *lp,
                                const PyJitLoopExecCtx *args)
{
    if (lp == NULL || args == NULL ||
        args->container == NULL ||
        args->completed == NULL || !PyArray_CheckExact(args->container)) {
        return PYJIT_RESULT_MISS;
    }
    *args->completed = 0;
    if (args->len <= 0) {
        return PYJIT_RESULT_HIT;
    }
    if (lp->kind == NUMPY_LOOP_PLAN_MULTI_STMT) {
        int hoisted = numpy_crossjit_run_multi_stmt_hoisted(lp, args);
        if (hoisted == 1) {
            return PYJIT_RESULT_HIT;
        }
        if (hoisted < 0) {
            return PYJIT_RESULT_MISS;
        }
        for (Py_ssize_t iter = 0; iter < args->len; iter++) {
            Py_ssize_t sub_completed = 0;
            PyJitLoopExecCtx step_ctx = *args;
            step_ctx.start = args->start + iter * args->step;
            step_ctx.len = 1;
            step_ctx.completed = &sub_completed;
            for (uint8_t s = 0; s < lp->sub_count; s++) {
                NumpyCrossJitLoopState *sp = lp->sub_plans[s];
                if (sp->dst_extra_slot >= 0 && args->extra_objs[sp->dst_extra_slot] != NULL) {
                    step_ctx.container = args->extra_objs[sp->dst_extra_slot];
                }
                else {
                    step_ctx.container = args->container;
                }
                PyJitResult r = numpy_crossjit_run_counted_loop(sp, &step_ctx);
                if (r != PYJIT_RESULT_HIT) {
                    *args->completed = iter;
                    return r;
                }
            }
        }
        *args->completed = args->len;
        crossjit_stats.v4_loop_lifted_exec_hit++;
        return PYJIT_RESULT_HIT;
    }
    PyObject *dst_obj = (lp->dst_extra_slot >= 0 && args->extra_objs[lp->dst_extra_slot] != NULL) ?
        args->extra_objs[lp->dst_extra_slot] : args->container;
    if (!PyArray_CheckExact(dst_obj)) {
        return PYJIT_RESULT_MISS;
    }
    PyArrayObject *arr = (PyArrayObject *)dst_obj;
    int typenum = PyArray_TYPE(arr);
    if (lp->builtin_ufunc_mask != 0 &&
        !numpy_crossjit_verify_builtin_mask(lp->builtin_ufunc_mask, typenum)) {
        return PYJIT_RESULT_MISS;
    }
    if (lp->kind == NUMPY_LOOP_PLAN_SCALAR_BLAS_DAG) {
        if (!PyArray_ISWRITEABLE(arr) || !PyArray_ISNOTSWAPPED(arr) ||
            !PyArray_ISALIGNED(arr) ||
            (typenum != NPY_DOUBLE && typenum != NPY_FLOAT) ||
            PyArray_NDIM(arr) != lp->dst_ndim) {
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
        npy_intp itemsize = (typenum == NPY_DOUBLE) ? (npy_intp)sizeof(double) : (npy_intp)sizeof(float);

        /* Pre-validate all extra arrays/scalars ONCE outside the counted loop. */
        PyArrayObject *in_arrs[PYJIT_LOOP_MAX_DAG_INPUTS] = {0};
        PyArrayObject *bound_arrs[PYJIT_LOOP_MAX_DAG_INPUTS] = {0};
        PyArrayObject *ind_arrs[PYJIT_LOOP_MAX_DAG_INPUTS] = {0};
        double in_scalars[PYJIT_LOOP_MAX_DAG_INPUTS] = {0};
        for (uint8_t i = 0; i < lp->dag_input_count; i++) {
            const NumpyLoopDagInputPlan *ip = &lp->dag_inputs[i];
            if (ip->kind == PYJIT_LOOP_OPERAND_CONST) {
                in_scalars[i] = ip->const_val;
            }
            else if (ip->kind == PYJIT_LOOP_OPERAND_SCALAR_LOCAL) {
                PyObject *sobj = args->extra_objs[ip->extra_slot];
                if (sobj == NULL) return PYJIT_RESULT_MISS;
                if (PyFloat_CheckExact(sobj)) in_scalars[i] = PyFloat_AS_DOUBLE(sobj);
                else if (Py_TYPE(sobj) == &PyDoubleArrType_Type) in_scalars[i] = PyArrayScalar_VAL(sobj, Double);
                else if (Py_TYPE(sobj) == &PyFloatArrType_Type) in_scalars[i] = (double)PyArrayScalar_VAL(sobj, Float);
                else if (PyLong_CheckExact(sobj)) {
                    in_scalars[i] = PyLong_AsDouble(sobj);
                    if (PyErr_Occurred()) { PyErr_Clear(); return PYJIT_RESULT_MISS; }
                }
                else return PYJIT_RESULT_MISS;
            }
            else {
                PyObject *aobj = args->extra_objs[ip->extra_slot];
                if (aobj == NULL || !PyArray_CheckExact(aobj)) return PYJIT_RESULT_MISS;
                PyArrayObject *a = (PyArrayObject *)aobj;
                if (PyArray_TYPE(a) != typenum || !PyArray_ISNOTSWAPPED(a) ||
                    !PyArray_ISALIGNED(a) || PyArray_NDIM(a) != ip->ndim) {
                    return PYJIT_RESULT_MISS;
                }
                in_arrs[i] = a;
                if (ip->kind == PYJIT_LOOP_OPERAND_INDIRECT_SLICE ||
                    ip->kind == PYJIT_LOOP_OPERAND_GATHER) {
                    PyObject *bobj = args->extra_objs[ip->bound_extra_slot];
                    if (bobj == NULL || !PyArray_CheckExact(bobj)) return PYJIT_RESULT_MISS;
                    PyArrayObject *ba = (PyArrayObject *)bobj;
                    int btype = PyArray_TYPE(ba);
                    if ((btype != NPY_INT32 && btype != NPY_INT64 &&
                         btype != NPY_UINT32 && btype != NPY_UINT64) ||
                        !PyArray_ISNOTSWAPPED(ba) || !PyArray_ISALIGNED(ba) ||
                        PyArray_NDIM(ba) != 1) {
                        return PYJIT_RESULT_MISS;
                    }
                    bound_arrs[i] = ba;
                    if (ip->kind == PYJIT_LOOP_OPERAND_GATHER) {
                        PyObject *iobj = args->extra_objs[ip->ind_extra_slot];
                        if (iobj == NULL || !PyArray_CheckExact(iobj)) return PYJIT_RESULT_MISS;
                        PyArrayObject *ia = (PyArrayObject *)iobj;
                        int itype = PyArray_TYPE(ia);
                        if ((itype != NPY_INT32 && itype != NPY_INT64 &&
                             itype != NPY_UINT32 && itype != NPY_UINT64) ||
                            !PyArray_ISNOTSWAPPED(ia) || !PyArray_ISALIGNED(ia) ||
                            PyArray_NDIM(ia) != 1) {
                            return PYJIT_RESULT_MISS;
                        }
                        ind_arrs[i] = ia;
                    }
                }
            }
        }

        const char *dst_base = PyArray_BYTES(arr);
        const npy_intp *dst_arr_dims = PyArray_DIMS(arr);
        const npy_intp *dst_arr_strides = PyArray_STRIDES(arr);
        char fp_barrier;
        char *blk_dst_ptrs[64];
        double blk_old_vals[64];

        for (Py_ssize_t blk_start = 0; blk_start < args->len; blk_start += 64) {
            Py_ssize_t blk_end = blk_start + 64;
            if (blk_end > args->len) blk_end = args->len;
            Py_ssize_t blk_written = 0;
            int blk_miss = 0;
            if (errmask != 0) {
                npy_clear_floatstatus_barrier(&fp_barrier);
            }
            for (Py_ssize_t iter = blk_start; iter < blk_end; iter++) {
                Py_ssize_t iv = args->start + iter * args->step;

                /* Resolve scalar destination element pointer. */
                char *dst_elem = (char *)dst_base;
                for (uint8_t d = 0; d < lp->dst_ndim; d++) {
                    Py_ssize_t inv = lp->dst_idx_inv[d] >= 0 ? args->inv_values[lp->dst_idx_inv[d]] : 0;
                    Py_ssize_t idx = lp->dst_dims[d].index.iv_coeff * iv + inv + lp->dst_dims[d].index.offset;
                    if (idx < 0) idx += dst_arr_dims[d];
                    if (idx < 0 || idx >= dst_arr_dims[d]) {
                        blk_miss = 1;
                        break;
                    }
                    dst_elem += idx * dst_arr_strides[d];
                }
                if (blk_miss) break;

                /* Resolve all DAG leaf inputs (scalars and 1D vector slices). */
                double svals[PYJIT_LOOP_MAX_DAG_INPUTS + PYJIT_LOOP_MAX_DAG_NODES];
                const char *vptrs[PYJIT_LOOP_MAX_DAG_INPUTS];
                npy_intp vlens[PYJIT_LOOP_MAX_DAG_INPUTS];
                npy_intp vstrides[PYJIT_LOOP_MAX_DAG_INPUTS];
                const char *gind_ptrs[PYJIT_LOOP_MAX_DAG_INPUTS];
                npy_intp gind_strides[PYJIT_LOOP_MAX_DAG_INPUTS];
                npy_intp gdata_lens[PYJIT_LOOP_MAX_DAG_INPUTS];
                uint8_t gind_is_i32[PYJIT_LOOP_MAX_DAG_INPUTS];

                for (uint8_t i = 0; i < lp->dag_input_count && !blk_miss; i++) {
                    const NumpyLoopDagInputPlan *ip = &lp->dag_inputs[i];
                    if (ip->kind == PYJIT_LOOP_OPERAND_CONST ||
                        ip->kind == PYJIT_LOOP_OPERAND_SCALAR_LOCAL) {
                        svals[i] = in_scalars[i];
                    }
                    else if (ip->kind == PYJIT_LOOP_OPERAND_INDIRECT_SLICE ||
                             ip->kind == PYJIT_LOOP_OPERAND_GATHER) {
                        PyArrayObject *ba = bound_arrs[i];
                        npy_intp blen = PyArray_DIM(ba, 0);
                        npy_intp bstr = PyArray_STRIDE(ba, 0);
                        Py_ssize_t bi0 = ip->bound_start.iv_coeff * iv +
                            (ip->bound_start_inv >= 0 ? args->inv_values[ip->bound_start_inv] : 0) +
                            ip->bound_start.offset;
                        Py_ssize_t bi1 = ip->bound_stop.iv_coeff * iv +
                            (ip->bound_stop_inv >= 0 ? args->inv_values[ip->bound_stop_inv] : 0) +
                            ip->bound_stop.offset;
                        if (bi0 < 0) bi0 += blen;
                        if (bi1 < 0) bi1 += blen;
                        if (bi0 < 0 || bi0 >= blen || bi1 < 0 || bi1 >= blen) {
                            blk_miss = 1;
                            break;
                        }
                        const char *bp0 = PyArray_BYTES(ba) + bi0 * bstr;
                        const char *bp1 = PyArray_BYTES(ba) + bi1 * bstr;
                        int btype = PyArray_TYPE(ba);
                        int64_t r0 = (btype == NPY_INT32) ? (int64_t)(*(const int32_t *)bp0) :
                                     (btype == NPY_UINT32) ? (int64_t)(*(const uint32_t *)bp0) :
                                     (btype == NPY_UINT64) ? (int64_t)(*(const uint64_t *)bp0) :
                                     *(const int64_t *)bp0;
                        int64_t r1 = (btype == NPY_INT32) ? (int64_t)(*(const int32_t *)bp1) :
                                     (btype == NPY_UINT32) ? (int64_t)(*(const uint32_t *)bp1) :
                                     (btype == NPY_UINT64) ? (int64_t)(*(const uint64_t *)bp1) :
                                     *(const int64_t *)bp1;
                        PyArrayObject *a = in_arrs[i];
                        if (ip->kind == PYJIT_LOOP_OPERAND_INDIRECT_SLICE) {
                            npy_intp dlen = PyArray_DIM(a, 0);
                            Py_ssize_t s0 = (Py_ssize_t)r0, s1 = (Py_ssize_t)r1;
                            npy_intp slen = (s0 >= 0 && s1 >= s0 && s1 <= dlen) ?
                                (s1 - s0) : PySlice_AdjustIndices(dlen, &s0, &s1, 1);
                            vptrs[i] = PyArray_BYTES(a) + (slen > 0 ? s0 * PyArray_STRIDE(a, 0) : 0);
                            vlens[i] = slen;
                            vstrides[i] = PyArray_STRIDE(a, 0);
                        }
                        else {
                            PyArrayObject *ia = ind_arrs[i];
                            npy_intp ilen = PyArray_DIM(ia, 0);
                            Py_ssize_t s0 = (Py_ssize_t)r0, s1 = (Py_ssize_t)r1;
                            npy_intp slen = (s0 >= 0 && s1 >= s0 && s1 <= ilen) ?
                                (s1 - s0) : PySlice_AdjustIndices(ilen, &s0, &s1, 1);
                            vptrs[i] = PyArray_BYTES(a);
                            vlens[i] = slen;
                            vstrides[i] = PyArray_STRIDE(a, 0);
                            gind_ptrs[i] = PyArray_BYTES(ia) + (slen > 0 ? s0 * PyArray_STRIDE(ia, 0) : 0);
                            gind_strides[i] = PyArray_STRIDE(ia, 0);
                            gdata_lens[i] = PyArray_DIM(a, 0);
                            int itype = PyArray_TYPE(ia);
                            gind_is_i32[i] = (itype == NPY_INT32) ? 1 :
                                             (itype == NPY_UINT32) ? 2 :
                                             (itype == NPY_UINT64) ? 3 : 0;
                        }
                    }
                    else if (ip->kind == PYJIT_LOOP_OPERAND_SUBSCR) {
                        PyArrayObject *a = in_arrs[i];
                        const char *p = PyArray_BYTES(a);
                        for (uint8_t d = 0; d < ip->ndim; d++) {
                            Py_ssize_t inv = ip->idx_inv[d] >= 0 ? args->inv_values[ip->idx_inv[d]] : 0;
                            Py_ssize_t idx = ip->idx[d].iv_coeff * iv + inv + ip->idx[d].offset;
                            npy_intp dlen = PyArray_DIM(a, d);
                            if (idx < 0) idx += dlen;
                            if (idx < 0 || idx >= dlen) {
                                blk_miss = 1;
                                break;
                            }
                            p += idx * PyArray_STRIDE(a, d);
                        }
                        if (blk_miss) break;
                        svals[i] = (typenum == NPY_DOUBLE) ? *(const double *)p : (double)(*(const float *)p);
                    }
                    else {
                        /* PYJIT_LOOP_OPERAND_SLICE: resolve 1D vector slice (0 Python objects). */
                        PyArrayObject *a = in_arrs[i];
                        const char *vp = PyArray_BYTES(a);
                        npy_intp vlen = -1, vstr = 0;
                        for (uint8_t d = 0; d < ip->ndim; d++) {
                            const PyJitLoopSliceDim *sd = &ip->sdims[d];
                            npy_intp dlen = PyArray_DIM(a, d);
                            npy_intp dstr = PyArray_STRIDE(a, d);
                            if (sd->kind == PYJIT_SUBSCR_INDEX) {
                                Py_ssize_t inv = ip->idx_inv[d] >= 0 ? args->inv_values[ip->idx_inv[d]] : 0;
                                Py_ssize_t idx = sd->index.iv_coeff * iv + inv + sd->index.offset;
                                if (idx < 0) idx += dlen;
                                if (idx < 0 || idx >= dlen) {
                                    blk_miss = 1;
                                    break;
                                }
                                vp += idx * dstr;
                            }
                            else {
                                if (vlen >= 0) {
                                    blk_miss = 1;
                                    break;
                                }
                                Py_ssize_t step = sd->has_step ?
                                    (sd->step.iv_coeff * iv +
                                     (ip->step_inv[d] >= 0 ? args->inv_values[ip->step_inv[d]] : 0) +
                                     sd->step.offset) : 1;
                                if (step == 0) {
                                    blk_miss = 1;
                                    break;
                                }
                                Py_ssize_t s0 = sd->has_start ?
                                    (sd->start.iv_coeff * iv +
                                     (ip->start_inv[d] >= 0 ? args->inv_values[ip->start_inv[d]] : 0) +
                                     sd->start.offset) :
                                    (step > 0 ? 0 : dlen - 1);
                                Py_ssize_t s1 = sd->has_stop ?
                                    (sd->stop.iv_coeff * iv +
                                     (ip->stop_inv[d] >= 0 ? args->inv_values[ip->stop_inv[d]] : 0) +
                                     sd->stop.offset) :
                                    (step > 0 ? dlen : -dlen - 1);
                                Py_ssize_t slen = (step == 1 && s0 >= 0 && s1 >= s0 && s1 <= dlen) ?
                                    (s1 - s0) : PySlice_AdjustIndices(dlen, &s0, &s1, step);
                                if (slen > 0) vp += s0 * dstr;
                                vlen = slen;
                                vstr = dstr * step;
                            }
                        }
                        if (blk_miss || vlen < 0) {
                            blk_miss = 1;
                            break;
                        }
                        vptrs[i] = vp;
                        vlens[i] = vlen;
                        vstrides[i] = vstr;
                    }
                }
                if (blk_miss) break;

                for (uint8_t n = 0; n < lp->dag_node_count && !blk_miss; n++) {
                    const CjKernelNode *kn = &lp->dag_nodes[n];
                    if (kn->op == NUMPY_CJ_LOOP_OP_MATMUL_DOT) {
                        if (kn->left >= lp->dag_input_count || kn->right >= lp->dag_input_count) {
                            blk_miss = 1;
                            break;
                        }
                        PyJitLoopOperandKind lk = lp->dag_inputs[kn->left].kind;
                        PyJitLoopOperandKind rk = lp->dag_inputs[kn->right].kind;
                        int l_is_vec = (lk == PYJIT_LOOP_OPERAND_SLICE || lk == PYJIT_LOOP_OPERAND_INDIRECT_SLICE);
                        int r_is_vec = (rk == PYJIT_LOOP_OPERAND_SLICE || rk == PYJIT_LOOP_OPERAND_INDIRECT_SLICE);
                        int l_is_gath = (lk == PYJIT_LOOP_OPERAND_GATHER);
                        int r_is_gath = (rk == PYJIT_LOOP_OPERAND_GATHER);
                        if (!((l_is_vec && r_is_vec) || (l_is_vec && r_is_gath) || (l_is_gath && r_is_vec))) {
                            blk_miss = 1;
                            break;
                        }
                        npy_intp klen = vlens[kn->left];
                        if (klen != vlens[kn->right]) {
                            blk_miss = 1;
                            break;
                        }
                        double acc = 0.0;
                        if (l_is_gath || r_is_gath) {
                            uint8_t vi = l_is_vec ? kn->left : kn->right;
                            uint8_t gi = l_is_gath ? kn->left : kn->right;
                            const char *pv = vptrs[vi];
                            npy_intp sv = vstrides[vi];
                            const char *px = vptrs[gi];
                            npy_intp sx = vstrides[gi];
                            const char *pi = gind_ptrs[gi];
                            npy_intp si = gind_strides[gi];
                            npy_intp xlen = gdata_lens[gi];
                            uint8_t ikind = gind_is_i32[gi]; /* 0=i64, 1=i32, 2=u32, 3=u64 */
                            npy_intp isz = (ikind == 1 || ikind == 2) ? (npy_intp)4 : (npy_intp)8;
                            if (typenum == NPY_DOUBLE &&
                                sv == (npy_intp)sizeof(double) &&
                                sx == (npy_intp)sizeof(double) &&
                                si == isz) {
                                const double *dv = (const double *)pv;
                                const double *dx = (const double *)px;
                                if (ikind == 2) {
                                    const uint32_t *ic = (const uint32_t *)pi;
                                    for (npy_intp t = 0; t < klen; t++) {
                                        uint64_t c = (uint64_t)ic[t];
                                        if (c >= (uint64_t)xlen) { blk_miss = 1; break; }
                                        acc += dv[t] * dx[c];
                                    }
                                }
                                else if (ikind == 1) {
                                    const int32_t *ic = (const int32_t *)pi;
                                    for (npy_intp t = 0; t < klen; t++) {
                                        int64_t c = (int64_t)ic[t];
                                        if (c < 0) c += xlen;
                                        if ((uint64_t)c >= (uint64_t)xlen) { blk_miss = 1; break; }
                                        acc += dv[t] * dx[c];
                                    }
                                }
                                else if (ikind == 3) {
                                    const uint64_t *ic = (const uint64_t *)pi;
                                    for (npy_intp t = 0; t < klen; t++) {
                                        uint64_t c = ic[t];
                                        if (c >= (uint64_t)xlen) { blk_miss = 1; break; }
                                        acc += dv[t] * dx[c];
                                    }
                                }
                                else {
                                    const int64_t *ic = (const int64_t *)pi;
                                    for (npy_intp t = 0; t < klen; t++) {
                                        int64_t c = ic[t];
                                        if (c < 0) c += xlen;
                                        if ((uint64_t)c >= (uint64_t)xlen) { blk_miss = 1; break; }
                                        acc += dv[t] * dx[c];
                                    }
                                }
                            }
                            else {
                                float accf = 0.0f;
                                for (npy_intp t = 0; t < klen; t++) {
                                    const char *ip_t = pi + t * si;
                                    int64_t c;
                                    if (ikind == 2) c = (int64_t)(*(const uint32_t *)ip_t);
                                    else if (ikind == 1) c = (int64_t)(*(const int32_t *)ip_t);
                                    else if (ikind == 3) {
                                        uint64_t uc = *(const uint64_t *)ip_t;
                                        if (uc >= (uint64_t)xlen) { blk_miss = 1; break; }
                                        c = (int64_t)uc;
                                    }
                                    else c = *(const int64_t *)ip_t;
                                    if (ikind <= 1 && c < 0) c += xlen;
                                    if ((uint64_t)c >= (uint64_t)xlen) { blk_miss = 1; break; }
                                    if (typenum == NPY_DOUBLE) {
                                        acc += (*(const double *)(pv + t * sv)) *
                                               (*(const double *)(px + c * sx));
                                    }
                                    else {
                                        accf += (*(const float *)(pv + t * sv)) *
                                                (*(const float *)(px + c * sx));
                                    }
                                }
                                if (typenum == NPY_FLOAT) acc = (double)accf;
                            }
                            if (blk_miss) break;
                            svals[kn->output] = acc;
                            continue;
                        }
                        const char *pa = vptrs[kn->left];
                        const char *pb = vptrs[kn->right];
                        npy_intp sa = vstrides[kn->left];
                        npy_intp sb = vstrides[kn->right];
                        if (klen > 0) {
#if defined(HAVE_CBLAS)
                            if (klen >= 64 && sa > 0 && sb > 0 &&
                                (sa % itemsize) == 0 && (sb % itemsize) == 0) {
                                CBLAS_INT inca = (CBLAS_INT)(sa / itemsize);
                                CBLAS_INT incb = (CBLAS_INT)(sb / itemsize);
                                if (typenum == NPY_DOUBLE) {
                                    acc = CBLAS_FUNC(cblas_ddot)(
                                        (CBLAS_INT)klen, (const double *)pa, inca,
                                        (const double *)pb, incb);
                                }
                                else {
                                    acc = (double)CBLAS_FUNC(cblas_sdot)(
                                        (CBLAS_INT)klen, (const float *)pa, inca,
                                        (const float *)pb, incb);
                                }
#if NPY_BLAS_CHECK_FPE_SUPPORT
                                if (!npy_blas_supports_fpe()) {
                                    npy_clear_floatstatus_barrier(&fp_barrier);
                                }
#endif
                            }
                            else
#endif
                            if (typenum == NPY_DOUBLE) {
                                if (sa == (npy_intp)sizeof(double) && sb == (npy_intp)sizeof(double)) {
                                    const double *da = (const double *)pa;
                                    const double *db = (const double *)pb;
                                    for (npy_intp t = 0; t < klen; t++) acc += da[t] * db[t];
                                }
                                else {
                                    for (npy_intp t = 0; t < klen; t++) {
                                        acc += (*(const double *)(pa + t * sa)) *
                                               (*(const double *)(pb + t * sb));
                                    }
                                }
                            }
                            else {
                                float accf = 0.0f;
                                if (sa == (npy_intp)sizeof(float) && sb == (npy_intp)sizeof(float)) {
                                    const float *fa = (const float *)pa;
                                    const float *fb = (const float *)pb;
                                    for (npy_intp t = 0; t < klen; t++) accf += fa[t] * fb[t];
                                }
                                else {
                                    for (npy_intp t = 0; t < klen; t++) {
                                        accf += (*(const float *)(pa + t * sa)) *
                                                (*(const float *)(pb + t * sb));
                                    }
                                }
                                acc = (double)accf;
                            }
                        }
                        svals[kn->output] = acc;
                    }
                    else {
                        double lv = svals[kn->left];
                        double rv = svals[kn->right];
                        if (typenum == NPY_FLOAT) {
                            float lf = (float)lv, rf = (float)rv, of = 0.0f;
                            if (kn->op == CJ_OP_ADD) of = lf + rf;
                            else if (kn->op == CJ_OP_SUBTRACT) of = lf - rf;
                            else if (kn->op == CJ_OP_MULTIPLY) of = lf * rf;
                            else if (kn->op == CJ_OP_TRUE_DIVIDE) of = lf / rf;
                            else if (kn->op == CJ_OP_NEGATIVE) of = -lf;
                            else { blk_miss = 1; break; }
                            svals[kn->output] = (double)of;
                        }
                        else {
                            double ov = 0.0;
                            if (kn->op == CJ_OP_ADD) ov = lv + rv;
                            else if (kn->op == CJ_OP_SUBTRACT) ov = lv - rv;
                            else if (kn->op == CJ_OP_MULTIPLY) ov = lv * rv;
                            else if (kn->op == CJ_OP_TRUE_DIVIDE) ov = lv / rv;
                            else if (kn->op == CJ_OP_NEGATIVE) ov = -lv;
                            else { blk_miss = 1; break; }
                            svals[kn->output] = ov;
                        }
                    }
                }
                if (blk_miss) break;

                double final_val = svals[lp->dag_output_slot];
                if (lp->has_post_subscr_op) {
                    double rhs_val = lp->post_rhs_const;
                    if (!lp->post_rhs_is_const) {
                        if (PyArray_NDIM(arr) != lp->post_rhs_ndim) {
                            blk_miss = 1;
                            break;
                        }
                        const char *rp = PyArray_BYTES(arr);
                        for (uint8_t d = 0; d < lp->post_rhs_ndim; d++) {
                            npy_intp dlen = PyArray_DIM(arr, d);
                            Py_ssize_t inv = lp->post_rhs_inv[d] >= 0 ? args->inv_values[lp->post_rhs_inv[d]] : 0;
                            Py_ssize_t idx = lp->post_rhs_idx[d].iv_coeff * iv + inv + lp->post_rhs_idx[d].offset;
                            if (idx < 0) idx += dlen;
                            if (idx < 0 || idx >= dlen) {
                                blk_miss = 1;
                                break;
                            }
                            rp += idx * PyArray_STRIDE(arr, d);
                        }
                        if (blk_miss) break;
                        rhs_val = (typenum == NPY_DOUBLE) ? *(const double *)rp : (double)(*(const float *)rp);
                    }
                    if (typenum == NPY_FLOAT) {
                        float lf = (float)final_val, rf = (float)rhs_val;
                        if (lp->post_op == CJ_OP_ADD) final_val = (double)(lf + rf);
                        else if (lp->post_op == CJ_OP_SUBTRACT) final_val = (double)(lf - rf);
                        else if (lp->post_op == CJ_OP_MULTIPLY) final_val = (double)(lf * rf);
                        else if (lp->post_op == CJ_OP_TRUE_DIVIDE) final_val = (double)(lf / rf);
                        else { blk_miss = 1; break; }
                    }
                    else {
                        if (lp->post_op == CJ_OP_ADD) final_val = final_val + rhs_val;
                        else if (lp->post_op == CJ_OP_SUBTRACT) final_val = final_val - rhs_val;
                        else if (lp->post_op == CJ_OP_MULTIPLY) final_val = final_val * rhs_val;
                        else if (lp->post_op == CJ_OP_TRUE_DIVIDE) final_val = final_val / rhs_val;
                        else { blk_miss = 1; break; }
                    }
                }
                if (errmask != 0) {
                    blk_dst_ptrs[blk_written] = dst_elem;
                    blk_old_vals[blk_written] = (typenum == NPY_DOUBLE) ?
                        *(const double *)dst_elem : (double)(*(const float *)dst_elem);
                    blk_written++;
                }
                if (typenum == NPY_DOUBLE) {
                    *(double *)dst_elem = final_val;
                }
                else {
                    *(float *)dst_elem = (float)final_val;
                }
            }
            if (blk_miss || (errmask != 0 && npy_get_floatstatus_barrier(&fp_barrier) != 0)) {
                for (Py_ssize_t r = blk_written - 1; r >= 0; r--) {
                    if (typenum == NPY_DOUBLE) {
                        *(double *)blk_dst_ptrs[r] = blk_old_vals[r];
                    }
                    else {
                        *(float *)blk_dst_ptrs[r] = (float)blk_old_vals[r];
                    }
                }
                *args->completed = blk_start;
                return PYJIT_RESULT_MISS;
            }
        }
        *args->completed = args->len;
        crossjit_stats.v4_loop_lifted_exec_hit++;
        return PYJIT_RESULT_HIT;
    }
    if (lp->kind == NUMPY_LOOP_PLAN_SLICE_DAG) {
        if (!PyArray_ISWRITEABLE(arr) || !PyArray_ISNOTSWAPPED(arr) ||
            !PyArray_ISALIGNED(arr)) {
            return PYJIT_RESULT_MISS;
        }
        npy_intp elem_bytes = 0;
        int dtype_kind = cj_typenum_to_dtype_kind(typenum, &elem_bytes);
        if (dtype_kind < 0 || (typenum != NPY_DOUBLE && typenum != NPY_FLOAT)) {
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
        npy_intp dst_kstride = 0;
        npy_intp dst_mstride = 0;
        Py_ssize_t last_iv = args->start + (args->len - 1) * args->step;
        for (uint8_t d = 0; d < lp->dst_ndim; d++) {
            const PyJitLoopSliceDim *sd = &lp->dst_dims[d];
            npy_intp dim_len = PyArray_DIM(arr, d);
            npy_intp dim_st = PyArray_STRIDE(arr, d);
            if (sd->kind == PYJIT_SUBSCR_INDEX) {
                Py_ssize_t inv = lp->dst_idx_inv[d] >= 0 ? args->inv_values[lp->dst_idx_inv[d]] : 0;
                if (sd->index.iv_coeff != 0) {
                    Py_ssize_t i0 = sd->index.iv_coeff * args->start + inv + sd->index.offset;
                    Py_ssize_t i1 = sd->index.iv_coeff * last_iv + inv + sd->index.offset;
                    if (i0 < 0 || i0 >= dim_len || i1 < 0 || i1 >= dim_len) return PYJIT_RESULT_MISS;
                    dst_ptr += i0 * dim_st;
                    dst_kstride += sd->index.iv_coeff * args->step * dim_st;
                }
                else {
                    Py_ssize_t idx = sd->index.offset + inv;
                    if (idx < 0) idx += dim_len;
                    if (idx < 0 || idx >= dim_len) return PYJIT_RESULT_MISS;
                    dst_ptr += idx * dim_st;
                }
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
        const void *dag_data[PYJIT_LOOP_MAX_DAG_INPUTS];
        npy_intp dag_strides[PYJIT_LOOP_MAX_DAG_INPUTS][NPY_MAXDIMS] = {{0}};
        double scalar_f64[PYJIT_LOOP_MAX_DAG_INPUTS];
        float scalar_f32[PYJIT_LOOP_MAX_DAG_INPUTS];
        uint32_t scalar_mask = 0;
        npy_intp itemsize = PyArray_ITEMSIZE(arr);
        uint8_t allow_alias = lp->dag_is_inplace;

        for (uint8_t i = 0; i < lp->dag_input_count; i++) {
            const NumpyLoopDagInputPlan *ip = &lp->dag_inputs[i];
            if (ip->kind == PYJIT_LOOP_OPERAND_CONST ||
                ip->kind == PYJIT_LOOP_OPERAND_SCALAR_LOCAL) {
                double val = ip->const_val;
                if (ip->kind == PYJIT_LOOP_OPERAND_SCALAR_LOCAL) {
                    PyObject *sobj = args->extra_objs[ip->extra_slot];
                    if (sobj == NULL) return PYJIT_RESULT_MISS;
                    if (PyFloat_CheckExact(sobj)) val = PyFloat_AS_DOUBLE(sobj);
                    else if (Py_TYPE(sobj) == &PyDoubleArrType_Type) val = PyArrayScalar_VAL(sobj, Double);
                    else if (Py_TYPE(sobj) == &PyFloatArrType_Type) val = (double)PyArrayScalar_VAL(sobj, Float);
                    else if (PyLong_CheckExact(sobj)) {
                        val = PyLong_AsDouble(sobj);
                        if (PyErr_Occurred()) { PyErr_Clear(); return PYJIT_RESULT_MISS; }
                    }
                    else return PYJIT_RESULT_MISS;
                }
                if (typenum == NPY_FLOAT) {
                    scalar_f32[i] = (float)val;
                    dag_data[i] = &scalar_f32[i];
                }
                else {
                    scalar_f64[i] = val;
                    dag_data[i] = &scalar_f64[i];
                }
                dag_strides[i][0] = 0;
                dag_strides[i][1] = 0;
                scalar_mask |= (1u << i);
            }
            else if (ip->kind == PYJIT_LOOP_OPERAND_SUBSCR) {
                PyObject *sa_obj = args->extra_objs[ip->extra_slot];
                if (sa_obj == NULL || !PyArray_CheckExact(sa_obj)) return PYJIT_RESULT_MISS;
                PyArrayObject *sarr = (PyArrayObject *)sa_obj;
                if (PyArray_TYPE(sarr) != typenum || !PyArray_ISNOTSWAPPED(sarr) ||
                    !PyArray_ISALIGNED(sarr) || PyArray_NDIM(sarr) != ip->ndim) {
                    return PYJIT_RESULT_MISS;
                }
                if (numpy_crossjit_store_alias_check(
                        dst_ptr, 1, &m_len, &dst_mstride, itemsize, sarr) != 1) {
                    return PYJIT_RESULT_MISS;
                }
                const char *sp = PyArray_BYTES(sarr);
                npy_intp sks = 0;
                for (uint8_t d = 0; d < ip->ndim; d++) {
                    npy_intp dlen = PyArray_DIM(sarr, d);
                    npy_intp dst_s = PyArray_STRIDE(sarr, d);
                    Py_ssize_t inv = ip->idx_inv[d] >= 0 ? args->inv_values[ip->idx_inv[d]] : 0;
                    Py_ssize_t i0 = ip->idx[d].iv_coeff * args->start + inv + ip->idx[d].offset;
                    Py_ssize_t i1 = ip->idx[d].iv_coeff * last_iv + inv + ip->idx[d].offset;
                    if (i0 < 0 || i0 >= dlen || i1 < 0 || i1 >= dlen) return PYJIT_RESULT_MISS;
                    sp += i0 * dst_s;
                    sks += ip->idx[d].iv_coeff * args->step * dst_s;
                }
                dag_data[i] = sp;
                dag_strides[i][0] = sks;
                dag_strides[i][1] = 0;
                scalar_mask |= (1u << i);
            }
            else if (ip->is_dst_alias) {
                dag_data[i] = dst_ptr;
                dag_strides[i][0] = dst_kstride;
                dag_strides[i][1] = dst_mstride;
            }
            else {
                PyObject *va_obj = args->extra_objs[ip->extra_slot];
                if (va_obj == NULL || !PyArray_CheckExact(va_obj)) return PYJIT_RESULT_MISS;
                PyArrayObject *varr = (PyArrayObject *)va_obj;
                if (PyArray_TYPE(varr) != typenum || !PyArray_ISNOTSWAPPED(varr) ||
                    !PyArray_ISALIGNED(varr) || PyArray_NDIM(varr) != ip->ndim) {
                    return PYJIT_RESULT_MISS;
                }
                const char *vp = PyArray_BYTES(varr);
                npy_intp vks = 0, vms = 0;
                npy_intp vlen = -1;
                for (uint8_t d = 0; d < ip->ndim; d++) {
                    const PyJitLoopSliceDim *sd = &ip->sdims[d];
                    npy_intp dlen = PyArray_DIM(varr, d);
                    npy_intp dstr = PyArray_STRIDE(varr, d);
                    if (sd->kind == PYJIT_SUBSCR_INDEX) {
                        Py_ssize_t inv = ip->idx_inv[d] >= 0 ? args->inv_values[ip->idx_inv[d]] : 0;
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
                            (sd->step.offset + (ip->step_inv[d] >= 0 ? args->inv_values[ip->step_inv[d]] : 0)) : 1;
                        if (step == 0) return PYJIT_RESULT_MISS;
                        Py_ssize_t s0 = sd->has_start ?
                            (sd->start.offset + (ip->start_inv[d] >= 0 ? args->inv_values[ip->start_inv[d]] : 0)) :
                            (step > 0 ? 0 : dlen - 1);
                        Py_ssize_t s1 = sd->has_stop ?
                            (sd->stop.offset + (ip->stop_inv[d] >= 0 ? args->inv_values[ip->stop_inv[d]] : 0)) :
                            (step > 0 ? dlen : -dlen - 1);
                        Py_ssize_t slen = PySlice_AdjustIndices(dlen, &s0, &s1, step);
                        if (slen != m_len) return PYJIT_RESULT_MISS;
                        vp += s0 * dstr;
                        vlen = slen;
                        vms = dstr * step;
                    }
                }
                if (vlen != m_len) return PYJIT_RESULT_MISS;
                int alias_rel = numpy_crossjit_store_alias_check(
                    dst_ptr, 1, &m_len, &dst_mstride, itemsize, varr);
                if (alias_rel != 1) {
                    if (numpy_loop_slice_per_iter_disjoint(
                            dst_ptr, dst_kstride, dst_mstride,
                            vp, vks, vms, m_len, itemsize)) {
                        allow_alias = 1;
                    }
                    else {
                        return PYJIT_RESULT_MISS;
                    }
                }
                dag_data[i] = vp;
                dag_strides[i][0] = vks;
                dag_strides[i][1] = vms;
            }
        }
        /* Fast 1D dispatch when args->len == 1 (e.g. inside MULTI_STMT). */
        if (args->len == 1) {
            double dag_stack_backup[256];
            char *dag_heap_backup = NULL;
            char *dag_backup = NULL;
            if (errmask != 0 && m_len > 0) {
                size_t backup_bytes = (size_t)m_len * (size_t)elem_bytes;
                if (backup_bytes <= sizeof(dag_stack_backup)) {
                    dag_backup = (char *)dag_stack_backup;
                }
                else {
                    dag_heap_backup = (char *)PyMem_Malloc(backup_bytes);
                    if (dag_heap_backup == NULL) return PYJIT_RESULT_MISS;
                    dag_backup = dag_heap_backup;
                }
                if (dst_mstride == elem_bytes) {
                    memcpy(dag_backup, dst_ptr, backup_bytes);
                }
                else {
                    for (npy_intp m = 0; m < m_len; m++) {
                        memcpy(dag_backup + m * elem_bytes,
                               dst_ptr + m * dst_mstride, (size_t)elem_bytes);
                    }
                }
            }
            npy_intp strides_1d[PYJIT_LOOP_MAX_DAG_INPUTS][NPY_MAXDIMS] = {{0}};
            for (uint8_t i = 0; i < lp->dag_input_count; i++) {
                strides_1d[i][0] = dag_strides[i][1];
            }
            intptr_t dim_1d = (intptr_t)m_len;
            intptr_t out_st_1d = (intptr_t)dst_mstride;
            CjKernelExecCtx ctx = {
                .nodes = lp->dag_nodes,
                .node_count = lp->dag_node_count,
                .input_count = lp->dag_input_count,
                .scalar_mask = scalar_mask,
                .output_slot = lp->dag_output_slot,
                .dtype_kind = (uint8_t)dtype_kind,
                .elem_bytes = (intptr_t)elem_bytes,
                .inputs = dag_data,
                .input_strides = (const intptr_t *)&strides_1d[0][0],
                .stride_row_len = NPY_MAXDIMS,
                .ndim = 1,
                .dimensions = &dim_1d,
                .out = dst_ptr,
                .out_strides = &out_st_1d,
                .size = dim_1d,
                .backend_fn = NULL,
                .user_data = (void *)(intptr_t)typenum,
                .allow_out_alias = allow_alias,
            };
            char fp_barrier;
            npy_clear_floatstatus_barrier(&fp_barrier);
            int ok = cj_dispatch_execute(
                &lp->dag_dispatch, &ctx, cj_kernel_exec_tiera_simd,
                numpy_crossjit_tierb_ensure_loaded,
                g_tierb_loader.compile_1d, NULL,
                &crossjit_stats.v4_tierb_exec_hit);
            if (!ok || (npy_get_floatstatus_barrier(&fp_barrier) != 0 && errmask != 0)) {
                if (dag_backup != NULL) {
                    if (dst_mstride == elem_bytes) {
                        memcpy(dst_ptr, dag_backup, (size_t)m_len * (size_t)elem_bytes);
                    }
                    else {
                        for (npy_intp m = 0; m < m_len; m++) {
                            memcpy(dst_ptr + m * dst_mstride,
                                   dag_backup + m * elem_bytes, (size_t)elem_bytes);
                        }
                    }
                }
                PyMem_Free(dag_heap_backup);
                *args->completed = 0;
                return PYJIT_RESULT_MISS;
            }
            PyMem_Free(dag_heap_backup);
            *args->completed = 1;
            crossjit_stats.v4_loop_lifted_exec_hit++;
            return PYJIT_RESULT_HIT;
        }
        /* 2D dispatch (handles both invariant dst_kstride == 0 and iv-indexed dst_kstride != 0).
         * When dst_kstride != 0 and errmask != 0, chunk outer iterations into <= 64 KB
         * snapshot blocks so FPE rollback is exact and bounded in memory. */
        Py_ssize_t slice_bytes = m_len * elem_bytes;
        Py_ssize_t block_iters = args->len;
        if (dst_kstride != 0 && errmask != 0 && slice_bytes > 0) {
            Py_ssize_t max_b = 65536 / slice_bytes;
            if (max_b < 1) max_b = 1;
            if (block_iters > max_b) block_iters = max_b;
        }
        double dag_stack_backup[256];
        char *dag_heap_backup = NULL;
        char *dag_backup = NULL;
        if (errmask != 0 && m_len > 0) {
            size_t backup_bytes = (size_t)(dst_kstride == 0 ? 1 : block_iters) * (size_t)slice_bytes;
            if (backup_bytes <= sizeof(dag_stack_backup)) {
                dag_backup = (char *)dag_stack_backup;
            }
            else {
                dag_heap_backup = (char *)PyMem_Malloc(backup_bytes);
                if (dag_heap_backup == NULL) {
                    return PYJIT_RESULT_MISS;
                }
                dag_backup = dag_heap_backup;
            }
        }
        char fp_barrier;
        Py_ssize_t k_done = 0;
        while (k_done < args->len) {
            Py_ssize_t cur_k = args->len - k_done;
            if (cur_k > block_iters) cur_k = block_iters;
            char *blk_dst = dst_ptr + k_done * dst_kstride;
            if (dag_backup != NULL) {
                Py_ssize_t n_snap = (dst_kstride == 0) ? 1 : cur_k;
                for (Py_ssize_t bk = 0; bk < n_snap; bk++) {
                    const char *sp = blk_dst + bk * dst_kstride;
                    char *bp = dag_backup + bk * slice_bytes;
                    numpy_crossjit_copy_strided_to_packed(
                        bp, sp, m_len, dst_mstride, elem_bytes);
                }
            }
            const void *blk_data[PYJIT_LOOP_MAX_DAG_INPUTS];
            for (uint8_t i = 0; i < lp->dag_input_count; i++) {
                blk_data[i] = (const char *)dag_data[i] + k_done * dag_strides[i][0];
            }
            intptr_t dims_2d[2] = { (intptr_t)cur_k, (intptr_t)m_len };
            intptr_t out_st_2d[2] = { (intptr_t)dst_kstride, (intptr_t)dst_mstride };
            CjKernelExecCtx ctx = {
                .nodes = lp->dag_nodes,
                .node_count = lp->dag_node_count,
                .input_count = lp->dag_input_count,
                .scalar_mask = scalar_mask,
                .output_slot = lp->dag_output_slot,
                .dtype_kind = (uint8_t)dtype_kind,
                .elem_bytes = (intptr_t)elem_bytes,
                .inputs = blk_data,
                .input_strides = (const intptr_t *)&dag_strides[0][0],
                .stride_row_len = NPY_MAXDIMS,
                .ndim = 2,
                .dimensions = dims_2d,
                .out = blk_dst,
                .out_strides = out_st_2d,
                .size = (intptr_t)cur_k * (intptr_t)m_len,
                .backend_fn = NULL,
                .user_data = (void *)(intptr_t)typenum,
                .allow_out_alias = allow_alias,
            };
            npy_clear_floatstatus_barrier(&fp_barrier);
            int ok = cj_dispatch_execute(
                &lp->dag_dispatch, &ctx, cj_kernel_exec_tiera_simd,
                numpy_crossjit_tierb_ensure_loaded,
                g_tierb_loader.compile_1d, g_tierb_loader.compile_2d,
                &crossjit_stats.v4_tierb_exec_hit);
            if (!ok || (npy_get_floatstatus_barrier(&fp_barrier) != 0 && errmask != 0)) {
                if (dag_backup != NULL) {
                    Py_ssize_t n_snap = (dst_kstride == 0) ? 1 : cur_k;
                    for (Py_ssize_t bk = 0; bk < n_snap; bk++) {
                        char *sp = blk_dst + bk * dst_kstride;
                        const char *bp = dag_backup + bk * slice_bytes;
                        numpy_crossjit_copy_packed_to_strided(
                            sp, bp, m_len, dst_mstride, elem_bytes);
                    }
                }
                PyMem_Free(dag_heap_backup);
                *args->completed = k_done;
                return PYJIT_RESULT_MISS;
            }
            k_done += cur_k;
        }
        PyMem_Free(dag_heap_backup);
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
        if (typenum == NPY_DOUBLE) {
            /* Phase 4.1: unified CjKernelNode + cj_dispatch_execute reduction. */
            CjKernelNode rnodes[2];
            uint8_t rnode_count = 0;
            uint8_t rout_slot = 0;
            if (lp->fn_kind == 0) {
                rnodes[0] = (CjKernelNode){ CJ_OP_ADD, 1, 0, 2 };
                rnode_count = 1;
                rout_slot = 2;
            }
            else {
                uint8_t uop = (lp->fn_kind == 1) ? CJ_OP_TANH :
                              (lp->fn_kind == 2) ? CJ_OP_SQRT : CJ_OP_EXP;
                rnodes[0] = (CjKernelNode){ uop, 0, 0, 2 };
                rnodes[1] = (CjKernelNode){ CJ_OP_ADD, 1, 2, 3 };
                rnode_count = 2;
                rout_slot = 3;
            }
            if (lp->dag_dispatch.exec_count < CJ_DISPATCH_PROMOTE_THRESHOLD) {
                lp->dag_dispatch.exec_count = CJ_DISPATCH_PROMOTE_THRESHOLD;
            }
            Py_ssize_t k = 0;
            while (k < args->len) {
                Py_ssize_t cnt = (args->len - k) < 64 ? (args->len - k) : 64;
                double next_acc = acc;
                const void *rinputs[2] = { base_ptr + k * step_off, &acc };
                npy_intp rstrides[2][NPY_MAXDIMS] = {{0}};
                rstrides[0][0] = step_off;
                rstrides[1][0] = 0;
                intptr_t dim1 = (intptr_t)cnt;
                intptr_t out_st = 0;
                CjKernelExecCtx rctx = {
                    .nodes = rnodes,
                    .node_count = rnode_count,
                    .input_count = 2,
                    .scalar_mask = 2u,
                    .output_slot = rout_slot,
                    .dtype_kind = CJ_DTYPE_F64,
                    .elem_bytes = (intptr_t)sizeof(double),
                    .inputs = rinputs,
                    .input_strides = (const intptr_t *)&rstrides[0][0],
                    .stride_row_len = NPY_MAXDIMS,
                    .ndim = 1,
                    .dimensions = &dim1,
                    .out = &next_acc,
                    .out_strides = &out_st,
                    .size = dim1,
                    .backend_fn = NULL,
                    .user_data = (void *)(intptr_t)NPY_DOUBLE,
                    .allow_out_alias = 0,
                    .loop_carried_input = 2,
                    .is_reduction = 1,
                    .is_scalar_ordered = 1,
                };
                npy_clear_floatstatus_barrier(&fp_barrier);
                int ok = cj_dispatch_execute(
                    &lp->dag_dispatch, &rctx, cj_kernel_exec_tiera_scalar_loop,
                    numpy_crossjit_tierb_ensure_loaded,
                    g_tierb_loader.compile_1d, NULL,
                    &crossjit_stats.v4_tierb_exec_hit);
                if (!ok || npy_get_floatstatus_barrier(&fp_barrier) != 0) {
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
        }
        else {
            double tile[16];
            Py_ssize_t k = 0;
            while (k < args->len) {
                Py_ssize_t cnt = (args->len - k) < 16 ? (args->len - k) : 16;
                npy_clear_floatstatus_barrier(&fp_barrier);
                for (Py_ssize_t t = 0; t < cnt; t++) {
                    const char *p = base_ptr + (k + t) * step_off;
                    double x = (double)(*(const float *)p);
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
    PyMem_Free(plan->hybrid);
    numpy_crossjit_free_loop_state(plan->loop);
    PyMem_Free(plan);
}

static PyObject *
numpy_crossjit_get_stats(PyObject *NPY_UNUSED(module),
                         PyObject *NPY_UNUSED(ignored))
{
    return numpy_crossjit_build_stats_dict(g_tierb_loader.get_stats);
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

#include "generated_numpy_abi.h"

static int
load_module_attr(PyObject *module, const char *name, PyObject **slot)
{
    PyObject *obj = PyObject_GetAttrString(module, name);
    if (obj == NULL) {
        return -1;
    }
    *slot = obj;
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
    if (load_module_attr(module, "add", &crossjit_state.add) < 0 ||
        load_module_attr(module, "subtract", &crossjit_state.subtract) < 0 ||
        load_module_attr(module, "multiply", &crossjit_state.multiply) < 0 ||
        load_module_attr(module, "true_divide", &crossjit_state.true_divide) < 0 ||
        load_module_attr(module, "power", &crossjit_state.power) < 0 ||
        load_module_attr(module, "negative", &crossjit_state.negative) < 0 ||
        load_module_attr(module, "minimum", &crossjit_state.minimum) < 0 ||
        load_module_attr(module, "maximum", &crossjit_state.maximum) < 0 ||
        load_module_attr(module, "less", &crossjit_state.less) < 0 ||
        load_module_attr(module, "less_equal", &crossjit_state.less_equal) < 0 ||
        load_module_attr(module, "logical_and", &crossjit_state.logical_and) < 0 ||
        load_module_attr(module, "matmul", &crossjit_state.matmul) < 0 ||
        load_module_attr(module, "sqrt", &crossjit_state.sqrt) < 0 ||
        load_module_attr(module, "exp", &crossjit_state.exp) < 0 ||
        load_module_attr(module, "tanh", &crossjit_state.tanh) < 0 ||
        load_module_attr(module, "absolute", &crossjit_state.absolute) < 0 ||
        load_module_attr(module, "fabs", &crossjit_state.fabs) < 0 ||
        load_module_attr(module, "dot", &crossjit_state.dot) < 0) {
        return -1;
    }
    crossjit_state.mean = PyObject_GetAttrString(module, "mean");
    if (crossjit_state.mean == NULL) {
        PyErr_Clear();
    }
    crossjit_state.add_outer = PyObject_GetAttrString(crossjit_state.add, "outer");
    crossjit_state.maximum_reduce = PyObject_GetAttrString(crossjit_state.maximum, "reduce");
    crossjit_state.add_reduce = PyObject_GetAttrString(crossjit_state.add, "reduce");
    if (crossjit_state.add_outer == NULL || crossjit_state.maximum_reduce == NULL ||
        crossjit_state.add_reduce == NULL) {
        return -1;
    }
    numpy_crossjit_capture_builtins();
    assert(NUMPY_CJ_KEY_COUNT <= sizeof(crossjit_keys) / sizeof(crossjit_keys[0]));
    size_t count = numpy_cj_fill_provider_keys(crossjit_keys);
    numpy_cj_build_provider_spec(&crossjit_provider, crossjit_keys, count);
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
