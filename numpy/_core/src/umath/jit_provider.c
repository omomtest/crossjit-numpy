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
#ifdef __APPLE__
extern void vvexpf(float * /* z */, const float * /* x */, const int * /* n */);
extern void vvexp(double * /* z */, const double * /* x */, const int * /* n */);
#endif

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
    NUMPY_CROSSJIT_CLIP,
    NUMPY_CROSSJIT_GREATER,
    NUMPY_CROSSJIT_GREATER_EQUAL,
    NUMPY_CROSSJIT_EQUAL,
    NUMPY_CROSSJIT_NOT_EQUAL,
    NUMPY_CROSSJIT_WHERE,
    NUMPY_CROSSJIT_OUTER,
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
    PyObject *greater;
    PyObject *greater_equal;
    PyObject *equal;
    PyObject *not_equal;
    PyObject *where;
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
    NUMPY_LOOP_PLAN_NESTED_2D = 8,
    NUMPY_LOOP_PLAN_CONV2D = 9,
    NUMPY_LOOP_PLAN_MAXPOOL2D = 10,
    NUMPY_LOOP_PLAN_POISSON_PINGPONG = 11,
} NumpyLoopPlanKind;

#define NUMPY_CJ_LOOP_OP_MATMUL_DOT 0xFEu
#define NUMPY_CJ_LOOP_OP_POWER      0xFDu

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

typedef struct {
    PyJitLoopSliceDim dst_dims[2];
    uint8_t input_count;
    NumpyLoopDagInputPlan inputs[PYJIT_LOOP_MAX_DAG_INPUTS];
    uint8_t node_count;
    CjKernelNode nodes[PYJIT_LOOP_MAX_DAG_NODES];
    uint8_t output_slot;
    /* Folded non-scalar DAG for Tier-B LLVM ORC 1D row/col compilation */
    uint8_t folded_ok;
    uint8_t folded_in_count;
    uint8_t folded_node_count;
    uint8_t folded_out_slot;
    uint32_t folded_scalar_mask;
    uint8_t folded_src_slot[CJ_MAX_INPUTS];
    CjKernelNode folded_nodes[CJ_MAX_NODES];
    CjDispatchTable row_dispatch;
} NumpyPingPongStmt;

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
    /* Multi-statement & 2D nested sub-plans (MULTI_STMT / NESTED_2D) */
    uint8_t sub_count;
    struct NumpyCrossJitLoopState *sub_plans[PYJIT_LOOP_MAX_STMTS];
    uint8_t nested_stmt_is_inner[PYJIT_LOOP_MAX_STMTS];
    PyJitInnerLoopSpec nested_inner_spec[PYJIT_LOOP_MAX_STMTS];
    int8_t nested_start_inv[PYJIT_LOOP_MAX_STMTS];
    int8_t nested_stop_inv[PYJIT_LOOP_MAX_STMTS];
    int8_t nested_start_shape_extra[PYJIT_LOOP_MAX_STMTS];
    int8_t nested_stop_shape_extra[PYJIT_LOOP_MAX_STMTS];
    int8_t nested_inner_cont_extra[PYJIT_LOOP_MAX_STMTS];
    uint8_t nested_inner_inv_count[PYJIT_LOOP_MAX_STMTS];
    int8_t nested_inner_inv_map[PYJIT_LOOP_MAX_STMTS][PYJIT_LOOP_MAX_INV_LOCALS];
    uint8_t nested_inner_extra_count[PYJIT_LOOP_MAX_STMTS];
    int8_t nested_inner_extra_map[PYJIT_LOOP_MAX_STMTS][PYJIT_LOOP_MAX_EXTRA_LOCALS];
    uint8_t seidel_static_ok; /* pre-verified static 9-point Seidel topology */
    /* Conv2D / MaxPool2D fast-path fields */
    int8_t conv_in_extra;
    int8_t conv_w_extra;
    int8_t conv_out_extra;
    int8_t conv_k_inv;
    int8_t conv_w_stop_inv;
    int8_t conv_w_stop_extra;
    uint8_t conv_w_stop_axis;
    int16_t conv_w_stop_div;
    int conv_alias_idx;
    /* Generic copy() Ping-Pong multi-statement loop fields */
    int8_t pp_p_extra;
    int8_t pp_pn_extra;
    uint8_t pp_stmt_count;
    NumpyPingPongStmt *pp_stmts;
};

static NumpyCrossJitState crossjit_state;
static PyJitProviderKey crossjit_keys[320];
static PyJitProviderSpec crossjit_provider;
static _Thread_local int native_packing_active;
static _Thread_local int g_nested_hoisted_active = 0;
static _Thread_local int g_nested_hoisted_errmask = 0;
static int g_test_exec_error = 0; /* P1.3: cached NPY_CROSSJIT_TEST_EXEC_ERROR */
static uint8_t g_numpy_crossjit_fp_policy = CJ_FP_STRICT;

static void
numpy_crossjit_refresh_env_flags(void)
{
    const char *te = Py_GETENV("NPY_CROSSJIT_TEST_EXEC_ERROR");
    g_test_exec_error = (te != NULL && strcmp(te, "1") == 0) ? 1 : 0;
    const char *fm = Py_GETENV("NPY_CROSSJIT_FASTMATH");
    if (fm != NULL && fm[0] == '1') {
        g_numpy_crossjit_fp_policy = CJ_FP_FASTMATH;
    }
    else if (fm != NULL && strcmp(fm, "contract") == 0) {
        g_numpy_crossjit_fp_policy = CJ_FP_CONTRACT;
    }
    else {
        g_numpy_crossjit_fp_policy = CJ_FP_STRICT;
    }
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
        else if (request->operation == Py_GT) {
            op = NUMPY_CROSSJIT_GREATER;
        }
        else if (request->operation == Py_GE) {
            op = NUMPY_CROSSJIT_GREATER_EQUAL;
        }
        else if (request->operation == Py_EQ) {
            op = NUMPY_CROSSJIT_EQUAL;
        }
        else if (request->operation == Py_NE) {
            op = NUMPY_CROSSJIT_NOT_EQUAL;
        }
        else {
            return PYJIT_RESULT_MISS;
        }
    }
    else if (request->kind == PYJIT_OPERATION_CALL && request->callable != NULL) {
        PyObject *callable = request->callable;
        int alias = numpy_crossjit_alias_index(callable);
        if (alias >= 0) op = (NumpyCrossJitOp)numpy_crossjit_alias_index_to_op(alias);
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
        else if (callable == crossjit_state.greater) op = NUMPY_CROSSJIT_GREATER;
        else if (callable == crossjit_state.greater_equal) op = NUMPY_CROSSJIT_GREATER_EQUAL;
        else if (callable == crossjit_state.equal) op = NUMPY_CROSSJIT_EQUAL;
        else if (callable == crossjit_state.not_equal) op = NUMPY_CROSSJIT_NOT_EQUAL;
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
    {
        int op_alias = numpy_crossjit_op_to_alias_index(op);
        if (op_alias >= 0 && !numpy_crossjit_alias_valid(op_alias)) {
            return PYJIT_RESULT_MISS;
        }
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
    if (op == NUMPY_CROSSJIT_WHERE) {
        if (request->operand_count != 3 || request->has_keywords) {
            return PYJIT_RESULT_MISS;
        }
    }
    if (op == NUMPY_CROSSJIT_OUTER) {
        if (request->operand_count != 2 || request->has_keywords) {
            return PYJIT_RESULT_MISS;
        }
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
        int arity = (op == NUMPY_CROSSJIT_CLIP) ? 3 :
                    (op == NUMPY_CROSSJIT_NEGATIVE || op == NUMPY_CROSSJIT_SQRT ||
                     op == NUMPY_CROSSJIT_EXP || op == NUMPY_CROSSJIT_TANH ||
                     op == NUMPY_CROSSJIT_MEAN || op == NUMPY_CROSSJIT_ABS) ? 1 : 2;
        if (request->operand_count != arity) {
            return PYJIT_RESULT_MISS;
        }
        if (op == NUMPY_CROSSJIT_CLIP) {
            PyObject *lo = PyJit_ValueGetObservedObject(request->operands[1]);
            PyObject *hi = PyJit_ValueGetObservedObject(request->operands[2]);
            if (lo == NULL || hi == NULL || lo == Py_None || hi == Py_None) {
                return PYJIT_RESULT_MISS;
            }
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
        op == NUMPY_CROSSJIT_ABS || op == NUMPY_CROSSJIT_POWER ||
        op == NUMPY_CROSSJIT_CLIP;
    int native_stage =
        op == NUMPY_CROSSJIT_MATMUL || op == NUMPY_CROSSJIT_ADD_OUTER ||
        op == NUMPY_CROSSJIT_ADD_REDUCE || op == NUMPY_CROSSJIT_MAXIMUM_REDUCE ||
        op == NUMPY_CROSSJIT_EXP || op == NUMPY_CROSSJIT_TANH ||
        op == NUMPY_CROSSJIT_DOT ||
        op == NUMPY_CROSSJIT_OUTER ||
        (op >= NUMPY_CROSSJIT_SUM && op <= NUMPY_CROSSJIT_AMAX);
    PyTypeObject *native_result_type = NULL;
    if (op == NUMPY_CROSSJIT_ADD_OUTER || op == NUMPY_CROSSJIT_OUTER) {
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
        .may_raise = (uint8_t)(inplace || may_call_host),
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
        case NUMPY_CROSSJIT_LESS: *kernel_op = CJ_OP_LT; return 1;
        case NUMPY_CROSSJIT_LESS_EQUAL: *kernel_op = CJ_OP_LE; return 1;
        case NUMPY_CROSSJIT_GREATER: *kernel_op = CJ_OP_GT; return 1;
        case NUMPY_CROSSJIT_GREATER_EQUAL: *kernel_op = CJ_OP_GE; return 1;
        case NUMPY_CROSSJIT_EQUAL: *kernel_op = CJ_OP_EQ; return 1;
        case NUMPY_CROSSJIT_NOT_EQUAL: *kernel_op = CJ_OP_NE; return 1;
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
    ctx.fp_policy = g_numpy_crossjit_fp_policy;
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
            base_sem == NUMPY_CROSSJIT_OUTER + 1 ||
            (base_sem >= NUMPY_CROSSJIT_SUM + 1 && base_sem <= NUMPY_CROSSJIT_AMAX + 1)) {
            return numpy_crossjit_build_stages(region, plan);
        }
    }
    if (!numpy_crossjit_build_guards(region, guards)) {
        return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
    }
    uint8_t region_node_count = PyJit_RegionGetNodeCount(region);
    if (region_node_count == 0 || region_node_count > CJ_MAX_NODES) {
        return PYJIT_PREPARE_UNSUPPORTED_NODE;
    }
    uint64_t elements = numpy_crossjit_domain_elements(&guards->domain);
    uint64_t eliminated = (uint64_t)(region_node_count - 1);
    uint64_t work_factor = eliminated ? eliminated : 1;
    uint64_t work = elements > UINT64_MAX / work_factor ? UINT64_MAX : elements * work_factor;
    if (work < numpy_crossjit_min_work()) {
        return PYJIT_PREPARE_UNPROFITABLE;
    }
    int typenum = guards->domain.typenum;
    uint8_t region_node_slot[CJ_MAX_NODES] = {0};
    uint8_t lowered_count = 0;
    for (uint8_t i = 0; i < region_node_count; i++) {
        const PyJitNodeRef *node = PyJit_RegionGetNode(region, i);
        if (node == NULL) {
            return PYJIT_PREPARE_UNSUPPORTED_NODE;
        }
        uint64_t sem = PyJit_NodeGetSemanticId(node);
        int is_inplace = (sem & NUMPY_CROSSJIT_INPLACE_FLAG) != 0;
        uint64_t base_sem = sem & ~NUMPY_CROSSJIT_INPLACE_FLAG;
        /* Opt 1: allow in-place elementwise op at the root (final) node only. */
        if (is_inplace && i + 1 != region_node_count) {
            return PYJIT_PREPARE_UNSUPPORTED_NODE;
        }
        int left = numpy_crossjit_value_slot(region, i, PyJit_NodeGetOperand(node, 0));
        if (left >= guards->input_count) {
            left = region_node_slot[left - guards->input_count];
        }
        const PyJitValueRef *right_value = PyJit_NodeGetOperand(node, 1);
        int right = right_value == NULL ? left :
            numpy_crossjit_value_slot(region, i, right_value);
        if (right >= guards->input_count) {
            right = region_node_slot[right - guards->input_count];
        }
        if (left < 0 || right < 0 ||
            left >= CJ_MAX_SLOTS || right >= CJ_MAX_SLOTS) {
            return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
        }
        /* Lower np.clip(x, lo, hi) -> minimum(maximum(x, lo), hi). */
        if (!is_inplace && base_sem == NUMPY_CROSSJIT_CLIP + 1) {
            const PyJitValueRef *hi_value = PyJit_NodeGetOperand(node, 2);
            int hi = hi_value == NULL ? -1 : numpy_crossjit_value_slot(region, i, hi_value);
            if (hi >= guards->input_count) {
                hi = region_node_slot[hi - guards->input_count];
            }
            if (hi < 0 || hi >= CJ_MAX_SLOTS ||
                lowered_count + 2 > CJ_MAX_NODES ||
                guards->input_count + lowered_count + 2 > CJ_MAX_SLOTS) {
                return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
            }
            uint8_t tmp_slot = (uint8_t)(guards->input_count + lowered_count);
            plan->nodes[lowered_count].op = CJ_OP_MAXIMUM;
            plan->nodes[lowered_count].left = (uint8_t)left;
            plan->nodes[lowered_count].right = (uint8_t)right;
            plan->nodes[lowered_count].output = tmp_slot;
            lowered_count++;
            uint8_t out_slot = (uint8_t)(guards->input_count + lowered_count);
            plan->nodes[lowered_count].op = CJ_OP_MINIMUM;
            plan->nodes[lowered_count].left = tmp_slot;
            plan->nodes[lowered_count].right = (uint8_t)hi;
            plan->nodes[lowered_count].output = out_slot;
            lowered_count++;
            region_node_slot[i] = out_slot;
            guards->builtin_ufunc_mask |=
                numpy_crossjit_cj_op_builtin_mask(CJ_OP_MAXIMUM) |
                numpy_crossjit_cj_op_builtin_mask(CJ_OP_MINIMUM);
            guards->alias_mask |= (uint8_t)(1u << NUMPY_CROSSJIT_CLIP_ALIAS_INDEX);
            continue;
        }
        /* Lower np.where(cond, x, y) -> CJ_OP_WHERE(cond=0, left=x, right=y). */
        if (!is_inplace && base_sem == NUMPY_CROSSJIT_WHERE + 1) {
            const PyJitValueRef *y_value = PyJit_NodeGetOperand(node, 2);
            int y_slot = y_value == NULL ? -1 : numpy_crossjit_value_slot(region, i, y_value);
            if (y_slot >= guards->input_count) {
                y_slot = region_node_slot[y_slot - guards->input_count];
            }
            if (y_slot < 0 || y_slot >= CJ_MAX_SLOTS ||
                lowered_count >= CJ_MAX_NODES ||
                guards->input_count + lowered_count >= CJ_MAX_SLOTS) {
                return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
            }
            CjKernelNode *w = &plan->nodes[lowered_count];
            w->op = CJ_OP_WHERE;
            w->cond = (uint8_t)left;
            w->left = (uint8_t)right;
            w->right = (uint8_t)y_slot;
            w->output = (uint8_t)(guards->input_count + lowered_count);
            region_node_slot[i] = w->output;
            lowered_count++;
            guards->alias_mask |= (uint8_t)(1u << NUMPY_CROSSJIT_WHERE_ALIAS_INDEX);
            continue;
        }
        if (lowered_count >= CJ_MAX_NODES ||
            guards->input_count + lowered_count >= CJ_MAX_SLOTS) {
            return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
        }
        CjKernelNode *lowered = &plan->nodes[lowered_count];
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
        lowered->output = (uint8_t)(guards->input_count + lowered_count);
        region_node_slot[i] = lowered->output;
        lowered_count++;
        guards->builtin_ufunc_mask |= numpy_crossjit_cj_op_builtin_mask(lowered->op);
    }
    plan->node_count = lowered_count;
    plan->output_slot = guards->input_count + plan->node_count - 1;
    /* Comparison ops produce bool arrays in NumPy; reject if root is a raw comparison. */
    if (plan->node_count > 0) {
        uint8_t root_op = plan->nodes[plan->node_count - 1].op;
        if (root_op >= CJ_OP_LT && root_op <= CJ_OP_NE) {
            return PYJIT_PREPARE_UNSUPPORTED_CONTRACT;
        }
    }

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
    for (uint8_t alias = 0; alias < NUMPY_CROSSJIT_ALIAS_COUNT; alias++) {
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
        int watched_fpe = 0;
        if (floating && errmask != 0) {
            if (((errmask >> 0) & 7) != 0) watched_fpe |= NPY_FPE_DIVIDEBYZERO;
            if (((errmask >> 3) & 7) != 0) watched_fpe |= NPY_FPE_OVERFLOW;
            if (((errmask >> 6) & 7) != 0) watched_fpe |= NPY_FPE_UNDERFLOW;
            if (((errmask >> 9) & 7) != 0) watched_fpe |= NPY_FPE_INVALID;
        }
        int use_scratch = (alias_overlap || watched_fpe != 0) && total_size > 0;
        char stack_scratch[4096];
        char *heap_scratch = NULL;
        char *write_ptr = PyArray_BYTES(dst_arr);
        npy_intp scratch_strides[NPY_MAXDIMS];
        if (use_scratch) {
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
        int fpe = floating ? npy_get_floatstatus_barrier(&fp_barrier) : 0;
        if (!ok || (fpe & watched_fpe) != 0) {
            PyMem_Free(heap_scratch);
            return numpy_crossjit_record_exec(PYJIT_RESULT_MISS, started, 0, kernel_ns);
        }
        if (use_scratch) {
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
    int store_errmask = 0;
    int floating_store = (fact->typenum == NPY_FLOAT || fact->typenum == NPY_DOUBLE);
    if (floating_store && _get_bufsize_errmask(NULL, &store_errmask) < 0) {
        PyErr_Clear();
        return numpy_crossjit_record_exec(PYJIT_RESULT_MISS, started, 0, 0);
    }
    int use_scratch = (alias_overlap || (floating_store && store_errmask != 0)) && total_size > 0;
    char stack_scratch[4096];
    char *heap_scratch = NULL;
    char *write_ptr = dst_ptr;
    npy_intp scratch_strides[NPY_MAXDIMS];
    if (use_scratch) {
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
    if (use_scratch) {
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
    case PYJIT_EXEC_STORE_FUSED: {
        if (req->store_target == NULL || req->guard_status == NULL) {
            return PYJIT_RESULT_MISS;
        }
        PyJitResult r = numpy_crossjit_run_store_region(
            req->guards, plan, req->inputs, req->input_count,
            req->store_target, req->guard_status);
        if (r == PYJIT_RESULT_ERROR) { PyErr_Clear(); return PYJIT_RESULT_MISS; }
        return r;
    }
    case PYJIT_EXEC_STRAIGHT_LINE: {
        if (req->result == NULL) {
            return PYJIT_RESULT_MISS;
        }
        PyJitResult r;
        if (req->guards != NULL) {
            if (req->guard_status == NULL) {
                *req->result = NULL;
                return PYJIT_RESULT_MISS;
            }
            r = numpy_crossjit_run_guarded_region(
                req->guards, plan, req->inputs, req->input_count,
                req->guard_status, req->result);
        }
        else {
            r = numpy_crossjit_run_region(
                plan, req->inputs, req->input_count, req->result);
        }
        if (r == PYJIT_RESULT_ERROR) {
            PyErr_Clear();
            Py_CLEAR(*req->result);
            return PYJIT_RESULT_MISS;
        }
        return r;
    }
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
    if (lp->pp_stmts != NULL) {
        PyMem_Free(lp->pp_stmts);
        lp->pp_stmts = NULL;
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
        else if (sd->nodes[n].binary_op == 0 &&
                 sd->nodes[n].callable == crossjit_state.sqrt) {
            cj_op = CJ_OP_SQRT;
            has_matmul = 1;
            lp->builtin_ufunc_mask |= (1u << 7); /* sqrt */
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

static int
numpy_cj_sdim_is_full_slice(const PyJitLoopSliceDim *d)
{
    return d->kind == PYJIT_SUBSCR_SLICE && !d->has_start && !d->has_stop && !d->has_step;
}

static int
numpy_cj_kw_is_axis_tuple(PyObject *kw_names, PyObject *kw_val,
                          const Py_ssize_t *expected, Py_ssize_t n)
{
    if (kw_names == NULL || kw_val == NULL ||
        !PyTuple_Check(kw_names) || PyTuple_GET_SIZE(kw_names) != 1) {
        return 0;
    }
    PyObject *nm = PyTuple_GET_ITEM(kw_names, 0);
    if (!PyUnicode_Check(nm) || PyUnicode_CompareWithASCIIString(nm, "axis") != 0) {
        return 0;
    }
    if (!PyTuple_Check(kw_val) || PyTuple_GET_SIZE(kw_val) != n) {
        return 0;
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *el = PyTuple_GET_ITEM(kw_val, i);
        if (!PyLong_CheckExact(el) || PyLong_AsSsize_t(el) != expected[i]) {
            if (PyErr_Occurred()) PyErr_Clear();
            return 0;
        }
    }
    return 1;
}

static int
numpy_cj_find_extra(const PyJitLoopDesc *desc, int16_t local)
{
    for (uint8_t i = 0; i < desc->extra_local_count; i++) {
        if (desc->extra_locals[i] == local) return (int)i;
    }
    return -1;
}

static int
numpy_cj_find_inv(const PyJitLoopDesc *desc, int16_t local)
{
    for (uint8_t i = 0; i < desc->inv_local_count; i++) {
        if (desc->inv_locals[i] == local) return (int)i;
    }
    return -1;
}

static PyJitResult
numpy_crossjit_try_prepare_conv2d_or_maxpool(const PyJitLoopDesc *desc,
                                             PyJitExecPlan **out_plan)
{
    if (desc->inner_loop_count != 1 || desc->stmt_count != 1 ||
        desc->stmts[0].kind != PYJIT_LOOP_STMT_INNER_LOOP) {
        return PYJIT_RESULT_MISS;
    }
    const PyJitInnerLoopSpec *spec = &desc->inner_loops[0];
    const PyJitLoopDesc *inner = spec->body;
    if (inner == NULL || spec->has_start || spec->has_step ||
        inner->stmt_count != 1 || inner->stmts[0].kind != PYJIT_LOOP_STMT_SLICE_DAG) {
        return PYJIT_RESULT_MISS;
    }
    const PyJitLoopSliceDag *sd = &inner->slice_dags[0];
    if (sd->is_inplace || sd->dst_ndim != 4) {
        return PYJIT_RESULT_MISS;
    }
    /* Output target must be output[:, i, j, :] */
    if (!numpy_cj_sdim_is_full_slice(&sd->dst_dims[0]) ||
        sd->dst_dims[1].kind != PYJIT_SUBSCR_INDEX ||
        sd->dst_dims[1].index.iv_coeff != 0 ||
        (sd->dst_dims[1].index.local_coeff != 0 && sd->dst_dims[1].index.local_coeff != 1) ||
        sd->dst_dims[1].index.local != desc->iv_local ||
        sd->dst_dims[1].index.local2_plus1 != 0 || sd->dst_dims[1].index.offset != 0 ||
        sd->dst_dims[2].kind != PYJIT_SUBSCR_INDEX ||
        sd->dst_dims[2].index.iv_coeff != 1 ||
        sd->dst_dims[2].index.local >= 0 ||
        sd->dst_dims[2].index.local2_plus1 != 0 || sd->dst_dims[2].index.offset != 0 ||
        !numpy_cj_sdim_is_full_slice(&sd->dst_dims[3])) {
        return PYJIT_RESULT_MISS;
    }
    int out_extra = numpy_cj_find_extra(desc, sd->dst_local);
    if (out_extra < 0) {
        return PYJIT_RESULT_MISS;
    }
    /* Resolve inner loop stop (W_out): either inv_local or shape_dim // div */
    int w_stop_inv = -1;
    int w_stop_extra = -1;
    uint8_t w_stop_axis = 0;
    int16_t w_stop_div = 1;
    if (spec->stop_shape_local >= 0) {
        if (spec->stop_attr_name == NULL || !PyUnicode_Check(spec->stop_attr_name) ||
            PyUnicode_CompareWithASCIIString(spec->stop_attr_name, "shape") != 0) {
            return PYJIT_RESULT_MISS;
        }
        w_stop_extra = numpy_cj_find_extra(desc, spec->stop_shape_local);
        if (w_stop_extra < 0) return PYJIT_RESULT_MISS;
        w_stop_axis = spec->stop_shape_axis;
        w_stop_div = spec->stop_shape_div > 1 ? spec->stop_shape_div : 1;
    }
    else if (spec->stop.iv_coeff == 0 && spec->stop.offset == 0 &&
             spec->stop.local >= 0 && spec->stop.local2_plus1 == 0) {
        w_stop_inv = numpy_cj_find_inv(desc, spec->stop.local);
        if (w_stop_inv < 0) return PYJIT_RESULT_MISS;
    }
    else {
        return PYJIT_RESULT_MISS;
    }

    /* Pattern A: Conv2D: np.sum(input[:, i:i+K, j:j+K, :, newaxis] * weights[newaxis, :, :, :], axis=(1,2,3)) */
    if (sd->node_count == 2 && sd->input_count == 2 &&
        sd->nodes[0].binary_op == NB_MULTIPLY &&
        sd->nodes[1].binary_op == 0 && sd->nodes[1].callable != NULL &&
        sd->nodes[1].left == sd->nodes[0].output) {
        int alias = numpy_crossjit_alias_index(sd->nodes[1].callable);
        Py_ssize_t ax3[3] = {1, 2, 3};
        if (alias >= 0 && numpy_crossjit_alias_index_to_op(alias) == NUMPY_CROSSJIT_SUM &&
            numpy_cj_kw_is_axis_tuple(sd->nodes[1].kw_names, sd->nodes[1].kw_val, ax3, 3)) {
            const PyJitLoopOperand *op0 = &sd->inputs[sd->nodes[0].left];
            const PyJitLoopOperand *op1 = &sd->inputs[sd->nodes[0].right];
            if (op0->kind == PYJIT_LOOP_OPERAND_SLICE && op1->kind == PYJIT_LOOP_OPERAND_SLICE) {
                const PyJitLoopOperand *in_op = (op0->ndim == 5 && op1->ndim == 4) ? op0
                                              : (op1->ndim == 5 && op0->ndim == 4) ? op1 : NULL;
                const PyJitLoopOperand *w_op = (in_op == op0) ? op1 : op0;
                if (in_op != NULL &&
                    numpy_cj_sdim_is_full_slice(&in_op->sdims[0]) &&
                    in_op->sdims[1].kind == PYJIT_SUBSCR_SLICE &&
                    in_op->sdims[1].has_start && in_op->sdims[1].has_stop && !in_op->sdims[1].has_step &&
                    in_op->sdims[1].start.iv_coeff == 0 && in_op->sdims[1].start.local == desc->iv_local &&
                    in_op->sdims[1].start.local2_plus1 == 0 && in_op->sdims[1].start.offset == 0 &&
                    in_op->sdims[1].stop.iv_coeff == 0 && in_op->sdims[1].stop.local == desc->iv_local &&
                    in_op->sdims[1].stop.local2_plus1 > 0 && in_op->sdims[1].stop.offset == 0 &&
                    in_op->sdims[2].kind == PYJIT_SUBSCR_SLICE &&
                    in_op->sdims[2].has_start && in_op->sdims[2].has_stop && !in_op->sdims[2].has_step &&
                    in_op->sdims[2].start.iv_coeff == 1 && in_op->sdims[2].start.local < 0 &&
                    in_op->sdims[2].start.offset == 0 &&
                    in_op->sdims[2].stop.iv_coeff == 1 &&
                    in_op->sdims[2].stop.local == in_op->sdims[1].stop.local2_plus1 - 1 &&
                    in_op->sdims[2].stop.offset == 0 &&
                    numpy_cj_sdim_is_full_slice(&in_op->sdims[3]) &&
                    in_op->sdims[4].kind == PYJIT_SUBSCR_NEWAXIS &&
                    w_op->sdims[0].kind == PYJIT_SUBSCR_NEWAXIS &&
                    numpy_cj_sdim_is_full_slice(&w_op->sdims[1]) &&
                    numpy_cj_sdim_is_full_slice(&w_op->sdims[2]) &&
                    numpy_cj_sdim_is_full_slice(&w_op->sdims[3])) {
                    int in_extra = numpy_cj_find_extra(desc, in_op->local);
                    int w_extra = numpy_cj_find_extra(desc, w_op->local);
                    int k_inv = numpy_cj_find_inv(desc, in_op->sdims[2].stop.local);
                    if (in_extra >= 0 && w_extra >= 0 && k_inv >= 0) {
                        NumpyCrossJitLoopState *lp = PyMem_Calloc(1, sizeof(*lp));
                        if (lp == NULL) {
                            PyErr_NoMemory();
                            return PYJIT_RESULT_ERROR;
                        }
                        lp->kind = NUMPY_LOOP_PLAN_CONV2D;
                        lp->conv_in_extra = (int8_t)in_extra;
                        lp->conv_w_extra = (int8_t)w_extra;
                        lp->conv_out_extra = (int8_t)out_extra;
                        lp->conv_k_inv = (int8_t)k_inv;
                        lp->conv_w_stop_inv = (int8_t)w_stop_inv;
                        lp->conv_w_stop_extra = (int8_t)w_stop_extra;
                        lp->conv_w_stop_axis = w_stop_axis;
                        lp->conv_w_stop_div = w_stop_div;
                        lp->conv_alias_idx = alias;
                        lp->builtin_ufunc_mask = (1u << 0) | (1u << 2); /* add, mul */
                        return numpy_crossjit_wrap_loop_plan(lp, out_plan);
                    }
                }
            }
        }
    }

    /* Pattern B: MaxPool2D 2x2: np.max(x[:, 2*i:2*i+2, 2*j:2*j+2, :], axis=(1,2)) */
    if (sd->node_count == 1 && sd->input_count == 1 &&
        sd->nodes[0].binary_op == 0 && sd->nodes[0].callable != NULL &&
        sd->nodes[0].left == 0) {
        int alias = numpy_crossjit_alias_index(sd->nodes[0].callable);
        int op_id = alias >= 0 ? numpy_crossjit_alias_index_to_op(alias) : -1;
        Py_ssize_t ax2[2] = {1, 2};
        if (alias >= 0 && (op_id == NUMPY_CROSSJIT_MAX || op_id == NUMPY_CROSSJIT_AMAX) &&
            numpy_cj_kw_is_axis_tuple(sd->nodes[0].kw_names, sd->nodes[0].kw_val, ax2, 2)) {
            const PyJitLoopOperand *in_op = &sd->inputs[0];
            if (in_op->kind == PYJIT_LOOP_OPERAND_SLICE && in_op->ndim == 4 &&
                numpy_cj_sdim_is_full_slice(&in_op->sdims[0]) &&
                in_op->sdims[1].kind == PYJIT_SUBSCR_SLICE &&
                in_op->sdims[1].has_start && in_op->sdims[1].has_stop && !in_op->sdims[1].has_step &&
                in_op->sdims[1].start.iv_coeff == 0 && in_op->sdims[1].start.local == desc->iv_local &&
                in_op->sdims[1].start.local_coeff == 2 && in_op->sdims[1].start.offset == 0 &&
                in_op->sdims[1].stop.iv_coeff == 0 && in_op->sdims[1].stop.local == desc->iv_local &&
                in_op->sdims[1].stop.local_coeff == 2 && in_op->sdims[1].stop.offset == 2 &&
                in_op->sdims[2].kind == PYJIT_SUBSCR_SLICE &&
                in_op->sdims[2].has_start && in_op->sdims[2].has_stop && !in_op->sdims[2].has_step &&
                in_op->sdims[2].start.iv_coeff == 2 && in_op->sdims[2].start.local < 0 &&
                in_op->sdims[2].start.offset == 0 &&
                in_op->sdims[2].stop.iv_coeff == 2 && in_op->sdims[2].stop.local < 0 &&
                in_op->sdims[2].stop.offset == 2 &&
                numpy_cj_sdim_is_full_slice(&in_op->sdims[3])) {
                int in_extra = numpy_cj_find_extra(desc, in_op->local);
                if (in_extra >= 0) {
                    NumpyCrossJitLoopState *lp = PyMem_Calloc(1, sizeof(*lp));
                    if (lp == NULL) {
                        PyErr_NoMemory();
                        return PYJIT_RESULT_ERROR;
                    }
                    lp->kind = NUMPY_LOOP_PLAN_MAXPOOL2D;
                    lp->conv_in_extra = (int8_t)in_extra;
                    lp->conv_w_extra = -1;
                    lp->conv_out_extra = (int8_t)out_extra;
                    lp->conv_k_inv = -1;
                    lp->conv_w_stop_inv = (int8_t)w_stop_inv;
                    lp->conv_w_stop_extra = (int8_t)w_stop_extra;
                    lp->conv_w_stop_axis = w_stop_axis;
                    lp->conv_w_stop_div = w_stop_div;
                    lp->conv_alias_idx = alias;
                    return numpy_crossjit_wrap_loop_plan(lp, out_plan);
                }
            }
        }
    }
    return PYJIT_RESULT_MISS;
}

static int
numpy_cj_sdim_is_const_2d(const PyJitLoopSliceDim *d)
{
    if (d->kind == PYJIT_SUBSCR_INDEX) {
        return d->index.iv_coeff == 0 && d->index.local < 0 && d->index.local2_plus1 == 0;
    }
    if (d->kind == PYJIT_SUBSCR_SLICE) {
        if (d->has_step) return 0;
        if (d->has_start && (d->start.iv_coeff != 0 || d->start.local >= 0 || d->start.local2_plus1 != 0)) return 0;
        if (d->has_stop && (d->stop.iv_coeff != 0 || d->stop.local >= 0 || d->stop.local2_plus1 != 0)) return 0;
        return 1;
    }
    return 0;
}

static int
numpy_cj_resolve_const_dim(const PyJitLoopSliceDim *d, npy_intp dim_len,
                           npy_intp *out_start, npy_intp *out_len)
{
    if (d->kind == PYJIT_SUBSCR_INDEX) {
        npy_intp idx = d->index.offset;
        if (idx < 0) idx += dim_len;
        if (idx < 0 || idx >= dim_len) return 0;
        *out_start = idx;
        *out_len = 1;
        return 1;
    }
    npy_intp s = d->has_start ? d->start.offset : 0;
    npy_intp e = d->has_stop ? d->stop.offset : dim_len;
    if (s < 0) s += dim_len;
    if (e < 0) e += dim_len;
    if (s < 0) s = 0;
    if (s > dim_len) s = dim_len;
    if (e < 0) e = 0;
    if (e > dim_len) e = dim_len;
    if (e <= s) return 0;
    *out_start = s;
    *out_len = e - s;
    return 1;
}

static PyJitResult
numpy_crossjit_try_prepare_pingpong(const PyJitLoopDesc *desc,
                                    PyJitExecPlan **out_plan)
{
    if (desc->inner_loop_count != 0 || desc->stmt_count < 2 ||
        desc->stmt_count > PYJIT_LOOP_MAX_STMTS ||
        desc->stmts[0].kind != PYJIT_LOOP_STMT_METHOD_CALL0 ||
        desc->stmts[0].rhs.const_obj == NULL ||
        !PyUnicode_Check(desc->stmts[0].rhs.const_obj) ||
        PyUnicode_CompareWithASCIIString(desc->stmts[0].rhs.const_obj, "copy") != 0) {
        return PYJIT_RESULT_MISS;
    }
    int16_t p_local = desc->stmts[0].rhs.container_local;
    int16_t pn_local = desc->stmts[0].target_local;
    if (p_local < 0 || pn_local < 0 || p_local == pn_local) {
        return PYJIT_RESULT_MISS;
    }
    int p_extra = numpy_cj_find_extra(desc, p_local);
    int pn_extra = numpy_cj_find_extra(desc, pn_local);
    if (p_extra < 0 || pn_extra < 0) {
        return PYJIT_RESULT_MISS;
    }
    uint8_t nstmts = (uint8_t)(desc->stmt_count - 1);
    NumpyPingPongStmt *stmts = PyMem_Calloc(nstmts, sizeof(*stmts));
    if (stmts == NULL) {
        PyErr_NoMemory();
        return PYJIT_RESULT_ERROR;
    }
    uint32_t ufunc_mask = 0;
    for (uint8_t k = 0; k < nstmts; k++) {
        uint8_t s = (uint8_t)(k + 1);
        if (desc->stmts[s].kind != PYJIT_LOOP_STMT_SLICE_DAG) {
            PyMem_Free(stmts);
            return PYJIT_RESULT_MISS;
        }
        const PyJitLoopSliceDag *sd = &desc->slice_dags[s];
        if (sd->is_inplace || sd->dst_local != p_local || sd->dst_ndim != 2 ||
            sd->input_count == 0 || sd->input_count > PYJIT_LOOP_MAX_DAG_INPUTS ||
            sd->node_count > PYJIT_LOOP_MAX_DAG_NODES ||
            !numpy_cj_sdim_is_const_2d(&sd->dst_dims[0]) ||
            !numpy_cj_sdim_is_const_2d(&sd->dst_dims[1])) {
            PyMem_Free(stmts);
            return PYJIT_RESULT_MISS;
        }
        NumpyPingPongStmt *ps = &stmts[k];
        ps->dst_dims[0] = sd->dst_dims[0];
        ps->dst_dims[1] = sd->dst_dims[1];
        ps->input_count = sd->input_count;
        ps->node_count = sd->node_count;
        ps->output_slot = sd->output_slot;
        for (uint8_t i = 0; i < sd->input_count; i++) {
            const PyJitLoopOperand *op = &sd->inputs[i];
            NumpyLoopDagInputPlan *ip = &ps->inputs[i];
            ip->kind = op->kind;
            ip->extra_slot = -1;
            if (op->kind == PYJIT_LOOP_OPERAND_SLICE) {
                if (op->ndim != 2 ||
                    !numpy_cj_sdim_is_const_2d(&op->sdims[0]) ||
                    !numpy_cj_sdim_is_const_2d(&op->sdims[1])) {
                    PyMem_Free(stmts);
                    return PYJIT_RESULT_MISS;
                }
                int es = numpy_cj_find_extra(desc, op->local);
                if (es < 0) { PyMem_Free(stmts); return PYJIT_RESULT_MISS; }
                ip->extra_slot = (int8_t)es;
                ip->ndim = 2;
                ip->sdims[0] = op->sdims[0];
                ip->sdims[1] = op->sdims[1];
            }
            else if (op->kind == PYJIT_LOOP_OPERAND_SCALAR_LOCAL) {
                int es = numpy_cj_find_extra(desc, op->local);
                if (es < 0) { PyMem_Free(stmts); return PYJIT_RESULT_MISS; }
                ip->extra_slot = (int8_t)es;
            }
            else if (op->kind == PYJIT_LOOP_OPERAND_CONST) {
                if (op->const_obj == NULL) { PyMem_Free(stmts); return PYJIT_RESULT_MISS; }
                double v = PyFloat_AsDouble(op->const_obj);
                if (v == -1.0 && PyErr_Occurred()) {
                    PyErr_Clear();
                    PyMem_Free(stmts);
                    return PYJIT_RESULT_MISS;
                }
                ip->const_val = v;
            }
            else {
                PyMem_Free(stmts);
                return PYJIT_RESULT_MISS;
            }
        }
        for (uint8_t n = 0; n < sd->node_count; n++) {
            if (sd->nodes[n].callable != NULL) {
                PyMem_Free(stmts);
                return PYJIT_RESULT_MISS;
            }
            uint8_t cj_op = 0;
            if (sd->nodes[n].binary_op == NB_POWER) {
                cj_op = NUMPY_CJ_LOOP_OP_POWER;
            }
            else if (!numpy_loop_map_nb_op(sd->nodes[n].binary_op, &cj_op) ||
                     cj_op == CJ_OP_NEGATIVE) {
                PyMem_Free(stmts);
                return PYJIT_RESULT_MISS;
            }
            else {
                ufunc_mask |= numpy_crossjit_cj_op_builtin_mask(cj_op);
            }
            ps->nodes[n] = (CjKernelNode){
                .op = cj_op,
                .left = sd->nodes[n].left,
                .right = sd->nodes[n].right,
                .output = sd->nodes[n].output,
            };
        }
        /* Build folded non-scalar DAG for Tier-B LLVM ORC 1D compilation. */
        if (ps->node_count > 0) {
            enum { PP_MAX_S = PYJIT_LOOP_MAX_DAG_INPUTS + PYJIT_LOOP_MAX_DAG_NODES };
            uint8_t is_sc[PP_MAX_S];
            int16_t slot_map[PP_MAX_S];
            memset(is_sc, 0, sizeof(is_sc));
            for (int t = 0; t < PP_MAX_S; t++) slot_map[t] = -1;
            for (uint8_t i = 0; i < ps->input_count; i++) {
                if (ps->inputs[i].kind != PYJIT_LOOP_OPERAND_SLICE) is_sc[i] = 1;
            }
            for (uint8_t n = 0; n < ps->node_count; n++) {
                if (is_sc[ps->nodes[n].left] && is_sc[ps->nodes[n].right]) {
                    is_sc[ps->nodes[n].output] = 1;
                }
            }
            int fok = !is_sc[ps->output_slot];
            uint8_t fin = 0, fnodes = 0;
            uint32_t smask = 0;
            /* Collect unique non-scalar inputs and folded scalar references first. */
            for (uint8_t n = 0; n < ps->node_count && fok; n++) {
                if (is_sc[ps->nodes[n].output]) continue;
                if (ps->nodes[n].op == NUMPY_CJ_LOOP_OP_POWER) { fok = 0; break; }
                uint8_t refs[2] = { ps->nodes[n].left, ps->nodes[n].right };
                for (int r = 0; r < 2; r++) {
                    uint8_t orig = refs[r];
                    if (orig < ps->input_count || is_sc[orig]) {
                        if (slot_map[orig] < 0) {
                            if (fin >= CJ_MAX_INPUTS) { fok = 0; break; }
                            slot_map[orig] = (int16_t)fin;
                            ps->folded_src_slot[fin] = orig;
                            if (is_sc[orig]) smask |= (1u << fin);
                            fin++;
                        }
                    }
                }
            }
            for (uint8_t n = 0; n < ps->node_count && fok; n++) {
                uint8_t orig_out = ps->nodes[n].output;
                if (is_sc[orig_out]) continue;
                if (fnodes >= CJ_MAX_NODES) { fok = 0; break; }
                int16_t ml = slot_map[ps->nodes[n].left];
                int16_t mr = slot_map[ps->nodes[n].right];
                if (ml < 0 || mr < 0) { fok = 0; break; }
                uint8_t fout = (uint8_t)(fin + fnodes);
                slot_map[orig_out] = (int16_t)fout;
                ps->folded_nodes[fnodes++] = (CjKernelNode){
                    .op = ps->nodes[n].op,
                    .left = (uint8_t)ml,
                    .right = (uint8_t)mr,
                    .output = fout,
                };
            }
            if (fok && fnodes > 0 && slot_map[ps->output_slot] >= 0) {
                ps->folded_ok = 1;
                ps->folded_in_count = fin;
                ps->folded_node_count = fnodes;
                ps->folded_out_slot = (uint8_t)slot_map[ps->output_slot];
                ps->folded_scalar_mask = smask;
            }
        }
    }
    NumpyCrossJitLoopState *lp = PyMem_Calloc(1, sizeof(*lp));
    if (lp == NULL) {
        PyMem_Free(stmts);
        PyErr_NoMemory();
        return PYJIT_RESULT_ERROR;
    }
    lp->kind = NUMPY_LOOP_PLAN_POISSON_PINGPONG;
    lp->pp_p_extra = (int8_t)p_extra;
    lp->pp_pn_extra = (int8_t)pn_extra;
    lp->pp_stmt_count = nstmts;
    lp->pp_stmts = stmts;
    lp->builtin_ufunc_mask = ufunc_mask;
    return numpy_crossjit_wrap_loop_plan(lp, out_plan);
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
    /* Pattern 0-pp: Generic copy() Ping-Pong multi-statement 2D slice-DAG loop */
    if (desc->inner_loop_count == 0 && desc->stmt_count >= 2 &&
        desc->stmts[0].kind == PYJIT_LOOP_STMT_METHOD_CALL0) {
        PyJitResult r = numpy_crossjit_try_prepare_pingpong(desc, out_plan);
        if (r != PYJIT_RESULT_MISS) {
            return r;
        }
    }
    /* Pattern 0-conv: 2D sliding-window Conv2D / MaxPool2D */
    if (desc->inner_loop_count == 1 && desc->stmt_count == 1 &&
        desc->stmts[0].kind == PYJIT_LOOP_STMT_INNER_LOOP) {
        PyJitResult r = numpy_crossjit_try_prepare_conv2d_or_maxpool(desc, out_plan);
        if (r != PYJIT_RESULT_MISS) {
            return r;
        }
    }
    /* Pattern 0-nested: 2D nested counted loop (seidel_2d, syr2k, syrk, lu, ludcmp) */
    if (desc->inner_loop_count > 0 && desc->stmt_count >= 1 &&
        desc->stmt_count <= PYJIT_LOOP_MAX_STMTS) {
        NumpyCrossJitLoopState *lp = PyMem_Calloc(1, sizeof(*lp));
        if (lp == NULL) {
            PyErr_NoMemory();
            return PYJIT_RESULT_ERROR;
        }
        lp->kind = NUMPY_LOOP_PLAN_NESTED_2D;
        lp->sub_count = desc->stmt_count;
        lp->dst_extra_slot = -1;
        int ok = 1;
        for (uint8_t s = 0; s < desc->stmt_count; s++) {
            if (desc->stmts[s].kind == PYJIT_LOOP_STMT_SLICE_DAG) {
                lp->nested_stmt_is_inner[s] = 0;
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
            else if (desc->stmts[s].kind == PYJIT_LOOP_STMT_INNER_LOOP) {
                int il_idx = desc->stmts[s].binary_op;
                if (il_idx < 0 || il_idx >= (int)desc->inner_loop_count ||
                    desc->inner_loops[il_idx].body == NULL) {
                    ok = 0;
                    numpy_crossjit_free_loop_state(lp);
                    break;
                }
                const PyJitInnerLoopSpec *spec = &desc->inner_loops[il_idx];
                const PyJitLoopDesc *inner_desc = spec->body;
                PyJitExecPlan *sub_exec = NULL;
                PyJitResult r = numpy_crossjit_prepare_loop(inner_desc, container, &sub_exec);
                if (r != PYJIT_RESULT_HIT || sub_exec == NULL || sub_exec->loop == NULL) {
                    if (sub_exec != NULL) {
                        numpy_crossjit_free_loop_state(sub_exec->loop);
                        PyMem_Free(sub_exec);
                    }
                    ok = 0;
                    numpy_crossjit_free_loop_state(lp);
                    if (r == PYJIT_RESULT_ERROR) return PYJIT_RESULT_ERROR;
                    break;
                }
                lp->sub_plans[s] = sub_exec->loop;
                sub_exec->loop = NULL;
                PyMem_Free(sub_exec);

                if ((spec->start_shape_local >= 0 &&
                     (spec->start_attr_name == NULL || !PyUnicode_Check(spec->start_attr_name) ||
                      PyUnicode_CompareWithASCIIString(spec->start_attr_name, "shape") != 0)) ||
                    (spec->stop_shape_local >= 0 &&
                     (spec->stop_attr_name == NULL || !PyUnicode_Check(spec->stop_attr_name) ||
                      PyUnicode_CompareWithASCIIString(spec->stop_attr_name, "shape") != 0))) {
                    ok = 0;
                    numpy_crossjit_free_loop_state(lp);
                    break;
                }
                lp->nested_stmt_is_inner[s] = 1;
                lp->nested_inner_spec[s] = *spec;
                lp->nested_inner_spec[s].body = NULL; /* not owned by provider */
                lp->nested_inner_spec[s].start_attr_name = NULL;
                lp->nested_inner_spec[s].stop_attr_name = NULL;
                lp->nested_start_inv[s] = spec->has_start && spec->start_shape_local < 0 ?
                    numpy_loop_find_inv_slot(desc, spec->start.local) : -1;
                lp->nested_stop_inv[s] = spec->stop_shape_local < 0 ?
                    numpy_loop_find_inv_slot(desc, spec->stop.local) : -1;
                lp->nested_start_shape_extra[s] = spec->start_shape_local >= 0 ?
                    numpy_loop_find_extra_slot(desc, spec->start_shape_local) : -1;
                lp->nested_stop_shape_extra[s] = spec->stop_shape_local >= 0 ?
                    numpy_loop_find_extra_slot(desc, spec->stop_shape_local) : -1;
                lp->nested_inner_cont_extra[s] =
                    numpy_loop_find_extra_slot(desc, inner_desc->container_local);
                lp->nested_inner_inv_count[s] = inner_desc->inv_local_count;
                for (uint8_t k = 0; k < inner_desc->inv_local_count; k++) {
                    int16_t loc = inner_desc->inv_locals[k];
                    if (loc == desc->iv_local) {
                        lp->nested_inner_inv_map[s][k] = -2; /* outer iv */
                    }
                    else {
                        lp->nested_inner_inv_map[s][k] = numpy_loop_find_inv_slot(desc, loc);
                    }
                }
                lp->nested_inner_extra_count[s] = inner_desc->extra_local_count;
                for (uint8_t k = 0; k < inner_desc->extra_local_count; k++) {
                    lp->nested_inner_extra_map[s][k] =
                        numpy_loop_find_extra_slot(desc, inner_desc->extra_locals[k]);
                }
                lp->builtin_ufunc_mask |= lp->sub_plans[s]->builtin_ufunc_mask;
            }
            else {
                ok = 0;
                numpy_crossjit_free_loop_state(lp);
                break;
            }
        }
        if (ok) {
            /* Pre-verify static 9-point Gauss-Seidel topology once at prepare time. */
            if (lp->sub_count == 2 && !lp->nested_stmt_is_inner[0] && lp->nested_stmt_is_inner[1] &&
                lp->sub_plans[0]->kind == NUMPY_LOOP_PLAN_SLICE_DAG &&
                lp->sub_plans[0]->dag_is_inplace && lp->sub_plans[0]->dst_ndim == 2 &&
                lp->sub_plans[0]->dag_input_count == 8 && lp->sub_plans[0]->dag_node_count == 7 &&
                lp->sub_plans[1]->kind == NUMPY_LOOP_PLAN_AFFINE_RECURRENCE &&
                lp->sub_plans[1]->const_val != 0.0) {
                const NumpyCrossJitLoopState *sp0 = lp->sub_plans[0];
                const NumpyCrossJitLoopState *sp1 = lp->sub_plans[1];
                int static_ok =
                    sp0->dst_dims[0].kind == PYJIT_SUBSCR_INDEX && sp0->dst_dims[0].index.iv_coeff == 1 && sp0->dst_dims[0].index.offset == 0 &&
                    sp0->dst_idx_inv[0] < 0 &&
                    sp0->dst_dims[1].kind == PYJIT_SUBSCR_SLICE && sp0->dst_dims[1].has_start && sp0->dst_dims[1].has_stop && !sp0->dst_dims[1].has_step &&
                    sp0->dst_dims[1].start.iv_coeff == 0 && sp0->dst_dims[1].start.offset == 1 && sp0->dst_start_inv[1] < 0 &&
                    sp0->dst_dims[1].stop.iv_coeff == 0 && sp0->dst_dims[1].stop.offset == -1 && sp0->dst_stop_inv[1] < 0 &&
                    sp1->ndim == 2 && sp1->op == CJ_OP_ADD &&
                    sp1->idx[0].iv_coeff == 0 && sp1->idx[0].offset == 0 &&
                    sp1->idx_inv_slot[0] >= 0 && lp->nested_inner_inv_map[1][sp1->idx_inv_slot[0]] == -2 &&
                    sp1->src_idx[0].iv_coeff == 0 && sp1->src_idx[0].offset == 0 &&
                    sp1->src_inv_slot[0] >= 0 && lp->nested_inner_inv_map[1][sp1->src_inv_slot[0]] == -2 &&
                    sp1->idx[1].iv_coeff == 1 && sp1->idx[1].offset == 0 && sp1->idx_inv_slot[1] < 0 &&
                    sp1->src_idx[1].iv_coeff == 1 && sp1->src_idx[1].offset == -1 && sp1->src_inv_slot[1] < 0 &&
                    !lp->nested_inner_spec[1].has_step &&
                    lp->nested_inner_spec[1].start.iv_coeff == 0 && lp->nested_inner_spec[1].stop.iv_coeff == 0;
                for (uint8_t n = 0; n < 7 && static_ok; n++) {
                    if (sp0->dag_nodes[n].op != CJ_OP_ADD) static_ok = 0;
                }
                if (static_ok) {
                    uint8_t use_cnt[15] = {0};
                    for (uint8_t n = 0; n < 7; n++) {
                        uint8_t l = sp0->dag_nodes[n].left;
                        uint8_t r = sp0->dag_nodes[n].right;
                        uint8_t o = sp0->dag_nodes[n].output;
                        if (l >= (uint8_t)(8 + n) || r >= (uint8_t)(8 + n) || o != (uint8_t)(8 + n)) {
                            static_ok = 0;
                            break;
                        }
                        use_cnt[l]++;
                        use_cnt[r]++;
                    }
                    if (static_ok && sp0->dag_output_slot != 14) static_ok = 0;
                    for (uint8_t s = 0; s < 14 && static_ok; s++) {
                        if (use_cnt[s] != 1) static_ok = 0;
                    }
                }
                if (static_ok) {
                    uint16_t seen = 0;
                    for (uint8_t k = 0; k < 8; k++) {
                        const NumpyLoopDagInputPlan *ip = &sp0->dag_inputs[k];
                        if (ip->kind != PYJIT_LOOP_OPERAND_SLICE || ip->ndim != 2 ||
                            ip->sdims[0].kind != PYJIT_SUBSCR_INDEX || ip->sdims[0].index.iv_coeff != 1 || ip->idx_inv[0] >= 0 ||
                            ip->sdims[1].kind != PYJIT_SUBSCR_SLICE || ip->sdims[1].has_step ||
                            ip->sdims[1].start.iv_coeff != 0 || ip->sdims[1].stop.iv_coeff != 0 ||
                            ip->start_inv[1] >= 0 || ip->stop_inv[1] >= 0) {
                            static_ok = 0;
                            break;
                        }
                        npy_intp ro = ip->sdims[0].index.offset;
                        npy_intp c0 = ip->sdims[1].has_start ? ip->sdims[1].start.offset : 0;
                        npy_intp c1_off = ip->sdims[1].has_stop ? ip->sdims[1].stop.offset : 0;
                        if (ro < -1 || ro > 1 || c0 < 0 || c0 > 2 ||
                            (c0 == 0 && !(ip->sdims[1].has_stop && c1_off == -2)) ||
                            (c0 == 1 && !(ip->sdims[1].has_stop && c1_off == -1)) ||
                            (c0 == 2 && ip->sdims[1].has_stop)) {
                            static_ok = 0;
                            break;
                        }
                        uint16_t bit = (uint16_t)(1u << ((ro + 1) * 3 + c0));
                        if ((seen & bit) != 0) {
                            static_ok = 0;
                            break;
                        }
                        seen |= bit;
                    }
                    if (static_ok && seen == (0x1FFu & ~(1u << 3))) {
                        lp->seidel_static_ok = 1;
                    }
                }
            }
            return numpy_crossjit_wrap_loop_plan(lp, out_plan);
        }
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
    ctx.fp_policy = g_numpy_crossjit_fp_policy;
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
            ctx.fp_policy = g_numpy_crossjit_fp_policy;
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

static inline int
numpy_crossjit_all_abs_le_f64(const double *p, npy_intp n, double lim)
{
    npy_intp i = 0;
#if defined(CJ_SIMD_NEON)
    if (n >= 8) {
        float64x2_t vlim = vdupq_n_f64(lim);
        uint64x2_t ok0 = vdupq_n_u64(~UINT64_C(0));
        uint64x2_t ok1 = ok0, ok2 = ok0, ok3 = ok0;
        for (; i + 8 <= n; i += 8) {
            ok0 = vandq_u64(ok0, vcleq_f64(vabsq_f64(vld1q_f64(p + i)),     vlim));
            ok1 = vandq_u64(ok1, vcleq_f64(vabsq_f64(vld1q_f64(p + i + 2)), vlim));
            ok2 = vandq_u64(ok2, vcleq_f64(vabsq_f64(vld1q_f64(p + i + 4)), vlim));
            ok3 = vandq_u64(ok3, vcleq_f64(vabsq_f64(vld1q_f64(p + i + 6)), vlim));
        }
        uint64x2_t all = vandq_u64(vandq_u64(ok0, ok1), vandq_u64(ok2, ok3));
        if ((vgetq_lane_u64(all, 0) & vgetq_lane_u64(all, 1)) == 0) {
            return 0;
        }
    }
#endif
    for (; i < n; i++) {
        if (!(fabs(p[i]) <= lim)) {
            return 0;
        }
    }
    return 1;
}

static inline int
numpy_crossjit_all_abs_le_f32(const float *p, npy_intp n, float lim)
{
    npy_intp i = 0;
#if defined(CJ_SIMD_NEON)
    if (n >= 16) {
        float32x4_t vlim = vdupq_n_f32(lim);
        uint32x4_t ok0 = vdupq_n_u32(~UINT32_C(0));
        uint32x4_t ok1 = ok0, ok2 = ok0, ok3 = ok0;
        for (; i + 16 <= n; i += 16) {
            ok0 = vandq_u32(ok0, vcleq_f32(vabsq_f32(vld1q_f32(p + i)),      vlim));
            ok1 = vandq_u32(ok1, vcleq_f32(vabsq_f32(vld1q_f32(p + i + 4)),  vlim));
            ok2 = vandq_u32(ok2, vcleq_f32(vabsq_f32(vld1q_f32(p + i + 8)),  vlim));
            ok3 = vandq_u32(ok3, vcleq_f32(vabsq_f32(vld1q_f32(p + i + 12)), vlim));
        }
        uint32x4_t all = vandq_u32(vandq_u32(ok0, ok1), vandq_u32(ok2, ok3));
        if (vminvq_u32(all) == 0) {
            return 0;
        }
    }
#endif
    for (; i < n; i++) {
        if (!(fabsf(p[i]) <= lim)) {
            return 0;
        }
    }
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
    if (lp->kind == NUMPY_LOOP_PLAN_POISSON_PINGPONG) {
        static _Thread_local void *g_pp_scratch = NULL;
        static _Thread_local size_t g_pp_scratch_bytes = 0;
        if (args->len <= 0 || lp->pp_stmts == NULL || lp->pp_stmt_count == 0) {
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
        PyObject *p_obj = args->extra_objs[lp->pp_p_extra];
        if (!p_obj || !PyArray_CheckExact(p_obj)) {
            return PYJIT_RESULT_MISS;
        }
        PyArrayObject *p_arr = (PyArrayObject *)p_obj;
        int dt = PyArray_TYPE(p_arr);
        if ((dt != NPY_DOUBLE && dt != NPY_FLOAT) ||
            PyArray_NDIM(p_arr) != 2 || !PyArray_IS_C_CONTIGUOUS(p_arr) ||
            !PyArray_ISWRITEABLE(p_arr) || !PyArray_ISNOTSWAPPED(p_arr)) {
            return PYJIT_RESULT_MISS;
        }
        if (lp->builtin_ufunc_mask != 0 &&
            !numpy_crossjit_verify_builtin_mask(lp->builtin_ufunc_mask, dt)) {
            return PYJIT_RESULT_MISS;
        }
        npy_intp ny = PyArray_DIM(p_arr, 0);
        npy_intp nx = PyArray_DIM(p_arr, 1);
        size_t item = (dt == NPY_DOUBLE) ? sizeof(double) : sizeof(float);
        size_t p_bytes = (size_t)ny * (size_t)nx * item;
        if (ny <= 0 || nx <= 0) {
            return PYJIT_RESULT_MISS;
        }
        if (p_bytes > g_pp_scratch_bytes) {
            void *nb = realloc(g_pp_scratch, p_bytes);
            if (nb == NULL) return PYJIT_RESULT_MISS;
            g_pp_scratch = nb;
            g_pp_scratch_bytes = p_bytes;
        }

        /* Pre-resolve all statements' bounds, pointers, and constant-folded scalars ONCE. */
        enum { PP_MAX_SLOTS = PYJIT_LOOP_MAX_DAG_INPUTS + PYJIT_LOOP_MAX_DAG_NODES };
        struct {
            npy_intp dy0, dx0, H, W;
            const void *src_base[PYJIT_LOOP_MAX_DAG_INPUTS];
            npy_intp src_nx[PYJIT_LOOP_MAX_DAG_INPUTS];
            npy_intp sy0[PYJIT_LOOP_MAX_DAG_INPUTS];
            npy_intp sx0[PYJIT_LOOP_MAX_DAG_INPUTS];
            uint8_t is_scalar[PP_MAX_SLOTS];
            double sval[PP_MAX_SLOTS];
            CjTierBRowFn row_fn;
            const void *f_in_ptrs[CJ_MAX_INPUTS];
            intptr_t f_mstrides[CJ_MAX_INPUTS];
            intptr_t f_ystrides[CJ_MAX_INPUTS];
        } rstmts[PYJIT_LOOP_MAX_STMTS];

        for (uint8_t k = 0; k < lp->pp_stmt_count; k++) {
            const NumpyPingPongStmt *ps = &lp->pp_stmts[k];
            memset(&rstmts[k], 0, sizeof(rstmts[k]));
            if (!numpy_cj_resolve_const_dim(&ps->dst_dims[0], ny, &rstmts[k].dy0, &rstmts[k].H) ||
                !numpy_cj_resolve_const_dim(&ps->dst_dims[1], nx, &rstmts[k].dx0, &rstmts[k].W)) {
                return PYJIT_RESULT_MISS;
            }
            for (uint8_t i = 0; i < ps->input_count; i++) {
                const NumpyLoopDagInputPlan *ip = &ps->inputs[i];
                if (ip->kind == PYJIT_LOOP_OPERAND_CONST) {
                    rstmts[k].is_scalar[i] = 1;
                    rstmts[k].sval[i] = ip->const_val;
                }
                else if (ip->kind == PYJIT_LOOP_OPERAND_SCALAR_LOCAL) {
                    PyObject *so = args->extra_objs[ip->extra_slot];
                    if (so == NULL) return PYJIT_RESULT_MISS;
                    double v = PyFloat_AsDouble(so);
                    if (v == -1.0 && PyErr_Occurred()) {
                        PyErr_Clear();
                        return PYJIT_RESULT_MISS;
                    }
                    rstmts[k].is_scalar[i] = 1;
                    rstmts[k].sval[i] = v;
                }
                else if (ip->kind == PYJIT_LOOP_OPERAND_SLICE) {
                    npy_intp sny = ny, snx = nx;
                    if (ip->extra_slot == lp->pp_pn_extra) {
                        rstmts[k].src_base[i] = g_pp_scratch;
                    }
                    else if (ip->extra_slot == lp->pp_p_extra) {
                        rstmts[k].src_base[i] = PyArray_DATA(p_arr);
                    }
                    else {
                        PyObject *ao = args->extra_objs[ip->extra_slot];
                        if (!ao || !PyArray_CheckExact(ao)) return PYJIT_RESULT_MISS;
                        PyArrayObject *a = (PyArrayObject *)ao;
                        if (PyArray_TYPE(a) != dt || PyArray_NDIM(a) != 2 ||
                            !PyArray_IS_C_CONTIGUOUS(a) || !PyArray_ISNOTSWAPPED(a)) {
                            return PYJIT_RESULT_MISS;
                        }
                        if (a != p_arr && numpy_crossjit_store_alias_check(
                                PyArray_BYTES(p_arr), 2, PyArray_DIMS(p_arr),
                                PyArray_STRIDES(p_arr), (npy_intp)item, a) != 1) {
                            return PYJIT_RESULT_MISS;
                        }
                        sny = PyArray_DIM(a, 0);
                        snx = PyArray_DIM(a, 1);
                        rstmts[k].src_base[i] = PyArray_DATA(a);
                    }
                    npy_intp sH = 0, sW = 0;
                    if (!numpy_cj_resolve_const_dim(&ip->sdims[0], sny, &rstmts[k].sy0[i], &sH) ||
                        !numpy_cj_resolve_const_dim(&ip->sdims[1], snx, &rstmts[k].sx0[i], &sW) ||
                        sH != rstmts[k].H || sW != rstmts[k].W) {
                        return PYJIT_RESULT_MISS;
                    }
                    rstmts[k].src_nx[i] = snx;
                }
                else {
                    return PYJIT_RESULT_MISS;
                }
            }
            /* Constant-fold all scalar-only DAG nodes once before the q loop. */
            for (uint8_t n = 0; n < ps->node_count; n++) {
                uint8_t l = ps->nodes[n].left;
                uint8_t r = ps->nodes[n].right;
                uint8_t o = ps->nodes[n].output;
                if (rstmts[k].is_scalar[l] && rstmts[k].is_scalar[r]) {
                    double a = rstmts[k].sval[l], b = rstmts[k].sval[r], res = 0.0;
                    switch (ps->nodes[n].op) {
                        case CJ_OP_ADD: res = a + b; break;
                        case CJ_OP_SUBTRACT: res = a - b; break;
                        case CJ_OP_MULTIPLY: res = a * b; break;
                        case CJ_OP_TRUE_DIVIDE: res = a / b; break;
                        case NUMPY_CJ_LOOP_OP_POWER: res = pow(a, b); break;
                        default: return PYJIT_RESULT_MISS;
                    }
                    rstmts[k].is_scalar[o] = 1;
                    rstmts[k].sval[o] = res;
                }
            }
            /* Resolve Tier-B LLVM ORC 1D row/col kernel once per call. */
            if (dt == NPY_DOUBLE && ps->folded_ok) {
                int is_col = (rstmts[k].W == 1);
                intptr_t len_1d = is_col ? (intptr_t)rstmts[k].H : (intptr_t)rstmts[k].W;
                intptr_t out_st_1d = is_col ? (intptr_t)(nx * (npy_intp)sizeof(double)) : (intptr_t)sizeof(double);
                intptr_t strides_1d[CJ_MAX_INPUTS][NPY_MAXDIMS] = {{0}};
                for (uint8_t fi = 0; fi < ps->folded_in_count; fi++) {
                    uint8_t orig = ps->folded_src_slot[fi];
                    if (ps->folded_scalar_mask & (1u << fi)) {
                        rstmts[k].f_in_ptrs[fi] = &rstmts[k].sval[orig];
                        rstmts[k].f_mstrides[fi] = 0;
                        rstmts[k].f_ystrides[fi] = 0;
                        strides_1d[fi][0] = 0;
                    }
                    else {
                        const double *sb = (const double *)rstmts[k].src_base[orig];
                        npy_intp snx = rstmts[k].src_nx[orig];
                        rstmts[k].f_in_ptrs[fi] = sb + rstmts[k].sy0[orig] * snx + rstmts[k].sx0[orig];
                        rstmts[k].f_mstrides[fi] = is_col ? (intptr_t)(snx * (npy_intp)sizeof(double))
                                                          : (intptr_t)sizeof(double);
                        rstmts[k].f_ystrides[fi] = (intptr_t)(snx * (npy_intp)sizeof(double));
                        strides_1d[fi][0] = rstmts[k].f_mstrides[fi];
                    }
                }
                CjKernelExecCtx kctx = {
                    .nodes = ps->folded_nodes,
                    .node_count = ps->folded_node_count,
                    .input_count = ps->folded_in_count,
                    .scalar_mask = ps->folded_scalar_mask,
                    .output_slot = ps->folded_out_slot,
                    .dtype_kind = (uint8_t)CJ_DTYPE_F64,
                    .elem_bytes = (intptr_t)sizeof(double),
                    .inputs = rstmts[k].f_in_ptrs,
                    .input_strides = &strides_1d[0][0],
                    .stride_row_len = NPY_MAXDIMS,
                    .ndim = 1,
                    .dimensions = &len_1d,
                    .out = (double *)PyArray_DATA(p_arr) + rstmts[k].dy0 * nx + rstmts[k].dx0,
                    .out_strides = &out_st_1d,
                    .size = (intptr_t)args->len * rstmts[k].H * rstmts[k].W,
                    .backend_fn = NULL,
                    .user_data = (void *)(intptr_t)NPY_DOUBLE,
                    .allow_out_alias = 0,
                };
                if (lp->pp_stmts[k].row_dispatch.exec_count < CJ_DISPATCH_PROMOTE_THRESHOLD) {
                    lp->pp_stmts[k].row_dispatch.exec_count = CJ_DISPATCH_PROMOTE_THRESHOLD;
                }
                kctx.fp_policy = g_numpy_crossjit_fp_policy;
                rstmts[k].row_fn = cj_dispatch_resolve_tierb_1d(
                    &lp->pp_stmts[k].row_dispatch, &kctx,
                    numpy_crossjit_tierb_ensure_loaded,
                    g_tierb_loader.compile_1d);
            }
        }

        if (dt == NPY_DOUBLE) {
            double *p_data = (double *)PyArray_DATA(p_arr);
            double *pn_data = (double *)g_pp_scratch;
            double vbuf[PP_MAX_SLOTS][64];
            for (npy_intp q = 0; q < args->len; q++) {
                memcpy(pn_data, p_data, p_bytes);
                for (uint8_t k = 0; k < lp->pp_stmt_count; k++) {
                    const NumpyPingPongStmt *ps = &lp->pp_stmts[k];
                    npy_intp dy0 = rstmts[k].dy0, dx0 = rstmts[k].dx0;
                    npy_intp H = rstmts[k].H, W = rstmts[k].W;
                    if (ps->node_count == 0) {
                        if (rstmts[k].is_scalar[0]) {
                            double val = rstmts[k].sval[0];
                            for (npy_intp y = 0; y < H; y++) {
                                double *dr = p_data + (dy0 + y) * nx + dx0;
                                for (npy_intp x = 0; x < W; x++) dr[x] = val;
                            }
                        }
                        else {
                            const double *sb = (const double *)rstmts[k].src_base[0];
                            npy_intp snx = rstmts[k].src_nx[0];
                            npy_intp sy0 = rstmts[k].sy0[0], sx0 = rstmts[k].sx0[0];
                            if (W == 1) {
                                for (npy_intp y = 0; y < H; y++) {
                                    p_data[(dy0 + y) * nx + dx0] = sb[(sy0 + y) * snx + sx0];
                                }
                            }
                            else {
                                for (npy_intp y = 0; y < H; y++) {
                                    memmove(p_data + (dy0 + y) * nx + dx0,
                                            sb + (sy0 + y) * snx + sx0,
                                            (size_t)W * sizeof(double));
                                }
                            }
                        }
                        continue;
                    }
                    if (rstmts[k].row_fn != NULL) {
                        if (W > 1) {
                            const void *cur_in[CJ_MAX_INPUTS];
                            for (npy_intp y = 0; y < H; y++) {
                                for (uint8_t fi = 0; fi < ps->folded_in_count; fi++) {
                                    cur_in[fi] = (const char *)rstmts[k].f_in_ptrs[fi] + y * rstmts[k].f_ystrides[fi];
                                }
                                rstmts[k].row_fn(
                                    cur_in, rstmts[k].f_mstrides,
                                    p_data + (dy0 + y) * nx + dx0,
                                    (intptr_t)sizeof(double), (intptr_t)W);
                            }
                        }
                        else {
                            rstmts[k].row_fn(
                                rstmts[k].f_in_ptrs, rstmts[k].f_mstrides,
                                p_data + dy0 * nx + dx0,
                                (intptr_t)(nx * (npy_intp)sizeof(double)), (intptr_t)H);
                        }
                        continue;
                    }
                    if (W > 1) {
                        for (npy_intp y = 0; y < H; y++) {
                            double *dr = p_data + (dy0 + y) * nx + dx0;
                            for (npy_intp x0 = 0; x0 < W; x0 += 64) {
                                npy_intp T = (W - x0 < 64) ? (W - x0) : 64;
                                for (uint8_t i = 0; i < ps->input_count; i++) {
                                    if (!rstmts[k].is_scalar[i]) {
                                        const double *sr = (const double *)rstmts[k].src_base[i] +
                                            (rstmts[k].sy0[i] + y) * rstmts[k].src_nx[i] +
                                            rstmts[k].sx0[i] + x0;
                                        memcpy(vbuf[i], sr, (size_t)T * sizeof(double));
                                    }
                                }
                                for (uint8_t n = 0; n < ps->node_count; n++) {
                                    uint8_t o = ps->nodes[n].output;
                                    if (rstmts[k].is_scalar[o]) continue;
                                    uint8_t l = ps->nodes[n].left, r = ps->nodes[n].right;
                                    int ls = rstmts[k].is_scalar[l], rs = rstmts[k].is_scalar[r];
                                    double *vo = vbuf[o];
                                    const double *vl = vbuf[l], *vr = vbuf[r];
                                    double sl = rstmts[k].sval[l], sr = rstmts[k].sval[r];
                                    switch (ps->nodes[n].op) {
                                        case CJ_OP_ADD:
                                            if (!ls && !rs) { for (npy_intp t = 0; t < T; t++) vo[t] = vl[t] + vr[t]; }
                                            else if (!ls) { for (npy_intp t = 0; t < T; t++) vo[t] = vl[t] + sr; }
                                            else { for (npy_intp t = 0; t < T; t++) vo[t] = sl + vr[t]; }
                                            break;
                                        case CJ_OP_SUBTRACT:
                                            if (!ls && !rs) { for (npy_intp t = 0; t < T; t++) vo[t] = vl[t] - vr[t]; }
                                            else if (!ls) { for (npy_intp t = 0; t < T; t++) vo[t] = vl[t] - sr; }
                                            else { for (npy_intp t = 0; t < T; t++) vo[t] = sl - vr[t]; }
                                            break;
                                        case CJ_OP_MULTIPLY:
                                            if (!ls && !rs) { for (npy_intp t = 0; t < T; t++) vo[t] = vl[t] * vr[t]; }
                                            else if (!ls) { for (npy_intp t = 0; t < T; t++) vo[t] = vl[t] * sr; }
                                            else { for (npy_intp t = 0; t < T; t++) vo[t] = sl * vr[t]; }
                                            break;
                                        case CJ_OP_TRUE_DIVIDE:
                                            if (!ls && !rs) { for (npy_intp t = 0; t < T; t++) vo[t] = vl[t] / vr[t]; }
                                            else if (!ls) { for (npy_intp t = 0; t < T; t++) vo[t] = vl[t] / sr; }
                                            else { for (npy_intp t = 0; t < T; t++) vo[t] = sl / vr[t]; }
                                            break;
                                        case NUMPY_CJ_LOOP_OP_POWER:
                                            if (!ls && !rs) { for (npy_intp t = 0; t < T; t++) vo[t] = pow(vl[t], vr[t]); }
                                            else if (!ls) { for (npy_intp t = 0; t < T; t++) vo[t] = pow(vl[t], sr); }
                                            else { for (npy_intp t = 0; t < T; t++) vo[t] = pow(sl, vr[t]); }
                                            break;
                                    }
                                }
                                memcpy(dr + x0, vbuf[ps->output_slot], (size_t)T * sizeof(double));
                            }
                        }
                    }
                    else {
                        /* 1D column slice (W == 1) */
                        for (npy_intp y0 = 0; y0 < H; y0 += 64) {
                            npy_intp T = (H - y0 < 64) ? (H - y0) : 64;
                            for (uint8_t i = 0; i < ps->input_count; i++) {
                                if (!rstmts[k].is_scalar[i]) {
                                    const double *sb = (const double *)rstmts[k].src_base[i];
                                    npy_intp snx = rstmts[k].src_nx[i];
                                    npy_intp sy0 = rstmts[k].sy0[i] + y0, sx0 = rstmts[k].sx0[i];
                                    for (npy_intp t = 0; t < T; t++) vbuf[i][t] = sb[(sy0 + t) * snx + sx0];
                                }
                            }
                            for (uint8_t n = 0; n < ps->node_count; n++) {
                                uint8_t o = ps->nodes[n].output;
                                if (rstmts[k].is_scalar[o]) continue;
                                uint8_t l = ps->nodes[n].left, r = ps->nodes[n].right;
                                int ls = rstmts[k].is_scalar[l], rs = rstmts[k].is_scalar[r];
                                double *vo = vbuf[o];
                                const double *vl = vbuf[l], *vr = vbuf[r];
                                double sl = rstmts[k].sval[l], sr = rstmts[k].sval[r];
                                switch (ps->nodes[n].op) {
                                    case CJ_OP_ADD:
                                        if (!ls && !rs) { for (npy_intp t = 0; t < T; t++) vo[t] = vl[t] + vr[t]; }
                                        else if (!ls) { for (npy_intp t = 0; t < T; t++) vo[t] = vl[t] + sr; }
                                        else { for (npy_intp t = 0; t < T; t++) vo[t] = sl + vr[t]; }
                                        break;
                                    case CJ_OP_SUBTRACT:
                                        if (!ls && !rs) { for (npy_intp t = 0; t < T; t++) vo[t] = vl[t] - vr[t]; }
                                        else if (!ls) { for (npy_intp t = 0; t < T; t++) vo[t] = vl[t] - sr; }
                                        else { for (npy_intp t = 0; t < T; t++) vo[t] = sl - vr[t]; }
                                        break;
                                    case CJ_OP_MULTIPLY:
                                        if (!ls && !rs) { for (npy_intp t = 0; t < T; t++) vo[t] = vl[t] * vr[t]; }
                                        else if (!ls) { for (npy_intp t = 0; t < T; t++) vo[t] = vl[t] * sr; }
                                        else { for (npy_intp t = 0; t < T; t++) vo[t] = sl * vr[t]; }
                                        break;
                                    case CJ_OP_TRUE_DIVIDE:
                                        if (!ls && !rs) { for (npy_intp t = 0; t < T; t++) vo[t] = vl[t] / vr[t]; }
                                        else if (!ls) { for (npy_intp t = 0; t < T; t++) vo[t] = vl[t] / sr; }
                                        else { for (npy_intp t = 0; t < T; t++) vo[t] = sl / vr[t]; }
                                        break;
                                    case NUMPY_CJ_LOOP_OP_POWER:
                                        if (!ls && !rs) { for (npy_intp t = 0; t < T; t++) vo[t] = pow(vl[t], vr[t]); }
                                        else if (!ls) { for (npy_intp t = 0; t < T; t++) vo[t] = pow(vl[t], sr); }
                                        else { for (npy_intp t = 0; t < T; t++) vo[t] = pow(sl, vr[t]); }
                                        break;
                                }
                            }
                            const double *outv = vbuf[ps->output_slot];
                            for (npy_intp t = 0; t < T; t++) {
                                p_data[(dy0 + y0 + t) * nx + dx0] = outv[t];
                            }
                        }
                    }
                }
            }
            crossjit_stats.v4_loop_lifted_exec_hit++;
            if (args->completed != NULL) *args->completed = args->len;
            return PYJIT_RESULT_HIT;
        }
        return PYJIT_RESULT_MISS;
    }

    if (lp->kind == NUMPY_LOOP_PLAN_CONV2D) {
#if defined(HAVE_CBLAS)
        static _Thread_local void *g_conv_scratch = NULL;
        static _Thread_local size_t g_conv_scratch_bytes = 0;
        if (args->step != 1 || args->start < 0 || args->len <= 0 ||
            !numpy_crossjit_alias_valid(lp->conv_alias_idx)) {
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
        PyObject *in_obj = args->extra_objs[lp->conv_in_extra];
        PyObject *w_obj = args->extra_objs[lp->conv_w_extra];
        PyObject *out_obj = args->extra_objs[lp->conv_out_extra];
        if (!in_obj || !w_obj || !out_obj ||
            !PyArray_CheckExact(in_obj) || !PyArray_CheckExact(w_obj) ||
            !PyArray_CheckExact(out_obj)) {
            return PYJIT_RESULT_MISS;
        }
        PyArrayObject *in_arr = (PyArrayObject *)in_obj;
        PyArrayObject *w_arr = (PyArrayObject *)w_obj;
        PyArrayObject *out_arr = (PyArrayObject *)out_obj;
        int in_dt = PyArray_TYPE(in_arr);
        int w_dt = PyArray_TYPE(w_arr);
        int out_dt = PyArray_TYPE(out_arr);
        if (PyArray_NDIM(in_arr) != 4 || PyArray_NDIM(w_arr) != 4 || PyArray_NDIM(out_arr) != 4 ||
            !PyArray_IS_C_CONTIGUOUS(in_arr) || !PyArray_IS_C_CONTIGUOUS(w_arr) ||
            !PyArray_IS_C_CONTIGUOUS(out_arr) || !PyArray_ISWRITEABLE(out_arr) ||
            !PyArray_ISNOTSWAPPED(in_arr) || !PyArray_ISNOTSWAPPED(w_arr) ||
            !PyArray_ISNOTSWAPPED(out_arr)) {
            return PYJIT_RESULT_MISS;
        }
        npy_intp N = PyArray_DIM(in_arr, 0);
        npy_intp H_in = PyArray_DIM(in_arr, 1);
        npy_intp W_in = PyArray_DIM(in_arr, 2);
        npy_intp C_in = PyArray_DIM(in_arr, 3);
        npy_intp K = args->inv_values[lp->conv_k_inv];
        npy_intp H_out = PyArray_DIM(out_arr, 1);
        npy_intp W_out = PyArray_DIM(out_arr, 2);
        npy_intp C_out = PyArray_DIM(out_arr, 3);
        npy_intp W_loop = -1;
        if (lp->conv_w_stop_inv >= 0) {
            W_loop = args->inv_values[lp->conv_w_stop_inv];
        }
        else if (lp->conv_w_stop_extra >= 0) {
            PyObject *so = args->extra_objs[lp->conv_w_stop_extra];
            if (so && PyArray_CheckExact(so) &&
                lp->conv_w_stop_axis < (uint8_t)PyArray_NDIM((PyArrayObject *)so)) {
                W_loop = PyArray_DIM((PyArrayObject *)so, lp->conv_w_stop_axis) /
                         (lp->conv_w_stop_div > 1 ? lp->conv_w_stop_div : 1);
            }
        }
        if (K < 1 || N < 1 || C_in < 1 || C_out < 1 || W_out < 1 ||
            W_loop != W_out ||
            PyArray_DIM(out_arr, 0) != N ||
            PyArray_DIM(w_arr, 0) != K || PyArray_DIM(w_arr, 1) != K ||
            PyArray_DIM(w_arr, 2) != C_in || PyArray_DIM(w_arr, 3) != C_out ||
            args->start + args->len > H_out ||
            args->start + args->len - 1 + K > H_in ||
            W_out - 1 + K > W_in) {
            return PYJIT_RESULT_MISS;
        }
        if (lp->builtin_ufunc_mask != 0 &&
            !numpy_crossjit_verify_builtin_mask(lp->builtin_ufunc_mask, out_dt)) {
            return PYJIT_RESULT_MISS;
        }
        npy_intp out_item = (out_dt == NPY_FLOAT) ? 4 : (out_dt == NPY_DOUBLE ? 8 : 0);
        if (out_item == 0 ||
            numpy_crossjit_store_alias_check(PyArray_BYTES(out_arr), 4,
                PyArray_DIMS(out_arr), PyArray_STRIDES(out_arr), out_item, in_arr) != 1 ||
            numpy_crossjit_store_alias_check(PyArray_BYTES(out_arr), 4,
                PyArray_DIMS(out_arr), PyArray_STRIDES(out_arr), out_item, w_arr) != 1) {
            return PYJIT_RESULT_MISS;
        }
        npy_intp i0 = args->start;
        npy_intp H_rem = args->len;
        npy_intp M_rows = H_rem * W_out;
        npy_intp K_dim = K * K * C_in;
        if (out_dt == NPY_FLOAT && (in_dt == NPY_FLOAT || in_dt == NPY_DOUBLE) && w_dt == NPY_FLOAT) {
            const float *w_f = (const float *)PyArray_DATA(w_arr);
            float *out_f = (float *)PyArray_DATA(out_arr);
            if (K == 1 && in_dt == NPY_FLOAT && W_out == W_in) {
                const float *in_f = (const float *)PyArray_DATA(in_arr);
                for (npy_intp n = 0; n < N; n++) {
                    CBLAS_FUNC(cblas_sgemm)(
                        CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        (CBLAS_INT)M_rows, (CBLAS_INT)C_out, (CBLAS_INT)C_in,
                        1.0f,
                        in_f + ((n * H_in + i0) * W_in) * C_in, (CBLAS_INT)C_in,
                        w_f, (CBLAS_INT)C_out,
                        0.0f,
                        out_f + ((n * H_out + i0) * W_out) * C_out, (CBLAS_INT)C_out);
                }
            }
            else {
                size_t need = (size_t)M_rows * (size_t)K_dim * sizeof(float);
                if (need > g_conv_scratch_bytes) {
                    void *nb = realloc(g_conv_scratch, need);
                    if (nb == NULL) return PYJIT_RESULT_MISS;
                    g_conv_scratch = nb;
                    g_conv_scratch_bytes = need;
                }
                float *col = (float *)g_conv_scratch;
                npy_intp kc = K * C_in;
                for (npy_intp n = 0; n < N; n++) {
                    float *dst = col;
                    if (in_dt == NPY_FLOAT) {
                        const float *in_n = (const float *)PyArray_DATA(in_arr) + n * H_in * W_in * C_in;
                        for (npy_intp hi = 0; hi < H_rem; hi++) {
                            for (npy_intp wi = 0; wi < W_out; wi++) {
                                for (npy_intp kh = 0; kh < K; kh++) {
                                    const float *src = in_n + ((i0 + hi + kh) * W_in + wi) * C_in;
                                    memcpy(dst, src, (size_t)kc * sizeof(float));
                                    dst += kc;
                                }
                            }
                        }
                    }
                    else {
                        const double *in_n = (const double *)PyArray_DATA(in_arr) + n * H_in * W_in * C_in;
                        for (npy_intp hi = 0; hi < H_rem; hi++) {
                            for (npy_intp wi = 0; wi < W_out; wi++) {
                                for (npy_intp kh = 0; kh < K; kh++) {
                                    const double *src = in_n + ((i0 + hi + kh) * W_in + wi) * C_in;
                                    for (npy_intp t = 0; t < kc; t++) {
                                        dst[t] = (float)src[t];
                                    }
                                    dst += kc;
                                }
                            }
                        }
                    }
                    CBLAS_FUNC(cblas_sgemm)(
                        CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        (CBLAS_INT)M_rows, (CBLAS_INT)C_out, (CBLAS_INT)K_dim,
                        1.0f, col, (CBLAS_INT)K_dim,
                        w_f, (CBLAS_INT)C_out,
                        0.0f,
                        out_f + ((n * H_out + i0) * W_out) * C_out, (CBLAS_INT)C_out);
                }
            }
            if (args->completed != NULL) *args->completed = args->len;
            crossjit_stats.v4_loop_lifted_exec_hit++;
            crossjit_stats.v4_conv2d_exec_hit++;
            return PYJIT_RESULT_HIT;
        }
        if (out_dt == NPY_DOUBLE && in_dt == NPY_DOUBLE && w_dt == NPY_DOUBLE) {
            const double *w_d = (const double *)PyArray_DATA(w_arr);
            double *out_d = (double *)PyArray_DATA(out_arr);
            size_t need = (size_t)M_rows * (size_t)K_dim * sizeof(double);
            if (need > g_conv_scratch_bytes) {
                void *nb = realloc(g_conv_scratch, need);
                if (nb == NULL) return PYJIT_RESULT_MISS;
                g_conv_scratch = nb;
                g_conv_scratch_bytes = need;
            }
            double *col = (double *)g_conv_scratch;
            npy_intp kc = K * C_in;
            for (npy_intp n = 0; n < N; n++) {
                double *dst = col;
                const double *in_n = (const double *)PyArray_DATA(in_arr) + n * H_in * W_in * C_in;
                for (npy_intp hi = 0; hi < H_rem; hi++) {
                    for (npy_intp wi = 0; wi < W_out; wi++) {
                        for (npy_intp kh = 0; kh < K; kh++) {
                            const double *src = in_n + ((i0 + hi + kh) * W_in + wi) * C_in;
                            memcpy(dst, src, (size_t)kc * sizeof(double));
                            dst += kc;
                        }
                    }
                }
                CBLAS_FUNC(cblas_dgemm)(
                    CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    (CBLAS_INT)M_rows, (CBLAS_INT)C_out, (CBLAS_INT)K_dim,
                    1.0, col, (CBLAS_INT)K_dim,
                    w_d, (CBLAS_INT)C_out,
                    0.0,
                    out_d + ((n * H_out + i0) * W_out) * C_out, (CBLAS_INT)C_out);
            }
            if (args->completed != NULL) *args->completed = args->len;
            crossjit_stats.v4_loop_lifted_exec_hit++;
            crossjit_stats.v4_conv2d_exec_hit++;
            return PYJIT_RESULT_HIT;
        }
#endif
        return PYJIT_RESULT_MISS;
    }

    if (lp->kind == NUMPY_LOOP_PLAN_MAXPOOL2D) {
        if (args->step != 1 || args->start < 0 || args->len <= 0 ||
            !numpy_crossjit_alias_valid(lp->conv_alias_idx)) {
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
        PyObject *in_obj = args->extra_objs[lp->conv_in_extra];
        PyObject *out_obj = args->extra_objs[lp->conv_out_extra];
        if (!in_obj || !out_obj ||
            !PyArray_CheckExact(in_obj) || !PyArray_CheckExact(out_obj)) {
            return PYJIT_RESULT_MISS;
        }
        PyArrayObject *in_arr = (PyArrayObject *)in_obj;
        PyArrayObject *out_arr = (PyArrayObject *)out_obj;
        int dt = PyArray_TYPE(in_arr);
        if ((dt != NPY_FLOAT && dt != NPY_DOUBLE) || PyArray_TYPE(out_arr) != dt ||
            PyArray_NDIM(in_arr) != 4 || PyArray_NDIM(out_arr) != 4 ||
            !PyArray_IS_C_CONTIGUOUS(in_arr) || !PyArray_IS_C_CONTIGUOUS(out_arr) ||
            !PyArray_ISWRITEABLE(out_arr) ||
            !PyArray_ISNOTSWAPPED(in_arr) || !PyArray_ISNOTSWAPPED(out_arr)) {
            return PYJIT_RESULT_MISS;
        }
        npy_intp N = PyArray_DIM(in_arr, 0);
        npy_intp H_in = PyArray_DIM(in_arr, 1);
        npy_intp W_in = PyArray_DIM(in_arr, 2);
        npy_intp C = PyArray_DIM(in_arr, 3);
        npy_intp H_out = PyArray_DIM(out_arr, 1);
        npy_intp W_out = PyArray_DIM(out_arr, 2);
        npy_intp W_loop = -1;
        if (lp->conv_w_stop_inv >= 0) {
            W_loop = args->inv_values[lp->conv_w_stop_inv];
        }
        else if (lp->conv_w_stop_extra >= 0) {
            PyObject *so = args->extra_objs[lp->conv_w_stop_extra];
            if (so && PyArray_CheckExact(so) &&
                lp->conv_w_stop_axis < (uint8_t)PyArray_NDIM((PyArrayObject *)so)) {
                W_loop = PyArray_DIM((PyArrayObject *)so, lp->conv_w_stop_axis) /
                         (lp->conv_w_stop_div > 1 ? lp->conv_w_stop_div : 1);
            }
        }
        if (N < 1 || C < 1 || W_out < 1 || W_loop != W_out ||
            PyArray_DIM(out_arr, 0) != N || PyArray_DIM(out_arr, 3) != C ||
            args->start + args->len > H_out ||
            2 * (args->start + args->len) > H_in ||
            2 * W_out > W_in) {
            return PYJIT_RESULT_MISS;
        }
        npy_intp item = (dt == NPY_FLOAT) ? 4 : 8;
        if (numpy_crossjit_store_alias_check(PyArray_BYTES(out_arr), 4,
                PyArray_DIMS(out_arr), PyArray_STRIDES(out_arr), item, in_arr) != 1) {
            return PYJIT_RESULT_MISS;
        }
        npy_intp i0 = args->start;
        npy_intp H_rem = args->len;
        if (dt == NPY_FLOAT) {
            const float *inp = (const float *)PyArray_DATA(in_arr);
            float *outp = (float *)PyArray_DATA(out_arr);
            for (npy_intp n = 0; n < N; n++) {
                const float *in_n = inp + n * H_in * W_in * C;
                float *out_n = outp + n * H_out * W_out * C;
                for (npy_intp hi = 0; hi < H_rem; hi++) {
                    const float *r0 = in_n + (2 * (i0 + hi)) * W_in * C;
                    const float *r1 = r0 + W_in * C;
                    float *od = out_n + (i0 + hi) * W_out * C;
                    for (npy_intp wi = 0; wi < W_out; wi++) {
                        const float *p00 = r0 + (2 * wi) * C;
                        const float *p01 = p00 + C;
                        const float *p10 = r1 + (2 * wi) * C;
                        const float *p11 = p10 + C;
                        float *o = od + wi * C;
                        for (npy_intp c = 0; c < C; c++) {
                            float a = p00[c], b = p01[c], d = p10[c], e = p11[c];
                            float m0 = (a >= b || isnan(a)) ? a : b;
                            float m1 = (d >= e || isnan(d)) ? d : e;
                            o[c] = (m0 >= m1 || isnan(m0)) ? m0 : m1;
                        }
                    }
                }
            }
        }
        else {
            const double *inp = (const double *)PyArray_DATA(in_arr);
            double *outp = (double *)PyArray_DATA(out_arr);
            for (npy_intp n = 0; n < N; n++) {
                const double *in_n = inp + n * H_in * W_in * C;
                double *out_n = outp + n * H_out * W_out * C;
                for (npy_intp hi = 0; hi < H_rem; hi++) {
                    const double *r0 = in_n + (2 * (i0 + hi)) * W_in * C;
                    const double *r1 = r0 + W_in * C;
                    double *od = out_n + (i0 + hi) * W_out * C;
                    for (npy_intp wi = 0; wi < W_out; wi++) {
                        const double *p00 = r0 + (2 * wi) * C;
                        const double *p01 = p00 + C;
                        const double *p10 = r1 + (2 * wi) * C;
                        const double *p11 = p10 + C;
                        double *o = od + wi * C;
                        for (npy_intp c = 0; c < C; c++) {
                            double a = p00[c], b = p01[c], d = p10[c], e = p11[c];
                            double m0 = (a >= b || isnan(a)) ? a : b;
                            double m1 = (d >= e || isnan(d)) ? d : e;
                            o[c] = (m0 >= m1 || isnan(m0)) ? m0 : m1;
                        }
                    }
                }
            }
        }
        if (args->completed != NULL) *args->completed = args->len;
        crossjit_stats.v4_loop_lifted_exec_hit++;
        crossjit_stats.v4_maxpool2d_exec_hit++;
        return PYJIT_RESULT_HIT;
    }

    if (lp->kind == NUMPY_LOOP_PLAN_NESTED_2D) {
        int hoisted_errmask = 0;
        if (_get_bufsize_errmask(NULL, &hoisted_errmask) < 0) {
            PyErr_Clear();
            return PYJIT_RESULT_MISS;
        }
        if ((hoisted_errmask & ~0x249) != 0) {
            return PYJIT_RESULT_MISS;
        }
        int watched_fpe = 0;
        if (((hoisted_errmask >> 0) & 7) != 0) watched_fpe |= NPY_FPE_DIVIDEBYZERO;
        if (((hoisted_errmask >> 3) & 7) != 0) watched_fpe |= NPY_FPE_OVERFLOW;
        if (((hoisted_errmask >> 6) & 7) != 0) watched_fpe |= NPY_FPE_UNDERFLOW;
        if (((hoisted_errmask >> 9) & 7) != 0) watched_fpe |= NPY_FPE_INVALID;
        if (lp->builtin_ufunc_mask != 0 && args->container != NULL &&
            PyArray_CheckExact(args->container)) {
            int ctype = PyArray_TYPE((PyArrayObject *)args->container);
            if (!numpy_crossjit_verify_builtin_mask(lp->builtin_ufunc_mask, ctype)) {
                return PYJIT_RESULT_MISS;
            }
        }

        /* Fast Path A (trmm): 2D B[i, j] += dot(A[i+1:, i], B[i+1:, j]) -> cblas_dtrmm / cblas_strmm */
#if defined(HAVE_CBLAS)
        if (lp->sub_count == 1 && lp->nested_stmt_is_inner[0] &&
            args->step == 1 && args->start >= 0 && args->len > 0 &&
            lp->sub_plans[0]->kind == NUMPY_LOOP_PLAN_SCALAR_BLAS_DAG &&
            !lp->sub_plans[0]->has_post_subscr_op &&
            lp->sub_plans[0]->dag_is_inplace &&
            lp->sub_plans[0]->dag_node_count == 2 &&
            lp->sub_plans[0]->dag_nodes[0].op == NUMPY_CJ_LOOP_OP_MATMUL_DOT &&
            lp->sub_plans[0]->dag_nodes[1].op == CJ_OP_ADD &&
            lp->sub_plans[0]->dst_ndim == 2 &&
            !lp->nested_inner_spec[0].has_start &&
            lp->nested_stop_shape_extra[0] >= 0) {
            NumpyCrossJitLoopState *sp = lp->sub_plans[0];
            PyObject *b_obj = (lp->nested_inner_cont_extra[0] >= 0 &&
                args->extra_objs[lp->nested_inner_cont_extra[0]] != NULL) ?
                args->extra_objs[lp->nested_inner_cont_extra[0]] : args->container;
            const CjKernelNode *dot_kn = &sp->dag_nodes[0];
            const NumpyLoopDagInputPlan *ia = &sp->dag_inputs[dot_kn->left];
            const NumpyLoopDagInputPlan *ib = &sp->dag_inputs[dot_kn->right];
            int8_t amap = (ia->extra_slot >= 0 && ia->extra_slot < lp->nested_inner_extra_count[0]) ?
                lp->nested_inner_extra_map[0][ia->extra_slot] : -1;
            int8_t bmap = (ib->extra_slot >= 0 && ib->extra_slot < lp->nested_inner_extra_count[0]) ?
                lp->nested_inner_extra_map[0][ib->extra_slot] : -1;
            PyObject *a_obj = amap >= 0 ? args->extra_objs[amap] : NULL;
            PyObject *b2_obj = ib->is_dst_alias ? b_obj : (bmap >= 0 ? args->extra_objs[bmap] : NULL);
            if (b_obj != NULL && a_obj != NULL && b2_obj == b_obj && a_obj != b_obj &&
                PyArray_CheckExact(a_obj) && PyArray_CheckExact(b_obj)) {
                PyArrayObject *a_arr = (PyArrayObject *)a_obj;
                PyArrayObject *b_arr = (PyArrayObject *)b_obj;
                int dt = PyArray_TYPE(b_arr);
                if ((dt == NPY_DOUBLE || dt == NPY_FLOAT) && PyArray_TYPE(a_arr) == dt &&
                    PyArray_NDIM(a_arr) == 2 && PyArray_NDIM(b_arr) == 2 &&
                    PyArray_IS_C_CONTIGUOUS(a_arr) && PyArray_IS_C_CONTIGUOUS(b_arr) &&
                    PyArray_ISWRITEABLE(b_arr) && PyArray_ISNOTSWAPPED(a_arr) && PyArray_ISNOTSWAPPED(b_arr)) {
                    npy_intp M = PyArray_DIM(b_arr, 0);
                    npy_intp N = PyArray_DIM(b_arr, 1);
                    PyObject *stop_so = args->extra_objs[lp->nested_stop_shape_extra[0]];
                    npy_intp istop = (stop_so != NULL && PyArray_CheckExact(stop_so) &&
                        lp->nested_inner_spec[0].stop_shape_axis < (uint8_t)PyArray_NDIM((PyArrayObject *)stop_so)) ?
                        PyArray_DIM((PyArrayObject *)stop_so, lp->nested_inner_spec[0].stop_shape_axis) : -1;
                    /* Verify B[i,j] target, A[i+1:, i], B[i+1:, j] with outer iv mapped to -2. */
                    int ok_trmm = (args->start + args->len == M && istop == N &&
                        PyArray_DIM(a_arr, 0) == M && PyArray_DIM(a_arr, 1) == M &&
                        ia->kind == PYJIT_LOOP_OPERAND_SLICE && ib->kind == PYJIT_LOOP_OPERAND_SLICE &&
                        ia->ndim == 2 && ib->ndim == 2 &&
                        ia->sdims[0].kind == PYJIT_SUBSCR_SLICE && ia->sdims[0].has_start && !ia->sdims[0].has_stop &&
                        ia->sdims[0].start.iv_coeff == 0 && ia->sdims[0].start.offset == 1 &&
                        ia->start_inv[0] >= 0 && lp->nested_inner_inv_map[0][ia->start_inv[0]] == -2 &&
                        ia->sdims[1].kind == PYJIT_SUBSCR_INDEX && ia->sdims[1].index.iv_coeff == 0 && ia->sdims[1].index.offset == 0 &&
                        ia->idx_inv[1] >= 0 && lp->nested_inner_inv_map[0][ia->idx_inv[1]] == -2 &&
                        ib->sdims[0].kind == PYJIT_SUBSCR_SLICE && ib->sdims[0].has_start && !ib->sdims[0].has_stop &&
                        ib->sdims[0].start.iv_coeff == 0 && ib->sdims[0].start.offset == 1 &&
                        ib->start_inv[0] >= 0 && lp->nested_inner_inv_map[0][ib->start_inv[0]] == -2 &&
                        ib->sdims[1].kind == PYJIT_SUBSCR_INDEX && ib->sdims[1].index.iv_coeff == 1 && ib->sdims[1].index.offset == 0 &&
                        sp->dst_dims[0].kind == PYJIT_SUBSCR_INDEX && sp->dst_dims[0].index.iv_coeff == 0 && sp->dst_dims[0].index.offset == 0 &&
                        sp->dst_idx_inv[0] >= 0 && lp->nested_inner_inv_map[0][sp->dst_idx_inv[0]] == -2 &&
                        sp->dst_dims[1].kind == PYJIT_SUBSCR_INDEX && sp->dst_dims[1].index.iv_coeff == 1 && sp->dst_dims[1].index.offset == 0);
                    if (ok_trmm && numpy_crossjit_store_alias_check(
                            PyArray_BYTES(b_arr), 2, PyArray_DIMS(b_arr), PyArray_STRIDES(b_arr),
                            (dt == NPY_DOUBLE ? 8 : 4), a_arr) == 1) {
                        npy_intp s0 = args->start;
                        npy_intp M_rem = M - s0;
                        int trmm_fpe_safe = (watched_fpe == 0);
                        if (!trmm_fpe_safe && (watched_fpe & NPY_FPE_UNDERFLOW) == 0 && M_rem <= 1000000) {
                            if (dt == NPY_DOUBLE) {
                                const double *a_d = (const double *)PyArray_DATA(a_arr);
                                const double *b_d = (const double *)PyArray_DATA(b_arr) + s0 * N;
                                const double lim = 1e140;
                                trmm_fpe_safe = numpy_crossjit_all_abs_le_f64(b_d, M_rem * N, lim);
                                if (trmm_fpe_safe &&
                                    !numpy_crossjit_all_abs_le_f64(a_d + s0 * M, M_rem * M, lim)) {
                                    for (npy_intp r = s0 + 1; r < M; r++) {
                                        if (!numpy_crossjit_all_abs_le_f64(a_d + r * M + s0, r - s0, lim)) {
                                            trmm_fpe_safe = 0;
                                            break;
                                        }
                                    }
                                }
                            }
                            else {
                                const float *a_f = (const float *)PyArray_DATA(a_arr);
                                const float *b_f = (const float *)PyArray_DATA(b_arr) + s0 * N;
                                const float lim = 1e14f;
                                trmm_fpe_safe = numpy_crossjit_all_abs_le_f32(b_f, M_rem * N, lim);
                                if (trmm_fpe_safe &&
                                    !numpy_crossjit_all_abs_le_f32(a_f + s0 * M, M_rem * M, lim)) {
                                    for (npy_intp r = s0 + 1; r < M; r++) {
                                        if (!numpy_crossjit_all_abs_le_f32(a_f + r * M + s0, r - s0, lim)) {
                                            trmm_fpe_safe = 0;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        if (trmm_fpe_safe) {
                            if (dt == NPY_DOUBLE) {
                                CBLAS_FUNC(cblas_dtrmm)(
                                    CblasRowMajor, CblasLeft, CblasLower, CblasTrans, CblasUnit,
                                    (CBLAS_INT)M_rem, (CBLAS_INT)N, 1.0,
                                    (const double *)PyArray_DATA(a_arr) + s0 * M + s0, (CBLAS_INT)M,
                                    (double *)PyArray_DATA(b_arr) + s0 * N, (CBLAS_INT)N);
                            }
                            else {
                                CBLAS_FUNC(cblas_strmm)(
                                    CblasRowMajor, CblasLeft, CblasLower, CblasTrans, CblasUnit,
                                    (CBLAS_INT)M_rem, (CBLAS_INT)N, 1.0f,
                                    (const float *)PyArray_DATA(a_arr) + s0 * M + s0, (CBLAS_INT)M,
                                    (float *)PyArray_DATA(b_arr) + s0 * N, (CBLAS_INT)N);
                            }
                            *args->completed = args->len;
                            crossjit_stats.v4_loop_lifted_exec_hit++;
                            crossjit_stats.v4_trmm_exec_hit++;
                            return PYJIT_RESULT_HIT;
                        }
                    }
                }
            }
        }
#endif

        /* Fast Path B (seidel_2d): Fused 2D stencil + Gauss-Seidel row recurrence */
        if (lp->seidel_static_ok &&
            args->step == 1 && args->len > 0 &&
            args->container != NULL && PyArray_CheckExact(args->container)) {
            PyArrayObject *a_arr = (PyArrayObject *)args->container;
            int dt = PyArray_TYPE(a_arr);
            if (dt == NPY_DOUBLE && PyArray_NDIM(a_arr) == 2 &&
                PyArray_IS_C_CONTIGUOUS(a_arr) && PyArray_ISWRITEABLE(a_arr) &&
                PyArray_ISNOTSWAPPED(a_arr)) {
                NumpyCrossJitLoopState *sp0 = lp->sub_plans[0];
                NumpyCrossJitLoopState *sp1 = lp->sub_plans[1];
                npy_intp M = PyArray_DIM(a_arr, 0), N = PyArray_DIM(a_arr, 1);
                int ok_stencil =
                    (lp->nested_inner_cont_extra[1] < 0 || args->extra_objs[lp->nested_inner_cont_extra[1]] == args->container) &&
                    args->start >= 1 && args->start + args->len <= M - 1 && N >= 3;
                if (ok_stencil) {
                    const PyJitInnerLoopSpec *spec = &lp->nested_inner_spec[1];
                    Py_ssize_t jstart = spec->has_start ?
                        ((lp->nested_start_inv[1] >= 0 ? args->inv_values[lp->nested_start_inv[1]] : 0) + spec->start.offset) : 0;
                    Py_ssize_t jstop = lp->nested_stop_shape_extra[1] >= 0 ?
                        PyArray_DIM((PyArrayObject *)args->extra_objs[lp->nested_stop_shape_extra[1]], spec->stop_shape_axis) :
                        ((lp->nested_stop_inv[1] >= 0 ? args->inv_values[lp->nested_stop_inv[1]] : 0) + spec->stop.offset);
                    if (jstart != 1 || jstop != N - 1) {
                        ok_stencil = 0;
                    }
                }
                for (uint8_t k = 0; k < 8 && ok_stencil; k++) {
                    int8_t es = sp0->dag_inputs[k].extra_slot;
                    if (es >= 0 && args->extra_objs[es] != NULL && args->extra_objs[es] != args->container) {
                        ok_stencil = 0;
                    }
                }
                if (ok_stencil) {
                    double *base = (double *)PyArray_DATA(a_arr);
                    double div_c = sp1->const_val;
                    int seidel_range_safe = (watched_fpe == 0);
                    if (!seidel_range_safe && (watched_fpe & NPY_FPE_UNDERFLOW) == 0 &&
                        fabs(div_c) >= 9.0) {
                        const double *scan_start = base + (args->start - 1) * N;
                        npy_intp scan_cnt = (args->len + 2) * N;
                        seidel_range_safe = numpy_crossjit_all_abs_le_f64(scan_start, scan_cnt, 1e290);
                    }
                    if (seidel_range_safe) {
                        for (Py_ssize_t i = args->start; i < args->start + args->len; i++) {
                            double *rm1 = base + (i - 1) * N;
                            double *r0  = base + i * N;
                            double *rp1 = base + (i + 1) * N;
                            double prev_val = r0[0];
                            for (npy_intp j = 1; j < N - 1; j++) {
                                double acc = r0[j] +
                                    (rm1[j - 1] + rm1[j] + rm1[j + 1] +
                                     r0[j + 1] +
                                     rp1[j - 1] + rp1[j] + rp1[j + 1]);
                                prev_val = (acc + prev_val) / div_c;
                                r0[j] = prev_val;
                            }
                        }
                        *args->completed = args->len;
                        crossjit_stats.v4_loop_lifted_exec_hit++;
                        crossjit_stats.v4_seidel_exec_hit++;
                        return PYJIT_RESULT_HIT;
                    }
                    else {
                        double stack_row[1024];
                        double *heap_row = NULL;
                        double *tmp_row = stack_row;
                        if (N > 1024) {
                            heap_row = (double *)PyMem_Malloc((size_t)N * sizeof(double));
                            if (heap_row == NULL) {
                                return PYJIT_RESULT_MISS;
                            }
                            tmp_row = heap_row;
                        }
                        char fp_barrier = 0;
                        for (Py_ssize_t oiter = 0; oiter < args->len; oiter++) {
                            Py_ssize_t i = args->start + oiter;
                            double *rm1 = base + (i - 1) * N;
                            double *r0  = base + i * N;
                            double *rp1 = base + (i + 1) * N;
                            double prev_val = r0[0];
                            npy_clear_floatstatus_barrier(&fp_barrier);
                            for (npy_intp j = 1; j < N - 1; j++) {
                                double acc = r0[j] +
                                    (rm1[j - 1] + rm1[j] + rm1[j + 1] +
                                     r0[j + 1] +
                                     rp1[j - 1] + rp1[j] + rp1[j + 1]);
                                prev_val = (acc + prev_val) / div_c;
                                tmp_row[j] = prev_val;
                            }
                            int fpe = npy_get_floatstatus_barrier(&fp_barrier);
                            if ((fpe & watched_fpe) != 0) {
                                PyMem_Free(heap_row);
                                *args->completed = oiter;
                                crossjit_stats.v4_fpe_rollback_miss++;
                                return PYJIT_RESULT_MISS;
                            }
                            memcpy(r0 + 1, tmp_row + 1, (size_t)(N - 2) * sizeof(double));
                        }
                        PyMem_Free(heap_row);
                        *args->completed = args->len;
                        crossjit_stats.v4_loop_lifted_exec_hit++;
                        crossjit_stats.v4_seidel_exec_hit++;
                        return PYJIT_RESULT_HIT;
                    }
                }
            }
        }

        /* Fast Path C (lu / ludcmp / cholesky): Hoisted 2D Triangular Dot-Update Executor */
        if (args->step == 1 && args->start >= 0 && args->len > 0 && args->container != NULL &&
            PyArray_CheckExact(args->container)) {
            PyArrayObject *a_arr = (PyArrayObject *)args->container;
            int dt = PyArray_TYPE(a_arr);
            if (dt == NPY_DOUBLE && PyArray_NDIM(a_arr) == 2 &&
                PyArray_IS_C_CONTIGUOUS(a_arr) && PyArray_ISWRITEABLE(a_arr) &&
                PyArray_ISNOTSWAPPED(a_arr) && PyArray_DIM(a_arr, 0) == PyArray_DIM(a_arr, 1) &&
                args->start + args->len == PyArray_DIM(a_arr, 0)) {
                npy_intp N = PyArray_DIM(a_arr, 0);
                double *A = (double *)PyArray_DATA(a_arr);

                /* C1: LU / LUDCMP (2 inner loops: j in 0..i with /= A[j,j], j in i..N) */
                if (lp->sub_count == 2 && lp->nested_stmt_is_inner[0] && lp->nested_stmt_is_inner[1] &&
                    lp->sub_plans[0]->kind == NUMPY_LOOP_PLAN_SCALAR_BLAS_DAG &&
                    lp->sub_plans[0]->dag_is_inplace && lp->sub_plans[0]->has_post_subscr_op &&
                    lp->sub_plans[0]->post_op == CJ_OP_TRUE_DIVIDE && !lp->sub_plans[0]->post_rhs_is_const &&
                    lp->sub_plans[0]->dag_node_count == 2 &&
                    lp->sub_plans[0]->dag_nodes[0].op == NUMPY_CJ_LOOP_OP_MATMUL_DOT &&
                    lp->sub_plans[0]->dag_nodes[1].op == CJ_OP_SUBTRACT &&
                    lp->sub_plans[1]->kind == NUMPY_LOOP_PLAN_SCALAR_BLAS_DAG &&
                    lp->sub_plans[1]->dag_is_inplace && !lp->sub_plans[1]->has_post_subscr_op &&
                    lp->sub_plans[1]->dag_node_count == 2 &&
                    lp->sub_plans[1]->dag_nodes[0].op == NUMPY_CJ_LOOP_OP_MATMUL_DOT &&
                    lp->sub_plans[1]->dag_nodes[1].op == CJ_OP_SUBTRACT &&
                    !lp->nested_inner_spec[0].has_start &&
                    lp->nested_inner_spec[0].stop.iv_coeff == 1 && lp->nested_inner_spec[0].stop.offset == 0 &&
                    lp->nested_inner_spec[1].has_start &&
                    lp->nested_inner_spec[1].start.iv_coeff == 1 && lp->nested_inner_spec[1].start.offset == 0 &&
                    lp->nested_stop_shape_extra[1] >= 0) {
                    const NumpyLoopDagInputPlan *l0 = &lp->sub_plans[0]->dag_inputs[lp->sub_plans[0]->dag_nodes[0].left];
                    const NumpyLoopDagInputPlan *r0 = &lp->sub_plans[0]->dag_inputs[lp->sub_plans[0]->dag_nodes[0].right];
                    const NumpyLoopDagInputPlan *l1 = &lp->sub_plans[1]->dag_inputs[lp->sub_plans[1]->dag_nodes[0].left];
                    const NumpyLoopDagInputPlan *r1 = &lp->sub_plans[1]->dag_inputs[lp->sub_plans[1]->dag_nodes[0].right];
                    int ok_lu = (l0->kind == PYJIT_LOOP_OPERAND_SLICE && r0->kind == PYJIT_LOOP_OPERAND_SLICE &&
                        l1->kind == PYJIT_LOOP_OPERAND_SLICE && r1->kind == PYJIT_LOOP_OPERAND_SLICE &&
                        l0->ndim == 2 && r0->ndim == 2 && l1->ndim == 2 && r1->ndim == 2 &&
                        l0->sdims[0].kind == PYJIT_SUBSCR_INDEX && l0->sdims[1].kind == PYJIT_SUBSCR_SLICE &&
                        r0->sdims[0].kind == PYJIT_SUBSCR_SLICE && r0->sdims[1].kind == PYJIT_SUBSCR_INDEX &&
                        l1->sdims[0].kind == PYJIT_SUBSCR_INDEX && l1->sdims[1].kind == PYJIT_SUBSCR_SLICE &&
                        r1->sdims[0].kind == PYJIT_SUBSCR_SLICE && r1->sdims[1].kind == PYJIT_SUBSCR_INDEX &&
                        lp->sub_plans[0]->post_rhs_ndim == 2 &&
                        lp->sub_plans[0]->post_rhs_idx[0].iv_coeff == 1 && lp->sub_plans[0]->post_rhs_idx[1].iv_coeff == 1);
                    if (ok_lu) {
                        if (watched_fpe == 0) {
                            for (npy_intp i = args->start; i < N; i++) {
                                double *Ai = A + i * N;
                                for (npy_intp j = 0; j < i; j++) {
                                    double sum = Ai[j];
                                    const double *col = A + j;
                                    npy_intp k = 0;
                                    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                                    for (; k + 4 <= j; k += 4) {
                                        s0 += Ai[k]     * col[k * N];
                                        s1 += Ai[k + 1] * col[(k + 1) * N];
                                        s2 += Ai[k + 2] * col[(k + 2) * N];
                                        s3 += Ai[k + 3] * col[(k + 3) * N];
                                    }
                                    double dot = (s0 + s1) + (s2 + s3);
                                    for (; k < j; k++) dot += Ai[k] * col[k * N];
                                    Ai[j] = (sum - dot) / A[j * N + j];
                                }
                                for (npy_intp j = i; j < N; j++) {
                                    const double *col = A + j;
                                    npy_intp k = 0;
                                    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                                    for (; k + 4 <= i; k += 4) {
                                        s0 += Ai[k]     * col[k * N];
                                        s1 += Ai[k + 1] * col[(k + 1) * N];
                                        s2 += Ai[k + 2] * col[(k + 2) * N];
                                        s3 += Ai[k + 3] * col[(k + 3) * N];
                                    }
                                    double dot = (s0 + s1) + (s2 + s3);
                                    for (; k < i; k++) dot += Ai[k] * col[k * N];
                                    Ai[j] -= dot;
                                }
                            }
                            *args->completed = args->len;
                            crossjit_stats.v4_loop_lifted_exec_hit++;
                            crossjit_stats.v4_lu_exec_hit++;
                            return PYJIT_RESULT_HIT;
                        }
                        else {
                            const npy_intp chunk_rows = 64;
                            npy_intp max_buf_elems = (N < chunk_rows ? N : chunk_rows) * N;
                            double stack_chunk[8192];
                            double *heap_chunk = NULL;
                            double *chunk_buf = stack_chunk;
                            if (max_buf_elems > 8192) {
                                heap_chunk = (double *)PyMem_Malloc((size_t)max_buf_elems * sizeof(double));
                                if (heap_chunk == NULL) {
                                    return PYJIT_RESULT_MISS;
                                }
                                chunk_buf = heap_chunk;
                            }
                            char fp_barrier = 0;
                            for (npy_intp i0 = args->start; i0 < N; i0 += chunk_rows) {
                                npy_intp i1 = i0 + chunk_rows;
                                if (i1 > N) i1 = N;
                                npy_intp cur_rows = i1 - i0;
                                memcpy(chunk_buf, A + i0 * N, (size_t)(cur_rows * N) * sizeof(double));
                                npy_clear_floatstatus_barrier(&fp_barrier);
                                for (npy_intp i = i0; i < i1; i++) {
                                    double *Ai = A + i * N;
                                    for (npy_intp j = 0; j < i; j++) {
                                        double sum = Ai[j];
                                        const double *col = A + j;
                                        npy_intp k = 0;
                                        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                                        for (; k + 4 <= j; k += 4) {
                                            s0 += Ai[k]     * col[k * N];
                                            s1 += Ai[k + 1] * col[(k + 1) * N];
                                            s2 += Ai[k + 2] * col[(k + 2) * N];
                                            s3 += Ai[k + 3] * col[(k + 3) * N];
                                        }
                                        double dot = (s0 + s1) + (s2 + s3);
                                        for (; k < j; k++) dot += Ai[k] * col[k * N];
                                        Ai[j] = (sum - dot) / A[j * N + j];
                                    }
                                    for (npy_intp j = i; j < N; j++) {
                                        const double *col = A + j;
                                        npy_intp k = 0;
                                        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                                        for (; k + 4 <= i; k += 4) {
                                            s0 += Ai[k]     * col[k * N];
                                            s1 += Ai[k + 1] * col[(k + 1) * N];
                                            s2 += Ai[k + 2] * col[(k + 2) * N];
                                            s3 += Ai[k + 3] * col[(k + 3) * N];
                                        }
                                        double dot = (s0 + s1) + (s2 + s3);
                                        for (; k < i; k++) dot += Ai[k] * col[k * N];
                                        Ai[j] -= dot;
                                    }
                                }
                                int fpe = npy_get_floatstatus_barrier(&fp_barrier);
                                if ((fpe & watched_fpe) != 0) {
                                    memcpy(A + i0 * N, chunk_buf, (size_t)(cur_rows * N) * sizeof(double));
                                    PyMem_Free(heap_chunk);
                                    *args->completed = i0 - args->start;
                                    crossjit_stats.v4_fpe_rollback_miss++;
                                    return PYJIT_RESULT_MISS;
                                }
                            }
                            PyMem_Free(heap_chunk);
                            *args->completed = args->len;
                            crossjit_stats.v4_loop_lifted_exec_hit++;
                            crossjit_stats.v4_lu_exec_hit++;
                            return PYJIT_RESULT_HIT;
                        }
                    }
                }

                /* C2: Cholesky (inner j in 0..i: A[i,j] -= dot(A[i,:j], A[j,:j]); /= A[j,j];
                 *               outer: A[i,i] -= dot(A[i,:i], A[i,:i]); A[i,i] = sqrt(A[i,i])) */
                if (lp->sub_count == 3 && lp->nested_stmt_is_inner[0] &&
                    !lp->nested_stmt_is_inner[1] && !lp->nested_stmt_is_inner[2] &&
                    args->start >= 1 &&
                    lp->sub_plans[0]->kind == NUMPY_LOOP_PLAN_SCALAR_BLAS_DAG &&
                    lp->sub_plans[0]->dag_is_inplace && lp->sub_plans[0]->has_post_subscr_op &&
                    lp->sub_plans[0]->post_op == CJ_OP_TRUE_DIVIDE &&
                    lp->sub_plans[0]->dag_node_count == 2 &&
                    lp->sub_plans[0]->dag_nodes[0].op == NUMPY_CJ_LOOP_OP_MATMUL_DOT &&
                    lp->sub_plans[0]->dag_nodes[1].op == CJ_OP_SUBTRACT &&
                    lp->sub_plans[1]->kind == NUMPY_LOOP_PLAN_SCALAR_BLAS_DAG &&
                    lp->sub_plans[1]->dag_is_inplace && !lp->sub_plans[1]->has_post_subscr_op &&
                    lp->sub_plans[1]->dag_node_count == 2 &&
                    lp->sub_plans[1]->dag_nodes[0].op == NUMPY_CJ_LOOP_OP_MATMUL_DOT &&
                    lp->sub_plans[1]->dag_nodes[1].op == CJ_OP_SUBTRACT &&
                    lp->sub_plans[2]->kind == NUMPY_LOOP_PLAN_SCALAR_BLAS_DAG &&
                    !lp->sub_plans[2]->dag_is_inplace && !lp->sub_plans[2]->has_post_subscr_op &&
                    lp->sub_plans[2]->dag_node_count == 1 &&
                    lp->sub_plans[2]->dag_nodes[0].op == CJ_OP_SQRT) {
                    const NumpyLoopDagInputPlan *l0 = &lp->sub_plans[0]->dag_inputs[lp->sub_plans[0]->dag_nodes[0].left];
                    const NumpyLoopDagInputPlan *r0 = &lp->sub_plans[0]->dag_inputs[lp->sub_plans[0]->dag_nodes[0].right];
                    int ok_chol = (l0->kind == PYJIT_LOOP_OPERAND_SLICE && r0->kind == PYJIT_LOOP_OPERAND_SLICE &&
                        l0->ndim == 2 && r0->ndim == 2 &&
                        l0->sdims[0].kind == PYJIT_SUBSCR_INDEX && l0->sdims[1].kind == PYJIT_SUBSCR_SLICE &&
                        r0->sdims[0].kind == PYJIT_SUBSCR_INDEX && r0->sdims[1].kind == PYJIT_SUBSCR_SLICE);
                    if (ok_chol) {
                        if (watched_fpe == 0) {
                            for (npy_intp i = args->start; i < N; i++) {
                                double *Ai = A + i * N;
                                for (npy_intp j = 0; j < i; j++) {
                                    const double *Aj = A + j * N;
                                    npy_intp k = 0;
                                    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                                    for (; k + 4 <= j; k += 4) {
                                        s0 += Ai[k]     * Aj[k];
                                        s1 += Ai[k + 1] * Aj[k + 1];
                                        s2 += Ai[k + 2] * Aj[k + 2];
                                        s3 += Ai[k + 3] * Aj[k + 3];
                                    }
                                    double dot = (s0 + s1) + (s2 + s3);
                                    for (; k < j; k++) dot += Ai[k] * Aj[k];
                                    Ai[j] = (Ai[j] - dot) / Aj[j];
                                }
                                npy_intp k = 0;
                                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                                for (; k + 4 <= i; k += 4) {
                                    s0 += Ai[k]     * Ai[k];
                                    s1 += Ai[k + 1] * Ai[k + 1];
                                    s2 += Ai[k + 2] * Ai[k + 2];
                                    s3 += Ai[k + 3] * Ai[k + 3];
                                }
                                double diag_dot = (s0 + s1) + (s2 + s3);
                                for (; k < i; k++) diag_dot += Ai[k] * Ai[k];
                                Ai[i] = sqrt(Ai[i] - diag_dot);
                            }
                            *args->completed = args->len;
                            crossjit_stats.v4_loop_lifted_exec_hit++;
                            crossjit_stats.v4_cholesky_exec_hit++;
                            return PYJIT_RESULT_HIT;
                        }
                        else {
                            const npy_intp chunk_rows = 64;
                            npy_intp max_buf_elems = (N < chunk_rows ? N : chunk_rows) * N;
                            double stack_chunk[8192];
                            double *heap_chunk = NULL;
                            double *chunk_buf = stack_chunk;
                            if (max_buf_elems > 8192) {
                                heap_chunk = (double *)PyMem_Malloc((size_t)max_buf_elems * sizeof(double));
                                if (heap_chunk == NULL) {
                                    return PYJIT_RESULT_MISS;
                                }
                                chunk_buf = heap_chunk;
                            }
                            char fp_barrier = 0;
                            for (npy_intp i0 = args->start; i0 < N; i0 += chunk_rows) {
                                npy_intp i1 = i0 + chunk_rows;
                                if (i1 > N) i1 = N;
                                npy_intp cur_rows = i1 - i0;
                                memcpy(chunk_buf, A + i0 * N, (size_t)(cur_rows * N) * sizeof(double));
                                npy_clear_floatstatus_barrier(&fp_barrier);
                                for (npy_intp i = i0; i < i1; i++) {
                                    double *Ai = A + i * N;
                                    for (npy_intp j = 0; j < i; j++) {
                                        const double *Aj = A + j * N;
                                        npy_intp k = 0;
                                        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                                        for (; k + 4 <= j; k += 4) {
                                            s0 += Ai[k]     * Aj[k];
                                            s1 += Ai[k + 1] * Aj[k + 1];
                                            s2 += Ai[k + 2] * Aj[k + 2];
                                            s3 += Ai[k + 3] * Aj[k + 3];
                                        }
                                        double dot = (s0 + s1) + (s2 + s3);
                                        for (; k < j; k++) dot += Ai[k] * Aj[k];
                                        Ai[j] = (Ai[j] - dot) / Aj[j];
                                    }
                                    npy_intp k = 0;
                                    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                                    for (; k + 4 <= i; k += 4) {
                                        s0 += Ai[k]     * Ai[k];
                                        s1 += Ai[k + 1] * Ai[k + 1];
                                        s2 += Ai[k + 2] * Ai[k + 2];
                                        s3 += Ai[k + 3] * Ai[k + 3];
                                    }
                                    double diag_dot = (s0 + s1) + (s2 + s3);
                                    for (; k < i; k++) diag_dot += Ai[k] * Ai[k];
                                    Ai[i] = sqrt(Ai[i] - diag_dot);
                                }
                                int fpe = npy_get_floatstatus_barrier(&fp_barrier);
                                if ((fpe & watched_fpe) != 0) {
                                    memcpy(A + i0 * N, chunk_buf, (size_t)(cur_rows * N) * sizeof(double));
                                    PyMem_Free(heap_chunk);
                                    *args->completed = i0 - args->start;
                                    crossjit_stats.v4_fpe_rollback_miss++;
                                    return PYJIT_RESULT_MISS;
                                }
                            }
                            PyMem_Free(heap_chunk);
                            *args->completed = args->len;
                            crossjit_stats.v4_loop_lifted_exec_hit++;
                            crossjit_stats.v4_cholesky_exec_hit++;
                            return PYJIT_RESULT_HIT;
                        }
                    }
                }
            }
        }
        /* Collect distinct write target arrays for per-iteration rollback safety. */
        PyArrayObject *targets[PYJIT_LOOP_MAX_STMTS];
        uint8_t n_targets = 0;
        int all_targets_c_contig = 1;
        int row_scoped_ok = 1;
        for (uint8_t s = 0; s < lp->sub_count; s++) {
            NumpyCrossJitLoopState *sp = lp->sub_plans[s];
            PyObject *tobj = NULL;
            if (!lp->nested_stmt_is_inner[s]) {
                tobj = (sp->dst_extra_slot >= 0 && args->extra_objs[sp->dst_extra_slot] != NULL) ?
                    args->extra_objs[sp->dst_extra_slot] : args->container;
                if (!(sp->kind == NUMPY_LOOP_PLAN_SLICE_DAG && sp->dst_ndim == 2 &&
                      sp->dst_dims[0].kind == PYJIT_SUBSCR_INDEX &&
                      sp->dst_dims[0].index.iv_coeff == 1 && sp->dst_dims[0].index.offset == 0 &&
                      sp->dst_idx_inv[0] < 0)) {
                    row_scoped_ok = 0;
                }
            }
            else {
                tobj = (lp->nested_inner_cont_extra[s] >= 0 &&
                    args->extra_objs[lp->nested_inner_cont_extra[s]] != NULL) ?
                    args->extra_objs[lp->nested_inner_cont_extra[s]] : args->container;
                if (sp->kind == NUMPY_LOOP_PLAN_AFFINE_RECURRENCE) {
                    if (!(sp->ndim == 2 && sp->idx[0].iv_coeff == 0 && sp->idx[0].offset == 0 &&
                          sp->idx_inv_slot[0] >= 0 && lp->nested_inner_inv_map[s][sp->idx_inv_slot[0]] == -2)) {
                        row_scoped_ok = 0;
                    }
                }
                else if (sp->kind == NUMPY_LOOP_PLAN_SLICE_DAG || sp->kind == NUMPY_LOOP_PLAN_SCALAR_BLAS_DAG) {
                    if (!(sp->dst_ndim == 2 && sp->dst_dims[0].kind == PYJIT_SUBSCR_INDEX &&
                          sp->dst_dims[0].index.iv_coeff == 0 && sp->dst_dims[0].index.offset == 0 &&
                          sp->dst_idx_inv[0] >= 0 && lp->nested_inner_inv_map[s][sp->dst_idx_inv[0]] == -2)) {
                        row_scoped_ok = 0;
                    }
                }
                else {
                    row_scoped_ok = 0;
                }
            }
            if (tobj == NULL || !PyArray_CheckExact(tobj)) {
                return PYJIT_RESULT_MISS;
            }
            PyArrayObject *tarr = (PyArrayObject *)tobj;
            if (!PyArray_IS_C_CONTIGUOUS(tarr)) {
                all_targets_c_contig = 0;
                row_scoped_ok = 0;
            }
            if (PyArray_NDIM(tarr) != 2) {
                row_scoped_ok = 0;
            }
            int dup = 0;
            for (uint8_t t = 0; t < n_targets; t++) {
                if (targets[t] == tarr) { dup = 1; break; }
            }
            if (!dup) {
                targets[n_targets++] = tarr;
            }
        }
        if (!all_targets_c_contig) {
            return PYJIT_RESULT_MISS;
        }
        size_t total_backup_bytes = 0;
        for (uint8_t t = 0; t < n_targets; t++) {
            size_t b = row_scoped_ok ?
                (size_t)PyArray_STRIDE(targets[t], 0) :
                (size_t)PyArray_NBYTES(targets[t]);
            total_backup_bytes += b;
        }
        if (total_backup_bytes > (4u * 1024u * 1024u)) {
            return PYJIT_RESULT_MISS;
        }
        char stack_backup[8192];
        char *heap_backup = NULL;
        char *backup_buf = stack_backup;
        if (total_backup_bytes > sizeof(stack_backup)) {
            heap_backup = (char *)PyMem_Malloc(total_backup_bytes);
            if (heap_backup == NULL) {
                return PYJIT_RESULT_MISS;
            }
            backup_buf = heap_backup;
        }

        int prev_active = g_nested_hoisted_active;
        int prev_errmask = g_nested_hoisted_errmask;
        g_nested_hoisted_active = 1;
        g_nested_hoisted_errmask = hoisted_errmask;
        for (Py_ssize_t oiter = 0; oiter < args->len; oiter++) {
            Py_ssize_t oiv = args->start + oiter * args->step;
            /* Snapshot target bytes before mutating anything in outer iteration oiter. */
            if (row_scoped_ok) {
                char *bp = backup_buf;
                for (uint8_t t = 0; t < n_targets; t++) {
                    if (oiv < 0 || oiv >= PyArray_DIM(targets[t], 0)) {
                        PyMem_Free(heap_backup);
                        g_nested_hoisted_active = prev_active;
                        g_nested_hoisted_errmask = prev_errmask;
                        *args->completed = oiter;
                        return PYJIT_RESULT_MISS;
                    }
                    size_t rbytes = (size_t)PyArray_STRIDE(targets[t], 0);
                    memcpy(bp, PyArray_BYTES(targets[t]) + oiv * PyArray_STRIDE(targets[t], 0), rbytes);
                    bp += rbytes;
                }
            }
            else {
                char *bp = backup_buf;
                for (uint8_t t = 0; t < n_targets; t++) {
                    size_t nbytes = (size_t)PyArray_NBYTES(targets[t]);
                    memcpy(bp, PyArray_BYTES(targets[t]), nbytes);
                    bp += nbytes;
                }
            }
            PyJitResult iter_status = PYJIT_RESULT_HIT;
            for (uint8_t s = 0; s < lp->sub_count; s++) {
                NumpyCrossJitLoopState *sp = lp->sub_plans[s];
                if (!lp->nested_stmt_is_inner[s]) {
                    Py_ssize_t sub_completed = 0;
                    PyJitLoopExecCtx step_ctx = *args;
                    step_ctx.start = oiv;
                    step_ctx.step = 1;
                    step_ctx.len = 1;
                    step_ctx.completed = &sub_completed;
                    if (sp->dst_extra_slot >= 0 && args->extra_objs[sp->dst_extra_slot] != NULL) {
                        step_ctx.container = args->extra_objs[sp->dst_extra_slot];
                    }
                    else {
                        step_ctx.container = args->container;
                    }
                    PyJitResult r = numpy_crossjit_run_counted_loop(sp, &step_ctx);
                    if (r != PYJIT_RESULT_HIT) {
                        iter_status = r;
                        break;
                    }
                }
                else {
                    const PyJitInnerLoopSpec *spec = &lp->nested_inner_spec[s];
                    Py_ssize_t istart = 0;
                    if (spec->has_start) {
                        if (lp->nested_start_shape_extra[s] >= 0) {
                            PyObject *so = args->extra_objs[lp->nested_start_shape_extra[s]];
                            if (so == NULL || !PyArray_CheckExact(so) ||
                                spec->start_shape_axis >= (uint8_t)PyArray_NDIM((PyArrayObject *)so)) {
                                iter_status = PYJIT_RESULT_MISS;
                                break;
                            }
                            istart = PyArray_DIM((PyArrayObject *)so, spec->start_shape_axis);
                        }
                        else {
                            Py_ssize_t inv = lp->nested_start_inv[s] >= 0 ?
                                args->inv_values[lp->nested_start_inv[s]] : 0;
                            istart = spec->start.iv_coeff * oiv + inv + spec->start.offset;
                        }
                    }
                    Py_ssize_t istop = 0;
                    if (lp->nested_stop_shape_extra[s] >= 0) {
                        PyObject *so = args->extra_objs[lp->nested_stop_shape_extra[s]];
                        if (so == NULL || !PyArray_CheckExact(so) ||
                            spec->stop_shape_axis >= (uint8_t)PyArray_NDIM((PyArrayObject *)so)) {
                            iter_status = PYJIT_RESULT_MISS;
                            break;
                        }
                        istop = PyArray_DIM((PyArrayObject *)so, spec->stop_shape_axis);
                    }
                    else {
                        Py_ssize_t inv = lp->nested_stop_inv[s] >= 0 ?
                            args->inv_values[lp->nested_stop_inv[s]] : 0;
                        istop = spec->stop.iv_coeff * oiv + inv + spec->stop.offset;
                    }
                    Py_ssize_t ilen = istop > istart ? (istop - istart) : 0;
                    if (ilen <= 0) {
                        continue;
                    }
                    Py_ssize_t sub_completed = 0;
                    PyJitLoopExecCtx inner_ctx;
                    memset(&inner_ctx, 0, sizeof(inner_ctx));
                    inner_ctx.start = istart;
                    inner_ctx.step = 1;
                    inner_ctx.len = ilen;
                    inner_ctx.container = (lp->nested_inner_cont_extra[s] >= 0 &&
                        args->extra_objs[lp->nested_inner_cont_extra[s]] != NULL) ?
                        args->extra_objs[lp->nested_inner_cont_extra[s]] : args->container;
                    inner_ctx.completed = &sub_completed;
                    for (uint8_t k = 0; k < lp->nested_inner_inv_count[s]; k++) {
                        int8_t m = lp->nested_inner_inv_map[s][k];
                        inner_ctx.inv_values[k] = (m == -2) ? oiv :
                            (m >= 0 ? args->inv_values[m] : 0);
                    }
                    for (uint8_t k = 0; k < lp->nested_inner_extra_count[s]; k++) {
                        int8_t m = lp->nested_inner_extra_map[s][k];
                        inner_ctx.extra_objs[k] = m >= 0 ? args->extra_objs[m] : NULL;
                    }
                    PyJitResult r = numpy_crossjit_run_counted_loop(sp, &inner_ctx);
                    if (r != PYJIT_RESULT_HIT) {
                        iter_status = r;
                        break;
                    }
                }
            }
            if (iter_status != PYJIT_RESULT_HIT) {
                /* Roll back all writes from the incomplete outer iteration oiter. */
                if (row_scoped_ok) {
                    const char *bp = backup_buf;
                    for (uint8_t t = 0; t < n_targets; t++) {
                        size_t rbytes = (size_t)PyArray_STRIDE(targets[t], 0);
                        memcpy(PyArray_BYTES(targets[t]) + oiv * PyArray_STRIDE(targets[t], 0), bp, rbytes);
                        bp += rbytes;
                    }
                }
                else {
                    const char *bp = backup_buf;
                    for (uint8_t t = 0; t < n_targets; t++) {
                        size_t nbytes = (size_t)PyArray_NBYTES(targets[t]);
                        memcpy(PyArray_BYTES(targets[t]), bp, nbytes);
                        bp += nbytes;
                    }
                }
                PyMem_Free(heap_backup);
                g_nested_hoisted_active = prev_active;
                g_nested_hoisted_errmask = prev_errmask;
                *args->completed = oiter;
                return iter_status;
            }
        }
        PyMem_Free(heap_backup);
        g_nested_hoisted_active = prev_active;
        g_nested_hoisted_errmask = prev_errmask;
        *args->completed = args->len;
        crossjit_stats.v4_loop_lifted_exec_hit++;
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
        /* Non-hoisted multi-stmt fallback: back up write targets per outer iteration. */
        PyArrayObject *mtargets[PYJIT_LOOP_MAX_STMTS];
        uint8_t m_ntargets = 0;
        size_t m_backup_bytes = 0;
        for (uint8_t s = 0; s < lp->sub_count; s++) {
            NumpyCrossJitLoopState *sp = lp->sub_plans[s];
            PyObject *tobj = (sp->dst_extra_slot >= 0 && args->extra_objs[sp->dst_extra_slot] != NULL) ?
                args->extra_objs[sp->dst_extra_slot] : args->container;
            if (tobj == NULL || !PyArray_CheckExact(tobj) || !PyArray_IS_C_CONTIGUOUS((PyArrayObject *)tobj)) {
                return PYJIT_RESULT_MISS;
            }
            PyArrayObject *tarr = (PyArrayObject *)tobj;
            int dup = 0;
            for (uint8_t t = 0; t < m_ntargets; t++) {
                if (mtargets[t] == tarr) { dup = 1; break; }
            }
            if (!dup) {
                mtargets[m_ntargets++] = tarr;
                m_backup_bytes += (size_t)PyArray_NBYTES(tarr);
            }
        }
        if (m_backup_bytes > (4u * 1024u * 1024u)) {
            return PYJIT_RESULT_MISS;
        }
        char m_stack_backup[8192];
        char *m_heap_backup = NULL;
        char *m_backup_buf = m_stack_backup;
        if (m_backup_bytes > sizeof(m_stack_backup)) {
            m_heap_backup = (char *)PyMem_Malloc(m_backup_bytes);
            if (m_heap_backup == NULL) {
                return PYJIT_RESULT_MISS;
            }
            m_backup_buf = m_heap_backup;
        }
        for (Py_ssize_t iter = 0; iter < args->len; iter++) {
            char *bp = m_backup_buf;
            for (uint8_t t = 0; t < m_ntargets; t++) {
                size_t nb = (size_t)PyArray_NBYTES(mtargets[t]);
                memcpy(bp, PyArray_BYTES(mtargets[t]), nb);
                bp += nb;
            }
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
                    const char *rbp = m_backup_buf;
                    for (uint8_t t = 0; t < m_ntargets; t++) {
                        size_t nb = (size_t)PyArray_NBYTES(mtargets[t]);
                        memcpy(PyArray_BYTES(mtargets[t]), rbp, nb);
                        rbp += nb;
                    }
                    PyMem_Free(m_heap_backup);
                    *args->completed = iter;
                    return r;
                }
            }
        }
        PyMem_Free(m_heap_backup);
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
    if (!g_nested_hoisted_active && lp->builtin_ufunc_mask != 0 &&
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
        if (g_nested_hoisted_active) {
            errmask = g_nested_hoisted_errmask;
        }
        else {
            if (_get_bufsize_errmask(NULL, &errmask) < 0) {
                PyErr_Clear();
                return PYJIT_RESULT_MISS;
            }
            if ((errmask & ~0x249) != 0) {
                return PYJIT_RESULT_MISS;
            }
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
                            else if (kn->op == CJ_OP_SQRT) of = sqrtf(lf);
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
                            else if (kn->op == CJ_OP_SQRT) ov = sqrt(lv);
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
        if (g_nested_hoisted_active) {
            errmask = g_nested_hoisted_errmask;
        }
        else {
            if (_get_bufsize_errmask(NULL, &errmask) < 0) {
                PyErr_Clear();
                return PYJIT_RESULT_MISS;
            }
            if ((errmask & ~0x249) != 0) {
                return PYJIT_RESULT_MISS;
            }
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
                if (args->len > 1 &&
                    ((sd->has_start && sd->start.iv_coeff != 0) ||
                     (sd->has_stop && sd->stop.iv_coeff != 0) ||
                     (sd->has_step && sd->step.iv_coeff != 0))) {
                    return PYJIT_RESULT_MISS;
                }
                Py_ssize_t step = sd->has_step ?
                    (sd->step.iv_coeff * args->start + sd->step.offset +
                     (lp->dst_step_inv[d] >= 0 ? args->inv_values[lp->dst_step_inv[d]] : 0)) : 1;
                if (step == 0) return PYJIT_RESULT_MISS;
                Py_ssize_t s0 = sd->has_start ?
                    (sd->start.iv_coeff * args->start + sd->start.offset +
                     (lp->dst_start_inv[d] >= 0 ? args->inv_values[lp->dst_start_inv[d]] : 0)) :
                    (step > 0 ? 0 : dim_len - 1);
                Py_ssize_t s1 = sd->has_stop ?
                    (sd->stop.iv_coeff * args->start + sd->stop.offset +
                     (lp->dst_stop_inv[d] >= 0 ? args->inv_values[lp->dst_stop_inv[d]] : 0)) :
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
                        if (args->len > 1 &&
                            ((sd->has_start && sd->start.iv_coeff != 0) ||
                             (sd->has_stop && sd->stop.iv_coeff != 0) ||
                             (sd->has_step && sd->step.iv_coeff != 0))) {
                            return PYJIT_RESULT_MISS;
                        }
                        Py_ssize_t step = sd->has_step ?
                            (sd->step.iv_coeff * args->start + sd->step.offset +
                             (ip->step_inv[d] >= 0 ? args->inv_values[ip->step_inv[d]] : 0)) : 1;
                        if (step == 0) return PYJIT_RESULT_MISS;
                        Py_ssize_t s0 = sd->has_start ?
                            (sd->start.iv_coeff * args->start + sd->start.offset +
                             (ip->start_inv[d] >= 0 ? args->inv_values[ip->start_inv[d]] : 0)) :
                            (step > 0 ? 0 : dlen - 1);
                        Py_ssize_t s1 = sd->has_stop ?
                            (sd->stop.iv_coeff * args->start + sd->stop.offset +
                             (ip->stop_inv[d] >= 0 ? args->inv_values[ip->stop_inv[d]] : 0)) :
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
                            vp, vks, vms, m_len, itemsize) ||
                        (args->len == 1 && vms == dst_mstride && vms > 0 && vp >= dst_ptr)) {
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
            ctx.fp_policy = g_numpy_crossjit_fp_policy;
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
            ctx.fp_policy = g_numpy_crossjit_fp_policy;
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
                rctx.fp_policy = g_numpy_crossjit_fp_policy;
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
        if (g_nested_hoisted_active) {
            errmask = g_nested_hoisted_errmask;
        }
        else {
            if (_get_bufsize_errmask(NULL, &errmask) < 0) {
                PyErr_Clear();
                return PYJIT_RESULT_MISS;
            }
            if ((errmask & ~0x249) != 0) return PYJIT_RESULT_MISS;
        }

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
        load_module_attr(module, "greater", &crossjit_state.greater) < 0 ||
        load_module_attr(module, "greater_equal", &crossjit_state.greater_equal) < 0 ||
        load_module_attr(module, "equal", &crossjit_state.equal) < 0 ||
        load_module_attr(module, "not_equal", &crossjit_state.not_equal) < 0 ||
        load_module_attr(module, "where", &crossjit_state.where) < 0 ||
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
