#ifndef NUMPY_CORE_SRC_UMATH_JIT_KERNEL_H
#define NUMPY_CORE_SRC_UMATH_JIT_KERNEL_H

#include "numpy/arrayobject.h"
#include "cj_ir.h"

#define NUMPY_CROSSJIT_MAX_NODES CJ_MAX_NODES
#define NUMPY_CROSSJIT_MAX_INPUTS CJ_MAX_INPUTS
#define NUMPY_CROSSJIT_MAX_SLOTS CJ_MAX_SLOTS

typedef CjPrimitiveOpcode NumpyCrossJitKernelOp;
#define NUMPY_CROSSJIT_KERNEL_ADD CJ_OP_ADD
#define NUMPY_CROSSJIT_KERNEL_SUBTRACT CJ_OP_SUBTRACT
#define NUMPY_CROSSJIT_KERNEL_MULTIPLY CJ_OP_MULTIPLY
#define NUMPY_CROSSJIT_KERNEL_TRUE_DIVIDE CJ_OP_TRUE_DIVIDE
#define NUMPY_CROSSJIT_KERNEL_NEGATIVE CJ_OP_NEGATIVE
#define NUMPY_CROSSJIT_KERNEL_MINIMUM CJ_OP_MINIMUM
#define NUMPY_CROSSJIT_KERNEL_MAXIMUM CJ_OP_MAXIMUM
#define NUMPY_CROSSJIT_KERNEL_SQRT CJ_OP_SQRT
#define NUMPY_CROSSJIT_KERNEL_SQUARE CJ_OP_SQUARE
#define NUMPY_CROSSJIT_KERNEL_ABS CJ_OP_ABS
#define NUMPY_CROSSJIT_KERNEL_EXP CJ_OP_EXP
#define NUMPY_CROSSJIT_KERNEL_TANH CJ_OP_TANH
typedef CjKernelNode NumpyCrossJitKernelNode;

/* Unified N-D row iteration driver shared by Tier-A SIMD, Tier-B LLVM ORC,
 * strided store fusion, and builtin ufunc stage loops. */
typedef int (*CjNdRowFn)(
    const void *const *row_inputs, const npy_intp *inner_strides,
    char *dst_row, npy_intp out_inner_stride, npy_intp inner_size, void *ctx);

static inline int
cj_nd_iterate_rows(
    uint8_t input_count, const void *const *inputs,
    const npy_intp input_strides[][NPY_MAXDIMS], uint8_t ndim,
    const npy_intp *dimensions, char *out, const npy_intp *out_strides,
    npy_intp size, CjNdRowFn fn, void *ctx)
{
    if (size == 0) {
        return 1;
    }
    if (ndim == 0) {
        npy_intp zero_strides[NUMPY_CROSSJIT_MAX_INPUTS] = {0};
        return fn(inputs, zero_strides, out, 0, 1, ctx);
    }
    if (ndim == 1) {
        npy_intp inner_strides[NUMPY_CROSSJIT_MAX_INPUTS];
        for (uint8_t in = 0; in < input_count; in++) {
            inner_strides[in] = input_strides[in][0];
        }
        return fn(inputs, inner_strides, out, out_strides[0], size, ctx);
    }
    int inner_axis = (int)ndim - 1;
    npy_intp inner_size = dimensions[inner_axis];
    if (inner_size == 0) {
        return 1;
    }
    npy_intp outer_size = size / inner_size;
    npy_intp inner_strides[NUMPY_CROSSJIT_MAX_INPUTS];
    npy_intp offsets[NUMPY_CROSSJIT_MAX_INPUTS] = {0};
    npy_intp dst_offset = 0;
    npy_intp coords[NPY_MAXDIMS] = {0};
    const void *row_inputs[NUMPY_CROSSJIT_MAX_INPUTS];
    for (uint8_t in = 0; in < input_count; in++) {
        inner_strides[in] = input_strides[in][inner_axis];
    }
    npy_intp out_inner_stride = out_strides[inner_axis];
    for (npy_intp outer = 0; outer < outer_size; outer++) {
        for (uint8_t in = 0; in < input_count; in++) {
            row_inputs[in] = (const char *)inputs[in] + offsets[in];
        }
        if (!fn(row_inputs, inner_strides, out + dst_offset,
                out_inner_stride, inner_size, ctx)) {
            return 0;
        }
        for (int axis = inner_axis - 1; axis >= 0; axis--) {
            coords[axis]++;
            dst_offset += out_strides[axis];
            for (uint8_t in = 0; in < input_count; in++) {
                offsets[in] += input_strides[in][axis];
            }
            if (coords[axis] < dimensions[axis]) {
                break;
            }
            coords[axis] = 0;
            dst_offset -= dimensions[axis] * out_strides[axis];
            for (uint8_t in = 0; in < input_count; in++) {
                offsets[in] -= dimensions[axis] * input_strides[in][axis];
            }
        }
    }
    return 1;
}

/* CrossJIT v4 Tier-A explicit SIMD block-vectorized DAG executor (NEON / AVX2). */
int numpy_crossjit_kernel_simd(
    const NumpyCrossJitKernelNode *nodes, uint8_t node_count,
    uint8_t input_count, uint32_t scalar_mask, uint8_t output_slot, int typenum,
    const void *const *inputs,
    const npy_intp input_strides[][NPY_MAXDIMS], uint8_t ndim,
    const npy_intp *dimensions, void *output, npy_intp size);

/* CrossJIT v4 Tier-A strided-output SIMD DAG executor for STORE_SUBSCR fusion. */
int numpy_crossjit_kernel_simd_strided_out(
    const NumpyCrossJitKernelNode *nodes, uint8_t node_count,
    uint8_t input_count, uint32_t scalar_mask, uint8_t output_slot, int typenum,
    const void *const *inputs,
    const npy_intp input_strides[][NPY_MAXDIMS], uint8_t ndim,
    const npy_intp *dimensions, void *output,
    const npy_intp *out_strides, npy_intp size);

#endif /* NUMPY_CORE_SRC_UMATH_JIT_KERNEL_H */
