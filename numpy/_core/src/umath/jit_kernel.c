/* CrossJIT v4 Tier-A explicit SIMD elementwise DAG executor. */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif
#define NPY_NO_DEPRECATED_API NPY_API_VERSION
#define _MULTIARRAYMODULE
#define _UMATHMODULE

#include <string.h>

#include "jit_kernel.h"
#include "jit_simd.h"

static CjNdRowFn
cj_select_row_cb(int typenum, npy_intp *elem_size_out)
{
    if (typenum == NPY_DOUBLE) {
        *elem_size_out = (npy_intp)sizeof(double);
        return cj_simd_row_cb_f64;
    }
    if (typenum == NPY_FLOAT) {
        *elem_size_out = (npy_intp)sizeof(float);
        return cj_simd_row_cb_f32;
    }
    if (typenum == NPY_INT && sizeof(npy_int) == sizeof(npy_uint32)) {
        *elem_size_out = (npy_intp)sizeof(npy_uint32);
        return cj_simd_row_cb_i32;
    }
    if ((typenum == NPY_LONG && sizeof(npy_long) == sizeof(npy_uint64)) ||
        (typenum == NPY_LONGLONG && sizeof(npy_longlong) == sizeof(npy_uint64))) {
        *elem_size_out = (npy_intp)sizeof(npy_uint64);
        return cj_simd_row_cb_i64;
    }
    return NULL;
}

int
numpy_crossjit_kernel_simd(
    const NumpyCrossJitKernelNode *nodes, uint8_t node_count,
    uint8_t input_count, uint16_t scalar_mask, uint8_t output_slot, int typenum,
    const void *const *inputs,
    const npy_intp input_strides[][NPY_MAXDIMS], uint8_t ndim,
    const npy_intp *dimensions, void *output, npy_intp size)
{
    (void)scalar_mask;
    if (nodes == NULL || inputs == NULL || input_strides == NULL ||
        (dimensions == NULL && ndim != 0) ||
        (output == NULL && size != 0) ||
        node_count == 0 || node_count > NUMPY_CROSSJIT_MAX_NODES ||
        input_count == 0 || input_count > NUMPY_CROSSJIT_MAX_INPUTS ||
        output_slot >= NUMPY_CROSSJIT_MAX_SLOTS) {
        return 0;
    }
    npy_intp elem_size = 0;
    CjNdRowFn cb = cj_select_row_cb(typenum, &elem_size);
    if (cb == NULL) {
        return 0;
    }
    npy_intp out_strides[NPY_MAXDIMS] = {0};
    npy_intp st = elem_size;
    for (int ax = (int)ndim - 1; ax >= 0; ax--) {
        out_strides[ax] = st;
        st *= dimensions[ax];
    }
    CjSimdRowCtx ctx = { nodes, node_count, input_count, output_slot };
    return cj_nd_iterate_rows(
        input_count, inputs, input_strides, ndim, dimensions,
        (char *)output, out_strides, size, cb, &ctx);
}

int
numpy_crossjit_kernel_simd_strided_out(
    const NumpyCrossJitKernelNode *nodes, uint8_t node_count,
    uint8_t input_count, uint16_t scalar_mask, uint8_t output_slot, int typenum,
    const void *const *inputs,
    const npy_intp input_strides[][NPY_MAXDIMS], uint8_t ndim,
    const npy_intp *dimensions, void *output,
    const npy_intp *out_strides, npy_intp size)
{
    (void)scalar_mask;
    if (nodes == NULL || inputs == NULL || input_strides == NULL ||
        (dimensions == NULL && ndim != 0) ||
        (out_strides == NULL && ndim != 0) ||
        (output == NULL && size != 0) ||
        node_count == 0 || node_count > NUMPY_CROSSJIT_MAX_NODES ||
        input_count == 0 || input_count > NUMPY_CROSSJIT_MAX_INPUTS ||
        output_slot >= NUMPY_CROSSJIT_MAX_SLOTS) {
        return 0;
    }
    npy_intp elem_size = 0;
    CjNdRowFn cb = cj_select_row_cb(typenum, &elem_size);
    if (cb == NULL) {
        return 0;
    }
    CjSimdRowCtx ctx = { nodes, node_count, input_count, output_slot };
    return cj_nd_iterate_rows(
        input_count, inputs, input_strides, ndim, dimensions,
        (char *)output, out_strides, size, cb, &ctx);
}
