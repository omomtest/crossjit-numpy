#ifndef NUMPY_CORE_SRC_UMATH_JIT_LLVM_ORC_H
#define NUMPY_CORE_SRC_UMATH_JIT_LLVM_ORC_H

#include <stddef.h>
#include <stdint.h>

#include "jit_ir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 1D row-level native SIMD kernel compiled by Tier-B LLVM ORC JIT. */
typedef void (*CjTierBRowFn)(
    const void *const *inputs,
    const intptr_t *strides,
    void *out,
    intptr_t out_stride,
    intptr_t size);

/* 2D native SIMD kernel with outer loop sunk inside LLVM ORC (Opt 4). */
typedef void (*CjTierB2DFn)(
    const void *const *inputs,
    const intptr_t *inner_strides,
    const intptr_t *outer_strides,
    void *out,
    intptr_t out_inner_stride,
    intptr_t out_outer_stride,
    intptr_t outer_size,
    intptr_t inner_size);

/* Counted-loop native kernel compiled by Tier-B LLVM ORC (Opt 3). */
typedef void (*CjTierBLoopRecFn)(
    void *base_ptr,
    const void *src_ptr,
    intptr_t step_off,
    intptr_t src_step_off,
    intptr_t len,
    double const_val);

typedef struct {
    CjKernelNode nodes[CJ_MAX_NODES];
    uint8_t node_count;
    uint8_t input_count;
    uint8_t output_slot;
    uint8_t dtype_kind;         /* CjDtypeKind: 0=f64, 1=f32, 2=i32, 3=i64 (Opt 5) */
    uint16_t scalar_mask;       /* bit i: inner_stride[i] == 0 */
    uint16_t contig_input_mask; /* bit i: inner_stride[i] == elem_size */
    uint8_t out_is_contig;      /* 1: out_stride == elem_size */
    uint8_t is_2d;              /* 1: 2D sunk-outer-loop kernel (Opt 4) */
} CjTierBKernelKey;

typedef struct {
    uint8_t kind;               /* 0=affine_rec_add_div, 1=single_op_const, 2=single_op_src */
    uint8_t dtype_kind;         /* 0=f64, 1=f32 */
    uint8_t op;                 /* CjPrimitiveOpcode */
    uint8_t unit_contig_prev;   /* 1: step_off == elem && src == base - elem */
} CjTierBLoopKey;

typedef struct {
    uint64_t compiled_kernels;
    uint64_t cache_hits;
    uint64_t compile_failures;
    uint64_t compile_time_ns;
} CjTierBStats;

/* Exported symbols resolved via dlopen() from libcrossjit_llvm.dylib/.so */
typedef CjTierBRowFn (*CjTierBCompileFn)(const CjTierBKernelKey *key);
typedef CjTierB2DFn (*CjTierBCompile2DFn)(const CjTierBKernelKey *key);
typedef CjTierBLoopRecFn (*CjTierBCompileLoopFn)(const CjTierBLoopKey *key);
typedef void (*CjTierBGetStatsFn)(CjTierBStats *out);

#ifdef __cplusplus
}
#endif

#endif /* NUMPY_CORE_SRC_UMATH_JIT_LLVM_ORC_H */
