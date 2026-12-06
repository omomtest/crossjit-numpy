#ifndef NUMPY_CORE_SRC_UMATH_JIT_LLVM_ORC_H
#define NUMPY_CORE_SRC_UMATH_JIT_LLVM_ORC_H

#include <stddef.h>
#include <stdint.h>

#include "generated_crossjit_execution.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Row-level native SIMD kernel compiled by Tier-B LLVM ORC JIT.
 * Executes one contiguous or strided inner row with zero tmp_buf round-trips. */
typedef void (*CjTierBRowFn)(
    const void *const *inputs,
    const intptr_t *strides,
    void *out,
    intptr_t out_stride,
    intptr_t size);

typedef struct {
    CjKernelNode nodes[CJ_MAX_NODES];
    uint8_t node_count;
    uint8_t input_count;
    uint8_t output_slot;
    uint8_t is_float32;         /* 0 = float64, 1 = float32 */
    uint16_t scalar_mask;       /* bit i: inner_stride[i] == 0 */
    uint16_t contig_input_mask; /* bit i: inner_stride[i] == elem_size */
    uint8_t out_is_contig;      /* 1: out_stride == elem_size */
} CjTierBKernelKey;

typedef struct {
    uint64_t compiled_kernels;
    uint64_t cache_hits;
    uint64_t compile_failures;
    uint64_t compile_time_ns;
} CjTierBStats;

/* Exported symbols resolved via dlopen() from libcrossjit_llvm.dylib/.so */
typedef CjTierBRowFn (*CjTierBCompileFn)(const CjTierBKernelKey *key);
typedef void (*CjTierBGetStatsFn)(CjTierBStats *out);

#ifdef __cplusplus
}
#endif

#endif /* NUMPY_CORE_SRC_UMATH_JIT_LLVM_ORC_H */
