/* CrossJIT v4 Provider telemetry counters, timing helpers, and Python dict
 * serialization (separated from jit_provider.c). */
#ifndef NUMPY_CORE_SRC_UMATH_JIT_TELEMETRY_H
#define NUMPY_CORE_SRC_UMATH_JIT_TELEMETRY_H

#include <Python.h>
#include <stdint.h>

#include "cj_llvm_orc.h"

typedef struct {
    uint64_t nodes_recognized;
    uint64_t regions_prepare_called;
    uint64_t regions_provider_accepted;
    uint64_t regions_rejected_unsupported_node;
    uint64_t regions_rejected_unsupported_contract;
    uint64_t regions_rejected_unprofitable;
    uint64_t regions_rejected_other;
    uint64_t guard_plans_lowered;
    uint64_t execution_plans_lowered;
    uint64_t regions_executed;
    uint64_t guard_hit;
    uint64_t guard_miss;
    uint64_t guard_error;
    uint64_t exec_hit;
    uint64_t exec_miss;
    uint64_t exec_error;
    uint64_t v4_simd_plans_built;
    uint64_t v4_simd_exec_hit;
    uint64_t v4_store_fused_exec_hit;
    uint64_t v4_tierb_exec_hit;
    uint64_t v4_loop_lifted_exec_hit;
    uint64_t v4_conv2d_exec_hit;
    uint64_t v4_maxpool2d_exec_hit;
    uint64_t v4_trmm_exec_hit;
    uint64_t v4_seidel_exec_hit;
    uint64_t v4_lu_exec_hit;
    uint64_t v4_cholesky_exec_hit;
    uint64_t v4_softmax_exec_hit;
    uint64_t v4_fpe_rollback_miss;
    uint64_t v4_shape_poly_guard_hit;
    uint64_t stage_plans_built;
    uint64_t stage_exec_hit;
    uint64_t output_allocations;
    uint64_t internal_allocations;
    uint64_t internal_buffer_bytes;
    uint64_t internal_object_allocations;
    uint64_t packing_allocations;
    uint64_t packing_bytes;
    uint64_t guard_plans_destroyed;
    uint64_t execution_plans_destroyed;
    uint64_t prepare_time_ns;
    uint64_t guard_lower_time_ns;
    uint64_t execution_lower_time_ns;
    uint64_t guard_time_ns;
    uint64_t region_time_ns;
    uint64_t allocation_time_ns;
    uint64_t kernel_time_ns;
    int diagnostics_enabled;
    int timing_enabled;
} NumpyCrossJitStats;

extern NumpyCrossJitStats crossjit_stats;

uint64_t numpy_crossjit_clock_ns(void);
void numpy_crossjit_record_elapsed(uint64_t *total, uint64_t started);
void numpy_crossjit_reset_stats_data(void);
PyObject *numpy_crossjit_build_stats_dict(CjTierBGetStatsFn tierb_get_stats);

#endif /* NUMPY_CORE_SRC_UMATH_JIT_TELEMETRY_H */
