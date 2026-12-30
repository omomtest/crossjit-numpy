/* CrossJIT v4 Provider telemetry implementation. */
#define NPY_NO_DEPRECATED_API NPY_API_VERSION
#define _MULTIARRAYMODULE
#define _UMATHMODULE

#include <Python.h>
#include <string.h>
#include <time.h>

#include "jit_telemetry.h"

NumpyCrossJitStats crossjit_stats;

uint64_t
numpy_crossjit_clock_ns(void)
{
    if (!crossjit_stats.timing_enabled) {
        return 0;
    }
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
        return 0;
    }
    return (uint64_t)now.tv_sec * UINT64_C(1000000000) +
           (uint64_t)now.tv_nsec;
}

void
numpy_crossjit_record_elapsed(uint64_t *total, uint64_t started)
{
    if (started == 0) {
        return;
    }
    uint64_t ended = numpy_crossjit_clock_ns();
    if (ended >= started) {
        *total += ended - started;
    }
}

void
numpy_crossjit_reset_stats_data(void)
{
    memset(&crossjit_stats, 0, sizeof(crossjit_stats));
    const char *diagnostics = Py_GETENV("NPY_CROSSJIT_DIAGNOSTICS");
    const char *timing = Py_GETENV("NPY_CROSSJIT_TELEMETRY_TIMING");
    crossjit_stats.diagnostics_enabled =
        diagnostics != NULL && strcmp(diagnostics, "1") == 0;
    crossjit_stats.timing_enabled =
        crossjit_stats.diagnostics_enabled &&
        timing != NULL && strcmp(timing, "1") == 0;
}

static int
dict_set_u64(PyObject *dict, const char *name, uint64_t value)
{
    PyObject *num = PyLong_FromUnsignedLongLong(value);
    if (num == NULL) {
        return -1;
    }
    int rc = PyDict_SetItemString(dict, name, num);
    Py_DECREF(num);
    return rc;
}

PyObject *
numpy_crossjit_build_stats_dict(CjTierBGetStatsFn tierb_get_stats)
{
    PyObject *result = PyDict_New();
    if (result == NULL) {
        return NULL;
    }
#ifdef PYJIT_PROVIDER_ABI_VERSION
    if (dict_set_u64(result, "provider_abi_version",
                     PYJIT_PROVIDER_ABI_VERSION) < 0) {
        goto error;
    }
#endif
#define ADD_COUNTER(name) do {                                             \
        if (dict_set_u64(result, #name, crossjit_stats.name) < 0) {        \
            goto error;                                                    \
        }                                                                  \
    } while (0)
    ADD_COUNTER(nodes_recognized);
    ADD_COUNTER(regions_prepare_called);
    ADD_COUNTER(regions_provider_accepted);
    ADD_COUNTER(regions_rejected_unsupported_node);
    ADD_COUNTER(regions_rejected_unsupported_contract);
    ADD_COUNTER(regions_rejected_unprofitable);
    ADD_COUNTER(regions_rejected_other);
    ADD_COUNTER(guard_plans_lowered);
    ADD_COUNTER(execution_plans_lowered);
    ADD_COUNTER(regions_executed);
    ADD_COUNTER(guard_hit);
    ADD_COUNTER(guard_miss);
    ADD_COUNTER(guard_error);
    ADD_COUNTER(exec_hit);
    ADD_COUNTER(exec_miss);
    ADD_COUNTER(exec_error);
    ADD_COUNTER(v4_simd_plans_built);
    ADD_COUNTER(v4_simd_exec_hit);
    ADD_COUNTER(v4_store_fused_exec_hit);
    ADD_COUNTER(v4_tierb_exec_hit);
    ADD_COUNTER(v4_loop_lifted_exec_hit);
    ADD_COUNTER(v4_conv2d_exec_hit);
    ADD_COUNTER(v4_maxpool2d_exec_hit);
    ADD_COUNTER(v4_trmm_exec_hit);
    ADD_COUNTER(v4_seidel_exec_hit);
    ADD_COUNTER(v4_lu_exec_hit);
    ADD_COUNTER(v4_cholesky_exec_hit);
    ADD_COUNTER(v4_softmax_exec_hit);
    ADD_COUNTER(v4_fpe_rollback_miss);
    ADD_COUNTER(v4_shape_poly_guard_hit);
    ADD_COUNTER(stage_plans_built);
    ADD_COUNTER(stage_exec_hit);
    ADD_COUNTER(output_allocations);
    ADD_COUNTER(internal_allocations);
    ADD_COUNTER(internal_buffer_bytes);
    ADD_COUNTER(internal_object_allocations);
    ADD_COUNTER(packing_allocations);
    ADD_COUNTER(packing_bytes);
    ADD_COUNTER(guard_plans_destroyed);
    ADD_COUNTER(execution_plans_destroyed);
    ADD_COUNTER(prepare_time_ns);
    ADD_COUNTER(guard_lower_time_ns);
    ADD_COUNTER(execution_lower_time_ns);
    ADD_COUNTER(guard_time_ns);
    ADD_COUNTER(region_time_ns);
    ADD_COUNTER(allocation_time_ns);
    ADD_COUNTER(kernel_time_ns);
#undef ADD_COUNTER
    {
        CjTierBStats tb = {0};
        if (tierb_get_stats != NULL) {
            tierb_get_stats(&tb);
        }
        if (dict_set_u64(result, "v4_tierb_compiled", tb.compiled_kernels) < 0 ||
            dict_set_u64(result, "v4_tierb_compile_time_ns", tb.compile_time_ns) < 0) {
            goto error;
        }
    }
    if (PyDict_SetItemString(
            result, "diagnostics_enabled",
            crossjit_stats.diagnostics_enabled ? Py_True : Py_False) < 0 ||
        PyDict_SetItemString(
            result, "timing_enabled",
            crossjit_stats.timing_enabled ? Py_True : Py_False) < 0) {
        goto error;
    }
    return result;

error:
    Py_DECREF(result);
    return NULL;
}
