/*
 * CrossJIT v4 Tier-B Runtime SIMD JIT Backend (LLVM 21 ORC LLJIT).
 *
 * Capabilities:
 *  - 1D row-level 4x-unrolled register-resident SIMD kernels (f64, f32, i32, i64).
 *  - 2D sunk-outer-loop native SIMD kernels (hoists ptrs/strides/splats out of outer loop).
 *  - Native counted-loop LLVM ORC compilation (affine recurrences & scalar updates).
 *  - Lightweight LLVM PassBuilder pipeline: instcombine -> loop-mssa(licm) -> gvn.
 *  - Strict IEEE-754 semantics: no fast-math/FMA contraction, NaN-preserving min/max.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <llvm-c/Core.h>
#include <llvm-c/LLJIT.h>
#include <llvm-c/Orc.h>
#include <llvm-c/Target.h>
#include <llvm-c/TargetMachine.h>
#include <llvm-c/Transforms/PassBuilder.h>

#include "jit_llvm_orc.h"

#define CJ_TIERB_CACHE_CAP 512
#define CJ_TIERB_LOOP_CACHE_CAP 64

typedef struct {
    int occupied;
    uint64_t hash;
    CjTierBKernelKey key;
    void *fn;
} CjTierBCacheEntry;

typedef struct {
    int occupied;
    uint64_t hash;
    CjTierBLoopKey key;
    CjTierBLoopRecFn fn;
} CjTierBLoopCacheEntry;

static LLVMOrcLLJITRef g_lljit = NULL;
static LLVMTargetMachineRef g_tm = NULL;
static int g_init_attempted = 0;
static uint64_t g_fn_counter = 0;
static CjTierBCacheEntry g_cache[CJ_TIERB_CACHE_CAP];
static CjTierBLoopCacheEntry g_loop_cache[CJ_TIERB_LOOP_CACHE_CAP];
static CjTierBStats g_stats = {0};

static uint64_t
cj_now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static uint64_t
cj_hash_bytes(const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= UINT64_C(1099511628211);
    }
    return h ? h : 1;
}

static int
cj_tierb_ensure_init(void)
{
    if (g_init_attempted) {
        return g_lljit != NULL;
    }
    g_init_attempted = 1;
    LLVMInitializeNativeTarget();
    LLVMInitializeNativeAsmPrinter();
    LLVMInitializeNativeAsmParser();

    LLVMOrcLLJITBuilderRef builder = LLVMOrcCreateLLJITBuilder();
    LLVMOrcJITTargetMachineBuilderRef jtmb = NULL;
    LLVMErrorRef err = LLVMOrcJITTargetMachineBuilderDetectHost(&jtmb);
    if (err != NULL) {
        LLVMConsumeError(err);
        LLVMOrcDisposeLLJITBuilder(builder);
        return 0;
    }
    LLVMOrcLLJITBuilderSetJITTargetMachineBuilder(builder, jtmb);
    err = LLVMOrcCreateLLJIT(&g_lljit, builder);
    if (err != NULL) {
        LLVMConsumeError(err);
        g_lljit = NULL;
        return 0;
    }
    char *triple = LLVMGetDefaultTargetTriple();
    char *cpu = LLVMGetHostCPUName();
    char *features = LLVMGetHostCPUFeatures();
    LLVMTargetRef target = NULL;
    char *err_msg = NULL;
    if (LLVMGetTargetFromTriple(triple, &target, &err_msg) == 0 && target != NULL) {
        g_tm = LLVMCreateTargetMachine(
            target, triple, cpu, features,
            LLVMCodeGenLevelAggressive, LLVMRelocDefault, LLVMCodeModelDefault);
    }
    if (err_msg != NULL) LLVMDisposeMessage(err_msg);
    LLVMDisposeMessage(triple);
    LLVMDisposeMessage(cpu);
    LLVMDisposeMessage(features);
    return 1;
}

static void
cj_run_opt_passes(LLVMModuleRef mod)
{
    if (g_tm == NULL) return;
    LLVMPassBuilderOptionsRef pb_opts = LLVMCreatePassBuilderOptions();
    LLVMErrorRef pass_err = LLVMRunPasses(
        mod, "function(instcombine,loop-mssa(licm),gvn)", g_tm, pb_opts);
    if (pass_err != NULL) {
        LLVMConsumeError(pass_err);
    }
    LLVMDisposePassBuilderOptions(pb_opts);
}

/* Emits one vector or scalar op for float (f64/f32) or integer (i32/i64). */
static LLVMValueRef
cj_emit_op(LLVMModuleRef mod, LLVMBuilderRef b, uint8_t dtype_kind,
           uint8_t op, LLVMValueRef lv, LLVMValueRef rv)
{
    int is_int = (dtype_kind == CJ_DTYPE_I32 || dtype_kind == CJ_DTYPE_I64);
    if (is_int) {
        switch (op) {
            case CJ_OP_ADD: return LLVMBuildAdd(b, lv, rv, "iadd");
            case CJ_OP_SUBTRACT: return LLVMBuildSub(b, lv, rv, "isub");
            case CJ_OP_MULTIPLY: return LLVMBuildMul(b, lv, rv, "imul");
            case CJ_OP_NEGATIVE: return LLVMBuildNeg(b, lv, "ineg");
            case CJ_OP_SQUARE: return LLVMBuildMul(b, lv, lv, "isq");
            case CJ_OP_ABS: {
                LLVMValueRef z = LLVMConstNull(LLVMTypeOf(lv));
                LLVMValueRef neg = LLVMBuildNeg(b, lv, "aneg");
                LLVMValueRef lt = LLVMBuildICmp(b, LLVMIntSLT, lv, z, "alt");
                return LLVMBuildSelect(b, lt, neg, lv, "iabs");
            }
            case CJ_OP_MINIMUM: {
                LLVMValueRef cmp = LLVMBuildICmp(b, LLVMIntSLT, lv, rv, "ilt");
                return LLVMBuildSelect(b, cmp, lv, rv, "imin");
            }
            case CJ_OP_MAXIMUM: {
                LLVMValueRef cmp = LLVMBuildICmp(b, LLVMIntSGT, lv, rv, "igt");
                return LLVMBuildSelect(b, cmp, lv, rv, "imax");
            }
            default: return NULL;
        }
    }
    switch (op) {
        case CJ_OP_ADD: return LLVMBuildFAdd(b, lv, rv, "add");
        case CJ_OP_SUBTRACT: return LLVMBuildFSub(b, lv, rv, "sub");
        case CJ_OP_MULTIPLY: return LLVMBuildFMul(b, lv, rv, "mul");
        case CJ_OP_TRUE_DIVIDE: return LLVMBuildFDiv(b, lv, rv, "div");
        case CJ_OP_NEGATIVE: return LLVMBuildFNeg(b, lv, "neg");
        case CJ_OP_SQUARE: return LLVMBuildFMul(b, lv, lv, "sq");
        case CJ_OP_SQRT: {
            LLVMTypeRef ty = LLVMTypeOf(lv);
            unsigned id = LLVMLookupIntrinsicID("llvm.sqrt", 9);
            LLVMValueRef decl = LLVMGetIntrinsicDeclaration(mod, id, &ty, 1);
            LLVMTypeRef fn_ty = LLVMIntrinsicGetType(LLVMGetModuleContext(mod), id, &ty, 1);
            return LLVMBuildCall2(b, fn_ty, decl, &lv, 1, "sqrt");
        }
        case CJ_OP_ABS: {
            LLVMTypeRef ty = LLVMTypeOf(lv);
            unsigned id = LLVMLookupIntrinsicID("llvm.fabs", 9);
            LLVMValueRef decl = LLVMGetIntrinsicDeclaration(mod, id, &ty, 1);
            LLVMTypeRef fn_ty = LLVMIntrinsicGetType(LLVMGetModuleContext(mod), id, &ty, 1);
            return LLVMBuildCall2(b, fn_ty, decl, &lv, 1, "fabs");
        }
        case CJ_OP_MINIMUM: {
            LLVMValueRef cmp = LLVMBuildFCmp(b, LLVMRealOGT, lv, rv, "gt");
            return LLVMBuildSelect(b, cmp, rv, lv, "min");
        }
        case CJ_OP_MAXIMUM: {
            LLVMValueRef cmp = LLVMBuildFCmp(b, LLVMRealOLT, lv, rv, "lt");
            return LLVMBuildSelect(b, cmp, rv, lv, "max");
        }
        default: return NULL;
    }
}

static LLVMValueRef
cj_emit_load_vec(
    LLVMBuilderRef b, LLVMTypeRef elem_ty, LLVMTypeRef vec_ty,
    LLVMTypeRef i8_ty, LLVMTypeRef i32_ty,
    int vf, int elem_bytes, int is_scalar, int is_contig,
    LLVMValueRef scalar_splat, LLVMValueRef base_ptr, LLVMValueRef stride_val,
    LLVMValueRef idx_val)
{
    if (is_scalar) return scalar_splat;
    if (is_contig) {
        LLVMValueRef gep = LLVMBuildInBoundsGEP2(b, elem_ty, base_ptr, &idx_val, 1, "vp");
        LLVMValueRef ld = LLVMBuildLoad2(b, vec_ty, gep, "vld");
        LLVMSetAlignment(ld, (unsigned)elem_bytes);
        return ld;
    }
    LLVMValueRef vec = LLVMGetUndef(vec_ty);
    LLVMValueRef base_off = LLVMBuildMul(b, idx_val, stride_val, "boff");
    LLVMValueRef cur_ptr = LLVMBuildGEP2(b, i8_ty, base_ptr, &base_off, 1, "gp");
    for (int lane = 0; lane < vf; lane++) {
        if (lane > 0) cur_ptr = LLVMBuildGEP2(b, i8_ty, cur_ptr, &stride_val, 1, "gpn");
        LLVMValueRef val = LLVMBuildLoad2(b, elem_ty, cur_ptr, "gld");
        LLVMSetAlignment(val, (unsigned)elem_bytes);
        vec = LLVMBuildInsertElement(
            b, vec, val, LLVMConstInt(i32_ty, (unsigned long long)lane, 0), "vins");
    }
    return vec;
}

static void
cj_emit_store_vec(
    LLVMBuilderRef b, LLVMTypeRef elem_ty, LLVMTypeRef i8_ty, LLVMTypeRef i32_ty,
    int vf, int elem_bytes, int out_is_contig,
    LLVMValueRef out_ptr, LLVMValueRef out_stride_val,
    LLVMValueRef idx_val, LLVMValueRef vec_val)
{
    if (out_is_contig) {
        LLVMValueRef gep = LLVMBuildInBoundsGEP2(b, elem_ty, out_ptr, &idx_val, 1, "op");
        LLVMValueRef st = LLVMBuildStore(b, vec_val, gep);
        LLVMSetAlignment(st, (unsigned)elem_bytes);
        return;
    }
    LLVMValueRef base_off = LLVMBuildMul(b, idx_val, out_stride_val, "oboff");
    LLVMValueRef cur_ptr = LLVMBuildGEP2(b, i8_ty, out_ptr, &base_off, 1, "osp");
    for (int lane = 0; lane < vf; lane++) {
        if (lane > 0) cur_ptr = LLVMBuildGEP2(b, i8_ty, cur_ptr, &out_stride_val, 1, "ospn");
        LLVMValueRef elem = LLVMBuildExtractElement(
            b, vec_val, LLVMConstInt(i32_ty, (unsigned long long)lane, 0), "vext");
        LLVMValueRef st = LLVMBuildStore(b, elem, cur_ptr);
        LLVMSetAlignment(st, (unsigned)elem_bytes);
    }
}

static int
cj_emit_dag_vec(
    LLVMModuleRef mod, LLVMBuilderRef b, const CjTierBKernelKey *key,
    LLVMTypeRef elem_ty, LLVMTypeRef vec_ty, LLVMTypeRef i8_ty, LLVMTypeRef i32_ty,
    int vf, int elem_bytes,
    LLVMValueRef *row_ptrs, LLVMValueRef *stride_vals, LLVMValueRef *scalar_splats,
    LLVMValueRef out_ptr, LLVMValueRef out_stride_val, LLVMValueRef idx_val)
{
    LLVMValueRef slots[CJ_MAX_SLOTS];
    memset(slots, 0, sizeof(slots));
    for (uint8_t in = 0; in < key->input_count; in++) {
        int is_sc = (key->scalar_mask & (1u << in)) != 0;
        int is_cg = (key->contig_input_mask & (1u << in)) != 0;
        slots[in] = cj_emit_load_vec(
            b, elem_ty, vec_ty, i8_ty, i32_ty,
            vf, elem_bytes, is_sc, is_cg,
            scalar_splats[in], row_ptrs[in], stride_vals[in], idx_val);
    }
    for (uint8_t n = 0; n < key->node_count; n++) {
        LLVMValueRef res = cj_emit_op(
            mod, b, key->dtype_kind, key->nodes[n].op,
            slots[key->nodes[n].left], slots[key->nodes[n].right]);
        if (res == NULL) return 0;
        slots[key->nodes[n].output] = res;
    }
    cj_emit_store_vec(
        b, elem_ty, i8_ty, i32_ty,
        vf, elem_bytes, key->out_is_contig,
        out_ptr, out_stride_val, idx_val, slots[key->output_slot]);
    return 1;
}

/* Emits the 4x-vec -> 1x-vec -> scalar inner loop for one row.
 * Entry must already be positioned in the predecessor block of inner loop. */
static int
cj_emit_inner_loop(
    LLVMContextRef ctx, LLVMModuleRef mod, LLVMBuilderRef b, LLVMValueRef fn,
    const CjTierBKernelKey *key, LLVMTypeRef elem_ty, LLVMTypeRef vec_ty,
    LLVMTypeRef i64_ty, LLVMTypeRef i8_ty, LLVMTypeRef i32_ty,
    int vf, int elem_bytes,
    LLVMValueRef *row_ptrs, LLVMValueRef *stride_vals,
    LLVMValueRef *scalar_vals, LLVMValueRef *scalar_splats,
    LLVMValueRef out_ptr, LLVMValueRef out_stride_val, LLVMValueRef p_size,
    LLVMBasicBlockRef pred_bb, LLVMBasicBlockRef done_bb)
{
    LLVMBasicBlockRef bb_v4c = LLVMAppendBasicBlockInContext(ctx, fn, "v4.cond");
    LLVMBasicBlockRef bb_v4b = LLVMAppendBasicBlockInContext(ctx, fn, "v4.body");
    LLVMBasicBlockRef bb_v1c = LLVMAppendBasicBlockInContext(ctx, fn, "v1.cond");
    LLVMBasicBlockRef bb_v1b = LLVMAppendBasicBlockInContext(ctx, fn, "v1.body");
    LLVMBasicBlockRef bb_tc  = LLVMAppendBasicBlockInContext(ctx, fn, "t.cond");
    LLVMBasicBlockRef bb_tb  = LLVMAppendBasicBlockInContext(ctx, fn, "t.body");

    LLVMValueRef zero = LLVMConstInt(i64_ty, 0, 0);
    LLVMValueRef c_vf = LLVMConstInt(i64_ty, (unsigned long long)vf, 0);
    LLVMValueRef c_vf4 = LLVMConstInt(i64_ty, (unsigned long long)(vf * 4), 0);
    LLVMValueRef c_one = LLVMConstInt(i64_ty, 1, 0);
    LLVMBuildBr(b, bb_v4c);

    /* 4x-unrolled vector loop */
    LLVMPositionBuilderAtEnd(b, bb_v4c);
    LLVMValueRef k4 = LLVMBuildPhi(b, i64_ty, "k4");
    LLVMValueRef k4_end = LLVMBuildAdd(b, k4, c_vf4, "k4.end");
    LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntSLE, k4_end, p_size, "cmp4"), bb_v4b, bb_v1c);

    LLVMPositionBuilderAtEnd(b, bb_v4b);
    int ok = 1;
    for (int u = 0; u < 4 && ok; u++) {
        LLVMValueRef ku = (u == 0) ? k4
            : LLVMBuildAdd(b, k4, LLVMConstInt(i64_ty, (unsigned long long)(u * vf), 0), "ku");
        ok = cj_emit_dag_vec(
            mod, b, key, elem_ty, vec_ty, i8_ty, i32_ty,
            vf, elem_bytes, row_ptrs, stride_vals, scalar_splats,
            out_ptr, out_stride_val, ku);
    }
    LLVMBuildBr(b, bb_v4c);
    LLVMValueRef k4_in[2] = { zero, k4_end };
    LLVMBasicBlockRef k4_bb[2] = { pred_bb, bb_v4b };
    LLVMAddIncoming(k4, k4_in, k4_bb, 2);

    /* 1x vector loop */
    LLVMPositionBuilderAtEnd(b, bb_v1c);
    LLVMValueRef k1 = LLVMBuildPhi(b, i64_ty, "k1");
    LLVMValueRef k1_end = LLVMBuildAdd(b, k1, c_vf, "k1.end");
    LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntSLE, k1_end, p_size, "cmp1"), bb_v1b, bb_tc);

    LLVMPositionBuilderAtEnd(b, bb_v1b);
    if (ok) {
        ok = cj_emit_dag_vec(
            mod, b, key, elem_ty, vec_ty, i8_ty, i32_ty,
            vf, elem_bytes, row_ptrs, stride_vals, scalar_splats,
            out_ptr, out_stride_val, k1);
    }
    LLVMBuildBr(b, bb_v1c);
    LLVMValueRef k1_in[2] = { k4, k1_end };
    LLVMBasicBlockRef k1_bb[2] = { bb_v4c, bb_v1b };
    LLVMAddIncoming(k1, k1_in, k1_bb, 2);

    /* Scalar epilogue */
    LLVMPositionBuilderAtEnd(b, bb_tc);
    LLVMValueRef kt = LLVMBuildPhi(b, i64_ty, "kt");
    LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntSLT, kt, p_size, "cmpt"), bb_tb, done_bb);

    LLVMPositionBuilderAtEnd(b, bb_tb);
    if (ok) {
        LLVMValueRef sslots[CJ_MAX_SLOTS];
        memset(sslots, 0, sizeof(sslots));
        for (uint8_t in = 0; in < key->input_count; in++) {
            if (key->scalar_mask & (1u << in)) {
                sslots[in] = scalar_vals[in];
            }
            else if (key->contig_input_mask & (1u << in)) {
                LLVMValueRef gep = LLVMBuildInBoundsGEP2(b, elem_ty, row_ptrs[in], &kt, 1, "sp");
                sslots[in] = LLVMBuildLoad2(b, elem_ty, gep, "sld");
            }
            else {
                LLVMValueRef off = LLVMBuildMul(b, kt, stride_vals[in], "soff");
                LLVMValueRef gep = LLVMBuildGEP2(b, i8_ty, row_ptrs[in], &off, 1, "sgp");
                sslots[in] = LLVMBuildLoad2(b, elem_ty, gep, "sgld");
            }
        }
        for (uint8_t n = 0; n < key->node_count; n++) {
            LLVMValueRef res = cj_emit_op(
                mod, b, key->dtype_kind, key->nodes[n].op,
                sslots[key->nodes[n].left], sslots[key->nodes[n].right]);
            if (res == NULL) { ok = 0; break; }
            sslots[key->nodes[n].output] = res;
        }
        if (ok) {
            if (key->out_is_contig) {
                LLVMValueRef gep = LLVMBuildInBoundsGEP2(b, elem_ty, out_ptr, &kt, 1, "sop");
                LLVMBuildStore(b, sslots[key->output_slot], gep);
            }
            else {
                LLVMValueRef off = LLVMBuildMul(b, kt, out_stride_val, "sooff");
                LLVMValueRef gep = LLVMBuildGEP2(b, i8_ty, out_ptr, &off, 1, "sogp");
                LLVMBuildStore(b, sslots[key->output_slot], gep);
            }
        }
    }
    LLVMValueRef kt_next = LLVMBuildAdd(b, kt, c_one, "kt.next");
    LLVMBuildBr(b, bb_tc);
    LLVMValueRef kt_in[2] = { k1, kt_next };
    LLVMBasicBlockRef kt_bb[2] = { bb_v1c, bb_tb };
    LLVMAddIncoming(kt, kt_in, kt_bb, 2);
    return ok;
}

static void *
cj_compile_kernel(const CjTierBKernelKey *key)
{
    if (!cj_tierb_ensure_init()) return NULL;
    uint64_t t0 = cj_now_ns();

    LLVMContextRef ctx = LLVMContextCreate();
    LLVMOrcThreadSafeContextRef ts_ctx =
        LLVMOrcCreateNewThreadSafeContextFromLLVMContext(ctx);

    char mod_name[64], fn_name[64];
    uint64_t id = ++g_fn_counter;
    snprintf(mod_name, sizeof(mod_name), "cj_mod_%llu", (unsigned long long)id);
    snprintf(fn_name, sizeof(fn_name), "cj_fn_%llu", (unsigned long long)id);

    LLVMModuleRef mod = LLVMModuleCreateWithNameInContext(mod_name, ctx);
    LLVMTypeRef i8_ty = LLVMInt8TypeInContext(ctx);
    LLVMTypeRef i32_ty = LLVMInt32TypeInContext(ctx);
    LLVMTypeRef i64_ty = LLVMInt64TypeInContext(ctx);
    LLVMTypeRef ptr_ty = LLVMPointerTypeInContext(ctx, 0);
    LLVMTypeRef void_ty = LLVMVoidTypeInContext(ctx);

    LLVMTypeRef elem_ty;
    int elem_bytes;
    switch (key->dtype_kind) {
        case CJ_DTYPE_F32: elem_ty = LLVMFloatTypeInContext(ctx); elem_bytes = 4; break;
        case CJ_DTYPE_I32: elem_ty = i32_ty; elem_bytes = 4; break;
        case CJ_DTYPE_I64: elem_ty = i64_ty; elem_bytes = 8; break;
        default:           elem_ty = LLVMDoubleTypeInContext(ctx); elem_bytes = 8; break;
    }
#if defined(__aarch64__) || defined(_M_ARM64)
    int vf = (elem_bytes == 4) ? 4 : 2; /* 128-bit NEON */
#else
    int vf = (elem_bytes == 4) ? 8 : 4; /* 256-bit AVX2 */
#endif
    LLVMTypeRef vec_ty = LLVMVectorType(elem_ty, (unsigned)vf);
    LLVMTypeRef mask_ty = LLVMVectorType(i32_ty, (unsigned)vf);

    LLVMValueRef fn;
    unsigned readonly_kind = LLVMGetEnumAttributeKindForName("readonly", 8);
    unsigned noalias_kind = LLVMGetEnumAttributeKindForName("noalias", 7);

    if (!key->is_2d) {
        LLVMTypeRef ptys[5] = { ptr_ty, ptr_ty, ptr_ty, i64_ty, i64_ty };
        fn = LLVMAddFunction(mod, fn_name, LLVMFunctionType(void_ty, ptys, 5, 0));
        if (readonly_kind) {
            LLVMAddAttributeAtIndex(fn, 1, LLVMCreateEnumAttribute(ctx, readonly_kind, 0));
            LLVMAddAttributeAtIndex(fn, 2, LLVMCreateEnumAttribute(ctx, readonly_kind, 0));
        }
        if (noalias_kind) {
            LLVMAddAttributeAtIndex(fn, 3, LLVMCreateEnumAttribute(ctx, noalias_kind, 0));
        }
    }
    else {
        /* 2D: (inputs, inner_strides, outer_strides, out, out_in_st, out_out_st, outer_n, inner_n) */
        LLVMTypeRef ptys[8] = { ptr_ty, ptr_ty, ptr_ty, ptr_ty, i64_ty, i64_ty, i64_ty, i64_ty };
        fn = LLVMAddFunction(mod, fn_name, LLVMFunctionType(void_ty, ptys, 8, 0));
        if (readonly_kind) {
            LLVMAddAttributeAtIndex(fn, 1, LLVMCreateEnumAttribute(ctx, readonly_kind, 0));
            LLVMAddAttributeAtIndex(fn, 2, LLVMCreateEnumAttribute(ctx, readonly_kind, 0));
            LLVMAddAttributeAtIndex(fn, 3, LLVMCreateEnumAttribute(ctx, readonly_kind, 0));
        }
        if (noalias_kind) {
            LLVMAddAttributeAtIndex(fn, 4, LLVMCreateEnumAttribute(ctx, noalias_kind, 0));
        }
    }

    LLVMBasicBlockRef bb_entry = LLVMAppendBasicBlockInContext(ctx, fn, "entry");
    LLVMBuilderRef b = LLVMCreateBuilderInContext(ctx);
    LLVMPositionBuilderAtEnd(b, bb_entry);

    LLVMValueRef p_inputs = LLVMGetParam(fn, 0);
    LLVMValueRef p_in_strides = LLVMGetParam(fn, 1);
    LLVMValueRef base_ptrs[CJ_MAX_INPUTS] = {0};
    LLVMValueRef in_strides[CJ_MAX_INPUTS] = {0};
    LLVMValueRef out_strides[CJ_MAX_INPUTS] = {0};
    LLVMValueRef scalar_vals[CJ_MAX_INPUTS] = {0};
    LLVMValueRef scalar_splats[CJ_MAX_INPUTS] = {0};

    for (uint8_t in = 0; in < key->input_count; in++) {
        LLVMValueRef idx = LLVMConstInt(i64_ty, in, 0);
        LLVMValueRef ptr_slot = LLVMBuildInBoundsGEP2(b, ptr_ty, p_inputs, &idx, 1, "in.slot");
        base_ptrs[in] = LLVMBuildLoad2(b, ptr_ty, ptr_slot, "in.ptr");
        if (!key->is_2d && (key->scalar_mask & (1u << in))) {
            LLVMValueRef sv = LLVMBuildLoad2(b, elem_ty, base_ptrs[in], "sc.val");
            scalar_vals[in] = sv;
            LLVMValueRef ins = LLVMBuildInsertElement(
                b, LLVMGetUndef(vec_ty), sv, LLVMConstInt(i32_ty, 0, 0), "splat0");
            scalar_splats[in] = LLVMBuildShuffleVector(
                b, ins, LLVMGetUndef(vec_ty), LLVMConstNull(mask_ty), "splat");
        }
        else if (!(key->contig_input_mask & (1u << in))) {
            LLVMValueRef st_slot = LLVMBuildInBoundsGEP2(b, i64_ty, p_in_strides, &idx, 1, "st.slot");
            in_strides[in] = LLVMBuildLoad2(b, i64_ty, st_slot, "st.val");
        }
        if (key->is_2d) {
            LLVMValueRef p_out_strides = LLVMGetParam(fn, 2);
            LLVMValueRef ost_slot = LLVMBuildInBoundsGEP2(b, i64_ty, p_out_strides, &idx, 1, "ost.slot");
            out_strides[in] = LLVMBuildLoad2(b, i64_ty, ost_slot, "ost.val");
        }
    }

    int ok = 1;
    LLVMBasicBlockRef bb_exit = LLVMAppendBasicBlockInContext(ctx, fn, "exit");

    if (!key->is_2d) {
        ok = cj_emit_inner_loop(
            ctx, mod, b, fn, key, elem_ty, vec_ty, i64_ty, i8_ty, i32_ty,
            vf, elem_bytes, base_ptrs, in_strides, scalar_vals, scalar_splats,
            LLVMGetParam(fn, 2), LLVMGetParam(fn, 3), LLVMGetParam(fn, 4),
            bb_entry, bb_exit);
    }
    else {
        /* 2D outer loop: for (o = 0; o < outer_size; o++) */
        LLVMValueRef p_out = LLVMGetParam(fn, 3);
        LLVMValueRef p_out_in_st = LLVMGetParam(fn, 4);
        LLVMValueRef p_out_out_st = LLVMGetParam(fn, 5);
        LLVMValueRef p_outer_n = LLVMGetParam(fn, 6);
        LLVMValueRef p_inner_n = LLVMGetParam(fn, 7);

        LLVMBasicBlockRef bb_oc = LLVMAppendBasicBlockInContext(ctx, fn, "out.cond");
        LLVMBasicBlockRef bb_ob = LLVMAppendBasicBlockInContext(ctx, fn, "out.body");
        LLVMBasicBlockRef bb_ol = LLVMAppendBasicBlockInContext(ctx, fn, "out.latch");
        LLVMBuildBr(b, bb_oc);

        LLVMPositionBuilderAtEnd(b, bb_oc);
        LLVMValueRef o = LLVMBuildPhi(b, i64_ty, "o");
        LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntSLT, o, p_outer_n, "ocmp"), bb_ob, bb_exit);

        LLVMPositionBuilderAtEnd(b, bb_ob);
        LLVMValueRef row_ptrs[CJ_MAX_INPUTS] = {0};
        for (uint8_t in = 0; in < key->input_count; in++) {
            LLVMValueRef off = LLVMBuildMul(b, o, out_strides[in], "roff");
            row_ptrs[in] = LLVMBuildGEP2(b, i8_ty, base_ptrs[in], &off, 1, "rptr");
            if (key->scalar_mask & (1u << in)) {
                LLVMValueRef sv = LLVMBuildLoad2(b, elem_ty, row_ptrs[in], "rsc");
                scalar_vals[in] = sv;
                LLVMValueRef ins = LLVMBuildInsertElement(
                    b, LLVMGetUndef(vec_ty), sv, LLVMConstInt(i32_ty, 0, 0), "rs0");
                scalar_splats[in] = LLVMBuildShuffleVector(
                    b, ins, LLVMGetUndef(vec_ty), LLVMConstNull(mask_ty), "rspl");
            }
        }
        LLVMValueRef ooff = LLVMBuildMul(b, o, p_out_out_st, "ooff");
        LLVMValueRef out_row = LLVMBuildGEP2(b, i8_ty, p_out, &ooff, 1, "orow");

        ok = cj_emit_inner_loop(
            ctx, mod, b, fn, key, elem_ty, vec_ty, i64_ty, i8_ty, i32_ty,
            vf, elem_bytes, row_ptrs, in_strides, scalar_vals, scalar_splats,
            out_row, p_out_in_st, p_inner_n, bb_ob, bb_ol);

        LLVMPositionBuilderAtEnd(b, bb_ol);
        LLVMValueRef o_next = LLVMBuildAdd(b, o, LLVMConstInt(i64_ty, 1, 0), "o.next");
        LLVMBuildBr(b, bb_oc);
        LLVMValueRef o_in[2] = { LLVMConstInt(i64_ty, 0, 0), o_next };
        LLVMBasicBlockRef o_bb[2] = { bb_entry, bb_ol };
        LLVMAddIncoming(o, o_in, o_bb, 2);
    }

    LLVMPositionBuilderAtEnd(b, bb_exit);
    LLVMBuildRetVoid(b);
    LLVMDisposeBuilder(b);

    if (!ok) {
        LLVMDisposeModule(mod);
        LLVMOrcDisposeThreadSafeContext(ts_ctx);
        g_stats.compile_failures++;
        return NULL;
    }

    cj_run_opt_passes(mod);
    LLVMOrcThreadSafeModuleRef ts_mod = LLVMOrcCreateNewThreadSafeModule(mod, ts_ctx);
    LLVMOrcDisposeThreadSafeContext(ts_ctx);

    LLVMOrcJITDylibRef jd = LLVMOrcLLJITGetMainJITDylib(g_lljit);
    LLVMErrorRef err = LLVMOrcLLJITAddLLVMIRModule(g_lljit, jd, ts_mod);
    if (err != NULL) {
        LLVMConsumeError(err);
        g_stats.compile_failures++;
        return NULL;
    }
    LLVMOrcExecutorAddress addr = 0;
    err = LLVMOrcLLJITLookup(g_lljit, &addr, fn_name);
    if (err != NULL || addr == 0) {
        if (err != NULL) LLVMConsumeError(err);
        g_stats.compile_failures++;
        return NULL;
    }
    uint64_t t1 = cj_now_ns();
    g_stats.compiled_kernels++;
    if (t1 >= t0) g_stats.compile_time_ns += (t1 - t0);
    return (void *)(uintptr_t)addr;
}

static void *
cj_tierb_lookup_or_compile(const CjTierBKernelKey *key)
{
    if (key == NULL || key->node_count == 0 || key->node_count > CJ_MAX_NODES ||
        key->input_count == 0 || key->input_count > CJ_MAX_INPUTS) {
        return NULL;
    }
    uint64_t h = cj_hash_bytes(key, sizeof(*key));
    uint32_t mask = CJ_TIERB_CACHE_CAP - 1;
    uint32_t idx = (uint32_t)h & mask;
    for (uint32_t probe = 0; probe < CJ_TIERB_CACHE_CAP; probe++) {
        CjTierBCacheEntry *e = &g_cache[(idx + probe) & mask];
        if (!e->occupied) {
            void *fn = cj_compile_kernel(key);
            e->occupied = 1;
            e->hash = h;
            e->key = *key;
            e->fn = fn;
            return fn;
        }
        if (e->hash == h && memcmp(&e->key, key, sizeof(*key)) == 0) {
            g_stats.cache_hits++;
            return e->fn;
        }
    }
    return cj_compile_kernel(key);
}

CjTierBRowFn
cj_tierb_get_or_compile(const CjTierBKernelKey *key)
{
    return (CjTierBRowFn)cj_tierb_lookup_or_compile(key);
}

CjTierB2DFn
cj_tierb_get_or_compile_2d(const CjTierBKernelKey *key)
{
    return (CjTierB2DFn)cj_tierb_lookup_or_compile(key);
}

/* Opt 3: Compile counted-loop recurrence/update kernels via LLVM 21 ORC. */
static CjTierBLoopRecFn
cj_compile_loop_kernel(const CjTierBLoopKey *key)
{
    if (!cj_tierb_ensure_init()) return NULL;
    uint64_t t0 = cj_now_ns();
    LLVMContextRef ctx = LLVMContextCreate();
    LLVMOrcThreadSafeContextRef ts_ctx =
        LLVMOrcCreateNewThreadSafeContextFromLLVMContext(ctx);
    char mod_name[64], fn_name[64];
    uint64_t id = ++g_fn_counter;
    snprintf(mod_name, sizeof(mod_name), "cj_lmod_%llu", (unsigned long long)id);
    snprintf(fn_name, sizeof(fn_name), "cj_lfn_%llu", (unsigned long long)id);

    LLVMModuleRef mod = LLVMModuleCreateWithNameInContext(mod_name, ctx);
    LLVMTypeRef i8_ty = LLVMInt8TypeInContext(ctx);
    LLVMTypeRef i64_ty = LLVMInt64TypeInContext(ctx);
    LLVMTypeRef ptr_ty = LLVMPointerTypeInContext(ctx, 0);
    LLVMTypeRef void_ty = LLVMVoidTypeInContext(ctx);
    LLVMTypeRef f64_ty = LLVMDoubleTypeInContext(ctx);
    LLVMTypeRef elem_ty = (key->dtype_kind == CJ_DTYPE_F32) ?
        LLVMFloatTypeInContext(ctx) : f64_ty;

    /* void fn(void *base, const void *src, i64 step_off, i64 src_step_off, i64 len, double c) */
    LLVMTypeRef ptys[6] = { ptr_ty, ptr_ty, i64_ty, i64_ty, i64_ty, f64_ty };
    LLVMValueRef fn = LLVMAddFunction(mod, fn_name, LLVMFunctionType(void_ty, ptys, 6, 0));
    LLVMBasicBlockRef bb_entry = LLVMAppendBasicBlockInContext(ctx, fn, "entry");
    LLVMBasicBlockRef bb_cond  = LLVMAppendBasicBlockInContext(ctx, fn, "cond");
    LLVMBasicBlockRef bb_body  = LLVMAppendBasicBlockInContext(ctx, fn, "body");
    LLVMBasicBlockRef bb_exit  = LLVMAppendBasicBlockInContext(ctx, fn, "exit");

    LLVMBuilderRef b = LLVMCreateBuilderInContext(ctx);
    LLVMPositionBuilderAtEnd(b, bb_entry);
    LLVMValueRef p_base = LLVMGetParam(fn, 0);
    LLVMValueRef p_src = LLVMGetParam(fn, 1);
    LLVMValueRef p_step = LLVMGetParam(fn, 2);
    LLVMValueRef p_src_step = LLVMGetParam(fn, 3);
    LLVMValueRef p_len = LLVMGetParam(fn, 4);
    LLVMValueRef p_c = LLVMGetParam(fn, 5);
    LLVMValueRef c_val = (key->dtype_kind == CJ_DTYPE_F32) ?
        LLVMBuildFPTrunc(b, p_c, elem_ty, "cf") : p_c;

    LLVMValueRef init_prev = NULL;
    if (key->kind == 0 && key->unit_contig_prev) {
        LLVMValueRef neg1 = LLVMConstInt(i64_ty, (unsigned long long)-1, 1);
        LLVMValueRef p_prev = LLVMBuildGEP2(b, elem_ty, p_base, &neg1, 1, "p.prev");
        init_prev = LLVMBuildLoad2(b, elem_ty, p_prev, "prev0");
    }
    LLVMBuildBr(b, bb_cond);

    LLVMPositionBuilderAtEnd(b, bb_cond);
    LLVMValueRef k = LLVMBuildPhi(b, i64_ty, "k");
    LLVMValueRef prev_phi = (init_prev != NULL) ? LLVMBuildPhi(b, elem_ty, "prev") : NULL;
    LLVMBuildCondBr(b, LLVMBuildICmp(b, LLVMIntSLT, k, p_len, "cmp"), bb_body, bb_exit);

    LLVMPositionBuilderAtEnd(b, bb_body);
    LLVMValueRef next_prev = NULL;
    if (key->kind == 0 && key->unit_contig_prev) {
        LLVMValueRef dp = LLVMBuildInBoundsGEP2(b, elem_ty, p_base, &k, 1, "dp");
        LLVMValueRef dv = LLVMBuildLoad2(b, elem_ty, dp, "dv");
        LLVMValueRef sum = LLVMBuildFAdd(b, dv, prev_phi, "sum");
        next_prev = LLVMBuildFDiv(b, sum, c_val, "res");
        LLVMBuildStore(b, next_prev, dp);
    }
    else {
        LLVMValueRef doff = LLVMBuildMul(b, k, p_step, "doff");
        LLVMValueRef dp = LLVMBuildGEP2(b, i8_ty, p_base, &doff, 1, "dp");
        LLVMValueRef dv = LLVMBuildLoad2(b, elem_ty, dp, "dv");
        LLVMValueRef res = NULL;
        if (key->kind == 0) {
            LLVMValueRef soff = LLVMBuildMul(b, k, p_src_step, "soff");
            LLVMValueRef sp = LLVMBuildGEP2(b, i8_ty, p_src, &soff, 1, "sp");
            LLVMValueRef sv = LLVMBuildLoad2(b, elem_ty, sp, "sv");
            res = LLVMBuildFDiv(b, LLVMBuildFAdd(b, dv, sv, "sum"), c_val, "res");
        }
        else if (key->kind == 1) {
            res = cj_emit_op(mod, b, key->dtype_kind, key->op, dv, c_val);
        }
        else {
            LLVMValueRef soff = LLVMBuildMul(b, k, p_src_step, "soff");
            LLVMValueRef sp = LLVMBuildGEP2(b, i8_ty, p_src, &soff, 1, "sp");
            LLVMValueRef sv = LLVMBuildLoad2(b, elem_ty, sp, "sv");
            res = cj_emit_op(mod, b, key->dtype_kind, key->op, dv, sv);
        }
        if (res != NULL) LLVMBuildStore(b, res, dp);
    }
    LLVMValueRef k_next = LLVMBuildAdd(b, k, LLVMConstInt(i64_ty, 1, 0), "k.next");
    LLVMBuildBr(b, bb_cond);
    LLVMValueRef k_in[2] = { LLVMConstInt(i64_ty, 0, 0), k_next };
    LLVMBasicBlockRef k_bb[2] = { bb_entry, bb_body };
    LLVMAddIncoming(k, k_in, k_bb, 2);
    if (prev_phi != NULL) {
        LLVMValueRef p_in[2] = { init_prev, next_prev };
        LLVMAddIncoming(prev_phi, p_in, k_bb, 2);
    }

    LLVMPositionBuilderAtEnd(b, bb_exit);
    LLVMBuildRetVoid(b);
    LLVMDisposeBuilder(b);

    cj_run_opt_passes(mod);
    LLVMOrcThreadSafeModuleRef ts_mod = LLVMOrcCreateNewThreadSafeModule(mod, ts_ctx);
    LLVMOrcDisposeThreadSafeContext(ts_ctx);
    LLVMOrcJITDylibRef jd = LLVMOrcLLJITGetMainJITDylib(g_lljit);
    LLVMErrorRef err = LLVMOrcLLJITAddLLVMIRModule(g_lljit, jd, ts_mod);
    if (err != NULL) { LLVMConsumeError(err); g_stats.compile_failures++; return NULL; }
    LLVMOrcExecutorAddress addr = 0;
    err = LLVMOrcLLJITLookup(g_lljit, &addr, fn_name);
    if (err != NULL || addr == 0) {
        if (err != NULL) LLVMConsumeError(err);
        g_stats.compile_failures++;
        return NULL;
    }
    uint64_t t1 = cj_now_ns();
    g_stats.compiled_kernels++;
    if (t1 >= t0) g_stats.compile_time_ns += (t1 - t0);
    return (CjTierBLoopRecFn)(uintptr_t)addr;
}

CjTierBLoopRecFn
cj_tierb_get_or_compile_loop(const CjTierBLoopKey *key)
{
    if (key == NULL) return NULL;
    uint64_t h = cj_hash_bytes(key, sizeof(*key));
    uint32_t mask = CJ_TIERB_LOOP_CACHE_CAP - 1;
    uint32_t idx = (uint32_t)h & mask;
    for (uint32_t probe = 0; probe < CJ_TIERB_LOOP_CACHE_CAP; probe++) {
        CjTierBLoopCacheEntry *e = &g_loop_cache[(idx + probe) & mask];
        if (!e->occupied) {
            CjTierBLoopRecFn fn = cj_compile_loop_kernel(key);
            e->occupied = 1;
            e->hash = h;
            e->key = *key;
            e->fn = fn;
            return fn;
        }
        if (e->hash == h && memcmp(&e->key, key, sizeof(*key)) == 0) {
            g_stats.cache_hits++;
            return e->fn;
        }
    }
    return cj_compile_loop_kernel(key);
}

void
cj_tierb_get_stats(CjTierBStats *out)
{
    if (out != NULL) {
        *out = g_stats;
    }
}
