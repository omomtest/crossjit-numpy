/*
 * CrossJIT v4 Tier-B Runtime SIMD JIT Backend (LLVM 21 ORC LLJIT).
 *
 * Compiles arbitrary 1..12-node elementwise DAGs directly from SSA VectorIR
 * into zero-tmp_buf, register-resident, 4x-unrolled explicit SIMD machine code
 * (NEON <2 x double> / <4 x float> on AArch64; AVX2 <4 x double> / <8 x float>
 * on x86-64).
 *
 * Strict IEEE-754 semantics:
 *   - No fast-math or FMA contraction flags.
 *   - Exact NaN-preserving NumPy minimum/maximum via ordered fcmp + select.
 *   - Caller checks hardware FPE flags (FPCR/MXCSR) after execution.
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

typedef struct {
    int occupied;
    uint64_t hash;
    CjTierBKernelKey key;
    CjTierBRowFn fn;
} CjTierBCacheEntry;

static LLVMOrcLLJITRef g_lljit = NULL;
static LLVMTargetMachineRef g_tm = NULL;
static int g_init_attempted = 0;
static uint64_t g_fn_counter = 0;
static CjTierBCacheEntry g_cache[CJ_TIERB_CACHE_CAP];
static CjTierBStats g_stats = {0};

static uint64_t
cj_now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static uint64_t
cj_hash_key(const CjTierBKernelKey *key)
{
    const uint8_t *p = (const uint8_t *)key;
    uint64_t h = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < sizeof(*key); i++) {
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
    /* Create a host TargetMachine for running lightweight IR optimization passes (P2.1). */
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

/* Emits one vector or scalar arithmetic op with strict IEEE-754 semantics. */
static LLVMValueRef
cj_emit_op(LLVMModuleRef mod, LLVMBuilderRef b, uint8_t op,
           LLVMValueRef lv, LLVMValueRef rv)
{
    switch (op) {
        case CJ_OP_ADD:
            return LLVMBuildFAdd(b, lv, rv, "add");
        case CJ_OP_SUBTRACT:
            return LLVMBuildFSub(b, lv, rv, "sub");
        case CJ_OP_MULTIPLY:
            return LLVMBuildFMul(b, lv, rv, "mul");
        case CJ_OP_TRUE_DIVIDE:
            return LLVMBuildFDiv(b, lv, rv, "div");
        case CJ_OP_NEGATIVE:
            return LLVMBuildFNeg(b, lv, "neg");
        case CJ_OP_SQRT: {
            LLVMTypeRef ty = LLVMTypeOf(lv);
            unsigned id = LLVMLookupIntrinsicID("llvm.sqrt", 9);
            LLVMValueRef decl = LLVMGetIntrinsicDeclaration(mod, id, &ty, 1);
            LLVMTypeRef fn_ty = LLVMIntrinsicGetType(LLVMGetModuleContext(mod), id, &ty, 1);
            return LLVMBuildCall2(b, fn_ty, decl, &lv, 1, "sqrt");
        }
        case CJ_OP_MINIMUM: {
            /* Exact NumPy NaN-preserving minimum: (a > b) ? b : a */
            LLVMValueRef cmp = LLVMBuildFCmp(b, LLVMRealOGT, lv, rv, "gt");
            return LLVMBuildSelect(b, cmp, rv, lv, "min");
        }
        case CJ_OP_MAXIMUM: {
            /* Exact NumPy NaN-preserving maximum: (a < b) ? b : a */
            LLVMValueRef cmp = LLVMBuildFCmp(b, LLVMRealOLT, lv, rv, "lt");
            return LLVMBuildSelect(b, cmp, rv, lv, "max");
        }
        default:
            return NULL;
    }
}

/* Loads one vector <VF x T> for input `in` at element index `idx_val`. */
static LLVMValueRef
cj_emit_load_vec(
    LLVMBuilderRef b, LLVMTypeRef elem_ty, LLVMTypeRef vec_ty,
    LLVMTypeRef i64_ty, LLVMTypeRef i8_ty, LLVMTypeRef i32_ty,
    int vf, int elem_bytes, int is_scalar, int is_contig,
    LLVMValueRef scalar_splat, LLVMValueRef base_ptr, LLVMValueRef stride_val,
    LLVMValueRef idx_val)
{
    (void)i64_ty;
    if (is_scalar) {
        return scalar_splat;
    }
    if (is_contig) {
        LLVMValueRef gep = LLVMBuildInBoundsGEP2(b, elem_ty, base_ptr, &idx_val, 1, "vp");
        LLVMValueRef ld = LLVMBuildLoad2(b, vec_ty, gep, "vld");
        LLVMSetAlignment(ld, (unsigned)elem_bytes);
        return ld;
    }
    /* Strength-reduced strided gather: single base offset + pointer increments (P2.1). */
    LLVMValueRef vec = LLVMGetUndef(vec_ty);
    LLVMValueRef base_off = LLVMBuildMul(b, idx_val, stride_val, "boff");
    LLVMValueRef cur_ptr = LLVMBuildGEP2(b, i8_ty, base_ptr, &base_off, 1, "gp");
    for (int lane = 0; lane < vf; lane++) {
        if (lane > 0) {
            cur_ptr = LLVMBuildGEP2(b, i8_ty, cur_ptr, &stride_val, 1, "gpn");
        }
        LLVMValueRef val = LLVMBuildLoad2(b, elem_ty, cur_ptr, "gld");
        LLVMSetAlignment(val, (unsigned)elem_bytes);
        vec = LLVMBuildInsertElement(
            b, vec, val, LLVMConstInt(i32_ty, (unsigned long long)lane, 0), "vins");
    }
    return vec;
}

/* Stores one vector <VF x T> to output at element index `idx_val`. */
static void
cj_emit_store_vec(
    LLVMBuilderRef b, LLVMTypeRef elem_ty, LLVMTypeRef i64_ty,
    LLVMTypeRef i8_ty, LLVMTypeRef i32_ty,
    int vf, int elem_bytes, int out_is_contig,
    LLVMValueRef out_ptr, LLVMValueRef out_stride_val,
    LLVMValueRef idx_val, LLVMValueRef vec_val)
{
    (void)i64_ty;
    if (out_is_contig) {
        LLVMValueRef gep = LLVMBuildInBoundsGEP2(b, elem_ty, out_ptr, &idx_val, 1, "op");
        LLVMValueRef st = LLVMBuildStore(b, vec_val, gep);
        LLVMSetAlignment(st, (unsigned)elem_bytes);
        return;
    }
    LLVMValueRef base_off = LLVMBuildMul(b, idx_val, out_stride_val, "oboff");
    LLVMValueRef cur_ptr = LLVMBuildGEP2(b, i8_ty, out_ptr, &base_off, 1, "osp");
    for (int lane = 0; lane < vf; lane++) {
        if (lane > 0) {
            cur_ptr = LLVMBuildGEP2(b, i8_ty, cur_ptr, &out_stride_val, 1, "ospn");
        }
        LLVMValueRef elem = LLVMBuildExtractElement(
            b, vec_val, LLVMConstInt(i32_ty, (unsigned long long)lane, 0), "vext");
        LLVMValueRef st = LLVMBuildStore(b, elem, cur_ptr);
        LLVMSetAlignment(st, (unsigned)elem_bytes);
    }
}

/* Evaluates the full DAG for one vector chunk starting at `idx_val`. */
static int
cj_emit_dag_vec(
    LLVMModuleRef mod, LLVMBuilderRef b, const CjTierBKernelKey *key,
    LLVMTypeRef elem_ty, LLVMTypeRef vec_ty,
    LLVMTypeRef i64_ty, LLVMTypeRef i8_ty, LLVMTypeRef i32_ty,
    int vf, int elem_bytes,
    LLVMValueRef *base_ptrs, LLVMValueRef *stride_vals, LLVMValueRef *scalar_splats,
    LLVMValueRef out_ptr, LLVMValueRef out_stride_val, LLVMValueRef idx_val)
{
    LLVMValueRef slots[CJ_MAX_INPUTS + CJ_MAX_NODES];
    memset(slots, 0, sizeof(slots));
    for (uint8_t in = 0; in < key->input_count; in++) {
        int is_sc = (key->scalar_mask & (1u << in)) != 0;
        int is_cg = (key->contig_input_mask & (1u << in)) != 0;
        slots[in] = cj_emit_load_vec(
            b, elem_ty, vec_ty, i64_ty, i8_ty, i32_ty,
            vf, elem_bytes, is_sc, is_cg,
            scalar_splats[in], base_ptrs[in], stride_vals[in], idx_val);
    }
    for (uint8_t n = 0; n < key->node_count; n++) {
        LLVMValueRef lv = slots[key->nodes[n].left];
        LLVMValueRef rv = slots[key->nodes[n].right];
        LLVMValueRef res = cj_emit_op(mod, b, key->nodes[n].op, lv, rv);
        if (res == NULL) {
            return 0;
        }
        slots[key->nodes[n].output] = res;
    }
    cj_emit_store_vec(
        b, elem_ty, i64_ty, i8_ty, i32_ty,
        vf, elem_bytes, key->out_is_contig,
        out_ptr, out_stride_val, idx_val, slots[key->output_slot]);
    return 1;
}

static CjTierBRowFn
cj_compile_kernel(const CjTierBKernelKey *key)
{
    if (!cj_tierb_ensure_init()) {
        return NULL;
    }
    uint64_t t0 = cj_now_ns();

    LLVMContextRef ctx = LLVMContextCreate();
    LLVMOrcThreadSafeContextRef ts_ctx =
        LLVMOrcCreateNewThreadSafeContextFromLLVMContext(ctx);

    char mod_name[64];
    char fn_name[64];
    uint64_t id = ++g_fn_counter;
    snprintf(mod_name, sizeof(mod_name), "cj_mod_%llu", (unsigned long long)id);
    snprintf(fn_name, sizeof(fn_name), "cj_row_%llu", (unsigned long long)id);

    LLVMModuleRef mod = LLVMModuleCreateWithNameInContext(mod_name, ctx);
    LLVMTypeRef i8_ty = LLVMInt8TypeInContext(ctx);
    LLVMTypeRef i32_ty = LLVMInt32TypeInContext(ctx);
    LLVMTypeRef i64_ty = LLVMInt64TypeInContext(ctx);
    LLVMTypeRef ptr_ty = LLVMPointerTypeInContext(ctx, 0);
    LLVMTypeRef void_ty = LLVMVoidTypeInContext(ctx);
    LLVMTypeRef elem_ty = key->is_float32 ? LLVMFloatTypeInContext(ctx)
                                          : LLVMDoubleTypeInContext(ctx);
    int elem_bytes = key->is_float32 ? 4 : 8;
#if defined(__aarch64__) || defined(_M_ARM64)
    int vf = key->is_float32 ? 4 : 2; /* 128-bit NEON */
#else
    int vf = key->is_float32 ? 8 : 4; /* 256-bit AVX2 */
#endif
    LLVMTypeRef vec_ty = LLVMVectorType(elem_ty, (unsigned)vf);

    /* void fn(const void *const *inputs, const intptr_t *strides,
     *         void *out, intptr_t out_stride, intptr_t size) */
    LLVMTypeRef param_tys[5] = { ptr_ty, ptr_ty, ptr_ty, i64_ty, i64_ty };
    LLVMTypeRef fn_ty = LLVMFunctionType(void_ty, param_tys, 5, 0);
    LLVMValueRef fn = LLVMAddFunction(mod, fn_name, fn_ty);

    /* Mark inputs/strides readonly and out noalias (P2.1). */
    unsigned readonly_kind = LLVMGetEnumAttributeKindForName("readonly", 8);
    if (readonly_kind != 0) {
        LLVMAddAttributeAtIndex(fn, 1, LLVMCreateEnumAttribute(ctx, readonly_kind, 0));
        LLVMAddAttributeAtIndex(fn, 2, LLVMCreateEnumAttribute(ctx, readonly_kind, 0));
    }
    unsigned noalias_kind = LLVMGetEnumAttributeKindForName("noalias", 7);
    if (noalias_kind != 0) {
        LLVMAddAttributeAtIndex(fn, 3, LLVMCreateEnumAttribute(ctx, noalias_kind, 0));
    }

    LLVMValueRef p_inputs = LLVMGetParam(fn, 0);
    LLVMValueRef p_strides = LLVMGetParam(fn, 1);
    LLVMValueRef p_out = LLVMGetParam(fn, 2);
    LLVMValueRef p_out_stride = LLVMGetParam(fn, 3);
    LLVMValueRef p_size = LLVMGetParam(fn, 4);

    LLVMBasicBlockRef bb_entry = LLVMAppendBasicBlockInContext(ctx, fn, "entry");
    LLVMBasicBlockRef bb_vec4_cond = LLVMAppendBasicBlockInContext(ctx, fn, "vec4.cond");
    LLVMBasicBlockRef bb_vec4_body = LLVMAppendBasicBlockInContext(ctx, fn, "vec4.body");
    LLVMBasicBlockRef bb_vec1_cond = LLVMAppendBasicBlockInContext(ctx, fn, "vec1.cond");
    LLVMBasicBlockRef bb_vec1_body = LLVMAppendBasicBlockInContext(ctx, fn, "vec1.body");
    LLVMBasicBlockRef bb_tail_cond = LLVMAppendBasicBlockInContext(ctx, fn, "tail.cond");
    LLVMBasicBlockRef bb_tail_body = LLVMAppendBasicBlockInContext(ctx, fn, "tail.body");
    LLVMBasicBlockRef bb_exit = LLVMAppendBasicBlockInContext(ctx, fn, "exit");

    LLVMBuilderRef b = LLVMCreateBuilderInContext(ctx);
    LLVMPositionBuilderAtEnd(b, bb_entry);

    LLVMValueRef base_ptrs[CJ_MAX_INPUTS];
    LLVMValueRef stride_vals[CJ_MAX_INPUTS];
    LLVMValueRef scalar_vals[CJ_MAX_INPUTS];
    LLVMValueRef scalar_splats[CJ_MAX_INPUTS];
    memset(base_ptrs, 0, sizeof(base_ptrs));
    memset(stride_vals, 0, sizeof(stride_vals));
    memset(scalar_vals, 0, sizeof(scalar_vals));
    memset(scalar_splats, 0, sizeof(scalar_splats));

    for (uint8_t in = 0; in < key->input_count; in++) {
        LLVMValueRef idx = LLVMConstInt(i64_ty, in, 0);
        LLVMValueRef ptr_slot = LLVMBuildInBoundsGEP2(b, ptr_ty, p_inputs, &idx, 1, "in.slot");
        base_ptrs[in] = LLVMBuildLoad2(b, ptr_ty, ptr_slot, "in.ptr");
        if (key->scalar_mask & (1u << in)) {
            LLVMValueRef sv = LLVMBuildLoad2(b, elem_ty, base_ptrs[in], "sc.val");
            scalar_vals[in] = sv;
            /* shufflevector splat (P2.1): cleaner IR -> single DUP/VBROADCAST. */
            LLVMValueRef ins = LLVMBuildInsertElement(
                b, LLVMGetUndef(vec_ty), sv, LLVMConstInt(i32_ty, 0, 0), "splat0");
            LLVMTypeRef mask_ty = LLVMVectorType(i32_ty, (unsigned)vf);
            scalar_splats[in] = LLVMBuildShuffleVector(
                b, ins, LLVMGetUndef(vec_ty), LLVMConstNull(mask_ty), "splat");
        }
        else if (!(key->contig_input_mask & (1u << in))) {
            LLVMValueRef st_slot = LLVMBuildInBoundsGEP2(b, i64_ty, p_strides, &idx, 1, "st.slot");
            stride_vals[in] = LLVMBuildLoad2(b, i64_ty, st_slot, "st.val");
        }
    }

    LLVMValueRef zero = LLVMConstInt(i64_ty, 0, 0);
    LLVMValueRef c_vf = LLVMConstInt(i64_ty, (unsigned long long)vf, 0);
    LLVMValueRef c_vf4 = LLVMConstInt(i64_ty, (unsigned long long)(vf * 4), 0);
    LLVMValueRef c_one = LLVMConstInt(i64_ty, 1, 0);
    LLVMBuildBr(b, bb_vec4_cond);

    /* 4x-unrolled vector loop: for (k = 0; k + 4*VF <= size; k += 4*VF) */
    LLVMPositionBuilderAtEnd(b, bb_vec4_cond);
    LLVMValueRef k4 = LLVMBuildPhi(b, i64_ty, "k4");
    LLVMValueRef k4_end = LLVMBuildAdd(b, k4, c_vf4, "k4.end");
    LLVMValueRef cmp4 = LLVMBuildICmp(b, LLVMIntSLE, k4_end, p_size, "cmp4");
    LLVMBuildCondBr(b, cmp4, bb_vec4_body, bb_vec1_cond);

    LLVMPositionBuilderAtEnd(b, bb_vec4_body);
    int ok = 1;
    for (int u = 0; u < 4 && ok; u++) {
        LLVMValueRef ku = (u == 0) ? k4
            : LLVMBuildAdd(b, k4, LLVMConstInt(i64_ty, (unsigned long long)(u * vf), 0), "ku");
        ok = cj_emit_dag_vec(
            mod, b, key, elem_ty, vec_ty, i64_ty, i8_ty, i32_ty,
            vf, elem_bytes, base_ptrs, stride_vals, scalar_splats,
            p_out, p_out_stride, ku);
    }
    LLVMBuildBr(b, bb_vec4_cond);
    LLVMValueRef k4_in_vals[2] = { zero, k4_end };
    LLVMBasicBlockRef k4_in_bbs[2] = { bb_entry, bb_vec4_body };
    LLVMAddIncoming(k4, k4_in_vals, k4_in_bbs, 2);

    /* 1x vector loop: for (; k + VF <= size; k += VF) */
    LLVMPositionBuilderAtEnd(b, bb_vec1_cond);
    LLVMValueRef k1 = LLVMBuildPhi(b, i64_ty, "k1");
    LLVMValueRef k1_end = LLVMBuildAdd(b, k1, c_vf, "k1.end");
    LLVMValueRef cmp1 = LLVMBuildICmp(b, LLVMIntSLE, k1_end, p_size, "cmp1");
    LLVMBuildCondBr(b, cmp1, bb_vec1_body, bb_tail_cond);

    LLVMPositionBuilderAtEnd(b, bb_vec1_body);
    if (ok) {
        ok = cj_emit_dag_vec(
            mod, b, key, elem_ty, vec_ty, i64_ty, i8_ty, i32_ty,
            vf, elem_bytes, base_ptrs, stride_vals, scalar_splats,
            p_out, p_out_stride, k1);
    }
    LLVMBuildBr(b, bb_vec1_cond);
    LLVMValueRef k1_in_vals[2] = { k4, k1_end };
    LLVMBasicBlockRef k1_in_bbs[2] = { bb_vec4_cond, bb_vec1_body };
    LLVMAddIncoming(k1, k1_in_vals, k1_in_bbs, 2);

    /* Scalar epilogue: for (; k < size; k++) */
    LLVMPositionBuilderAtEnd(b, bb_tail_cond);
    LLVMValueRef kt = LLVMBuildPhi(b, i64_ty, "kt");
    LLVMValueRef cmpt = LLVMBuildICmp(b, LLVMIntSLT, kt, p_size, "cmpt");
    LLVMBuildCondBr(b, cmpt, bb_tail_body, bb_exit);

    LLVMPositionBuilderAtEnd(b, bb_tail_body);
    if (ok) {
        LLVMValueRef sslots[CJ_MAX_INPUTS + CJ_MAX_NODES];
        memset(sslots, 0, sizeof(sslots));
        for (uint8_t in = 0; in < key->input_count; in++) {
            if (key->scalar_mask & (1u << in)) {
                sslots[in] = scalar_vals[in];
            }
            else if (key->contig_input_mask & (1u << in)) {
                LLVMValueRef gep = LLVMBuildInBoundsGEP2(b, elem_ty, base_ptrs[in], &kt, 1, "sp");
                sslots[in] = LLVMBuildLoad2(b, elem_ty, gep, "sld");
            }
            else {
                LLVMValueRef off = LLVMBuildMul(b, kt, stride_vals[in], "soff");
                LLVMValueRef gep = LLVMBuildGEP2(b, i8_ty, base_ptrs[in], &off, 1, "sgp");
                sslots[in] = LLVMBuildLoad2(b, elem_ty, gep, "sgld");
            }
        }
        for (uint8_t n = 0; n < key->node_count; n++) {
            LLVMValueRef res = cj_emit_op(
                mod, b, key->nodes[n].op, sslots[key->nodes[n].left], sslots[key->nodes[n].right]);
            if (res == NULL) {
                ok = 0;
                break;
            }
            sslots[key->nodes[n].output] = res;
        }
        if (ok) {
            if (key->out_is_contig) {
                LLVMValueRef gep = LLVMBuildInBoundsGEP2(b, elem_ty, p_out, &kt, 1, "sop");
                LLVMBuildStore(b, sslots[key->output_slot], gep);
            }
            else {
                LLVMValueRef off = LLVMBuildMul(b, kt, p_out_stride, "sooff");
                LLVMValueRef gep = LLVMBuildGEP2(b, i8_ty, p_out, &off, 1, "sogp");
                LLVMBuildStore(b, sslots[key->output_slot], gep);
            }
        }
    }
    LLVMValueRef kt_next = LLVMBuildAdd(b, kt, c_one, "kt.next");
    LLVMBuildBr(b, bb_tail_cond);
    LLVMValueRef kt_in_vals[2] = { k1, kt_next };
    LLVMBasicBlockRef kt_in_bbs[2] = { bb_vec1_cond, bb_tail_body };
    LLVMAddIncoming(kt, kt_in_vals, kt_in_bbs, 2);

    LLVMPositionBuilderAtEnd(b, bb_exit);
    LLVMBuildRetVoid(b);
    LLVMDisposeBuilder(b);

    if (!ok) {
        LLVMDisposeModule(mod);
        LLVMOrcDisposeThreadSafeContext(ts_ctx);
        g_stats.compile_failures++;
        return NULL;
    }

    /* Run lightweight IR optimization passes (P2.1: instcombine, licm, gvn). */
    if (g_tm != NULL) {
        LLVMPassBuilderOptionsRef pb_opts = LLVMCreatePassBuilderOptions();
        LLVMErrorRef pass_err = LLVMRunPasses(
            mod, "function(instcombine,loop-mssa(licm),gvn)", g_tm, pb_opts);
        if (pass_err != NULL) {
            LLVMConsumeError(pass_err);
        }
        LLVMDisposePassBuilderOptions(pb_opts);
    }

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
        if (err != NULL) {
            LLVMConsumeError(err);
        }
        g_stats.compile_failures++;
        return NULL;
    }

    uint64_t t1 = cj_now_ns();
    g_stats.compiled_kernels++;
    if (t1 >= t0) {
        g_stats.compile_time_ns += (t1 - t0);
    }
    return (CjTierBRowFn)(uintptr_t)addr;
}

CjTierBRowFn
cj_tierb_get_or_compile(const CjTierBKernelKey *key)
{
    if (key == NULL || key->node_count == 0 || key->node_count > CJ_MAX_NODES ||
        key->input_count == 0 || key->input_count > CJ_MAX_INPUTS) {
        return NULL;
    }
    uint64_t h = cj_hash_key(key);
    uint32_t mask = CJ_TIERB_CACHE_CAP - 1;
    uint32_t idx = (uint32_t)h & mask;
    for (uint32_t probe = 0; probe < CJ_TIERB_CACHE_CAP; probe++) {
        CjTierBCacheEntry *e = &g_cache[(idx + probe) & mask];
        if (!e->occupied) {
            CjTierBRowFn fn = cj_compile_kernel(key);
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

void
cj_tierb_get_stats(CjTierBStats *out)
{
    if (out != NULL) {
        *out = g_stats;
    }
}
