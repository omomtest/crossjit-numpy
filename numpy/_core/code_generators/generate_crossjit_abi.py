#!/usr/bin/env python3
"""Generate NumPy's CrossJIT ABI v8 registration header via crossjit-generator.

Usage:
    python3 numpy/_core/code_generators/generate_crossjit_abi.py
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
GEN_ROOT = ROOT.parent / 'crossjit-generator'
if str(GEN_ROOT) not in sys.path:
    sys.path.insert(0, str(GEN_ROOT))

from crossjit_generator.abi import (
    OperationSpec,
    ProviderAbiSpec,
    ProviderCallbacks,
    SemanticSummarySpec,
    generate_provider_abi_header,
)


def build_numpy_abi_spec() -> ProviderAbiSpec:
    summary = SemanticSummarySpec(
        mutation='none',
        result_alias='fresh',
        materialization='virtualizable',
        replayability='replayable',
        may_raise=True,
        exact_result_type_expr='&PyArray_Type',
    )
    ops: list[OperationSpec] = []

    binary_ops = [
        ('add', 'NB_ADD'),
        ('iadd', 'NB_INPLACE_ADD'),
        ('sub', 'NB_SUBTRACT'),
        ('isub', 'NB_INPLACE_SUBTRACT'),
        ('mul', 'NB_MULTIPLY'),
        ('imul', 'NB_INPLACE_MULTIPLY'),
        ('truediv', 'NB_TRUE_DIVIDE'),
        ('itruediv', 'NB_INPLACE_TRUE_DIVIDE'),
        ('pow', 'NB_POWER'),
        ('ipow', 'NB_INPLACE_POWER'),
        ('matmul', 'NB_MATRIX_MULTIPLY'),
        ('imatmul', 'NB_INPLACE_MATRIX_MULTIPLY'),
    ]
    for name, expr in binary_ops:
        ops.append(OperationSpec(
            name=f'bin_{name}_arr_arr',
            kind='binary',
            op_expr=expr,
            left_type_expr='&PyArray_Type',
            right_type_expr='&PyArray_Type',
            summary=summary,
        ))

    scalar_ops = [
        ('add', 'NB_ADD'),
        ('sub', 'NB_SUBTRACT'),
        ('mul', 'NB_MULTIPLY'),
        ('truediv', 'NB_TRUE_DIVIDE'),
        ('pow', 'NB_POWER'),
    ]
    scalar_types = [
        ('pyfloat', '&PyFloat_Type'),
        ('pylong', '&PyLong_Type'),
        ('f64', '&PyDoubleArrType_Type'),
        ('f32', '&PyFloatArrType_Type'),
        ('i64l', '&PyLongArrType_Type'),
        ('i64ll', '&PyLongLongArrType_Type'),
    ]
    for tname, texpr in scalar_types:
        for oname, oexpr in scalar_ops:
            ops.append(OperationSpec(
                name=f'bin_{oname}_arr_{tname}',
                kind='binary',
                op_expr=oexpr,
                left_type_expr='&PyArray_Type',
                right_type_expr=texpr,
                summary=summary,
            ))
            ops.append(OperationSpec(
                name=f'bin_{oname}_{tname}_arr',
                kind='binary',
                op_expr=oexpr,
                left_type_expr=texpr,
                right_type_expr='&PyArray_Type',
                summary=summary,
            ))

    ops.append(OperationSpec(
        name='unary_neg_arr',
        kind='unary',
        op_expr='PYJIT_UNARY_NEGATIVE',
        left_type_expr='&PyArray_Type',
        summary=summary,
    ))
    cmp_ops = [
        ('lt', 'Py_LT'),
        ('le', 'Py_LE'),
        ('gt', 'Py_GT'),
        ('ge', 'Py_GE'),
        ('eq', 'Py_EQ'),
        ('ne', 'Py_NE'),
    ]
    for oname, oexpr in cmp_ops:
        ops.append(OperationSpec(
            name=f'cmp_{oname}_arr_arr',
            kind='compare',
            op_expr=oexpr,
            left_type_expr='&PyArray_Type',
            right_type_expr='&PyArray_Type',
            summary=summary,
        ))
        for tname, texpr in scalar_types:
            ops.append(OperationSpec(
                name=f'cmp_{oname}_arr_{tname}',
                kind='compare',
                op_expr=oexpr,
                left_type_expr='&PyArray_Type',
                right_type_expr=texpr,
                summary=summary,
            ))
            ops.append(OperationSpec(
                name=f'cmp_{oname}_{tname}_arr',
                kind='compare',
                op_expr=oexpr,
                left_type_expr=texpr,
                right_type_expr='&PyArray_Type',
                summary=summary,
            ))

    callable_slots = [
        'add', 'subtract', 'multiply', 'true_divide', 'power', 'negative',
        'minimum', 'maximum', 'less', 'less_equal', 'greater', 'greater_equal',
        'equal', 'not_equal', 'logical_and', 'matmul',
        'sqrt', 'exp', 'tanh', 'absolute', 'fabs',
        'dot', 'mean', 'add_outer', 'maximum_reduce', 'add_reduce',
    ]
    for slot in callable_slots:
        ops.append(OperationSpec(
            name=f'call_{slot}',
            kind='callable',
            callable_expr=f'crossjit_state.{slot}',
            summary=summary,
        ))

    return ProviderAbiSpec(
        prefix='numpy_cj',
        provider_name='numpy-semantic',
        abi_version=9,
        supports_single_node_regions=True,
        supports_store_fusion=True,
        supports_counted_loops=True,
        operations=tuple(ops),
        callbacks=ProviderCallbacks(
            recognize='numpy_crossjit_recognize',
            project_semantics='numpy_crossjit_project_semantics',
            prepare_region='numpy_crossjit_prepare_region',
            lower_guards='numpy_crossjit_lower_guards',
            lower_region='numpy_crossjit_lower_region',
            prepare_loop='numpy_crossjit_prepare_loop',
            execute='numpy_crossjit_execute',
            resolve_subscript='numpy_crossjit_resolve_subscript',
            destroy_contract='numpy_crossjit_destroy_contract',
            destroy_guard_plan='numpy_crossjit_destroy_guard',
            destroy_exec_plan='numpy_crossjit_destroy_exec',
        ),
    )


def main() -> None:
    out_path = ROOT / 'numpy' / '_core' / 'src' / 'umath' / 'generated_numpy_abi.h'
    header = generate_provider_abi_header(build_numpy_abi_spec())
    out_path.write_text(header)
    print(f'Generated {out_path} ({len(header.splitlines())} lines)')


if __name__ == '__main__':
    main()
