"""CrossJIT v6 contract, unified dispatch, and semantic regression tests.

Covers:
- ABI v6 registration and unified execute_region / CjDispatchTable path
- Tier-A SIMD and Tier-B LLVM (1D & 2D) bit-exact semantics
- IEEE 754-2019 minimum/maximum (NaN propagation & signed-zero ordering)
- Store-fusion write-back and aliasing safety
- Counted-loop FPE chunked rollback under warnings.simplefilter('error')
- Shape-polymorphic guard reuse and integer DAGs
"""
import os
import warnings

import numpy as np
import pytest
from numpy._core import _multiarray_umath as umath

pytestmark = pytest.mark.skipif(
    os.environ.get('PYTHON_JIT_CROSSJIT') != '1',
    reason='requires PYTHON_JIT_CROSSJIT=1',
)


def test_abi_v6_registered():
    umath._crossjit_reset_stats()
    stats = umath._crossjit_stats()
    assert stats['provider_abi_version'] == 6


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('opname', ['minimum', 'maximum'])
def test_tierb_minmax_nan_and_signed_zero_bit_exact(dtype, opname):
    ns = {'np': np}
    exec(
        compile(
            f'def f(x, y, z):\n'
            f'    for _ in range(4200):\n'
            f'        r = np.{opname}(x + z, y)\n'
            f'    return r\n',
            f'<crossjit_v6_{dtype.__name__}_{opname}>',
            'exec',
        ),
        ns,
    )
    umath._crossjit_reset_stats()
    x = np.array([0.0, -0.0, 1.0, np.nan, -2.5, -0.0, 4.0, np.inf] * 8, dtype=dtype)
    y = np.array([-0.0, 0.0, np.nan, 1.0, 3.0, -0.0, 2.0, np.nan] * 8, dtype=dtype)
    z = np.zeros_like(x)
    actual = ns['f'](x, y, z)
    expected = getattr(np, opname)(x + z, y)
    assert actual.tobytes() == expected.tobytes()
    stats = umath._crossjit_stats()
    assert stats['v4_tierb_exec_hit'] > 0


def test_unified_dispatch_2d_sunk_loop_and_store_fusion():
    def f(a, b, c, out):
        for _ in range(4200):
            out[1:-1, 1:-1] = (a[1:-1, 1:-1] + b[1:-1, 1:-1]) * c
        return out

    umath._crossjit_reset_stats()
    a = np.arange(64, dtype=np.float64).reshape(8, 8)
    b = np.arange(64, dtype=np.float64).reshape(8, 8) * 0.5
    c = 2.0
    out = np.zeros((8, 8), dtype=np.float64)
    actual = f(a, b, c, out)
    expected = np.zeros((8, 8), dtype=np.float64)
    expected[1:-1, 1:-1] = (a[1:-1, 1:-1] + b[1:-1, 1:-1]) * c
    np.testing.assert_array_equal(actual, expected)
    stats = umath._crossjit_stats()
    assert stats['v4_store_fused_exec_hit'] > 0
    assert stats['v4_tierb_exec_hit'] > 0


def test_store_fusion_self_alias_overlap_safety():
    def f(a):
        for _ in range(100):
            a[1:] = a[:-1] + 1.0
        return a

    umath._crossjit_reset_stats()
    a_jit = np.arange(32, dtype=np.float64)
    a_ref = np.arange(32, dtype=np.float64)
    f(a_jit)
    for _ in range(100):
        a_ref[1:] = a_ref[:-1] + 1.0
    np.testing.assert_array_equal(a_jit, a_ref)


def test_shape_polymorphic_guard_reuses_plan_across_shapes():
    def f(a, b):
        for _ in range(4200):
            r = (a + b) * 0.5
        return r

    umath._crossjit_reset_stats()
    a1 = np.ones((8, 8), dtype=np.float64)
    b1 = np.full((8, 8), 3.0, dtype=np.float64)
    np.testing.assert_array_equal(f(a1, b1), (a1 + b1) * 0.5)
    a2 = np.ones((16, 12), dtype=np.float64)
    b2 = np.full((16, 12), 5.0, dtype=np.float64)
    np.testing.assert_array_equal(f(a2, b2), (a2 + b2) * 0.5)
    stats = umath._crossjit_stats()
    assert stats['v4_shape_poly_guard_hit'] > 0
    assert stats['v4_tierb_exec_hit'] > 0


@pytest.mark.parametrize('dtype', [np.int32, np.int64])
def test_integer_dag_tierb_execution(dtype):
    ns = {'np': np}
    exec(
        'def f(a, b, c):\n'
        '    for _ in range(4200):\n'
        '        r = (a + b) * c - a\n'
        '    return r\n',
        ns,
    )
    umath._crossjit_reset_stats()
    a = np.arange(1, 65, dtype=dtype)
    b = np.arange(64, 0, -1, dtype=dtype)
    c = np.full(64, 3, dtype=dtype)
    actual = ns['f'](a, b, c)
    expected = (a + b) * c - a
    np.testing.assert_array_equal(actual, expected)
    stats = umath._crossjit_stats()
    assert stats['v4_tierb_exec_hit'] > 0


def test_counted_loop_fpe_chunked_rollback_and_warning_error():
    ns = {}
    exec(
        compile(
            'def scale_loop(a):\n'
            '    for i in range(len(a)):\n'
            '        a[i] *= 2.0\n',
            '<crossjit_v6_scale_loop>',
            'exec',
        ),
        ns,
    )
    scale_loop = ns['scale_loop']

    umath._crossjit_reset_stats()
    warm = np.ones(128, dtype=np.float64)
    for _ in range(250):
        scale_loop(warm)
        warm[:] = 1.0
    assert umath._crossjit_stats()['v4_loop_lifted_exec_hit'] > 0

    a = np.ones(200, dtype=np.float64)
    a[150] = 1e308
    a[151:] = 3.0
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        with pytest.raises(RuntimeWarning):
            scale_loop(a)
    # Elements before the faulting index were updated; faulting & trailing
    # elements remain untouched because error mode aborted at index 150.
    assert np.all(a[:150] == 2.0)
    assert a[150] == 1e308
    assert np.all(a[151:] == 3.0)


def test_counted_loop_affine_recurrence_fpe_rollback():
    ns = {}
    exec(
        compile(
            'def rec_loop(a):\n'
            '    for i in range(1, len(a)):\n'
            '        a[i] += a[i - 1]\n'
            '        a[i] /= 2.0\n',
            '<crossjit_v6_rec_loop>',
            'exec',
        ),
        ns,
    )
    rec_loop = ns['rec_loop']

    umath._crossjit_reset_stats()
    warm = np.ones(128, dtype=np.float64)
    for _ in range(80):
        rec_loop(warm)
        warm[:] = 1.0
    assert umath._crossjit_stats()['v4_loop_lifted_exec_hit'] > 0

    a = np.ones(160, dtype=np.float64)
    a[100] = 1e308
    a[101] = 1.5e308
    a[102:] = 7.0
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        with pytest.raises(RuntimeWarning):
            rec_loop(a)
    assert np.all(a[102:] == 7.0)
