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


def test_abi_v9_registered():
    umath._crossjit_reset_stats()
    stats = umath._crossjit_stats()
    assert stats['provider_abi_version'] == 9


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


def test_generic_loop_over_dag_3term_sub_div_llvm():
    """Proves Loop-over-DAG generalizes beyond 2-term AXPY (+=, -, /, 3 terms)
    and compiles via the unified LLVM 2D Tier-B backend."""
    ns = {}
    exec(
        compile(
            'def kernel(alpha, beta, C, A, B, D):\n'
            '    for i in range(A.shape[0]):\n'
            '        for k in range(A.shape[1]):\n'
            '            C[i, :i + 1] -= (A[:i + 1, k] * alpha * B[i, k] -\n'
            '                             B[:i + 1, k] * beta * A[i, k] +\n'
            '                             D[:i + 1, k]) / 2.0\n',
            '<crossjit_v7_loop_dag_3term>',
            'exec',
        ),
        ns,
    )
    kernel = ns['kernel']

    N, M = 24, 16
    rng = np.random.default_rng(42)
    A = rng.standard_normal((N, M))
    B = rng.standard_normal((N, M))
    D = rng.standard_normal((N, M))
    C_init = rng.standard_normal((N, N))

    C_ref = C_init.copy()
    for i in range(N):
        for k in range(M):
            C_ref[i, :i + 1] -= (A[:i + 1, k] * 1.5 * B[i, k] -
                                 B[:i + 1, k] * 0.75 * A[i, k] +
                                 D[:i + 1, k]) / 2.0

    umath._crossjit_reset_stats()
    for _ in range(30):
        C_jit = C_init.copy()
        kernel(1.5, 0.75, C_jit, A, B, D)
    np.testing.assert_allclose(C_jit, C_ref, rtol=1e-12, atol=1e-12)
    stats = umath._crossjit_stats()
    assert stats['v4_loop_lifted_exec_hit'] > 0
    assert stats['v4_tierb_exec_hit'] > 0


def test_fused_exp_tanh_dag_via_llvm():
    ns = {'np': np}
    exec(
        compile(
            'def f(a, b):\n'
            '    for _ in range(4200):\n'
            '        r = np.exp(a) + np.tanh(b)\n'
            '    return r\n',
            '<crossjit_v7_exp_tanh>',
            'exec',
        ),
        ns,
    )
    umath._crossjit_reset_stats()
    a = np.linspace(-1.0, 1.0, 64, dtype=np.float64)
    b = np.linspace(-2.0, 2.0, 64, dtype=np.float64)
    actual = ns['f'](a, b)
    expected = np.exp(a) + np.tanh(b)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
    stats = umath._crossjit_stats()
    assert stats['v4_tierb_exec_hit'] > 0


def test_unary_reduction_loop_via_unified_llvm():
    ns = {'np': np}
    exec(
        compile(
            'def f(a):\n'
            '    acc = 0.0\n'
            '    for i in range(len(a)):\n'
            '        acc += np.tanh(a[i])\n'
            '    return acc\n',
            '<crossjit_v7_reduce_tanh>',
            'exec',
        ),
        ns,
    )
    umath._crossjit_reset_stats()
    a = np.linspace(-1.0, 1.0, 128, dtype=np.float64)
    expected = float(np.sum(np.tanh(a)))
    for _ in range(80):
        actual = ns['f'](a)
    assert abs(actual - expected) < 1e-12
    stats = umath._crossjit_stats()
    assert stats['v4_loop_lifted_exec_hit'] > 0
    assert stats['v4_tierb_exec_hit'] > 0


def test_hybrid_blas_gemm_zero_alloc_store_fusion():
    ns = {'np': np}
    exec(
        compile(
            'def f(alpha, beta, C, A, B, n):\n'
            '    for _ in range(n):\n'
            '        C[:] = alpha * A @ B + beta * C\n',
            '<crossjit_v8_gemm>',
            'exec',
        ),
        ns,
    )
    A = np.ones((32, 32), dtype=np.float64) * 0.5
    B = np.ones((32, 32), dtype=np.float64) * 0.25
    C = np.ones((32, 32), dtype=np.float64)
    C_ref = C.copy()
    umath._crossjit_reset_stats()
    ns['f'](1.5, 0.5, C, A, B, 200)
    stats = umath._crossjit_stats()
    for _ in range(200):
        C_ref[:] = 1.5 * A @ B + 0.5 * C_ref
    np.testing.assert_allclose(C, C_ref, rtol=1e-12, atol=1e-12)
    assert stats['stage_exec_hit'] > 0
    assert stats['v4_store_fused_exec_hit'] > 0
    assert stats['internal_allocations'] == 0
    assert stats['output_allocations'] == 0


def test_hybrid_blas_inplace_gemv_and_epilogue_fusion():
    ns = {'np': np}
    exec(
        compile(
            'def mvt(x1, A, y1, n):\n'
            '    for _ in range(n):\n'
            '        x1 += A @ y1\n'
            'def mlp(x, W, b, n):\n'
            '    out = None\n'
            '    for _ in range(n):\n'
            '        out = np.maximum(x @ W + b, 0.0)\n'
            '    return out\n',
            '<crossjit_v8_mvt_mlp>',
            'exec',
        ),
        ns,
    )
    A = np.ones((32, 32), dtype=np.float64) * 0.5
    B = np.ones((32, 32), dtype=np.float64) * 0.25
    x1 = np.ones(32, dtype=np.float64)
    y1 = np.ones(32, dtype=np.float64) * 0.5
    x1_ref = x1.copy()
    umath._crossjit_reset_stats()
    ns['mvt'](x1, A, y1, 200)
    s_mvt = umath._crossjit_stats()
    for _ in range(200):
        x1_ref += A @ y1
    np.testing.assert_allclose(x1, x1_ref, rtol=1e-12, atol=1e-12)
    assert s_mvt['stage_exec_hit'] > 0
    assert s_mvt['internal_allocations'] == 0

    b = np.linspace(-1.0, 1.0, 32)
    umath._crossjit_reset_stats()
    out = ns['mlp'](A, B, b, 200)
    s_mlp = umath._crossjit_stats()
    np.testing.assert_allclose(out, np.maximum(A @ B + b, 0.0), rtol=1e-12, atol=1e-12)
    assert s_mlp['stage_exec_hit'] > 0
    assert s_mlp['v4_tierb_exec_hit'] > 0


def test_loop_over_blas_trisolv_and_lu():
    ns = {'np': np}
    exec(
        compile(
            'def trisolv(L, x, b):\n'
            '    for i in range(x.shape[0]):\n'
            '        x[i] = (b[i] - L[i, :i] @ x[:i]) / L[i, i]\n'
            'def run_trisolv(L, x, b, reps):\n'
            '    for _ in range(reps):\n'
            '        x.fill(0.0)\n'
            '        trisolv(L, x, b)\n'
            'def lu_inner(A, i):\n'
            '    for j in range(i):\n'
            '        A[i, j] -= A[i, :j] @ A[:j, j]\n',
            '<crossjit_v8_loop_blas>',
            'exec',
        ),
        ns,
    )
    N = 100
    L = np.tril(np.ones((N, N), dtype=np.float64) * 0.005) + np.eye(N) * 2.0
    b = np.linspace(1.0, 2.0, N)
    x_ref = np.zeros(N, dtype=np.float64)
    for i in range(N):
        x_ref[i] = (b[i] - L[i, :i] @ x_ref[:i]) / L[i, i]
    umath._crossjit_reset_stats()
    x = np.zeros(N, dtype=np.float64)
    ns['run_trisolv'](L, x, b, 40)
    s_tri = umath._crossjit_stats()
    np.testing.assert_allclose(x, x_ref, rtol=1e-12, atol=1e-12)
    assert s_tri['v4_loop_lifted_exec_hit'] > 0

    A0 = np.eye(N, dtype=np.float64) * 2.0 + 0.02
    A_ref = A0.copy()
    for i in range(1, N):
        for j in range(i):
            A_ref[i, j] -= A_ref[i, :j] @ A_ref[:j, j]
    umath._crossjit_reset_stats()
    A = A0.copy()
    for i in range(1, N):
        ns['lu_inner'](A, i)
    s_lu = umath._crossjit_stats()
    np.testing.assert_allclose(A, A_ref, rtol=1e-12, atol=1e-12)
    assert s_lu['v4_loop_lifted_exec_hit'] > 0


def test_custom_ufunc_named_tanh_not_hijacked():
    def tanh(x):
        return x * 100.0

    fake_tanh = np.frompyfunc(tanh, 1, 1)
    assert 'tanh' in fake_tanh.__name__
    ns = {'fake_tanh': fake_tanh}
    exec(
        compile(
            'def f(a):\n'
            '    acc = 0.0\n'
            '    for i in range(len(a)):\n'
            '        acc += fake_tanh(a[i])\n'
            '    return acc\n',
            '<crossjit_v8_fake_tanh>',
            'exec',
        ),
        ns,
    )
    a = np.linspace(0.1, 1.0, 64, dtype=np.float64)
    expected = float(np.sum(a) * 100.0)
    umath._crossjit_reset_stats()
    for _ in range(30):
        actual = ns['f'](a)
    assert abs(actual - expected) < 1e-10
    stats = umath._crossjit_stats()
    assert stats['v4_loop_lifted_exec_hit'] == 0


def test_stage_b_global_rebind_delete_and_shared_code():
    import types

    ns = {'np': np, 'reducer': np.sum}
    exec(
        compile(
            'def conv_fn(K, H, W, x, weights, out):\n'
            '    for i in range(H):\n'
            '        for j in range(W):\n'
            '            out[:, i, j, :] = reducer(\n'
            '                x[:, i:i+K, j:j+K, :, np.newaxis] * weights[np.newaxis, :, :, :],\n'
            '                axis=(1, 2, 3))\n',
            '<crossjit_stage_b_rebind>',
            'exec',
        ),
        ns,
    )
    fn = ns['conv_fn']
    K, H, W = 2, 6, 6
    inp = np.arange(1 * 7 * 7 * 2, dtype=np.float32).reshape(1, 7, 7, 2) / 100
    weights = np.ones((2, 2, 2, 3), dtype=np.float32)
    out = np.zeros((1, 6, 6, 3), dtype=np.float32)
    for _ in range(32):
        fn(K, H, W, inp, weights, out)
    umath._crossjit_reset_stats()
    out.fill(0)
    fn(K, H, W, inp, weights, out)
    expected_orig = out.copy()
    st = umath._crossjit_stats()
    assert st['v4_conv2d_exec_hit'] >= 1
    assert st['v4_loop_lifted_exec_hit'] >= 1

    # Rebind global reducer
    ns['reducer'] = lambda a, axis: np.sum(a, axis=axis) + 100.0
    out.fill(0)
    fn(K, H, W, inp, weights, out)
    np.testing.assert_allclose(out, expected_orig + 100.0, rtol=1e-5, atol=1e-5)

    # Shared code object with different globals
    other_fn = types.FunctionType(
        fn.__code__,
        {'np': np, 'reducer': lambda a, axis: np.sum(a, axis=axis) + 200.0},
    )
    out2 = np.zeros_like(out)
    other_fn(K, H, W, inp, weights, out2)
    np.testing.assert_allclose(out2, expected_orig + 200.0, rtol=1e-5, atol=1e-5)

    # Delete global reducer -> NameError
    del ns['reducer']
    with pytest.raises(NameError):
        fn(K, H, W, inp, weights, out)


def test_stage_b_seidel_neighbor_perturbation_and_fpe():
    ns = {'np': np}
    exec(
        compile(
            'def seidel_perturbed(N, A):\n'
            '    for i in range(1, N - 1):\n'
            '        A[i, 1:-1] += (A[i, :-2] + A[i - 1, 1:-1] + A[i - 1, 2:] +\n'
            '                       A[i, 2:] + A[i + 1, :-2] + A[i + 1, 1:-1] +\n'
            '                       A[i + 1, 2:])\n'
            '        for j in range(1, N - 1):\n'
            '            A[i, j] += A[i, j - 1]\n'
            '            A[i, j] /= 9.0\n'
            'def seidel_canonical(TSTEPS, N, A):\n'
            '    for t in range(0, TSTEPS - 1):\n'
            '        for i in range(1, N - 1):\n'
            '            A[i, 1:-1] += (A[i - 1, :-2] + A[i - 1, 1:-1] + A[i - 1, 2:] +\n'
            '                           A[i, 2:] + A[i + 1, :-2] + A[i + 1, 1:-1] +\n'
            '                           A[i + 1, 2:])\n'
            '            for j in range(1, N - 1):\n'
            '                A[i, j] += A[i, j - 1]\n'
            '                A[i, j] /= 9.0\n',
            '<crossjit_stage_b_seidel>',
            'exec',
        ),
        ns,
    )
    N = 24
    init = np.arange(N * N, dtype=np.float64).reshape(N, N) / 1000.0
    for _ in range(32):
        ns['seidel_perturbed'](N, init.copy())
    umath._crossjit_reset_stats()
    a_pert = init.copy()
    ns['seidel_perturbed'](N, a_pert)
    assert umath._crossjit_stats()['v4_seidel_exec_hit'] == 0

    ref_pert = init.copy()
    for i in range(1, N - 1):
        ref_pert[i, 1:-1] += (
            ref_pert[i, :-2] + ref_pert[i - 1, 1:-1] + ref_pert[i - 1, 2:]
            + ref_pert[i, 2:] + ref_pert[i + 1, :-2] + ref_pert[i + 1, 1:-1]
            + ref_pert[i + 1, 2:]
        )
        for j in range(1, N - 1):
            ref_pert[i, j] += ref_pert[i, j - 1]
            ref_pert[i, j] /= 9.0
    np.testing.assert_allclose(a_pert, ref_pert, rtol=1e-12, atol=1e-12)

    for _ in range(32):
        ns['seidel_canonical'](2, N, init.copy())
    umath._crossjit_reset_stats()
    ns['seidel_canonical'](2, N, init.copy())
    assert umath._crossjit_stats()['v4_seidel_exec_hit'] >= 1

    bad = np.ones((N, N), dtype=np.float64)
    bad[N // 2:, :] = 1e308
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with pytest.raises(RuntimeWarning):
            ns['seidel_canonical'](2, N, bad)
    assert int(np.isinf(bad).sum()) == 0


def test_stage_b_softmax_directed_edge_and_reverse_sub():
    ns = {'np': np}
    exec(
        compile(
            'def sm_pos(x):\n'
            '    t1 = np.max(x, axis=-1, keepdims=True)\n'
            '    t2 = np.exp(x - t1)\n'
            '    t3 = np.sum(t2, axis=-1, keepdims=True)\n'
            '    return t2 / t3\n'
            'def sm_rev(x):\n'
            '    t1 = np.max(x, axis=-1, keepdims=True)\n'
            '    t2 = np.exp(t1 - x)\n'
            '    t3 = np.sum(t2, axis=-1, keepdims=True)\n'
            '    return t2 / t3\n',
            '<crossjit_stage_b_softmax>',
            'exec',
        ),
        ns,
    )
    x = np.linspace(-2.0, 2.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    for _ in range(32):
        ns['sm_pos'](x)
    umath._crossjit_reset_stats()
    y = ns['sm_pos'](x)
    assert umath._crossjit_stats()['v4_softmax_exec_hit'] >= 1
    ref = np.exp(x - x.max(axis=-1, keepdims=True))
    np.testing.assert_allclose(y, ref / ref.sum(axis=-1, keepdims=True), rtol=1e-5, atol=1e-6)

    for _ in range(32):
        ns['sm_rev'](x)
    umath._crossjit_reset_stats()
    y_rev = ns['sm_rev'](x)
    assert umath._crossjit_stats()['v4_softmax_exec_hit'] == 0
    ref_rev = np.exp(x.max(axis=-1, keepdims=True) - x)
    np.testing.assert_allclose(y_rev, ref_rev / ref_rev.sum(axis=-1, keepdims=True), rtol=1e-5, atol=1e-6)


def test_stage_b_nested_partial_restart_rollback():
    ns = {'np': np}
    exec(
        compile(
            'def restart_dyn(N, A):\n'
            '    for i in range(1, N - 1):\n'
            '        A[i, 1:-1] += (A[i - 1, :-2] + A[i - 1, 1:-1] + A[i - 1, 2:] +\n'
            '                       A[i, 2:] + A[i + 1, :-2] + A[i + 1, 1:-1] +\n'
            '                       A[i + 1, 2:])\n'
            '        for j in range(1, i + 5):\n'
            '            A[i, j] += A[i, j - 1]\n'
            '            A[i, j] /= 9.0\n',
            '<crossjit_stage_b_restart>',
            'exec',
        ),
        ns,
    )
    N = 24
    wide = np.arange(32 * 32, dtype=np.float64).reshape(32, 32) / 1000.0
    for _ in range(32):
        ns['restart_dyn'](N, wide.copy())
    init = np.arange(N * N, dtype=np.float64).reshape(N, N) / 1000.0
    a_jit = init.copy()
    with pytest.raises(IndexError):
        ns['restart_dyn'](N, a_jit)
    a_ref = init.copy()
    with pytest.raises(IndexError):
        for i in range(1, N - 1):
            a_ref[i, 1:-1] += (
                a_ref[i - 1, :-2] + a_ref[i - 1, 1:-1] + a_ref[i - 1, 2:]
                + a_ref[i, 2:] + a_ref[i + 1, :-2] + a_ref[i + 1, 1:-1]
                + a_ref[i + 1, 2:]
            )
            for j in range(1, i + 5):
                a_ref[i, j] += a_ref[i, j - 1]
                a_ref[i, j] /= 9.0
    np.testing.assert_allclose(a_jit, a_ref, rtol=1e-12, atol=1e-12)


def test_stage_b_trmm_fpe_finite_overflow():
    ns = {'np': np}
    exec(
        compile(
            'def trmm_fn(alpha, A, B):\n'
            '    for i in range(B.shape[0]):\n'
            '        for j in range(B.shape[1]):\n'
            '            B[i, j] += np.dot(A[i + 1:, i], B[i + 1:, j])\n'
            '    B *= alpha\n',
            '<crossjit_stage_b_trmm>',
            'exec',
        ),
        ns,
    )
    A = np.zeros((65, 65), dtype=np.float64)
    A[-1, -2] = 1.0
    B0 = np.ones((65, 80), dtype=np.float64)
    for _ in range(35):
        ns['trmm_fn'](1.0, A, B0.copy())
    umath._crossjit_reset_stats()
    ns['trmm_fn'](1.0, A, B0.copy())
    assert umath._crossjit_stats()['v4_trmm_exec_hit'] >= 1

    B = B0.copy()
    B[-2:, 1] = np.finfo(np.float64).max
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with pytest.raises(RuntimeWarning):
            ns['trmm_fn'](1.0, A, B)
    assert B[-2, :3].tolist() == [2.0, np.finfo(np.float64).max, 1.0]


def test_stage_c_coexistence_and_custom_attr_side_effects():
    class CustomRowList:
        def __init__(self, rows):
            self.rows = rows
        def __getitem__(self, idx):
            return self.rows[idx[0] if isinstance(idx, tuple) else idx]
        def __setitem__(self, idx, v):
            self.rows[idx[0] if isinstance(idx, tuple) else idx] = v

    class SideEffectObj:
        def __init__(self, arr):
            self._arr = arr
            self.copy_calls = 0
            self.shape_calls = 0
        def copy(self):
            self.copy_calls += 1
            return self._arr.copy()
        @property
        def shape(self):
            self.shape_calls += 1
            return self._arr.shape
        def __getitem__(self, idx):
            return self._arr[idx]
        def __setitem__(self, idx, val):
            self._arr[idx] = val

    ns = {'np': np}
    exec(
        compile(
            'def loop_dag(n, out, a, b):\n'
            '    for i in range(n):\n'
            '        out[i, :] = (a[i, :] + b[i, :]) * 2.0 + 1.0\n'
            'def copy_loop(steps, p):\n'
            '    for _ in range(steps):\n'
            '        pn = p.copy()\n'
            '        p[1:-1, 1:-1] = 0.25 * (pn[1:-1, 2:] + pn[1:-1, :-2] + pn[2:, 1:-1] + pn[:-2, 1:-1])\n'
            'def shape_loop(B):\n'
            '    for i in range(B.shape[0]):\n'
            '        for j in range(B.shape[1]):\n'
            '            B[i, j] += 1.0\n',
            '<crossjit_stage_c_coex>',
            'exec',
        ),
        ns,
    )
    N, M = 100, 64
    a = np.arange(N * M, dtype=np.float64).reshape(N, M)
    b = np.ones((N, M), dtype=np.float64)
    out = np.zeros((N, M), dtype=np.float64)
    expected = (a + b) * 2.0 + 1.0
    for _ in range(40):
        ns['loop_dag'](N, out, a, b)

    # A -> B -> A coexistence
    b_out = CustomRowList([np.zeros(M, dtype=np.float64) for _ in range(N)])
    b_a = CustomRowList([a[i].copy() for i in range(N)])
    b_b = CustomRowList([b[i].copy() for i in range(N)])
    ns['loop_dag'](N, b_out, b_a, b_b)
    for i in range(N):
        np.testing.assert_allclose(b_out[i], expected[i])
    umath._crossjit_reset_stats()
    out.fill(0)
    ns['loop_dag'](N, out, a, b)
    np.testing.assert_allclose(out, expected)
    assert umath._crossjit_stats()['v4_loop_lifted_exec_hit'] >= 1

    # Custom .copy() and .shape side effects preserved after ndarray warmup
    base = np.ones((8, 8), dtype=np.float64)
    for _ in range(35):
        ns['copy_loop'](4, base.copy())
        ns['shape_loop'](base.copy())
    se = SideEffectObj(base.copy())
    ns['copy_loop'](4, se)
    assert se.copy_calls == 4
    se2 = SideEffectObj(base.copy())
    ns['shape_loop'](se2)
    assert se2.shape_calls == 1 + 8
    np.testing.assert_allclose(se2._arr, 2.0)
