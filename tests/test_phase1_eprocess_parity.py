# SPDX-License-Identifier: MIT
"""Phase-1 tests: Exact-Rational vs Python vs C++20 Scalar/AVX2/AVX-512 Parity & < 50 us Gate."""

from __future__ import annotations

import math
import struct
from fractions import Fraction

import numpy as np
import pytest

from safebarrier.eprocess_ref import (
    ExactRationalMarginGridMonitor,
    OutwardSafeDABMonitor,
    OutwardSafeMarginGridMonitor,
    theorem4_false_alarm_bound,
)
from safebarrier.native_bridge import (
    ISA_AVX2,
    ISA_AVX512,
    ISA_SCALAR,
    NativeSafeBarrierShield,
    benchmark_native_fused_step,
    detect_native_isa,
    native_spectral_mcbf_step,
)
from safebarrier.sos_mcbf_synth import eval_pentagon_h, eval_spectrahedron_h, make_paper_obstacles


def _f64_bits(x: float) -> int:
    return int(struct.unpack("<Q", struct.pack("<d", float(x)))[0])


@pytest.mark.parametrize(("m_dim", "l_dim"), [(64, 8), (17, 5), (23, 13)])
def test_cross_isa_and_exact_rational_parity(m_dim: int, l_dim: int) -> None:
    """Verify 0-ULP scalar/AVX2/AVX-512/Python parity and <= 1e-12 conservative drift vs Fraction."""
    margins_r = [Fraction(i + 1, 2 * m_dim) for i in range(m_dim)]
    gains_r = [Fraction(k + 1, l_dim + 2) for k in range(l_dim)]
    margins_f = [float(c) for c in margins_r]
    gains_f = [float(g) for g in gains_r]

    exact = ExactRationalMarginGridMonitor(
        margins_r, gains_r, c_max=Fraction(1, 1), alpha=Fraction(15, 100), delta=Fraction(1, 20)
    )
    py_grid = OutwardSafeMarginGridMonitor(
        margins_f, gains_f, c_max=1.0, alpha=0.15, alpha_0=0.25, delta=0.05
    )
    py_dab = OutwardSafeDABMonitor(alpha=0.05, k_max=300, a=1.0)
    py_dab.reset(0.30)

    rng = np.random.default_rng(1000 + m_dim * 31 + l_dim)
    max_rel_vs_exact = 0.0

    with (
        NativeSafeBarrierShield(margins_f, gains_f, c_max=1.0, dab_k_max=300, revoke_on_alarm=False) as sh_sc,
        NativeSafeBarrierShield(margins_f, gains_f, c_max=1.0, dab_k_max=300, revoke_on_alarm=False) as sh_a2,
        NativeSafeBarrierShield(margins_f, gains_f, c_max=1.0, dab_k_max=300, revoke_on_alarm=False) as sh_a5,
    ):
        sh_sc.reset(0.30)
        sh_a2.reset(0.30)
        sh_a5.reset(0.30)

        for _t in range(100):
            b_next = float(np.clip(0.30 + rng.normal(0.0, 0.02), 0.01, 0.95))
            y_r = Fraction(int(rng.integers(0, m_dim)), 2 * m_dim)
            y_f = float(y_r)

            emix_r, cert_r = exact.update(y_r)
            py_res = py_grid.update(y_f)
            py_dab_res = py_dab.update(b_next)

            r_sc = sh_sc.step_eprocess(b_next, y_f, isa_mode=ISA_SCALAR)
            r_a2 = sh_a2.step_eprocess(b_next, y_f, isa_mode=ISA_AVX2)
            r_a5 = sh_a5.step_eprocess(b_next, y_f, isa_mode=ISA_AVX512)

            assert _f64_bits(r_sc.dab_evidence) == _f64_bits(r_a2.dab_evidence)
            assert _f64_bits(r_sc.dab_evidence) == _f64_bits(r_a5.dab_evidence)
            assert _f64_bits(r_a5.dab_evidence) == _f64_bits(py_dab_res.evidence)

            m_sc = sh_sc.get_mixtures()
            m_a2 = sh_a2.get_mixtures()
            m_a5 = sh_a5.get_mixtures()
            c_a5 = sh_a5.get_certified()

            for i in range(m_dim):
                # Cross-ISA bit-for-bit parity (0 ULPs!)
                assert _f64_bits(m_sc[i]) == _f64_bits(m_a2[i])
                assert _f64_bits(m_sc[i]) == _f64_bits(m_a5[i])
                assert _f64_bits(m_a5[i]) == _f64_bits(py_res.mixtures[i])

                # Strictly conservative vs exact Fraction oracle (0 false certifications!)
                er = float(emix_r[i])
                assert m_a5[i] <= er
                assert not (bool(c_a5[i]) and not cert_r[i])
                if er > 0.0:
                    max_rel_vs_exact = max(max_rel_vs_exact, abs(er - m_a5[i]) / er)

    assert max_rel_vs_exact <= 1e-12, f"Relative drift exceeded 1e-12: {max_rel_vs_exact:.3e}"


def test_spectral_mcbf_cpp_eigensolver_and_forward_invariance() -> None:
    """Verify C++ Jacobi 3x3 eigensolver matches NumPy eigh and enforces MCBF constraint."""
    pent, spec = make_paper_obstacles()
    ts = 0.01
    a_d = np.array([[1.0, ts], [0.0, 1.0]], dtype=np.float64)
    b_d = np.array([[0.5 * ts * ts], [ts]], dtype=np.float64)
    a_dyn = np.block([[a_d, np.zeros((2, 2))], [np.zeros((2, 2)), a_d]])
    b_dyn = np.block([[b_d, np.zeros((2, 1))], [np.zeros((2, 1)), b_d]])
    c_pos = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float64)

    test_states = [
        np.array([0.0, 0.5, 0.0, 0.5]),
        np.array([1.2, 1.0, 4.5, 0.8]),
        np.array([2.2, 0.7, 5.2, 0.4]),
        np.array([5.8, -0.5, 6.8, -0.3]),
    ]
    for x in test_states:
        u_nom = np.array([2.5, 2.0])
        u_opt, info = native_spectral_mcbf_step(x, u_nom, gamma_cbf=0.2, c_margin=0.0, u_bound=15.0)
        assert info.feasible
        assert info.eig_residual < 1e-13

        p = c_pos @ x
        lam_p_ref = float(eval_pentagon_h(pent, p).max())
        lam_sp_ref = float(np.linalg.eigvalsh(eval_spectrahedron_h(spec, p))[-1])
        assert math.isclose(info.lam_pent, lam_p_ref, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(info.lam_spec, lam_sp_ref, rel_tol=1e-12, abs_tol=1e-12)

        # Verify next state strictly satisfies both discrete-time MCBF inequalities
        x_next = a_dyn @ x + b_dyn @ u_opt
        p_next = c_pos @ x_next
        lam_p_next = float(eval_pentagon_h(pent, p_next).max())
        lam_sp_next = float(np.linalg.eigvalsh(eval_spectrahedron_h(spec, p_next))[-1])
        assert lam_p_next >= (1.0 - 0.2) * lam_p_ref - 1e-8
        assert lam_sp_next >= (1.0 - 0.2) * lam_sp_ref - 1e-8


def test_headline_avx512_sub_50us_latency_and_8x_speedup() -> None:
    """Wall H4 headline gate: M=64 x L=8 fused shield p95 < 50 us and >= 8x faster than 0.43 ms."""
    assert detect_native_isa() in ("avx512", "avx2", "scalar")
    st_avx512 = benchmark_native_fused_step(
        m=64, n_gains=8, isa_mode=ISA_AVX512, warmup_iters=1000, measure_iters=2000
    )
    st_scalar = benchmark_native_fused_step(
        m=64, n_gains=8, isa_mode=ISA_SCALAR, warmup_iters=1000, measure_iters=2000
    )
    assert st_avx512.p95_us < 50.0, f"AVX-512 p95 exceeded 50 us: {st_avx512.p95_us:.3f} us"
    assert 430.0 / st_avx512.p95_us >= 8.0, "Speedup vs 0.43 ms baseline < 8x"
    if st_avx512.isa_used == "avx512":
        assert st_avx512.p50_us <= st_scalar.p50_us * 1.1  # AVX-512 faster than scalar


def test_horizon_honesty_bounds_wall_h3() -> None:
    pat = theorem4_false_alarm_bound(0.05, 1.01, 400, step=100, require_level_alpha=True)
    assert pat.level_alpha_certified
    assert pat.episode_bound == 0.05
    assert pat.step_bound < 0.05

    imp = theorem4_false_alarm_bound(0.05, 0.5, 3, step=3, require_level_alpha=False)
    assert not imp.level_alpha_certified
    assert math.isclose(imp.episode_bound, 0.20, rel_tol=1e-12)
    with pytest.raises(ValueError, match="Wall H3"):
        theorem4_false_alarm_bound(0.05, 0.5, 3, step=3, require_level_alpha=True)
