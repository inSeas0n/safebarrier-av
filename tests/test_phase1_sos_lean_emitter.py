# SPDX-License-Identifier: MIT
"""Phase-1 tests: Clarabel SDP -> Exact-Rational LDL^T -> Pure-Init Lean 4.37.0 Emitter."""

from __future__ import annotations

import os
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from safebarrier.lean_emitter import (
    ALLOWED_AXIOMS,
    emit_horizon_guard_lean_source,
    verify_lean_certificate_file,
)
from safebarrier.sos_mcbf_synth import (
    IndefiniteGramError,
    exact_rational_ldlt,
    round_float_gram_to_exact_ldlt,
    synthesize_dae_power_sos_certificate,
    synthesize_quartic_sos_cbf_certificate,
    synthesize_spectral_mcbf_certificate,
)

LEAN_MAX_COMPILE_S = float(os.environ.get("SAFEBARRIER_LEAN_MAX_SECONDS", "2.0"))


def test_clarabel_dae_power_sos_emits_verified_lean_under_2s(tmp_path: Path) -> None:
    cert_path = tmp_path / "dae_power_sos_cbf.lean"
    bundle = synthesize_dae_power_sos_certificate(
        emit_lean_path=cert_path, max_compile_seconds=LEAN_MAX_COMPILE_S
    )
    assert bundle.clarabel_status == "Solved"
    assert bundle.poly_residual_exact == Fraction(0)
    assert bundle.ldlt.min_pivot > 0
    assert bundle.lean_receipt is not None
    assert bundle.lean_receipt.passed, bundle.lean_receipt.stderr
    assert bundle.lean_receipt.compile_seconds < LEAN_MAX_COMPILE_S
    assert set(bundle.lean_receipt.axioms) <= ALLOWED_AXIOMS


def test_clarabel_quartic_6x6_sos_emits_verified_lean_under_2s(tmp_path: Path) -> None:
    cert_path = tmp_path / "quartic_sos_6x6.lean"
    bundle = synthesize_quartic_sos_cbf_certificate(
        emit_lean_path=cert_path, max_compile_seconds=LEAN_MAX_COMPILE_S
    )
    assert bundle.clarabel_status == "Solved"
    assert bundle.poly_residual_exact == Fraction(0)
    assert bundle.ldlt.min_pivot > 0
    assert bundle.witness.dim == 6
    assert bundle.lean_receipt is not None
    assert bundle.lean_receipt.passed, bundle.lean_receipt.stderr
    assert bundle.lean_receipt.compile_seconds < LEAN_MAX_COMPILE_S
    assert set(bundle.lean_receipt.axioms) <= ALLOWED_AXIOMS


def test_clarabel_spectral_mcbf_3x3_emits_verified_lean_under_2s(tmp_path: Path) -> None:
    cert_path = tmp_path / "spectral_mcbf_3x3.lean"
    bundle = synthesize_spectral_mcbf_certificate(
        emit_lean_path=cert_path, max_compile_seconds=LEAN_MAX_COMPILE_S
    )
    assert bundle.clarabel_status == "Solved"
    assert bundle.ldlt.min_pivot > 0
    assert bundle.witness.dim == 3
    assert bundle.lean_receipt is not None
    assert bundle.lean_receipt.passed, bundle.lean_receipt.stderr
    assert bundle.lean_receipt.compile_seconds < LEAN_MAX_COMPILE_S
    assert set(bundle.lean_receipt.axioms) <= ALLOWED_AXIOMS


def test_emitted_lean_cert_rejects_tampered_gram_entry(tmp_path: Path) -> None:
    """Negative control: mutating a single Gram entry in an emitted cert must fail Lean kernel."""
    cert_path = tmp_path / "dae_power_sos_cbf.lean"
    bundle = synthesize_dae_power_sos_certificate(
        emit_lean_path=cert_path, max_compile_seconds=LEAN_MAX_COMPILE_S
    )
    assert bundle.lean_receipt is not None and bundle.lean_receipt.passed

    orig = cert_path.read_text(encoding="utf-8")
    # Flip first diagonal entry of certGram by subtracting 1
    first_diag = str(bundle.witness.gram_int[0][0])
    tampered = orig.replace(f"[\n  [{first_diag},", f"[\n  [{bundle.witness.gram_int[0][0] - 1},", 1)
    assert tampered != orig
    bad_path = tmp_path / "tampered_cert.lean"
    bad_path.write_text(tampered, encoding="utf-8")

    rec = verify_lean_certificate_file(
        bad_path, bundle.lean_receipt.theorem_name, max_compile_seconds=10.0
    )
    assert not rec.passed
    assert rec.returncode == 1


def test_horizon_guard_lean_emitter_accepts_patient_and_refuses_impatient(tmp_path: Path) -> None:
    src, thm = emit_horizon_guard_lean_source(
        "patient_guard_test",
        a_num=105,
        a_den=100,
        k_max=400,
        alpha_num=1,
        alpha_den=20,
        b0_int=20,
        lam_int=5,
        denom=100,
    )
    p = tmp_path / "patient_guard_test.lean"
    p.write_text(src, encoding="utf-8")
    rec = verify_lean_certificate_file(p, thm, max_compile_seconds=LEAN_MAX_COMPILE_S)
    assert rec.passed
    assert rec.compile_seconds < LEAN_MAX_COMPILE_S
    assert set(rec.axioms) <= ALLOWED_AXIOMS

    # Wall H3: impatient a < 1 MUST raise
    with pytest.raises(ValueError, match="Wall H3"):
        emit_horizon_guard_lean_source(
            "impatient_bad",
            a_num=99,
            a_den=100,
            k_max=400,
            alpha_num=1,
            alpha_den=20,
            b0_int=20,
            lam_int=5,
            denom=100,
        )

    # Wall H3: over-betting lam * B0 > D MUST raise
    with pytest.raises(ValueError, match="Wall H3"):
        emit_horizon_guard_lean_source(
            "overbet_bad",
            a_num=100,
            a_den=100,
            k_max=400,
            alpha_num=1,
            alpha_den=20,
            b0_int=20,
            lam_int=6,
            denom=100,
        )


def test_exact_rational_ldlt_refutes_indefinite_zero_pivot_and_near_psd() -> None:
    # 1. Classic indefinite [[1, 2], [2, 1]]
    with pytest.raises(IndefiniteGramError) as exc1:
        exact_rational_ldlt([[Fraction(1), Fraction(2)], [Fraction(2), Fraction(1)]])
    assert exc1.value.quadratic_value < 0

    # 2. Zero-pivot indefinite [[0, 1], [1, 3]]
    with pytest.raises(IndefiniteGramError) as exc2:
        exact_rational_ldlt([[Fraction(0), Fraction(1)], [Fraction(1), Fraction(3)]])
    assert exc2.value.quadratic_value < 0

    # 3. Clarabel -1e-6 near-PSD tolerance forgery
    near_psd = np.array([[1.0, 0.0], [0.0, -1e-6]], dtype=np.float64)
    with pytest.raises(IndefiniteGramError) as exc3:
        round_float_gram_to_exact_ldlt("near_psd", near_psd, max_denominator=10_000_000)
    assert exc3.value.quadratic_value < 0
