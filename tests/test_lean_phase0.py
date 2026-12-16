# SPDX-License-Identifier: MIT
"""Phase-0 Formal Verification Gate for SafeBarrier-AV (Pure-Init Lean 4.37.0 + Z3, 0 B GPU)."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest
import z3

REPO_ROOT = Path(__file__).resolve().parent.parent
LEAN_DIR = REPO_ROOT / "lean"
NEG_DIR = LEAN_DIR / "neg"

CORE_LEAN_FILES = [
    "TestSupermartingaleAndVille.lean",
    "FiniteHorizonBoundaryShaping.lean",
    "MonotoneGridAndMarginCBF.lean",
    "ExactRationalSOSAndSpectralMCBF.lean",
    "VerifyAxioms.lean",
]

EXPECTED_THEOREMS = [
    # T1 (6)
    "SafeBarrier.T1.dab_factor_nonneg",
    "SafeBarrier.T1.dab_overbet_negative_witness",
    "SafeBarrier.T1.weightedSum_dab_expand",
    "SafeBarrier.T1.dab_one_step_e_variable_valid",
    "SafeBarrier.T1.discrete_ville_markov",
    "SafeBarrier.T1.ville_level_alpha_control",
    # T2 (6)
    "SafeBarrier.T2.nat_pow_ge_one",
    "SafeBarrier.T2.total_le_weighted_of_patient",
    "SafeBarrier.T2.patient_horizon_preserves_alpha",
    "SafeBarrier.T2.weightedAlarmSum_append",
    "SafeBarrier.T2.patient_prefix_tightening",
    "SafeBarrier.T2.impatient_half_breaches_level_alpha",
    # T3 (6)
    "SafeBarrier.T3.exceed_step_nonneg",
    "SafeBarrier.T3.exceed_step_monotone",
    "SafeBarrier.T3.prodE_nonneg_and_monotone",
    "SafeBarrier.T3.zero_bonferroni_simultaneous_cert",
    "SafeBarrier.T3.robust_cbf_one_step_invariant",
    "SafeBarrier.T3.robust_cbf_multistep_invariant",
    # T4 (8)
    "SafeBarrier.T4.int_sq_nonneg",
    "SafeBarrier.T4.quadForm2_completed_squares",
    "SafeBarrier.T4.sos_gram_2x2_psd",
    "SafeBarrier.T4.sos_ldlt_3x3_psd",
    "SafeBarrier.T4.indefinite_gram_counterexample",
    "SafeBarrier.T4.spectral_selection_implied_by_full_mcbf",
    "SafeBarrier.T4.dae_projected_field_tangent",
    "SafeBarrier.T4.emitted_cert_concrete_sos_psd_smoke",
]

NEG_FILES = sorted(p.name for p in NEG_DIR.glob("neg_*.lean"))
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def _cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONUTF8"] = "1"
    return env


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def test_lean_sources_forbid_escapes_and_mathlib() -> None:
    forbidden = [
        r"\bsorry\b",
        r"\badmit\b",
        r"\baxiom\b",
        r"\bnative_decide\b",
        r"Lean\.ofReduceBool",
        r"\bgrind\b",
        r"import\s+Mathlib",
    ]
    for fname in CORE_LEAN_FILES:
        text = _strip_lean_comments((LEAN_DIR / fname).read_text(encoding="utf-8"))
        for pat in forbidden:
            assert not re.search(pat, text), f"Forbidden token `{pat}` found in {fname}"


def test_lake_build_passes() -> None:
    proc = subprocess.run(
        ["lake", "build"],
        cwd=LEAN_DIR,
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"lake build failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_verify_axioms_clean_26_theorems() -> None:
    proc = subprocess.run(
        ["lake", "env", "lean", "-D", "warningAsError=true", "-D", "warn.sorry=true", "VerifyAxioms.lean"],
        cwd=LEAN_DIR,
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"VerifyAxioms failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    out = proc.stdout + "\n" + proc.stderr
    assert "sorryAx" not in out
    assert "Lean.ofReduceBool" not in out
    assert "Lean.trustCompiler" not in out

    empty_count = 0
    for thm in EXPECTED_THEOREMS:
        m_none = re.search(rf"'{re.escape(thm)}' does not depend on any axioms", out)
        m_deps = re.search(rf"'{re.escape(thm)}' depends on axioms:\s*\[([^\]]*)\]", out)
        assert m_none or m_deps, f"Missing `#print axioms` output for {thm}:\n{out}"
        if m_none:
            empty_count += 1
        elif m_deps:
            axioms = {tok.strip() for tok in m_deps.group(1).split(",") if tok.strip()}
            disallowed = axioms - ALLOWED_AXIOMS
            assert not disallowed, f"{thm} uses disallowed axioms: {disallowed}"
    assert empty_count >= 4, f"Expected >= 4 empty-axiom theorems, got {empty_count}"


@pytest.mark.parametrize("neg_file", NEG_FILES)
def test_negative_control_fails_elaboration(neg_file: str) -> None:
    assert len(NEG_FILES) == 8, f"Expected 8 negative controls, found {len(NEG_FILES)}"
    proc = subprocess.run(
        ["lake", "env", "lean", str(NEG_DIR / neg_file)],
        cwd=LEAN_DIR,
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    combined = proc.stdout + "\n" + proc.stderr
    assert proc.returncode == 1, f"{neg_file} unexpectedly exited {proc.returncode}:\n{combined}"
    assert "unknown module prefix" not in combined, f"Import failure in {neg_file}:\n{combined}"
    assert "expected token" not in combined, f"Syntax error instead of proof refutation in {neg_file}:\n{combined}"


def test_z3_parametric_safebarrier_suite() -> None:
    # Z3-1: DAB nonneg (unsat) + overbet bug (sat)
    B0, B1, lam = z3.Reals("B0 B1 lam")
    s1 = z3.Solver()
    s1.add(B0 > 0, B1 >= 0, lam >= 0, lam * B0 <= 1, 1 + lam * (B1 - B0) < 0)
    assert s1.check() == z3.unsat
    s1_bug = z3.Solver()
    s1_bug.add(B0 == 1, B1 >= 0, lam > 1, 1 + lam * (B1 - B0) < 0)
    assert s1_bug.check() == z3.sat

    # Z3-2: Zero-Bonferroni exceedance grid monotonicity (unsat)
    alpha, lam2 = z3.Reals("alpha lam2")
    zc, zcp = z3.Ints("zc zcp")
    s2 = z3.Solver()
    s2.add(alpha > 0, alpha < 1, lam2 >= 0, lam2 * (1 - alpha) <= 1)
    s2.add(z3.Or(zc == 0, zc == 1), z3.Or(zcp == 0, zcp == 1), zcp <= zc)
    e_c = 1 + lam2 * (alpha - zc)
    e_cp = 1 + lam2 * (alpha - zcp)
    s2.add(z3.Not(z3.And(e_c >= 0, e_cp >= e_c)))
    assert s2.check() == z3.unsat

    # Z3-3: Theorem 4 patient a>=1 preserves alpha (unsat) + impatient a=1/2 breaches alpha (sat)
    p1, p2, p3, a_val, alp = z3.Reals("p1 p2 p3 a_val alp")
    s3 = z3.Solver()
    s3.add(p1 >= 0, p2 >= 0, p3 >= 0, alp > 0, alp < 1, a_val >= 1)
    s3.add(a_val * a_val * p1 + a_val * p2 + p3 <= alp, p1 + p2 + p3 > alp)
    assert s3.check() == z3.unsat
    s3_bug = z3.Solver()
    s3_bug.add(p1 >= 0, p2 >= 0, p3 >= 0, alp == z3.Q(1, 20), a_val == z3.Q(1, 2))
    s3_bug.add(a_val * a_val * p1 + a_val * p2 + p3 <= alp, p1 + p2 + p3 > alp)
    assert s3_bug.check() == z3.sat

    # Z3-4: 2x2 Sylvester PSD (unsat) + indefinite counterexample (sat)
    g11, g12, g22, x, y = z3.Reals("g11 g12 g22 x y")
    s4 = z3.Solver()
    s4.add(g11 > 0, g11 * g22 - g12 * g12 >= 0, g11 * x * x + 2 * g12 * x * y + g22 * y * y < 0)
    assert s4.check() == z3.unsat
    s4_bug = z3.Solver()
    s4_bug.add(g11 == 1, g12 == 2, g22 == 1, g11 * x * x + 2 * g12 * x * y + g22 * y * y < 0)
    assert s4_bug.check() == z3.sat

    # Z3-5: Robust discrete-time CBF step invariance (unsat)
    ht, hhat, hnext, c, gam = z3.Reals("ht hhat hnext c gam")
    s5 = z3.Solver()
    s5.add(ht >= 0, gam >= 0, gam <= 1, c >= 0, hhat - c >= (1 - gam) * ht, hhat - hnext <= c, hnext < 0)
    assert s5.check() == z3.unsat
