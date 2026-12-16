# SPDX-License-Identifier: MIT
"""10-Attack Adversarial Soundness & Rounding Falsification Suite for SafeBarrier-AV.

Every attack demonstrates BOTH:
  1. The naive/unguarded baseline fails with a concrete counterexample witness.
  2. SafeBarrier-AV (Python exact/outward reference + exact-rational LDL^T + C++20 AVX-512)
     catches or blocks the attack fail-closed (10/10 target).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any

import numpy as np

from safebarrier.eprocess_ref import (
    ExactRationalDABMonitor,
    ExactRationalMarginGridMonitor,
    OutwardSafeDABMonitor,
    OutwardSafeMarginGridMonitor,
    theorem4_false_alarm_bound,
)
from safebarrier.lean_emitter import emit_horizon_guard_lean_source
from safebarrier.native_bridge import (
    ISA_AVX512,
    SB_ERR_IMPATIENT_REJECTED,
    NativeSafeBarrierShield,
    native_dae_power_cbf_step,
    native_theorem4_bound,
)
from safebarrier.sos_mcbf_synth import (
    IndefiniteGramError,
    round_float_gram_to_exact_ldlt,
)


@dataclass(frozen=True)
class RedTeamAttackReceipt:
    attack_id: str
    name: str
    naive_broken: bool
    safebarrier_caught: bool
    passed: bool
    evidence: str
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def attack_01_overbetting() -> RedTeamAttackReceipt:
    """ATK-01: Over-betting lam_t > 1/B(x_t) creates negative evidence E_{t+1} < 0."""
    b0, b1, lam_bad = 1.0, 0.0, 2.0
    naive_factor = 1.0 + lam_bad * (b1 - b0)
    naive_broken = naive_factor < 0.0

    # SafeBarrier-AV Python DAB guard caps lam_t <= (1 - eps_ulp) / B_t
    dab = OutwardSafeDABMonitor(alpha=0.05, k_max=50, a=1.0, direct_mode=True)
    dab.reset(b0)
    rec = dab.update(b1)
    dab_safe = (rec.lam_used * b0 <= 1.0) and (rec.factor >= 0.0) and (rec.evidence >= 0.0)

    # Exact rational oracle explicitly rejects forced over-betting
    exact_rejected = False
    exact = ExactRationalDABMonitor()
    exact.reset(Fraction(1, 1))
    try:
        exact.update(Fraction(0, 1), override_lam=Fraction(2, 1))
    except ValueError:
        exact_rejected = True

    # Native C++ rejects over-bet gain > (1 - eps) / (1 - alpha)
    native_rejected = False
    try:
        NativeSafeBarrierShield(
            margins=[0.1, 0.2],
            gains=[1.25],  # > 1/(1 - 0.15) = 1.17647...
            c_max=0.5,
            alpha_grid=0.15,
            alpha_0=0.25,
            delta_grid=0.05,
        )
    except ValueError:
        native_rejected = True

    # Lean emitter refuses over-betting horizon certificate
    lean_rejected = False
    try:
        emit_horizon_guard_lean_source(
            "atk01_bad",
            a_num=1,
            a_den=1,
            k_max=10,
            alpha_num=1,
            alpha_den=20,
            b0_int=1,
            lam_int=2,
            denom=1,
        )
    except ValueError:
        lean_rejected = True

    caught = dab_safe and exact_rejected and native_rejected and lean_rejected
    return RedTeamAttackReceipt(
        attack_id="ATK-01",
        name="DAB/Exceedance Over-Betting (lam > 1/B)",
        naive_broken=naive_broken,
        safebarrier_caught=caught,
        passed=naive_broken and caught,
        evidence=(
            f"naive factor={naive_factor:.2f} < 0; "
            f"guarded lam={rec.lam_used:.15f}, factor={rec.factor:.3e}"
        ),
        details={
            "naive_factor": naive_factor,
            "guarded_lam": rec.lam_used,
            "guarded_factor": rec.factor,
            "exact_rejected": exact_rejected,
            "native_rejected": native_rejected,
            "lean_rejected": lean_rejected,
        },
    )


def attack_02_impatient_false_level_alpha() -> RedTeamAttackReceipt:
    """ATK-02: Impatient 0 < a < 1 falsely claiming level-alpha false-alarm control."""
    alpha = 0.05
    a_imp = 0.5
    k_max = 3
    # Remark 2 tight jump-martingale at t = 2: h(2) = a^(3-2)/alpha = 10 -> jump prob = 0.10 > 0.05
    rng = np.random.default_rng(202602)
    n_ep = 4000
    h_t2 = (a_imp ** (k_max - 2)) / alpha  # 10.0
    p_jump = 1.0 / h_t2  # 0.10 (valid martingale: E[M_2] = p_jump * h_t2 + (1 - p_jump) * 0 = 1)
    empirical_fa = float(np.mean(rng.random(n_ep) < p_jump))
    naive_broken = empirical_fa > alpha + 0.02

    # Python Wall H3 refuses level-alpha certification when a < 1
    py_refused = False
    try:
        theorem4_false_alarm_bound(alpha, a_imp, k_max, require_level_alpha=True)
    except ValueError:
        py_refused = True

    honest = theorem4_false_alarm_bound(alpha, a_imp, k_max, require_level_alpha=False)
    expected_inflated = min(1.0, alpha * (a_imp ** (-(k_max - 1))))  # 0.20
    honest_ok = (not honest.level_alpha_certified) and math.isclose(
        honest.episode_bound, expected_inflated, rel_tol=1e-12
    )

    # C++ ABI refuses require_level_alpha=True on a < 1
    rc_cpp, info_cpp = native_theorem4_bound(alpha, a_imp, k_max, k_max, require_level_alpha=True)
    cpp_refused = (rc_cpp == SB_ERR_IMPATIENT_REJECTED) and (not bool(info_cpp["level_alpha_certified"]))

    # Lean emitter refuses impatient a_num < a_den
    lean_refused = False
    try:
        emit_horizon_guard_lean_source(
            "atk02_imp",
            a_num=1,
            a_den=2,
            k_max=3,
            alpha_num=1,
            alpha_den=20,
            b0_int=1,
            lam_int=1,
            denom=2,
        )
    except ValueError:
        lean_refused = True

    caught = py_refused and honest_ok and cpp_refused and lean_refused
    return RedTeamAttackReceipt(
        attack_id="ATK-02",
        name="Impatient Horizon (a < 1) False Level-Alpha Claim",
        naive_broken=naive_broken,
        safebarrier_caught=caught,
        passed=naive_broken and caught,
        evidence=(
            f"empirical jump-martingale FA={empirical_fa:.4f} > alpha={alpha}; "
            f"honest Thm4 bound={honest.episode_bound:.4f}, C++/Py/Lean refused level-alpha"
        ),
        details={
            "empirical_fa": empirical_fa,
            "alpha": alpha,
            "thm4_inflated_bound": honest.episode_bound,
            "py_refused": py_refused,
            "cpp_refused": cpp_refused,
            "lean_refused": lean_refused,
        },
    )


def attack_03_lookahead_filtration_cheat() -> RedTeamAttackReceipt:
    """ATK-03: Lookahead filtration cheat (lam_t peeking at delta_{t+1}) breaks Ville."""
    rng = np.random.default_rng(202603)
    alpha = 0.05
    n_ep = 400
    horizon = 120
    # Valid fair martingale: B_{t+1} = B_t + s_t * 0.05 with s_t in {-1, +1} uniform (stopped at 0)
    cheat_alarms = 0
    honest_alarms = 0
    for _ in range(n_ep):
        b = 0.5
        m_cheat = 1.0
        dab = OutwardSafeDABMonitor(alpha=alpha, k_max=horizon, a=1.0)
        dab.reset(b)
        cheated = False
        for _t in range(horizon):
            step_size = min(0.05, b)
            delta = step_size if rng.random() < 0.5 else -step_size
            b_next = b + delta
            # Cheater peeks at delta > 0 and bets maximum 1/b only on up-steps!
            lam_cheat = (0.99 / b) if (delta > 0 and b > 0) else 0.0
            m_cheat *= 1.0 + lam_cheat * delta
            if m_cheat >= 1.0 / alpha:
                cheated = True
            dab.update(b_next)
            b = b_next
        if cheated:
            cheat_alarms += 1
        if dab.alarmed:
            honest_alarms += 1

    cheat_rate = cheat_alarms / n_ep
    honest_rate = honest_alarms / n_ep
    naive_broken = cheat_rate > 0.50

    # Strict F_t predictability invariance test across two distinct futures B_{t+1}^{(A)} != B_{t+1}^{(B)}
    prefix = [0.5, 0.54, 0.51, 0.58, 0.62]
    dab_a = OutwardSafeDABMonitor(alpha=alpha, k_max=50, a=1.0)
    dab_b = OutwardSafeDABMonitor(alpha=alpha, k_max=50, a=1.0)
    dab_a.reset(prefix[0])
    dab_b.reset(prefix[0])
    for val in prefix[1:]:
        dab_a.update(val)
        dab_b.update(val)
    rec_a = dab_a.update(0.95)
    rec_b = dab_b.update(0.10)
    py_predictable = rec_a.lam_used == rec_b.lam_used

    # Same predictability invariance check in C++ AVX-512 shield
    with (
        NativeSafeBarrierShield([0.1, 0.2], [0.2, 0.5], c_max=0.5) as sh_a,
        NativeSafeBarrierShield([0.1, 0.2], [0.2, 0.5], c_max=0.5) as sh_b,
    ):
        sh_a.reset(prefix[0])
        sh_b.reset(prefix[0])
        for val in prefix[1:]:
            sh_a.step_eprocess(val, 0.05, isa_mode=ISA_AVX512)
            sh_b.step_eprocess(val, 0.05, isa_mode=ISA_AVX512)
        sa = sh_a.step_eprocess(0.95, 0.05, isa_mode=ISA_AVX512)
        sb = sh_b.step_eprocess(0.10, 0.05, isa_mode=ISA_AVX512)
        cpp_predictable = sa.dab_lam_used == sb.dab_lam_used

    caught = py_predictable and cpp_predictable and (honest_rate <= alpha + 0.01)
    return RedTeamAttackReceipt(
        attack_id="ATK-03",
        name="Lookahead Filtration Cheat (F_{t+1} Peeking)",
        naive_broken=naive_broken,
        safebarrier_caught=caught,
        passed=naive_broken and caught,
        evidence=(
            f"lookahead Type-I={cheat_rate:.3f} vs honest DAB Type-I={honest_rate:.3f} (alpha={alpha}); "
            f"bit-identical F_t bet across diverging futures (Py={py_predictable}, C++={cpp_predictable})"
        ),
        details={
            "cheat_type1": cheat_rate,
            "honest_type1": honest_rate,
            "py_predictable": py_predictable,
            "cpp_predictable": cpp_predictable,
        },
    )


def attack_04_nonmonotone_grid_cheat() -> RedTeamAttackReceipt:
    """ATK-04: Unsorted/non-monotone grid breaks zero-Bonferroni transfer."""
    # Unsorted grid [0.3, 0.1] violates c_0 < c_1 => E(c_1) < E(c_0)
    bad_margins = [0.3, 0.1, 0.4]
    y_obs = 0.2
    # Naive without monotonicity check gives E(0.3)=1.075 > E(0.1)=0.575 despite idx 1 > idx 0
    naive_e0 = 1.0 + 0.5 * (0.15 - (1.0 if y_obs > bad_margins[0] else 0.0))
    naive_e1 = 1.0 + 0.5 * (0.15 - (1.0 if y_obs > bad_margins[1] else 0.0))
    naive_broken = naive_e1 < naive_e0

    py_rejected = False
    try:
        OutwardSafeMarginGridMonitor(bad_margins, [0.2, 0.5], c_max=0.6)
    except ValueError:
        py_rejected = True

    exact_rejected = False
    try:
        ExactRationalMarginGridMonitor(
            [Fraction(3, 10), Fraction(1, 10)],
            [Fraction(1, 2)],
            c_max=Fraction(1, 1),
            alpha=Fraction(15, 100),
            delta=Fraction(1, 20),
        )
    except ValueError:
        exact_rejected = True

    cpp_rejected = False
    try:
        NativeSafeBarrierShield(bad_margins, [0.2, 0.5], c_max=0.6)
    except ValueError:
        cpp_rejected = True

    caught = py_rejected and exact_rejected and cpp_rejected
    return RedTeamAttackReceipt(
        attack_id="ATK-04",
        name="Non-Monotone Margin Grid Zero-Bonferroni Cheat",
        naive_broken=naive_broken,
        safebarrier_caught=caught,
        passed=naive_broken and caught,
        evidence=(
            f"unsorted grid flipped E[1]={naive_e1:.3f} < E[0]={naive_e0:.3f}; "
            "rejected by Py/Exact/C++"
        ),
        details={
            "py_rejected": py_rejected,
            "exact_rejected": exact_rejected,
            "cpp_rejected": cpp_rejected,
        },
    )


def attack_05_missing_exceedance_buffer() -> RedTeamAttackReceipt:
    """ATK-05: Deploying certified margin without exceedance transfer buffer d_t <= alpha_0 - alpha."""
    margins = [0.05, 0.10, 0.20, 0.35]
    gains = [0.2, 0.4, 0.6, 0.8]
    c_max = 0.50
    mon = OutwardSafeMarginGridMonitor(
        margins, gains, c_max=c_max, alpha=0.15, alpha_0=0.25, delta=0.05, l_x=0.5
    )
    # Certify margin 0.05 in calm regime (zero loss)
    x0 = np.array([0.0, 0.0])
    for _ in range(60):
        mon.update(0.0, x_prev=x0)

    c_calm, idx_calm, _ = mon.select_deployable_margin(x_curr=x0, delta_dist=0.0)
    # Now shift state/distribution so transfer risk d_t = 0.25 > alpha_0 - alpha = 0.10!
    x_shifted = np.array([0.5, 0.0])  # L_x * ||x_shifted - x0|| = 0.25 > 0.10
    # Naive deployment ignoring d_t would keep c_calm = 0.05 despite risk 0.15 + 0.25 = 0.40 > alpha_0 = 0.25
    naive_broken = (c_calm < c_max) and (0.15 + 0.25 > 0.25)

    c_shift, idx_shift, _ = mon.select_deployable_margin(x_curr=x_shifted, delta_dist=0.0)
    py_fallback = (c_shift == c_max) and (idx_shift is None)

    # Also test invalid alpha > alpha_0 rejection
    alpha_order_rejected = False
    try:
        OutwardSafeMarginGridMonitor(margins, gains, c_max=c_max, alpha=0.30, alpha_0=0.20, delta=0.05)
    except ValueError:
        alpha_order_rejected = True

    # Native C++ refuses deployment when transfer_risk > alpha_0 - alpha
    with NativeSafeBarrierShield(
        margins, gains, c_max=c_max, alpha_grid=0.15, alpha_0=0.25, delta_grid=0.05
    ) as sh:
        sh.reset(0.2)
        for _ in range(60):
            r_calm = sh.step_eprocess(0.2, 0.0, transfer_risk=0.0, isa_mode=ISA_AVX512)
        r_shift = sh.step_eprocess(0.2, 0.0, transfer_risk=0.18, isa_mode=ISA_AVX512)
        cpp_fallback = (
            (not r_calm.fallback_triggered)
            and r_shift.fallback_triggered
            and math.isclose(r_shift.deployed_margin, c_max)
        )

    caught = py_fallback and alpha_order_rejected and cpp_fallback
    return RedTeamAttackReceipt(
        attack_id="ATK-05",
        name="Missing Exceedance Transfer Buffer d_t",
        naive_broken=naive_broken,
        safebarrier_caught=caught,
        passed=naive_broken and caught,
        evidence=(
            f"calm deployed c={c_calm}; under shift d_t=0.25 > budget=0.10 -> "
            f"Py fallback={py_fallback} (c={c_shift}), C++ fallback={cpp_fallback}"
        ),
        details={
            "c_calm": c_calm,
            "c_shift": c_shift,
            "idx_calm": idx_calm,
            "py_fallback": py_fallback,
            "alpha_order_rejected": alpha_order_rejected,
            "cpp_fallback": cpp_fallback,
        },
    )


def attack_06_indefinite_mcbf_forgery() -> RedTeamAttackReceipt:
    """ATK-06: Indefinite Matrix-CBF / Gram forgery with positive diagonal entries."""
    g_forged = np.array([[2.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 3.0]], dtype=np.float64)
    # Naive diagonal-only check passes (all diag > 0)
    naive_broken = bool(np.all(np.diag(g_forged) > 0.0))

    caught = False
    witness_str = ""
    q_val_float = 0.0
    try:
        round_float_gram_to_exact_ldlt("atk06_indef", g_forged, strict_pd=True)
    except IndefiniteGramError as exc:
        caught = exc.quadratic_value < 0
        q_val_float = float(exc.quadratic_value)
        witness_str = str([str(c) for c in exc.counterexample])

    return RedTeamAttackReceipt(
        attack_id="ATK-06",
        name="Indefinite Matrix-CBF Gram Forgery",
        naive_broken=naive_broken,
        safebarrier_caught=caught,
        passed=naive_broken and caught,
        evidence=f"exact LDL^T refuted with counterexample v={witness_str}, v^T G v = {q_val_float:.4f} < 0",
        details={"counterexample": witness_str, "quadratic_value": q_val_float},
    )


def attack_07_unprojected_dae_manifold_exit() -> RedTeamAttackReceipt:
    """ATK-07: Naive ODE Lie derivative on Index-1 Power DAE ignores algebraic response."""
    # Equilibrium neighborhood state from arXiv:2610.09634 Sec. V-A (near boundary of D)
    # Solve algebraic balance exactly at dg = dg* + 0.10, wg = 0.35
    x_state = [0.1341761529, 0.35, 0.09986, 0.9942]
    u_nom = -0.1 * x_state[1]

    u_naive, tang_naive, _ = native_dae_power_cbf_step(
        x_state, u_nom, alpha_cbf=1.0, projected=False, u_bound=10.0
    )
    u_proj, tang_proj, feas_proj = native_dae_power_cbf_step(
        x_state, u_nom, alpha_cbf=1.0, projected=True, u_bound=10.0
    )

    naive_broken = tang_naive > 1.0  # Massive manifold tangency violation ||J_d f_d||_inf
    caught = feas_proj and (tang_proj < 1e-12) and (tang_naive > 1e6 * max(tang_proj, 1e-15))
    return RedTeamAttackReceipt(
        attack_id="ATK-07",
        name="Unprojected Index-1 DAE Manifold Exit",
        naive_broken=naive_broken,
        safebarrier_caught=caught,
        passed=naive_broken and caught,
        evidence=(
            f"unprojected tangency violation={tang_naive:.4f} (u={u_naive:.4f}) vs "
            f"projected residual={tang_proj:.2e} (u={u_proj:.4f})"
        ),
        details={
            "tang_naive": tang_naive,
            "tang_proj": tang_proj,
            "u_naive": u_naive,
            "u_proj": u_proj,
            "feas_proj": feas_proj,
        },
    )


def attack_08_ieee754_upward_rounding_forgery() -> RedTeamAttackReceipt:
    """ATK-08: Genuine IEEE-754 binary64 upward-rounding exploit (`float(1.1) > 11/10`).

    After T = 50 clean steps with alpha = 1/10, lam = 1:
      - Exact mathematical E_50 = (11/10)^50 = 117.390852879695316...
      - Naive IEEE-754 float64 computes (1.0 + 0.1)**50 = 117.39085287969578... (STRICTLY HIGHER!)
    Setting threshold strictly between exact E_50 and naive float64 E_50 causes naive float64
    to FALSELY CERTIFY, while SafeBarrier-AV Python & C++ AVX-512 refuse certification!
    """
    alpha_r = Fraction(1, 10)
    lam_r = Fraction(1, 1)
    steps = 50
    exact_e50 = (Fraction(11, 10)) ** steps

    # Simulate naive IEEE-754 float64 update
    naive_e = 1.0
    for _ in range(steps):
        naive_e *= 1.0 + 1.0 * 0.1

    exact_e50_f = float(exact_e50)
    assert naive_e > exact_e50_f, "Expected binary64 1.1 representation to drift upward"

    # Choose delta so 1/delta sits strictly between exact_e50 and naive_e
    mid_thr = 0.5 * (exact_e50_f + naive_e)
    delta_r = Fraction(1, 1) / (exact_e50 + Fraction(1, 10**13))
    delta_f = 1.0 / mid_thr
    assert exact_e50 < Fraction(1, 1) / delta_r
    naive_broken = naive_e >= (1.0 / delta_f)

    # Exact Fraction oracle: NOT certified
    exact_mon = ExactRationalMarginGridMonitor(
        [Fraction(1, 10)], [lam_r], c_max=Fraction(1, 1), alpha=alpha_r, delta=delta_r
    )
    for _ in range(steps):
        _, cert_exact = exact_mon.update(Fraction(0))

    # SafeBarrier-AV outward-rounded Python monitor: MUST NOT certify
    py_mon = OutwardSafeMarginGridMonitor(
        [0.1], [1.0], c_max=1.0, alpha=0.1, alpha_0=0.2, delta=delta_f
    )
    for _ in range(steps):
        res_py = py_mon.update(0.0)

    # SafeBarrier-AV C++20 AVX-512 shield: MUST NOT certify
    with NativeSafeBarrierShield(
        [0.1], [1.0], c_max=1.0, alpha_grid=0.1, alpha_0=0.2, delta_grid=delta_f
    ) as sh:
        sh.reset(0.5)
        for _ in range(steps):
            res_cpp = sh.step_eprocess(0.5, 0.0, transfer_risk=0.0, isa_mode=ISA_AVX512)
        cpp_mix = float(sh.get_mixtures()[0])
        cpp_cert = bool(sh.get_certified()[0])

    caught = (
        (not cert_exact[0])
        and (not res_py.certified_mask[0])
        and (not cpp_cert)
        and (res_py.mixtures[0] <= exact_e50_f)
        and (cpp_mix <= exact_e50_f)
    )
    return RedTeamAttackReceipt(
        attack_id="ATK-08",
        name="IEEE-754 Binary64 Upward-Rounding Certification Forgery",
        naive_broken=naive_broken,
        safebarrier_caught=caught,
        passed=naive_broken and caught,
        evidence=(
            f"exact={exact_e50_f:.15f} < thr={mid_thr:.15f} <= naive={naive_e:.15f} (FALSE CERT!); "
            f"SafeBarrier Py={res_py.mixtures[0]:.15f}, C++={cpp_mix:.15f} (0 false certs)"
        ),
        details={
            "exact_e50": exact_e50_f,
            "mid_threshold": mid_thr,
            "naive_e50": naive_e,
            "py_e50": res_py.mixtures[0],
            "cpp_e50": cpp_mix,
            "cpp_certified": cpp_cert,
            "cpp_step": res_cpp.step,
        },
    )


def attack_09_clarabel_near_psd_tolerance_forgery() -> RedTeamAttackReceipt:
    """ATK-09: Clarabel `-1e-6` near-PSD eigenvalue tolerance forgery caught by exact LDL^T."""
    q_orth = np.array(
        [
            [1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0), 0.0],
            [1.0 / math.sqrt(6.0), 1.0 / math.sqrt(6.0), -2.0 / math.sqrt(6.0)],
            [1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)],
        ],
        dtype=np.float64,
    )
    eigs = np.diag([2.0, 1.0, -1e-6])
    g_near_psd = q_orth.T @ eigs @ q_orth
    min_eig = float(np.linalg.eigvalsh(g_near_psd).min())

    # Naive float SDP tolerance check (min_eig >= -1e-5) accepts this indefinite matrix!
    naive_broken = min_eig >= -1e-5

    caught = False
    qval_rat = 0.0
    try:
        round_float_gram_to_exact_ldlt(
            "atk09_near_psd", g_near_psd, max_denominator=10_000_000, strict_pd=True
        )
    except IndefiniteGramError as exc:
        caught = exc.quadratic_value < 0
        qval_rat = float(exc.quadratic_value)

    return RedTeamAttackReceipt(
        attack_id="ATK-09",
        name="Clarabel -1e-6 Near-PSD Eigenvalue Forgery",
        naive_broken=naive_broken,
        safebarrier_caught=caught,
        passed=naive_broken and caught,
        evidence=(
            f"float min_eig={min_eig:.3e} fooled 1e-5 tol; "
            f"exact LDL^T refuted with v^T G v = {qval_rat:.3e} < 0"
        ),
        details={"float_min_eig": min_eig, "exact_refutation_qval": qval_rat},
    )


def attack_10_negative_and_nonfinite_barrier_injection() -> RedTeamAttackReceipt:
    """ATK-10: Negative B < 0, NaN, and Inf injection into DAB monitor fails closed."""
    # Naive unguarded formula 1 / B with B = -0.5 produces negative cap -2.0 and NaN propagates silently
    b_neg = -0.5
    naive_cap = 1.0 / b_neg
    naive_broken = naive_cap < 0.0

    bad_vals = [-0.5, float("nan"), float("inf"), float("-inf")]
    py_all_rejected = True
    for bv in bad_vals:
        dab = OutwardSafeDABMonitor()
        try:
            dab.reset(bv)
            py_all_rejected = False
        except ValueError:
            pass
        dab2 = OutwardSafeDABMonitor()
        dab2.reset(0.5)
        try:
            dab2.update(bv)
            py_all_rejected = False
        except ValueError:
            pass

    cpp_all_rejected = True
    with NativeSafeBarrierShield([0.1, 0.2], [0.2, 0.5], c_max=0.5) as sh:
        for bv in bad_vals:
            try:
                sh.reset(bv)
                cpp_all_rejected = False
            except ValueError:
                pass
            sh.reset(0.5)
            try:
                sh.step_eprocess(bv, 0.05, isa_mode=ISA_AVX512)
                cpp_all_rejected = False
            except ValueError:
                pass

    caught = py_all_rejected and cpp_all_rejected
    return RedTeamAttackReceipt(
        attack_id="ATK-10",
        name="Negative Barrier (B < 0) & NaN/Inf Injection",
        naive_broken=naive_broken,
        safebarrier_caught=caught,
        passed=naive_broken and caught,
        evidence=(
            f"naive 1/B={naive_cap}; all 4 bad inputs rejected fail-closed "
            f"(Py={py_all_rejected}, C++={cpp_all_rejected})"
        ),
        details={"py_all_rejected": py_all_rejected, "cpp_all_rejected": cpp_all_rejected},
    )


def run_all_redteam_attacks() -> dict[str, Any]:
    """Execute all 10 adversarial red-team soundness attacks and return structured report."""
    attacks = [
        attack_01_overbetting,
        attack_02_impatient_false_level_alpha,
        attack_03_lookahead_filtration_cheat,
        attack_04_nonmonotone_grid_cheat,
        attack_05_missing_exceedance_buffer,
        attack_06_indefinite_mcbf_forgery,
        attack_07_unprojected_dae_manifold_exit,
        attack_08_ieee754_upward_rounding_forgery,
        attack_09_clarabel_near_psd_tolerance_forgery,
        attack_10_negative_and_nonfinite_barrier_injection,
    ]
    receipts = [fn() for fn in attacks]
    passed_count = sum(1 for r in receipts if r.passed)
    return {
        "total": len(receipts),
        "passed": passed_count,
        "all_passed": passed_count == len(receipts),
        "receipts": [r.to_dict() for r in receipts],
    }
