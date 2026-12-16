# SPDX-License-Identifier: MIT
"""1-line drop-in fail-closed runtime shield & SOS-to-Lean certificate gate (0 B GPU)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from safebarrier.lean_emitter import (
    LeanVerificationReceipt,
    emit_and_verify_ldlt_cert,
)
from safebarrier.native_bridge import (
    ISA_AUTO,
    ISA_NAMES,
    NativeSafeBarrierShield,
)
from safebarrier.sos_mcbf_synth import IndefiniteGramError, round_float_gram_to_exact_ldlt

DEFAULT_MARGINS: tuple[float, ...] = tuple(round(0.0015 * i, 5) for i in range(1, 33))
DEFAULT_GAINS: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 0.95)


class SafeBarrierViolationError(RuntimeError):
    """Raised when SafeBarrier-AV rejects an invalid input, alarm, or forged SOS Gram matrix."""


@dataclass(frozen=True)
class ShieldDecision:
    """Structured fail-closed runtime decision returned by `SafeBarrierShield.step()`."""

    step: int
    safe_action: tuple[float, float]
    deployed_margin: float
    deployed_margin_idx: int | None
    dab_alarm: bool
    dab_evidence: float
    dab_threshold: float
    fallback_triggered: bool
    certified_count: int
    mcbf_feasible: bool
    isa_used: str

    def to_dict(self) -> dict[str, object]:
        return {
            "step": self.step,
            "safe_action": [self.safe_action[0], self.safe_action[1]],
            "deployed_margin": self.deployed_margin,
            "deployed_margin_idx": self.deployed_margin_idx,
            "dab_alarm": self.dab_alarm,
            "dab_evidence": self.dab_evidence,
            "dab_threshold": self.dab_threshold,
            "fallback_triggered": self.fallback_triggered,
            "certified_count": self.certified_count,
            "mcbf_feasible": self.mcbf_feasible,
            "isa_used": self.isa_used,
        }


class SafeBarrierShield:
    """Ergonomic fail-closed wrapper around the native C++20 Dual E-Process + Spectral-MCBF shield."""

    def __init__(
        self,
        margins: Sequence[float] = DEFAULT_MARGINS,
        gains: Sequence[float] = DEFAULT_GAINS,
        *,
        c_max: float = 0.055,
        alpha_grid: float = 0.15,
        alpha_0: float = 0.25,
        delta_grid: float = 0.05,
        dab_alpha: float = 0.05,
        dab_a: float = 1.01,
        dab_k_max: int = 400,
        require_level_alpha: bool = True,
        revoke_on_alarm: bool = True,
        fail_closed_on_alarm: bool = False,
        b0: float | None = None,
        dll_path: Path | None = None,
    ) -> None:
        self._fail_closed_on_alarm = fail_closed_on_alarm
        try:
            self._native = NativeSafeBarrierShield(
                margins,
                gains,
                c_max=c_max,
                alpha_grid=alpha_grid,
                alpha_0=alpha_0,
                delta_grid=delta_grid,
                dab_alpha=dab_alpha,
                dab_a=dab_a,
                dab_k_max=dab_k_max,
                require_level_alpha=require_level_alpha,
                revoke_on_alarm=revoke_on_alarm,
                dll_path=dll_path,
            )
        except ValueError as exc:
            raise SafeBarrierViolationError(str(exc)) from exc
        if b0 is not None:
            self.reset(b0)

    def reset(self, b0: float) -> None:
        try:
            self._native.reset(b0)
        except ValueError as exc:
            raise SafeBarrierViolationError(str(exc)) from exc

    def close(self) -> None:
        self._native.close()

    def __enter__(self) -> SafeBarrierShield:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def step(
        self,
        b_next: float,
        y_loss: float,
        state_x4: Sequence[float] | np.ndarray,
        u_nom2: Sequence[float] | np.ndarray,
        *,
        transfer_risk: float = 0.0,
        gamma_cbf: float = 0.2,
        u_bound: float = 15.0,
        isa_mode: int = ISA_AUTO,
    ) -> ShieldDecision:
        """Execute one fused DAB + Zero-Bonferroni margin grid + Spectral-MCBF step."""
        try:
            u_safe, sres, minfo = self._native.fused_step(
                b_next,
                y_loss,
                state_x4,
                u_nom2,
                transfer_risk=transfer_risk,
                gamma_cbf=gamma_cbf,
                u_bound=u_bound,
                isa_mode=isa_mode,
            )
        except ValueError as exc:
            raise SafeBarrierViolationError(str(exc)) from exc

        decision = ShieldDecision(
            step=sres.step,
            safe_action=(float(u_safe[0]), float(u_safe[1])),
            deployed_margin=sres.deployed_margin,
            deployed_margin_idx=sres.deployed_margin_idx,
            dab_alarm=sres.dab_alarm,
            dab_evidence=sres.dab_evidence,
            dab_threshold=sres.dab_threshold,
            fallback_triggered=sres.fallback_triggered,
            certified_count=sres.certified_count,
            mcbf_feasible=minfo.feasible,
            isa_used=ISA_NAMES.get(sres.isa_used, str(sres.isa_used)),
        )
        if self._fail_closed_on_alarm and decision.dab_alarm:
            raise SafeBarrierViolationError(
                f"SafeBarrier DAB alarm at step {decision.step}: "
                f"evidence={decision.dab_evidence:.4g} >= threshold={decision.dab_threshold:.4g}"
            )
        return decision


def guard_control_step(
    shield: SafeBarrierShield,
    *,
    b_next: float,
    y_loss: float,
    state_x4: Sequence[float] | np.ndarray,
    u_nom2: Sequence[float] | np.ndarray,
    transfer_risk: float = 0.0,
    gamma_cbf: float = 0.2,
    u_bound: float = 15.0,
) -> ShieldDecision:
    """1-line fail-closed control-step gate backed by a stateful `SafeBarrierShield`."""
    return shield.step(
        b_next,
        y_loss,
        state_x4,
        u_nom2,
        transfer_risk=transfer_risk,
        gamma_cbf=gamma_cbf,
        u_bound=u_bound,
    )


def certify_gram_to_lean(
    name: str,
    gram_matrix: np.ndarray | Sequence[Sequence[float]],
    out_path: Path | str,
    *,
    strict_pd: bool = True,
    max_denominator: int = 10_000_000,
    max_compile_seconds: float = 10.0,
) -> LeanVerificationReceipt:
    """Certify a candidate float Gram matrix via exact-rational LDL^T and Pure-Init Lean 4.37.0.

    Raises `SafeBarrierViolationError` on any indefinite Gram forgery or Lean kernel rejection.
    """
    arr = np.asarray(gram_matrix, dtype=np.float64)
    try:
        _ldlt, witness = round_float_gram_to_exact_ldlt(
            name,
            arr,
            max_denominator=max_denominator,
            strict_pd=strict_pd,
        )
        receipt = emit_and_verify_ldlt_cert(
            witness,
            Path(out_path),
            strict_pd=strict_pd,
            max_compile_seconds=max_compile_seconds,
        )
    except (IndefiniteGramError, ValueError) as exc:
        raise SafeBarrierViolationError(str(exc)) from exc

    if not receipt.passed:
        raise SafeBarrierViolationError(
            f"Lean 4.37.0 kernel rejected certificate `{name}` (rc={receipt.returncode}): {receipt.stderr}"
        )
    return receipt
