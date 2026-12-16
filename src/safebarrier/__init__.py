# SPDX-License-Identifier: MIT
"""SafeBarrier-AV: Proof-Carrying Anytime-Valid Hybrid Control Barrier Shield."""

from __future__ import annotations

from safebarrier.native_bridge import detect_native_isa
from safebarrier.redteam_suite import run_all_redteam_attacks
from safebarrier.shim import (
    SafeBarrierShield,
    SafeBarrierViolationError,
    ShieldDecision,
    certify_gram_to_lean,
    guard_control_step,
)

__all__ = [
    "SafeBarrierShield",
    "SafeBarrierViolationError",
    "ShieldDecision",
    "__version__",
    "certify_gram_to_lean",
    "detect_native_isa",
    "guard_control_step",
    "run_all_redteam_attacks",
]
__version__ = "1.0.0"
