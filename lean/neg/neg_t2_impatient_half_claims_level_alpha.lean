-- Negative Control 3 (MUST FAIL elaboration rc=1):
-- Impatient horizon a = 1/2 falsely claims level-alpha control holds on (p1=0, p2=10, p3=0, alpha=8).
import FiniteHorizonBoundaryShaping

open SafeBarrier.T2

theorem neg_impatient_half_claims_level_alpha :
    totalAlarmSum [0, 10, 0] ≤ 8 := by
  decide
