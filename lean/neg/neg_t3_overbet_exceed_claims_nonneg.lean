-- Negative Control 4 (MUST FAIL elaboration rc=1):
-- Over-betting exceedance gain lam = 200 on D=100, alpha=10 (200*90 > 10000) falsely claims non-negativity.
import MonotoneGridAndMarginCBF

open SafeBarrier.T3

theorem neg_overbet_exceed_claims_nonneg :
    0 ≤ exceedStep 100 10 200 true := by
  simp [exceedStep]
