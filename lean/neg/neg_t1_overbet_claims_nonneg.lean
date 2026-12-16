-- Negative Control 1 (MUST FAIL elaboration rc=1):
-- Over-betting (lam = 2 > 1/B0 = 1) falsely claims non-negative DAB factor at B1 = 0.
import TestSupermartingaleAndVille

open SafeBarrier.T1

theorem neg_overbet_claims_nonneg : 0 ≤ dabFactor 1 2 1 0 := by
  simp [dabFactor]
