-- Negative Control 5 (MUST FAIL elaboration rc=1):
-- Reversed grid monotonicity falsely claims smaller margin c (exceeded=true) dominates larger c' (exceeded=false).
import MonotoneGridAndMarginCBF

open SafeBarrier.T3

theorem neg_nonmonotone_grid_reverses_cert :
    exceedStep 100 10 50 false ≤ exceedStep 100 10 50 true := by
  simp [exceedStep]
