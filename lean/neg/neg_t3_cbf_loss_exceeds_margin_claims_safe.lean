-- Negative Control 6 (MUST FAIL elaboration rc=1):
-- Exceeding the robustness margin (Y_t = 15 > c = 5 with h_hat = 5) falsely claims h_next >= 0.
import MonotoneGridAndMarginCBF

theorem neg_cbf_loss_exceeds_margin_claims_safe :
    ∀ h_next : Int, (5 : Int) - h_next ≤ 15 → 0 ≤ h_next := by
  intro h_next _
  omega
