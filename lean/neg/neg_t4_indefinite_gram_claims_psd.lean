-- Negative Control 7 (MUST FAIL elaboration rc=1):
-- Indefinite Matrix-CBF / SOS Gram [[1, 2], [2, 1]] falsely claims positive semidefiniteness.
import ExactRationalSOSAndSpectralMCBF

open SafeBarrier.T4

theorem neg_indefinite_gram_claims_psd :
    0 ≤ quadForm2 1 2 1 (-1) 1 := by
  simp [quadForm2]
