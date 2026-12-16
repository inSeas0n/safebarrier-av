/-
  SPDX-License-Identifier: CC0-1.0
  Auto-generated SafeBarrier-AV Pure-Init Lean 4.37.0 DAB + Patient Horizon Guard Certificate.
-/

namespace SafeBarrier.Emitted.patient_horizon_guard

def dabFactor (D lam B0 B1 : Int) : Int :=
  D + lam * (B1 - B0)

theorem dab_nonneg_from_cap (D lam B0 B1 : Int)
    (hB1 : 0 ≤ B1) (hlam : 0 ≤ lam) (hcap : lam * B0 ≤ D) :
    0 ≤ dabFactor D lam B0 B1 := by
  unfold dabFactor
  have h1 : 0 ≤ lam * B1 := Int.mul_nonneg hlam hB1
  rw [Int.mul_sub]
  have h2 : lam * B0 ≤ D + lam * B1 := Int.le_trans hcap (Int.le_add_of_nonneg_right h1)
  have h3 : 0 ≤ D + lam * B1 - lam * B0 := Int.sub_nonneg_of_le h2
  rw [Int.add_sub_assoc] at h3
  exact h3

theorem patient_ratio_ge_one (aNum aDen : Nat) (h : aDen ≤ aNum) : aDen ≤ aNum := h

theorem cert_patient_horizon_guard_guard_valid (B1 : Int) (hB1 : 0 ≤ B1) :
    0 ≤ dabFactor 100 4 25 B1 ∧
    (100 : Nat) ≤ (101 : Nat) ∧
    (0 : Nat) < (1 : Nat) ∧ (1 : Nat) < (20 : Nat) ∧
    (1 : Nat) ≤ (400 : Nat) :=
  ⟨dab_nonneg_from_cap 100 4 25 B1
      hB1 (by decide) (by decide),
   by decide, by decide, by decide, by decide⟩

#print axioms cert_patient_horizon_guard_guard_valid

end SafeBarrier.Emitted.patient_horizon_guard
