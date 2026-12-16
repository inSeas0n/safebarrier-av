/-
  SPDX-License-Identifier: CC0-1.0
  SafeBarrier-AV Phase-0 Module T3: Zero-Bonferroni Monotone Grid & Robust Discrete-Time CBF Invariance
  Pure Init-only Lean 4.37.0 (zero Mathlib, zero sorry, zero native_decide, zero grind).

  Formalizes arXiv:2610.23746 (Eqs. 3, 7, 14, 16, Lemma 1 & Theorem 1):
    1. Non-negativity and monotonicity of exceedance-risk e-variables under margin ordering `c <= c'`.
    2. Multiplicative e-process and parallel gain-mixture monotonicity across arbitrary traces & gain grids.
    3. Zero-Bonferroni simultaneous certification transfer (certifying `c` certifies all `c' >= c` without M*delta union bound).
    4. Universal one-step and multi-step forward invariance of tightened robust discrete-time CBFs.
-/

namespace SafeBarrier.T3

/--
  Cleared-denominator exceedance e-variable (2610.23746 Eq. 14):
  `D * (1 + (lam/D) * (alpha/D - z))` scaled by `D`:
  Here `alpha` is in `(0, D)`, `z = true` iff `Y_t > c`, and `0 <= lam * (D - alpha) <= D`.
-/
def exceedStep (D alpha lam : Int) (exceeded : Bool) : Int :=
  D * D + lam * (alpha - if exceeded then D else 0)

/-- T3.1 (Exceedance E-Variable Non-Negativity): -/
theorem exceed_step_nonneg
    (D alpha lam : Int)
    (hD : 0 ≤ D)
    (halpha : 0 ≤ alpha)
    (hlam : 0 ≤ lam)
    (hcap : lam * (D - alpha) ≤ D * D)
    (exceeded : Bool) :
    0 ≤ exceedStep D alpha lam exceeded := by
  cases exceeded with
  | false =>
    simp only [exceedStep, Bool.false_eq_true, ↓reduceIte, Int.sub_zero]
    have hDD : 0 ≤ D * D := Int.mul_nonneg hD hD
    have hla : 0 ≤ lam * alpha := Int.mul_nonneg hlam halpha
    omega
  | true =>
    simp only [exceedStep, ↓reduceIte]
    have hsub : lam * (alpha - D) = -(lam * (D - alpha)) := by
      have h1 : alpha - D = -(D - alpha) := by omega
      rw [h1, Int.mul_neg]
    omega

/--
  T3.2 (Single-Step Margin Monotonicity):
  If margin `c <= c'`, then `(Y > c') -> (Y > c)`, i.e. `exHi = true -> exLo = true`,
  so the larger margin `c'` always earns an equal or larger e-value factor.
-/
theorem exceed_step_monotone
    (D alpha lam : Int)
    (hD : 0 ≤ D)
    (hlam : 0 ≤ lam)
    (exLo exHi : Bool)
    (hmono : exHi = true → exLo = true) :
    exceedStep D alpha lam exLo ≤ exceedStep D alpha lam exHi := by
  cases exLo <;> cases exHi
  · simp [exceedStep]
  · exfalso
    have hc := hmono rfl
    cases hc
  · simp only [exceedStep, ↓reduceIte, Bool.false_eq_true, Int.sub_zero]
    have h1 : lam * (alpha - D) = lam * alpha - lam * D := Int.mul_sub lam alpha D
    have h2 : 0 ≤ lam * D := Int.mul_nonneg hlam hD
    omega
  · simp [exceedStep]

/-- Multiplicative e-process product over a finite boolean exceedance trace (cleared denominator). -/
def prodE (D alpha lam : Int) : List Bool → Int
  | [] => 1
  | z :: tl => exceedStep D alpha lam z * prodE D alpha lam tl

/-- T3.3 (Multiplicative E-Process Monotonicity & Non-Negativity Across Arbitrary Traces): -/
theorem prodE_nonneg_and_monotone
    (D alpha lam : Int)
    (hD : 0 ≤ D)
    (halpha : 0 ≤ alpha)
    (hlam : 0 ≤ lam)
    (hcap : lam * (D - alpha) ≤ D * D)
    (trace : List (Bool × Bool))
    (hmono : ∀ p, p ∈ trace → p.2 = true → p.1 = true) :
    0 ≤ prodE D alpha lam (trace.map Prod.fst) ∧
    prodE D alpha lam (trace.map Prod.fst) ≤ prodE D alpha lam (trace.map Prod.snd) := by
  induction trace with
  | nil => simp [prodE]
  | cons p tl ih =>
    rcases p with ⟨zLo, zHi⟩
    have hp : zHi = true → zLo = true := hmono (zLo, zHi) (List.Mem.head _)
    have htl : ∀ q, q ∈ tl → q.2 = true → q.1 = true :=
      fun q hq => hmono q (List.Mem.tail _ hq)
    rcases ih htl with ⟨hlo_nn, htl_le⟩
    have hf_nn : 0 ≤ exceedStep D alpha lam zLo :=
      exceed_step_nonneg D alpha lam hD halpha hlam hcap zLo
    have hf_le : exceedStep D alpha lam zLo ≤ exceedStep D alpha lam zHi :=
      exceed_step_monotone D alpha lam hD hlam zLo zHi hp
    have hhi_nn : 0 ≤ exceedStep D alpha lam zHi := Int.le_trans hf_nn hf_le
    simp only [List.map, prodE]
    constructor
    · exact Int.mul_nonneg hf_nn hlo_nn
    · have hstep1 : exceedStep D alpha lam zLo * prodE D alpha lam (tl.map Prod.fst) ≤
          exceedStep D alpha lam zHi * prodE D alpha lam (tl.map Prod.fst) :=
        Int.mul_le_mul_of_nonneg_right hf_le hlo_nn
      have hstep2 : exceedStep D alpha lam zHi * prodE D alpha lam (tl.map Prod.fst) ≤
          exceedStep D alpha lam zHi * prodE D alpha lam (tl.map Prod.snd) :=
        Int.mul_le_mul_of_nonneg_left htl_le hhi_nn
      exact Int.le_trans hstep1 hstep2

/-- Unnormalized gain-mixture e-process `sum_{lam in Lambda} prodE(lam, trace)` (2610.23746 Eq. 16). -/
def gainMixture (D alpha : Int) (lams : List Int) (zs : List Bool) : Int :=
  lams.foldr (fun lam acc => prodE D alpha lam zs + acc) 0

/-- Gain-mixture monotonicity across arbitrary gain lists `Lambda`. -/
theorem gainMixture_monotone
    (D alpha : Int)
    (hD : 0 ≤ D)
    (halpha : 0 ≤ alpha)
    (lams : List Int)
    (hlams : ∀ lam, lam ∈ lams → 0 ≤ lam ∧ lam * (D - alpha) ≤ D * D)
    (trace : List (Bool × Bool))
    (hmono : ∀ p, p ∈ trace → p.2 = true → p.1 = true) :
    gainMixture D alpha lams (trace.map Prod.fst) ≤
      gainMixture D alpha lams (trace.map Prod.snd) := by
  induction lams with
  | nil => simp [gainMixture]
  | cons lam tl ih =>
    have hcur := hlams lam (List.Mem.head _)
    have hrest : ∀ l, l ∈ tl → 0 ≤ l ∧ l * (D - alpha) ≤ D * D :=
      fun l hl => hlams l (List.Mem.tail _ hl)
    have hterm := (prodE_nonneg_and_monotone D alpha lam hD halpha hcur.1 hcur.2 trace hmono).2
    have htl := ih hrest
    simp only [gainMixture, List.foldr] at htl ⊢
    omega

/--
  T3.4 (Zero-Bonferroni Simultaneous Grid Certification — 2610.23746 Lemma 1 / Theorem 1):
  If margin `c` crosses threshold `T` under any valid gain-mixture `Lambda`,
  every larger margin `c' >= c` automatically crosses `T` without an `M * delta` Bonferroni penalty.
-/
theorem zero_bonferroni_simultaneous_cert
    (D alpha thr : Int)
    (hD : 0 ≤ D)
    (halpha : 0 ≤ alpha)
    (lams : List Int)
    (hlams : ∀ lam, lam ∈ lams → 0 ≤ lam ∧ lam * (D - alpha) ≤ D * D)
    (trace : List (Bool × Bool))
    (hmono : ∀ p, p ∈ trace → p.2 = true → p.1 = true)
    (hcertLo : thr ≤ gainMixture D alpha lams (trace.map Prod.fst)) :
    thr ≤ gainMixture D alpha lams (trace.map Prod.snd) :=
  Int.le_trans hcertLo (gainMixture_monotone D alpha hD halpha lams hlams trace hmono)

/--
  T3.5 (Robust Discrete-Time CBF One-Step Forward Invariance — 2610.23746 Eqs. 3 & 7):
  With cleared denominator `D > 0` and decay factor `0 <= rem <= D` (`rem = D * (1 - gamma)`):
  If `h_t >= 0`, `D * (h_hat - c) >= rem * h_t`, and barrier loss `h_hat - h_next <= c`,
  then `h_next >= 0`.
-/
theorem robust_cbf_one_step_invariant
    (D rem h_t h_hat h_next c : Int)
    (hD : 0 < D)
    (hrem : 0 ≤ rem)
    (hht : 0 ≤ h_t)
    (hcbf : rem * h_t ≤ D * (h_hat - c))
    (hloss : h_hat - h_next ≤ c) :
    0 ≤ h_next := by
  have h1 : 0 ≤ rem * h_t := Int.mul_nonneg hrem hht
  have h2 : 0 ≤ D * (h_hat - c) := Int.le_trans h1 hcbf
  have h3 : 0 ≤ h_hat - c := by
    by_cases hneg : 0 ≤ h_hat - c
    · exact hneg
    · have hlt : h_hat - c < 0 := by omega
      have hprod : D * (h_hat - c) < 0 := by
        have hpos : 0 < D * (-(h_hat - c)) := Int.mul_pos hD (by omega)
        have hmul : D * (-(h_hat - c)) = -(D * (h_hat - c)) := Int.mul_neg D _
        omega
      omega
  omega

/--
  T3.6 (Multi-Step Robust Discrete-Time CBF Forward Invariance):
  Inductive safety over all `t : Nat` along any trajectory satisfying the tightened CBF & bounded loss.
-/
theorem robust_cbf_multistep_invariant
    (D rem : Int)
    (hD : 0 < D)
    (hrem : 0 ≤ rem)
    (h h_hat c : Nat → Int)
    (h0 : 0 ≤ h 0)
    (hstep : ∀ t, rem * h t ≤ D * (h_hat t - c t) ∧ h_hat t - h (t + 1) ≤ c t) :
    ∀ t, 0 ≤ h t := by
  intro t
  induction t with
  | zero => exact h0
  | succ k ih =>
    rcases hstep k with ⟨hcbf, hloss⟩
    exact robust_cbf_one_step_invariant D rem (h k) (h_hat k) (h (k + 1)) (c k) hD hrem ih hcbf hloss

end SafeBarrier.T3
