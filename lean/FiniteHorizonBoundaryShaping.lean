/-
  SPDX-License-Identifier: CC0-1.0
  SafeBarrier-AV Phase-0 Module T2: Finite-Horizon Deterministic Boundary Shaping (Thm 4 & Remark 2)
  Pure Init-only Lean 4.37.0 (zero Mathlib, zero sorry, zero native_decide, zero grind).

  Formalizes arXiv:2610.27726 Theorem 4 & Remark 2:
    1. Patient horizon (a >= 1): weighted false-alarm budget `sum_{s=1}^K a^(K-s) p_s <= alpha`
       strictly preserves episode level-alpha (`sum p_s <= alpha`) AND tightens early prefix alarm
       probabilities by `a^(K - t)`.
    2. Impatient horizon (0 < a < 1): concrete cleared-denominator counterexample showing that
       satisfying the weighted budget strictly breaches level-alpha (`p_2 = 1/16 > 1/20 = alpha`).
-/

namespace SafeBarrier.T2

/-- Unweighted cumulative alarm probability sum `p_1 + ... + p_K` (scaled integers). -/
def totalAlarmSum : List Nat → Nat
  | [] => 0
  | p :: tl => p + totalAlarmSum tl

/-- Weighted finite-horizon false-alarm sum `sum_{s=1}^K a^(K - s) * p_s`. -/
def weightedAlarmSum (a : Nat) : List Nat → Nat
  | [] => 0
  | p :: tl => a ^ tl.length * p + weightedAlarmSum a tl

/-- T2.1: For any `a >= 1` and exponent `n`, `1 <= a ^ n`. -/
theorem nat_pow_ge_one (a n : Nat) (ha : 1 ≤ a) : 1 ≤ a ^ n := by
  induction n with
  | zero => simp
  | succ k ih =>
    rw [Nat.pow_succ]
    have hmul : 1 * 1 ≤ a ^ k * a := Nat.mul_le_mul ih ha
    omega

/-- T2.2 (Weighted Sum Dominates Unweighted Sum for `a >= 1`): -/
theorem total_le_weighted_of_patient (a : Nat) (ha : 1 ≤ a) (ps : List Nat) :
    totalAlarmSum ps ≤ weightedAlarmSum a ps := by
  induction ps with
  | nil => simp [totalAlarmSum, weightedAlarmSum]
  | cons p tl ih =>
    simp only [totalAlarmSum, weightedAlarmSum]
    have hpow : 1 ≤ a ^ tl.length := nat_pow_ge_one a tl.length ha
    have hterm : 1 * p ≤ a ^ tl.length * p := Nat.mul_le_mul_right p hpow
    omega

/--
  T2.3 (Universal Patient Horizon Preservation — 2610.27726 Prop. 3 / Thm 4(ii) at t = K):
  For ANY `a >= 1` and ANY horizon list `ps`, satisfying the weighted budget `<= alpha`
  guarantees total episode false-alarm probability `<= alpha`.
-/
theorem patient_horizon_preserves_alpha
    (a : Nat)
    (ha : 1 ≤ a)
    (ps : List Nat)
    (alpha : Nat)
    (hbud : weightedAlarmSum a ps ≤ alpha) :
    totalAlarmSum ps ≤ alpha :=
  Nat.le_trans (total_le_weighted_of_patient a ha ps) hbud

/-- Auxiliary decomposition of `weightedAlarmSum` over `prefix_ps ++ suffix_ps`. -/
theorem weightedAlarmSum_append (a : Nat) (pref suff : List Nat) :
    weightedAlarmSum a (pref ++ suff) =
      a ^ suff.length * weightedAlarmSum a pref + weightedAlarmSum a suff := by
  induction pref with
  | nil => simp [weightedAlarmSum]
  | cons p tl ih =>
    simp only [List.cons_append, weightedAlarmSum, List.length_append]
    rw [ih, Nat.pow_add, Nat.mul_add]
    have hassoc : a ^ tl.length * a ^ suff.length * p = a ^ suff.length * (a ^ tl.length * p) := by
      rw [Nat.mul_comm (a ^ tl.length) (a ^ suff.length), Nat.mul_assoc]
    omega

/--
  T2.4 (Universal Stepwise Cumulative Tightening — 2610.27726 Theorem 4(ii) for a >= 1):
  For any prefix `pref` (steps `1..t`) and remaining suffix `suff` (length `K - t`),
  `a ^ (K - t) * P(tau <= t) <= alpha` (i.e., `P(tau <= t) <= alpha * a^(-(K - t))`).
-/
theorem patient_prefix_tightening
    (a : Nat)
    (ha : 1 ≤ a)
    (pref suff : List Nat)
    (alpha : Nat)
    (hbud : weightedAlarmSum a (pref ++ suff) ≤ alpha) :
    a ^ suff.length * totalAlarmSum pref ≤ alpha := by
  have h1 : totalAlarmSum pref ≤ weightedAlarmSum a pref := total_le_weighted_of_patient a ha pref
  have h2 : a ^ suff.length * totalAlarmSum pref ≤ a ^ suff.length * weightedAlarmSum a pref :=
    Nat.mul_le_mul_left (a ^ suff.length) h1
  have happ := weightedAlarmSum_append a pref suff
  omega

/--
  T2.5 (Impatient Horizon `a = 1/2 < 1` Breaches Level-alpha — 2610.27726 Remark 2 & Z3-3):
  With common denominator `160`, `alpha = 1/20 = 8/160`, `K = 3`, `a = 1/2`:
  `(p1, p2, p3) = (0, 10/160 = 1/16, 0)` satisfies the weighted budget
  `1 * p1 + 2 * p2 + 4 * p3 = 20 <= 32 = 4 * alpha` (i.e. `(1/2)^2 p1 + (1/2) p2 + p3 <= alpha`),
  YET `p1 + p2 + p3 = 10 > 8 = alpha` (false-alarm probability `0.0625 > 0.05`).
-/
theorem impatient_half_breaches_level_alpha :
    ∃ p1 p2 p3 alpha : Nat,
      alpha = 8 ∧
      1 * p1 + 2 * p2 + 4 * p3 ≤ 4 * alpha ∧
      alpha < p1 + p2 + p3 :=
  ⟨0, 10, 0, 8, rfl, by decide, by decide⟩

end SafeBarrier.T2
