/-
  SPDX-License-Identifier: CC0-1.0
  SafeBarrier-AV Phase-0 Module T1: DAB Test Supermartingale Validity & Discrete Ville's Inequality
  Pure Init-only Lean 4.37.0 (zero Mathlib, zero sorry, zero native_decide, zero grind).

  Formalizes arXiv:2610.27726 (Proposition 1, Eq. 4, Lemma 2, Ville's Inequality)
  in exact cleared-denominator integer/natural arithmetic with zero floating-point trust.
-/

namespace SafeBarrier.T1

/-- Cleared-denominator one-step DAB betting factor: `D * (1 + (lam/D) * (B1 - B0))`. -/
def dabFactor (D lam B0 B1 : Int) : Int :=
  D + lam * (B1 - B0)

/--
  T1.1 (DAB Non-Negativity Guard — 2610.27726 Eq. 4):
  If `B0 >= 0`, `B1 >= 0`, `0 <= lam`, and `lam * B0 <= D` (i.e. `lambda_t <= 1 / B(x_t)`),
  then the one-step betting factor is guaranteed non-negative: `E_{t+1} >= 0`.
-/
theorem dab_factor_nonneg
    (D lam B0 B1 : Int)
    (hB1 : 0 ≤ B1)
    (hlam : 0 ≤ lam)
    (hcap : lam * B0 ≤ D) :
    0 ≤ dabFactor D lam B0 B1 := by
  unfold dabFactor
  have h1 : 0 ≤ lam * B1 := Int.mul_nonneg hlam hB1
  have h2 : lam * (B1 - B0) = lam * B1 - lam * B0 := Int.mul_sub lam B1 B0
  omega

/--
  T1.2 (Over-Betting Negative-Evidence Witness — Z3-1 Bug Theorem):
  Violating `lam * B0 <= D` (`lam = 2, B0 = 1, D = 1`) admits a negative betting factor `-1 < 0`,
  corrupting supermartingale non-negativity.
-/
theorem dab_overbet_negative_witness :
    ∃ D lam B0 B1 : Int,
      0 < D ∧ 0 < B0 ∧ 0 ≤ B1 ∧ D < lam * B0 ∧ dabFactor D lam B0 B1 < 0 :=
  ⟨1, 2, 1, 0, by decide, by decide, by decide, by decide, by decide⟩

/-- Sum of outcome probability weights across a finite conditional transition table. -/
def totalWeight : List (Int × Int) → Int
  | [] => 0
  | (w, _) :: tl => w + totalWeight tl

/-- Weighted sum `sum_i w_i * v_i` over finite `(weight, value)` pairs. -/
def weightedSum : List (Int × Int) → Int
  | [] => 0
  | (w, v) :: tl => w * v + weightedSum tl

/-- Exact algebraic expansion of weighted conditional expectation of DAB betting factors. -/
theorem weightedSum_dab_expand (xs : List (Int × Int)) (D lam B0 : Int) :
    weightedSum (xs.map (fun p => (p.1, dabFactor D lam B0 p.2))) =
      D * totalWeight xs + lam * weightedSum (xs.map (fun p => (p.1, p.2 - B0))) := by
  induction xs with
  | nil => simp [weightedSum, totalWeight]
  | cons p tl ih =>
    rcases p with ⟨w, v⟩
    simp only [List.map, weightedSum, totalWeight]
    rw [ih]
    simp only [dabFactor]
    have h1 : w * (D + lam * (v - B0)) = w * D + w * (lam * (v - B0)) := Int.mul_add w D (lam * (v - B0))
    have h2 : D * (w + totalWeight tl) = D * w + D * totalWeight tl := Int.mul_add D w (totalWeight tl)
    have h3 : lam * (w * (v - B0) + weightedSum (tl.map (fun q => (q.1, q.2 - B0)))) =
        lam * (w * (v - B0)) + lam * weightedSum (tl.map (fun q => (q.1, q.2 - B0))) :=
      Int.mul_add lam (w * (v - B0)) _
    have h4 : w * D = D * w := Int.mul_comm w D
    have h5 : w * (lam * (v - B0)) = lam * (w * (v - B0)) := by
      rw [← Int.mul_assoc, Int.mul_comm w lam, Int.mul_assoc]
    omega

/--
  T1.3 (Universal One-Step E-Variable Validity — 2610.27726 Prop. 1):
  Under the null barrier supermartingale hypothesis `E[B(x_{t+1}) - B(x_t) | F_t] <= 0`
  and `lam >= 0`, the conditional expectation of `E_{t+1}` is at most `1` (cleared denom `D`).
-/
theorem dab_one_step_e_variable_valid
    (xs : List (Int × Int))
    (D lam B0 : Int)
    (hlam : 0 ≤ lam)
    (hnull : weightedSum (xs.map (fun p => (p.1, p.2 - B0))) ≤ 0) :
    weightedSum (xs.map (fun p => (p.1, dabFactor D lam B0 p.2))) ≤ D * totalWeight xs := by
  rw [weightedSum_dab_expand]
  have hneg : 0 ≤ -weightedSum (xs.map (fun p => (p.1, p.2 - B0))) := by omega
  have hprod : 0 ≤ lam * (-weightedSum (xs.map (fun p => (p.1, p.2 - B0)))) :=
    Int.mul_nonneg hlam hneg
  have hsign : lam * (-weightedSum (xs.map (fun p => (p.1, p.2 - B0)))) =
      -(lam * weightedSum (xs.map (fun p => (p.1, p.2 - B0)))) :=
    Int.mul_neg lam _
  omega

/-- Sum of probability weights of finite outcomes whose stopped e-process hits threshold `T`. -/
def alarmWeight (outcomes : List (Nat × Nat)) (T : Nat) : Nat :=
  (outcomes.filter (fun p => decide (T ≤ p.2))).foldr (fun p acc => p.1 + acc) 0

/-- Unnormalized expected value `sum_w w * M_tau(w)` over a finite stopped-process table. -/
def expectedStoppedVal (outcomes : List (Nat × Nat)) : Nat :=
  outcomes.foldr (fun p acc => p.1 * p.2 + acc) 0

/--
  T1.4 (Universal Finite-Space Discrete Ville / Markov Inequality):
  For ANY finite non-negative stopped supermartingale table `(w_i, M_tau_i)` and threshold `T`,
  `alarmWeight(outcomes, T) * T <= expectedStoppedVal(outcomes)`.
-/
theorem discrete_ville_markov (outcomes : List (Nat × Nat)) (T : Nat) :
    alarmWeight outcomes T * T ≤ expectedStoppedVal outcomes := by
  induction outcomes with
  | nil => simp [alarmWeight, expectedStoppedVal]
  | cons p tl ih =>
    rcases p with ⟨w, m⟩
    unfold alarmWeight expectedStoppedVal
    by_cases h : T ≤ m
    · simp only [List.filter, h, decide_true, List.foldr]
      have hadd : (w + alarmWeight tl T) * T = w * T + alarmWeight tl T * T := Nat.add_mul w _ T
      have hwm : w * T ≤ w * m := Nat.mul_le_mul_left w h
      unfold alarmWeight at hadd
      unfold alarmWeight expectedStoppedVal at ih
      omega
    · simp only [List.filter, h, decide_false, List.foldr]
      unfold alarmWeight expectedStoppedVal at ih
      omega

/--
  T1.5 (Level-alpha False-Alarm Control via Stopped Supermartingale Bound `E[M_tau] <= W`):
  If `E[M_tau] <= M0` and threshold `T` satisfies `alphaDen <= alphaNum * T` (i.e. `T >= 1/alpha`),
  then `alarmWeight * alphaDen <= alphaNum * M0`.
-/
theorem ville_level_alpha_control
    (outcomes : List (Nat × Nat))
    (T M0 alphaNum alphaDen : Nat)
    (hsuper : expectedStoppedVal outcomes ≤ M0)
    (hthr : alphaDen ≤ alphaNum * T) :
    alarmWeight outcomes T * alphaDen ≤ alphaNum * M0 := by
  have h1 : alarmWeight outcomes T * alphaDen ≤ alarmWeight outcomes T * (alphaNum * T) :=
    Nat.mul_le_mul_left (alarmWeight outcomes T) hthr
  have h2 : alarmWeight outcomes T * (alphaNum * T) = alphaNum * (alarmWeight outcomes T * T) := by
    rw [← Nat.mul_assoc, Nat.mul_comm (alarmWeight outcomes T) alphaNum, Nat.mul_assoc]
  have h3 : alarmWeight outcomes T * T ≤ M0 :=
    Nat.le_trans (discrete_ville_markov outcomes T) hsuper
  have h4 : alphaNum * (alarmWeight outcomes T * T) ≤ alphaNum * M0 :=
    Nat.mul_le_mul_left alphaNum h3
  omega

end SafeBarrier.T1
