-- SPDX-License-Identifier: CC0-1.0
import SafeBarrierAV

/-!
# The Theorems of SafeBarrier-AV, Restated, and Their Axioms (`Challenge.lean`)

`lake build` builds this file. Structured after the Palomar / minimal-import `Challenge.lean`
convention (Pure `Init`-only Lean 4.37.0, `0` Mathlib):
- Each definitional `example` shows by `rfl` how every predicate and operator used by the main
  theorems unfolds into primitive Lean `Init` types (`Nat`, `Int`, `Bool`, `List`, `Prod`).
- Each theorem `example` restates all 26 audited headline theorems across the four core paper
  theorem families (`T1`–`T4`) with their full un-abbreviated types.
- Every `#guard_msgs` block fails the build unless every audited theorem matches its exact live
  axiom footprint strictly within `{propext, Classical.choice, Quot.sound}` (`4` zero-axiom,
  `22` `[propext, Classical.choice, Quot.sound]`; `0` `sorryAx`, `0` `Lean.ofReduceBool`,
  `0` `Lean.trustCompiler`, `0` custom axioms).
-/

open SafeBarrier.T1
open SafeBarrier.T2
open SafeBarrier.T3
open SafeBarrier.T4

namespace SafeBarrier.Challenge

/-! ## Definitions (Definitional Unfolding Checks) -/

example (D lam B0 B1 : Int) :
    dabFactor D lam B0 B1 = D + lam * (B1 - B0) := rfl

example : totalWeight [] = 0 := rfl
example (w v : Int) (tl : List (Int × Int)) :
    totalWeight ((w, v) :: tl) = w + totalWeight tl := rfl

example : weightedSum [] = 0 := rfl
example (w v : Int) (tl : List (Int × Int)) :
    weightedSum ((w, v) :: tl) = w * v + weightedSum tl := rfl

example (outcomes : List (Nat × Nat)) (T : Nat) :
    alarmWeight outcomes T =
      (outcomes.filter (fun p => decide (T ≤ p.2))).foldr (fun p acc => p.1 + acc) 0 := rfl

example (outcomes : List (Nat × Nat)) :
    expectedStoppedVal outcomes = outcomes.foldr (fun p acc => p.1 * p.2 + acc) 0 := rfl

example : totalAlarmSum [] = 0 := rfl
example (p : Nat) (tl : List Nat) :
    totalAlarmSum (p :: tl) = p + totalAlarmSum tl := rfl

example (a : Nat) : weightedAlarmSum a [] = 0 := rfl
example (a p : Nat) (tl : List Nat) :
    weightedAlarmSum a (p :: tl) = a ^ tl.length * p + weightedAlarmSum a tl := rfl

example (D alpha lam : Int) (exceeded : Bool) :
    exceedStep D alpha lam exceeded = D * D + lam * (alpha - if exceeded then D else 0) := rfl

example (D alpha lam : Int) : prodE D alpha lam [] = 1 := rfl
example (D alpha lam : Int) (z : Bool) (tl : List Bool) :
    prodE D alpha lam (z :: tl) = exceedStep D alpha lam z * prodE D alpha lam tl := rfl

example (D alpha : Int) (lams : List Int) (zs : List Bool) :
    gainMixture D alpha lams zs = lams.foldr (fun lam acc => prodE D alpha lam zs + acc) 0 := rfl

example (g11 g12 g22 x y : Int) :
    quadForm2 g11 g12 g22 x y = g11 * x * x + 2 * g12 * x * y + g22 * y * y := rfl

example (d1 d2 d3 l21 l31 l32 z1 z2 z3 : Int) :
    ldltForm3 d1 d2 d3 l21 l31 l32 z1 z2 z3 =
      d1 * ((z1 + l21 * z2 + l31 * z3) * (z1 + l21 * z2 + l31 * z3)) +
      d2 * ((z2 + l32 * z3) * (z2 + l32 * z3)) +
      d3 * (z3 * z3) := rfl

/-! ## Theorem Family T1: DAB Test Supermartingale Validity & Discrete Ville's Inequality -/

example (D lam B0 B1 : Int)
    (hB1 : 0 ≤ B1)
    (hlam : 0 ≤ lam)
    (hcap : lam * B0 ≤ D) :
    0 ≤ dabFactor D lam B0 B1 :=
  dab_factor_nonneg D lam B0 B1 hB1 hlam hcap

example :
    ∃ D lam B0 B1 : Int,
      0 < D ∧ 0 < B0 ∧ 0 ≤ B1 ∧ D < lam * B0 ∧ dabFactor D lam B0 B1 < 0 :=
  dab_overbet_negative_witness

example (xs : List (Int × Int)) (D lam B0 : Int) :
    weightedSum (xs.map (fun p => (p.1, dabFactor D lam B0 p.2))) =
      D * totalWeight xs + lam * weightedSum (xs.map (fun p => (p.1, p.2 - B0))) :=
  weightedSum_dab_expand xs D lam B0

example (xs : List (Int × Int))
    (D lam B0 : Int)
    (hlam : 0 ≤ lam)
    (hnull : weightedSum (xs.map (fun p => (p.1, p.2 - B0))) ≤ 0) :
    weightedSum (xs.map (fun p => (p.1, dabFactor D lam B0 p.2))) ≤ D * totalWeight xs :=
  dab_one_step_e_variable_valid xs D lam B0 hlam hnull

example (outcomes : List (Nat × Nat)) (T : Nat) :
    alarmWeight outcomes T * T ≤ expectedStoppedVal outcomes :=
  discrete_ville_markov outcomes T

example (outcomes : List (Nat × Nat))
    (T M0 alphaNum alphaDen : Nat)
    (hsuper : expectedStoppedVal outcomes ≤ M0)
    (hthr : alphaDen ≤ alphaNum * T) :
    alarmWeight outcomes T * alphaDen ≤ alphaNum * M0 :=
  ville_level_alpha_control outcomes T M0 alphaNum alphaDen hsuper hthr

/-! ## Theorem Family T2: Finite-Horizon Deterministic Boundary Shaping & Impatient Refutation -/

example (a n : Nat) (ha : 1 ≤ a) : 1 ≤ a ^ n :=
  nat_pow_ge_one a n ha

example (a : Nat) (ha : 1 ≤ a) (ps : List Nat) :
    totalAlarmSum ps ≤ weightedAlarmSum a ps :=
  total_le_weighted_of_patient a ha ps

example (a : Nat)
    (ha : 1 ≤ a)
    (ps : List Nat)
    (alpha : Nat)
    (hbud : weightedAlarmSum a ps ≤ alpha) :
    totalAlarmSum ps ≤ alpha :=
  patient_horizon_preserves_alpha a ha ps alpha hbud

example (a : Nat) (pref suff : List Nat) :
    weightedAlarmSum a (pref ++ suff) =
      a ^ suff.length * weightedAlarmSum a pref + weightedAlarmSum a suff :=
  weightedAlarmSum_append a pref suff

example (a : Nat)
    (ha : 1 ≤ a)
    (pref suff : List Nat)
    (alpha : Nat)
    (hbud : weightedAlarmSum a (pref ++ suff) ≤ alpha) :
    a ^ suff.length * totalAlarmSum pref ≤ alpha :=
  patient_prefix_tightening a ha pref suff alpha hbud

example :
    ∃ p1 p2 p3 alpha : Nat,
      alpha = 8 ∧
      1 * p1 + 2 * p2 + 4 * p3 ≤ 4 * alpha ∧
      alpha < p1 + p2 + p3 :=
  impatient_half_breaches_level_alpha

/-! ## Theorem Family T3: Zero-Bonferroni Monotone Grid & Robust Discrete-Time CBF Invariance -/

example (D alpha lam : Int)
    (hD : 0 ≤ D)
    (halpha : 0 ≤ alpha)
    (hlam : 0 ≤ lam)
    (hcap : lam * (D - alpha) ≤ D * D)
    (exceeded : Bool) :
    0 ≤ exceedStep D alpha lam exceeded :=
  exceed_step_nonneg D alpha lam hD halpha hlam hcap exceeded

example (D alpha lam : Int)
    (hD : 0 ≤ D)
    (hlam : 0 ≤ lam)
    (exLo exHi : Bool)
    (hmono : exHi = true → exLo = true) :
    exceedStep D alpha lam exLo ≤ exceedStep D alpha lam exHi :=
  exceed_step_monotone D alpha lam hD hlam exLo exHi hmono

example (D alpha lam : Int)
    (hD : 0 ≤ D)
    (halpha : 0 ≤ alpha)
    (hlam : 0 ≤ lam)
    (hcap : lam * (D - alpha) ≤ D * D)
    (trace : List (Bool × Bool))
    (hmono : ∀ p, p ∈ trace → p.2 = true → p.1 = true) :
    0 ≤ prodE D alpha lam (trace.map Prod.fst) ∧
    prodE D alpha lam (trace.map Prod.fst) ≤ prodE D alpha lam (trace.map Prod.snd) :=
  prodE_nonneg_and_monotone D alpha lam hD halpha hlam hcap trace hmono

example (D alpha thr : Int)
    (hD : 0 ≤ D)
    (halpha : 0 ≤ alpha)
    (lams : List Int)
    (hlams : ∀ lam, lam ∈ lams → 0 ≤ lam ∧ lam * (D - alpha) ≤ D * D)
    (trace : List (Bool × Bool))
    (hmono : ∀ p, p ∈ trace → p.2 = true → p.1 = true)
    (hcertLo : thr ≤ gainMixture D alpha lams (trace.map Prod.fst)) :
    thr ≤ gainMixture D alpha lams (trace.map Prod.snd) :=
  zero_bonferroni_simultaneous_cert D alpha thr hD halpha lams hlams trace hmono hcertLo

example (D rem h_t h_hat h_next c : Int)
    (hD : 0 < D)
    (hrem : 0 ≤ rem)
    (hht : 0 ≤ h_t)
    (hcbf : rem * h_t ≤ D * (h_hat - c))
    (hloss : h_hat - h_next ≤ c) :
    0 ≤ h_next :=
  robust_cbf_one_step_invariant D rem h_t h_hat h_next c hD hrem hht hcbf hloss

example (D rem : Int)
    (hD : 0 < D)
    (hrem : 0 ≤ rem)
    (h h_hat c : Nat → Int)
    (h0 : 0 ≤ h 0)
    (hstep : ∀ t, rem * h t ≤ D * (h_hat t - c t) ∧ h_hat t - h (t + 1) ≤ c t) :
    ∀ t, 0 ≤ h t :=
  robust_cbf_multistep_invariant D rem hD hrem h h_hat c h0 hstep

/-! ## Theorem Family T4: Exact-Integer SOS/Matrix-CBF LDL^T PSD, Spectral Dominance & DAE Tangency -/

example (a : Int) : 0 ≤ a * a :=
  int_sq_nonneg a

example (g11 g12 g22 x y : Int) :
    g11 * quadForm2 g11 g12 g22 x y =
      (g11 * x + g12 * y) * (g11 * x + g12 * y) + (g11 * g22 - g12 * g12) * (y * y) :=
  quadForm2_completed_squares g11 g12 g22 x y

example (g11 g12 g22 x y : Int)
    (hg11 : 0 < g11)
    (hdet : 0 ≤ g11 * g22 - g12 * g12) :
    0 ≤ quadForm2 g11 g12 g22 x y :=
  sos_gram_2x2_psd g11 g12 g22 x y hg11 hdet

example (d1 d2 d3 l21 l31 l32 z1 z2 z3 : Int)
    (hd1 : 0 ≤ d1)
    (hd2 : 0 ≤ d2)
    (hd3 : 0 ≤ d3) :
    0 ≤ ldltForm3 d1 d2 d3 l21 l31 l32 z1 z2 z3 :=
  sos_ldlt_3x3_psd d1 d2 d3 l21 l31 l32 z1 z2 z3 hd1 hd2 hd3

example :
    ∃ x y : Int, quadForm2 1 2 1 x y < 0 :=
  indefinite_gram_counterexample

example (m11 m12 m22 eig1 eig2 : Int)
    (hfull : ∀ x y : Int, 0 ≤ quadForm2 m11 m12 m22 x y) :
    0 ≤ quadForm2 m11 m12 m22 eig1 eig2 :=
  spectral_selection_implied_by_full_mcbf m11 m12 m22 eig1 eig2 hfull

example (ja ja_inv jd fd : Int)
    (hinv : ja * ja_inv = 1) :
    jd * fd + ja * (-(ja_inv * (jd * fd))) = 0 :=
  dae_projected_field_tangent ja ja_inv jd fd hinv

example (x y : Int) :
    0 ≤ quadForm2 4 2 5 x y :=
  emitted_cert_concrete_sos_psd_smoke x y

/-! ## Strict Exact Axiom Pinning (`⊆ {propext, Classical.choice, Quot.sound}`, `0 sorryAx`) -/

/-- info: 'SafeBarrier.T1.dab_factor_nonneg' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SafeBarrier.T1.dab_factor_nonneg

/-- info: 'SafeBarrier.T1.dab_overbet_negative_witness' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SafeBarrier.T1.dab_overbet_negative_witness

/-- info: 'SafeBarrier.T1.weightedSum_dab_expand' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SafeBarrier.T1.weightedSum_dab_expand

/-- info: 'SafeBarrier.T1.dab_one_step_e_variable_valid' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SafeBarrier.T1.dab_one_step_e_variable_valid

/-- info: 'SafeBarrier.T1.discrete_ville_markov' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SafeBarrier.T1.discrete_ville_markov

/-- info: 'SafeBarrier.T1.ville_level_alpha_control' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SafeBarrier.T1.ville_level_alpha_control

/-- info: 'SafeBarrier.T2.nat_pow_ge_one' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SafeBarrier.T2.nat_pow_ge_one

/-- info: 'SafeBarrier.T2.total_le_weighted_of_patient' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SafeBarrier.T2.total_le_weighted_of_patient

/-- info: 'SafeBarrier.T2.patient_horizon_preserves_alpha' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SafeBarrier.T2.patient_horizon_preserves_alpha

/-- info: 'SafeBarrier.T2.weightedAlarmSum_append' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SafeBarrier.T2.weightedAlarmSum_append

/-- info: 'SafeBarrier.T2.patient_prefix_tightening' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SafeBarrier.T2.patient_prefix_tightening

/-- info: 'SafeBarrier.T2.impatient_half_breaches_level_alpha' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SafeBarrier.T2.impatient_half_breaches_level_alpha

/-- info: 'SafeBarrier.T3.exceed_step_nonneg' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SafeBarrier.T3.exceed_step_nonneg

/-- info: 'SafeBarrier.T3.exceed_step_monotone' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SafeBarrier.T3.exceed_step_monotone

/-- info: 'SafeBarrier.T3.prodE_nonneg_and_monotone' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SafeBarrier.T3.prodE_nonneg_and_monotone

/-- info: 'SafeBarrier.T3.zero_bonferroni_simultaneous_cert' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SafeBarrier.T3.zero_bonferroni_simultaneous_cert

/-- info: 'SafeBarrier.T3.robust_cbf_one_step_invariant' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SafeBarrier.T3.robust_cbf_one_step_invariant

/-- info: 'SafeBarrier.T3.robust_cbf_multistep_invariant' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SafeBarrier.T3.robust_cbf_multistep_invariant

/-- info: 'SafeBarrier.T4.int_sq_nonneg' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SafeBarrier.T4.int_sq_nonneg

/-- info: 'SafeBarrier.T4.quadForm2_completed_squares' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SafeBarrier.T4.quadForm2_completed_squares

/-- info: 'SafeBarrier.T4.sos_gram_2x2_psd' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SafeBarrier.T4.sos_gram_2x2_psd

/-- info: 'SafeBarrier.T4.sos_ldlt_3x3_psd' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SafeBarrier.T4.sos_ldlt_3x3_psd

/-- info: 'SafeBarrier.T4.indefinite_gram_counterexample' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SafeBarrier.T4.indefinite_gram_counterexample

/-- info: 'SafeBarrier.T4.spectral_selection_implied_by_full_mcbf' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SafeBarrier.T4.spectral_selection_implied_by_full_mcbf

/-- info: 'SafeBarrier.T4.dae_projected_field_tangent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SafeBarrier.T4.dae_projected_field_tangent

/-- info: 'SafeBarrier.T4.emitted_cert_concrete_sos_psd_smoke' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SafeBarrier.T4.emitted_cert_concrete_sos_psd_smoke

end SafeBarrier.Challenge
