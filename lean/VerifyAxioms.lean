/-
  SPDX-License-Identifier: CC0-1.0
  SafeBarrier-AV Phase-0 Automated Axiom Audit Gate (25 Theorems across T1-T4).
  Verified under: lake env lean -D warningAsError=true -D warn.sorry=true VerifyAxioms.lean
-/

import TestSupermartingaleAndVille
import FiniteHorizonBoundaryShaping
import MonotoneGridAndMarginCBF
import ExactRationalSOSAndSpectralMCBF

-- T1: DAB Test Supermartingale & Discrete Ville's Inequality (6 theorems)
#print axioms SafeBarrier.T1.dab_factor_nonneg
#print axioms SafeBarrier.T1.dab_overbet_negative_witness
#print axioms SafeBarrier.T1.weightedSum_dab_expand
#print axioms SafeBarrier.T1.dab_one_step_e_variable_valid
#print axioms SafeBarrier.T1.discrete_ville_markov
#print axioms SafeBarrier.T1.ville_level_alpha_control

-- T2: Finite-Horizon Deterministic Boundary Shaping (6 theorems)
#print axioms SafeBarrier.T2.nat_pow_ge_one
#print axioms SafeBarrier.T2.total_le_weighted_of_patient
#print axioms SafeBarrier.T2.patient_horizon_preserves_alpha
#print axioms SafeBarrier.T2.weightedAlarmSum_append
#print axioms SafeBarrier.T2.patient_prefix_tightening
#print axioms SafeBarrier.T2.impatient_half_breaches_level_alpha

-- T3: Zero-Bonferroni Monotone Grid & Robust CBF Invariance (6 theorems)
#print axioms SafeBarrier.T3.exceed_step_nonneg
#print axioms SafeBarrier.T3.exceed_step_monotone
#print axioms SafeBarrier.T3.prodE_nonneg_and_monotone
#print axioms SafeBarrier.T3.zero_bonferroni_simultaneous_cert
#print axioms SafeBarrier.T3.robust_cbf_one_step_invariant
#print axioms SafeBarrier.T3.robust_cbf_multistep_invariant

-- T4: Exact-Integer SOS/Matrix-CBF LDL^T PSD, Spectral Dominance & DAE Tangency (7 theorems)
#print axioms SafeBarrier.T4.int_sq_nonneg
#print axioms SafeBarrier.T4.quadForm2_completed_squares
#print axioms SafeBarrier.T4.sos_gram_2x2_psd
#print axioms SafeBarrier.T4.sos_ldlt_3x3_psd
#print axioms SafeBarrier.T4.indefinite_gram_counterexample
#print axioms SafeBarrier.T4.spectral_selection_implied_by_full_mcbf
#print axioms SafeBarrier.T4.dae_projected_field_tangent
#print axioms SafeBarrier.T4.emitted_cert_concrete_sos_psd_smoke
