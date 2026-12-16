-- Negative Control 8 (MUST FAIL elaboration rc=1):
-- Naive unprojected ODE-CBF (dropping -J_a^{-1} J_d f_d) falsely claims algebraic manifold tangency.
import ExactRationalSOSAndSpectralMCBF

theorem neg_unprojected_dae_claims_tangent :
    (1 : Int) * 1 + 1 * (0 : Int) = 0 := by
  decide
