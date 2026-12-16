-- Negative Control 2 (MUST FAIL elaboration rc=1):
-- Violating Ville's inequality falsely claims alarm weight * T exceeds expected stopped value.
import TestSupermartingaleAndVille

open SafeBarrier.T1

theorem neg_ville_exceeds_budget :
    alarmWeight [(1, 20), (19, 0)] 20 * 20 > expectedStoppedVal [(1, 20), (19, 0)] := by
  decide
