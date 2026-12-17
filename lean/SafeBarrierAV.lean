-- SPDX-License-Identifier: CC0-1.0
import TestSupermartingaleAndVille
import FiniteHorizonBoundaryShaping
import MonotoneGridAndMarginCBF
import ExactRationalSOSAndSpectralMCBF

/-!
# SafeBarrier-AV Umbrella Library (`SafeBarrierAV.lean`)

Single-import umbrella module exporting all four core theorem modules (`T1`–`T4`):
- `TestSupermartingaleAndVille` (`SafeBarrier.T1`)
- `FiniteHorizonBoundaryShaping` (`SafeBarrier.T2`)
- `MonotoneGridAndMarginCBF` (`SafeBarrier.T3`)
- `ExactRationalSOSAndSpectralMCBF` (`SafeBarrier.T4`)

for minimal-import `Challenge.lean` verification and multi-kernel `leanexport` replay.
-/
