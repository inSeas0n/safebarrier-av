# SafeBarrier-AV Agent Invariants

- **Strict `0 B` GPU Wall (`H1`):** Run all C++20, Clarabel, Z3, Python, and Lean 4.37.0 checks strictly on CPU (`CUDA_VISIBLE_DEVICES="-1"`).
- **Zero-TCB Pure-`Init` Lean 4.37.0 (`H2`):** Every `.lean` proof and emitted cert compiles standalone under `lean -D warningAsError=true -D warn.sorry=true` with `0` Mathlib, `0` `sorryAx`, `0` `native_decide`, `0` `grind`; never trust floating-point Clarabel outputs without exact `Fraction` `LDL^T` verification (`0` polynomial residual).
- **Anytime-Valid Soundness (`H3`):** Enforce strictly `F_t`-measurable DAB bets (`0 <= lam_t <= (1 - eps_ulp) / B(x_t)`), fail-closed `B >= 0` & finite checks, outward-safe IEEE-754 rounding (evidence down, thresholds/risks up), monotone margin grids, and horizon honesty (`a >= 1` for level-`alpha`; never claim level-`alpha` for `0 < a < 1`).
- **Zero-Dep Native Kernel (`H4`):** Keep `include/safebarrier/` header-only C++20 (`-ffp-contract=off` / `/fp:precise`) with scalar fallback on non-AVX-512 CPUs and exact parity against Python/Exact oracles.
- **Verify:** `lake -d lean build`, `uv run --no-sync ruff check src tests bench`, `uv run --no-sync ty check src tests bench`, `uv run --no-sync python -m pytest -v`.
